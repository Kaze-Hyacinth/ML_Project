"""Reuse DPNet's released RPC masks and synthesizer, exporting YOLO detection labels."""
import argparse
import io
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from third_party.dpnet import synthesize_images as dpnet

WORKER_STATE = {}


def init_worker(mask_path, annotations, paths_by_class, ratios, mask_members, background, images):
    WORKER_STATE.update(
        archive=ZipFile(mask_path), annotations=annotations, object_category_paths=paths_by_class,
        ratio_annotations=ratios, mask_members=mask_members, background=background, output_dir=images,
    )


def synthesize_one(job):
    scene, seed = job
    random.seed(seed)
    np.random.seed(seed)
    return dpnet.synthesize([scene], **WORKER_STATE, progress=False)[0]


def score_masks(job):
    cls, candidates, mask_path, mask_members = job
    areas = {}
    with ZipFile(mask_path) as archive:
        for name in candidates:
            with Image.open(io.BytesIO(archive.read(mask_members[name]))) as image:
                areas[name] = int(np.count_nonzero(np.asarray(image.convert("L"))))
    largest = max(areas.values())
    if largest == 0:
        raise ValueError(f"All candidate masks are empty for class {cls}.")
    return cls, candidates, {name: round(area / largest, 3) for name, area in areas.items()}


def prepare_subset_eval(folder, eval_yaml, rpc_names, mapping):
    config = yaml.safe_load(eval_yaml.read_text(encoding="utf-8"))
    if config["names"] != rpc_names:
        raise ValueError("Evaluation class mapping must match the original RPC dataset.")
    for split in ("val", "test"):
        source = (eval_yaml.parent / config[split]).resolve()
        source_labels = source.parent.parent / "labels" / source.name
        images, labels = folder / "images" / split, folder / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        total = positives = 0
        for image in source.iterdir():
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            label = image.with_suffix(".txt").name
            kept = []
            for line in (source_labels / label).read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if fields and (sku := int(fields[0]) + 1) in mapping:
                    kept.append(" ".join((str(mapping[sku]), *fields[1:])))
            (labels / label).write_text("".join(line + "\n" for line in kept), encoding="ascii")
            try:
                os.link(image, images / image.name)
            except OSError:
                shutil.copyfile(image, images / image.name)
            total += 1
            positives += bool(kept)
        if not positives:
            raise ValueError(f"No selected products found in {split}.")
        print(f"{split}: {total:,} images, {positives:,} with selected products", flush=True)


def run(args):
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists() or source in output.parents:
        raise ValueError("Choose a new output directory outside the source dataset.")
    raw = json.loads(args.annotations.read_text(encoding="utf-8-sig"))
    image_names = {image["id"]: image["file_name"] for image in raw["images"]}
    annotations = {image_names[ann["image_id"]]: ann for ann in raw["annotations"]}
    rpc_names = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))["names"]
    skus = (json.loads(args.sku_list.read_text(encoding="utf-8")) if args.sku_list
            else list(range(1, dpnet.NUM_CATEGORIES + 1)))
    if not isinstance(skus, list) or not all(type(sku) is int and 1 <= sku <= dpnet.NUM_CATEGORIES for sku in skus):
        raise ValueError("SKU list must contain original numeric RPC IDs.")
    if len(skus) < 3 or len(set(skus)) != len(skus):
        raise ValueError("Specify at least three distinct RPC IDs.")
    mapping = {sku: index for index, sku in enumerate(skus)}
    names = {index: rpc_names[sku - 1] for sku, index in mapping.items()}
    rng = random.Random(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    background = Image.new("RGB", (1815, 1815), (232, 232, 232))
    if args.background:
        with Image.open(args.background) as image:
            background = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), background.size)
    output.parent.mkdir(parents=True, exist_ok=True)

    with ZipFile(args.masks) as archive, TemporaryDirectory(dir=output.parent, prefix=".dpnet-") as temp:
        mask_members = {Path(member).stem + ".jpg": member for member in archive.namelist()
                        if member.lower().endswith(".png")}
        groups = defaultdict(list)
        for name, ann in sorted(annotations.items()):
            if name in mask_members and ann["category_id"] in mapping:
                groups[ann["category_id"]].append(name)
        if groups.keys() != mapping.keys():
            raise ValueError(f"Missing masks for RPC IDs: {sorted(mapping.keys() - groups.keys())}")

        print(f"Matched {sum(map(len, groups.values())):,} upstream masks across {len(groups)} categories.", flush=True)
        paths_by_class, ratios, jobs = {}, {}, []
        for cls, candidates in sorted(groups.items()):
            if args.candidates_per_class and len(candidates) > args.candidates_per_class:
                candidates = rng.sample(candidates, args.candidates_per_class)
            jobs.append((cls, candidates, args.masks, mask_members))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, (cls, candidates, values) in enumerate(pool.map(score_masks, jobs), 1):
                paths_by_class[cls] = [source / "images/train" / name for name in candidates]
                ratios.update(values)
                if index % 25 == 0:
                    print(f"Scored masks in {index}/{len(groups)} categories", flush=True)
        print(f"Scored {len(ratios):,} masks using DPNet's per-class area ratio.", flush=True)

        folder = Path(temp) / "dataset"
        images, labels = folder / "images/train", folder / "labels/train"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        modes = dict.fromkeys(("easy_mode", "medium_mode", "hard_mode"), 0)
        scenes = [(f"dpnet_syn_{i:06d}", dpnet.buy_strategic(modes, skus)) for i in range(args.count)]
        scene_jobs = [(scene, rng.randrange(2**32)) for scene in scenes]
        worker_args = (args.masks, annotations, paths_by_class, ratios, mask_members, background, images)
        output_boxes = []
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=worker_args) as pool:
            for index, result in enumerate(pool.map(synthesize_one, scene_jobs), 1):
                output_boxes.append(result)
                if index % 100 == 0 or index == len(scenes):
                    print(f"Generated {index:,}/{len(scenes):,} Syn scenes", flush=True)
        width, height = background.size
        counts = Counter()
        preview = Image.new("RGB", (4 * 256, min(3, (args.count + 3) // 4) * 256), "#ddd")
        for i, scene in enumerate(output_boxes):
            filename = scene["image_id"]
            lines = []
            for obj in scene["objects"]:
                cls = mapping[obj["category_id"]]
                x, y, w, h = obj["bbox"]
                coords = ((x + w / 2) / width, (y + h / 2) / height, w / width, h / height)
                lines.append(f"{cls} " + " ".join(f"{value:.8f}" for value in coords))
                counts[cls] += 1
            (labels / Path(filename).with_suffix(".txt")).write_text("\n".join(lines) + "\n", encoding="ascii")
            if i < 12:
                with Image.open(images / filename) as photo:
                    tile = photo.resize((256, 256))
                draw = ImageDraw.Draw(tile)
                for obj in scene["objects"]:
                    x, y, w, h = obj["bbox"]
                    box = tuple(round(v * 256 / width) for v in (x, y, x + w, y + h))
                    draw.rectangle(box, outline="#15816e", width=1)
                preview.paste(tile, (i % 4 * 256, i // 4 * 256))
        preview.save(folder / "preview.jpg", quality=92)
        config = {"train": "images/train", "names": names}
        if args.sku_list:
            prepare_subset_eval(folder, args.eval_data.resolve(), rpc_names, mapping)
            config.update(val="images/val", test="images/test")
            catalog = json.loads((source / "products.json").read_text(encoding="utf-8"))
            by_id = {item["rpc_id"]: item for item in catalog}
            products = [dict(by_id[sku], class_id=index) for sku, index in mapping.items()]
            (folder / "products.json").write_text(json.dumps(products, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        else:
            for split in ("val", "test"):
                directory = source / "images" / split
                if not directory.is_dir():
                    raise FileNotFoundError(directory)
                config[split] = Path(os.path.relpath(directory, output)).as_posix()
        (folder / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        summary = {"images": len(output_boxes), "boxes": sum(counts.values()), "classes_present": len(counts),
                   "seed": args.seed, "difficulty": modes, "mask_candidates": len(ratios),
                   "rpc_ids_by_class": skus}
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        folder.rename(output)
    print(f"{summary['images']} images, {summary['boxes']} boxes, {summary['classes_present']} classes: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/processed/rpc")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/raw/instances_train2019.json")
    parser.add_argument("--masks", type=Path, default=ROOT / "data/raw/rpc_dpnet/rpc_masks.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/rpc_syn_dpnet")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4, help="CPU worker processes (default: 4)")
    parser.add_argument("--background", type=Path, help="Optional clean checkout background")
    parser.add_argument("--candidates-per-class", type=int, default=0,
                        help="Sample masks before pose filtering. 0 uses all masks.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sku-list", type=Path, help="JSON array of original RPC IDs in YOLO index order")
    parser.add_argument("--eval-data", type=Path, help="YAML pointing to the independent original RPC val/test splits")
    args = parser.parse_args()
    if args.count < 1 or args.workers < 1 or args.candidates_per_class < 0 or not 0 <= args.seed < 2**32:
        parser.error("Use positive --count and --workers, nonnegative --candidates-per-class, and a 32-bit seed.")
    if bool(args.sku_list) != bool(args.eval_data):
        parser.error("--sku-list and --eval-data are required together.")
    run(args)


if __name__ == "__main__":
    main()
