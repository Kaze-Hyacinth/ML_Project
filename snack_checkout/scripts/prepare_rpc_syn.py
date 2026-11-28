"""Generate RPC-style synthetic checkout images and YOLO boxes offline."""
import argparse
import json
import math
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DENSITIES = {"easy": (3, 10), "medium": (10, 15), "hard": (15, 20)}
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_box(path, labels):
    label = labels / f"{path.stem}.txt"
    lines = label.read_text(encoding="utf-8").splitlines()
    if len(lines) != 1:
        raise ValueError(f"Expected one RPC exemplar box in {label}")
    cls, *box = lines[0].split()
    if len(box) != 4:
        raise ValueError(f"Expected a YOLO detection label in {label}")
    return int(cls), tuple(map(float, box))


def collect_exemplars(root, cameras):
    specimens = defaultdict(list)
    for path in sorted((root / "images/train").iterdir()):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        if cameras and not any(f"_camera{i}-" in path.stem for i in cameras):
            continue
        # RPC captures many views of a specimen with the same filename prefix.
        specimens[path.stem.rsplit("_camera", 1)[0]].append(path)
    exemplars = defaultdict(list)
    for pool in specimens.values():
        cls, _ = read_box(pool[0], root / "labels/train")
        exemplars[cls].extend(pool)
    return exemplars


def cutout(path, box):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")
    cx, cy, w, h = box
    x0 = max(0, math.floor((cx - w / 2) * image.width))
    y0 = max(0, math.floor((cy - h / 2) * image.height))
    x1 = min(image.width, math.ceil((cx + w / 2) * image.width))
    y1 = min(image.height, math.ceil((cy + h / 2) * image.height))
    if min(x1 - x0, y1 - y0) < 8:
        return None

    # The RPC box seeds foreground, while padding supplies background examples.
    margin = max(8, round(max(x1 - x0, y1 - y0) * 0.18))
    crop = image.crop((x0 - margin, y0 - margin, x1 + margin, y1 + margin))
    scale = min(1, 384 / max(crop.size))
    crop = crop.resize(tuple(round(n * scale) for n in crop.size), Image.Resampling.LANCZOS)
    rgb = np.array(crop)
    pad = max(1, round(margin * scale))
    height, width = rgb.shape[:2]
    rect = (pad, pad, width - 2 * pad, height - 2 * pad)
    if min(rect[2:]) < 4:
        return None
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.grabCut(rgb, mask, rect, None, None, 3, cv2.GC_INIT_WITH_RECT)
    binary = (mask & 1).astype(np.uint8)
    count, components, stats, _ = cv2.connectedComponentsWithStats(binary)
    if count < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = stats[largest, cv2.CC_STAT_AREA]
    if area < 0.23 * rect[2] * rect[3] or area < 0.75 * binary.sum():
        return None
    alpha = Image.fromarray((components == largest).astype(np.uint8) * 255)
    crop.putalpha(alpha)
    return crop.crop(alpha.getbbox())


def build_bank(exemplars, labels, names, amount, rng, workers):
    def extract(job):
        cls, paths, seed = job
        cv2.setRNGSeed(seed)
        patches = []
        failures = 0
        for path in paths:
            source_class, box = read_box(path, labels)
            if source_class != cls:
                raise ValueError(f"Inconsistent class for RPC specimen {path.name}")
            try:
                patch = cutout(path, box)
            except (OSError, cv2.error):
                patch = None
            if patch is None:
                failures += 1
            else:
                patches.append(patch)
            if len(patches) == amount:
                break
        if not patches:
            raise RuntimeError(f"No usable cutout for class {cls} ({names[cls]}). Try passing more cameras.")
        return cls, patches, failures

    jobs = []
    for cls in sorted(names):
        pool = exemplars.get(cls, [])
        jobs.append((cls, rng.sample(pool, min(len(pool), amount * 8)), rng.randrange(2**31)))
    bank = {}
    failures = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for cls, patches, rejected in pool.map(extract, jobs):
            bank[cls] = patches
            failures += rejected
            if len(bank) % 25 == 0:
                print(f"Prepared cutouts for {len(bank)}/{len(names)} classes", flush=True)
    return bank, failures


def transform(patch, size, item_count, rng):
    longest = size * rng.uniform(0.11, 0.29 if item_count <= 10 else 0.23)
    scale = longest / max(patch.size)
    patch = patch.resize(tuple(max(1, round(n * scale)) for n in patch.size), Image.Resampling.BICUBIC)
    patch = patch.rotate(rng.uniform(0, 360), Image.Resampling.BICUBIC, expand=True)
    return patch.crop(patch.getchannel("A").getbbox())


def try_place(objects, foreground, x, y, max_occlusion):
    height, width = foreground.shape
    changes = []
    for obj in objects:
        _, ox, oy, visible, remaining, original = obj
        oh, ow = visible.shape
        lx, rx = max(ox, x), min(ox + ow, x + width)
        ty, by = max(oy, y), min(oy + oh, y + height)
        if lx >= rx or ty >= by:
            continue
        old = visible[ty - oy:by - oy, lx - ox:rx - ox]
        new = foreground[ty - y:by - y, lx - x:rx - x]
        covered = int(np.count_nonzero(old & new))
        if remaining - covered < original * (1 - max_occlusion):
            return False
        changes.append((obj, old, new, covered))
    for obj, old, new, covered in changes:
        old[new] = False
        obj[4] -= covered
    return True


def make_scene(bank, classes, size, max_occlusion, item_count, rng, backgrounds):
    items = classes + rng.choices(classes, k=item_count - len(classes))
    rng.shuffle(items)
    if backgrounds:
        with Image.open(rng.choice(backgrounds)) as image:
            canvas = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (size, size))
    else:
        shade = rng.randint(198, 244)
        canvas = Image.new("RGB", (size, size), (shade, shade, shade))
    objects = []
    for cls in items:
        patch = transform(rng.choice(bank[cls]), size, item_count, rng)
        foreground = np.array(patch.getchannel("A")) >= 128
        original = int(foreground.sum())
        if not original:
            raise RuntimeError(f"Empty transformed mask for class {cls}")
        for _ in range(80):
            x = rng.randint(0, size - patch.width)
            y = rng.randint(0, size - patch.height)
            if try_place(objects, foreground, x, y, max_occlusion):
                canvas.paste(patch, (x, y), patch)
                objects.append([cls, x, y, foreground, original, original])
                break
        else:
            return None
    labels = []
    for cls, x, y, visible, *_ in objects:
        bbox = Image.fromarray(visible).getbbox()
        left, top, right, bottom = bbox
        labels.append((cls, x + left, y + top, x + right, y + bottom))
    return canvas, labels


def write_scene(folder, index, image, boxes, size):
    stem = f"syn_{index:06d}"
    image.save(folder / "images/train" / f"{stem}.jpg", quality=92)
    lines = []
    for cls, x0, y0, x1, y1 in boxes:
        coords = ((x0 + x1) / (2 * size), (y0 + y1) / (2 * size),
                  (x1 - x0) / size, (y1 - y0) / size)
        lines.append(f"{cls} " + " ".join(f"{n:.8f}" for n in coords))
    (folder / "labels/train" / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="ascii")


def relative_path(path, parent):
    try:
        return Path(os.path.relpath(path, parent)).as_posix()
    except ValueError:  # Different Windows drives.
        return path.as_posix()


def generate(args):
    source, output = args.source.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if source in output.parents:
        raise ValueError("Put the output outside the source dataset directory.")
    base = yaml.safe_load((source / "data.yaml").read_text(encoding="utf-8"))
    names = dict(enumerate(base["names"])) if isinstance(base["names"], list) else base["names"]
    if not names:
        raise ValueError("RPC dataset has no class names.")
    for split in ("train", "val", "test"):
        if not (source / "images" / split).is_dir():
            raise FileNotFoundError(f"Missing source image split: {source / 'images' / split}")
    rng = random.Random(args.seed)
    cv2.setNumThreads(1)
    exemplars = collect_exemplars(source, args.cameras)
    print(f"Found {sum(map(len, exemplars.values())):,} labeled exemplars; extracting cutouts", flush=True)
    bank, rejected = build_bank(exemplars, source / "labels/train", names, args.cutouts_per_class, rng, args.workers)
    backgrounds = []
    if args.backgrounds:
        backgrounds = sorted(p for p in args.backgrounds.iterdir() if p.suffix.lower() in EXTENSIONS)
        if not backgrounds:
            raise ValueError("Background folder has no JPEG or PNG files.")
    if args.count * 3 < len(bank):
        print("Small preview run: not all classes may appear.", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rpc-syn-") as staging:
        folder = Path(staging) / "dataset"
        (folder / "images/train").mkdir(parents=True)
        (folder / "labels/train").mkdir(parents=True)
        counts, scene_counts = Counter(), Counter()
        queue = []
        preview = Image.new("RGB", (4 * 256, min(3, math.ceil(args.count / 4)) * 256), "#ddd")
        for idx in range(args.count):
            density = tuple(DENSITIES)[idx % len(DENSITIES)]
            item_count = rng.randint(*DENSITIES[density])
            distinct = min(item_count, len(bank), rng.randint(3, 8))
            classes = []
            while len(classes) < distinct:
                if not queue:
                    queue = list(bank)
                    rng.shuffle(queue)
                cls = queue.pop()
                if cls not in classes:
                    classes.append(cls)
            for _ in range(10):
                scene = make_scene(bank, classes, args.size, args.max_occlusion, item_count, rng, backgrounds)
                if scene is not None:
                    break
            else:
                raise RuntimeError(f"Could not place all items in scene {idx}. Try increasing --max-occlusion.")
            image, boxes = scene
            write_scene(folder, idx, image, boxes, args.size)
            counts.update(box[0] for box in boxes)
            scene_counts[density] += 1
            if idx < 12:
                draw = ImageDraw.Draw(image)
                for cls, x0, y0, x1, y1 in boxes:
                    draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline="#15816e", width=3)
                    draw.text((x0 + 2, y0 + 2), str(cls + 1), fill="#15816e", stroke_width=1, stroke_fill="white")
                preview.paste(image.resize((256, 256)), (idx % 4 * 256, idx // 4 * 256))
            if (idx + 1) % 100 == 0:
                print(f"Generated {idx + 1}/{args.count} scenes", flush=True)
        preview.save(folder / "preview.jpg", quality=92)
        train = ["images/train", relative_path(source / "images/train", output)] if args.include_single else "images/train"
        config = {"train": train,
                  "val": relative_path(source / "images/val", output),
                  "test": relative_path(source / "images/test", output),
                  "names": names}
        (folder / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        summary = {"seed": args.seed, "size": args.size, "scenes": dict(scene_counts),
                   "boxes": sum(counts.values()), "classes_present": len(counts),
                   "boxes_per_class": dict(sorted(counts.items())),
                   "cutouts": sum(map(len, bank.values())), "rejected_cutouts": rejected}
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        folder.rename(output)
    print(f"{args.count} scenes, {summary['boxes']} boxes, {len(counts)} classes: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/processed/rpc")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/rpc_syn")
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--cutouts-per-class", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4, help="CPU threads used for cutout extraction")
    parser.add_argument("--cameras", type=int, nargs="+", choices=range(4), default=[1, 2])
    parser.add_argument("--backgrounds", type=Path, help="Optional directory of clean, product-free backgrounds")
    parser.add_argument("--max-occlusion", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-single", action="store_true", help="Also include original training images in data.yaml")
    args = parser.parse_args()
    if min(args.count, args.cutouts_per_class, args.workers) < 1 or args.size < 128:
        parser.error("Use positive --count, --cutouts-per-class and --workers, and --size >= 128.")
    if not 0 <= args.max_occlusion <= 0.8 or not 0 <= args.seed < 2**31:
        parser.error("Use --max-occlusion in [0, 0.8] and --seed in [0, 2**31).")
    generate(args)


if __name__ == "__main__":
    main()
