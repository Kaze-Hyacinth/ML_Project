"""Create a numbered YOLO dataset from trainA or its Render images."""
import argparse
import csv
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
COUNTS = {43: 10000, 45: 10000, 46: 10000, 47: 5000, 48: 5000, 49: 5000}
PATTERN = re.compile(r"syn(43|45|46|47|48|49)_(dpnet_syn_\d{6})\.jpg", re.IGNORECASE)
RENDER_PATTERN = re.compile(r"(syn\d+_dpnet_syn_\d{6})_fake(?:_B)?\.(png|jpe?g)", re.IGNORECASE)


def files_in(directory):
    with os.scandir(directory) as entries:
        return [Path(entry.path) for entry in entries if entry.is_file()]


def index_render_images(rendered):
    images = {}
    for path in files_in(rendered):
        match = RENDER_PATTERN.fullmatch(path.name)
        if not match:
            if path.stem.endswith(("_real", "_real_A", "_real_B")):
                continue
            raise ValueError(f"Unexpected Render file: {path.name}")
        stem = match.group(1).lower()
        if stem in images:
            raise ValueError(f"Duplicate Render outputs for {stem}: {images[stem].name}, {path.name}")
        images[stem] = path
    return images


def prepare(processed, output, expected=COUNTS, *, rendered=None, include_syn=False):
    if include_syn and rendered is None:
        raise ValueError("Combining Syn and Render requires a Render image directory.")
    train_a = processed / "rpc_render_domains/trainA"
    evaluation = processed / "rpc_render_domains/eval.yaml"
    if output.exists() or output == processed or train_a in output.parents or (
        rendered is not None and rendered in output.parents
    ):
        raise ValueError("Output must be a new directory outside the input image directories.")
    eval_config = yaml.safe_load(evaluation.read_text(encoding="utf-8"))
    names = eval_config["names"]
    batches = []
    observed = Counter()
    label_dirs = {seed: processed / f"rpc_syn_{seed}/labels/train" for seed in expected}
    label_names = {seed: {path.name for path in files_in(folder)} for seed, folder in label_dirs.items()}
    for image in files_in(train_a):
        match = PATTERN.fullmatch(image.name)
        if not match:
            raise ValueError(f"Unexpected file in trainA: {image.name}")
        seed = int(match.group(1))
        if seed not in label_dirs:
            raise ValueError(f"Unexpected Syn batch: {image.name}")
        label = label_dirs[seed] / f"{match.group(2)}.txt"
        if label.name not in label_names[seed]:
            raise FileNotFoundError(f"Missing label for {image}: {label}")
        observed[seed] += 1
        batches.append((seed, image, label))
    if observed != Counter(expected):
        raise ValueError(f"Expected per-batch counts {expected}, found {dict(observed)}.")
    batches.sort(key=lambda item: (item[0], item[1].name))
    render_images = index_render_images(rendered) if rendered is not None else {}
    if rendered is not None:
        expected_images = {image.stem.lower() for _, image, _ in batches}
        missing = expected_images - render_images.keys()
        extra = render_images.keys() - expected_images
        if missing or extra:
            raise ValueError(
                f"Render files must match trainA exactly. Missing: {len(missing):,} "
                f"(e.g. {sorted(missing)[:3]}), extra: {len(extra):,} (e.g. {sorted(extra)[:3]})."
            )
    print(f"Matched labels for {len(batches):,} scenes. Writing the dataset.", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rpc-numbered-") as tmp:
        stage = Path(tmp) / "dataset"
        images = stage / "images/train"
        labels = stage / "labels/train"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)

        def write_scene(job):
            number, (seed, image, label) = job
            stem = f"{number:05d}"
            source = image
            if rendered is not None:
                source = render_images[image.stem.lower()]
                with Image.open(image) as original, Image.open(source) as transformed:
                    if original.width * transformed.height != transformed.width * original.height:
                        raise ValueError(f"Render image changed aspect ratio: {source.name}")
            output_stem = f"{stem}_render" if include_syn else stem
            filename = output_stem + source.suffix.lower()
            variants = [(source, filename)]
            row = [stem, seed, os.path.relpath(image, output), os.path.relpath(label, output)]
            if rendered is not None:
                row.extend([os.path.relpath(source, output), filename])
            if include_syn:
                syn_name = f"{stem}.jpg"
                variants.append((image, syn_name))
                row.append(syn_name)
            annotation = label.read_bytes()
            for original, name in variants:
                try:
                    os.link(original, images / name)
                except OSError as exc:
                    raise OSError(
                        f"Cannot hard-link {original}; use a destination on the same filesystem."
                    ) from exc
                (labels / Path(name).with_suffix(".txt")).write_bytes(annotation)
            return row

        with (stage / "mapping.csv").open("x", encoding="utf-8", newline="") as f, ThreadPoolExecutor(
            max_workers=8 if rendered is not None else 1
        ) as pool:
            writer = csv.writer(f)
            header = ["new_name", "seed", "trainA_image", "source_label"]
            if rendered is not None:
                header.extend(["render_image", "output_image"])
            if include_syn:
                header.append("syn_output_image")
            writer.writerow(header)
            rows = pool.map(write_scene, enumerate(batches, 1))
            for number, row in enumerate(rows, 1):
                writer.writerow(row)
                if number % 5000 == 0:
                    print(f"Prepared {number:,}/{len(batches):,} pairs", flush=True)
        config = {"train": "images/train", "names": names}
        for split in ("val", "test"):
            target = (evaluation.parent / eval_config[split]).resolve()
            if not target.is_dir():
                raise FileNotFoundError(target)
            config[split] = Path(os.path.relpath(target, output)).as_posix()
        (stage / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        stage.rename(output)
    image_count = len(batches) * (2 if include_syn else 1)
    print(f"Prepared {image_count:,} image/label pairs from {len(batches):,} scenes at {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=ROOT / "data/processed")
    parser.add_argument("--rendered", type=Path, help="CycleGAN images directory with batch-prefixed *_fake images")
    parser.add_argument("--include-syn", action="store_true", help="Include both Syn and Render images for each scene")
    parser.add_argument("--output", type=Path, help="New dataset directory")
    args = parser.parse_args()
    if args.include_syn and not args.rendered:
        parser.error("--include-syn requires --rendered.")
    default_name = "rpc_syn_numbered"
    if args.rendered:
        default_name = "rpc_syn_render_numbered" if args.include_syn else "rpc_render_numbered"
    output = args.output or ROOT / "data/processed" / default_name
    rendered = args.rendered.resolve() if args.rendered else None
    prepare(args.processed.resolve(), output.resolve(), rendered=rendered, include_syn=args.include_syn)


if __name__ == "__main__":
    main()
