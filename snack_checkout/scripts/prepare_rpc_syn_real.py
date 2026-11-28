"""Create an RPC Syn + real training set with a stratified held-out validation set."""
import argparse
import json
import os
import random
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("easy", "medium", "hard")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def stratify(annotation_file, seed):
    records = json.loads(annotation_file.read_text(encoding="utf-8-sig"))["images"]
    groups = defaultdict(list)
    seen = set()
    for record in records:
        name = record["file_name"]
        if Path(name).name != name or name in seen:
            raise ValueError(f"Invalid or duplicate RPC image name: {name}")
        seen.add(name)
        groups[record["level"]].append(name)
    if {level: len(names) for level, names in groups.items()} != dict.fromkeys(LEVELS, 2000):
        raise ValueError("Expected 2,000 images per difficulty in the official RPC validation set.")

    rng = random.Random(seed)
    split = {}
    for level in LEVELS:
        names = sorted(groups[level])
        rng.shuffle(names)
        split[level] = {"train": sorted(names[:1600]), "val": sorted(names[1600:])}
    return split


def copy_pair(job):
    image, label, folder, split, name = job
    shutil.copyfile(image, folder / "images" / split / f"{name}{image.suffix.lower()}")
    shutil.copyfile(label, folder / "labels" / split / f"{name}.txt")


def prepare(rpc, annotation_file, syn, output, seed, workers):
    if output.exists() or any(root in output.parents for root in (rpc, syn)):
        raise ValueError("Choose a new output directory outside the input datasets.")
    rpc_cfg = yaml.safe_load((rpc / "data.yaml").read_text(encoding="utf-8"))
    syn_cfg = yaml.safe_load((syn / "data.yaml").read_text(encoding="utf-8"))
    if syn_cfg["names"] != rpc_cfg["names"]:
        raise ValueError("Syn and RPC class mappings differ.")
    split = stratify(annotation_file, seed)
    test_dir = rpc / "images/test"
    test_images = {image.name for image in test_dir.iterdir() if image.suffix.lower() in IMAGE_SUFFIXES}
    if len(test_images) != 24000 or any(test_images.intersection(group[subset])
                                        for group in split.values() for subset in ("train", "val")):
        raise ValueError("Expected 24,000 untouched RPC test images distinct from the validation pool.")

    syn_images = sorted(image for image in (syn / "images/train").iterdir()
                        if image.suffix.lower() in IMAGE_SUFFIXES)
    if not syn_images or len({image.stem for image in syn_images}) != len(syn_images):
        raise ValueError("Syn images must have unique stems and the source must be nonempty.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rpc-mix-") as staging:
        folder = Path(staging) / "dataset"
        for subset in ("train", "val"):
            for kind in ("images", "labels"):
                (folder / kind / subset).mkdir(parents=True)
        jobs = []
        for group in split.values():
            for subset, names in group.items():
                for name in names:
                    image = rpc / "images/val" / name
                    label = rpc / "labels/val" / f"{image.stem}.txt"
                    jobs.append((image, label, folder, subset, f"real_{image.stem}"))
        for image in syn_images:
            jobs.append((image, syn / "labels/train" / f"{image.stem}.txt",
                         folder, "train", f"syn_{image.stem}"))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(copy_pair, jobs), 1):
                if i % 1000 == 0:
                    print(f"Prepared {i:,}/{len(jobs):,} image-label pairs", flush=True)

        config = {"train": "images/train", "val": "images/val",
                  "test": Path(os.path.relpath(test_dir, output)).as_posix(), "names": rpc_cfg["names"]}
        (folder / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        manifest = {"seed": seed, "splits": split, "syn_images": [image.name for image in syn_images]}
        (folder / "split.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        folder.rename(output)
    print(f"Prepared 4,800 real + {len(syn_images):,} Syn train, 1,200 val, 24,000 official test: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpc", type=Path, default=ROOT / "data/processed/rpc")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/raw/instances_val2019.json")
    parser.add_argument("--syn", type=Path, required=True, help="Prepared Syn dataset directory")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/rpc_syn_real")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    prepare(args.rpc.resolve(), args.annotations.resolve(), args.syn.resolve(),
            args.output.resolve(), args.seed, args.workers)


if __name__ == "__main__":
    main()
