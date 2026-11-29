"""Pair external RPC Render images with their Syn labels and build a YOLO dataset."""
import argparse
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
IMAGE_TYPES = {".png", ".jpg", ".jpeg"}


def prepare(syn, rendered, output, render_only=False, eval_data=None, *,
            test_syn=None, require_complete=False, link_images=False, workers=1):
    if output.exists() or syn in output.parents or rendered in output.parents:
        raise ValueError("Choose a new output directory outside both input datasets.")
    config = yaml.safe_load((syn / "data.yaml").read_text(encoding="utf-8"))
    eval_root = eval_data.parent if eval_data else syn
    eval_config = yaml.safe_load(eval_data.read_text(encoding="utf-8")) if eval_data else config
    if eval_config["names"] != config["names"]:
        raise ValueError("Evaluation and Syn class mappings differ.")
    originals = {image.stem: image for image in (syn / "images/train").iterdir()
                 if image.suffix.lower() in IMAGE_TYPES}
    pairs = {}
    for image in sorted(rendered.iterdir()):
        if image.suffix.lower() not in IMAGE_TYPES or image.stem.endswith(("_real", "_real_A", "_real_B")):
            continue
        stem = image.stem.removesuffix("_fake_B").removesuffix("_fake")
        if stem not in originals or stem in pairs:
            raise ValueError(f"Expected exactly one matching Syn source for {image.name}.")
        label = syn / "labels/train" / f"{stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(label)
        pairs[stem] = (image, label)
    if not pairs:
        raise ValueError("No rendered images found. Pass the directory containing the generated images.")
    missing = originals.keys() - pairs.keys()
    if require_complete and missing:
        raise ValueError(f"Missing {len(missing):,} Render images, including {min(missing)}.")
    if test_syn:
        test_config = yaml.safe_load((test_syn / "data.yaml").read_text(encoding="utf-8"))
        if test_syn == syn or test_config["names"] != config["names"]:
            raise ValueError("Choose an independent Syn test dataset with matching classes.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rpc-render-") as temp:
        folder = Path(temp) / "dataset"
        image_dir = folder / "images/train"
        label_dir = folder / "labels/train"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        def add_pair(pair):
            stem, (image, label) = pair
            with Image.open(image) as transformed, Image.open(originals[stem]) as original:
                if transformed.width * original.height != transformed.height * original.width:
                    raise ValueError(f"Render image changed aspect ratio: {image.name}.")
                transformed.verify()
            destination = image_dir / f"{stem}_render{image.suffix.lower()}"
            if link_images:
                os.link(image, destination)
            else:
                shutil.copyfile(image, destination)
            shutil.copyfile(label, label_dir / f"{stem}_render.txt")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, _ in enumerate(pool.map(add_pair, pairs.items()), 1):
                if index % 5000 == 0:
                    print(f"Prepared {index:,}/{len(pairs):,} Render/label pairs", flush=True)
        train = "images/train"
        if not render_only:
            train = [Path(os.path.relpath(syn / "images/train", output)).as_posix(), train]
        new_config = {"train": train, "names": config["names"]}
        for split in ("val", "test"):
            if split == "test" and test_syn:
                path = test_syn / "images/train"
            elif split in eval_config:
                path = (eval_root / eval_config[split]).resolve()
            else:
                continue
            if not path.is_dir():
                raise FileNotFoundError(path)
            new_config[split] = Path(os.path.relpath(path, output)).as_posix()
        (folder / "data.yaml").write_text(yaml.safe_dump(new_config, sort_keys=False), encoding="utf-8")
        folder.rename(output)
    print(f"Imported {len(pairs)} Render images from {len(originals)} Syn sources: {output / 'data.yaml'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--syn", type=Path, default=ROOT / "data/processed/rpc_syn_dpnet")
    parser.add_argument("--rendered", type=Path, required=True,
                        help="Directory of generated images with Syn stems or CycleGAN _fake / _fake_B suffixes")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/rpc_syn_render")
    parser.add_argument("--render-only", action="store_true", help="Use only rendered images in the training split")
    parser.add_argument("--eval-data", type=Path, help="Dataset YAML supplying independent validation and test directories")
    parser.add_argument("--test-syn", type=Path, help="Use a separate Syn dataset's images/train for test")
    parser.add_argument("--require-complete", action="store_true", help="Require one Render per Syn source")
    parser.add_argument("--link-images", action="store_true", help="Hard-link Render files on the same filesystem")
    parser.add_argument("--workers", type=int, default=1, help="Number of I/O workers")
    args = parser.parse_args()
    eval_data = args.eval_data.resolve() if args.eval_data else None
    if args.workers < 1:
        parser.error("--workers must be positive.")
    prepare(args.syn.resolve(), args.rendered.resolve(), args.output.resolve(), args.render_only, eval_data,
            test_syn=args.test_syn.resolve() if args.test_syn else None, require_complete=args.require_complete,
            link_images=args.link_images, workers=args.workers)


if __name__ == "__main__":
    main()
