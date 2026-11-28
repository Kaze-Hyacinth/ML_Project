"""Prepare, train and run the RPC Syn-to-checkout CycleGAN."""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from prepare_rpc_syn_real import ROOT, stratify
from train_rpc import bind_gpu

UPSTREAM = ROOT / "third_party/cyclegan"
PROCESSED = ROOT / "data/processed"
CHECKPOINTS = ROOT / "outputs/rpc_render_checkpoints"
RESULTS = ROOT / "outputs/rpc_render_results"
SYN = PROCESSED / "rpc_syn_dpnet"
DOMAINS = PROCESSED / "rpc_render_domains"
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def images_in(directory):
    with os.scandir(directory) as entries:
        return sorted(Path(entry.path) for entry in entries
                      if Path(entry.name).suffix.lower() in EXTENSIONS and entry.is_file())


def prepare(args):
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new domain output directory: {output}")
    syn_images = images_in(args.syn / "images/train")
    split = stratify(args.annotations, 42)
    real_images = [
        args.rpc / "images/val" / name
        for group in split.values()
        for name in group["train"][:args.real_per_level]
    ]
    validation_names = [name for group in split.values() for name in group["val"][:args.val_per_level]]
    test_images = args.rpc.resolve() / "images/test"
    config = yaml.safe_load((args.rpc / "data.yaml").read_text(encoding="utf-8"))
    if args.syn_limit:
        syn_images = syn_images[:args.syn_limit]
    if not syn_images or not all(path.is_file() for path in real_images):
        raise ValueError("Syn or real domain images are missing.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rpc-render-domains-") as staging:
        domains = Path(staging) / "domains"
        for domain, paths in (("trainA", syn_images), ("trainB", real_images)):
            directory = domains / domain
            directory.mkdir(parents=True)
            for source in paths:
                shutil.copyfile(source, directory / source.name)
            print(f"{domain}: {len(paths):,} images", flush=True)
        val_images, val_labels = domains / "images/val", domains / "labels/val"
        val_images.mkdir(parents=True)
        val_labels.mkdir(parents=True)
        for name in validation_names:
            label = Path(name).with_suffix(".txt")
            shutil.copyfile(args.rpc / "images/val" / name, val_images / name)
            shutil.copyfile(args.rpc / "labels/val" / label, val_labels / label)
        eval_cfg = {"val": "images/val", "test": Path(os.path.relpath(test_images, output)).as_posix(),
                    "names": config["names"]}
        (domains / "eval.yaml").write_text(yaml.safe_dump(eval_cfg, sort_keys=False), encoding="utf-8")
        print(f"Held-out validation: {len(validation_names):,} images", flush=True)
        domains.rename(output)
    print(f"CycleGAN domains: {output}")


def run_upstream(entry, args, options):
    if args.device.lower() == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    elif args.device.isascii() and args.device.isdecimal():
        uuid = bind_gpu(int(args.device))
        print(f"Physical GPU {args.device}: {uuid}", flush=True)
    else:
        raise ValueError("Select a physical GPU index from nvidia-smi, or use cpu.")
    env = os.environ.copy()
    env["WORLD_SIZE"] = "1"
    env.pop("LOCAL_RANK", None)
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", "2")
    cmd = [sys.executable, "-u", str(UPSTREAM / entry),
           "--name", args.name, "--checkpoints_dir", str(args.checkpoints.resolve()), *options]
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def train(args):
    root = args.domains.resolve()
    if not all(images_in(root / name) for name in ("trainA", "trainB")):
        raise ValueError("Prepare nonempty trainA and trainB domains before training.")
    output = args.checkpoints.resolve() / args.name
    if output.exists():
        raise FileExistsError(f"Run already exists: {output}. Choose a new --name.")
    run_upstream("train.py", args, [
        "--dataroot", str(root), "--model", "cycle_gan", "--dataset_mode", "unaligned",
        "--preprocess", "resize_and_crop", "--load_size", str(args.load_size),
        "--crop_size", str(args.crop_size), "--no_flip", "--batch_size", str(args.batch),
        "--num_threads", str(args.workers), "--n_epochs", str(args.epochs),
        "--lambda_rpc_foreground", str(args.foreground_weight),
        "--n_epochs_decay", str(args.decay_epochs), "--save_epoch_freq", "1", "--print_freq", "25",
    ])


def render(args):
    checkpoint = args.checkpoints.resolve() / args.name / f"{args.epoch}_net_G_A.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing A-to-B generator checkpoint: {checkpoint}")
    results = args.results.resolve()
    output = results / args.name / f"test_{args.epoch}"
    if output.exists():
        raise FileExistsError(f"Render output exists: {output}. Choose a new --results directory.")
    if args.manifest:
        manifest = args.manifest.resolve()
        print(f"Reading image list: {manifest}", flush=True)
        entries = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if not isinstance(entries, list) or not all(isinstance(name, str) and name for name in entries):
            raise ValueError("Render manifest must be a JSON array of image paths.")
        images = [manifest.parent / name for name in entries]
    else:
        source = args.images.resolve() if args.images else args.syn.resolve() / "images/train"
        print(f"Listing input images: {source}", flush=True)
        images = images_in(source)
    if args.limit:
        images = images[:args.limit]
    if not images or len({path.stem.casefold() for path in images}) != len(images):
        raise ValueError("Render source must contain images with unique stems.")

    results.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=results, prefix=".render-inputs-") as tmp:
        paths = Path(tmp) / "inputs.json"
        paths.write_text(json.dumps([str(path) for path in images]), encoding="utf-8")
        print(f"Loading checkpoint {checkpoint.name} for {len(images):,} images", flush=True)
        run_upstream("test.py", args, [
            "--dataroot", str(images[0].parent), "--rpc_input_list", str(paths),
            "--results_dir", str(results), "--epoch", args.epoch,
            "--model", "test", "--model_suffix", "_A", "--direction", "AtoB",
            "--preprocess", "resize", "--load_size", str(args.load_size),
            "--batch_size", str(args.batch),
            "--no_dropout", "--eval", "--num_test", str(len(images)),
            *(["--generated_only"] if args.generated_only else []),
            *(["--preserve_rpc_foreground"] if args.preserve_foreground else []),
        ])
    print(f"Render images for prepare_rpc_render.py: {output / 'images'}")


def add_runtime_options(parser):
    parser.add_argument("--device", required=True, help="Physical GPU index from nvidia-smi or cpu")
    parser.add_argument("--name", default="rpc_cyclegan")
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINTS)
    parser.add_argument("--load-size", type=int, default=640)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    prep = subcommands.add_parser("prepare", help="Stage the unpaired training domains")
    prep.add_argument("--syn", type=Path, default=SYN)
    prep.add_argument("--rpc", type=Path, default=PROCESSED / "rpc")
    prep.add_argument("--annotations", type=Path, default=ROOT / "data/raw/instances_val2019.json")
    prep.add_argument("--output", type=Path, default=DOMAINS)
    prep.add_argument("--syn-limit", type=int, default=0, help="Use all Syn images when set to zero")
    prep.add_argument("--real-per-level", type=int, default=1600, help="Use at most this many real training images per level")
    prep.add_argument("--val-per-level", type=int, default=400, help="Use at most this many held-out validation images per level")
    fit = subcommands.add_parser("train", help="Train the upstream CycleGAN")
    add_runtime_options(fit)
    fit.add_argument("--domains", type=Path, default=DOMAINS)
    fit.add_argument("--crop-size", type=int, default=640)
    fit.add_argument("--foreground-weight", type=float, default=0.0, help="RPC gray-background Syn foreground L1 weight")
    fit.add_argument("--batch", type=int, default=1)
    fit.add_argument("--workers", type=int, default=2)
    fit.add_argument("--epochs", type=int, default=10, help="Epochs at the initial learning rate")
    fit.add_argument("--decay-epochs", type=int, default=10)
    infer = subcommands.add_parser("render", help="Apply a trained A-to-B generator to Syn images")
    add_runtime_options(infer)
    render_input = infer.add_mutually_exclusive_group()
    render_input.add_argument("--syn", type=Path, default=SYN, help="Syn dataset root containing images/train")
    render_input.add_argument("--images", type=Path, help="Directory containing the input images directly")
    render_input.add_argument("--manifest", type=Path, help="JSON array of input image paths; skip directory listing")
    infer.add_argument("--results", type=Path, default=RESULTS)
    infer.add_argument("--epoch", default="latest")
    infer.add_argument("--limit", type=int, default=0, help="Use all Syn images when set to zero")
    infer.add_argument("--batch", type=int, default=1, help="Number of images per rendering batch")
    infer.add_argument("--generated-only", action="store_true", help="Skip saving copies of the input images")
    infer.add_argument("--preserve-foreground", action="store_true", help="Keep foreground pixels in gray-background Syn images")
    args = parser.parse_args()
    if args.command == "prepare":
        if not 1 <= args.real_per_level <= 1600 or not 1 <= args.val_per_level <= 400 or args.syn_limit < 0:
            parser.error("Use --real-per-level 1–1600, --val-per-level 1–400 and nonnegative --syn-limit")
        prepare(args)
        return
    if args.load_size < 32 or args.load_size % 4:
        parser.error("--load-size must be a multiple of four and at least 32")
    if args.command == "train":
        if not math.isfinite(args.foreground_weight) or args.foreground_weight < 0:
            parser.error("--foreground-weight must be finite and nonnegative")
        if not 32 <= args.crop_size <= args.load_size or args.crop_size % 4:
            parser.error("--crop-size must be a multiple of four between 32 and --load-size")
        if min(args.batch, args.epochs) < 1 or min(args.workers, args.decay_epochs) < 0:
            parser.error("Epochs and batch must be positive; workers and decay epochs must be nonnegative")
        train(args)
    else:
        if args.limit < 0 or args.batch < 1:
            parser.error("--limit must be nonnegative and --batch must be positive")
        render(args)


if __name__ == "__main__":
    main()
