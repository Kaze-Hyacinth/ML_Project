"""Run a small local GPU training trial on RPC."""
import random
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    data_root = ROOT / "data/processed/rpc"
    trial_dir = ROOT / "outputs/local_trial_data"
    trial_dir.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((data_root / "data.yaml").read_text(encoding="utf-8"))
    rng = random.Random(42)
    for split, size in (("train", 1000), ("val", 200)):
        images = sorted((data_root / "images" / split).glob("*.jpg"))
        if len(images) < size:
            raise ValueError(f"Not enough images in {split}: {len(images)}")
        chosen = rng.sample(images, size)
        listing = trial_dir / f"{split}.txt"
        listing.write_text("".join(f"{image.as_posix()}\n" for image in chosen), encoding="utf-8")
        config[split] = str(listing)
    config.pop("test", None)
    data_yaml = trial_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    model = YOLO(str(ROOT / "outputs/rpc_yolo11n_init.pt"))
    model.train(
        data=str(data_yaml), epochs=1, imgsz=640, batch=4, device=0,
        workers=0, amp=False, plots=False, project=str(ROOT / "outputs"),
        name="rpc_local_trial", exist_ok=False,
    )


if __name__ == "__main__":
    main()
