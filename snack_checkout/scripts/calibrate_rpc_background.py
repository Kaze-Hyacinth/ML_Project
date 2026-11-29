"""Estimate tabletop colour bounds from annotated, product-free tiles in RPC trainB."""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def calibrate(train_b, annotations):
    data = json.loads(annotations.read_text(encoding="utf-8-sig"))
    available = {f.name for f in train_b.iterdir()}
    records = [r for r in data["images"] if r["file_name"] in available]
    rng = random.Random(42)
    samples = []
    for level in ("easy", "medium", "hard"):
        group = sorted((r for r in records if r["level"] == level), key=lambda r: r["file_name"])
        samples.extend(rng.sample(group, 32))
    boxes = {r["id"]: [] for r in samples}
    for annotation in data["annotations"]:
        if annotation["image_id"] in boxes:
            boxes[annotation["image_id"]].append(annotation["bbox"])
    tiles = []
    for record in samples:
        with Image.open(train_b / record["file_name"]) as image:
            width, height = image.size
            rgb = np.array(image.convert("RGB").resize((640, 640), Image.Resampling.BICUBIC), dtype=np.float32)
        clear = np.ones((640, 640), dtype=bool)
        if not boxes[record["id"]]:
            raise ValueError(f"Missing checkout annotations: {record['file_name']}")
        for x, y, w, h in boxes[record["id"]]:
            left = max(0, math.floor(x * 640 / width) - 10)
            top = max(0, math.floor(y * 640 / height) - 10)
            right = min(640, math.ceil((x + w) * 640 / width) + 10)
            bottom = min(640, math.ceil((y + h) * 640 / height) + 10)
            clear[top:bottom, left:right] = False
        valid = clear.reshape(40, 16, 40, 16).all(axis=(1, 3))
        means = rgb.reshape(40, 16, 40, 16, 3).mean(axis=(1, 3))[valid] / 127.5 - 1
        r, g, b = means.T
        tiles.append(np.column_stack((0.299*r + 0.587*g + 0.114*b, r-g, b-g)))
    values = np.concatenate(tiles)
    bounds = np.quantile(values, [0.01, 0.99], axis=0)
    bounds[0] -= 0.04
    bounds[1] += 0.04
    return {"features": ["luma", "red-green", "blue-green"], "seed": 42,
            "images": len(samples), "background_tiles": len(values), "bounds": bounds.tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-b", type=Path, default=ROOT / "data/processed/rpc_render_domains_640/trainB")
    parser.add_argument("--annotations", type=Path, default=ROOT / "data/raw/instances_val2019.json")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/rpc_table_background.json")
    args = parser.parse_args()
    profile = calibrate(args.train_b, args.annotations)
    args.output.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(f"Calibrated on {profile['images']} trainB images and {profile['background_tiles']:,} table tiles.")
