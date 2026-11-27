"""Prepare the official RPC splits for Ultralytics."""
import argparse
import errno
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "val", "test")
RPC_IDS = range(1, 201)


def load_split(raw, split):
    source = raw / f"instances_{split}2019.json"
    return json.loads(source.read_text(encoding="utf-8-sig"))


def convert_split(raw, target, split, records, index):
    if {item["id"] for item in records["categories"]} != index.keys():
        raise ValueError(f"Unexpected RPC category IDs in {split}")
    image_dir = target / "images" / split
    label_dir = target / "labels" / split
    image_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)
    grouped = defaultdict(list)
    counts = Counter()
    link_images = True
    for box in records["annotations"]:
        grouped[box["image_id"]].append(box)

    seen = set()
    for image in records["images"]:
        filename = Path(image["file_name"])
        label_name = filename.with_suffix(".txt").name
        if filename != Path(filename.name) or label_name.casefold() in seen:
            raise ValueError(f"Invalid or duplicate filename in {split}: {filename}")
        seen.add(label_name.casefold())
        width, height = image["width"], image["height"]
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image size in {split}: {filename}")
        labels = []
        for box in grouped.pop(image["id"], []):
            x, y, w, h = box["bbox"]
            x1, x2 = max(0, x), min(width, x + w)
            y1, y2 = max(0, y), min(height, y + h)
            if not (x1 < x2 and y1 < y2):
                raise ValueError(f"Invalid bounding box {box['id']} in {split}")
            class_id = index[box["category_id"]]
            coords = ((x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                      (x2 - x1) / width, (y2 - y1) / height)
            labels.append(f"{class_id} " + " ".join(f"{value:.8f}" for value in coords))
            counts[box["category_id"]] += 1

        source = raw / f"{split}2019" / filename
        destination = image_dir / filename
        if link_images:
            try:
                os.link(source, destination)
            except OSError as error:
                if error.errno not in {errno.EACCES, errno.EPERM, errno.EXDEV, errno.ENOTSUP}:
                    raise
                print(f"{split}: hard links unavailable, copying images", flush=True)
                link_images = False
        if not link_images:
            shutil.copyfile(source, destination)
        (label_dir / label_name).write_text("".join(line + "\n" for line in labels), encoding="ascii")

    if grouped:
        raise ValueError(f"Annotations reference unknown images in {split}")
    return counts


def prepare(raw, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    index = {rpc_id: i for i, rpc_id in enumerate(RPC_IDS)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rpc-") as staging:
        target = Path(staging) / "dataset"
        catalog = None
        for split in SPLITS:
            records = load_split(raw, split)
            counts = convert_split(raw, target, split, records, index)
            if catalog is None:
                catalog = {
                    item["category_id"]: {
                        "class_id": index[item["category_id"]],
                        "rpc_id": item["category_id"],
                        "model_name": f"rpc_{item['category_id']:03d}",
                        "product_name": item["name"],
                        "product_group": item["clas"],
                        "barcode": str(item["code"]),
                    }
                    for item in records["__raw_Chinese_name_df"]
                }
                if catalog.keys() != index.keys():
                    raise ValueError("RPC catalog and detection categories differ")
            for rpc_id, item in catalog.items():
                item[f"{split}_boxes"] = counts[rpc_id]
            print(f"{split}: {len(records['images']):,} images, {sum(counts.values()):,} boxes", flush=True)

        dataset_yaml = "".join(f"{split}: images/{split}\n" for split in SPLITS)
        dataset_yaml += "names:\n"
        dataset_yaml += "".join(f"  {index[rpc_id]}: rpc_{rpc_id:03d}\n" for rpc_id in RPC_IDS)
        (target / "data.yaml").write_text(dataset_yaml, encoding="ascii")
        products = [catalog[rpc_id] for rpc_id in RPC_IDS]
        (target / "products.json").write_text(
            json.dumps(products, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        target.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/rpc")
    args = parser.parse_args()
    prepare(args.raw.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
