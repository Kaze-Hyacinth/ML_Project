"""Build an Ultralytics-compatible RPC detector without training."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

ROOT = Path(__file__).resolve().parents[1]


def build_model(weights, category_ids):
    ids = list(category_ids)
    if not ids or len(ids) != len(set(ids)) or any(not 1 <= i <= 200 for i in ids):
        raise ValueError("Choose distinct RPC category IDs between 1 and 200.")
    if not weights.is_file():
        raise FileNotFoundError(f"Missing COCO checkpoint: {weights}")
    source = YOLO(str(weights)).model
    if source.yaml.get("scale") != "n" or source.model[-1].nc != 80:
        raise ValueError("Expected the official COCO YOLO11n detection checkpoint.")

    config = deepcopy(source.yaml)
    target = DetectionModel(config, nc=len(ids), verbose=False)
    # COCO class logits have different meanings even if the subset has 80 classes.
    head = target.model[-1]
    logits = {id(parameter) for branch in head.cv3 for parameter in branch[-1].parameters()}
    excluded = {name for name, parameter in target.named_parameters() if id(parameter) in logits}
    state = target.state_dict()
    shared = {key: value for key, value in source.state_dict().items()
              if key in state and key not in excluded and state[key].shape == value.shape}
    target.load_state_dict(shared, strict=False)
    target.names = {index: f"rpc_{rpc_id:03d}" for index, rpc_id in enumerate(ids)}
    print(f"Transferred {len(shared)}/{len(state)} state tensors from COCO.")
    return target.eval()


def subset_rpc_model(weights, category_ids):
    """Keep the native classifier widths and select the requested RPC logits."""
    model = YOLO(str(weights)).model
    head = model.model[-1]
    ids = list(category_ids)
    if (not ids or any(type(i) is not int or not 1 <= i <= 200 for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("Choose distinct RPC category IDs between 1 and 200.")
    if head.nc != 200 or getattr(head, "end2end", False) or set(model.names.values()) != {
        f"rpc_{i:03d}" for i in range(1, 201)
    }:
        raise ValueError("Expected a 200-class RPC detection checkpoint.")
    by_name = {name: index for index, name in model.names.items()}
    names = {i: f"rpc_{rpc_id:03d}" for i, rpc_id in enumerate(ids)}
    rows = [by_name[name] for name in names.values()]
    for branch in head.cv3:
        logits = branch[-1]
        reduced = torch.nn.Conv2d(logits.in_channels, len(ids), 1).to(logits.weight)
        with torch.no_grad():
            reduced.weight.copy_(logits.weight[rows])
            reduced.bias.copy_(logits.bias[rows])
        branch[-1] = reduced
    head.nc = len(ids)
    head.no = head.nc + 4 * head.reg_max
    model.yaml.update(nc=head.nc, rpc_retained_classifier=True)
    model.names = names
    if hasattr(model, "criterion"):
        del model.criterion
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "outputs/yolo11n-coco.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/rpc_yolo11n_init.pt")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--ids", type=int, nargs="+",
                        help="Ordered original RPC category IDs. Default: all 200.")
    selection.add_argument("--sku-list", type=Path, help="JSON list of original RPC IDs in output order")
    parser.add_argument("--from-rpc", action="store_true", help="Extract a subset from a trained 200-class RPC checkpoint")
    args = parser.parse_args()
    if args.output.resolve() == args.weights.resolve():
        parser.error("Choose an output different from the source checkpoint.")
    torch.manual_seed(42)
    ids = json.loads(args.sku_list.read_text(encoding="utf-8-sig")) if args.sku_list else (args.ids or list(range(1, 201)))
    model = subset_rpc_model(args.weights, ids) if args.from_rpc else build_model(args.weights, ids)
    checkpoint = {"model": model, "epoch": -1, "version": ultralytics.__version__,
                  "train_args": {"task": "detect"}, "rpc_category_ids": ids}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, suffix=".pt", delete=False) as file:
        temp = Path(file.name)
    try:
        torch.save(checkpoint, temp)
        temp.replace(args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Saved {len(model.names)}-class detector: {args.output}")


if __name__ == "__main__":
    main()
