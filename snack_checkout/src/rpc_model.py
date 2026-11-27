"""Build an Ultralytics-compatible RPC detector without training."""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "outputs/yolo11n-coco.pt")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/rpc_yolo11n_init.pt")
    parser.add_argument("--ids", type=int, nargs="+", default=range(1, 201),
                        help="Ordered original RPC category IDs. Default: all 200.")
    args = parser.parse_args()
    if args.output.resolve() == args.weights.resolve():
        parser.error("Choose an output different from the source checkpoint.")
    torch.manual_seed(42)
    model = build_model(args.weights, args.ids)
    checkpoint = {"model": model, "epoch": -1, "version": ultralytics.__version__,
                  "train_args": {"task": "detect"}, "rpc_category_ids": list(args.ids)}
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
