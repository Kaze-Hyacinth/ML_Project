"""Train the RPC detector on a selected CUDA device with local assets."""
import argparse
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bind_gpu(index):
    """Expose only the physical GPU selected in nvidia-smi."""
    result = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-gpu=uuid", "--format=csv,noheader"],
        capture_output=True, text=True,
    )
    uuid = result.stdout.strip()
    if result.returncode or not uuid.startswith("GPU-") or "\n" in uuid:
        raise RuntimeError(f"Cannot resolve physical GPU {index}: {result.stderr.strip() or uuid}")

    # Respect any GPU restriction already set by a scheduler or the caller.
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        probe = subprocess.run(
            [sys.executable, "-c", "import torch; "
             "print(*(torch.cuda.get_device_properties(i).uuid for i in range(torch.cuda.device_count())))"],
            check=True, capture_output=True, text=True,
        )
        if uuid[4:].lower() not in probe.stdout.lower().split():
            raise RuntimeError(f"Physical GPU {index} is outside CUDA_VISIBLE_DEVICES.")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    return uuid


def keep_validation_on_selected_gpu(trainer):
    # The final standalone validation calls select_device again. Leave the UUID
    # mask intact instead of letting Ultralytics reinterpret it as a device list.
    trainer.validator.args.device = trainer.device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Physical GPU index from nvidia-smi (default: 0)")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--resume", type=Path, help="Resume from a training checkpoint, usually weights/last.pt")
    checkpoint.add_argument("--weights", type=Path, help="Initial model weights for a new training run")
    parser.add_argument("--data", type=Path, help="Dataset YAML. On resume, use the checkpoint dataset by default.")
    parser.add_argument("--batch", type=int, help="Batch size (new run default: 4)")
    parser.add_argument("--epochs", type=int, help="Total epochs (new run default: 50)")
    parser.add_argument("--patience", type=int, help="Early stopping patience (new run default: 10)")
    parser.add_argument("--imgsz", type=int, help="Image size (new run default: 640)")
    parser.add_argument("--workers", type=int, help="Data loader workers (new run default: 0)")
    parser.add_argument("--name", help="Run name (new run default: rpc_train)")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    if args.device < 0:
        parser.error("--device must be a non-negative physical GPU index.")
    if args.resume and (args.no_amp or any(
        value is not None for value in (args.epochs, args.patience, args.workers, args.name)
    )):
        parser.error("--resume keeps checkpoint settings; only --device, --batch, --imgsz and the --data path can be overridden.")

    weights = (args.resume or args.weights or ROOT / "outputs/rpc_yolo11n_init.pt").resolve()
    data = args.data.resolve() if args.data else ROOT / "data/processed/rpc/data.yaml"
    for path in (weights,) if args.resume and not args.data else (weights, data):
        if not path.is_file():
            raise FileNotFoundError(f"Required local asset missing: {path}")
    uuid = bind_gpu(args.device)
    config = ROOT / "offline/runtime"
    config.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(config)
    os.environ["MPLCONFIGDIR"] = str(config)

    import matplotlib
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import USER_CONFIG_DIR

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"Expected one CUDA device after selecting physical GPU {args.device}.")
    gpu = torch.cuda.get_device_properties(0)
    if f"GPU-{gpu.uuid}".lower() != uuid.lower():
        raise RuntimeError(f"CUDA GPU UUID {gpu.uuid} does not match selected GPU {uuid}.")

    font = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    shutil.copyfile(font, USER_CONFIG_DIR / "Arial.ttf")
    os.chdir(ROOT / "offline")

    model = YOLO(str(weights))
    from ultralytics.models.yolo.detect import DetectionTrainer

    class RPCTrainer(DetectionTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if isinstance(cfg, dict) and cfg.get("rpc_retained_classifier"):
                if weights is None or weights.model[-1].nc != self.data["nc"]:
                    raise ValueError("Retained RPC classifier requires matching checkpoint weights.")
                # Rebuilding the stock head at nc=20 would shrink its hidden classifier.
                model = deepcopy(weights).float()
                if hasattr(model, "criterion"):
                    del model.criterion
                for parameter in model.parameters():
                    parameter.requires_grad_(True)
                return model
            return super().get_model(cfg, weights, verbose)

    if not args.resume:
        from ultralytics.utils import YAML

        dataset_names = YAML.load(data)["names"]
        if isinstance(dataset_names, list):
            dataset_names = dict(enumerate(dataset_names))
        if model.names != dataset_names:
            raise ValueError("Initial weights and dataset class names do not match.")
        print(f"New training run using weights: {weights}", flush=True)
    model.add_callback("on_train_start", keep_validation_on_selected_gpu)
    amp = not args.no_amp
    if args.resume:
        state = model.ckpt
        completed = state.get("epoch", -1) + 1
        saved_args = state.get("train_args") or {}
        if completed <= 0 or state.get("optimizer") is None or completed >= saved_args.get("epochs", 0):
            raise ValueError(f"No resumable training state in {weights}. Use last.pt from an unfinished run.")
        amp = saved_args.get("amp", True)
        if not args.data:
            saved_data = str(saved_args.get("data", "")).replace("\\", "/")
            data = Path(saved_data)
            if not data.is_file() and "/data/processed/" in saved_data:
                data = ROOT / "data/processed" / saved_data.rsplit("/data/processed/", 1)[1]
            if not data.is_file():
                raise FileNotFoundError("Checkpoint dataset YAML not found; pass its local path with --data.")
            data = data.resolve()
    if amp and not Path("yolo11n.pt").is_file():
        raise FileNotFoundError("Missing offline/yolo11n.pt for the AMP check.")
    print(f"Physical GPU {args.device}: {gpu.name} ({uuid}), CUDA index 0", flush=True)

    # An empty device argument keeps the single-GPU UUID mask set before torch was loaded.
    if args.resume:
        class RPCResumeTrainer(RPCTrainer):
            def check_resume(self, overrides):
                super().check_resume(overrides)
                self.args.data = str(data)
                # A copied checkpoint may contain an absolute path from another host.
                self.args.save_dir = str(weights.parent.parent)

        if weights.parent.name != "weights":
            raise ValueError("--resume expects a checkpoint inside the run's weights directory.")
        overrides = {key: value for key, value in (("batch", args.batch), ("imgsz", args.imgsz))
                     if value is not None}
        model.train(trainer=RPCResumeTrainer, resume=True, device="", **overrides)
        return

    model.train(
        trainer=RPCTrainer,
        data=str(data), device="", epochs=args.epochs if args.epochs is not None else 50,
        patience=args.patience if args.patience is not None else 10,
        imgsz=args.imgsz if args.imgsz is not None else 640,
        batch=args.batch if args.batch is not None else 4,
        workers=args.workers if args.workers is not None else 0, amp=amp,
        cache=False, project=str(ROOT / "outputs"), name=args.name or "rpc_train",
        save_period=1, exist_ok=False,
    )


if __name__ == "__main__":
    main()
