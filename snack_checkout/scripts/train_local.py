"""Train the RPC detector locally on the full official training split."""
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    model = YOLO(str(ROOT / "outputs/rpc_yolo11n_init.pt"))
    model.train(
        data=str(ROOT / "data/processed/rpc/data.yaml"),
        epochs=10,
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        amp=False,
        plots=False,
        save_period=1,
        project=str(ROOT / "outputs"),
        name="rpc_local_full",
        exist_ok=False,
    )


if __name__ == "__main__":
    main()
