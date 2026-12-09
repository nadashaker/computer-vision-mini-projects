"""Fine-tune YOLOv8n-seg on the duck dataset built by download_ducks.py.

Usage:  python train.py [--epochs 50] [--imgsz 640]
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "dataset" / "data.yaml"),
                    help="dataset YAML (written by download_ducks.py)")
    ap.add_argument("--model", default="yolov8n-seg.pt", help="starting weights; downloaded on first use")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
