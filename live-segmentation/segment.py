"""Real-time instance segmentation with YOLOv8-seg on a webcam or a video.

Shows the segmented frames live and saves one annotated frame every few seconds.

Usage:  python segment.py 0                         # webcam
        python segment.py path/to/video.mp4 --every 2 --out frames
Press q to quit.
"""
import argparse
import os

import cv2
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="webcam index (e.g. 0) or a video file")
    ap.add_argument("--model", default="yolov8n-seg.pt", help="YOLOv8-seg weights; downloaded on first use")
    ap.add_argument("--every", type=float, default=2, help="save one annotated frame every N seconds (0 = never)")
    ap.add_argument("--out", default="frames", help="folder for the saved frames")
    args = ap.parse_args()

    model = YOLO(args.model)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    frame_interval = max(1, int(fps * args.every)) if args.every > 0 else 0
    if frame_interval:
        os.makedirs(args.out, exist_ok=True)

    current_frame = saved = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        annotated = model(frame, verbose=False)[0].plot()
        cv2.imshow("YOLOv8 Segmentation", annotated)

        if frame_interval and current_frame % frame_interval == 0:
            cv2.imwrite(os.path.join(args.out, f"frame{saved}.jpg"), annotated)
            saved += 1
        current_frame += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    if frame_interval:
        print(f"saved {saved} frames to {args.out}")


if __name__ == "__main__":
    main()
