"""Track objects in a video with YOLOv8 and show the tracked boxes live.

Usage:  python track.py path/to/video.mp4 [--model yolov8n.pt] [--max-height 800]
Press q to quit.
"""
import argparse

import cv2
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="path to a video file (or a webcam index such as 0)")
    ap.add_argument("--model", default="yolov8n.pt", help="YOLOv8 weights; downloaded on first use")
    ap.add_argument("--max-height", type=int, default=800, help="resize the display to fit the screen")
    args = ap.parse_args()

    model = YOLO(args.model)
    source = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(source)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # detect and track objects; persist=True keeps track IDs between frames
        results = model.track(frame, persist=True)
        frame_ = results[0].plot()

        # resize for display so it fits on screen (keeps aspect ratio)
        h, w = frame_.shape[:2]
        if h > args.max_height:
            scale = args.max_height / h
            frame_ = cv2.resize(frame_, (int(w * scale), args.max_height))

        cv2.imshow("YOLOv8 Tracking", frame_)
        if cv2.waitKey(25) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
