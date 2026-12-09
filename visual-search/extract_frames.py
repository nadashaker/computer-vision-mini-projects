"""Sample a video: save one frame every few seconds as a JPEG, ready to be searched.

Usage:  python extract_frames.py path/to/video.mp4 [--every 2] [--out frames]
"""
import argparse
import os

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--every", type=float, default=2, help="seconds between saved frames")
    ap.add_argument("--out", default="frames")
    args = ap.parse_args()

    vid = cv2.VideoCapture(args.video)
    fps = int(vid.get(cv2.CAP_PROP_FPS)) or 30
    frame_interval = max(1, int(fps * args.every))
    os.makedirs(args.out, exist_ok=True)

    current_frame = saved = 0
    while True:
        success, frame = vid.read()
        if not success:
            break
        if current_frame % frame_interval == 0:
            cv2.imwrite(os.path.join(args.out, f"frame{saved}.jpg"), frame)
            saved += 1
        current_frame += 1

    vid.release()
    print(f"saved {saved} frames to {args.out}")


if __name__ == "__main__":
    main()
