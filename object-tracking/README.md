# Object tracking with YOLOv8

Detects and tracks objects in a video with YOLOv8n and Ultralytics' built-in tracker.
Each object keeps the same ID from frame to frame, and the annotated video is shown live.

```bash
python track.py path/to/video.mp4
python track.py 0                      # webcam
python track.py video.mp4 --model yolov8s.pt
```

The YOLOv8 weights are downloaded automatically on first use. Press `q` to quit.
Any video works; free stock footage of streets or crowds shows tracking well.

Install: `pip install -r requirements.txt` (in this folder), or the repository's top-level `requirements.txt`.
