# Live instance segmentation

Runs YOLOv8n-seg on every frame of a webcam or video and shows the masks and boxes live.
Every few seconds it also saves an annotated frame. Sampling a stream like this was the first step
toward indexing CCTV footage in Lost & Found.

```bash
python segment.py 0                                  # webcam
python segment.py path/to/video.mp4 --every 2 --out frames
python segment.py video.mp4 --every 0                # just watch, save nothing
```

The YOLOv8-seg weights are downloaded automatically on first use. Press `q` to quit.

Install: `pip install -r requirements.txt` (in this folder), or the repository's top-level `requirements.txt`.
