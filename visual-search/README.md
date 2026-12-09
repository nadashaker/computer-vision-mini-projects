# Visual search: find video frames by text description

The first prototype of the idea behind Lost & Found: describe what you are looking for in words and
get back the video frames that match.

1. **Sample the video** into still frames (one every 2 seconds by default):

   ```bash
   python extract_frames.py path/to/video.mp4 --every 2 --out frames
   ```

2. **Search the frames** in the browser:

   ```bash
   python search_app.py frames
   ```

   Open http://127.0.0.1:5000 and type a description such as "a person carrying a red bag".

How it works: Ultralytics' semantic search embeds every frame with CLIP once (cached as `embeddings.npy`
and `paths.npy`; delete them after changing the images), embeds the text query the same way, and ranks the
frames by cosine similarity. CLIP places images and text in the same embedding space, so no labels are needed.

Install: `pip install -r requirements.txt` (in this folder), or the repository's top-level `requirements.txt`.
