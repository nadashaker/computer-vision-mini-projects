"""Search a folder of images by text description, in the browser.

Uses Ultralytics' semantic image search: every image is embedded with CLIP once
(cached as embeddings.npy / paths.npy), and a text query is matched to the images
by cosine similarity.

Usage:  python search_app.py frames [--device cpu]
Then open http://127.0.0.1:5000 and type a description, e.g. "a person carrying a red bag".
"""
import argparse

from ultralytics import solutions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", help="folder of images to search (e.g. the output of extract_frames.py)")
    ap.add_argument("--device", default="cpu", help="cpu, or 0 for the first GPU")
    args = ap.parse_args()

    app = solutions.SearchApp(data=args.images, device=args.device)
    app.run(debug=False)


if __name__ == "__main__":
    main()
