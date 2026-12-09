"""
Download the "Duck" class from Open Images V7 (segmentation masks) and build a
YOLO-segmentation dataset:

    dataset/
        images/train  images/val
        labels/train  labels/val
        data.yaml

Only the Duck rows / masks / images are downloaded: the big annotation CSVs are
streamed and filtered, and individual mask PNGs are pulled out of the remote
mask zips with HTTP range requests (no multi-GB zip downloads).

Usage:  python download_ducks.py [--val-ratio 0.2] [--seed 42]
"""
import argparse
import csv
import io
import random
import struct
import zlib
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import requests

CLASS_ID = "/m/09ddx"  # Duck
CLASS_NAME = "duck"
OI = "https://storage.googleapis.com/openimages/v5"
IMG_URL = "https://s3.amazonaws.com/open-images-dataset/{split}/{id}.jpg"
SPLITS = {"train": "train", "validation": "validation", "test": "test"}

ROOT = Path(__file__).parent
CACHE = ROOT / "oi_cache"
OUT = ROOT / "dataset"

session = requests.Session()
session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=32))


def get(url, **kw):
    for attempt in range(5):
        try:
            r = session.get(url, timeout=60, **kw)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 4:
                raise


# ---------------------------------------------------------------- annotations
def duck_rows(split):
    """Stream the split's segmentation CSV and keep only Duck rows (cached)."""
    cache = CACHE / f"{split}-duck-segmentation.csv"
    if not cache.exists():
        url = f"{OI}/{split}-annotations-object-segmentation.csv"
        print(f"[{split}] streaming {url} ...")
        CACHE.mkdir(exist_ok=True)
        with session.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            lines = r.iter_lines()
            header = next(lines)
            kept = [header] + [l for l in lines if CLASS_ID.encode() in l]
        cache.write_bytes(b"\n".join(kept) + b"\n")
    with open(cache, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["LabelName"] == CLASS_ID]
    print(f"[{split}] {len(rows)} duck masks in {len({r['ImageID'] for r in rows})} images")
    return rows


# ---------------------------------------------------------------- remote zip
class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP range requests (enough for zipfile)."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(session.head(url, timeout=60).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        data = get(self.url, headers={"Range": f"bytes={self.pos}-{end - 1}"}).content
        self.pos += len(data)
        return data


def zip_index(url):
    """Map member name -> ZipInfo using only the zip's central directory."""
    return {i.filename: i for i in zipfile.ZipFile(HttpFile(url)).infolist()}


def fetch_member(url, info):
    """Fetch and decompress one zip member with a single range request."""
    start = info.header_offset
    end = start + 30 + len(info.filename.encode()) + 1024 + info.compress_size
    raw = get(url, headers={"Range": f"bytes={start}-{end}"}).content
    name_len, extra_len = struct.unpack("<HH", raw[26:30])
    data = raw[30 + name_len + extra_len: 30 + name_len + extra_len + info.compress_size]
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    return data


# ---------------------------------------------------------------- mask -> polygon
try:
    from ultralytics.data.converter import merge_multi_segment
except ImportError:
    merge_multi_segment = None


def mask_to_polygon(png_bytes):
    mask = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    h, w = mask.shape
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    contours = [cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
                for c in contours if cv2.contourArea(c) >= 0.0005 * h * w]
    contours = [c for c in contours if len(c) >= 3]
    if not contours:
        return None
    if len(contours) > 1 and merge_multi_segment is not None:
        poly = np.concatenate(merge_multi_segment([c.reshape(-1).tolist() for c in contours]))
    else:
        poly = max(contours, key=cv2.contourArea)
    poly = poly.reshape(-1, 2).astype(np.float64) / [w, h]
    return np.clip(poly, 0, 1).reshape(-1)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    # 1. Duck annotation rows from every Open Images split
    rows = []
    for split in SPLITS:
        for r in duck_rows(split):
            r["split"] = split
            rows.append(r)

    # 2. Mask PNGs -> YOLO polygons (grouped by the zip they live in)
    by_zip = defaultdict(list)
    for r in rows:
        by_zip[(r["split"], r["MaskPath"][0])].append(r)

    labels = defaultdict(list)  # (split, image_id) -> ["0 x y x y ...", ...]

    def process(url, info, r):
        poly = mask_to_polygon(fetch_member(url, info))
        if poly is not None:
            labels[(r["split"], r["ImageID"])].append(
                "0 " + " ".join(f"{v:.6f}" for v in poly))

    with ThreadPoolExecutor(args.workers) as pool:
        for (split, prefix), group in sorted(by_zip.items()):
            url = f"{OI}/{split}-masks/{split}-masks-{prefix}.zip"
            index = zip_index(url)
            print(f"[{split}-masks-{prefix}] extracting {len(group)} masks")
            list(pool.map(lambda r: process(url, index[r["MaskPath"]], r), group))

    # 3. Train / val split by image
    keys = sorted(labels)
    random.Random(args.seed).shuffle(keys)
    n_val = int(round(len(keys) * args.val_ratio))
    assignment = {k: ("val" if i < n_val else "train") for i, k in enumerate(keys)}

    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    # 4. Download images + write label files
    def save(key):
        split, image_id = key
        part = assignment[key]
        img_path = OUT / "images" / part / f"{image_id}.jpg"
        if not img_path.exists():
            try:
                img_path.write_bytes(get(IMG_URL.format(split=split, id=image_id)).content)
            except requests.RequestException as e:
                print(f"  skip {image_id}: {e}")
                return False
        (OUT / "labels" / part / f"{image_id}.txt").write_text("\n".join(labels[key]) + "\n")
        return True

    print(f"Downloading {len(keys)} images ...")
    with ThreadPoolExecutor(args.workers) as pool:
        ok = sum(pool.map(save, keys))

    (OUT / "data.yaml").write_text(
        f"path: {OUT.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        f"  0: {CLASS_NAME}\n")

    for part in ("train", "val"):
        n_img = len(list((OUT / "images" / part).glob("*.jpg")))
        n_obj = sum(len(p.read_text().splitlines()) for p in (OUT / "labels" / part).glob("*.txt"))
        print(f"{part}: {n_img} images, {n_obj} duck instances")
    print(f"Done ({ok}/{len(keys)} images). Dataset at {OUT}")


if __name__ == "__main__":
    main()
