"""Predict the weather in one image with the model saved by train.py.

Usage:  python infer.py path/to/image.jpg [--model model.pkl]
"""
import argparse
import pickle

from img2vec_pytorch import Img2Vec
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="model.pkl")
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        model = pickle.load(f)

    img = Image.open(args.image).convert("RGB")
    features = Img2Vec().get_vec(img)
    print(model.predict([features])[0])


if __name__ == "__main__":
    main()
