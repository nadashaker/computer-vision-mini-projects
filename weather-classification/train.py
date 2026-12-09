"""Weather image classification: CNN feature embeddings (img2vec, ResNet-18) + a random forest.

Usage:  python train.py path/to/images [--out model.pkl]
The folder must contain train/<class>/ and val/<class>/ (see split_dataset.py).
"""
import argparse
import os
import pickle

from img2vec_pytorch import Img2Vec
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_split(img2vec, split_dir):
    """Embed every image of a split; the class is the sub-folder name."""
    features, labels = [], []
    for category in sorted(os.listdir(split_dir)):
        for name in os.listdir(os.path.join(split_dir, category)):
            img = Image.open(os.path.join(split_dir, category, name)).convert("RGB")
            features.append(img2vec.get_vec(img))
            labels.append(category)
    return features, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", help="folder with train/ and val/ sub-folders")
    ap.add_argument("--out", default="model.pkl")
    args = ap.parse_args()

    img2vec = Img2Vec()
    x_train, y_train = load_split(img2vec, os.path.join(args.data_dir, "train"))
    x_val, y_val = load_split(img2vec, os.path.join(args.data_dir, "val"))

    model = RandomForestClassifier()
    model.fit(x_train, y_train)

    y_pred = model.predict(x_val)
    print(classification_report(y_val, y_pred))
    print("confusion matrix:\n", confusion_matrix(y_val, y_pred))
    print("accuracy:", accuracy_score(y_val, y_pred))

    with open(args.out, "wb") as f:
        pickle.dump(model, f)


if __name__ == "__main__":
    main()
