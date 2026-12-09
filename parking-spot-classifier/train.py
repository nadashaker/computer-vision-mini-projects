"""Classify parking-spot crops as empty / not_empty with an SVM tuned by grid search.

Usage:  python train.py path/to/clf-data [--out model.p]

The folder must contain empty/ and not_empty/. File names carry the parking-spot id
after the first underscore (e.g. 00000000_00000161.jpg): the train/test split and the
cross-validation folds are grouped by spot, so the same spot never appears on both
sides and the score is not inflated.
"""
import argparse
import os
import pickle

import numpy as np
from skimage.io import imread
from skimage.transform import resize
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CATEGORIES = ["empty", "not_empty"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_dir")
    ap.add_argument("--out", default="model.p")
    args = ap.parse_args()

    # prepare the data: 15x15 pixels, flattened
    data, labels, groups = [], [], []
    for category_idx, category in enumerate(CATEGORIES):
        for file in os.listdir(os.path.join(args.input_dir, category)):
            img = imread(os.path.join(args.input_dir, category, file))
            data.append(resize(img, (15, 15)).flatten())
            labels.append(category_idx)
            groups.append(file.split("_")[1])  # parking-spot id

    data, labels, groups = np.asarray(data), np.asarray(labels), np.asarray(groups)
    print("images:", len(data), "| class counts:", np.bincount(labels))

    # train/test split grouped by parking spot
    train_idx, test_idx = next(GroupShuffleSplit(test_size=0.2, random_state=42).split(data, labels, groups))
    x_train, x_test = data[train_idx], data[test_idx]
    y_train, y_test = labels[train_idx], labels[test_idx]

    # scaler + SVM, grid search over gamma and C with grouped cross-validation
    parameters = [{"svc__gamma": [0.01, 0.001, 0.0001], "svc__C": [1, 10, 100, 1000]}]
    grid_search = GridSearchCV(make_pipeline(StandardScaler(), SVC()), parameters, cv=GroupKFold(n_splits=5))
    grid_search.fit(x_train, y_train, groups=groups[train_idx])

    best = grid_search.best_estimator_
    y_pred = best.predict(x_test)
    print("best parameters:", grid_search.best_params_)
    print(classification_report(y_test, y_pred, target_names=CATEGORIES))
    print("confusion matrix:\n", confusion_matrix(y_test, y_pred))
    print("accuracy: {:.2f}%".format(accuracy_score(y_test, y_pred) * 100))

    with open(args.out, "wb") as f:
        pickle.dump(best, f)


if __name__ == "__main__":
    main()
