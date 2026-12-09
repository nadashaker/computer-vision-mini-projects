"""Split a flat folder of weather images into train/<class> and val/<class>.

The class is the file-name prefix, e.g. "cloudy12.jpg" -> "cloudy".

Usage:  python split_dataset.py path/to/images [--val-ratio 0.2] [--seed 42]
"""
import argparse
import os
import random
import re
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", help="folder holding the images (train/ and val/ are created inside it)")
    ap.add_argument("--val-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    images_by_class = {}
    for file_name in os.listdir(args.data_dir):
        file_path = os.path.join(args.data_dir, file_name)
        if not os.path.isfile(file_path):
            continue
        match = re.match(r"([a-zA-Z]+)\d+\.(jpg|jpeg|png)$", file_name, re.IGNORECASE)
        if not match:
            continue
        category = match.group(1).lower()
        images_by_class.setdefault(category, []).append(file_name)

    for category, file_names in images_by_class.items():
        random.shuffle(file_names)
        num_val = int(len(file_names) * args.val_ratio)
        splits = {"val": file_names[:num_val], "train": file_names[num_val:]}

        for split, split_files in splits.items():
            target_dir = os.path.join(args.data_dir, split, category)
            os.makedirs(target_dir, exist_ok=True)
            for file_name in split_files:
                shutil.copy2(os.path.join(args.data_dir, file_name), os.path.join(target_dir, file_name))

        print(f"{category}: {len(splits['train'])} train, {len(splits['val'])} val")


if __name__ == "__main__":
    main()
