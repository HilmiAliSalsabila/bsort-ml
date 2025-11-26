import os
import random
import shutil
from pathlib import Path

# Path asal dataset
IMAGE_DIR = Path("data/images/sample")
LABEL_DIR = Path("data/labels_new")  # label hasil revisi warna

# Output folders
OUTPUT_IMAGE = Path("data/images")
OUTPUT_LABEL = Path("data/labels")

splits = ["train", "val"]
for split in splits:
    (OUTPUT_IMAGE / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT_LABEL / split).mkdir(parents=True, exist_ok=True)

# Load all images
images = [f for f in IMAGE_DIR.glob("*.jpg")]

print(f"Total images found: {len(images)}")

# Shuffle dataset
random.shuffle(images)

# Ratio kecil dataset
train_split = 0.8

train_end = int(train_split * len(images))

train_files = images[:train_end]
val_files = images[train_end:]


def move_files(file_list, split):
    for img_path in file_list:
        label_path = LABEL_DIR / (img_path.stem + ".txt")

        # copy image
        shutil.copy(img_path, OUTPUT_IMAGE / split / img_path.name)

        # copy label
        if label_path.exists():
            shutil.copy(label_path, OUTPUT_LABEL / split / label_path.name)
        else:
            print(f"WARNING: Label not found for {img_path.name}")


# Move files
move_files(train_files, "train")
move_files(val_files, "val")

print("DONE ✔ Dataset split successfully!")
