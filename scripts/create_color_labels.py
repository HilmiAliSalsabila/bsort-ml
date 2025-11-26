import cv2
import os
import numpy as np

IMAGES_DIR = r"D:\Data Hilmi\Lamaran Kerja\bsort-task1\data\images\sample"
LABELS_DIR = r"D:\Data Hilmi\Lamaran Kerja\bsort-task1\data\labels_original"
OUTPUT_DIR = r"D:\Data Hilmi\Lamaran Kerja\bsort-task1\data\labels_new"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def classify_color(bgr_mean):
    b, g, r = bgr_mean

    # Convert to HSV
    hsv = cv2.cvtColor(np.uint8([[bgr_mean]]), cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = hsv

    # blue hue range
    if 90 <= h <= 135:
        if v > 160:
            return 0  # light blue
        else:
            return 1  # dark blue
    else:
        return 2  # other

def process():
    for label_file in os.listdir(LABELS_DIR):
        if not label_file.endswith(".txt"):
            continue

        txt_path = os.path.join(LABELS_DIR, label_file)
        img_path = os.path.join(IMAGES_DIR, label_file.replace(".txt", ".jpg"))

        if not os.path.exists(img_path):
            print("Image not found for", txt_path)
            continue

        image = cv2.imread(img_path)
        h, w, _ = image.shape

        new_lines = []

        with open(txt_path, "r") as f:
            for line in f.readlines():
                cls, x, y, bw, bh = map(float, line.split(" "))

                # Convert YOLO → pixel
                x1 = int((x - bw/2) * w)
                y1 = int((y - bh/2) * h)
                x2 = int((x + bw/2) * w)
                y2 = int((y + bh/2) * h)

                crop = image[y1:y2, x1:x2]

                if crop.size == 0:
                    continue

                mean_color = crop.mean(axis=(0, 1))
                new_class = classify_color(mean_color)

                new_lines.append(f"{new_class} {x} {y} {bw} {bh}\n")

        # Save new YOLO label
        with open(os.path.join(OUTPUT_DIR, label_file), "w") as f:
            f.writelines(new_lines)

        print("Processed:", label_file)

process()
print("DONE ✔")
