"""Contact sheets of the 118 labelled CFD photos, for tagging them by hand
(clean / shadow / stain, DECISIONS G1). Photos only: no labels, no predictions.

Writes figures/cfd_contact_{1..4}.png (30 numbered thumbnails per page) and, if it
does not exist yet, data/cfd_tags.csv with every photo tagged "clean", so only the
shadow and stain photos need changing.

Run from the project root:
    uv run python -m scripts.make_cfd_contact_sheets
"""
import csv
import glob
import os

import cv2
import numpy as np
from PIL import Image

CFD_DIR = "CFD"
OUT_DIR = "figures"
TAGS_PATH = os.path.join("data", "cfd_tags.csv")
COLS, ROWS = 6, 5
THUMB_W, THUMB_H, GAP = 320, 213, 8


def labelled_names():
    return sorted(os.path.splitext(os.path.basename(p))[0]
                  for p in glob.glob(os.path.join(CFD_DIR, "groundTruth", "*.mat")))


def thumb(name):
    img = np.array(Image.open(os.path.join(CFD_DIR, "image", f"{name}.jpg")).convert("RGB"))
    img = cv2.resize(img, (THUMB_W, THUMB_H), interpolation=cv2.INTER_AREA)
    cv2.rectangle(img, (0, 0), (70, 34), (255, 255, 255), -1)
    cv2.putText(img, name, (6, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return img


def main():
    names = labelled_names()
    per_page = COLS * ROWS
    for page, start in enumerate(range(0, len(names), per_page), 1):
        sheet = np.full((ROWS * (THUMB_H + GAP) + GAP, COLS * (THUMB_W + GAP) + GAP, 3),
                        255, np.uint8)
        for k, name in enumerate(names[start:start + per_page]):
            r, c = divmod(k, COLS)
            y, x = GAP + r * (THUMB_H + GAP), GAP + c * (THUMB_W + GAP)
            sheet[y:y + THUMB_H, x:x + THUMB_W] = thumb(name)
        path = os.path.join(OUT_DIR, f"cfd_contact_{page}.png")
        Image.fromarray(sheet).save(path)
        print(f"Saved {path}")

    if not os.path.exists(TAGS_PATH):
        os.makedirs(os.path.dirname(TAGS_PATH), exist_ok=True)
        with open(TAGS_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image", "tag"])
            writer.writerows([n, "clean"] for n in names)
        print(f"Saved {TAGS_PATH} ({len(names)} photos, all 'clean' to start)")


if __name__ == "__main__":
    main()
