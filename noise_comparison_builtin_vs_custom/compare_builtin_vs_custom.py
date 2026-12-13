"""Figure: why shadows and stains use custom transforms instead of Albumentations
built-ins.

Rows (top to bottom):
  1. RandomShadow  (Albumentations built-in)  -> hard-edged, spiky triangles
  2. SoftShadows   (custom, OpenCV)           -> soft-edged, realistic shadows
  3. Spatter mud   (Albumentations built-in)  -> dirt on the LENS: speckle / tint
  4. Spatter rain  (Albumentations built-in)  -> water on the LENS: bright speckle
  5. Stains        (custom, OpenCV)           -> distinct oil spots on the ROAD
Columns: clean, mild, medium, severe.

Uses a TRAINING image only (never test). Run from the project root:
    uv run noise_comparison_builtin_vs_custom/compare_builtin_vs_custom.py
"""
import glob
import os
import sys

import albumentations as A
import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from noise import SEVERITIES, build_noise, noise_seed  # noqa: E402

TRAIN_DIR = os.path.join(ROOT, "CRACK500", "traincrop", "traincrop")
IMAGE_INDEX = 632            # training image with a visible crack on smooth asphalt
OUT_PATH = os.path.join(HERE, "builtin_vs_custom.png")
TILE_W, TILE_H = 320, 180
LABEL_W, HEADER_H = 230, 34


def random_shadow(n, intensity):
    return A.RandomShadow(shadow_roi=(0, 0, 1, 1), num_shadows_limit=(n, n),
                          shadow_dimension=5, shadow_intensity_range=(intensity, intensity), p=1.0)


def spatter(mode, threshold, intensity):
    return A.Spatter(mode=mode, cutout_threshold=(threshold, threshold),
                     intensity=(intensity, intensity), p=1.0)


# Built-in rows use parameters matched to the custom severities as closely as
# their options allow (more shapes / darker / more coverage at each level).
ROWS = [
    ("RandomShadow (built-in)", [random_shadow(1, 0.3), random_shadow(2, 0.5), random_shadow(3, 0.7)]),
    ("SoftShadows (custom)",    "shadow"),
    ("Spatter mud (built-in)",  [spatter("mud", 0.72, 0.4), spatter("mud", 0.68, 0.6), spatter("mud", 0.62, 0.8)]),
    ("Spatter rain (built-in)", [spatter("rain", 0.72, 0.4), spatter("rain", 0.68, 0.6), spatter("rain", 0.62, 0.8)]),
    ("Stains (custom)",         "stain"),
]


def text(img, s, org, scale=0.5):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def main():
    paths = sorted(glob.glob(f"{TRAIN_DIR}/*.jpg") + glob.glob(f"{TRAIN_DIR}/*.JPG"))
    path = paths[IMAGE_INDEX]
    image = np.array(Image.open(path).convert("RGB"))

    cols = ("clean",) + SEVERITIES
    grid = np.full((HEADER_H + TILE_H * len(ROWS), LABEL_W + TILE_W * len(cols), 3), 255, np.uint8)
    for c, name in enumerate(cols):
        text(grid, name, (LABEL_W + c * TILE_W + 10, 24), 0.55)

    for r, (name, spec) in enumerate(ROWS):
        y = HEADER_H + r * TILE_H
        text(grid, name, (8, y + TILE_H // 2 + 5))
        for c in range(len(cols)):
            if c == 0:
                out = image
            elif isinstance(spec, str):   # custom transform from noise.py
                sev = SEVERITIES[c - 1]
                out = build_noise(spec, sev, seed=noise_seed(IMAGE_INDEX, spec, sev))(image=image)["image"]
            else:                         # Albumentations built-in, seeded
                out = A.Compose([spec[c - 1]], seed=IMAGE_INDEX * 10 + c)(image=image)["image"]
            x = LABEL_W + c * TILE_W
            grid[y:y + TILE_H, x:x + TILE_W] = cv2.resize(out, (TILE_W, TILE_H))
            cv2.rectangle(grid, (x, y), (x + TILE_W - 1, y + TILE_H - 1), (255, 255, 255), 2)

    cv2.imwrite(OUT_PATH, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"Saved {OUT_PATH}  (train image #{IMAGE_INDEX}: {os.path.basename(path)})")


if __name__ == "__main__":
    main()
