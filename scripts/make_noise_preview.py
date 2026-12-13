"""Draws a preview grid of every noise type at every severity.

Rows: noise types. Columns: clean, mild, medium, severe.
One grid per sample image, saved to figures/noise_preview_<n>.png.

Run from the project root:
    uv run python -m scripts.make_noise_preview
"""
import glob
import os

import cv2
import numpy as np
from PIL import Image

from noise import NOISE_TYPES, SEVERITIES, build_noise, noise_seed

SAMPLE_DIR = "./CRACK500/traincrop/traincrop"  # training images only, never test
OUT_DIR = "figures"
NUM_SAMPLES = 3
TILE_W, TILE_H = 320, 180    # half of a 640x360 crop
LABEL_W, HEADER_H = 110, 34


def pick_samples(n):
    """Deterministically picks n training images with a clearly visible crack
    (2-8% crack pixels), spread across the training set."""
    paths = sorted(glob.glob(f"{SAMPLE_DIR}/*.jpg") + glob.glob(f"{SAMPLE_DIR}/*.JPG"))
    chosen = []
    step = len(paths) // n
    for start in range(0, len(paths), step):
        for path in paths[start:start + step]:
            mask = cv2.imread(os.path.splitext(path)[0] + ".png", cv2.IMREAD_GRAYSCALE)
            if mask is not None and 0.02 <= (mask > 127).mean() <= 0.08:
                chosen.append((paths.index(path), path))
                break
        if len(chosen) == n:
            break
    return chosen


def label(img, text, org, scale=0.55):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def make_grid(index, path):
    image = np.array(Image.open(path).convert("RGB"))
    cols = ("clean",) + SEVERITIES
    grid = np.full(
        (HEADER_H + TILE_H * len(NOISE_TYPES), LABEL_W + TILE_W * len(cols), 3),
        255, np.uint8,
    )

    for c, name in enumerate(cols):
        label(grid, name, (LABEL_W + c * TILE_W + 10, 24))

    for r, noise_type in enumerate(NOISE_TYPES):
        y = HEADER_H + r * TILE_H
        label(grid, noise_type, (8, y + TILE_H // 2 + 6))
        for c, severity in enumerate(cols):
            if severity == "clean":
                out = image
            else:
                seed = noise_seed(index, noise_type, severity)
                out = build_noise(noise_type, severity, seed=seed)(image=image)["image"]
            x = LABEL_W + c * TILE_W
            grid[y:y + TILE_H, x:x + TILE_W] = cv2.resize(out, (TILE_W, TILE_H))
            cv2.rectangle(grid, (x, y), (x + TILE_W - 1, y + TILE_H - 1), (255, 255, 255), 2)

    return grid


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for n, (index, path) in enumerate(pick_samples(NUM_SAMPLES), start=1):
        grid = make_grid(index, path)
        out = os.path.join(OUT_DIR, f"noise_preview_{n}.png")
        cv2.imwrite(out, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
        print(f"Saved {out}  (train image #{index}: {os.path.basename(path)})")


if __name__ == "__main__":
    main()
