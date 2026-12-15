"""Previews the random training noise (objective 3), on training images only.

1. figures/train_noise_strengths.png: each noise type at strength t = 0 (mild),
   0.5 and 1 (severe), showing the spectrum training draws from.
2. figures/train_noise_samples.png: 16 images exactly as the training loader
   would see them (about half clean, half with one random noise).

Also checks that t = 0 and t = 1 reproduce the frozen catalogue's mild and
severe levels exactly.

Run from the project root:
    uv run python -m scripts.preview_train_noise
"""
import glob
import os

import albumentations as A
import cv2
import numpy as np
from PIL import Image

from noise import NOISE_TYPES
from scripts.make_noise_preview import SAMPLE_DIR, label, pick_samples
from train_noise import TrainNoise, build_train_noise, check_endpoints

OUT_DIR = "figures"
TILE_W, TILE_H = 320, 180
LABEL_W, HEADER_H = 110, 34
STRENGTHS = ((0.0, "t=0 (mild)"), (0.5, "t=0.5"), (1.0, "t=1 (severe)"))


def strength_grid(path, seed=0):
    image = np.array(Image.open(path).convert("RGB"))
    cols = [("clean", None)] + [(name, t) for t, name in STRENGTHS]
    grid = np.full((HEADER_H + TILE_H * len(NOISE_TYPES), LABEL_W + TILE_W * len(cols), 3),
                   255, np.uint8)
    for c, (name, _) in enumerate(cols):
        label(grid, name, (LABEL_W + c * TILE_W + 10, 24))
    for r, noise_type in enumerate(NOISE_TYPES):
        y = HEADER_H + r * TILE_H
        label(grid, noise_type, (8, y + TILE_H // 2 + 6))
        for c, (_, t) in enumerate(cols):
            out = image if t is None else A.Compose(
                [build_train_noise(noise_type, t)], seed=seed)(image=image)["image"]
            x = LABEL_W + c * TILE_W
            grid[y:y + TILE_H, x:x + TILE_W] = cv2.resize(out, (TILE_W, TILE_H))
            cv2.rectangle(grid, (x, y), (x + TILE_W - 1, y + TILE_H - 1), (255, 255, 255), 2)
    return grid


def sample_grid(paths, n=16, per_row=4, seed=0):
    """What the training loader sees, with the sampled noise and strength as labels."""
    noise = TrainNoise(p=0.5, seed=seed)
    rng = np.random.default_rng(seed)
    rows = -(-n // per_row)
    grid = np.full((rows * (TILE_H + HEADER_H), per_row * TILE_W, 3), 255, np.uint8)
    for i in range(n):
        image = np.array(Image.open(paths[rng.integers(len(paths))]).convert("RGB"))
        choice = noise.sample()
        if choice is None:
            out, text = image, "clean"
        else:
            noise_type, t = choice
            out = A.Compose([build_train_noise(noise_type, t)],
                            seed=int(noise.rng.integers(2**31)))(image=image)["image"]
            text = f"{noise_type}, t={t:.2f}"
        y, x = (i // per_row) * (TILE_H + HEADER_H), (i % per_row) * TILE_W
        label(grid, text, (x + 10, y + 24))
        grid[y + HEADER_H:y + HEADER_H + TILE_H, x:x + TILE_W] = cv2.resize(out, (TILE_W, TILE_H))
    return grid


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    (_, path), = pick_samples(1)
    image = np.array(Image.open(path).convert("RGB"))
    check_endpoints(image)
    print("Check passed: t=0 and t=1 match the catalogue's mild and severe exactly.")

    out = os.path.join(OUT_DIR, "train_noise_strengths.png")
    cv2.imwrite(out, cv2.cvtColor(strength_grid(path), cv2.COLOR_RGB2BGR))
    print(f"Saved {out}  ({os.path.basename(path)})")

    paths = sorted(glob.glob(f"{SAMPLE_DIR}/*.jpg") + glob.glob(f"{SAMPLE_DIR}/*.JPG"))
    out = os.path.join(OUT_DIR, "train_noise_samples.png")
    cv2.imwrite(out, cv2.cvtColor(sample_grid(paths), cv2.COLOR_RGB2BGR))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
