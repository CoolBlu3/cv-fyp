"""Checks whether each noise type and severity still leaves cracks visible
(DECISIONS E5). Training images only (every 10th), never test.

For each image, compares the crack with the road just around it (a 7-pixel ring),
in grayscale 0-255:
  contrast = mean(ring) - mean(crack)       how much darker the crack is
  CNR      = contrast / std(ring)            contrast-to-noise ratio: contrast
                                             relative to how busy the road around
                                             it looks (catches grain, which leaves
                                             the mean contrast unchanged)
Prints, per noise type and severity: median contrast, median CNR as % of clean,
and the % of images where the crack is still darker than the road by >= 5 levels.

Run from the project root:
    uv run python -m scripts.check_noise_contrast
"""
import glob
import os

import cv2
import numpy as np
from PIL import Image

from noise import NOISE_TYPES, SEVERITIES, build_noise, noise_seed

SAMPLE_DIR = "./CRACK500/traincrop/traincrop"  # training images only, never test
EVERY = 10
MIN_CONTRAST = 5


def measure(img, crack):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ring = cv2.dilate(crack.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~crack
    contrast = g[ring].mean() - g[crack].mean()
    return contrast, contrast / (g[ring].std() + 1e-6)


def main():
    paths = sorted(glob.glob(f"{SAMPLE_DIR}/*.jpg") + glob.glob(f"{SAMPLE_DIR}/*.JPG"))
    samples = []
    for index in range(0, len(paths), EVERY):
        mask = cv2.imread(os.path.splitext(paths[index])[0] + ".png", cv2.IMREAD_GRAYSCALE)
        if mask is not None and (mask > 127).sum() >= 50:
            samples.append((index, paths[index], mask > 127))

    rows = {("clean", ""): []}
    for noise_type in NOISE_TYPES:
        for severity in SEVERITIES:
            rows[(noise_type, severity)] = []

    for index, path, crack in samples:
        image = np.array(Image.open(path).convert("RGB"))
        rows[("clean", "")].append(measure(image, crack))
        for noise_type in NOISE_TYPES:
            for severity in SEVERITIES:
                seed = noise_seed(index, noise_type, severity)
                out = build_noise(noise_type, severity, seed=seed)(image=image)["image"]
                rows[(noise_type, severity)].append(measure(out, crack))

    clean = np.array(rows[("clean", "")])
    clean_cnr = np.median(clean[:, 1])
    print(f"{len(samples)} training images (every {EVERY}th)\n")
    print(f"{'noise':8s} {'level':7s} {'contrast':>9s} {'CNR % of clean':>15s} "
          f"{'crack visible':>14s}")
    for (noise_type, severity), values in rows.items():
        a = np.array(values)
        print(f"{noise_type:8s} {severity:7s} {np.median(a[:, 0]):9.1f} "
              f"{100 * np.median(a[:, 1]) / clean_cnr:14.0f}% "
              f"{100 * (a[:, 0] >= MIN_CONTRAST).mean():13.0f}%")
        if severity == "severe":
            print()


if __name__ == "__main__":
    main()
