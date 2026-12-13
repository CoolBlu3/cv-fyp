"""Checks whether severe 'dark' noise still leaves cracks visible (DECISIONS E5).

Compares gamma settings on training images only: saves a side-by-side figure
(figures/dark_severity_compare.png) and prints, per setting, mean brightness and
crack contrast (road just around the crack minus the crack, grayscale 0-255).

Run from the project root:
    uv run python -m scripts.check_dark_severity
"""
import glob, os
import cv2, numpy as np
from PIL import Image
from noise import _exposure
from scripts.make_noise_preview import pick_samples, label, SAMPLE_DIR

COLS = [("clean", None), ("medium 2.2", 2.2), ("severe 3.0 (now)", 3.0), ("try 2.6", 2.6), ("try 2.4", 2.4)]
TW, TH, LW, HH = 400, 225, 70, 34

def contrast(img, mask):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    crack = mask > 127
    ring = cv2.dilate(crack.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool) & ~crack
    return g[ring].mean() - g[crack].mean(), g.mean()

samples = pick_samples(3)
grid = np.full((HH + TH * 3, LW + TW * len(COLS), 3), 255, np.uint8)
for c, (name, _) in enumerate(COLS):
    label(grid, name, (LW + c * TW + 10, 24))
for r, (idx, path) in enumerate(samples):
    img = np.array(Image.open(path).convert("RGB"))
    label(grid, f"#{idx}", (8, HH + r * TH + TH // 2))
    for c, (name, g) in enumerate(COLS):
        out = img if g is None else _exposure(g)(image=img)["image"]
        x, y = LW + c * TW, HH + r * TH
        grid[y:y+TH, x:x+TW] = cv2.resize(out, (TW, TH))
        cv2.rectangle(grid, (x, y), (x+TW-1, y+TH-1), (255,255,255), 2)
os.makedirs("figures", exist_ok=True)
cv2.imwrite("figures/dark_severity_compare.png", cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))

# numbers over a spread of training images
paths = sorted(glob.glob(f"{SAMPLE_DIR}/*.jpg") + glob.glob(f"{SAMPLE_DIR}/*.JPG"))[::10]
res = {n: [] for n, _ in COLS}
for p in paths:
    m = cv2.imread(os.path.splitext(p)[0] + ".png", cv2.IMREAD_GRAYSCALE)
    if m is None or (m > 127).sum() < 50: continue
    img = np.array(Image.open(p).convert("RGB"))
    for name, g in COLS:
        out = img if g is None else _exposure(g)(image=img)["image"]
        res[name].append(contrast(out, m))
print(f"{len(res['clean'])} training images (every 10th)")
print(f"{'setting':18s} {'mean brightness':>16s} {'crack contrast':>15s} {'% imgs contrast>=5':>19s}")
for name, _ in COLS:
    a = np.array(res[name])
    print(f"{name:18s} {a[:,1].mean():16.1f} {np.median(a[:,0]):15.1f} {100*(a[:,0]>=5).mean():18.0f}%")
