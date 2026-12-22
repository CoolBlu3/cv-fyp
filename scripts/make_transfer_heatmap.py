"""Heatmap of noise transfer (leave-one-out and grain-only, DECISIONS F5/F6).

Rows: how the U-Net was trained (no noise, all 6 minus one type, grain only, all 6).
Columns: the noise type it was tested on, at the severe level.
Colour and number: test IoU. Outlined cells are noise types the model never saw
in training, so the outlines on the leave-one-out rows are the unseen-type result.

Every row is seed 42, so all cells are like for like (the 3-seed blur-left-out mean,
0.470 +/- 0.036, is in CHANGELOG). Reads only the saved runs/*/noise_eval_test.json,
so it never touches the test images.

Run from the project root:
    uv run python -m scripts.make_transfer_heatmap
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from noise import NOISE_TYPES

OUT_PATH = os.path.join("figures", "transfer_heatmap.png")
SEVERITY = "severe"
SUFFIX = "geom_imagenet_cosine_seed42"

# (row label, run name, noise types seen in training)
ROWS = (
    [("No noise", SUFFIX, set())]
    + [(f"All but {t}", f"noisy_no{t}_{SUFFIX}", set(NOISE_TYPES) - {t})
       for t in NOISE_TYPES]
    + [("Grain only", f"noisy_onlygrain_{SUFFIX}", {"grain"}),
       ("All 6", f"noisy_{SUFFIX}", set(NOISE_TYPES))]
)

# One-hue sequential ramp, light (low IoU) to dark (high IoU)
RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT_DARK, TEXT_LIGHT, GRID = "#1a1a1a", "#ffffff", "#ffffff"
UNSEEN = "#d64545"


def load(run):
    with open(os.path.join("runs", run, "noise_eval_test.json")) as f:
        return json.load(f)["results"]


def main():
    iou = np.array([[load(run)[f"{t}/{SEVERITY}"]["iou"] for t in NOISE_TYPES]
                    for _, run, _ in ROWS])
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    vmin, vmax = 0.0, 0.6

    fig, ax = plt.subplots(figsize=(7.4, 6.2), dpi=200)
    ax.imshow(iou, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")

    for i, (_, _, seen) in enumerate(ROWS):
        for j, t in enumerate(NOISE_TYPES):
            v = iou[i, j]
            light = (v - vmin) / (vmax - vmin) > 0.55
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color=TEXT_LIGHT if light else TEXT_DARK)
            if seen and t not in seen:  # trained with noise, but not this type
                ax.add_patch(Rectangle((j - 0.44, i - 0.42), 0.88, 0.84, fill=False,
                                       edgecolor=UNSEEN, linewidth=2.4, zorder=5))

    # White gaps between cells, and between the row groups
    ax.set_xticks(np.arange(-0.5, len(NOISE_TYPES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(ROWS)), minor=True)
    ax.grid(which="minor", color=GRID, linewidth=2)
    for y in (0.5, len(ROWS) - 2.5):
        ax.axhline(y, color=GRID, linewidth=6)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)

    ax.set_xticks(range(len(NOISE_TYPES)), NOISE_TYPES)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(ROWS)), [r[0] for r in ROWS])
    ax.set_xlabel(f"Tested on ({SEVERITY} level)", labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Trained with")

    cbar = fig.colorbar(ax.images[0], ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Test IoU (crack class)")
    cbar.outline.set_visible(False)

    fig.text(0.02, 0.015,
             "Red outline: noise type not seen in training (the model was trained with "
             "other noise).\nU-Net, seed 42, frozen noise catalogue. No-noise row: "
             "clean training; all-6 row: objective 3.",
             fontsize=7.5, color="#555555")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(OUT_PATH, facecolor="white")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
