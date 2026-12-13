"""Objective 2: how much does noise hurt a clean-trained model?

For each run, loads its best_model.pth and its threshold chosen on CLEAN
validation (from eval_results.json, so run evaluate.py first). Scores the chosen
split clean and under every noise type x severity, at that fixed threshold.
Nothing is re-tuned on noisy data.

Each image gets fixed, seeded noise (noise.noise_seed), so every model sees
exactly the same noisy images.

Calibrate on validation first (allowed to change noise.py afterwards), then
freeze the catalogue and run the test split ONCE:

    uv run evaluate_noise.py --split val
    uv run evaluate_noise.py --split test

Saves runs/<run>/noise_eval_<split>.json per run and a combined table
(mean +/- std over runs) in results/noise_<split>.md and results/noise_<split>.csv.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch.utils.data import DataLoader

from augmentations import build_transform
from evaluate import TEST_DIR, VAL_DIR, evaluate
from main import SEED, CrackDataset, set_seed
from noise import NOISE_CATALOGUE, NOISE_TYPES, SEVERITIES
from utils import RUNS_ROOT, _git_state, get_device, save_json

BASELINE_RUNS = [
    "geom_imagenet_cosine_seed42",
    "geom_imagenet_cosine_seed1",
    "geom_imagenet_cosine_seed2",
]
RESULTS_DIR = "results"
METRICS = ("iou", "f1", "precision", "recall")


def parse_args():
    p = argparse.ArgumentParser(description="Noise degradation sweep (objective 2)")
    p.add_argument("--split", choices=("val", "test"), default="val",
                   help="val = calibrate the noise levels; test = final, run once")
    p.add_argument("--runs", nargs="+", default=BASELINE_RUNS,
                   help="Run names under runs/ (default: the 3 baseline seeds)")
    p.add_argument("--types", nargs="+", choices=NOISE_TYPES, default=list(NOISE_TYPES))
    p.add_argument("--severities", nargs="+", choices=SEVERITIES, default=list(SEVERITIES))
    p.add_argument("--force", action="store_true",
                   help="Allow overwriting existing test results")
    return p.parse_args()


def conditions(types, severities):
    """Clean first, then every noise type x severity."""
    yield "clean", None
    for t in types:
        for s in severities:
            yield t, s


def sweep_run(run, split_dir, conds, device):
    run_dir = os.path.join(RUNS_ROOT, run)
    with open(os.path.join(run_dir, "eval_results.json")) as f:
        threshold = json.load(f)["threshold_chosen_on_val"]

    model = smp.Unet(encoder_name="resnet34", encoder_weights=None,
                     in_channels=3, classes=1).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_model.pth"),
                                     map_location=device))

    results = {}
    for noise_type, severity in conds:
        start = time.time()
        dataset = CrackDataset(
            split_dir, build_transform(train=False),
            noise_type=None if noise_type == "clean" else noise_type,
            severity=severity,
        )
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=2)
        m = evaluate(model, loader, device, [threshold])[threshold]
        key = noise_type if severity is None else f"{noise_type}/{severity}"
        results[key] = m
        print(f"  {key:16s} IoU {m['iou']:.4f}  F1 {m['f1']:.4f}  "
              f"({time.time() - start:.0f}s)", flush=True)
    return threshold, results


def summarise(all_results, split, conds):
    """Mean +/- std over runs per condition, with the drop from clean."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    keys = ["clean" if s is None else f"{t}/{s}" for t, s in conds]
    clean_iou = np.mean([r["clean"]["iou"] for r in all_results.values()])

    rows = []
    for key in keys:
        row = {"condition": key}
        for metric in METRICS:
            values = [r[key][metric] for r in all_results.values()]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))
        row["iou_drop"] = clean_iou - row["iou_mean"]
        rows.append(row)

    with open(os.path.join(RESULTS_DIR, f"noise_{split}.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"# Noise degradation, U-Net baseline, {split} split",
        "",
        f"{len(all_results)} runs: {', '.join(all_results)}. "
        "Threshold per run chosen on clean validation. Mean +/- std over runs.",
        "",
        "| Condition | IoU | Drop vs clean | F1 | Precision | Recall |",
        "|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['condition']} | {row['iou_mean']:.4f} +/- {row['iou_std']:.4f} "
            f"| {row['iou_drop']:+.4f} | {row['f1_mean']:.4f} "
            f"| {row['precision_mean']:.4f} | {row['recall_mean']:.4f} |"
        )
    text = "\n".join(lines) + "\n"
    with open(os.path.join(RESULTS_DIR, f"noise_{split}.md"), "w") as f:
        f.write(text)
    print("\n" + text)
    print(f"Saved {RESULTS_DIR}/noise_{split}.md and .csv")


def main(args):
    set_seed(SEED)
    device = get_device()
    split_dir = VAL_DIR if args.split == "val" else TEST_DIR
    conds = list(conditions(args.types, args.severities))
    out_name = f"noise_eval_{args.split}.json"

    if args.split == "test" and not args.force:
        existing = [r for r in args.runs
                    if os.path.exists(os.path.join(RUNS_ROOT, r, out_name))]
        if existing:
            raise SystemExit(f"Test noise results already exist for {existing}. "
                             "The test split is run once; use --force to overwrite.")

    print(f"Device: {device} | split: {args.split} | {len(conds)} conditions "
          f"x {len(args.runs)} runs")
    all_results = {}
    for run in args.runs:
        print(f"\n{run}", flush=True)
        threshold, results = sweep_run(run, split_dir, conds, device)
        all_results[run] = results
        save_json(os.path.join(RUNS_ROOT, run, out_name), {
            "split": args.split,
            "threshold_from_clean_val": threshold,
            "git": _git_state(),
            "noise_catalogue": {t: {s: repr(NOISE_CATALOGUE[t][s]())
                                    for s in SEVERITIES} for t in NOISE_TYPES},
            "results": results,
        })

    summarise(all_results, args.split, conds)


if __name__ == "__main__":
    main(parse_args())
