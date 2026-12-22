"""Zero-shot test on CFD (CrackForest), a second crack dataset never used in training.

Each CRACK500-trained run is scored on the 118 labelled CFD images:
- threshold: the run's own clean-validation threshold from CRACK500
  (eval_results.json), so nothing is tuned on CFD;
- input: the image resized to 512x512 and normalised exactly as in training;
- scoring: the probability map is resized back to CFD's 480x320 and compared with
  the original mask, so the thin (about 1-2 px) CFD labels are never resampled;
- metric: strict pixel-exact crack-class IoU/F1/P/R from counts over all images,
  as for CRACK500 (no tolerance band; see DECISIONS G1).

Per-image counts are saved too, so results per image group (clean / shadow / stain)
can be computed later from data/cfd_tags.csv without re-running the models.

Outputs: runs/<run>/cfd_eval.json, and results/cfd_test.{md,csv} (mean +/- std over
seeds, one row per model x training setting; per-tag rows when tags exist).

Run from the project root:
    uv run python -u evaluate_cfd.py                 # the 12 main runs
    uv run python -u evaluate_cfd.py --limit 5 --dry-run   # quick check, saves nothing
"""
import argparse
import csv
import glob
import json
import os

import albumentations as A
import numpy as np
import scipy.io as sio
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from PIL import Image

from augmentations import IMG_SIZE
from models import build_model, model_name_of_run
from utils import RUNS_ROOT, _git_state, compute_metrics, get_device, save_json

CFD_DIR = "CFD"
RESULTS_DIR = "results"
TAGS_PATH = os.path.join("data", "cfd_tags.csv")
SEEDS = (42, 1, 2)
MAIN_RUNS = [f"{prefix}geom_imagenet_cosine_seed{s}"
             for prefix in ("", "noisy_", "segformer_", "segformer_noisy_")
             for s in SEEDS]


def load_cfd(limit=None):
    """(name, RGB image, 0/1 mask) for every CFD image that has a ground truth."""
    items = []
    for mat_path in sorted(glob.glob(os.path.join(CFD_DIR, "groundTruth", "*.mat"))):
        name = os.path.splitext(os.path.basename(mat_path))[0]
        seg = sio.loadmat(mat_path)["groundTruth"][0, 0]["Segmentation"]
        mask = (seg == 2).astype(np.uint8)  # 1 = background, 2 = crack
        image = np.array(Image.open(os.path.join(CFD_DIR, "image", f"{name}.jpg")).convert("RGB"))
        if image.shape[:2] != mask.shape:
            raise ValueError(f"{name}: image {image.shape[:2]} vs mask {mask.shape}")
        items.append((name, image, mask))
    return items[:limit] if limit else items


def load_run(run, device):
    run_dir = os.path.join(RUNS_ROOT, run)
    with open(os.path.join(run_dir, "config.json")) as f:
        config = json.load(f)
    with open(os.path.join(run_dir, "eval_results.json")) as f:
        threshold = json.load(f)["threshold_chosen_on_val"]
    model = build_model(model_name_of_run(config), encoder_weights=None).to(device)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best_model.pth"),
                                     map_location=device))
    model.eval()
    kind = model_name_of_run(config) + ("_noisy" if config.get("train_noise") else "_clean")
    return model, threshold, kind


def predict_counts(model, items, threshold, device):
    """Per-image (tp, fp, fn) at CFD's native resolution."""
    resize = A.Resize(IMG_SIZE, IMG_SIZE)  # same resize as build_transform(train=False)
    normalise = smp.encoders.get_preprocessing_fn("resnet34", "imagenet")
    counts = {}
    with torch.no_grad():
        for name, image, mask in items:
            x = normalise(resize(image=image)["image"])
            x = torch.tensor(x, dtype=torch.float32).permute(2, 0, 1)[None].to(device)
            probs = torch.sigmoid(model(x))
            probs = F.interpolate(probs, size=mask.shape, mode="bilinear",
                                  align_corners=False)[0, 0].cpu().numpy()
            pred = probs > threshold
            gt = mask.astype(bool)
            counts[name] = [int((pred & gt).sum()), int((pred & ~gt).sum()),
                            int((~pred & gt).sum())]
    return counts


def metrics_of(counts, names=None):
    names = names if names is not None else list(counts)
    tp, fp, fn = (sum(counts[n][i] for n in names) for i in range(3))
    return compute_metrics(tp, fp, fn)


def load_tags():
    if not os.path.exists(TAGS_PATH):
        return {}
    with open(TAGS_PATH) as f:
        return {row["image"]: row["tag"] for row in csv.DictReader(f)}


def summarise(per_run, kinds, tags):
    """Mean +/- std over seeds per kind, overall and per tag."""
    groups = {"all": None}
    for tag in sorted(set(tags.values())):
        groups[tag] = [n for n, t in tags.items() if t == tag]
    rows = []
    for kind in dict.fromkeys(kinds.values()):  # keeps first-seen order
        runs = [r for r in per_run if kinds[r] == kind]
        for group, names in groups.items():
            ms = [metrics_of(per_run[r], names) for r in runs]
            row = {"model": kind, "images": group,
                   "n_images": len(names) if names else len(per_run[runs[0]]),
                   "n_runs": len(runs)}
            for key in ("iou", "f1", "precision", "recall"):
                vals = [m[key] for m in ms]
                row[key] = float(np.mean(vals))
                row[f"{key}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            rows.append(row)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "cfd_test.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def fmt(r, k):
        return f"{r[k]:.4f}" + (f" +/- {r[k + '_std']:.4f}" if r[k + "_std"] is not None else "")

    lines = ["# Zero-shot test on CFD (trained on CRACK500 only)", "",
             "Strict pixel-exact crack-class metrics at CFD's native 480x320, each run at "
             "its CRACK500 clean-validation threshold. Mean +/- std over runs.", "",
             "| Model | Images | n | IoU | F1 | Precision | Recall |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} ({r['n_runs']} runs) | {r['images']} | {r['n_images']} "
                     f"| {fmt(r, 'iou')} | {fmt(r, 'f1')} | {r['precision']:.4f} "
                     f"| {r['recall']:.4f} |")
    with open(os.path.join(RESULTS_DIR, "cfd_test.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def parse_args():
    p = argparse.ArgumentParser(description="Zero-shot evaluation on CFD")
    p.add_argument("--runs", nargs="+", default=MAIN_RUNS)
    p.add_argument("--limit", type=int, default=None, help="Only the first N images")
    p.add_argument("--dry-run", action="store_true", help="Print results, save nothing")
    p.add_argument("--reuse", action="store_true",
                   help="Read runs that already have cfd_eval.json instead of re-running "
                        "(e.g. to add per-tag rows after tagging)")
    return p.parse_args()


def main(args):
    device = get_device()
    items = load_cfd(args.limit)
    tags = load_tags()
    print(f"Device: {device} | {len(items)} CFD images | {len(args.runs)} runs"
          f" | tags: {len(tags) or 'none'}")

    per_run, kinds = {}, {}
    for run in args.runs:
        out_path = os.path.join(RUNS_ROOT, run, "cfd_eval.json")
        if args.reuse and os.path.exists(out_path):
            with open(out_path) as f:
                saved = json.load(f)
            per_run[run], kinds[run] = saved["per_image"], saved["kind"]
            print(f"{run}: reusing saved cfd_eval.json")
            continue
        if os.path.exists(out_path) and not args.dry_run:
            raise SystemExit(f"{out_path} exists. CFD is a test set: run once "
                             "(use --reuse to rebuild the table).")
        model, threshold, kind = load_run(run, device)
        counts = predict_counts(model, items, threshold, device)
        per_run[run], kinds[run] = counts, kind
        m = metrics_of(counts)
        print(f"{run} (thr {threshold}): IoU {m['iou']:.4f} | F1 {m['f1']:.4f} | "
              f"P {m['precision']:.4f} | R {m['recall']:.4f}", flush=True)
        if not args.dry_run:
            save_json(out_path, {"kind": kind, "threshold_from_crack500_val": threshold,
                                 "n_images": len(items), "git": _git_state(),
                                 "overall": m, "per_image": counts})

    if not args.dry_run:
        summarise(per_run, kinds, tags)


if __name__ == "__main__":
    main(parse_args())
