import csv
import json
import os
import subprocess
from datetime import datetime

import torch

RUNS_ROOT = "runs"

METRIC_FIELDS = [
    "epoch", "lr", "train_loss", "val_loss", "iou", "f1", "precision", "recall",
    # Noisy validation, noisy-training runs only (monitor, not used for selection)
    "noisy_iou", "noisy_f1", "noisy_precision", "noisy_recall",
]


def get_device():
    """Picks the best available compute device: CUDA, then Apple MPS, then CPU."""
    return torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )


def confusion_counts(preds, masks):
    """Pixel counts (tp, fp, fn) for binary predictions against ground truth.

    Both inputs are float tensors of 0s and 1s with the same shape.
    """
    tp = (preds * masks).sum().item()
    fp = (preds * (1 - masks)).sum().item()
    fn = ((1 - preds) * masks).sum().item()
    return tp, fp, fn


def compute_metrics(tp, fp, fn, eps=1e-7):
    """Turns pixel counts into IoU, F1, precision and recall.

    Pass counts accumulated over a whole dataset, not a single batch, so the
    result is not an average of per-batch scores.
    """
    return {
        "iou": tp / (tp + fp + fn + eps),
        "f1": 2 * tp / (2 * tp + fp + fn + eps),
        "precision": tp / (tp + fp + eps),
        "recall": tp / (tp + fn + eps),
    }


def _git_state():
    """Short commit hash, with '+dirty' if there are uncommitted changes."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return commit + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def init_run(run_name, config, root=RUNS_ROOT):
    """Creates runs/<run_name>/ and writes config.json into it.

    Refuses to reuse an existing run folder, so a finished run is never
    overwritten by accident. Returns the run directory path.
    """
    run_dir = os.path.join(root, run_name)
    if os.path.exists(run_dir):
        raise FileExistsError(
            f"Run folder '{run_dir}' already exists. Pick a new --run-name "
            "or delete the folder."
        )
    os.makedirs(run_dir)

    import albumentations
    import segmentation_models_pytorch

    record = {
        **config,
        "run_name": run_name,
        "started": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_state(),
        "versions": {
            "torch": torch.__version__,
            "albumentations": albumentations.__version__,
            "segmentation_models_pytorch": segmentation_models_pytorch.__version__,
        },
        "device": str(get_device()),
    }
    save_json(os.path.join(run_dir, "config.json"), record)
    return run_dir


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def append_metrics(run_dir, row):
    """Appends one epoch to runs/<name>/metrics.csv (header written once).

    Fields missing from `row` (e.g. validation columns on skipped epochs)
    are left blank.
    """
    path = os.path.join(run_dir, "metrics.csv")
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
