import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from augmentations import build_transform
from main import CrackDataset, set_seed, SEED
from models import build_model, model_name_of_run
from utils import (
    RUNS_ROOT, get_device, confusion_counts, compute_metrics, save_json,
)

# Thresholds to try. The best one is chosen on VALIDATION data only,
# then applied once to the test set.
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]

VAL_DIR = "./CRACK500/valcrop/valcrop"
TEST_DIR = "./CRACK500/testcrop/testcrop"
LEGACY_WEIGHTS = "best_model.pth"  # used when no --run is given


def evaluate(model, loader, device, thresholds):
    """Scores the model on a loader at several thresholds in a single pass.

    Pixel counts are accumulated over the whole dataset, then the metrics are
    computed once per threshold (not averaged per batch).
    """
    counts = {t: [0.0, 0.0, 0.0] for t in thresholds}  # tp, fp, fn

    model.eval()
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            probs = torch.sigmoid(model(images))

            for t in thresholds:
                preds = (probs > t).float()
                for i, c in enumerate(confusion_counts(preds, masks)):
                    counts[t][i] += c

    return {t: compute_metrics(*counts[t]) for t in thresholds}


def print_table(title, results):
    print(f"\n{title}")
    print(f"{'thr':>5} | {'IoU':>7} | {'F1':>7} | {'Prec':>7} | {'Recall':>7}")
    for t, m in results.items():
        print(
            f"{t:>5.2f} | {m['iou']:>7.4f} | {m['f1']:>7.4f} |"
            f" {m['precision']:>7.4f} | {m['recall']:>7.4f}"
        )


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained crack model")
    p.add_argument("--run", default=None,
                   help="Run name under runs/. Loads its best_model.pth and saves "
                        "eval_results.json there. Default: ./best_model.pth, no file saved")
    return p.parse_args()


def main(args):
    set_seed(SEED)
    device = get_device()
    print(f"Using device: {device}")

    if args.run:
        run_dir = os.path.join(RUNS_ROOT, args.run)
        weights = os.path.join(run_dir, "best_model.pth")
        with open(os.path.join(run_dir, "config.json")) as f:
            model_name = model_name_of_run(json.load(f))
    else:
        run_dir, weights, model_name = None, LEGACY_WEIGHTS, "unet"
    print(f"Weights: {weights} ({model_name})")

    # Weights come from the checkpoint, so no pretrained download
    model = build_model(model_name, encoder_weights=None).to(device)
    model.load_state_dict(torch.load(weights, map_location=device))

    val_loader = DataLoader(
        CrackDataset(VAL_DIR, build_transform(train=False)),
        batch_size=32, shuffle=False, num_workers=2,
    )
    test_loader = DataLoader(
        CrackDataset(TEST_DIR, build_transform(train=False)),
        batch_size=32, shuffle=False, num_workers=2,
    )

    # 1. Choose the threshold on validation data (never on the test set)
    val_results = evaluate(model, val_loader, device, THRESHOLDS)
    print_table(f"Validation ({len(val_loader.dataset)} images)", val_results)

    best_t = max(val_results, key=lambda t: val_results[t]["iou"])
    print(f"\nBest threshold on validation (by IoU): {best_t}")

    # 2. Score the test set. The full table is printed for the report, but the
    #    headline result is the row at the threshold chosen above.
    test_results = evaluate(model, test_loader, device, THRESHOLDS)
    print_table(f"Test ({len(test_loader.dataset)} images)", test_results)

    m = test_results[best_t]
    print(
        f"\nFINAL TEST RESULT @ threshold {best_t}: "
        f"IoU {m['iou']:.4f} | F1 {m['f1']:.4f} | "
        f"Precision {m['precision']:.4f} | Recall {m['recall']:.4f}"
    )

    if run_dir:
        save_json(os.path.join(run_dir, "eval_results.json"), {
            "weights": weights,
            "threshold_chosen_on_val": best_t,
            "final_test": m,
            "validation": {str(t): r for t, r in val_results.items()},
            "test": {str(t): r for t, r in test_results.items()},
        })
        print(f"Saved {os.path.join(run_dir, 'eval_results.json')}")


if __name__ == "__main__":
    main(parse_args())
