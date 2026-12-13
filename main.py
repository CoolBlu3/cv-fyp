import argparse
import glob
import os
import random
import time

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from augmentations import AUG_CHOICES, build_transform
from noise import build_noise, noise_seed
from utils import (
    append_metrics,
    compute_metrics,
    confusion_counts,
    get_device,
    init_run,
    save_json,
)

SEED = 42

# Probability cutoff for turning model output into a crack mask when scoring
VAL_THRESHOLD = 0.5

# Floor the cosine schedule decays to by the final epoch
COSINE_MIN_LR = 1e-6

TRAIN_DIR = "./CRACK500/traincrop/traincrop"
VAL_DIR = "./CRACK500/valcrop/valcrop"


class CrackDataset(Dataset):

    # Initializing the dataset for crack images. To be loaded into pytorch.
    def __init__(self, image_dir, transform, noise_type=None, severity=None):
        # Getting the sorted paths to the images.
        self.image_paths = sorted(
            glob.glob(f"{image_dir}/*.jpg") + glob.glob(f"{image_dir}/*.JPG")
        )

        # Albumentations pipeline (augmentation if training, then resize)
        self.transform = transform

        # Optional fixed test-time noise (objective 2). Each image gets its own
        # seed from its index, so every model sees exactly the same noisy images.
        # Image only: the mask is never changed. None = clean (training default).
        self.noise_type = noise_type
        self.severity = severity

        # ImageNet normalisation, same for every run so inputs stay identical
        self.preprocessing_fn = smp.encoders.get_preprocessing_fn("resnet34", "imagenet")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        """Returns the image and ground truth mask for use in the model"""
        img_path = self.image_paths[idx]

        # Define paths to base image and its corresponding mask
        base_path = os.path.splitext(img_path)[0]
        mask_path = f"{base_path}.png"

        # Load Image (RGB) and Mask (Grayscale)
        pil_img = Image.open(img_path)
        image = np.array(pil_img.convert("RGB"))
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Missing mask at {mask_path}")

        # Normalize mask to 0 or 1. 1 if white, 0 if black
        mask = (mask > 127).astype(np.uint8)

        # Fixed, seeded noise at the original resolution, before resizing
        if self.noise_type is not None:
            noise = build_noise(self.noise_type, self.severity,
                                seed=noise_seed(idx, self.noise_type, self.severity))
            image = noise(image=image)["image"]

        # Augment (training only) and resize. Applied to image and mask together.
        out = self.transform(image=image, mask=mask)
        image, mask = out["image"], out["mask"].astype(np.float32)

        image = self.preprocessing_fn(image)

        # Convert to PyTorch Tensors (Channel, Height, Width)
        image = torch.tensor(image, dtype=torch.float32).permute(2, 0, 1)
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)

        return image, mask


def set_seed(seed=SEED):
    """Seeds all random number generators for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    """Gives each DataLoader worker a distinct, reproducible seed.

    Albumentations keeps its own random generator, and every worker starts
    with a copy of the same one, so it has to be reseeded per worker. Without
    this, all workers would apply identical augmentations.
    """
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    dataset = torch.utils.data.get_worker_info().dataset
    while not hasattr(dataset, "transform"):  # unwrap Subset etc.
        dataset = dataset.dataset
    dataset.transform.set_random_seed(worker_seed)


def parse_args():
    p = argparse.ArgumentParser(description="Train a U-Net for crack segmentation")
    p.add_argument("--run-name", default=None,
                   help="Folder name under runs/. Default: <aug>_<encoder>_seed<seed>")
    p.add_argument("--aug", choices=AUG_CHOICES, default="geom",
                   help="Training augmentation (geometric only; no photometric noise)")
    p.add_argument("--encoder-weights", choices=("imagenet", "none"), default="imagenet",
                   help="'none' = randomly initialised encoder")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=2e-4,
                   help="Starting learning rate")
    p.add_argument("--scheduler", choices=("cosine", "none"), default="cosine",
                   help="'cosine' decays the LR to near zero by the last epoch; "
                        "'none' keeps it constant")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--val-interval", type=int, default=2)
    args = p.parse_args()

    if args.run_name is None:
        args.run_name = (
            f"{args.aug}_{args.encoder_weights}_{args.scheduler}_seed{args.seed}"
        )
    return args


def main(args):
    set_seed(args.seed)

    # Each run gets its own folder: config.json, metrics.csv, weights, summary
    run_dir = init_run(args.run_name, vars(args))
    print(f"Run folder: {run_dir}")

    # Intializing crack dataset for training and evaluation.
    train_dataset = CrackDataset(
        TRAIN_DIR, build_transform(args.aug, train=True, seed=args.seed)
    )
    val_dataset = CrackDataset(VAL_DIR, build_transform(train=False))

    # Sets the hardware compute device to utilize tensors for deep learning.
    device = get_device()

    # Define the loaders for train and evaluation datasets
    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2,
        worker_init_fn=seed_worker, generator=g,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2
    )

    # 1. Create Model (U-Net with a ResNet34 backbone)
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None if args.encoder_weights == "none" else "imagenet",
        in_channels=3,
        classes=1,         # Binary segmentation (Crack vs Background)
    ).to(device)

    # 2. Loss & Optimizer
    # DiceLoss or Combined (BCE + Dice) is best for thin cracks
    dice_loss = smp.losses.DiceLoss(mode="binary")
    bce_loss = smp.losses.SoftBCEWithLogitsLoss()

    def criterion(pred, target):
        return 0.55 * dice_loss(pred, target) + 0.45 * bce_loss(pred, target)

    # Model parameter optimizer for segmenting cracks
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4
    )

    # Learning-rate schedule. Cosine: big steps early, shrinking smoothly to
    # COSINE_MIN_LR by the final epoch so the model settles instead of bouncing.
    # Stepped once per epoch.
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=COSINE_MIN_LR
        )
    else:
        scheduler = None

    # 3. Training Loop
    epochs = args.epochs
    val_interval = args.val_interval
    best_val_iou = 0.0
    best_epoch = None
    best_metrics = None

    best_path = os.path.join(run_dir, "best_model.pth")
    latest_path = os.path.join(run_dir, "latest_checkpoint.pth")

    print('Starting training...')
    start = time.time()

    for epoch in range(epochs):

      # ==========================================
      # PHASE 1: TRAINING (Runs EVERY epoch)
      # ==========================================
      model.train()
      running_train_loss = 0.0
      current_lr = optimizer.param_groups[0]["lr"]

      for images, masks in train_loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)

        loss.backward()
        optimizer.step()
        running_train_loss += loss.item()

      avg_train_loss = running_train_loss / len(train_loader)
      row = {
          "epoch": epoch + 1,
          "lr": f"{current_lr:.3e}",
          "train_loss": round(avg_train_loss, 6),
      }

      # ==========================================
      # PHASE 2: VALIDATION (Runs EVERY N EPOCHS)
      # ==========================================
      if (epoch + 1) % val_interval == 0:
        model.eval()
        running_val_loss = 0.0

        # Pixel counts accumulated over the WHOLE validation set
        tp, fp, fn = 0.0, 0.0, 0.0

        with torch.no_grad():
          for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            running_val_loss += loss.item()

            # Threshold probabilities into a binary crack mask
            preds = (torch.sigmoid(outputs) > VAL_THRESHOLD).float()
            b_tp, b_fp, b_fn = confusion_counts(preds, masks)
            tp += b_tp
            fp += b_fp
            fn += b_fn

        avg_val_loss = running_val_loss / len(val_loader)

        # Metrics computed once from the totals (not averaged per batch)
        metrics = compute_metrics(tp, fp, fn)
        val_iou = metrics["iou"]

        print(
            f"Epoch [{epoch+1}/{epochs}] - Train Loss: {avg_train_loss:.4f} | Val"
            f" Loss: {avg_val_loss:.4f} | IoU: {val_iou:.4f} |"
            f" F1: {metrics['f1']:.4f} | P: {metrics['precision']:.4f} |"
            f" R: {metrics['recall']:.4f}"
        )

        row.update(
            val_loss=round(avg_val_loss, 6),
            **{k: round(v, 6) for k, v in metrics.items()},
        )

        # Save best_model.pth ONLY when validation runs and IoU improves
        if val_iou > best_val_iou:
          print(
              f" --> Validation IoU improved from {best_val_iou:.4f} to"
              f" {val_iou:.4f}! Saving {best_path}"
          )
          best_val_iou = val_iou
          best_epoch = epoch + 1
          best_metrics = {"val_loss": avg_val_loss, **metrics}
          torch.save(model.state_dict(), best_path)
      else:
        # On non-validation epochs, just print training loss
        print(
            f"Epoch [{epoch+1}/{epochs}] - Train Loss: {avg_train_loss:.4f} |"
            " Val: Skipped"
        )

      append_metrics(run_dir, row)

      # Move the LR one step along the schedule, ready for the next epoch
      if scheduler is not None:
        scheduler.step()

      # ==========================================
      # PHASE 3: ALWAYS SAVE LATEST CHECKPOINT
      # ==========================================
      # Still saves every epoch so you never lose progress if you stop training
      torch.save({
          "epoch": epoch,
          "model_state_dict": model.state_dict(),
          "optimizer_state_dict": optimizer.state_dict(),
          "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
          "loss": avg_train_loss,
        }, latest_path)

    total_time_minutes = (time.time() - start) / 60
    save_json(os.path.join(run_dir, "summary.json"), {
        "best_epoch": best_epoch,
        "best_val_iou": best_val_iou,
        "best_val_metrics": best_metrics,
        "val_threshold": VAL_THRESHOLD,
        "training_minutes": round(total_time_minutes, 2),
    })
    print(f"Total training time: {total_time_minutes:.2f} minutes")


if __name__ == '__main__':
    main(parse_args())
