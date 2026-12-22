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
from models import MODEL_CHOICES, RECIPES, build_model, build_optimizer
from noise import NOISE_TYPES, SEVERITIES, build_noise, noise_seed
from train_noise import TrainNoise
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
    def __init__(self, image_dir, transform, noise_type=None, severity=None,
                 train_noise=None):
        # Getting the sorted paths to the images.
        self.image_paths = sorted(
            glob.glob(f"{image_dir}/*.jpg") + glob.glob(f"{image_dir}/*.JPG")
        )

        # Albumentations pipeline (augmentation if training, then resize)
        self.transform = transform

        # Optional fixed test-time noise (objective 2). Each image gets its own
        # seed from its index, so every model sees exactly the same noisy images.
        # Image only: the mask is never changed. None = clean (training default).
        # noise_type="all": every image gets one of the 18 type x severity
        # conditions in turn (by index), used to monitor noisy validation.
        self.noise_type = noise_type
        self.severity = severity

        # Optional random training noise (objective 3, train_noise.TrainNoise):
        # a different random type and strength every time an image is loaded.
        self.train_noise = train_noise

        # ImageNet normalisation (mean/std), same for every run and both models:
        # ResNet34 and MiT-B2 were both pretrained on ImageNet with these values.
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
            noise_type, severity = self.noise_type, self.severity
            if noise_type == "all":
                noise_type = NOISE_TYPES[idx % len(NOISE_TYPES)]
                severity = SEVERITIES[(idx // len(NOISE_TYPES)) % len(SEVERITIES)]
            noise = build_noise(noise_type, severity,
                                seed=noise_seed(idx, noise_type, severity))
            image = noise(image=image)["image"]

        # Random training noise, also at the original resolution (same as testing)
        if self.train_noise is not None:
            image = self.train_noise(image)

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
    if dataset.train_noise is not None:
        dataset.train_noise.set_seed(worker_seed)


def parse_args():
    p = argparse.ArgumentParser(description="Train a crack segmentation model")
    p.add_argument("--model", choices=MODEL_CHOICES, default="unet",
                   help="unet = U-Net ResNet34 (baseline); segformer = SegFormer MiT-B2")
    p.add_argument("--run-name", default=None,
                   help="Folder name under runs/. Default: <aug>_<weights>_<scheduler>_"
                        "seed<seed>, prefixed with 'segformer_' for SegFormer")
    p.add_argument("--aug", choices=AUG_CHOICES, default="geom",
                   help="Training augmentation (geometric only; no photometric noise)")
    p.add_argument("--encoder-weights", choices=("imagenet", "none"), default="imagenet",
                   help="'none' = randomly initialised encoder")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=None,
                   help="Starting learning rate. Default: the model's recipe "
                        "(U-Net 2e-4, SegFormer 6e-5)")
    p.add_argument("--warmup-epochs", type=int, default=None,
                   help="Epochs of linear LR warm-up. Default: the model's recipe "
                        "(U-Net 0, SegFormer 1)")
    p.add_argument("--scheduler", choices=("cosine", "none"), default="cosine",
                   help="'cosine' decays the LR to near zero by the last epoch; "
                        "'none' keeps it constant")
    p.add_argument("--batch-size", type=int, default=None,
                   help="Images per forward pass. Default: the model's recipe "
                        "(U-Net 32, SegFormer 16)")
    p.add_argument("--accum-steps", type=int, default=None,
                   help="Batches per weight update (gradient accumulation). "
                        "Default: the model's recipe (U-Net 1, SegFormer 2), "
                        "so both use an effective batch of 32")
    p.add_argument("--val-interval", type=int, default=2)
    p.add_argument("--train-noise", action="store_true",
                   help="Noisy training (objective 3): with probability --noise-p, one "
                        "random noise type at a random strength between mild and severe")
    p.add_argument("--noise-p", type=float, default=0.5,
                   help="Probability that a training image gets noise (default 0.5)")
    p.add_argument("--holdout-noise", choices=NOISE_TYPES, default=None,
                   help="Leave-one-out: train with the other 5 noise types only, so "
                        "this type is unseen at test time (needs --train-noise)")
    p.add_argument("--only-noise", choices=NOISE_TYPES, default=None,
                   help="Single-type training: train with this noise type only, so the "
                        "other 5 are unseen at test time (needs --train-noise)")
    args = p.parse_args()
    if args.holdout_noise and not args.train_noise:
        p.error("--holdout-noise needs --train-noise")
    if args.only_noise and not args.train_noise:
        p.error("--only-noise needs --train-noise")
    if args.only_noise and args.holdout_noise:
        p.error("use --only-noise or --holdout-noise, not both")

    # Fill in the model's standard optimiser recipe (models.RECIPES), so it is
    # written out in full in config.json
    recipe = RECIPES[args.model]
    args.optimizer = recipe["optimizer"]
    args.weight_decay = recipe["weight_decay"]
    if args.lr is None:
        args.lr = recipe["lr"]
    if args.warmup_epochs is None:
        args.warmup_epochs = recipe["warmup_epochs"]
    if args.batch_size is None:
        args.batch_size = recipe["batch_size"]
    if args.accum_steps is None:
        args.accum_steps = recipe["accum_steps"]
    args.effective_batch_size = args.batch_size * args.accum_steps

    if args.run_name is None:
        prefix = "" if args.model == "unet" else f"{args.model}_"
        if args.train_noise:
            prefix += "noisy_"
        if args.holdout_noise:
            prefix += f"no{args.holdout_noise}_"
        if args.only_noise:
            prefix += f"only{args.only_noise}_"
        args.run_name = (
            f"{prefix}{args.aug}_{args.encoder_weights}_{args.scheduler}_seed{args.seed}"
        )
    return args


def main(args):
    set_seed(args.seed)

    # Noise types used in training: all 6, 5 with --holdout-noise (leave-one-out),
    # or 1 with --only-noise (single-type training)
    if args.only_noise:
        train_types = [args.only_noise]
    else:
        train_types = [t for t in NOISE_TYPES if t != args.holdout_noise]
    train_noise = (TrainNoise(p=args.noise_p, types=train_types, seed=args.seed)
                   if args.train_noise else None)

    # Each run gets its own folder: config.json, metrics.csv, weights, summary
    config = dict(vars(args))
    config["train_noise_settings"] = train_noise.describe() if train_noise else None
    run_dir = init_run(args.run_name, config)
    print(f"Run folder: {run_dir}")

    # Intializing crack dataset for training and evaluation.
    train_dataset = CrackDataset(
        TRAIN_DIR, build_transform(args.aug, train=True, seed=args.seed),
        train_noise=train_noise,
    )
    val_dataset = CrackDataset(VAL_DIR, build_transform(train=False))

    # Noisy validation (noisy-training runs only): every validation image under
    # one of the 18 fixed catalogue conditions. MONITOR ONLY: the best epoch is
    # still chosen on clean validation (DECISIONS F2).
    noisy_val_dataset = (
        CrackDataset(VAL_DIR, build_transform(train=False), noise_type="all")
        if args.train_noise else None
    )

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
    noisy_val_loader = (
        DataLoader(noisy_val_dataset, batch_size=args.batch_size, shuffle=False,
                   num_workers=2)
        if noisy_val_dataset is not None else None
    )

    # 1. Create Model: U-Net ResNet34 or SegFormer MiT-B2 (models.py),
    #    1 output channel for binary segmentation (crack vs background)
    model = build_model(
        args.model,
        encoder_weights=None if args.encoder_weights == "none" else "imagenet",
    ).to(device)

    # 2. Loss & Optimizer
    # DiceLoss or Combined (BCE + Dice) is best for thin cracks
    dice_loss = smp.losses.DiceLoss(mode="binary")
    bce_loss = smp.losses.SoftBCEWithLogitsLoss()

    def criterion(pred, target):
        return 0.55 * dice_loss(pred, target) + 0.45 * bce_loss(pred, target)

    # Optimiser from the model's recipe: U-Net Adam (wd 1e-4), SegFormer AdamW (wd 0.01)
    optimizer = build_optimizer(
        args.optimizer, model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # Gradient accumulation: gradients from accum_steps batches are added up
    # before one weight update, so SegFormer (2 x 16) gets the same effective
    # batch of 32 and the same number of updates per epoch as U-Net (1 x 32).
    num_batches = len(train_loader)
    updates_per_epoch = -(-num_batches // args.accum_steps)  # ceiling division

    # Linear warm-up (SegFormer): over the first warmup_epochs the LR rises
    # update by update from near zero to args.lr, then the cosine schedule takes
    # over. Transformers train unstably if they start at the full LR.
    warmup_steps = args.warmup_epochs * updates_per_epoch

    def set_warmup_lr(step):
        for group in optimizer.param_groups:
            group["lr"] = args.lr * (step + 1) / warmup_steps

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

    print(f'Starting training ({args.model}, {args.optimizer}, lr {args.lr:g}, '
          f'warm-up {args.warmup_epochs} epoch(s), batch {args.batch_size} x '
          f'{args.accum_steps} = {args.effective_batch_size}, '
          f'train noise {"p=" + str(args.noise_p) if args.train_noise else "off"}'
          f'{", holding out " + args.holdout_noise if args.holdout_noise else ""}'
          f'{", only " + args.only_noise if args.only_noise else ""})...')
    start = time.time()
    step = 0

    for epoch in range(epochs):

      # ==========================================
      # PHASE 1: TRAINING (Runs EVERY epoch)
      # ==========================================
      model.train()
      running_train_loss = 0.0
      if step < warmup_steps:
        set_warmup_lr(step)
      current_lr = optimizer.param_groups[0]["lr"]

      for i, (images, masks) in enumerate(train_loader):
        # Position within the current group of accum_steps batches. The last
        # group of an epoch can be shorter (fewer batches left).
        group_start = i - i % args.accum_steps
        group_len = min(args.accum_steps, num_batches - group_start)
        if i == group_start:
          if step < warmup_steps:
            set_warmup_lr(step)
          optimizer.zero_grad()

        images, masks = images.to(device), masks.to(device)
        outputs = model(images)
        loss = criterion(outputs, masks)

        # Divide so the summed gradient is the average over the group
        (loss / group_len).backward()
        running_train_loss += loss.item()

        if i == group_start + group_len - 1:  # last batch of the group: update
          optimizer.step()
          step += 1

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

        # Noisy validation, logged for monitoring only (never used for selection)
        if noisy_val_loader is not None:
          ntp, nfp, nfn = 0.0, 0.0, 0.0
          with torch.no_grad():
            for images, masks in noisy_val_loader:
              images, masks = images.to(device), masks.to(device)
              preds = (torch.sigmoid(model(images)) > VAL_THRESHOLD).float()
              b_tp, b_fp, b_fn = confusion_counts(preds, masks)
              ntp += b_tp
              nfp += b_fp
              nfn += b_fn
          noisy = compute_metrics(ntp, nfp, nfn)
          print(f"    Noisy val (monitor only): IoU {noisy['iou']:.4f} | "
                f"P {noisy['precision']:.4f} | R {noisy['recall']:.4f}")
          row.update({f"noisy_{k}": round(v, 6) for k, v in noisy.items()})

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
