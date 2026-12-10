# FYP Change Log: Pavement Crack Segmentation

Record of code changes, design decisions and results. Latest update: 10 Dec 2026
(3-seed baseline and full augmentation/schedule ablation added).

---

## Starting point (before 9 Dec 2026)

- `main.py`: U-Net (ResNet34 encoder, ImageNet pretrained) trained on CRACK500.
  - Images resized to 512x512, random horizontal/vertical flips with `cv2`.
  - Loss: 0.55 x Dice + 0.45 x BCE. Adam, constant lr 2e-4, weight decay 1e-4.
  - 30 epochs, batch size 32, validation every 2 epochs.
  - `best_model.pth` saved on lowest validation **loss**.
  - Only loss was tracked; no segmentation metrics.
- `predict.py`: runs one hardcoded test image, saves a binary mask and a red overlay.
- No tests, no seed, no run logging, nothing committed.

---

## Changes

### 1. Reproducibility
- `set_seed()` seeds Python, NumPy and PyTorch (default seed 42).
- `seed_worker()` seeds each DataLoader worker, including Albumentations' own
  random generator. Without this, both workers would apply identical augmentations.
- The training DataLoader shuffle uses a seeded `torch.Generator`.
- Checked: the same seed gives identical batches, a different seed gives different ones,
  and the workers produce different augmentations.
- Note: Apple MPS is not fully deterministic, so identical configs can still drift slightly.

### 2. Data
- Training, validation and test now use the CRACK500 **cropped** splits:
  `traincrop` (1,896), `valcrop` (348), `testcrop` (1,124).
- Fixed the mask path: cropped folders name masks `<image>.png`, not `<image>_mask.png`.
- Split check by source photo: train/val share 0 photos, train/test share 5,
  val/test share 1. The splits are essentially clean.
- **Decision:** use cropped data over full-size `traindata`. Full photos shrunk to
  512x512 lose thin cracks, crops give more samples, and crops avoid EXIF rotation issues.

### 3. Metrics
- Validation computes **IoU, F1, precision and recall** from pixel counts (TP/FP/FN)
  accumulated over the whole set, not averaged per batch.
- `best_model.pth` is now selected by **validation IoU**, not loss.

### 4. `evaluate.py` (new)
- Scores validation and test at thresholds 0.3, 0.4, 0.5, 0.6, 0.7 in one pass.
- Picks the threshold on **validation only**, then reports test at that threshold.
  The test set is never used for tuning.
- `--run <name>` evaluates `runs/<name>/best_model.pth` and saves `eval_results.json`.

### 5. `utils.py` (new): shared code
- `get_device()`: CUDA, then MPS, then CPU. Replaces copies in three files.
- `confusion_counts()` and `compute_metrics()`: one definition of the metrics,
  used by both training and evaluation.
- Run logging helpers: `init_run()`, `append_metrics()`, `save_json()`.
- Verified: refactored `evaluate.py` reproduced the original results exactly.

### 6. Augmentation moved to Albumentations (`augmentations.py`, new)
- All augmentation now goes through one library, so geometric and photometric
  (noise) augmentations will be consistent.
- Augmentation runs at original size; the resize to 512x512 comes last, so cracks
  are not blurred before being rotated or scaled. Masks use nearest-neighbour and
  stay strictly 0/1.
- Options (`--aug`):
  - `none`: resize only
  - `flip`: horizontal + vertical flips (the original setup)
  - `geom`: flips, 90-degree rotations, and (50% chance) +/-15 degree rotation with
    0.75-1.25x scale, reflect borders. **Default and clean baseline.**
- Validation and test are never augmented, only resized.
- Visually checked: masks stay aligned with cracks after augmentation.
- **Decision:** the baseline uses **geometric augmentation only**. Photometric
  changes (brightness, blur, grain, shadows, stains) are the project's experimental
  variable and are kept out of the baseline so it stays uncontaminated.
- Side effect: Albumentations' resize is not bit-identical to the old `cv2.resize`.
  Re-evaluating the old model gives test IoU 0.5703 instead of 0.5704. Negligible.

### 7. Command-line options and per-run logging
- `main.py` options: `--run-name`, `--aug`, `--encoder-weights` (`imagenet`/`none`),
  `--seed`, `--epochs`, `--lr`, `--scheduler`, `--batch-size`, `--val-interval`.
- Default run name: `<aug>_<encoder_weights>_<scheduler>_seed<seed>`.
- Each run writes to `runs/<name>/`:
  - `config.json`: all settings, start time, git commit (`+dirty` if uncommitted
    changes), library versions, device
  - `metrics.csv`: one row per epoch (lr, train loss, val loss, IoU, F1, P, R)
  - `summary.json`: best epoch, best validation metrics, training time
  - `eval_results.json`: written by `evaluate.py`
  - `best_model.pth`, `latest_checkpoint.pth` (git-ignored)
- An existing run folder is never overwritten; the script stops with an error.

### 8. Learning-rate schedule
- New `--scheduler` option: `cosine` (default) or `none` (constant).
- Cosine decays the lr from 2e-4 to 1e-6 over the run, stepped once per epoch.
  Big steps early, fine adjustments late.
- **Reason:** with a constant lr, validation IoU plateaued by epoch 10 and bounced
  +/-0.015 for the remaining 20 epochs. A schedule is part of the training recipe,
  not image appearance, so it belongs in the baseline.
- Scheduler state is saved in the checkpoint.

### 9. Repository
- `.gitignore`: dataset, `.venv`, `*.pth`, images, `.DS_Store`.
- Dependencies managed with uv (`pyproject.toml`, `uv.lock`, `.python-version`).
  Albumentations 2.0.8 added.
- Commits:
  - `9276cbb` Add U-Net crack segmentation training and prediction
  - `8c662f7` Add Albumentations geometric baseline, evaluation and run logging
  - `900005d` Add learning rate decay to runs

---

## Results

All results: U-Net ResNet34 (ImageNet), Dice+BCE, Adam lr 2e-4, 30 epochs, batch 32,
seed 42, threshold 0.5 (chosen on validation), strict pixel-exact crack-class metrics.

| Run | Aug | LR schedule | Best val IoU | Test IoU | Test F1 | Test P | Test R |
|---|---|---|---|---|---|---|---|
| Original (pre-refactor) | flips | constant | 0.683 (ep 28) | 0.570 | 0.727 | 0.722 | 0.732 |
| `geom_imagenet_cosine_seed42` (commit `900005d`) | geom | cosine | 0.697 (ep 26) | 0.586 | 0.739 | 0.711 | 0.769 |

### Official clean baseline (3 seeds, commit `900005d`)

| Seed | Best epoch | Val IoU | Threshold (chosen on val) | Test IoU | Test F1 | Test P | Test R |
|---|---|---|---|---|---|---|---|
| 42 | 26 | 0.6970 | 0.5 | 0.5855 | 0.7386 | 0.7108 | 0.7686 |
| 1 | 28 | 0.6931 | 0.6 | 0.5882 | 0.7407 | 0.7157 | 0.7675 |
| 2 | 28 | 0.6964 | 0.6 | 0.5891 | 0.7414 | 0.7185 | 0.7658 |
| **Mean +/- std** | | 0.6955 +/- 0.0021 | | **0.5876 +/- 0.0019** | **0.7402 +/- 0.0015** | 0.7150 +/- 0.0039 | 0.7673 +/- 0.0014 |

**Headline:** U-Net-ResNet34 (ImageNet), geometric augmentation, cosine lr schedule:
**test IoU 0.588 +/- 0.002, F1 0.740 +/- 0.002** (3 seeds).

Observations:
- **Seed-to-seed noise is small: about +/-0.002 IoU.** An earlier estimate of +/-0.015
  came from epoch-to-epoch bouncing of validation IoU, a different and larger effect.
  (The ablation below shows the bouncing is removed only when geometric augmentation
  and the cosine schedule are used together.)
- The improvement over the original run (0.570 -> 0.588, about 0.018) is roughly
  9 standard deviations, so it is real, not seed luck. (The original was a single
  seed, so its own spread is not measured.)
- With noise this low, later differences of about 0.01 IoU between setups are meaningful.
- Two seeds chose threshold 0.6 rather than 0.5; the test IoU difference is under 0.0003.
- Training takes 54-58 minutes per run on MPS.
- The new run's validation IoU climbs steadily as the lr decays and holds at
  0.695-0.697 from epoch 26. 30 epochs is sufficient.
- The threshold barely matters: test IoU varies by under 0.01 across 0.3-0.7.
- The val-to-test gap is unchanged (0.113 vs 0.111). Geometric augmentation did not
  close it, consistent with the test set differing mainly in **appearance**
  (lighting, texture, surface condition). This motivates the photometric noise experiments.
- Two things changed between the original and baseline runs (augmentation and
  schedule). The ablation below separates them.

### Ablation: augmentation vs lr schedule (10 Dec 2026, seed 42, commit `900005d`)

Full 2x2 grid. Same code for all runs; only `--aug` and `--scheduler` differ.

| Run | Aug | LR schedule | Best val IoU (epoch) | Threshold | Test IoU | Test F1 | Test P | Test R |
|---|---|---|---|---|---|---|---|---|
| `flip_imagenet_none_seed42` | flips | constant | 0.6787 (20) | 0.3 | 0.5746 | 0.7298 | 0.7192 | 0.7407 |
| `flip_imagenet_cosine_seed42` | flips | cosine | 0.6783 (18) | 0.3 | 0.5736 | 0.7290 | 0.7186 | 0.7397 |
| `geom_imagenet_none_seed42` | geom | constant | 0.6838 (22) | 0.7 | 0.5769 | 0.7317 | 0.6966 | 0.7704 |
| `geom_imagenet_cosine_seed42` | geom | cosine | 0.6970 (26) | 0.5 | 0.5855 | 0.7386 | 0.7108 | 0.7686 |
| Baseline, 3 seeds | geom | cosine | 0.6955 +/- 0.0021 | | 0.5876 +/- 0.0019 | 0.7402 +/- 0.0015 | | |

Test IoU as a grid (seed 42):

| | Constant lr | Cosine lr |
|---|---|---|
| **Flips** | 0.5746 | 0.5736 |
| **Geometric** | 0.5769 | **0.5855** (3-seed mean 0.5876) |

Effects on test IoU (seed 42 vs seed 42; seed noise is about +/-0.002):
- **Geometric augmentation alone (constant lr): +0.002.** Not meaningful.
- **Cosine schedule alone (flips): -0.001.** Not meaningful.
- **Both together: +0.011** over the original recipe (+0.013 using the 3-seed mean).
- **Conclusion: the gain comes from the combination, not from either change alone.**
  Cosine helps only when paired with geometric augmentation (+0.009), and geometric
  augmentation helps only when paired with cosine (+0.012). This is an interaction effect.

Observations:
- Validation curves support this. With a constant lr, validation IoU bounces
  (geom: 0.658-0.684 from epoch 10 on; flips: similar). With flips + cosine, it peaks
  at epoch 18 (0.678) and drifts down as the lr decays. Only geom + cosine climbs
  steadily to the end (0.697 at epoch 26).
- Likely interpretation (not proven): stronger augmentation makes the training signal
  noisier, so a constant lr keeps bouncing instead of settling; with weak augmentation,
  the small late-stage steps of a decaying lr start to overfit. Together, augmentation
  supplies variety and the decaying lr lets the model settle.
- Geometric augmentation mainly raises recall (0.741 -> 0.770 with constant lr), at a
  cost in precision; adding cosine recovers some precision (0.697 -> 0.711).
- `flip_imagenet_none_seed42` (0.5746) is the original recipe re-run on current code.
  It is close to the original run (0.5704); the 0.004 gap fits the small code changes
  (random stream, resize) and seed noise.
- Thresholds chosen on validation vary (0.3, 0.5, 0.7), but at a fixed 0.5 the
  conclusions are unchanged (test IoU 0.570, 0.572, 0.576, 0.586).
- Single seed per ablation cell, except the baseline. The interaction effect
  (+0.009 to +0.012) is about 4-6 standard deviations, so it is unlikely to be noise;
  differences under about 0.005 should not be over-interpreted.
- **For the report:** the baseline recipe's gain is attributable to geometric
  augmentation and the cosine schedule **together**; neither improves results on its own.

### Literature context (to verify against the original papers before citing)
- Many papers report 2-class **mIoU** (crack + background), which inflates scores by
  roughly 0.2 compared with crack-class IoU. Others use a 2-pixel tolerance.
  Our metrics are strict, pixel-exact and crack-class only.
- The CRACK500 val-to-test drop is also seen in the original paper (Yang et al. 2019).

---

## Known open issues
- `predict.py` hardcodes `autocast(device_type="mps")` (fails on CPU/CUDA), uses
  threshold 0.3, and loads the old root `best_model.pth`.
- Training does not apply the EXIF rotation that `predict.py` uses.
- `latest_checkpoint.pth` is saved but there is no resume option.
- No automated tests yet (plan: pytest for metrics, mask alignment, seeding, logging).
- README is empty.

---

## Next steps
1. ~~Run seeds 1 and 2 of the baseline~~ Done 10 Dec 2026: test IoU 0.588 +/- 0.002.
2. Commit the `runs/*/` JSON and CSV files and `logs/` as the experiment record.
3. Build the noise pipeline (Albumentations photometric corruptions) and a fixed,
   seeded noisy test set with severity levels (e.g. mild/medium/severe per noise type).
4. Implement SegFormer (similar size, e.g. MiT-B2) with the same geometric pipeline.
   Decide and document: same training recipe for both models, or each model's standard recipe.
5. Evaluate both models on the 2x2 grid: train {clean, noisy} x test {clean, noisy}.
   The train-noisy/test-clean cell separates robustness from general regularisation.
6. Later: zero-shot evaluation on CFD; noise severity sweeps; tests; README.
