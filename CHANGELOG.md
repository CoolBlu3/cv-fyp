# FYP Change Log: Pavement Crack Segmentation

Record of code changes and results, by date. The reasoning behind design decisions,
with draft report wording, is in `DECISIONS.md`.
Latest update: 23 Dec 2026
(CFD zero-shot results; SegFormer follow-ups; grain-only now 3 seeds for both models).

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

### 10. Noise catalogue, draft (`noise.py`, `make_noise_preview.py`, 13 Dec 2026)
- `build_noise(type, severity, seed)` returns an **image-only** Albumentations
  pipeline; the mask is never changed. `noise_seed(index, type, severity)` gives a
  stable per-image seed (crc32), so every model sees identical corrupted images.
- 6 types x 3 severities (mild / medium / severe), each pinned to fixed parameters.
  Motion blur and JPEG compression were drafted and reviewed, then dropped (user
  decisions, 13 Dec 2026; JPEG reasoning in `DECISIONS.md` E1):

| Type | Transform | Mild | Medium | Severe |
|---|---|---|---|---|
| shadow | custom `SoftShadows` (soft edges, blue tint, no stacking) | 1 shape, darkness 0.30 | 2 shapes, 0.45 | 3 shapes, 0.60 |
| stain | custom `Stains` (oil spots, brownish) | 2 stains, darkness 0.35 | 4, 0.50 | 7, 0.65 |
| grain | `GaussNoise` (std, fraction of max) | 0.04 | 0.08 | 0.15 |
| blur | `GaussianBlur` (sigma) | 1.0 | 2.0 | 3.5 |
| dark | `RandomGamma` (under-exposure) | gamma 1.5 | 2.2 | 3.0 |
| bright | `RandomGamma` (over-exposure) | gamma 1/1.5 | 1/2.2 | 1/3.0 |

- Fixes made while drafting:
  - Albumentations' `RandomShadow` draws hard-edged triangles that look like
    glitches, so it was replaced by a custom soft-edged shadow.
  - Brightness offsets turned "severe" lighting completely black; switched to gamma.
  - Lighting was split into separate **dark** and **bright** types (user decision,
    13 Dec 2026). A single type randomly went darker or brighter, which mixed two
    different effects and made severities inconsistent between images.
  - Albumentations' contrast reduction (`RandomBrightnessContrast`, negative contrast)
    scales pixels towards zero, i.e. it **darkens** rather than flattens (-0.3 = 30%
    darker). It made severe "bright" darker than medium, so it was removed;
    exposure is gamma only. Mean brightness now grades cleanly, e.g. clean 133 ->
    dark 99/67/45, bright 163/187/203.
  - (Dropped type) `MotionBlur` shifted image content by up to 2.5 px relative to the
    mask even with `allow_shifted=False`; `direction_range=(0, 0)` fixed it. Worth
    remembering if motion blur is ever reintroduced.
- Checked for every type and severity: shape and dtype preserved, mask unchanged,
  same seed gives the same output, placement varies between images.
- Preview: `uv run python -m scripts.make_noise_preview` writes `figures/noise_preview_{1,2,3}.png`,
  using **training** images only (switched from test images so no design choice is
  made by looking at the test set)
  (PNG files are git-ignored; regenerate them with the script).
- **Design decision: custom OpenCV transforms for shadows and stains.**
  The original plan was to use Albumentations' built-in transforms for these two
  noise types: `RandomShadow` for shadows and `Spatter` for stains. Both were tried
  and rendered on CRACK500 crops, and neither was realistic enough for road conditions:
  - **`RandomShadow`** draws hard-edged, spiky triangles and polygons. Real cast
    shadows have soft edges (a penumbra) and larger, smoother shapes. Overlapping
    shadows also stacked darker, which real shadows from one sun do not do. The
    result looked like a rendering glitch rather than a shadow.
  - **`Spatter`** (mud and rain modes) simulates dirt or water **on the camera lens**,
    not marks on the road surface. It is the "spatter" corruption from ImageNet-C
    (Hendrycks & Dietterich, 2019). Across a sweep of 9 settings it produced either a
    fine speckle over the whole image, many small bluish blobs everywhere, or an
    overall dark-blue tint. It never produced a few distinct dark patches like oil
    spots, and the number and size of blobs cannot be controlled directly, which
    makes severity levels hard to define.
  - **Outcome:** two custom transforms were written with OpenCV and NumPy and plugged
    into Albumentations as image-only transforms (`ImageOnlyTransform` subclasses):
    - `SoftShadows`: large random polygons, Gaussian-blurred edges (penumbra),
      overlaps not stacked, slight blue tint (skylight).
    - `Stains`: clusters of overlapping random ellipses for irregular outlines,
      blurred edges, slight brown tint (oil).
    Both darken the image as `output = image x (1 - alpha x darkness x tint)`, where
    alpha is the soft-edged shape mask. Albumentations still supplies the pipeline,
    the seeded random generator and the mask pass-through; OpenCV does the drawing
    (`cv2.fillPoly`, `cv2.ellipse`, `cv2.GaussianBlur`).
  - **For the report:** grain, blur, dark and bright use Albumentations built-ins;
    shadows and stains are custom transforms implemented with OpenCV within the
    Albumentations framework, because the built-in options did not model road-surface
    conditions realistically. Limitations: shapes are simplified (flat stains with no
    gloss or texture; polygonal shadows with no dappled tree shadows), and there are no
    published parameters for them, so the algorithm and parameters must be described
    and the preview grid shown as evidence of plausibility.
  - Side-by-side figure (training image #632): `figures/builtin_vs_custom.png`, made by
    `scripts/compare_builtin_vs_custom.py`; verdict table in `figures/README.md`.
    (An earlier version used a test image and was deleted.)
- Observations: grain is much less visible on coarse, textured surfaces
  than on smooth ones.
- **Severe dark kept at gamma 3.0** (user decision, 13 Dec 2026). Checked against
  gamma 2.6 and 2.4 on 190 training images with `scripts/check_dark_severity.py` (new; figure
  `figures/dark_severity_compare.png`). At 3.0 the crack is still darker than the road
  around it in 91% of images (94% clean); lighter settings would put severe too close
  to medium. Details in DECISIONS E5.
- **All-type visibility check** (14 Dec 2026): new `scripts/check_noise_contrast.py`
  (training images only). No type or level erases cracks: crack still visible in
  >= 91% of 190 training images at every level (94% clean). Table and limitations in
  DECISIONS E5.
- **Still draft:** the other parameters, to be confirmed by the user (and supervisor)
  from the preview grids before any experiments.


### 11. Folder tidy-up (14 Dec 2026)
- Figure and check scripts moved to `scripts/` (`make_noise_preview.py`,
  `compare_builtin_vs_custom.py`, `check_dark_severity.py`); run them from the
  project root with `uv run python -m scripts.<name>`. Same outputs as before.
- All images now live in `figures/` (index and built-in vs custom verdict table in
  `figures/README.md`). `noise_comparison_builtin_vs_custom/` removed.
- `predict.py` now saves its output to `figures/predict/`.
- `eval_log.txt` moved to `logs/eval_original_baseline.log` (now tracked by git).
- No change to training, evaluation or noise code.

### 12. Noisy evaluation, objective 2 (`evaluate_noise.py`, new, 14 Dec 2026)
- `CrackDataset` (main.py) takes optional `noise_type` and `severity`. When set, each
  image gets fixed noise seeded from its index (`noise_seed`), at the original
  resolution before resizing. The mask is never changed. Default `None` = clean, so
  training is unchanged.
- `evaluate_noise.py`: loads each run's `best_model.pth` and its threshold chosen on
  clean validation (`eval_results.json`), and scores clean + every noise type x
  severity at that fixed threshold (no re-tuning on noisy data).
  - `--split val` (default) calibrates the noise levels; `--split test` is the final
    run, done once after the catalogue is frozen (refuses to overwrite without
    `--force`).
  - Saves `runs/<run>/noise_eval_<split>.json` (results, threshold, git commit and the
    noise parameters used) and `results/noise_<split>_<model>.{md,csv}` (mean +/- std over
    runs, drop vs clean).
- Check: clean validation IoU for seed 42 = 0.6970, identical to `evaluate.py`.

- 15 Dec 2026: the noise tables now use the sample standard deviation (`ddof=1`),
  the same as the baseline tables; they had used the population std, which is about
  18% smaller with 3 seeds. Means unchanged. All noise tables were rebuilt from the
  saved `noise_eval_*.json` files without re-running any model.

### 13. SegFormer (`models.py`, new, 14 Dec 2026)
- `models.py`: `build_model("unet" | "segformer")`. U-Net ResNet34 (24.4M parameters)
  or SegFormer MiT-B2 (24.7M), both ImageNet-pretrained, same input normalisation.
  `RECIPES` holds each model's optimiser and batch settings (DECISIONS B5, B6, B8).
- `main.py`: `--model {unet,segformer}` (default unet). `--lr`, `--warmup-epochs`,
  `--batch-size`, `--accum-steps` default to the model's recipe and are written in
  full to `config.json` (plus `optimizer`, `weight_decay`, `effective_batch_size`).
  - SegFormer: AdamW, lr 6e-5, wd 0.01, 1 epoch linear warm-up (per update), then
    the same cosine decay; batch 16 x 2 accumulation steps = effective 32.
  - SegFormer run names get a `segformer_` prefix, e.g.
    `segformer_geom_imagenet_cosine_seed42`. U-Net names are unchanged.
  - U-Net behaviour is unchanged (same defaults; reloaded seed 42 still gives
    validation IoU 0.6970).
- Workaround for a PyTorch MPS bug that crashed SegFormer's backward pass (DECISIONS B7).
- `evaluate.py` and `evaluate_noise.py` read the model type from the run's
  `config.json`. Noise tables are now named per model:
  `results/noise_<split>_<model>.{md,csv}` (U-Net tables renamed to `_unet`).
  `evaluate_noise.py` refuses to mix model types in one table.
- Smoke test: 2 epochs, about 3.2 min per epoch, validation IoU 0.63; evaluation ran.
  A full SegFormer run takes about 1 h 50 min.
- Fix: restored the `## Results` heading, accidentally removed when section 12 was added.

### 14. Noisy training, objective 3 (`train_noise.py`, new, 16 Dec 2026)
Settings and reasons: DECISIONS F3 (hypothesis F4, model selection F2).
- `train_noise.py`: `TrainNoise` leaves an image clean with probability 0.5, otherwise
  applies one random noise type at a random strength between the frozen mild (t = 0)
  and severe (t = 1) levels. `noise.py` is not changed; `check_endpoints()` confirms
  t = 0 / t = 1 reproduce the catalogue's mild / severe images pixel-exactly.
- `main.py`:
  - `--train-noise` (and `--noise-p`, default 0.5) turns it on. Run names get a
    `noisy_` prefix, e.g. `noisy_geom_imagenet_cosine_seed42` and
    `segformer_noisy_geom_imagenet_cosine_seed42`.
  - `config.json` records the settings under `train_noise_settings`.
  - Each DataLoader worker reseeds the noise generator, as for augmentation.
  - Noise-trained runs log a noisy validation IoU (columns `noisy_*` in
    `metrics.csv`), for monitoring only: each validation image under one of the 18
    catalogue conditions in turn. Selection stays on clean validation.
  - Clean runs behave exactly as before.
- `evaluate_noise.py`: tables for noise-trained runs get a `_noisy` tag
  (`results/noise_<split>_<model>_noisy.md`), and clean- and noise-trained runs
  cannot be mixed in one table.
- `scripts/preview_train_noise.py`: previews on training images,
  `figures/train_noise_strengths.png` (each type at t = 0, 0.5, 1) and
  `figures/train_noise_samples.png` (16 images as the loader sees them).
- Smoke test (2 epochs each, seed 42, folders deleted afterwards): both models train
  and log noisy validation. U-Net about 1.7 min per epoch, SegFormer about 3.7, the same
  as clean training, so the noise does not slow data loading. Expected full runs:
  U-Net about 1 h, SegFormer about 2 h.

### 15. Leave-one-out noise training (`--holdout-noise`, 21 Dec 2026)
Reasoning: DECISIONS F5.
- `main.py --train-noise --holdout-noise <type>` trains with the other 5 types only.
  The run name gets `no<type>_`, e.g. `noisy_nostain_geom_imagenet_cosine_seed42`, and
  `config.json` records `holdout_noise` and the 5 types used.
- `evaluate_noise.py`: tables tagged `_no<type>`
  (e.g. `results/noise_test_unet_noisy_nostain.md`); single-run tables show no +/-.
- Checks: over 30,000 draws per held-out type, the held-out type is never sampled
  and the other 5 are used about equally. `--holdout-noise` without `--train-noise`
  is refused. A 1-epoch end-to-end run (train, evaluate, noise table on validation)
  worked; its folder and table were deleted.

---

### 16. Single-type noise training (`--only-noise`, 22 Dec 2026)
- `main.py --train-noise --only-noise <type>` trains with one noise type only (same
  p and strength range as section 14); run names get `only<type>_`, e.g.
  `noisy_onlygrain_geom_imagenet_cosine_seed42`. Refused without `--train-noise` or
  together with `--holdout-noise`.
- `evaluate_noise.py` tags these tables `_only<type>` and will not mix them with others.
- Checked: parsing, run names, and that about 50% of images get grain, the rest none.
  For the grain-only and extra blur-seed runs (DECISIONS F6).
- `evaluate_noise.py --reuse`: runs that already have results for the split are read
  from their saved JSON instead of swept again, so seeds can be added to a table
  without re-running the test split on old runs. Checked: rebuilding the seed-42
  `noblur` table with `--reuse` gives an identical file.

### 17. Transfer heatmap figure (`scripts/make_transfer_heatmap.py`, new, 22 Dec 2026)
- `figures/transfer_heatmap.png`: rows = how the U-Net was trained (no noise, all
  but one type x 6, grain only, all 6), columns = tested noise type at severe, colour
  and number = test IoU; red outline = noise type not seen in training. All seed 42.
- Reads only the saved `runs/*/noise_eval_test.json`; no test images are touched.

### 18. CFD zero-shot evaluation (`evaluate_cfd.py`, new, 22 Dec 2026)
- CFD (CrackForest) downloaded from github.com/cuilimeng/CrackForest-dataset into
  `CFD/` (git-ignored): 156 images, 118 with ground truth (`groundTruth/*.mat`,
  `Segmentation` 1 = background, 2 = crack), all 480x320.
- `evaluate_cfd.py` scores CRACK500-trained runs on the 118 images: run's own
  CRACK500 val threshold, resize to 512 for the model, probabilities resized back to
  480x320, strict counts. Saves `runs/<run>/cfd_eval.json` (overall + per-image
  counts) and `results/cfd_test.{md,csv}`; refuses to re-run a run (test set),
  `--reuse` rebuilds the table, `--dry-run --limit N` checks without saving. Per-tag
  rows appear once `data/cfd_tags.csv` (columns `image,tag`) exists. DECISIONS G1.
- Checked with a 10-image dry run on 3 runs (nothing saved).
- `scripts/make_cfd_contact_sheets.py`: `figures/cfd_contact_{1..4}.png` (numbered
  thumbnails of the 118 photos) and a starter `data/cfd_tags.csv` (all `clean`) for
  tagging by hand.
- `.gitignore`: added `CFD`; fixed a line where it had merged with `.DS_Store`.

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

### Noise calibration on validation (14 Dec 2026, objective 2 preparation)
3 baseline seeds, each at its clean-val threshold; IoU mean over seeds (clean 0.696).
Severe level: blur 0.655, shadow 0.374, dark 0.206, grain 0.202, stain 0.191,
bright 0.054. All types monotonic in severity. Shadows/stains/dark mainly cause false
positives; grain/bright mainly cause missed cracks. No parameters changed; catalogue
frozen. Full table: `results/noise_val_unet.md`; reasoning: DECISIONS E8.

### Objective 2, U-Net: noise degradation on the test set (14 Dec 2026)
Run once with the frozen catalogue (`uv run evaluate_noise.py --split test`,
`logs/noise_eval_test.log`). 3 baseline seeds, each at its clean-val threshold.
Test IoU, mean +/- std over seeds; % = share of clean IoU kept.

| Noise | Mild | Medium | Severe |
|---|---|---|---|
| clean | 0.588 +/- 0.002 | | |
| blur | 0.586 +/- 0.003 (100%) | 0.579 +/- 0.003 (98%) | 0.532 +/- 0.002 (91%) |
| shadow | 0.578 +/- 0.002 (98%) | 0.522 +/- 0.008 (89%) | 0.364 +/- 0.038 (62%) |
| grain | 0.507 +/- 0.044 (86%) | 0.383 +/- 0.077 (65%) | 0.217 +/- 0.083 (37%) |
| dark | 0.533 +/- 0.006 (91%) | 0.368 +/- 0.013 (63%) | 0.177 +/- 0.009 (30%) |
| stain | 0.564 +/- 0.002 (96%) | 0.356 +/- 0.008 (61%) | 0.171 +/- 0.003 (29%) |
| bright | 0.528 +/- 0.007 (90%) | 0.291 +/- 0.018 (50%) | 0.081 +/- 0.006 (14%) |

- Clean test IoU reproduces the baseline exactly (0.5876), so the noisy pipeline adds
  nothing when noise is off.
- Same pattern as validation: same ranking of noise types (only grain and dark swap
  at severe, within their spread) and every type monotonic in severity.
- Two failure modes: shadow, stain, dark cause false positives (recall stays
  0.66-0.83, precision falls to 0.18-0.44 at severe); grain and bright cause missed
  cracks (precision stays 0.78-0.86, recall falls to 0.08-0.23 at severe).
- Grain robustness varies strongly between seeds (seed 1: 0.121 at severe vs 0.262
  and 0.267), while clean IoU varies by only 0.002: identical clean performance does
  not imply identical robustness.
- Full table with F1/precision/recall: `results/noise_test_unet.md`.

### Objective 1, SegFormer: clean baseline (15 Dec 2026, 3 seeds, commit `5f27eb7`)
SegFormer MiT-B2, same data/augmentation/loss/schedule as U-Net, AdamW recipe (B6),
batch 16 x 2 (B8). Logs: `logs/train_segformer_seed*.log`, `logs/eval_segformer_seed*.log`.

| Seed | Best epoch | Val IoU | Threshold (chosen on val) | Test IoU | Test F1 | Test P | Test R |
|---|---|---|---|---|---|---|---|
| 42 | 22 | 0.6997 | 0.5 | 0.5931 | 0.7446 | 0.7250 | 0.7653 |
| 1 | 28 | 0.6974 | 0.5 | 0.5945 | 0.7457 | 0.7172 | 0.7766 |
| 2 | 30 | 0.7004 | 0.5 | 0.5911 | 0.7430 | 0.7132 | 0.7753 |
| **Mean +/- std** | | 0.6991 +/- 0.0016 | | **0.5929 +/- 0.0017** | **0.7444 +/- 0.0014** | 0.7185 +/- 0.0060 | 0.7724 +/- 0.0062 |

Comparison with U-Net (official baseline above), test, mean +/- std over 3 seeds:

| Model | Params | Test IoU | Test F1 | Test P | Test R | Minutes per run |
|---|---|---|---|---|---|---|
| U-Net ResNet34 | 24.4M | 0.5876 +/- 0.0019 | 0.7402 +/- 0.0015 | 0.7150 +/- 0.0039 | 0.7673 +/- 0.0014 | 54-58 |
| SegFormer MiT-B2 | 24.7M | **0.5929 +/- 0.0017** | **0.7444 +/- 0.0014** | 0.7185 +/- 0.0060 | 0.7724 +/- 0.0062 | 115-119 |

- SegFormer is slightly better on clean data: +0.005 IoU, about 3 seed standard
  deviations. Small but consistent: the worst SegFormer seed (0.5911) beats the best
  U-Net seed (0.5891). With only 3 seeds per model, report it as "small but consistent",
  not as a large effect.
- The B5 hypothesis that SegFormer's 1/4-resolution output would cost clean accuracy
  on thin cracks is **not supported**.
- The gain comes from both precision and recall; the val-to-test gap is the same as
  U-Net's (0.106 vs 0.108), so SegFormer does not close the appearance gap either.
- SegFormer learns faster early (val IoU 0.65 at epoch 2 vs U-Net 0.41) but needs
  about twice the training time on MPS (batch 16 x 2 and attention cost).
- All three seeds chose threshold 0.5; test IoU varies by under 0.011 across 0.3-0.7.

### Objective 2, SegFormer vs U-Net: noise degradation on the test set (15 Dec 2026)
Same frozen catalogue, same seeded noise per image, each run at its clean-val threshold
(`logs/noise_eval_test_segformer.log`, `results/noise_test_segformer.md`). Test IoU,
mean +/- std over 3 seeds; % = share of the model's own clean IoU kept.

| Noise | U-Net severe | SegFormer mild | SegFormer medium | SegFormer severe |
|---|---|---|---|---|
| clean | 0.588 +/- 0.002 | 0.593 +/- 0.002 | | |
| blur | 0.532 +/- 0.002 (91%) | 0.591 +/- 0.002 (100%) | 0.579 +/- 0.007 (98%) | 0.552 +/- 0.009 (93%) |
| grain | 0.217 +/- 0.083 (37%) | 0.584 +/- 0.003 (99%) | 0.571 +/- 0.004 (96%) | **0.537 +/- 0.010 (91%)** |
| shadow | 0.364 +/- 0.038 (62%) | 0.577 +/- 0.004 (97%) | 0.513 +/- 0.013 (87%) | 0.419 +/- 0.005 (71%) |
| bright | 0.081 +/- 0.006 (14%) | 0.567 +/- 0.000 (96%) | 0.488 +/- 0.007 (82%) | **0.402 +/- 0.014 (68%)** |
| dark | 0.177 +/- 0.009 (30%) | 0.561 +/- 0.006 (95%) | 0.482 +/- 0.021 (81%) | **0.395 +/- 0.017 (67%)** |
| stain | 0.171 +/- 0.003 (29%) | 0.567 +/- 0.003 (96%) | 0.353 +/- 0.007 (60%) | 0.167 +/- 0.004 (28%) |

Severe level, IoU kept (% of clean): U-Net vs SegFormer.

| | blur | grain | shadow | bright | dark | stain |
|---|---|---|---|---|---|---|
| U-Net | 91% | 37% | 62% | 14% | 30% | 29% |
| SegFormer | 93% | 91% | 71% | 68% | 67% | 28% |

- **SegFormer is much more robust to 4 of the 6 noise types**, far beyond seed noise:
  grain (0.54 vs 0.22 at severe), bright (0.40 vs 0.08), dark (0.39 vs 0.18) and,
  less strongly, shadow (0.42 vs 0.36). Blur is similar for both (small gain).
- **Stains hurt both models equally** (0.17 at severe for both, same precision collapse
  to about 0.18 with recall unchanged): both mistake stains for cracks. Likely
  explanation, not yet checked on prediction images: a dark stain edge looks locally
  like crack material, so wider context does not help.
- SegFormer is also **far more consistent between seeds** under noise: severe grain
  std 0.010 vs 0.083 for U-Net (per seed 0.541 / 0.545 / 0.525).
- Failure modes: U-Net's missed-crack failure under grain and bright largely
  disappears for SegFormer (severe grain recall 0.69 vs 0.23). Bright still lowers
  SegFormer's recall (0.44 at severe) but much less. False positives under shadow and
  dark are reduced; under stain they are unchanged.
- Possible explanations to discuss (not tested): SegFormer's overlapping patch
  embedding and 1/4-resolution output average over neighbouring pixels, which suppresses
  pixel-level grain; self-attention uses image-wide context, which may help when the
  global brightness changes. These are hypotheses for the report's discussion only.
- This supports the robustness half of the B5 hypothesis (see DECISIONS B5).

### Noisy training: clean test (train-noisy / test-clean cell) and checks (16 Dec 2026)
3 seeds per model trained with `--train-noise` (DECISIONS F3), commit `121e38d`.
Logs: `logs/train_noisy_*`, `logs/eval_noisy_*`. Test IoU on CLEAN test images, at
each run's clean-val threshold, mean +/- std over 3 seeds.

| Model | Clean-trained | Noise-trained | Difference |
|---|---|---|---|
| U-Net | 0.5876 +/- 0.0019 | 0.5897 +/- 0.0030 | +0.002 |
| SegFormer | 0.5929 +/- 0.0017 | 0.5914 +/- 0.0022 | -0.002 |

Per seed (42 / 1 / 2): U-Net 0.5866 / 0.5898 / 0.5927 (best epochs 28 / 30 / 20,
thresholds 0.6 / 0.6 / 0.5); SegFormer 0.5917 / 0.5934 / 0.5891 (best epochs
22 / 30 / 24, thresholds 0.5 / 0.5 / 0.6).

- **Noisy training costs no clean accuracy for either model:** both differences are
  within about one seed standard deviation. The F4 hypothesis that U-Net (BatchNorm)
  would lose clean accuracy is not supported.
- **Selecting on clean validation did not cut robustness short (F2 check):** noisy
  validation IoU at the chosen epoch is within 0.0011 of its value at epoch 30 and of
  its maximum, for all 6 runs. Noisy validation had flattened by epochs 24-30.
- Monitor (indicative only; the test sweep is the real measure): noisy validation IoU
  at the end of training is 0.690-0.694 for U-Net and 0.695-0.697 for SegFormer, close
  to their clean validation IoU (about 0.699-0.701). For reference, the clean-trained
  U-Net averaged 0.471 over the same 18 conditions on validation (each condition on
  every image, so comparable but not identical).
- Training time: U-Net 51-52 min, SegFormer 100-109 min per run.

### Objective 3: noise-trained models on the noisy test set (21 Dec 2026)
Same frozen catalogue and seeded test noise as objective 2, each run at its clean-val
threshold, commit `32db912`. Tables: `results/noise_test_unet_noisy.md`,
`results/noise_test_segformer_noisy.md`; logs `logs/noise_eval_test_*_noisy.log`.

Severe level, test IoU (mean of 3 seeds) and % of the model's own clean IoU kept:

| Training | Model | Clean | Shadow | Stain | Grain | Blur | Dark | Bright | Mean of 6 |
|---|---|---|---|---|---|---|---|---|---|
| clean | U-Net | 0.588 | 0.364 (62%) | 0.171 (29%) | 0.217 (37%) | 0.532 (91%) | 0.177 (30%) | 0.081 (14%) | 0.257 |
| noisy | U-Net | 0.590 | 0.569 (96%) | 0.561 (95%) | 0.575 (98%) | 0.577 (98%) | 0.557 (94%) | 0.589 (100%) | 0.571 |
| clean | SegFormer | 0.593 | 0.419 (71%) | 0.167 (28%) | 0.537 (91%) | 0.552 (93%) | 0.395 (67%) | 0.402 (68%) | 0.412 |
| noisy | SegFormer | 0.591 | 0.578 (98%) | 0.578 (98%) | 0.578 (98%) | 0.582 (98%) | 0.574 (97%) | 0.585 (99%) | 0.579 |

Mean test IoU over all 18 noisy conditions: U-Net 0.408 -> 0.582, SegFormer 0.495 -> 0.586.
Worst condition: U-Net 0.081 -> 0.557, SegFormer 0.167 -> 0.574.

- **Noisy training almost removes the effect of noise for both models.** Every noise
  type at every level keeps at least 94% of clean IoU (U-Net) and 97% (SegFormer),
  against 14-93% after clean training.
- **Stains are fixed:** severe stain IoU 0.171 -> 0.561 (U-Net) and 0.167 -> 0.578
  (SegFormer). Precision recovers from 0.18 to 0.71, so the models stop mistaking
  stains for cracks once they have seen stains labelled as background.
- **Both failure modes disappear:** after noisy training, severe-level precision is
  0.66-0.73 and recall 0.73-0.79 for every type and both models (clean-trained U-Net:
  precision down to 0.18, or recall down to 0.08).
- **The architecture gap mostly closes:** SegFormer's advantage over U-Net, averaged
  over the 18 conditions, shrinks from 0.087 IoU (clean training) to 0.004 (noisy
  training). SegFormer stays slightly ahead at severe shadow, stain and dark
  (+0.009 to +0.017, a few seed standard deviations); U-Net is equal or slightly ahead
  on bright.
- Seed-to-seed spread becomes small for both (severe std 0.001-0.011; U-Net severe
  grain std 0.083 -> 0.011).
- Combined with the train-noisy/test-clean cell (no clean-accuracy cost), the gain is
  robustness, not general regularisation.
- **Main limitation:** training and test noise come from the same 6 generators
  (different strengths and placements), so this is in-family robustness. Whether it
  transfers to unseen noise types or real-world conditions is not yet tested.

### Leave-one-out noise training: unseen noise types (22 Dec 2026, U-Net, seed 42)
Six U-Net runs, each trained as in objective 3 but with one noise type left out
(`--holdout-noise`), commit `c760e69`, then tested on all 18 conditions at their
clean-val threshold. Tables: `results/noise_test_unet_noisy_no<type>.md`; logs
`logs/*_noisy_no<type>_*.log`. Exploratory (1 seed, DECISIONS F5). Compared with the
clean-trained and all-6-trained U-Net of the same seed (42).

Test IoU on the **left-out** type (clean-trained / trained without it / trained on all 6):

| Left out | Mild | Medium | Severe |
|---|---|---|---|
| shadow | 0.576 / 0.587 / 0.586 | 0.521 / 0.568 / 0.585 | 0.373 / **0.507** / 0.573 |
| stain | 0.565 / 0.564 / 0.584 | 0.365 / 0.382 / 0.579 | 0.174 / **0.184** / 0.558 |
| grain | 0.525 / 0.538 / 0.592 | 0.419 / 0.431 / 0.593 | 0.262 / **0.251** / 0.581 |
| blur | 0.585 / 0.591 / 0.588 | 0.582 / 0.570 / 0.589 | 0.534 / **0.462** / 0.580 |
| dark | 0.532 / 0.564 / 0.586 | 0.353 / 0.495 / 0.578 | 0.167 / **0.389** / 0.559 |
| bright | 0.532 / 0.557 / 0.586 | 0.308 / 0.411 / 0.591 | 0.080 / **0.206** / 0.589 |

- **Transfer to an unseen type is partial at best.** No left-out type reaches the
  all-6 level at severe. Share of the clean-to-all-6 gap closed at severe: shadow
  67%, dark 57%, bright 25%, stain 3%, grain about 0%.
- **Related noise helps, unrelated noise does not.** Shadow, dark and bright all
  change brightness, and each gains a lot from training on the others (e.g. severe
  dark 0.167 -> 0.389). Stains and grain are unlike anything else in the set and get
  essentially no benefit: these must be seen in training.
- **Blur gets worse without blur training:** severe blur 0.534 (clean-trained) ->
  0.462, mainly lost recall (0.75 -> 0.59). **Confirmed with 3 seeds** (follow-up
  below): 0.470 +/- 0.036 vs clean-trained 0.532 +/- 0.002.
- **Leaving one type out does not hurt the other five:** mean IoU over the other 15
  conditions is within 0.004 of the all-6 model for every run (largest single drop
  0.013, bright/severe without grain).
- **No clean-accuracy cost:** clean test IoU 0.585-0.591 for all six runs (clean-trained
  0.586, all-6 0.587, seed 42).
- **Meaning for the report:** objective 3's robustness is mostly specific to the noise
  types used in training, with some transfer between similar types (lighting
  changes). It should be described as in-family robustness, not general robustness.

### Follow-ups: blur-left-out seeds and grain-only training (22 Dec 2026, DECISIONS F6)
Commit `882b90e`. Tables `results/noise_test_unet_noisy_noblur.md` (now 3 seeds, built
with `--reuse` so seed 42 was not re-run) and `results/noise_test_unet_noisy_onlygrain.md`.
The grain-only run's config says `882b90e+dirty`: the only uncommitted change was the
blur table just rewritten by the same queued command; no code had changed.

**Blur left out, 3 seeds** (seed 42 from c760e69, seeds 1-2 from 882b90e; same code
for training):

| Severe blur | Seed 42 | Seed 1 | Seed 2 | Mean +/- std |
|---|---|---|---|---|
| Clean-trained | 0.534 | 0.530 | 0.532 | 0.532 +/- 0.002 |
| Blur left out | 0.462 | 0.439 | 0.510 | **0.470 +/- 0.036** |
| All 6 | | | | 0.577 +/- 0.006 |

- The drop holds: all 3 left-out seeds are below every clean-trained seed. Medium blur
  is also lower (0.563 +/- 0.011 vs 0.579 +/- 0.003); mild is equal. Recall falls
  (0.61 vs 0.75 at severe).
- Left-out models vary much more between seeds (std 0.036 vs 0.002), so the size of
  the drop is uncertain (roughly 0.02-0.09); its direction is consistent.
- Clean test IoU 0.589 +/- 0.003, and the other 15 conditions match the all-6 model.

**Grain only, seed 42** (IoU; clean-trained is the 3-seed mean +/- std).
**Superseded 23 Dec 2026:** with 3 seeds the blur and dark gains below were mostly
seed luck; see "Grain-only training, 3 seeds" further down.

| Severe | Clean-trained | Grain only | All 6 (seed 42) |
|---|---|---|---|
| grain (trained) | 0.217 +/- 0.083 | 0.586 | 0.581 |
| blur | 0.532 +/- 0.002 | **0.553** | 0.580 |
| dark | 0.177 +/- 0.009 | **0.269** | 0.559 |
| shadow | 0.364 +/- 0.038 | 0.408 | 0.573 |
| stain | 0.171 +/- 0.003 | 0.169 | 0.558 |
| bright | 0.081 +/- 0.006 | 0.067 | 0.589 |

- **Grain itself is fully fixed** (0.586, same as the all-6 model); clean IoU 0.587.
- **Little transfer to the other types:** mean over the 15 non-grain conditions 0.417
  (clean-trained, seed 42) -> 0.433 (grain only), against 0.581 for all-6 training:
  about 10% of the gap.
- **Small real gains on blur (+0.02) and dark (+0.09)**, both well above seed spread;
  shadow +0.04 is within seed spread; **no gain on stains or bright** (bright recall
  stays at 0.07).
- **Matches Rusak et al. (2020) in pattern:** Gaussian-noise training helped blur but
  not brightness in their ImageNet-C results too (their Table 9). The dark gain has no
  counterpart there (unexplained). Our grain is weaker than their best sigma, so the
  small size of the transfer is also expected from their Fig. 2.
- **Blur, combined result:** grain-only training *improves* blur slightly, while
  training on the 5 non-blur types (which include grain) *hurts* it. So the blur loss
  comes from the lighting/stain training, not from grain; the "relies on sharp edges"
  explanation stays a hypothesis.
- **Meaning for the report:** one simple generic noise does not replace simulating
  the specific road conditions; each condition (especially stains and over-exposure)
  has to be in training.

### CFD zero-shot: real images from an unseen dataset (22 Dec 2026, DECISIONS G1)
Commit `cd0fd7a`. 12 main runs, no retraining, 118 labelled CFD images, strict
pixel-exact metrics at 480x320, each run at its CRACK500 clean-val threshold.
Table `results/cfd_test.md`; per-image counts in `runs/<run>/cfd_eval.json`.

| Model | Seed 42 | Seed 1 | Seed 2 | CFD IoU mean +/- std | Precision | Recall | CRACK500 test IoU |
|---|---|---|---|---|---|---|---|
| U-Net, clean-trained | 0.387 | 0.398 | 0.355 | 0.380 +/- 0.022 | 0.61 | 0.51 | 0.588 |
| U-Net, noisy-trained | 0.419 | 0.435 | 0.426 | **0.427 +/- 0.008** | 0.61 | 0.59 | 0.590 |
| SegFormer, clean-trained | 0.313 | 0.328 | 0.328 | 0.323 +/- 0.009 | 0.54 | 0.45 | 0.593 |
| SegFormer, noisy-trained | 0.308 | 0.330 | 0.329 | 0.322 +/- 0.013 | 0.55 | 0.44 | 0.591 |

- **Noisy training helps U-Net on real unseen images** (+0.047 IoU): every noisy seed
  is above every clean seed. The gain is recall (0.51 -> 0.59) at equal precision.
  On CRACK500 clean test, noisy training made no difference, so this is the first
  gain outside our own synthetic noise. 3 seeds: report as "suggests".
- **SegFormer gains nothing from noisy training on CFD** (0.323 vs 0.322).
- **The ranking flips:** SegFormer was slightly ahead on CRACK500 but is clearly
  behind U-Net on CFD (0.32 vs 0.38-0.43), mainly from lower recall.
  Possible reason (untested hypothesis): CFD labels are 2-4 px wide, and SegFormer
  predicts at 1/4 resolution, so very thin cracks may be smoothed away; U-Net decodes
  at full resolution.
- **Scores are low for all models** (0.32-0.43 vs about 0.59): thin labels, some
  cracks only partly labelled, strict metric, different camera and roads.
- **Per tag** (`data/cfd_tags.csv`, commit `d472f9d`: 105 clean, 12 stain, 1 shadow;
  no image was tagged `marking`): stained photos follow the same pattern (U-Net 0.420
  -> 0.455; SegFormer 0.341 -> 0.345). The shadow row is one image: not interpretable.

### SegFormer follow-ups: blur left out and grain only (22 Dec 2026, seed 42, DECISIONS F7)
Commit `cd0fd7a` (clean), 30 epochs each. Tables
`results/noise_test_segformer_noisy_noblur.md` and
`results/noise_test_segformer_noisy_onlygrain.md`. Clean test IoU 0.590 (no blur)
and 0.594 (grain only).

**Blur left out** (severe blur IoU; U-Net 3 seeds, SegFormer 1 seed for the left-out run):

| Severe blur | U-Net | SegFormer |
|---|---|---|
| Clean-trained | 0.532 +/- 0.002 | 0.552 +/- 0.009 |
| Blur left out | **0.470 +/- 0.036 (worse)** | 0.557 (same) |
| All 6 | 0.577 +/- 0.006 | 0.582 +/- 0.002 |

- SegFormer is **not harmed** by training on the other five types: severe blur stays
  at the clean-trained level (no help either). The U-Net blur loss is CNN-specific
  in these runs. The other 15 noisy conditions are 0.576-0.592, matching all-6.

**Grain only** (severe IoU; clean-trained and all-6 are 3-seed means).
**Superseded 23 Dec 2026** by the 3-seed results below: the "different transfer"
claim is weakened.

| Severe | Clean-trained | Grain only | All 6 | U-Net grain-only change |
|---|---|---|---|---|
| grain (trained) | 0.537 +/- 0.011 | **0.585** | 0.578 | fixed |
| bright | 0.402 +/- 0.014 | **0.473** (+0.07) | 0.585 | none |
| shadow | 0.419 +/- 0.005 | **0.448** (+0.03) | 0.578 | within seed noise |
| blur | 0.552 +/- 0.009 | 0.543 | 0.582 | +0.02 |
| dark | 0.395 +/- 0.017 | 0.386 | 0.574 | +0.09 |
| stain | 0.167 +/- 0.004 | 0.173 | 0.578 | none |

- Grain is fixed for SegFormer too, with no clean cost.
- **Transfer goes to different types than in U-Net:** SegFormer gains on bright and
  shadow (lighting), not on blur or dark; U-Net gained on blur and dark, not bright
  (the Rusak et al. pattern). One seed: exploratory.
- **Meaning for the report:** training on all 6 types works for both architectures,
  but transfer to unseen noise types (and to a new dataset, see CFD) depends on the
  architecture.

### Grain-only training, 3 seeds, both models (23 Dec 2026, DECISIONS F8)
Seeds 1-2 at commit `f09b4ff` (clean, 30 epochs); seed 42 from earlier runs. Tables
`results/noise_test_unet_noisy_onlygrain.md` and
`results/noise_test_segformer_noisy_onlygrain.md` (3 seeds, built with `--reuse`).

| IoU (3 seeds) | U-Net clean-trained | U-Net grain only | SegFormer clean-trained | SegFormer grain only |
|---|---|---|---|---|
| clean | 0.588 +/- 0.002 | 0.589 +/- 0.002 | 0.593 +/- 0.002 | 0.594 +/- 0.002 |
| grain severe (trained) | 0.217 +/- 0.083 | **0.586 +/- 0.001** | 0.537 +/- 0.010 | **0.585 +/- 0.002** |
| blur severe | 0.532 +/- 0.002 | 0.541 +/- 0.010 | 0.552 +/- 0.009 | 0.543 +/- 0.004 |
| dark severe | 0.177 +/- 0.009 | 0.200 +/- 0.060 | 0.395 +/- 0.017 | 0.386 +/- 0.006 |
| shadow severe | 0.364 +/- 0.038 | 0.369 +/- 0.035 | 0.419 +/- 0.005 | 0.435 +/- 0.017 |
| shadow medium | 0.522 +/- 0.008 | 0.518 +/- 0.012 | 0.513 +/- 0.013 | **0.535 +/- 0.002** |
| stain severe | 0.171 +/- 0.003 | 0.168 +/- 0.002 | 0.167 +/- 0.004 | 0.171 +/- 0.003 |
| bright severe | 0.081 +/- 0.006 | 0.104 +/- 0.035 | 0.402 +/- 0.014 | **0.443 +/- 0.027** |
| bright medium | 0.291 +/- 0.018 | 0.321 +/- 0.045 | 0.488 +/- 0.007 | **0.510 +/- 0.017** |
| mean of 15 non-grain conditions | 0.415 +/- 0.001 | 0.423 +/- 0.010 | 0.481 +/- 0.004 | 0.488 +/- 0.006 |
| (all-6 training, same mean) | 0.581 +/- 0.002 | | 0.585 +/- 0.002 | |

Bold: every grain-only seed beats every clean-trained seed.
- **Grain is fixed for both models**, with no clean cost.
- **U-Net: no reliable transfer.** Seed 42's gains did not repeat: blur 0.553 /
  0.534 / 0.537, dark 0.269 / 0.158 / 0.175. Bright varies (0.067-0.136).
- **SegFormer: a small, consistent gain on lighting** (bright, medium shadow,
  about +0.02-0.04); nothing on blur, dark or stains.
- **Overall transfer is small for both:** 5% (U-Net) and 7% (SegFormer) of the gap to
  all-6 training.
- **Lesson:** grain-only models vary much more between seeds than clean-trained ones
  (U-Net dark std 0.060 vs 0.009), as blur-left-out did; one seed overstated the
  U-Net effect.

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

## Project status (23 Dec 2026)

Test IoU, mean +/- std over 3 seeds. Details in Results.

| Objective | U-Net | SegFormer |
|---|---|---|
| 1. Clean baseline (train clean, test clean) | Done: 0.588 +/- 0.002 | Done: 0.593 +/- 0.002 |
| 2. Noise degradation (train clean, test noisy) | Done: mean of 18 conditions 0.408; severe 0.08 (bright) to 0.53 (blur) | Done: mean 0.495; far more robust to grain/bright/dark, equal on stains |
| 3. Robust training (train noisy, test noisy) | Done: mean 0.582, >=94% of clean IoU everywhere | Done: mean 0.586, >=97% of clean IoU everywhere |
| Added: train noisy, test clean | Done: 0.590 +/- 0.003 (no cost) | Done: 0.591 +/- 0.002 (no cost) |
| Extra: leave-one-out (unseen noise type) | Done (1 seed; blur 3 seeds): partial transfer within lighting noises, none for stain/grain, blur worse | Blur only (1 seed): blur not harmed |
| Extra: grain-only training | Done (3 seeds): fixes grain; no reliable transfer | Done (3 seeds): fixes grain; small gain on bright/shadow only |
| Extra: CFD zero-shot (unseen dataset) | Done: clean 0.380 +/- 0.022, noisy 0.427 +/- 0.008 | Done: clean 0.323 +/- 0.009, noisy 0.322 +/- 0.013 |

Still to do: report figures; optional tolerance metric for CFD.

---

## Noise pipeline plan (13 Dec 2026, kept for history: now built)

**Status (22 Dec 2026):** all of this was built; see Changes sections 10, 12 and 14
and DECISIONS E and F. Differences from the plan: the final catalogue has 6 types
(shadow, stain, grain, blur, dark, bright), each at 3 levels, frozen 14 Dec 2026;
compression, `ISONoise` and `MotionBlur` were dropped; shadows and stains are custom
OpenCV transforms (Albumentations' `RandomShadow`/`Spatter` were not realistic);
noisy training uses p 0.5, one random type, strength between mild and severe (F3);
held-out types were tested afterwards as leave-one-out (F5). The original plan
follows unchanged.

1. **Noise catalogue, `noise.py`:** `build_noise(type, severity)` returns an
   image-only Albumentations transform; masks are never changed. Fixed,
   documented parameters for mild / medium / severe (these become a methodology table).
   Draft types: shadows (`RandomShadow`), graininess (`GaussNoise`, `ISONoise`),
   blur (`GaussianBlur`, `MotionBlur`), lighting (`RandomBrightnessContrast`,
   `RandomGamma`), compression (`ImageCompression`), oil spots / stains (custom
   transform, none built in; interesting because stains can look like cracks).
2. **Preview grid:** every type x severity on a few images, to judge realism
   before fixing parameters. Show the supervisor; good report figure.
3. **Fixed noisy test set (objective 2):** generated on the fly with a fixed
   per-image seed (image index + noise type), so every model sees identical
   corrupted images. Chosen over saving to disk (about 20,000 PNGs, several GB);
   library versions are recorded in each run's config. Save a small sample for
   inspection. Add `--noise` / `--severity` to `evaluate.py` and a sweep script that
   builds an IoU table per type x severity. Evaluate the 3 baseline models (no training).
4. **Noisy training (objective 3):** `--noise` option in `main.py`, applying a random
   type and severity per image with some probability (e.g. 50%, keeping clean images).
   Options to decide: hold out "severe" or some noise types to test generalisation to
   unseen noise. Model selection stays on clean validation for every run.
5. **Logging and tests:** noise settings in `config.json`; tests that masks are
   unchanged and the same seed gives the same noisy image.

Decisions still needed from the user: final noise types (and whether to include
stains), severity levels (from the preview grid), training noise probability, and
whether to hold out any types or severities.

---

## Next steps
1. ~~Run seeds 1 and 2 of the baseline~~ Done 10 Dec 2026: test IoU 0.588 +/- 0.002.
2. ~~Commit the run records and logs~~ Done. Full aug/schedule ablation done 10 Dec 2026 (see Results).
3. ~~Confirm the noise catalogue; build the noisy evaluation~~ Done 14 Dec 2026:
   calibrated on validation and frozen (DECISIONS E8). Test sweep done 14 Dec 2026
   (objective 2 for U-Net, see Results).
4. ~~Implement SegFormer~~ Done 14 Dec 2026 (MiT-B2, AdamW recipe, effective batch 32).
   Trained 15 Dec 2026: test IoU 0.593 +/- 0.002 (objective 1, see Results).
   Noise sweep done 15 Dec 2026 (objective 2, see Results): SegFormer far more robust
   to grain, bright, dark; equal on stains.
   Noisy-training settings decided 16 Dec 2026 (DECISIONS F3); code done (section 14).
   Trained and evaluated 16 Dec 2026: no clean-accuracy cost (see Results).
   Test noise sweep done 21 Dec 2026 (objective 3, see Results): noisy training
   removes almost all degradation for both models, including stains.
   Leave-one-out done 22 Dec 2026 (DECISIONS F5, see Results): transfer to an unseen
   type is partial for lighting noises and absent for stains and grain; blur gets worse.
   Follow-ups done 22 Dec 2026 (DECISIONS F6, see Results): blur drop confirmed over
   3 seeds; grain-only training fixes grain but transfers little.
   CFD zero-shot done 22 Dec 2026 (DECISIONS G1, see Results): noisy training helps
   U-Net (+0.047) but not SegFormer; U-Net beats SegFormer on CFD.
   SegFormer follow-ups done 22 Dec 2026 (DECISIONS F7): blur not harmed when left
   out; grain-only transfers to bright/shadow instead of blur/dark.
   Grain-only seeds 1-2 done 23 Dec 2026 (DECISIONS F8): little transfer for both
   models; U-Net's seed-42 gains were seed luck.
   **Next:** CFD tolerance metric (tests the SegFormer thin-crack explanation);
   report figures.
5. Evaluate both models on the 2x2 grid: train {clean, noisy} x test {clean, noisy}.
   The train-noisy/test-clean cell separates robustness from general regularisation.
6. Later: ~~zero-shot evaluation on CFD~~ (done 22 Dec 2026); noise severity sweeps; tests; README.
