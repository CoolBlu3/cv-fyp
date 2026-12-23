# FYP: Deep Learning-Based Pavement Crack Segmentation

Final year project (CCDS26-0726). Read `CHANGELOG.md` (what changed, results) and
`DECISIONS.md` (why: design decisions with draft report wording) before suggesting work.

## Research question
Does training with synthetic noise (Albumentations) make crack segmentation more
robust, and how does a CNN (U-Net) compare with a vision transformer (SegFormer)?

Objectives, each for BOTH U-Net and SegFormer:
1. Clean baseline: train clean, test clean
2. Noise degradation: train clean, test noisy
3. Robust training: train noisy, test noisy
Plus (added): train noisy, test clean, to separate robustness from general regularisation.

Status: all objectives (1, 2, 3, fourth cell) done for both models. U-Net clean test IoU 0.588 +/- 0.002 (3 seeds); under
severe noise 0.08 (bright) to 0.53 (blur), see `results/noise_test_unet.md`.
Noise catalogue frozen 14 Dec 2026 (6 types x 3 levels) after validation calibration.
SegFormer (MiT-B2, AdamW, batch 16 x 2) objective 1 done: clean test IoU
0.593 +/- 0.002 (3 seeds), slightly above U-Net. Objective 2 done for both: SegFormer
is far more robust to grain/bright/dark, equal on stains (`results/noise_test_*.md`).
Noisy-training settings decided 16 Dec 2026 (DECISIONS F3: p 0.5, one random type,
strength between mild and severe) and implemented. Objective 3 and the fourth cell done for both models (21 Dec 2026):
noisy training costs no clean accuracy and keeps >=94% of clean IoU under every
noise (stains fixed); the U-Net/SegFormer gap nearly closes. In-family only (same
noise generators). Leave-one-out done (U-Net, seed 42, 22 Dec 2026, DECISIONS F5):
partial transfer between lighting noises, none for stains/grain, blur gets worse
(confirmed over 3 seeds). Grain-only training (3 seeds, both models, DECISIONS F8) fixes
grain but transfers little (5-7% of the gap): none reliable for U-Net, a small lighting
gain for SegFormer. SegFormer blur-left-out (F7, 1 seed): blur not harmed.
CFD zero-shot done (DECISIONS G1): U-Net clean 0.380, noisy 0.427; SegFormer 0.323 /
0.322 (U-Net ahead on CFD; noisy training helps U-Net only).
Next: CFD tolerance metric, then report figures (see CHANGELOG "Next steps").

## Code layout
- `main.py`: training, `--model unet` (default) or `segformer`. CLI options; writes `runs/<name>/`.
- `models.py`: `build_model` (U-Net ResNet34 / SegFormer MiT-B2) and `RECIPES`
  (per-model optimiser, lr, warm-up, batch x accumulation = effective 32).
- `evaluate.py`: threshold sweep on val, reports test at the val-chosen threshold.
  `--run <name>` saves `eval_results.json`.
- `evaluate_noise.py`: objective 2 sweep, clean-trained runs scored under every noise
  condition at their clean-val threshold. `--split val` to calibrate, `--split test` once.
  Results in `runs/<run>/noise_eval_<split>.json` and `results/noise_<split>_<model>.md`.
- `evaluate_cfd.py`: zero-shot test on CFD (`CFD/`, git-ignored), strict metrics at
  480x320, CRACK500 val threshold; `runs/<run>/cfd_eval.json`, `results/cfd_test.md`.
- `augmentations.py`: Albumentations pipelines (`none`, `flip`, `geom`).
- `utils.py`: `get_device`, `confusion_counts`, `compute_metrics`, run logging.
- `train_noise.py`: random training noise (`TrainNoise`), strengths interpolated
  between the catalogue's mild and severe levels; `main.py --train-noise`.
- `noise.py`: FROZEN noise catalogue (do not change), `build_noise(type, severity, seed)`, image-only;
  `noise_seed()` gives fixed per-image seeds.
- `scripts/`: figure and check scripts, run from the root as `uv run python -m scripts.<name>`
  (`make_noise_preview`, `compare_builtin_vs_custom`, `check_dark_severity`,
  `check_noise_contrast`, `preview_train_noise`, `make_transfer_heatmap`, `make_cfd_contact_sheets`).
- `figures/`: all images (index in `figures/README.md`). `logs/`: training/eval logs
  (`eval_original_baseline.log` is the very first run, IoU 0.570).
- `predict.py`: single-image visual demo (known issues, see CHANGELOG).
- Data: `CRACK500/{traincrop,valcrop,testcrop}/...`; masks are `<image>.png`.
  Dataset and `*.pth` are git-ignored.

## Commands
- Train: `uv run main.py` (default: U-Net, `--aug geom --scheduler cosine --seed 42`)
- Train SegFormer: `uv run main.py --model segformer --seed 42` (about 1 h 50 min)
- Noisy training: add `--train-noise` (run names get a `noisy_` prefix); leave one type out with
  `--holdout-noise <type>` (run names get `no<type>_`); train on one type only with `--only-noise <type>` (`only<type>_`)
- Evaluate: `uv run evaluate.py --run <run_name>`
- Long runs: wrap in `caffeinate -i`, log with `| tee logs/<name>.log`, use `python -u`.

## Rules and decisions (do not change without asking)
- **Baseline uses geometric augmentation only.** Photometric changes (brightness,
  blur, noise, shadows, stains) are the experimental variable and must stay out of
  the baseline.
- Baseline recipe is fixed: geom + cosine lr (2e-4 -> 1e-6), Adam, Dice 0.55 + BCE 0.45,
  30 epochs, batch 32, 512x512. Its gain comes from geom + cosine together (ablation).
- Metrics: strict pixel-exact, crack-class IoU/F1/P/R from counts over the whole set.
- Threshold and best epoch are chosen on validation only; test is never used for tuning.
- Report results as mean +/- std over 3 seeds (seed noise is about +/-0.002 IoU).
- Commit before training so `config.json` records a clean git commit.
- Never overwrite a run folder; every experiment gets its own run name.
- The noise catalogue in `noise.py` is frozen: never change its parameters.
- Shadows and stains are custom OpenCV transforms (`SoftShadows`, `Stains`) because
  Albumentations' `RandomShadow` and `Spatter` were not realistic (see CHANGELOG section 10).
- Noise previews and design choices use training images only, never test images.
- Keep `CHANGELOG.md` updated with code changes and results, and `DECISIONS.md` with
  every design decision (alternatives, reason, evidence, draft report wording, status).

## Working with the user
- Undergraduate, learning as they go: explain simply, recommend rather than list options.
- Limited time: prefer small, verifiable steps and overnight training runs (~1 h per run on MPS).
