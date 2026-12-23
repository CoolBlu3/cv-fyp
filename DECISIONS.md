# Decision Journal

Design decisions for the FYP report: what was decided, the alternatives, why, and
the evidence. Each entry has draft wording for the report.

- `CHANGELOG.md` records **what changed in the code and the results** (by date).
- This file records **why**, organised by topic, for writing the report.

Entry format: decision, alternatives considered, reason, evidence, report section,
draft wording, status. Status is **Final**, **Draft** (may still change) or **Pending**.

---

## A. Data

### A1. Use the CRACK500 cropped splits
- **Decision:** train, validate and test on `traincrop` (1,896), `valcrop` (348) and
  `testcrop` (1,124), the official cropped splits.
- **Alternatives:** the full-size photos (`traindata` / `valdata` / `testdata`).
- **Reason:** full photos resized to 512x512 shrink thin cracks to a pixel or less;
  crops keep crack detail, give more training samples, are closer to the 512x512
  input shape (less distortion), and avoid EXIF rotation issues seen in the originals.
  The official splits allow comparison with published work.
- **Evidence:** split check by source photo: train/val share 0 photos, train/test
  share 5, val/test share 1, so the splits are essentially leak-free.
- **Report section:** Methodology, dataset.
- **Draft wording:** *We use the cropped version of CRACK500 with its official
  train/validation/test splits (1,896 / 348 / 1,124 crops). Crops preserve thin-crack
  detail that would be lost by resizing full-resolution photographs.*
- **Status:** Final.

### A2. Never use test images for design choices
- **Decision:** thresholds, best epochs, noise parameters and preview figures use
  training or validation images only. The test set is used once per model, for the
  final number.
- **Alternatives:** tuning on the test set (gives optimistic, invalid results).
- **Reason:** any choice made by looking at test data biases the test score.
- **Evidence:** noise preview grids were switched from test to training images
  (13 Dec 2026) for this reason.
- **Report section:** Methodology, evaluation protocol.
- **Draft wording:** *All design choices, including the decision threshold, model
  selection and noise parameters, were made on training or validation data; the test
  set was used only for final reporting.*
- **Status:** Final.

---

## B. Model and training recipe

### B1. U-Net with an ImageNet-pretrained ResNet34 encoder as the CNN
- **Decision:** `segmentation_models_pytorch` U-Net, ResNet34 encoder, ImageNet weights.
- **Alternatives:** randomly initialised encoder; other CNNs (DeepLabV3+, HRNet).
- **Reason:** the standard CNN baseline for crack segmentation (e.g. Lau et al.
  2020 used the same architecture on CRACK500), so results are comparable with
  literature. Pretrained like SegFormer will be, so the CNN-vs-transformer comparison
  is fair on initialisation. About 24M parameters, comparable to SegFormer-B2.
- **Report section:** Methodology, models.
- **Status:** Final.

### B2. Loss: 0.55 x Dice + 0.45 x BCE
- **Decision:** combined Dice and binary cross-entropy loss.
- **Reason:** Dice handles the severe class imbalance (cracks are a few percent of
  pixels); BCE gives stable per-pixel gradients. A common choice for thin structures.
- **Caveat:** the 0.55 / 0.45 weights were inherited from the initial implementation
  and not tuned. State this honestly.
- **Report section:** Methodology, training.
- **Status:** Final (weights untested; note as a limitation).

### B3. Cosine learning-rate schedule
- **Decision:** Adam, lr 2e-4 decaying to 1e-6 by cosine annealing over 30 epochs.
- **Alternatives:** constant lr 2e-4 (the original setup).
- **Reason:** with a constant lr, validation IoU plateaued by epoch 10 and bounced
  +/-0.015 thereafter. A schedule is part of the training recipe, not image appearance,
  so it belongs in the baseline.
- **Evidence:** 2x2 ablation (seed 42, test IoU): flips + constant 0.5746, flips +
  cosine 0.5736, geom + constant 0.5769, geom + cosine 0.5855. **Cosine helps only
  together with geometric augmentation** (interaction). It is kept because the recipe
  is fixed and it does no harm.
- **Report section:** Methodology, training; Results, ablation.
- **Draft wording:** *The baseline's improvement over the initial setup comes from
  geometric augmentation and the cosine schedule together; neither improved results
  on its own (Table X).*
- **Status:** Final.

### B4. Fixed baseline recipe
- **Decision:** geom augmentation + cosine lr, Adam, Dice+BCE, 30 epochs, batch 32,
  512x512 input. Fixed for all later experiments.
- **Reason:** every later comparison (noise, SegFormer) must differ from the baseline
  in one controlled way. Changing the recipe later would require rerunning everything.
- **Evidence:** validation IoU flat over the last epochs (0.695-0.697 from epoch 26),
  so 30 epochs is enough.
- **Status:** Final.

### B5. SegFormer with an ImageNet-pretrained MiT-B2 encoder as the transformer
- **Decision:** `smp.Segformer`, encoder `mit_b2`, ImageNet weights (`models.py`).
- **Alternatives:** MiT-B1 (13.7M parameters), MiT-B3 (44.6M).
- **Reason:** B2 has almost exactly the same size as the U-Net (24.7M vs 24.4M
  parameters, measured in smp 0.5.0), so a difference between the models cannot be
  put down to capacity. Both encoders are ImageNet-pretrained and take the same
  ImageNet-normalised input, so the data pipeline is identical.
- **Hypothesis (written before any SegFormer result, 14 Dec 2026):** SegFormer
  predicts at 1/4 resolution and upsamples, while U-Net keeps full-resolution detail
  through skip connections. Cracks are often 1-3 px wide, so SegFormer may score lower
  on clean images under strict pixel IoU, but may degrade less under noise, as
  reported for corrupted street scenes in the SegFormer paper (Xie et al. 2021).
- **Outcome, clean (15 Dec 2026):** first half not supported. SegFormer test IoU
  0.593 +/- 0.002 vs U-Net 0.588 +/- 0.002 (3 seeds each), a small but consistent
  gain.
- **Outcome, noise (15 Dec 2026):** second half supported for 4 of 6 noise types. At
  severe noise SegFormer keeps 67-91% of its clean IoU on grain, bright and dark
  (U-Net 14-37%) and 71% on shadow (U-Net 62%); stains hurt both equally (28-29%).
  See CHANGELOG, Objective 2 SegFormer vs U-Net.
- **Report section:** Methodology, models.
- **Draft wording:** *The transformer model is SegFormer with a MiT-B2 encoder
  (24.7M parameters), chosen to match the U-Net's 24.4M parameters so that the
  comparison is not confounded by model capacity. Both encoders are pretrained on
  ImageNet.*
- **Status:** Final (user decision, 14 Dec 2026).

### B6. Shared recipe, model-specific optimiser
- **Decision:** SegFormer uses everything from B4 (data, geometric augmentation,
  Dice+BCE loss, 30 epochs, cosine decay to 1e-6, 512x512, selection on validation)
  except the optimiser: AdamW, lr 6e-5, weight decay 0.01, 1 epoch of linear warm-up
  (per batch), as in the SegFormer paper. U-Net keeps Adam 2e-4, wd 1e-4, no warm-up.
  Defined in `models.RECIPES`. SegFormer's built-in drop path (stochastic depth, 0.1)
  is kept as part of its standard design.
- **Alternatives:** (a) identical optimiser for both (Adam 2e-4); (b) SegFormer's full
  original recipe (also polynomial decay, 160k iterations, different augmentation).
- **Reason:** (a) looks fairer but transformers are known to train poorly with
  CNN-style learning rates, so SegFormer could lose because of a setting tuned for CNNs.
  (b) would change several things at once. Keeping everything but the optimiser
  shared means each model is trained as intended while the comparison stays
  controlled.
- **Report section:** Methodology, training setup.
- **Draft wording:** *Both models share the same data pipeline, loss, schedule length
  and model-selection rules; each uses the optimiser settings recommended for its
  architecture (Adam for U-Net; AdamW with warm-up for SegFormer, following Xie et al.
  2021).*
- **Status:** Final (user decision, 14 Dec 2026). Batch size: see B8.

### B7. Workaround for an Apple-GPU (MPS) bug in SegFormer training
- **Decision:** in `models.py`, the SegFormer decoder's fuse BatchNorm gets contiguous
  inputs and gradients.
- **Reason:** on MPS, its backward pass crashes ("view size is not compatible with
  input tensor's size and stride"); on CPU it works. The fix changes memory layout
  only: gradients with and without it agree to ~4e-7 on CPU, and MPS matches CPU to
  ~8e-7 (checked 14 Dec 2026, torch 2.13, drop path disabled for the comparison).
- **Report section:** Implementation (one sentence, or appendix).
- **Status:** Final.

### B8. SegFormer: batch 16 with gradient accumulation over 2 steps (effective 32)
- **Decision:** SegFormer processes 2 batches of 16 and then makes one weight update
  (`--batch-size 16 --accum-steps 2`, its default in `models.RECIPES`). U-Net keeps
  batch 32, 1 step.
- **Alternatives:** (a) batch 32 directly; (b) plain batch 16.
- **Reason:** (a) needs about 35 GB of GPU memory on the training Mac (39 GB total);
  it swaps and runs about 80x slower (about 43 h per run). Batch 16 uses 19 GB.
  (b) would give SegFormer twice as many weight updates per epoch as U-Net, one more
  difference between the models. Accumulation keeps the effective batch (32), the
  number of updates per epoch (60) and the learning-rate schedule identical.
- **Limitation:** not exactly identical to batch 32: the Dice loss and the decoder's
  BatchNorm statistics are computed per batch of 16.
- **Evidence:** 2-epoch smoke test (14 Dec 2026): about 3.2 min per epoch (about 1 h 50
  min per 30-epoch run), validation IoU 0.63 after 2 epochs; config records
  batch 16 x 2 = 32.
- **Report section:** Methodology, training setup.
- **Draft wording:** *Because of GPU memory limits, SegFormer was trained with batches
  of 16 and gradient accumulation over two steps, giving the same effective batch size
  (32) and number of parameter updates as the U-Net.*
- **Status:** Final (user decision, 14 Dec 2026).

---

## C. Evaluation

### C1. Strict, pixel-exact, crack-class metrics
- **Decision:** report IoU, F1, precision and recall for the crack class only, with
  exact pixel matching, computed from TP/FP/FN counts accumulated over the whole set.
- **Alternatives:** mean IoU over crack + background (mIoU); tolerance-based matching
  (e.g. 2 px); per-batch averaging.
- **Reason:** mIoU inflates scores by about 0.2 because background IoU is near 1;
  tolerance matching hides localisation errors. Whole-set accumulation avoids the
  noise of averaging per-batch scores. Strict crack IoU is the harsher, more honest
  measure.
- **Report section:** Methodology, metrics; Discussion, comparison with literature.
- **Draft wording:** *Unlike many prior works that report mean IoU over both classes
  or use a pixel tolerance, we report strict crack-class metrics, so our numbers are
  lower but directly reflect crack localisation.*
- **Status:** Final. (Optional later: also report 2 px tolerance for comparability.)

### C2. Threshold and model selection on validation only
- **Decision:** best epoch chosen by validation IoU; decision threshold chosen from
  {0.3, ..., 0.7} by validation IoU; test reported at that threshold.
- **Reason:** see A2.
- **Evidence:** threshold barely matters (test IoU varies by under 0.01 across 0.3-0.7).
- **Status:** Final.

### C3. Report mean +/- std over 3 seeds
- **Decision:** final results are the mean and standard deviation over seeds 42, 1, 2.
- **Reason:** one run is one sample; seeds change initialisation, data order and
  augmentation. A spread is needed to judge whether differences are real.
- **Evidence:** seed std is about 0.002 test IoU, so differences of about 0.01 are
  meaningful. Baseline: test IoU 0.588 +/- 0.002, F1 0.740 +/- 0.002.
- **Report section:** Methodology, evaluation protocol; Results.
- **Status:** Final.

### C4. Reproducibility measures
- **Decision:** fixed seeds (Python, NumPy, PyTorch, DataLoader workers, Albumentations);
  every run logs its config, git commit, library versions and per-epoch metrics.
- **Reason:** results must be traceable to exact code and settings.
- **Caveat:** Apple MPS is not fully deterministic, so identical configs may differ
  slightly; the 3-seed spread covers this.
- **Status:** Final.

---

## D. Augmentation

### D1. Albumentations for all image transformations
- **Decision:** all augmentation and noise go through Albumentations.
- **Alternatives:** hand-written OpenCV transforms (as in the initial code).
- **Reason:** correct joint image-mask transforms (same random parameters,
  nearest-neighbour masks), one seeded random generator for reproducibility,
  composable pipelines (needed for random noise during training), standard tested
  implementations, and one consistent interface for clean and noisy experiments.
  Named in the project proposal.
- **Report section:** Methodology, augmentation.
- **Draft wording:** *Albumentations was used for all image transformations to ensure
  consistent image-mask handling and reproducible seeding; transforms not available in
  the library were implemented as custom Albumentations transforms using OpenCV.*
- **Status:** Final.

### D2. Baseline uses geometric augmentation only
- **Decision:** baseline augmentation is flips, 90-degree rotations, and +/-15 degree
  rotation with 0.75-1.25x scale. No photometric changes.
- **Alternatives:** geometric + photometric (brightness, blur, noise), as many papers do.
- **Reason:** photometric corruption (shadows, stains, grain, blur, exposure) is this
  project's **experimental variable**. Including it in the baseline would contaminate
  the clean reference that noise experiments are compared against.
- **Report section:** Methodology, augmentation.
- **Draft wording:** *The literature commonly applies both geometric and photometric
  augmentation. For our clean baseline we apply only geometric augmentation, so that
  photometric corruption can be introduced as a controlled experimental variable.*
- **Status:** Final.

---

## E. Noise design

### E1. Noise types: shadow, stain, grain, blur, dark, bright
- **Decision:** six noise types (see E5 for parameters).
- **Reason for the set:** they cover the real-world conditions named in the proposal
  (shadows, oil spots / stains, graininess) plus common camera conditions (defocus,
  under- and over-exposure).
- **Internal note (not for the report):** motion blur and JPEG compression were
  drafted during development but never part of the proposal, so they need no
  justification in the report. Motion blur dropped 13 Dec 2026: it looked too similar
  to Gaussian blur.
- **Side note: JPEG compression considered and excluded (13 Dec 2026).**
  JPEG artefacts are realistic in deployment (dashcam and drone video, phone uploads):
  they discard fine detail such as thin cracks and add 8x8 block edges. A version was
  built (`ImageCompression`, quality 40 / 20 / 8) and reviewed at full resolution.
  It was excluded because the project's aim is to test **synthetic noise as a
  replacement for capturing real problematic road data**: conditions present in the
  scene when a road is photographed (shadows, stains, lighting, focus, sensor noise).
  Compression is introduced afterwards by storage or transmission, so it is a
  deployment-pipeline issue rather than a road condition. Possible future work
  (deployment robustness, e.g. for the Streamlit demo).
- **Draft wording (if asked or for future work):** *Compression artefacts were not
  included, as they arise from image storage and transmission rather than from road
  conditions at capture time; evaluating robustness to compression is left for future
  work.*
- **Report section:** Methodology, noise design.
- **Status:** Final. Frozen 14 Dec 2026 after validation calibration (DECISIONS E8); supervisor review of the preview grids requested the same day.

### E2. Custom transforms for shadows and stains
- **Decision:** `SoftShadows` and `Stains`, written with OpenCV and plugged into
  Albumentations as image-only transforms.
- **Alternatives:** Albumentations' `RandomShadow` (shadows) and `Spatter` (stains).
- **Reason:**
  - `RandomShadow` is **unrealistic**: hard-edged, spiky polygons, and overlapping
    shadows stack darker. Real cast shadows have soft edges (penumbra) and do not stack.
  - `Spatter` **models the wrong phenomenon**: dirt or water on the camera lens
    (ImageNet-C "spatter"), not marks on the road. At mild settings it gives faint
    speckle; at strong settings near-total coverage that tints the whole image. It
    never gives distinct stains, and its severity cannot be controlled precisely.
    (Its default mud colour is also blue, apparently reversed from ImageNet-C's brown;
    fixable, so not a reason on its own.)
- **How the custom transforms work:** a soft-edged shape mask alpha (large polygons
  for shadows; clusters of overlapping ellipses for stains), then
  `output = image x (1 - alpha x darkness x tint)`, with a blue tint for shadows
  (skylight) and a brown tint for stains (oil). Severity = number, size, darkness.
- **Evidence:** `figures/builtin_vs_custom.png`
  (training image #632), with script and README.
- **Report section:** Methodology, noise design; figure.
- **Draft wording:** *Albumentations' RandomShadow was not used because its
  hard-edged polygonal shadows are visually unrealistic compared with the soft-edged
  cast shadows seen on roads. Albumentations' Spatter was not used for stains because
  it simulates contamination on the camera lens rather than on the road surface; it
  produces either diffuse speckle or near-total image coverage rather than distinct
  stains, and its severity cannot be controlled precisely. Both were replaced by custom
  transforms (Figure X).*
- **Limitations to state:** shapes are simplified (flat stains with no gloss or
  texture; polygonal shadows with no dappled tree shadows); no published parameters
  exist, so the algorithm and parameters are described and shown visually.
- **Status:** Final.

### E3. Lighting split into dark and bright; gamma only
- **Decision:** separate `dark` (gamma > 1) and `bright` (gamma < 1, the inverse)
  types, using gamma only.
- **Alternatives:** one lighting type that randomly goes darker or brighter;
  brightness offsets; adding contrast reduction.
- **Reason:**
  - One mixed type combined two different effects (cracks are dark, so darkening and
    over-exposure likely affect the model differently) and made each severity
    inconsistent between images.
  - Brightness offsets turned severe images completely black.
  - Albumentations' contrast reduction scales pixels towards zero, so it **darkens**
    instead of flattening (-0.3 contrast = 30% darker); it made severe "bright" darker
    than medium. Removed.
- **Evidence:** mean brightness now grades cleanly, e.g. clean 133 -> dark 99/67/45,
  bright 163/187/203.
- **Status:** Final.

### E4. Three severity levels
- **Decision:** mild, medium, severe for every type.
- **Alternatives:** five levels, as in ImageNet-C (Hendrycks & Dietterich 2019).
- **Reason:** follows the project proposal and keeps the number of test conditions
  manageable (6 types x 3 = 18).
- **Status:** Final. Validation calibration (E8) gave a clear mild > medium > severe
  ordering for every type, so 3 levels are enough.

### E5. Severity parameters
| Type | Parameter | Mild | Medium | Severe |
|---|---|---|---|---|
| shadow | count / size (frac. of diagonal) / darkness | 1 / 0.4-0.6 / 0.30 | 2 / 0.4-0.7 / 0.45 | 3 / 0.5-0.8 / 0.60 |
| stain | count / radius (frac. of short side) / darkness | 2 / 0.06-0.10 / 0.35 | 4 / 0.08-0.14 / 0.50 | 7 / 0.10-0.18 / 0.65 |
| grain | std (fraction of max) | 0.04 | 0.08 | 0.15 |
| blur | sigma (px) | 1.0 | 2.0 | 3.5 |
| dark | gamma | 1.5 | 2.2 | 3.0 |
| bright | gamma | 0.67 | 0.45 | 0.33 |
- **Reason:** chosen visually from preview grids on training images so that mild is
  visible, severe is harsh but plausible, and levels are clearly distinct.
- **Severe dark: keep gamma 3.0 (decided 2026-12-13).** Worry: it makes images very
  dark, which could erase cracks (and so measure lost information, not robustness).
  Alternatives: gamma 2.6 or 2.4. Checked on 190 training images (every 10th), using
  crack contrast = mean brightness of the road just around the crack minus mean
  brightness of the crack (grayscale, 0-255):

  | Setting | Mean brightness | Median crack contrast | Crack still visible (contrast >= 5) |
  |---|---|---|---|
  | clean | 127 | 32 | 94% |
  | medium (2.2) | 63 | 23 | 93% |
  | **severe 3.0 (kept)** | **42** | **16** | **91%** |
  | 2.6 | 51 | 20 | 92% |
  | 2.4 | 56 | 22 | 92% |

  Reason: at 3.0 the crack stays visible in almost as many images as clean (91% vs
  94%), so severe is harsh but fair. A lighter gamma would put severe too close to
  medium (brightness 51 vs 63), making the levels uneven. Evidence:
  `figures/dark_severity_compare.png`, `scripts/check_dark_severity.py`.
  Draft wording: "Severe under-exposure (gamma 3.0) reduces mean image brightness to
  about one third of the clean value, yet cracks remain darker than the surrounding
  surface in 91% of training images (94% when clean), so the most severe level
  degrades visibility without removing the crack signal."
- **All types: crack-visibility check (14 Dec 2026).** `scripts/check_noise_contrast.py`,
  same 190 training images, each noise applied with its fixed per-image seed.
  CNR = contrast / std of the road around the crack (catches grain, which leaves the
  mean contrast unchanged).

  | Noise, severe level | Median contrast (clean 32.2) | CNR % of clean | Crack visible (contrast >= 5) |
  |---|---|---|---|
  | shadow | 21.7 | 67% | 92% |
  | stain | 28.5 | 78% | 94% |
  | grain | 31.7 | 85% | 94% |
  | blur | 27.0 | 146% | 93% |
  | dark | 15.8 | 67% | 91% |
  | bright | 22.4 | 116% | 93% |

  (clean: 94% visible). Finding: no type or level erases the crack (all >= 91%), so
  every condition is a fair test. Limitation: these are region averages, so they test
  whether the crack survives, not how hard it is to segment. They understate grain
  (pixel noise averages out over the crack) and blur/bright (CNR rises because the
  background texture is smoothed or compressed, while thin cracks and exact edges,
  which strict pixel IoU depends on, are degraded). How hard each level is gets
  measured by objective 2 itself.
  Draft wording: "A crack-visibility check on 190 training images confirmed that no
  noise type, even at the severe level, removes the crack: the crack remained darker
  than the surrounding surface in at least 91% of images (94% clean)."
- **Status:** Final. Frozen 14 Dec 2026 after validation calibration (DECISIONS E8); supervisor review of the preview grids requested the same day.

### E6. Masks are never changed by noise
- **Decision:** all noise is image-only.
- **Reason:** noise changes appearance, not crack location, so the ground truth is
  unchanged.
- **Evidence:** a motion blur setting was found to shift image content by up to 2.5 px
  relative to the mask, which would silently corrupt labels; it was fixed (and motion
  later dropped). Every noise is checked to leave the mask unchanged.
- **Status:** Final.

### E7. Noisy test set generated on the fly with fixed per-image seeds
- **Decision:** each test image gets a fixed seed per noise condition
  (`noise_seed(index, type, severity)`, crc32), so every model sees identical
  corrupted images.
- **Alternatives:** generate once and save to disk.
- **Reason:** saving would need about 20,000 lossless PNGs (several GB). On-the-fly
  generation is identical every time given the same library version, which is recorded
  in each run's config.
- **Status:** Final (implemented in `evaluate_noise.py`, 14 Dec 2026).

### E8. Severity levels calibrated on validation, then frozen before the test
- **Decision:** the noise sweep is run on the validation set first. Severity
  parameters may be adjusted based on those results; the catalogue is then frozen
  and the test sweep is run once.
- **Alternatives:** (a) fix the levels from the preview grids alone and go straight to
  test; (b) adjust levels after seeing test results.
- **Reason:** the crack-visibility check (E5) confirms no level erases cracks, but it
  cannot tell how hard each level is for a model (e.g. it rated severe grain mild,
  yet a first validation check dropped IoU from 0.70 to 0.25). (b) would tune the
  benchmark on the test set, breaking the rule that test is never used for tuning.
  The same rule already applies to the threshold and best epoch (C section).
- **Also fixed:** the decision threshold is the one each model chose on clean
  validation; it is not re-tuned per noise condition, since a deployed model would
  not know which corruption it faces.
- **Report section:** Methodology, robustness evaluation.
- **Draft wording:** "Severity levels were calibrated on the validation set and fixed
  before any evaluation on the test set. Each model is evaluated at the threshold
  selected on clean validation data; thresholds are not re-tuned under noise."
- **Outcome (14 Dec 2026):** validation sweep, 3 baseline seeds, IoU mean (clean 0.696):

  | Noise | Mild | Medium | Severe | Main failure |
  |---|---|---|---|---|
  | shadow | 0.686 | 0.604 | 0.374 | false positives (precision 0.44 at severe) |
  | stain | 0.662 | 0.396 | 0.191 | false positives (precision 0.20) |
  | grain | 0.636 | 0.457 | 0.202 | missed cracks (recall 0.21); large seed spread (+/-0.11 at medium) |
  | blur | 0.695 | 0.687 | 0.655 | small effect |
  | dark | 0.660 | 0.484 | 0.206 | false positives, then missed cracks |
  | bright | 0.599 | 0.237 | 0.054 | missed cracks (recall 0.05) |

  Every type is monotonic (mild > medium > severe) and no level is a no-op except
  mild blur (within seed noise). No parameter was changed: levels are justified by
  realism (preview grids) and fairness (E5 visibility check), not by how much they
  hurt U-Net, since tuning them to U-Net would bias the later SegFormer comparison.
  Severe bright nearly zeroes U-Net although the crack stays visible (E5), i.e. a
  model weakness, not a destroyed signal. Full table: `results/noise_val_unet.md`.
- **Status:** Final. Catalogue frozen 14 Dec 2026.

---

## F. Experimental design

### F1. Objectives, plus a fourth cell
- **Decision:** for both U-Net and SegFormer: (1) train clean / test clean,
  (2) train clean / test noisy, (3) train noisy / test noisy, **plus** train noisy /
  test clean.
- **Reason:** without the fourth cell, an improvement from noisy training could be
  general regularisation rather than robustness. Testing noisy-trained models on clean
  data separates the two.
- **Report section:** Methodology, experimental design.
- **Status:** Final.

### F2. Model selection on clean validation for all runs
- **Decision:** best epoch and threshold always chosen on the clean validation set,
  including for noise-trained models. Noise-trained runs also log a **noisy
  validation IoU** every validation epoch, for monitoring only: each validation image
  under one of the 18 frozen catalogue conditions in turn (by index, so about 19
  images per condition). The last epoch's weights are kept (`latest_checkpoint.pth`).
- **Alternatives:** select noise-trained models on noisy validation.
- **Reason:** keeps the selection rule identical across every experiment and matches
  deployment, where noisy labelled data would not be available for tuning. Selecting
  on clean validation may stop before robustness has fully developed (a concern raised
  in a second opinion); the noisy-validation log and the last-epoch weights let us
  check this afterwards without changing the rule. Any bias is against the
  noise-trained models, so reported gains are conservative.
- **Evidence (16 Dec 2026):** for all 6 noise-trained runs, noisy validation IoU at the
  clean-chosen epoch is within 0.0011 of its value at epoch 30 and of its maximum, so
  clean-validation selection did not stop training before robustness had developed.
- **Report section:** Methodology, model selection.
- **Draft wording:** *For every run, the best epoch and the decision threshold were
  selected on the clean validation set. For noise-trained models, IoU on a noisy
  validation set was also recorded at each validation epoch for monitoring, but not
  used for selection.*
- **Status:** Final (user decision, 16 Dec 2026).

### F3. Noisy training: p = 0.5, one random type, strength between mild and severe
- **Decision:** each training image, each time it is loaded:
  - with probability 0.5 it stays clean;
  - otherwise one of the 6 noise types is chosen uniformly, and one strength
    t ~ Uniform(0, 1) sets all its parameters by linear interpolation from the frozen
    mild level (t = 0) to the frozen severe level (t = 1). Counts (shadows 1-3,
    stains 2-7) are drawn so each whole number is equally likely; bright uses
    gamma = 1/k with k from 1.5 to 3.0, mirroring dark.
  - Applied at the original resolution before geometric augmentation and resizing,
    as at test time; the mask is never changed (E6).
  - All 6 types are used. Everything else follows the baseline recipe (B4, B6, B8).
  - Code: `train_noise.py` (separate from the frozen `noise.py`), `main.py --train-noise`.
- **Alternatives:**
  - (A) p = 0.5 with strength from none to severe;
  - (C) noise on every image, strength from none to severe;
  - training on the 3 fixed test levels only;
  - holding out some noise types (leave-out training).
- **Reason:**
  - (A) wastes many noisy draws on imperceptible noise. The share of draws weaker than
    mild would be 25-29% for grain, blur, dark and bright, but 50% for shadow and 54%
    for stain, the type both models fail on. Counts also cannot shrink smoothly to zero
    without new rules.
  - The mild floor adds no new setting: it is the frozen, visibility-checked mild
    level (E5).
  - A 50% clean share is standard practice and protects clean accuracy (Rusak et al.
    2020 used 50% clean / 50% noisy; to verify before citing). (C) risks clean accuracy.
  - A continuous strength, rather than the 3 test levels, avoids training on exactly
    the test conditions.
  - One type per image matches the test conditions and keeps effects interpretable.
  - Leave-out training would cost about 9 h per configuration. Generalisation to unseen
    conditions is instead tested later at evaluation time: CFD zero-shot (real-world),
    and optionally new noise types.
- **Evidence:**
  - Over 60,000 draws: 49.8% clean, all 6 types used about equally.
  - t = 0 and t = 1 reproduce the catalogue's mild and severe images pixel-exactly
    (`train_noise.check_endpoints`).
  - Previews on training images: `figures/train_noise_strengths.png` and
    `figures/train_noise_samples.png` (`scripts/preview_train_noise.py`).
- **Limitations:**
  - Training and test noise come from the same 6 generators, so objective 3 measures
    in-family robustness: unseen strengths and placements, but not unseen noise types.
  - With p = 0.5 over 6 types and 30 epochs, each image is seen under a given type
    only about 2.5 times.
  - Mild blur barely changes an image (E8), so the weakest blur draws are close to clean.
- **Second opinion:** reviewed by another AI model (Gemini), which independently
  recommended the same design.
- **Report section:** Methodology, noisy training.
- **Draft wording:** *During noisy training, each training image was left clean with
  probability 0.5; otherwise one of the six noise types was chosen uniformly at random
  and applied at a strength drawn uniformly between the mild and severe levels of
  Table X. Test-time noise used only the three fixed levels, so the models were never
  trained on the exact test conditions.*
- **Status:** Final (user decision, 16 Dec 2026).

### F4. Hypothesis for noisy training (written before any noisy-training result)
- **Hypothesis (16 Dec 2026):**
  1. Noisy training will improve noisy-test IoU for both models, most for U-Net,
     which has more to gain (grain, bright, dark).
  2. **Stains are the key test:** both models fail on stains after clean training
     (28-29% of clean IoU kept), and noisy training is the first time either model
     sees stains labelled as background.
  3. Clean accuracy (train-noisy / test-clean cell) may fall slightly for U-Net but not
     for SegFormer. U-Net uses BatchNorm throughout, whose running statistics would
     mix clean and noisy images; SegFormer's encoder uses LayerNorm (only its decoder
     has BatchNorm).
- **Outcome, part 3 (16 Dec 2026):** not supported. Clean test IoU after noisy
  training: U-Net 0.590 +/- 0.003 (clean-trained 0.588), SegFormer 0.591 +/- 0.002
  (clean-trained 0.593); both changes are within seed noise.
- **Outcome, parts 1 and 2 (21 Dec 2026):** supported, more strongly than expected.
  Mean IoU over the 18 test conditions: U-Net 0.408 -> 0.582, SegFormer 0.495 -> 0.586;
  U-Net gains more, and the architecture gap shrinks from 0.087 to 0.004. Severe stain
  IoU 0.17 -> 0.56 (U-Net) and 0.58 (SegFormer). In-family result only (same noise
  generators for training and testing).
- **Status:** Checked (all three parts).

### F5. Leave-one-out noise training (exploratory): U-Net, 1 seed, 6 runs
- **Decision:** six extra U-Net runs (seed 42), each trained exactly as in F3 but
  with one noise type left out (`main.py --train-noise --holdout-noise <type>`), then
  tested on all 18 conditions. The left-out type is unseen noise for that model.
  Compared with the clean-trained and all-6-trained U-Net (3-seed means).
- **Alternatives:** full leave-one-out for both models and 3 seeds (36 runs, about
  54 h); one split holding out 2 types; no unseen-noise test.
- **Reason:** objective 3 is in-family (same 6 generators for training and testing),
  so the obvious question is whether robustness transfers to an unseen noise type.
  The effects to detect are large (severe stain IoU 0.17 clean-trained vs 0.56
  all-6-trained) and noise-trained U-Net varies little between seeds (severe std
  <= 0.011), so one seed can show them. U-Net trains in half the time and had the most
  to gain, so transfer shows most clearly. Leaving out each type in turn also shows
  which types protect against which (e.g. shadow/dark vs stain, dark vs bright).
- **Limitations:** one seed and one model, so this is exploratory. Noisy validation
  (monitor only) still includes the held-out type; it is not used for selection, so
  the model never learns from it.
- **Report section:** Results, generalisation to unseen noise; Limitations.
- **Draft wording:** *To test whether noise robustness transfers to unseen noise
  types, six additional U-Net models (one seed) were trained with one noise type left
  out each, and evaluated on the left-out type.*
- **Status:** Final (user decision, 21 Dec 2026). Real-world generalisation (CFD
  zero-shot) is planned separately.
- **Note:** compared with the clean-trained and all-6 U-Net of the same seed (42)
  rather than 3-seed means, so all runs are like for like (seed-42 values are within
  0.01 of the 3-seed means).
- **Outcome (22 Dec 2026, CHANGELOG Results "Leave-one-out"):** transfer is partial
  and depends on similarity. Severe-level gap closed: shadow 67%, dark 57%, bright 25%
  (the lighting family helps itself); stain 3%, grain about 0% (no transfer). Blur got
  worse than clean training (0.534 -> 0.462, recall loss; confirmed over 3 seeds in F6:
  0.470 +/- 0.036 vs 0.532 +/- 0.002). Leaving a type out does not
  hurt the other five or clean accuracy.
- **Draft wording (results):** *Robustness transferred only partly to unseen noise
  types. Held-out lighting changes (shadow, dark, bright) recovered 25-67% of the gap
  between clean and full noisy training, whereas stains and sensor grain recovered
  almost none, and a model trained without blur became less robust to blur than the
  clean-trained model. The robustness gained in objective 3 is therefore largely
  specific to the noise types seen during training.*

### F6. Follow-ups to leave-one-out: blur seeds and grain-only training (exploratory)
- **Decision:** (a) two more seeds (1, 2) of the blur-left-out U-Net, so the
  "worse than clean training" blur result rests on 3 seeds; (b) one U-Net run trained
  with grain only (`--train-noise --only-noise grain`, seed 42, same p 0.5 and strength
  range as F3), tested on all 18 conditions.
- **Alternatives:** more seeds for the grain- and stain-left-out runs (not needed:
  their claim, no transfer, holds whatever the exact value, since they stay ~0.37
  below the all-6 model); grain-only at Rusak et al.'s best strength (sigma 0.5),
  which is unrealistic for road images and would need tuning on validation.
- **Reason:** (a) the blur claim depends on the sign of one single-seed difference
  (-0.072, far above clean-trained seed std 0.002, but the spread of left-out models is
  unknown). (b) Answers "why not just add Gaussian noise?": Rusak et al. (2020,
  arXiv 2001.06057) report that Gaussian-noise training transfers to blur, pixelate and
  JPEG on ImageNet-C, but not to brightness or contrast (their Table 9), and only at
  strong noise (best sigma ~0.5, little gain at 0.08-0.12; their Fig. 2). Our grain
  (sigma 0.04-0.15, same [0,1] scale) is realistic but weaker, so this is not a
  replication of their method. Complements leave-one-out: 1 type -> 5 unseen.
- **Limitations:** one seed for grain-only; classification results (Rusak) may not
  carry over to thin-structure segmentation.
- **Draft wording:** *To test whether a single generic noise is enough, one U-Net
  was trained with sensor grain only, at the catalogue's realistic strengths, and
  evaluated on all noise types. Rusak et al. (2020) found that Gaussian noise training
  transfers to blur but not to brightness changes, and only at strong noise levels.*
- **Status:** Final (user decision, 22 Dec 2026). Catalogue unchanged.
- **Outcome (22 Dec 2026, CHANGELOG Results "Follow-ups"):** (a) the blur drop holds
  over 3 seeds (severe 0.470 +/- 0.036 vs clean-trained 0.532 +/- 0.002; all 3 seeds
  below every clean-trained seed), but left-out models vary more, so its size is
  uncertain. (b) Grain-only training fixes grain (0.586) and transfers little: about
  10% of the clean-to-all-6 gap on the other 15 conditions; small gains on blur
  (+0.02) and dark (+0.09), none on stains or bright. Same pattern as Rusak et al.
  (blur helped, brightness not).
- **Draft wording (results):** *A model trained without blur was consistently less
  robust to severe blur than the clean-trained model (IoU 0.470 +/- 0.036 vs
  0.532 +/- 0.002, 3 seeds). Training with sensor grain alone removed the grain
  degradation but recovered only about 10% of the gap on the other noise types,
  with no benefit for stains or over-exposure. Consistent with Rusak et al. (2020),
  Gaussian-noise training helped blur but not brightness changes. A single generic
  noise therefore cannot replace simulating the specific conditions.*
- **Update (23 Dec 2026, F8):** with 3 seeds, the grain-only blur and dark gains
  were mostly seed luck (blur +0.009 +/- 0.010, dark +0.02 +/- 0.06). Part (b) and
  the Rusak comparison in the draft wording above are superseded by F8.

---

### F7. SegFormer versions of the two surprising leave-one-out findings (exploratory)
- **Decision:** two SegFormer runs, seed 42, same settings as F3/F6: (a) blur left
  out (`--model segformer --train-noise --holdout-noise blur`), (b) grain only
  (`--model segformer --train-noise --only-noise grain`); each tested on all 18
  conditions.
- **Alternatives:** full SegFormer leave-one-out (6 runs, about 12 h); more U-Net
  seeds; no SegFormer follow-up.
- **Reason:** the research question compares a CNN with a transformer. The U-Net
  results (blur worse when left out; grain-only transfers little) may be architecture
  specific: SegFormer was already far more robust to grain/dark/bright after clean
  training (objective 2), so it may transfer differently. Two runs cover the two
  findings that are surprising or tied to a published claim (Rusak et al. 2020).
- **Limitations:** one seed each; SegFormer blur-left-out seed spread unknown
  (U-Net's was 0.036), so a small difference would be inconclusive.
- **Draft wording:** *To check whether these effects are specific to the CNN, the
  blur-excluded and grain-only settings were repeated once with SegFormer.*
- **Status:** Final (user decision, 22 Dec 2026).
- **Outcome (22 Dec 2026, commit `cd0fd7a`):** (a) severe blur 0.557, the same as
  SegFormer clean-trained (0.552 +/- 0.009), so leaving blur out does not harm
  SegFormer, unlike U-Net (0.470 vs 0.532). (b) Grain only fixes grain (0.585) and
  gains on bright (+0.07) and shadow (+0.03), not on blur, dark or stains; U-Net
  instead gained on blur and dark. Clean IoU unchanged (0.590, 0.594). Both one
  seed: exploratory.
- **Draft wording (results):** *For SegFormer, excluding blur from training did not
  reduce blur robustness below the clean-trained level, and grain-only training
  transferred mainly to the lighting corruptions rather than to blur. Transfer to
  unseen corruption types therefore appears to depend on the architecture, although
  these runs used a single seed.*
- **Update (23 Dec 2026, F8):** with 3 seeds per model, the "different transfer"
  claim in (b) is weakened: U-Net's gains were seed luck, and SegFormer keeps only a
  small gain on lighting. Use the F8 wording instead. Part (a) is unchanged (1 seed).

### F8. Grain-only training: seeds 1 and 2 for both models
- **Decision:** repeat grain-only training (`--train-noise --only-noise grain`) with
  seeds 1 and 2 for U-Net and SegFormer, so each has 3 seeds; noise tables rebuilt
  with `--reuse` (seed 42 not re-run).
- **Alternatives:** keep one seed and call the result exploratory; add seeds to one
  model only (the claim is a comparison, so both sides need seeds).
- **Reason:** the single-seed results suggested the two architectures gain on
  different noise types (U-Net blur/dark, SegFormer bright/shadow). The blur-left-out
  runs had shown that noise-trained models can vary much more between seeds than
  clean-trained ones, so one seed was not enough to claim this.
- **Outcome (23 Dec 2026, commit `f09b4ff`; severe IoU, 3 seeds):**
  - Grain is fixed for both (U-Net 0.586 +/- 0.001, SegFormer 0.585 +/- 0.002);
    clean IoU unchanged (0.589, 0.594).
  - U-Net: no reliable transfer. Blur 0.541 +/- 0.010 vs 0.532 +/- 0.002 (seed 42
    gave 0.553, the others 0.534/0.537); dark 0.200 +/- 0.060 vs 0.177 (only seed 42
    gained); bright 0.104 +/- 0.035 vs 0.081; stain and shadow unchanged.
  - SegFormer: small, consistent gain on lighting only. Bright severe 0.443 +/- 0.027
    vs 0.402 +/- 0.014, bright medium 0.510 vs 0.488, shadow medium 0.535 +/- 0.002
    vs 0.513 +/- 0.013 (every grain seed above every clean seed for these three);
    shadow severe 0.435 +/- 0.017 vs 0.419 (overlaps). Blur, dark, stain unchanged.
  - Mean of the 15 non-grain conditions: U-Net 0.415 -> 0.423, SegFormer
    0.481 -> 0.488: about 5% and 7% of the clean-to-all-6 gap.
  - The Rusak et al. blur transfer is not reproduced in a reliable way (our grain
    is weaker than their best sigma, so a small effect is expected).
- **Lesson:** seed 42 alone overstated the U-Net gains; noise-trained models need
  their own seed spread, not the clean-trained one, as the yardstick.
- **Draft wording (results):** *Training with sensor grain alone removed the grain
  degradation for both models without affecting clean accuracy, but recovered only
  5-7% of the gap on the other corruption types (3 seeds). The only consistent
  transfer was a small improvement for SegFormer under brightness changes and
  shadows; U-Net showed no reliable transfer. A single generic noise therefore
  cannot replace simulating the specific road conditions.*
- **Status:** Final (user decision, 22 Dec 2026; results 23 Dec 2026).

## G. Zero-shot test on a second dataset

### G1. CFD zero-shot evaluation: setup
- **Decision:** test the 12 main runs (U-Net and SegFormer, clean- and noisy-trained,
  3 seeds) on the 118 labelled CFD images (CrackForest; Shi et al. 2016, Cui et al.
  2015), with no retraining. Each run uses its CRACK500 clean-validation threshold.
  The image is resized to 512x512 as in training; the probability map is resized back
  to CFD's 480x320 and scored against the original mask. Strict pixel-exact metrics
  only, for now. Per-image counts are saved so results per image group (clean,
  shadow, stain; tagged by hand later) need no re-run.
- **Alternatives:** scoring at 512x512 with the mask resized (damages 1-2 px labels);
  choosing a CFD threshold (would tune on the test data); a tolerance band (e.g. a
  prediction within 2 px of a labelled crack counts), common in CFD papers.
- **Reason:** keeps the CRACK500 rules (threshold from validation only, strict
  counts over the whole set). CFD labels are much thinner than CRACK500's (cracks
  are 1.6% of CFD pixels vs 4.5% of CRACK500 test pixels), so strict IoU will be
  lower partly because of label width, not only missed cracks. A tolerance metric
  can be added later without retraining (user decision, 22 Dec 2026: strict first).
- **Evidence:** 10-image dry run (nothing saved, nothing tuned): strict IoU about
  0.34-0.41, confirming the code works and scores are lower than on CRACK500.
- **Report section:** Methodology (evaluation), Results (generalisation), Limitations.
- **Draft wording:** *To test generalisation beyond synthetic noise, all models
  trained on CRACK500 were evaluated without retraining on the 118 annotated images
  of the CrackForest dataset (CFD), using the threshold chosen on CRACK500
  validation. Predictions were resized to CFD's native resolution and scored with the
  same strict pixel-level metrics.*
- **Status:** Final for strict metrics; tolerance metric optional, not yet done.
- **Outcome (22 Dec 2026, commit `cd0fd7a`, tags commit `d472f9d`):** IoU (3 seeds)
  U-Net clean 0.380 +/- 0.022, noisy 0.427 +/- 0.008 (every noisy seed above every
  clean seed; gain is recall, 0.51 -> 0.59); SegFormer clean 0.323 +/- 0.009, noisy
  0.322 +/- 0.013. U-Net beats SegFormer on CFD although SegFormer was slightly
  better on CRACK500. Stained images (12) show the same pattern; the shadow tag has
  one image only. Hypothesis (untested): SegFormer's 1/4-resolution output loses
  CFD's 2-4 px cracks.
- **Draft wording (results):** *On CFD, all models scored lower than on CRACK500
  (IoU 0.32-0.43), partly because CFD's annotations are much thinner. Noise-augmented
  training improved U-Net's IoU from 0.380 to 0.427, mainly through higher recall,
  whereas SegFormer was unchanged (0.323 vs 0.322). Unlike on CRACK500, U-Net
  outperformed SegFormer, which may reflect SegFormer's lower output resolution
  on very thin cracks.*

- ~~SegFormer recipe and size~~ Done 14 Dec 2026 (B5, B6).
- ~~SegFormer batch size~~ Done 14 Dec 2026 (B8).
- ~~Noisy training settings~~ Done 16 Dec 2026 (F2, F3).
- ~~Confirm severity parameters and number of levels~~ Done 14 Dec 2026 (E4, E5, E8).
