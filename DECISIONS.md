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
- **Status:** Draft.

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
- **Status:** Final (parameters Draft, see E5).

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
- **Status:** Draft (confirm; consider whether 5 levels are worth it).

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
- **Status:** dark confirmed; other parameters Draft (confirm with supervisor using the
  preview grids).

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
- **Status:** Final (implementation pending).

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
  including for noise-trained models.
- **Reason:** keeps the selection rule identical across every experiment.
- **Status:** Draft (planned).

---

## Pending decisions
- **SegFormer recipe:** same training recipe as U-Net, or SegFormer's standard recipe
  (AdamW, lr about 6e-5, polynomial decay)? Either is defensible if stated.
- **SegFormer size:** MiT-B2 (about 27M parameters) to match U-Net-ResNet34 (about 24M).
- **Noisy training:** probability of applying noise (e.g. 50%), which severities, and
  whether to hold out noise types or the severe level to test generalisation to
  unseen noise.
- **Confirm severity parameters** (E5; severe dark already confirmed) and the number
  of levels (E4).
