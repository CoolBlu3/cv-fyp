# Figures

All image figures use training images only, never test images. Result figures (heatmap)
are drawn from saved result JSONs, never by re-running the test set. Regenerate any of
them from the project root with the script listed.

| Figure | Shows | Script |
|---|---|---|
| `noise_preview_{1,2,3}.png` | every noise type at clean / mild / medium / severe | `uv run python -m scripts.make_noise_preview` |
| `builtin_vs_custom.png` | built-in vs custom shadows and stains (below) | `uv run python -m scripts.compare_builtin_vs_custom` |
| `dark_severity_compare.png` | severe dark at gamma 3.0 vs 2.6 vs 2.4 (DECISIONS E5) | `uv run python -m scripts.check_dark_severity` |
| `transfer_heatmap.png` | severe-level test IoU for every training setting (no noise, all-but-one, grain only, all 6) x tested noise; red outline = noise type unseen in training (DECISIONS F5, F6) | `uv run python -m scripts.make_transfer_heatmap` |
| `cfd_contact_{1..4}.png` | the 118 labelled CFD photos as numbered thumbnails, for tagging by hand (photos only) | `uv run python -m scripts.make_cfd_contact_sheets` |
| `predict/` | old single-image demo output of `predict.py` | `uv run predict.py` |

## Built-in vs custom noise: shadows and stains

`builtin_vs_custom.png` shows why shadows and stains use custom OpenCV transforms instead of
Albumentations' built-in `RandomShadow` and `Spatter`.

Columns: clean, mild, medium, severe.

| Row | Source | Verdict |
|---|---|---|
| RandomShadow | Albumentations built-in | Rejected: hard-edged, spiky triangles; overlaps stack darker. Looks like a glitch, not a shadow. |
| SoftShadows | Custom (OpenCV) | Used: large polygons with soft, blurred edges (penumbra), no stacking, slight blue tint. |
| Spatter (mud) | Albumentations built-in | Rejected: simulates dirt on the camera **lens** (ImageNet-C "spatter"). Gives speckle or an overall blue tint, not road stains. |
| Spatter (rain) | Albumentations built-in | Rejected: water on the lens; washes the image out with bright speckle. |
| Stains | Custom (OpenCV) | Used: distinct, irregular, brownish oil spots on the road surface. |

Uses training image #632 (`20160325_185829_1281_721.jpg`), never a test image.
Built-in parameters are matched to the custom severities as closely as their options
allow. Full rationale: `CHANGELOG.md`, section 10.
