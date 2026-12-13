# Built-in vs custom noise: shadows and stains

Shows why shadows and stains use custom OpenCV transforms instead of
Albumentations' built-in `RandomShadow` and `Spatter`.

- `builtin_vs_custom.png`: the figure (clean, mild, medium, severe for each row)
- `compare_builtin_vs_custom.py`: the code that generates it

Regenerate from the project root:

    uv run noise_comparison_builtin_vs_custom/compare_builtin_vs_custom.py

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
