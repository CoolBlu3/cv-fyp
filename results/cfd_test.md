# Zero-shot test on CFD (trained on CRACK500 only)

Strict pixel-exact crack-class metrics at CFD's native 480x320, each run at its CRACK500 clean-validation threshold. Mean +/- std over runs.

| Model | Images | n | IoU | F1 | Precision | Recall |
|---|---|---|---|---|---|---|
| unet_clean (3 runs) | all | 118 | 0.3800 +/- 0.0221 | 0.5504 +/- 0.0234 | 0.6107 | 0.5053 |
| unet_clean (3 runs) | clean | 105 | 0.3791 +/- 0.0243 | 0.5495 +/- 0.0258 | 0.6178 | 0.4992 |
| unet_clean (3 runs) | shadow | 1 | 0.0278 +/- 0.0273 | 0.0531 +/- 0.0519 | 0.3494 | 0.0290 |
| unet_clean (3 runs) | stain | 12 | 0.4202 +/- 0.0072 | 0.5917 +/- 0.0071 | 0.5564 | 0.6367 |
| unet_noisy (3 runs) | all | 118 | 0.4266 +/- 0.0076 | 0.5980 +/- 0.0075 | 0.6076 | 0.5910 |
| unet_noisy (3 runs) | clean | 105 | 0.4241 +/- 0.0087 | 0.5956 +/- 0.0085 | 0.6130 | 0.5818 |
| unet_noisy (3 runs) | shadow | 1 | 0.3769 +/- 0.0189 | 0.5473 +/- 0.0198 | 0.6475 | 0.4785 |
| unet_noisy (3 runs) | stain | 12 | 0.4552 +/- 0.0040 | 0.6256 +/- 0.0038 | 0.5616 | 0.7071 |
| segformer_clean (3 runs) | all | 118 | 0.3229 +/- 0.0088 | 0.4881 +/- 0.0101 | 0.5382 | 0.4470 |
| segformer_clean (3 runs) | clean | 105 | 0.3195 +/- 0.0093 | 0.4843 +/- 0.0107 | 0.5500 | 0.4331 |
| segformer_clean (3 runs) | shadow | 1 | 0.4114 +/- 0.0257 | 0.5827 +/- 0.0256 | 0.5302 | 0.6787 |
| segformer_clean (3 runs) | stain | 12 | 0.3405 +/- 0.0038 | 0.5081 +/- 0.0042 | 0.4603 | 0.5674 |
| segformer_noisy (3 runs) | all | 118 | 0.3224 +/- 0.0125 | 0.4875 +/- 0.0143 | 0.5544 | 0.4360 |
| segformer_noisy (3 runs) | clean | 105 | 0.3182 +/- 0.0140 | 0.4827 +/- 0.0162 | 0.5665 | 0.4214 |
| segformer_noisy (3 runs) | shadow | 1 | 0.4369 +/- 0.0145 | 0.6081 +/- 0.0140 | 0.5604 | 0.6653 |
| segformer_noisy (3 runs) | stain | 12 | 0.3451 +/- 0.0008 | 0.5131 +/- 0.0009 | 0.4717 | 0.5639 |
