# Noise degradation: unet_noisy_onlygrain, test split

1 runs: noisy_onlygrain_geom_imagenet_cosine_seed42. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5872 | +0.0000 | 0.7399 | 0.7217 | 0.7590 |
| shadow/mild | 0.5798 | +0.0074 | 0.7340 | 0.7115 | 0.7579 |
| shadow/medium | 0.5317 | +0.0555 | 0.6943 | 0.6453 | 0.7514 |
| shadow/severe | 0.4083 | +0.1789 | 0.5798 | 0.5089 | 0.6737 |
| stain/mild | 0.5715 | +0.0157 | 0.7273 | 0.6998 | 0.7572 |
| stain/medium | 0.3924 | +0.1948 | 0.5636 | 0.4516 | 0.7496 |
| stain/severe | 0.1688 | +0.4184 | 0.2889 | 0.1802 | 0.7269 |
| grain/mild | 0.5883 | -0.0011 | 0.7408 | 0.7222 | 0.7603 |
| grain/medium | 0.5898 | -0.0026 | 0.7420 | 0.7205 | 0.7649 |
| grain/severe | 0.5857 | +0.0015 | 0.7387 | 0.7186 | 0.7600 |
| blur/mild | 0.5900 | -0.0028 | 0.7421 | 0.7270 | 0.7579 |
| blur/medium | 0.5895 | -0.0023 | 0.7418 | 0.7218 | 0.7629 |
| blur/severe | 0.5530 | +0.0342 | 0.7122 | 0.6811 | 0.7462 |
| dark/mild | 0.5377 | +0.0495 | 0.6993 | 0.6176 | 0.8060 |
| dark/medium | 0.4319 | +0.1553 | 0.6033 | 0.4999 | 0.7605 |
| dark/severe | 0.2686 | +0.3186 | 0.4235 | 0.4090 | 0.4390 |
| bright/mild | 0.5269 | +0.0603 | 0.6902 | 0.7752 | 0.6220 |
| bright/medium | 0.2719 | +0.3153 | 0.4276 | 0.8327 | 0.2877 |
| bright/severe | 0.0669 | +0.5203 | 0.1255 | 0.8751 | 0.0676 |
