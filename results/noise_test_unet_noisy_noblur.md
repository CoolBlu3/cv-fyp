# Noise degradation: unet_noisy_noblur, test split

1 runs: noisy_noblur_geom_imagenet_cosine_seed42. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5853 | +0.0000 | 0.7384 | 0.7140 | 0.7645 |
| shadow/mild | 0.5845 | +0.0008 | 0.7378 | 0.7154 | 0.7616 |
| shadow/medium | 0.5823 | +0.0030 | 0.7360 | 0.7149 | 0.7583 |
| shadow/severe | 0.5718 | +0.0135 | 0.7276 | 0.7102 | 0.7458 |
| stain/mild | 0.5825 | +0.0027 | 0.7362 | 0.7113 | 0.7629 |
| stain/medium | 0.5782 | +0.0071 | 0.7327 | 0.7102 | 0.7568 |
| stain/severe | 0.5662 | +0.0191 | 0.7230 | 0.7062 | 0.7407 |
| grain/mild | 0.5888 | -0.0035 | 0.7412 | 0.7221 | 0.7614 |
| grain/medium | 0.5886 | -0.0034 | 0.7411 | 0.7213 | 0.7620 |
| grain/severe | 0.5784 | +0.0069 | 0.7329 | 0.7135 | 0.7533 |
| blur/mild | 0.5912 | -0.0059 | 0.7431 | 0.7235 | 0.7637 |
| blur/medium | 0.5696 | +0.0156 | 0.7258 | 0.7117 | 0.7405 |
| blur/severe | 0.4621 | +0.1232 | 0.6321 | 0.6821 | 0.5889 |
| dark/mild | 0.5853 | -0.0000 | 0.7384 | 0.7102 | 0.7689 |
| dark/medium | 0.5795 | +0.0058 | 0.7338 | 0.7064 | 0.7633 |
| dark/severe | 0.5696 | +0.0157 | 0.7258 | 0.6818 | 0.7759 |
| bright/mild | 0.5831 | +0.0022 | 0.7366 | 0.7186 | 0.7556 |
| bright/medium | 0.5889 | -0.0036 | 0.7412 | 0.7078 | 0.7780 |
| bright/severe | 0.5891 | -0.0039 | 0.7415 | 0.7045 | 0.7825 |
