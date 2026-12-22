# Noise degradation: unet_noisy_noblur, test split

3 runs: noisy_noblur_geom_imagenet_cosine_seed42, noisy_noblur_geom_imagenet_cosine_seed1, noisy_noblur_geom_imagenet_cosine_seed2. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5890 +/- 0.0034 | +0.0000 | 0.7413 | 0.7132 | 0.7718 |
| shadow/mild | 0.5879 +/- 0.0030 | +0.0011 | 0.7404 | 0.7139 | 0.7691 |
| shadow/medium | 0.5854 +/- 0.0031 | +0.0036 | 0.7385 | 0.7124 | 0.7666 |
| shadow/severe | 0.5756 +/- 0.0043 | +0.0134 | 0.7306 | 0.7075 | 0.7554 |
| stain/mild | 0.5864 +/- 0.0034 | +0.0026 | 0.7393 | 0.7112 | 0.7697 |
| stain/medium | 0.5818 +/- 0.0034 | +0.0072 | 0.7356 | 0.7100 | 0.7632 |
| stain/severe | 0.5678 +/- 0.0052 | +0.0211 | 0.7244 | 0.7070 | 0.7427 |
| grain/mild | 0.5916 +/- 0.0029 | -0.0026 | 0.7434 | 0.7172 | 0.7716 |
| grain/medium | 0.5914 +/- 0.0024 | -0.0025 | 0.7433 | 0.7145 | 0.7746 |
| grain/severe | 0.5797 +/- 0.0025 | +0.0093 | 0.7339 | 0.7057 | 0.7646 |
| blur/mild | 0.5901 +/- 0.0040 | -0.0011 | 0.7422 | 0.7233 | 0.7621 |
| blur/medium | 0.5631 +/- 0.0111 | +0.0259 | 0.7204 | 0.7108 | 0.7304 |
| blur/severe | 0.4703 +/- 0.0364 | +0.1187 | 0.6391 | 0.6679 | 0.6143 |
| dark/mild | 0.5884 +/- 0.0032 | +0.0006 | 0.7409 | 0.7109 | 0.7735 |
| dark/medium | 0.5831 +/- 0.0032 | +0.0059 | 0.7367 | 0.7054 | 0.7710 |
| dark/severe | 0.5697 +/- 0.0008 | +0.0193 | 0.7259 | 0.6811 | 0.7774 |
| bright/mild | 0.5861 +/- 0.0044 | +0.0029 | 0.7390 | 0.7172 | 0.7623 |
| bright/medium | 0.5878 +/- 0.0042 | +0.0011 | 0.7404 | 0.7097 | 0.7741 |
| bright/severe | 0.5848 +/- 0.0043 | +0.0041 | 0.7380 | 0.7082 | 0.7707 |
