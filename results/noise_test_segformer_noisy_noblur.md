# Noise degradation: segformer_noisy_noblur, test split

1 runs: segformer_noisy_noblur_geom_imagenet_cosine_seed42. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5901 | +0.0000 | 0.7422 | 0.7236 | 0.7618 |
| shadow/mild | 0.5875 | +0.0025 | 0.7402 | 0.7252 | 0.7558 |
| shadow/medium | 0.5864 | +0.0037 | 0.7393 | 0.7262 | 0.7529 |
| shadow/severe | 0.5787 | +0.0114 | 0.7331 | 0.7213 | 0.7454 |
| stain/mild | 0.5877 | +0.0024 | 0.7403 | 0.7233 | 0.7582 |
| stain/medium | 0.5844 | +0.0057 | 0.7377 | 0.7199 | 0.7563 |
| stain/severe | 0.5762 | +0.0139 | 0.7311 | 0.7136 | 0.7496 |
| grain/mild | 0.5913 | -0.0012 | 0.7431 | 0.7217 | 0.7659 |
| grain/medium | 0.5901 | -0.0000 | 0.7422 | 0.7194 | 0.7666 |
| grain/severe | 0.5794 | +0.0106 | 0.7337 | 0.7118 | 0.7570 |
| blur/mild | 0.5922 | -0.0021 | 0.7439 | 0.7229 | 0.7661 |
| blur/medium | 0.5895 | +0.0006 | 0.7417 | 0.7158 | 0.7696 |
| blur/severe | 0.5571 | +0.0330 | 0.7156 | 0.6880 | 0.7454 |
| dark/mild | 0.5897 | +0.0003 | 0.7419 | 0.7246 | 0.7602 |
| dark/medium | 0.5863 | +0.0037 | 0.7392 | 0.7208 | 0.7587 |
| dark/severe | 0.5770 | +0.0131 | 0.7318 | 0.7006 | 0.7658 |
| bright/mild | 0.5885 | +0.0016 | 0.7409 | 0.7280 | 0.7543 |
| bright/medium | 0.5862 | +0.0039 | 0.7391 | 0.7302 | 0.7482 |
| bright/severe | 0.5832 | +0.0069 | 0.7367 | 0.7301 | 0.7435 |
