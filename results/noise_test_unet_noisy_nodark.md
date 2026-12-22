# Noise degradation: unet_noisy_nodark, test split

1 runs: noisy_nodark_geom_imagenet_cosine_seed42. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5866 | +0.0000 | 0.7395 | 0.7144 | 0.7663 |
| shadow/mild | 0.5850 | +0.0016 | 0.7382 | 0.7141 | 0.7640 |
| shadow/medium | 0.5818 | +0.0048 | 0.7356 | 0.7131 | 0.7596 |
| shadow/severe | 0.5725 | +0.0141 | 0.7282 | 0.7074 | 0.7502 |
| stain/mild | 0.5828 | +0.0038 | 0.7365 | 0.7106 | 0.7643 |
| stain/medium | 0.5801 | +0.0066 | 0.7342 | 0.7090 | 0.7613 |
| stain/severe | 0.5654 | +0.0213 | 0.7224 | 0.6910 | 0.7568 |
| grain/mild | 0.5912 | -0.0045 | 0.7431 | 0.7180 | 0.7700 |
| grain/medium | 0.5941 | -0.0075 | 0.7454 | 0.7185 | 0.7744 |
| grain/severe | 0.5839 | +0.0027 | 0.7373 | 0.7100 | 0.7667 |
| blur/mild | 0.5870 | -0.0004 | 0.7398 | 0.7229 | 0.7574 |
| blur/medium | 0.5895 | -0.0028 | 0.7417 | 0.7223 | 0.7622 |
| blur/severe | 0.5809 | +0.0058 | 0.7349 | 0.6975 | 0.7765 |
| dark/mild | 0.5640 | +0.0226 | 0.7212 | 0.6505 | 0.8092 |
| dark/medium | 0.4948 | +0.0918 | 0.6620 | 0.5630 | 0.8034 |
| dark/severe | 0.3892 | +0.1975 | 0.5603 | 0.4784 | 0.6761 |
| bright/mild | 0.5852 | +0.0014 | 0.7384 | 0.7312 | 0.7457 |
| bright/medium | 0.5929 | -0.0063 | 0.7444 | 0.7162 | 0.7749 |
| bright/severe | 0.5876 | -0.0010 | 0.7403 | 0.7164 | 0.7658 |
