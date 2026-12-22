# Noise degradation: unet_noisy_nograin, test split

1 runs: noisy_nograin_geom_imagenet_cosine_seed42. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5888 | +0.0000 | 0.7412 | 0.7105 | 0.7747 |
| shadow/mild | 0.5888 | +0.0000 | 0.7412 | 0.7131 | 0.7716 |
| shadow/medium | 0.5863 | +0.0025 | 0.7392 | 0.7163 | 0.7636 |
| shadow/severe | 0.5762 | +0.0127 | 0.7311 | 0.7173 | 0.7454 |
| stain/mild | 0.5864 | +0.0025 | 0.7393 | 0.7085 | 0.7728 |
| stain/medium | 0.5833 | +0.0056 | 0.7368 | 0.7093 | 0.7666 |
| stain/severe | 0.5654 | +0.0234 | 0.7224 | 0.7085 | 0.7369 |
| grain/mild | 0.5378 | +0.0511 | 0.6994 | 0.7595 | 0.6481 |
| grain/medium | 0.4308 | +0.1580 | 0.6022 | 0.7824 | 0.4895 |
| grain/severe | 0.2509 | +0.3379 | 0.4012 | 0.8115 | 0.2665 |
| blur/mild | 0.5859 | +0.0029 | 0.7389 | 0.7083 | 0.7722 |
| blur/medium | 0.5825 | +0.0064 | 0.7362 | 0.6916 | 0.7869 |
| blur/severe | 0.5671 | +0.0218 | 0.7237 | 0.6677 | 0.7900 |
| dark/mild | 0.5897 | -0.0009 | 0.7419 | 0.7057 | 0.7820 |
| dark/medium | 0.5793 | +0.0095 | 0.7336 | 0.6958 | 0.7758 |
| dark/severe | 0.5621 | +0.0267 | 0.7197 | 0.6623 | 0.7880 |
| bright/mild | 0.5870 | +0.0019 | 0.7397 | 0.7152 | 0.7660 |
| bright/medium | 0.5857 | +0.0031 | 0.7387 | 0.6967 | 0.7862 |
| bright/severe | 0.5756 | +0.0132 | 0.7306 | 0.6974 | 0.7671 |
