# Noise degradation: segformer_noisy, test split

3 runs: segformer_noisy_geom_imagenet_cosine_seed42, segformer_noisy_geom_imagenet_cosine_seed1, segformer_noisy_geom_imagenet_cosine_seed2. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5914 +/- 0.0022 | +0.0000 | 0.7432 | 0.7242 | 0.7635 |
| shadow/mild | 0.5887 +/- 0.0027 | +0.0027 | 0.7411 | 0.7254 | 0.7577 |
| shadow/medium | 0.5862 +/- 0.0027 | +0.0052 | 0.7392 | 0.7259 | 0.7532 |
| shadow/severe | 0.5781 +/- 0.0018 | +0.0133 | 0.7327 | 0.7238 | 0.7418 |
| stain/mild | 0.5880 +/- 0.0034 | +0.0034 | 0.7405 | 0.7234 | 0.7588 |
| stain/medium | 0.5863 +/- 0.0035 | +0.0051 | 0.7392 | 0.7166 | 0.7634 |
| stain/severe | 0.5775 +/- 0.0031 | +0.0139 | 0.7322 | 0.7101 | 0.7557 |
| grain/mild | 0.5920 +/- 0.0028 | -0.0006 | 0.7437 | 0.7249 | 0.7637 |
| grain/medium | 0.5894 +/- 0.0022 | +0.0020 | 0.7417 | 0.7229 | 0.7616 |
| grain/severe | 0.5780 +/- 0.0031 | +0.0134 | 0.7326 | 0.7133 | 0.7529 |
| blur/mild | 0.5918 +/- 0.0030 | -0.0004 | 0.7436 | 0.7259 | 0.7622 |
| blur/medium | 0.5919 +/- 0.0041 | -0.0005 | 0.7436 | 0.7221 | 0.7668 |
| blur/severe | 0.5819 +/- 0.0023 | +0.0094 | 0.7357 | 0.7004 | 0.7752 |
| dark/mild | 0.5897 +/- 0.0022 | +0.0017 | 0.7419 | 0.7241 | 0.7609 |
| dark/medium | 0.5842 +/- 0.0031 | +0.0071 | 0.7376 | 0.7146 | 0.7626 |
| dark/severe | 0.5735 +/- 0.0056 | +0.0178 | 0.7290 | 0.6918 | 0.7709 |
| bright/mild | 0.5906 +/- 0.0023 | +0.0008 | 0.7426 | 0.7266 | 0.7595 |
| bright/medium | 0.5885 +/- 0.0033 | +0.0029 | 0.7409 | 0.7273 | 0.7552 |
| bright/severe | 0.5852 +/- 0.0043 | +0.0062 | 0.7383 | 0.7264 | 0.7509 |
