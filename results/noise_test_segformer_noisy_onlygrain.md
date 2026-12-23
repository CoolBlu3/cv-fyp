# Noise degradation: segformer_noisy_onlygrain, test split

3 runs: segformer_noisy_onlygrain_geom_imagenet_cosine_seed42, segformer_noisy_onlygrain_geom_imagenet_cosine_seed1, segformer_noisy_onlygrain_geom_imagenet_cosine_seed2. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5937 +/- 0.0016 | +0.0000 | 0.7451 | 0.7184 | 0.7739 |
| shadow/mild | 0.5818 +/- 0.0011 | +0.0120 | 0.7356 | 0.7087 | 0.7646 |
| shadow/medium | 0.5354 +/- 0.0021 | +0.0584 | 0.6974 | 0.6459 | 0.7578 |
| shadow/severe | 0.4350 +/- 0.0170 | +0.1588 | 0.6061 | 0.5168 | 0.7331 |
| stain/mild | 0.5722 +/- 0.0037 | +0.0215 | 0.7279 | 0.6888 | 0.7718 |
| stain/medium | 0.3686 +/- 0.0080 | +0.2251 | 0.5386 | 0.4142 | 0.7702 |
| stain/severe | 0.1713 +/- 0.0031 | +0.4224 | 0.2925 | 0.1794 | 0.7920 |
| grain/mild | 0.5934 +/- 0.0013 | +0.0003 | 0.7449 | 0.7182 | 0.7736 |
| grain/medium | 0.5920 +/- 0.0015 | +0.0017 | 0.7437 | 0.7157 | 0.7740 |
| grain/severe | 0.5848 +/- 0.0021 | +0.0089 | 0.7380 | 0.7108 | 0.7674 |
| blur/mild | 0.5925 +/- 0.0022 | +0.0012 | 0.7441 | 0.7125 | 0.7787 |
| blur/medium | 0.5762 +/- 0.0056 | +0.0176 | 0.7311 | 0.6973 | 0.7684 |
| blur/severe | 0.5433 +/- 0.0037 | +0.0505 | 0.7040 | 0.6663 | 0.7470 |
| dark/mild | 0.5611 +/- 0.0028 | +0.0326 | 0.7189 | 0.6358 | 0.8270 |
| dark/medium | 0.4774 +/- 0.0054 | +0.1164 | 0.6462 | 0.5194 | 0.8553 |
| dark/severe | 0.3863 +/- 0.0062 | +0.2074 | 0.5573 | 0.4416 | 0.7591 |
| bright/mild | 0.5715 +/- 0.0040 | +0.0223 | 0.7273 | 0.7525 | 0.7038 |
| bright/medium | 0.5100 +/- 0.0174 | +0.0838 | 0.6754 | 0.7772 | 0.5977 |
| bright/severe | 0.4427 +/- 0.0272 | +0.1511 | 0.6133 | 0.7940 | 0.5006 |
