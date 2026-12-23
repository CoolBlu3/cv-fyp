# Noise degradation: unet_noisy_onlygrain, test split

3 runs: noisy_onlygrain_geom_imagenet_cosine_seed42, noisy_onlygrain_geom_imagenet_cosine_seed1, noisy_onlygrain_geom_imagenet_cosine_seed2. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5894 +/- 0.0020 | +0.0000 | 0.7417 | 0.7144 | 0.7713 |
| shadow/mild | 0.5786 +/- 0.0010 | +0.0108 | 0.7331 | 0.6997 | 0.7700 |
| shadow/medium | 0.5178 +/- 0.0125 | +0.0716 | 0.6823 | 0.6142 | 0.7683 |
| shadow/severe | 0.3693 +/- 0.0347 | +0.2202 | 0.5387 | 0.4361 | 0.7155 |
| stain/mild | 0.5698 +/- 0.0022 | +0.0197 | 0.7259 | 0.6869 | 0.7699 |
| stain/medium | 0.3639 +/- 0.0271 | +0.2256 | 0.5332 | 0.4106 | 0.7641 |
| stain/severe | 0.1677 +/- 0.0024 | +0.4217 | 0.2872 | 0.1779 | 0.7464 |
| grain/mild | 0.5905 +/- 0.0020 | -0.0011 | 0.7426 | 0.7144 | 0.7733 |
| grain/medium | 0.5909 +/- 0.0015 | -0.0015 | 0.7429 | 0.7120 | 0.7768 |
| grain/severe | 0.5855 +/- 0.0005 | +0.0039 | 0.7386 | 0.7074 | 0.7729 |
| blur/mild | 0.5910 +/- 0.0020 | -0.0015 | 0.7429 | 0.7168 | 0.7712 |
| blur/medium | 0.5811 +/- 0.0074 | +0.0083 | 0.7350 | 0.7009 | 0.7732 |
| blur/severe | 0.5413 +/- 0.0103 | +0.0482 | 0.7023 | 0.6543 | 0.7587 |
| dark/mild | 0.5279 +/- 0.0104 | +0.0616 | 0.6910 | 0.5980 | 0.8190 |
| dark/medium | 0.3662 +/- 0.0578 | +0.2232 | 0.5344 | 0.4030 | 0.8185 |
| dark/severe | 0.2005 +/- 0.0596 | +0.3890 | 0.3313 | 0.2554 | 0.6213 |
| bright/mild | 0.5391 +/- 0.0116 | +0.0503 | 0.7005 | 0.7629 | 0.6480 |
| bright/medium | 0.3206 +/- 0.0453 | +0.2688 | 0.4844 | 0.8081 | 0.3483 |
| bright/severe | 0.1043 +/- 0.0349 | +0.4851 | 0.1877 | 0.8364 | 0.1069 |
