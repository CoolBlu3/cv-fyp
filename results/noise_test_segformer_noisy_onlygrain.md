# Noise degradation: segformer_noisy_onlygrain, test split

1 runs: segformer_noisy_onlygrain_geom_imagenet_cosine_seed42. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5939 | +0.0000 | 0.7452 | 0.7214 | 0.7707 |
| shadow/mild | 0.5818 | +0.0121 | 0.7356 | 0.7109 | 0.7621 |
| shadow/medium | 0.5378 | +0.0561 | 0.6994 | 0.6483 | 0.7594 |
| shadow/severe | 0.4478 | +0.1462 | 0.6186 | 0.5276 | 0.7475 |
| stain/mild | 0.5749 | +0.0190 | 0.7301 | 0.6973 | 0.7661 |
| stain/medium | 0.3772 | +0.2167 | 0.5478 | 0.4267 | 0.7649 |
| stain/severe | 0.1729 | +0.4210 | 0.2948 | 0.1812 | 0.7911 |
| grain/mild | 0.5932 | +0.0008 | 0.7446 | 0.7218 | 0.7690 |
| grain/medium | 0.5914 | +0.0025 | 0.7433 | 0.7178 | 0.7707 |
| grain/severe | 0.5846 | +0.0093 | 0.7379 | 0.7114 | 0.7664 |
| blur/mild | 0.5934 | +0.0005 | 0.7448 | 0.7155 | 0.7767 |
| blur/medium | 0.5774 | +0.0165 | 0.7321 | 0.7064 | 0.7597 |
| blur/severe | 0.5425 | +0.0514 | 0.7034 | 0.6834 | 0.7246 |
| dark/mild | 0.5636 | +0.0303 | 0.7209 | 0.6399 | 0.8254 |
| dark/medium | 0.4831 | +0.1108 | 0.6515 | 0.5294 | 0.8468 |
| dark/severe | 0.3860 | +0.2079 | 0.5570 | 0.4609 | 0.7037 |
| bright/mild | 0.5756 | +0.0184 | 0.7306 | 0.7497 | 0.7125 |
| bright/medium | 0.5301 | +0.0639 | 0.6929 | 0.7671 | 0.6317 |
| bright/severe | 0.4729 | +0.1211 | 0.6421 | 0.7850 | 0.5432 |
