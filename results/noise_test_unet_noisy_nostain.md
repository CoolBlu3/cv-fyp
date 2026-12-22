# Noise degradation: unet_noisy_nostain, test split

1 runs: noisy_nostain_geom_imagenet_cosine_seed42. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5883 | +0.0000 | 0.7408 | 0.7171 | 0.7661 |
| shadow/mild | 0.5877 | +0.0006 | 0.7404 | 0.7174 | 0.7649 |
| shadow/medium | 0.5871 | +0.0012 | 0.7399 | 0.7167 | 0.7645 |
| shadow/severe | 0.5779 | +0.0104 | 0.7325 | 0.7148 | 0.7511 |
| stain/mild | 0.5641 | +0.0242 | 0.7213 | 0.6826 | 0.7647 |
| stain/medium | 0.3817 | +0.2067 | 0.5525 | 0.4352 | 0.7562 |
| stain/severe | 0.1842 | +0.4041 | 0.3112 | 0.1981 | 0.7251 |
| grain/mild | 0.5907 | -0.0024 | 0.7427 | 0.7182 | 0.7689 |
| grain/medium | 0.5922 | -0.0039 | 0.7439 | 0.7138 | 0.7766 |
| grain/severe | 0.5854 | +0.0029 | 0.7385 | 0.7054 | 0.7749 |
| blur/mild | 0.5885 | -0.0002 | 0.7410 | 0.7252 | 0.7574 |
| blur/medium | 0.5891 | -0.0008 | 0.7414 | 0.7161 | 0.7685 |
| blur/severe | 0.5789 | +0.0094 | 0.7333 | 0.6979 | 0.7724 |
| dark/mild | 0.5914 | -0.0031 | 0.7432 | 0.7129 | 0.7763 |
| dark/medium | 0.5853 | +0.0031 | 0.7384 | 0.7074 | 0.7722 |
| dark/severe | 0.5697 | +0.0186 | 0.7259 | 0.6770 | 0.7824 |
| bright/mild | 0.5846 | +0.0037 | 0.7379 | 0.7226 | 0.7539 |
| bright/medium | 0.5888 | -0.0004 | 0.7411 | 0.7120 | 0.7728 |
| bright/severe | 0.5832 | +0.0051 | 0.7367 | 0.7154 | 0.7594 |
