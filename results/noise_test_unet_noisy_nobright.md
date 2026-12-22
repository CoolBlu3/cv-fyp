# Noise degradation: unet_noisy_nobright, test split

1 runs: noisy_nobright_geom_imagenet_cosine_seed42. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5911 | +0.0000 | 0.7430 | 0.7124 | 0.7764 |
| shadow/mild | 0.5898 | +0.0013 | 0.7420 | 0.7119 | 0.7747 |
| shadow/medium | 0.5881 | +0.0030 | 0.7406 | 0.7088 | 0.7755 |
| shadow/severe | 0.5810 | +0.0101 | 0.7350 | 0.6990 | 0.7749 |
| stain/mild | 0.5885 | +0.0027 | 0.7409 | 0.7089 | 0.7760 |
| stain/medium | 0.5845 | +0.0067 | 0.7378 | 0.7057 | 0.7729 |
| stain/severe | 0.5725 | +0.0186 | 0.7281 | 0.6948 | 0.7649 |
| grain/mild | 0.5948 | -0.0037 | 0.7459 | 0.7206 | 0.7731 |
| grain/medium | 0.5944 | -0.0033 | 0.7456 | 0.7142 | 0.7800 |
| grain/severe | 0.5861 | +0.0051 | 0.7390 | 0.7031 | 0.7788 |
| blur/mild | 0.5899 | +0.0012 | 0.7421 | 0.7220 | 0.7633 |
| blur/medium | 0.5908 | +0.0004 | 0.7428 | 0.7210 | 0.7659 |
| blur/severe | 0.5848 | +0.0063 | 0.7380 | 0.7078 | 0.7710 |
| dark/mild | 0.5842 | +0.0069 | 0.7376 | 0.6956 | 0.7850 |
| dark/medium | 0.5769 | +0.0142 | 0.7317 | 0.6774 | 0.7955 |
| dark/severe | 0.5562 | +0.0350 | 0.7148 | 0.6358 | 0.8161 |
| bright/mild | 0.5569 | +0.0343 | 0.7154 | 0.7556 | 0.6792 |
| bright/medium | 0.4111 | +0.1801 | 0.5826 | 0.7987 | 0.4586 |
| bright/severe | 0.2065 | +0.3847 | 0.3423 | 0.8114 | 0.2169 |
