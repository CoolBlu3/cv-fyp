# Noise degradation: unet_noisy_noshadow, test split

1 runs: noisy_noshadow_geom_imagenet_cosine_seed42. Threshold per run chosen on clean validation. Mean +/- std over runs.

| Condition | IoU | Drop vs clean | F1 | Precision | Recall |
|---|---|---|---|---|---|
| clean | 0.5903 | +0.0000 | 0.7424 | 0.7133 | 0.7739 |
| shadow/mild | 0.5866 | +0.0037 | 0.7394 | 0.7116 | 0.7695 |
| shadow/medium | 0.5675 | +0.0228 | 0.7241 | 0.6896 | 0.7623 |
| shadow/severe | 0.5071 | +0.0832 | 0.6729 | 0.6230 | 0.7315 |
| stain/mild | 0.5871 | +0.0032 | 0.7398 | 0.7101 | 0.7722 |
| stain/medium | 0.5826 | +0.0077 | 0.7362 | 0.7072 | 0.7677 |
| stain/severe | 0.5681 | +0.0223 | 0.7245 | 0.7027 | 0.7478 |
| grain/mild | 0.5922 | -0.0018 | 0.7438 | 0.7185 | 0.7710 |
| grain/medium | 0.5915 | -0.0012 | 0.7434 | 0.7140 | 0.7753 |
| grain/severe | 0.5830 | +0.0074 | 0.7365 | 0.7105 | 0.7646 |
| blur/mild | 0.5899 | +0.0004 | 0.7421 | 0.7190 | 0.7666 |
| blur/medium | 0.5893 | +0.0010 | 0.7416 | 0.7089 | 0.7774 |
| blur/severe | 0.5796 | +0.0107 | 0.7339 | 0.6897 | 0.7840 |
| dark/mild | 0.5898 | +0.0005 | 0.7420 | 0.7124 | 0.7741 |
| dark/medium | 0.5857 | +0.0046 | 0.7387 | 0.7122 | 0.7674 |
| dark/severe | 0.5766 | +0.0138 | 0.7314 | 0.6898 | 0.7784 |
| bright/mild | 0.5909 | -0.0006 | 0.7428 | 0.7203 | 0.7668 |
| bright/medium | 0.5923 | -0.0020 | 0.7440 | 0.7092 | 0.7823 |
| bright/severe | 0.5884 | +0.0019 | 0.7408 | 0.7057 | 0.7797 |
