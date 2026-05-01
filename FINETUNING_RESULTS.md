# Finetuning Performance Across Epochs

Two-phase finetuning of GCNet + Adaptive Bins on KITTI stereo data.

- **Phase 1** (`finetune_checkpoints/`): 28 epochs starting from the pretrained GCNet+AdaBins base model.
- **Phase 2** (`finetune_checkpoints_v2/`): 19 epochs continuing from the Phase 1 best checkpoint (epoch 28, 21.25%).

Metric: **Val 3-px Error** — percentage of pixels where disparity error > 3px (lower is better).

---

## Performance Table

| Global Epoch | Phase 2 Epoch | Phase | Train Loss | Val 3-px Error (%) | Notes |
|:---:|:---:|:---|:---:|:---:|:---|
| 0 | — | Base Model (pre-finetune) | — | — | Starting checkpoint |
| 1 | — | Phase 1 | 0.6586 | 84.58 | |
| 2 | — | Phase 1 | 0.5724 | 69.94 | |
| 3 | — | Phase 1 | 0.5700 | 56.69 | |
| 4 | — | Phase 1 | 0.5187 | 65.86 | |
| 5 | — | Phase 1 | 0.5065 | 65.69 | |
| 6 | — | Phase 1 | 0.5339 | 46.37 | |
| 7 | — | Phase 1 | 0.4889 | 55.96 | |
| 8 | — | Phase 1 | 0.4910 | 52.66 | |
| 9 | — | Phase 1 | 0.4629 | 51.79 | |
| 10 | — | Phase 1 | 0.4675 | 38.63 | |
| 11 | — | Phase 1 | 0.4578 | 31.45 | |
| 12 | — | Phase 1 | 0.4737 | 39.20 | |
| 13 | — | Phase 1 | 0.4582 | 54.50 | |
| 14 | — | Phase 1 | 0.4340 | 34.22 | |
| 15 | — | Phase 1 | 0.4488 | 82.46 | |
| 16 | — | Phase 1 | 0.4342 | 29.34 | |
| 17 | — | Phase 1 | 0.4234 | 36.09 | |
| 18 | — | Phase 1 | 0.4078 | 39.18 | |
| 19 | — | Phase 1 | 0.4195 | 35.52 | |
| 20 | — | Phase 1 | 0.4294 | 31.79 | |
| 21 | — | Phase 1 | 0.4248 | 27.58 | |
| 22 | — | Phase 1 | 0.4102 | 28.84 | |
| 23 | — | Phase 1 | 0.4278 | 35.59 | |
| 24 | — | Phase 1 | 0.4238 | 25.96 | |
| 25 | — | Phase 1 | 0.4489 | 59.11 | |
| 26 | — | Phase 1 | 0.3965 | 26.85 | |
| 27 | — | Phase 1 | 0.4076 | 50.88 | |
| **28** | **0** | **Phase 1 → Phase 2 Base** | **0.4037** | **21.25** | **Phase 1 Best — used to seed Phase 2** |
| 29 | 1 | Phase 2 | 0.3829 | 12.45 | |
| 30 | 2 | Phase 2 | 0.3710 | 9.45 | Phase 2 new best |
| 31 | 3 | Phase 2 | 0.3662 | 10.42 | |
| 32 | 4 | Phase 2 | 0.3596 | 16.23 | |
| 33 | 5 | Phase 2 | 0.3875 | 29.71 | |
| 34 | 6 | Phase 2 | 0.3756 | 18.97 | |
| 35 | 7 | Phase 2 | 0.3795 | 10.46 | |
| 36 | 8 | Phase 2 | 0.3759 | 8.80 | Phase 2 new best |
| 37 | 9 | Phase 2 | 0.3751 | 28.71 | |
| 38 | 10 | Phase 2 | 0.3814 | 11.39 | |
| 39 | 11 | Phase 2 | 0.3836 | 9.59 | |
| 40 | 12 | Phase 2 | 0.3668 | 20.70 | |
| 41 | 13 | Phase 2 | 0.3678 | 23.13 | |
| 42 | 14 | Phase 2 | 0.3560 | 11.26 | |
| 43 | 15 | Phase 2 | 0.3700 | 8.55 | Phase 2 new best |
| 44 | 16 | Phase 2 | 0.3787 | 11.20 | |
| 45 | 17 | Phase 2 | 0.3537 | 20.81 | |
| 46 | 18 | Phase 2 | 0.3823 | 19.26 | |
| **47** | **19** | **Phase 2** | **0.3681** | **8.01** | **Overall Best — `finetune_checkpoints_v2/best_model.tar`** |

---

## Summary

| | Phase 1 | Phase 2 |
|:---|:---:|:---:|
| Epochs | 1 – 28 | 1 – 19 (global 29 – 47) |
| Starting val 3-px error | 84.58% | 21.25% |
| Best val 3-px error | 21.25% (epoch 28) | **8.01% (epoch 19)** |
| Best checkpoint | `finetune_checkpoints/best_model.tar` | `finetune_checkpoints_v2/best_model.tar` |

The overall best model is **`finetune_checkpoints_v2/best_model.tar`** (global epoch 47 / Phase 2 epoch 19) with a val 3-px error of **8.01%**.
