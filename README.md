# stereo-depth-gcnet-adabins

Stereo depth estimation using **GCNet** (geometry and context network) combined with **Adaptive Bins** for disparity regression, finetuned on KITTI 2015.

## Overview

The model builds a 4D cost volume from left/right stereo features, regularizes it with a 3D CNN (stacked hourglass), and produces a disparity map via Adaptive Bins — learning per-image, per-pixel bin attention rather than a fixed soft-argmax regression.

**Best result:** 7.71% 3-px error on KITTI 2015 val (finetune V5, epoch 11).

| Checkpoint | Val 3-px Error |
|---|---|
| `checkpoints/best_model_v5.tar` | **7.71%** |
| `checkpoints/best_model_v2.tar` | 8.01% |

## Architecture

The model (`stackhourglass` in `models/stackhourglass.py`) is a GCNet + AdaBins hybrid:

- **Feature extraction** — shared encoder producing left/right feature maps
- **Cost volume** — 4D concatenation volume of shape `[B, 2C, D/2, H/2, W/2]`, built via vectorized `unfold`/`flip` (no Python loop)
- **3D regularizer** — stacked hourglass 3D CNN producing refined cost volume
- **AdaBins head** — predicts adaptive bin centres and per-pixel attention weights; final disparity is the attention-weighted sum of bin centres

**Model size:** 2,513,728 parameters | **Max disparity:** 192

### Key modifications over the original GCNet

| # | Change | Why |
|---|---|---|
| 1 | Vectorized cost volume (`unfold`/`flip`) | Eliminated 96-step Python loop; keeps all ops on GPU |
| 2 | Auxiliary soft-argmax loss on raw cost volume | Gives the 3D regularizer a direct gradient signal; without it those layers receive no supervision |
| 3 | CosineAnnealingLR replaces step decay | Original decay only triggered at epoch ≥ 200 — never fired for default runs |

See `CHANGES.md` for full details on each modification.

## Loss Function

```
total = silog + α × chamfer + β × aux_silog
```

| Term | Weight | Description |
|---|---|---|
| `silog` | 1.0 | Scale-invariant log loss on final disparity |
| `chamfer` | α = 0.1 | 1D Chamfer distance between predicted bin centres and GT disparity samples |
| `aux_silog` | β = 0.5 | SiLog on soft-argmax disparity from raw cost volume |

## Requirements

- Python 3.7+
- PyTorch 1.6+
- torchvision
- scipy, PIL

## Usage

### Pretrain on Scene Flow

```bash
python main.py \
  --maxdisp 192 \
  --model stackhourglass \
  --datapath /path/to/sceneflow \
  --epochs 10 \
  --savemodel checkpoints/
```

### Finetune on KITTI 2015

```bash
python finetune.py \
  --maxdisp 192 \
  --model stackhourglass \
  --datatype 2015 \
  --datapath /path/to/kitti2015/training \
  --epochs 300 \
  --loadmodel checkpoints/best_model_v5.tar \
  --savemodel finetune_checkpoints/ \
  --lr 0.0001 \
  --patience 10
```

### Visualize predictions

```bash
python visualize.py \
  --checkpoint checkpoints/best_model_v5.tar \
  --dataset kitti \
  --kitti_path /path/to/kitti2015/training \
  --idxs 191,195,199 \
  --output results/comparison.png
```

| Flag | Default | Description |
|---|---|---|
| `--checkpoint` | `finetune_checkpoints/best_model.tar` | Model to load |
| `--dataset` | `kitti` | `kitti` or `monkaa` |
| `--idxs` | `190,193,197` | Comma-separated image indices |
| `--half` / `--no-half` | `--half` | fp16 inference |
| `--median_k` | `5` | Median filter kernel size (0 to disable) |
| `--lr_thresh` | `1.0` | Left-right consistency threshold (px) |

### Run on your own stereo pair

```bash
python Test_img.py \
  --loadmodel checkpoints/best_model_v5.tar \
  --leftimg left.png \
  --rightimg right.png
```

## Dataset Split (KITTI 2015)

| Split | Indices | Count |
|---|---|---|
| Train | `[0:180]` | 180 |
| Val | `[180:190]` | 10 |
| Test (held-out) | `[190:]` | remaining |

## Results

Qualitative comparison on the held-out KITTI 2015 test set (left image → GT disparity → predicted disparity → error map):

**Finetune V5 best (epoch 11, 7.71% val 3-px error)**
![V5 results](results/finetune_v5_best_epoch11_val7.71pct.png)

**Finetune V2 best (epoch 19, 8.01% val 3-px error)**
![V2 results](results/finetune_v2_best_epoch19_val8.01pct.png)

## Finetuning History

Full per-epoch metrics are in `FINETUNING_RESULTS.md`. Training ran in multiple phases:

- **V1** — 28 epochs from Scene Flow pretrained base; best 21.25% 3-px error
- **V2** — 19 epochs continuing from V1 best; reached **8.01%**
- **V5** — 21 epochs continuing from V2 best with updated loss weights; reached **7.71%**
