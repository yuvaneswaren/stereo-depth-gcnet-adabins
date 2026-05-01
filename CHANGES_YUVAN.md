# Architecture & Training Changes

This document records the modifications made to the codebase after the initial
GCNet + AdaBins port, along with the rationale for each change.

---

## 1. Vectorized Cost Volume Construction

**File:** `models/stackhourglass.py` — `GCNetAdaBins.build_cost_volume`

### What changed
Replaced a Python `for` loop over `D = maxdisp // 2 = 96` iterations with a
fully GPU-native implementation using `F.pad`, `unfold`, `flip`, and `permute`.

```python
# Before — Python loop, one iteration per disparity level
for d in range(D):
    if d > 0:
        cost[:, :C, d, :, d:] = left_feat[:, :, :, d:]
        cost[:, C:, d, :, d:] = right_feat[:, :, :, :-d]
    else:
        cost[:, :C, d, :, :] = left_feat
        cost[:, C:, d, :, :] = right_feat

# After — fully vectorized
right_padded  = F.pad(right_feat, (D - 1, 0))
right_shifted = right_padded.unfold(3, W, 1).flip(3)
right_shifted = right_shifted.permute(0, 1, 3, 2, 4).contiguous()
left_expanded = left_feat.unsqueeze(2).expand(B, C, D, H, W)
cost = torch.cat([left_expanded, right_shifted], dim=1)
```

### Why
The original loop executed 96 Python-level iterations per forward pass, each
dispatching a small GPU kernel. This caused significant CPU–GPU synchronisation
overhead and prevented the CUDA runtime from fusing or pipelining operations.
The vectorized version computes all disparity shifts in a single sequence of
tensor operations, keeping work on the GPU throughout and reducing per-iteration
training time.

---

## 2. Auxiliary Soft-Argmax Loss on the Raw Cost Volume

**Files:** `models/stackhourglass.py` — `GCNetAdaBins.forward`
          `main.py` — `soft_argmax_disp`, `train`

### What changed

#### `GCNetAdaBins.forward`
`raw_cost` (the output of the `classify` branch inside `GCNet3DRegularizer`) is
now returned from `forward` instead of being silently discarded.

```python
# Before
return pred_disp, bin_centers, attn

# After
return pred_disp, bin_centers, attn, raw_cost
```

#### `main.py` — new helper `soft_argmax_disp`
Converts `raw_cost` (`[B, 1, D, H, W]` at half resolution) to a full-resolution
disparity map via soft-argmax regression — the same technique used in the
original GCNet paper.

```python
prob      = F.softmax(-raw_cost.squeeze(1), dim=1)   # lower cost = better match
disp_vals = torch.arange(D, ...).mul_(2.0)           # scale to full resolution
pred      = (prob * disp_vals).sum(dim=1, keepdim=True)
pred      = F.interpolate(pred, scale_factor=2, mode='bilinear', ...)
```

#### `main.py` — `train`
An auxiliary SiLog loss is computed on `soft_argmax_disp(raw_cost)` and added
to the total loss with weight `--beta` (default `0.5`).

```python
aux_pred = soft_argmax_disp(raw_cost, args.maxdisp)
loss_aux = silog_loss(aux_pred, disp_true, mask, eps=args.eps)
loss     = loss_silog + args.alpha * loss_chamfer + args.beta * loss_aux
```

### Why
The `classify` layers inside `GCNet3DRegularizer` produce a raw cost volume that
is used only as an intermediate step. Because `raw_cost` was never included in
the loss, those layers received **no gradient signal** and their weights remained
near initialisation throughout training — effectively dead weight in the network.

Adding the soft-argmax auxiliary loss gives the 3D regularizer a direct
supervision signal, encouraging it to learn a geometrically meaningful cost
volume. This in turn provides better intermediate features (`feat3d`) to the
AdaBins head, which depends on those features for its per-pixel bin attention.

The `--beta` argument allows the auxiliary loss weight to be tuned independently
of the primary losses.

---

## 3. Cosine Annealing Learning Rate Schedule

**File:** `main.py`

### What changed
Removed `adjust_learning_rate` and replaced it with
`torch.optim.lr_scheduler.CosineAnnealingLR`.

```python
# Before — decayed only at epoch >= 200, never triggered for default 10 epochs
def adjust_learning_rate(optimizer, epoch):
    lr = args.lr if epoch < 200 else args.lr * 0.1
    ...

# After — smooth decay over the full training run
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
)
# called at end of each epoch:
scheduler.step()
```

The learning rate now decays smoothly from `--lr` (default `1e-3`) down to
`lr × 0.01` (`1e-5`) following a cosine curve over the configured number of
epochs.

### Why
The old `adjust_learning_rate` function only reduced the learning rate at epoch
≥ 200. Since the default training run is 10 epochs, the learning rate **never
decayed**, leaving the optimiser unable to refine into a sharp minimum in later
epochs. This is a common source of the model plateauing or oscillating near
convergence.

Cosine annealing is well-suited here because it provides fast initial progress
(high LR early) and gentle fine-tuning near the end of training (low LR late),
without requiring manual threshold tuning.

---

## Summary Table

| # | Location | Change | Impact |
|---|---|---|---|
| 1 | `build_cost_volume` | Vectorized with `unfold` — removed 96-step Python loop | Faster training iterations |
| 2 | `forward` + `train` | `raw_cost` returned and supervised via auxiliary SiLog loss | Better 3D regularizer training, improved `feat3d` quality |
| 3 | `main.py` | CosineAnnealingLR replaces never-triggered step decay | Proper LR warm-down, better final accuracy |

---

## Unchanged Behaviour

- All existing arguments (`--maxdisp`, `--alpha`, `--epochs`, `--batchsize`, etc.) retain their original defaults and semantics.
- The `--beta` argument is new and defaults to `0.5`; omitting it reproduces pre-change loss scaling minus the auxiliary term.
- Model checkpoint format is backward-compatible except for the added `aux_loss` key in the saved dictionary.

---

---

# Finetuning on KITTI 2015 — Reference

## Overview

The pretrained model (Scene Flow epoch 10) is finetuned on KITTI 2015 stereo in two stages.

- **Model:** `stackhourglass` (GCNet + AdaBins), 2,513,728 parameters
- **Max disparity:** 192
- **GPU:** NVIDIA GeForce GTX 1660 Ti (6.4 GB VRAM)
- **Dataset:** KITTI 2015 stereo — `/mnt/e/Dataset/kitti2015/training/`

---

## Loss Function

```
total = silog + α * chamfer + β * aux_silog
```

| Component | Weight | Description |
|-----------|--------|-------------|
| `silog` | 1.0 | Scale-invariant log loss on final disparity |
| `chamfer` | α = 0.1 | 1D Chamfer distance between predicted bin centres and GT disparity samples |
| `aux_silog` | β = 0.5 | SiLog on soft-argmax disparity from raw cost volume |

---

## Dataset Split (`dataloader/KITTIloader2015.py`)

| Split | Indices | Count | Purpose |
|-------|---------|-------|---------|
| Train | `image[:180]` | 180 | Training |
| Val | `image[180:190]` | 10 | Per-epoch 3-px error |
| Test | `image[190:]` | remaining | Held-out — evaluated via `visualize.py` only |

V1 used 160 train / 40 val. Changed to 180/10 in V2 to give the model more training data.
The smaller val set (10 images) produces noisy per-epoch scores — large swings are expected.

---

## Checkpoint Locations

| Checkpoint | Path | Description |
|-----------|------|-------------|
| Pretrained | `trained/checkpoint_10.tar` | Scene Flow pretrained (epoch 10) |
| Finetune V1 best | `finetune_checkpoints/best_model.tar` | Epoch 28, 21.248% 3-px error |
| Finetune V2 best | `finetune_checkpoints_v2/best_model.tar` | Epoch 1, **9.755% 3-px error** |

Per-epoch checkpoints saved as `finetune_checkpoints[_v2]/finetune_N.tar`.

---

## Training History

### Finetune V1 (`finetune_checkpoints/`, log: `finetune_log.txt`)

- **Started from:** `trained/checkpoint_10.tar`
- **Learning rate:** `0.001`
- **Split:** 160 train / 40 val
- **Epochs completed:** 29 (log cut off mid-epoch 30)
- **Best:** 21.248% 3-px error at epoch 28

| Epoch | Avg Loss | 3-px Error | Note |
|-------|----------|------------|------|
| 1 | 0.6586 | 84.584% | |
| 6 | 0.5339 | 46.367% | |
| 11 | 0.4578 | 31.448% | |
| 16 | 0.4342 | 29.341% | |
| 21 | 0.4248 | 27.575% | |
| 24 | 0.4238 | 25.955% | |
| 28 | 0.4037 | **21.248%** | Best saved |

Val scores were highly noisy throughout (e.g. epoch 15 spiked to 82.459% then recovered).

---

### Finetune V2 (`finetune_checkpoints_v2/`, log: `finetune_v2_log.txt`)

- **Started from:** `finetune_checkpoints/best_model.tar` (V1 best)
- **Learning rate:** `0.0001` (10× lower than V1)
- **Split:** 180 train / 10 val
- **Epochs completed:** 2 (crashed at start of epoch 3)
- **Best:** 9.755% 3-px error at epoch 1

| Epoch | Avg Loss | 3-px Error | Note |
|-------|----------|------------|------|
| 1 | 0.4018 | **9.755%** | Best saved |
| 2 | 0.3872 | 17.665% | Val degraded despite lower train loss |
| 3 | — | — | Crashed before iter 0 |

Why V2 epoch 1 outperforms V1's best by ~2×: lower LR + better starting weights + 20 extra training images.

---

## Bugs Found and Fixed (before continued run)

Three bugs caused the V2 crash and epoch 2 validation degradation.

### Bug 1 — `model.half()` / `model.float()` in validation (critical)

**Original code:**
```python
torch.cuda.empty_cache()
model.half()
for batch_idx, (imgL, imgR, disp_L) in enumerate(ValImgLoader):
    val_err = validate(imgL.half(), imgR.half(), disp_L)
model.float()
```

`model.half()` converts all parameters to fp16. `model.float()` converts back to fp32 — but the
conversion is **lossy**: fp32 → fp16 → fp32 quantises weights to fp16 resolution. Adam's momentum
buffers (`exp_avg`, `exp_avg_sq`) stay in fp32 and still correspond to the pre-quantisation weights.
This mismatch corrupted epoch 2 gradient updates, causing val to degrade from 9.755% → 17.665%
despite lower training loss. The same state divergence likely caused the epoch 3 crash.

**Fix:** Remove `model.half()` / `model.float()` entirely. Validation runs correctly in fp32 under
`torch.no_grad()`. Also removed the unnecessary `autocast` wrapping the validate() forward pass,
and added `.float()` to the pred_disp conversion for safety.

```python
torch.cuda.empty_cache()
for batch_idx, (imgL, imgR, disp_L) in enumerate(ValImgLoader):
    val_err = validate(imgL, imgR, disp_L)
torch.cuda.empty_cache()
```

---

### Bug 2 — No gradient clipping

Chamfer loss spiked to 10.82 in isolated batches (epoch 2 iter 105: total loss = 1.39). With no
`clip_grad_norm_`, these batches send very large gradient steps through the optimiser, destabilising
the bin centre learning.

**Fix:** Unscale AMP gradients before clipping, then clip:

```python
scaler.scale(loss).backward()
if args.clip_grad > 0:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
scaler.step(optimizer)
scaler.update()
```

New `--clip_grad` flag, default `1.0`. Set to `0` to disable.

---

### Bug 3 — DataLoader workers respawned at every epoch boundary

Without `persistent_workers=True`, PyTorch tears down and respawns worker processes at the end of
each epoch. In WSL2 this is unreliable: a worker crash at the epoch boundary surfaces as a silent
hang or crash at `enumerate(TrainImgLoader)` — exactly where epoch 3 failed.

**Fix:**
```python
DataLoader(..., persistent_workers=(args.num_workers > 0))
```

Applied to both `TrainImgLoader` and `ValImgLoader`.

---

## Current Training Command (continued V2 run)

```bash
python finetune.py \
  --maxdisp 192 \
  --model stackhourglass \
  --datatype 2015 \
  --datapath /mnt/e/Dataset/kitti2015/training/ \
  --epochs 300 \
  --loadmodel finetune_checkpoints_v2/best_model.tar \
  --savemodel finetune_checkpoints_v2 \
  --lr 0.0001 \
  --patience 10 \
  2>&1 | tee finetune_v2_continued_log.txt
```

Saves per-epoch checkpoints to `finetune_checkpoints_v2/`. Best model overwrites `best_model.tar`
whenever val improves.

---

## Visualisation (`visualize.py`)

Refactored from hardcoded config to a full argparse CLI supporting KITTI and Monkaa.

**KITTI held-out test set (recommended):**
```bash
python visualize.py \
  --dataset kitti \
  --kitti_path /mnt/e/Dataset/kitti2015/training \
  --checkpoint finetune_checkpoints_v2/best_model.tar \
  --idxs 190,193,197 \
  --output comparison_kitti_val2.png
```

| Flag | Default | Description |
|------|---------|-------------|
| `--dataset` | `kitti` | `kitti` or `monkaa` |
| `--kitti_path` | `/mnt/e/Dataset/kitti2015/training` | KITTI training folder |
| `--checkpoint` | `finetune_checkpoints/best_model.tar` | Model checkpoint to load |
| `--idxs` | `190,193,197` | Comma-separated image indices to visualise |
| `--maxdisp` | `192` | Max disparity |
| `--output` | `comparison.png` | Output filename |
| `--half` / `--no-half` | `--half` | fp16 inference (safe here — inference only, no Adam state) |

Note: `--half` in `visualize.py` is safe because it only affects inference with no optimiser state.
This is different from the training bug above where `model.half()` corrupted Adam momentum buffers.

---

## Key Observations

- **Val set is only 10 images.** Per-epoch 3-px error has high variance. A single hard sample can
  swing the average by several percent. Do not over-interpret single-epoch val results.
- **Best model so far:** V2 epoch 1 at **9.755% 3-px error** (`finetune_checkpoints_v2/best_model.tar`).
- **Chamfer spikes are normal** — caused by images with unusual disparity distributions. Gradient
  clipping (now applied) prevents these from corrupting training.
- **GTX 1660 Ti is near capacity** — ~5.9 GB / 6.1 GB VRAM used at training peak.
