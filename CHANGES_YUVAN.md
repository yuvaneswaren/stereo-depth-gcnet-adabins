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
