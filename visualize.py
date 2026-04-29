import json
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image

from dataloader import preprocess
from dataloader import readpfm as rp
from models import stackhourglass

# ── config ──────────────────────────────────────────────────────────────
CHECKPOINT  = 'finetune_checkpoints/best_model.tar'
TEST_JSON   = 'sampled_test_300_local.json'
IMAGE_IDXS  = [0, 1, 2]
MAXDISP     = 192
OUTPUT_FILE = 'comparison.png'
# ────────────────────────────────────────────────────────────────────────

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

model = stackhourglass(MAXDISP).to(device)
ckpt  = torch.load(CHECKPOINT, map_location=device, weights_only=False)
model.load_state_dict(ckpt['state_dict'])
model.eval()
print(f"Loaded checkpoint: {CHECKPOINT}  (epoch {ckpt.get('epoch')}, val_3px={ckpt.get('val_3px_error', 'N/A'):.2f}%)")

with open(TEST_JSON) as f:
    entries = json.load(f)

transform = preprocess.get_transform(augment=False)

fig, axes = plt.subplots(len(IMAGE_IDXS), 4, figsize=(20, 5 * len(IMAGE_IDXS)))
fig.suptitle(
    f'Best model (epoch {ckpt.get("epoch")}) — Scene Flow Monkaa test set\n'
    f'val 3-px error: {ckpt.get("val_3px_error", float("nan")):.2f}%',
    fontsize=14
)

for row, idx in enumerate(IMAGE_IDXS):
    entry = entries[idx]
    print(f'\n[{idx}] {entry["left"]}')

    left_img  = Image.open(entry['left']).convert('RGB')
    right_img = Image.open(entry['right']).convert('RGB')
    gt_disp, _ = rp.readPFM(entry['disp'])
    gt_disp = np.ascontiguousarray(gt_disp, dtype=np.float32)

    imgL = transform(left_img).unsqueeze(0).to(device)
    imgR = transform(right_img).unsqueeze(0).to(device)

    H, W = imgL.shape[2], imgL.shape[3]
    top_pad   = (16 - H % 16) % 16
    right_pad = (16 - W % 16) % 16
    imgL_pad = F.pad(imgL, (0, right_pad, top_pad, 0))
    imgR_pad = F.pad(imgR, (0, right_pad, top_pad, 0))

    with torch.no_grad():
        pred_disp, bin_centers, attn, _ = model(imgL_pad, imgR_pad)
        pred_disp = pred_disp.squeeze(1)

    if top_pad   > 0: pred_disp = pred_disp[:, top_pad:, :]
    if right_pad > 0: pred_disp = pred_disp[:, :, :-right_pad]
    pred_np = pred_disp.squeeze(0).cpu().numpy()

    mask = (gt_disp > 0) & (gt_disp < MAXDISP)
    epe  = np.abs(pred_np[mask] - gt_disp[mask]).mean()
    err3 = (np.abs(pred_np[mask] - gt_disp[mask]) > 3).mean() * 100
    print(f'  EPE: {epe:.4f} px   3-px error: {err3:.2f}%')

    vmin, vmax = 0, gt_disp[mask].max() if mask.any() else MAXDISP
    error_map = np.abs(pred_np - gt_disp)
    error_map[~mask] = 0

    ax = axes[row]
    ax[0].imshow(left_img);                                          ax[0].set_title(f'[{idx}] Left image')
    im1 = ax[1].imshow(np.where(mask, gt_disp, np.nan), cmap='plasma', vmin=vmin, vmax=vmax)
    ax[1].set_title('GT disparity');  plt.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04, label='px')
    im2 = ax[2].imshow(pred_np,                        cmap='plasma', vmin=vmin, vmax=vmax)
    ax[2].set_title(f'Predicted  EPE={epe:.2f}px  3px={err3:.1f}%')
    plt.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.04, label='px')
    im3 = ax[3].imshow(error_map,                      cmap='hot',    vmin=0,    vmax=20)
    ax[3].set_title('|Error| map (capped 20px)');  plt.colorbar(im3, ax=ax[3], fraction=0.046, pad=0.04, label='px')
    for a in ax: a.axis('off')

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=150, bbox_inches='tight')
print(f'\nSaved to {OUTPUT_FILE}')
