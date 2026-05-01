import argparse
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import median_filter

from dataloader import preprocess
from dataloader import readpfm as rp
from models import stackhourglass

parser = argparse.ArgumentParser(description='Visualise best model on 3 test images')
parser.add_argument('--dataset',      default='kitti', choices=['kitti', 'monkaa'])
parser.add_argument('--kitti_path',   default='/mnt/e/Dataset/kitti2015/training')
parser.add_argument('--json',         default='sampled_test_300_local.json',
                    help='Test JSON for monkaa mode')
parser.add_argument('--checkpoint',   default='finetune_checkpoints/best_model.tar')
parser.add_argument('--idxs',         default='190,193,197',
                    help='Comma-separated sample indices to visualise (190-199 = held-out test set)')
parser.add_argument('--maxdisp',      type=int,   default=192)
parser.add_argument('--output',       default='comparison.png')
parser.add_argument('--half',         action='store_true', default=True,
                    help='Use fp16 inference to reduce GPU memory (default: on)')
parser.add_argument('--no-half',      dest='half', action='store_false')
parser.add_argument('--lr_thresh',    type=float, default=1.0,
                    help='Left-right consistency threshold in pixels (default: 1.0)')
parser.add_argument('--median_k',     type=int,   default=5,
                    help='Median filter kernel size; 0 to disable (default: 5)')
args = parser.parse_args()

IMAGE_IDXS = [int(x) for x in args.idxs.split(',')]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

model = stackhourglass(args.maxdisp).to(device)
ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
model.load_state_dict(ckpt['state_dict'])
model.eval()
if args.half and device.type == 'cuda':
    model.half()
val_err = ckpt.get('val_3px_error', float('nan'))
print(f"Loaded: {args.checkpoint}  epoch={ckpt.get('epoch')}  val_3px={val_err:.2f}%  fp16={args.half and device.type=='cuda'}")
print(f"Post-processing: median_k={args.median_k}  lr_thresh={args.lr_thresh}px")

# ── build entry list ─────────────────────────────────────────────────────
if args.dataset == 'kitti':
    img2_dir  = os.path.join(args.kitti_path, 'image_2')
    img3_dir  = os.path.join(args.kitti_path, 'image_3')
    disp_dir  = os.path.join(args.kitti_path, 'disp_occ_0')
    names     = sorted(f for f in os.listdir(img2_dir) if f.endswith('_10.png'))
    entries   = [{'left':  os.path.join(img2_dir, n),
                  'right': os.path.join(img3_dir, n),
                  'disp':  os.path.join(disp_dir, n),
                  'name':  n} for n in names]
else:
    import json
    with open(args.json) as f:
        raw = json.load(f)
    entries = [{'left': e['left'], 'right': e['right'], 'disp': e['disp'],
                'name': os.path.basename(e['left'])} for e in raw]


def load_gt(path, dataset):
    if dataset == 'kitti':
        gt = np.array(Image.open(path), dtype=np.float32) / 256.0
    else:
        gt, _ = rp.readPFM(path)
        gt = np.ascontiguousarray(gt, dtype=np.float32)
    return gt


def infer(imgL_pad, imgR_pad):
    with torch.no_grad():
        pred, _, _, _ = model(imgL_pad, imgR_pad)
    return pred.float().squeeze(1)


def pad_imgs(imgL, imgR):
    H, W      = imgL.shape[2], imgL.shape[3]
    top_pad   = (16 - H % 16) % 16
    right_pad = (16 - W % 16) % 16
    return (F.pad(imgL, (0, right_pad, top_pad, 0)),
            F.pad(imgR, (0, right_pad, top_pad, 0)),
            top_pad, right_pad)


def unpad(pred, top_pad, right_pad):
    if top_pad   > 0: pred = pred[:, top_pad:, :]
    if right_pad > 0: pred = pred[:, :, :-right_pad]
    return pred


def lr_consistency_mask(disp_L, disp_R, thresh):
    """Return boolean mask: True = consistent (reliable) pixel."""
    H, W   = disp_L.shape
    xs     = np.arange(W)
    mask   = np.zeros((H, W), dtype=bool)
    for y in range(H):
        d      = disp_L[y].astype(np.int32)
        xR     = xs - d
        valid  = (xR >= 0) & (xR < W)
        diff   = np.abs(disp_L[y, valid] - disp_R[y, xR[valid]])
        mask[y, valid] = diff < thresh
    return mask


# ── inference ────────────────────────────────────────────────────────────
transform = preprocess.get_transform(augment=False)

fig, axes = plt.subplots(len(IMAGE_IDXS), 4, figsize=(24, 6 * len(IMAGE_IDXS)))
if len(IMAGE_IDXS) == 1:
    axes = [axes]
fig.suptitle(
    f'Best finetune model (epoch {ckpt.get("epoch")}) — KITTI 2015 training set\n'
    f'val 3-px error: {val_err:.2f}%  |  median_k={args.median_k}  lr_thresh={args.lr_thresh}px',
    fontsize=14
)

for row, idx in enumerate(IMAGE_IDXS):
    entry = entries[idx]
    print(f'\n[{idx}] {entry["name"]}')

    left_img  = Image.open(entry['left']).convert('RGB')
    right_img = Image.open(entry['right']).convert('RGB')
    gt_disp   = load_gt(entry['disp'], args.dataset)

    imgL = transform(left_img).unsqueeze(0).to(device)
    imgR = transform(right_img).unsqueeze(0).to(device)
    if args.half and device.type == 'cuda':
        imgL, imgR = imgL.half(), imgR.half()

    if device.type == 'cuda':
        torch.cuda.empty_cache()

    # Forward pass: (L, R) → left disparity map
    imgL_pad, imgR_pad, tp, rp_ = pad_imgs(imgL, imgR)
    pred_L = unpad(infer(imgL_pad, imgR_pad), tp, rp_).squeeze(0).cpu().numpy()

    # Forward pass: (R_flip, L_flip) → right disparity map
    imgR_flip = torch.flip(imgR, dims=[3])
    imgL_flip = torch.flip(imgL, dims=[3])
    imgRf_pad, imgLf_pad, tp2, rp2 = pad_imgs(imgR_flip, imgL_flip)
    pred_R_flip = unpad(infer(imgRf_pad, imgLf_pad), tp2, rp2).squeeze(0).cpu().numpy()
    pred_R = pred_R_flip[:, ::-1]   # flip back to original orientation

    # Median filter first to get a smooth fallback for hole-filling
    pred_smooth = median_filter(pred_L, size=args.median_k) if args.median_k > 0 else pred_L.copy()

    # Left-right consistency: replace unreliable pixels with median-filtered values
    reliable = lr_consistency_mask(pred_L, pred_R, args.lr_thresh)
    pred_np  = pred_L.copy()
    pred_np[~reliable] = pred_smooth[~reliable]

    mask = (gt_disp > 0) & (gt_disp < args.maxdisp)
    epe  = np.abs(pred_np[mask] - gt_disp[mask]).mean()
    err3 = (np.abs(pred_np[mask] - gt_disp[mask]) > 3).mean() * 100
    print(f'  EPE: {epe:.4f} px   3-px error: {err3:.2f}%')

    vmin, vmax       = 0, float(gt_disp[mask].max()) if mask.any() else args.maxdisp
    error_map        = np.abs(pred_np - gt_disp)
    error_map[~mask] = 0

    ax = axes[row]
    ax[0].imshow(left_img)
    ax[0].set_title(f'[{idx}] {entry["name"]}')
    im1 = ax[1].imshow(np.where(mask, gt_disp, np.nan), cmap='plasma', vmin=vmin, vmax=vmax)
    ax[1].set_title('GT disparity')
    plt.colorbar(im1, ax=ax[1], fraction=0.046, pad=0.04, label='px')
    im2 = ax[2].imshow(pred_np, cmap='plasma', vmin=vmin, vmax=vmax)
    ax[2].set_title(f'Predicted  EPE={epe:.2f}px  3px={err3:.1f}%')
    plt.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.04, label='px')
    im3 = ax[3].imshow(error_map, cmap='hot', vmin=0, vmax=20)
    ax[3].set_title('|Error| map (capped 20px)')
    plt.colorbar(im3, ax=ax[3], fraction=0.046, pad=0.04, label='px')
    for a in ax: a.axis('off')

plt.tight_layout()
plt.savefig(args.output, dpi=200, bbox_inches='tight')
print(f'\nSaved to {args.output}')
