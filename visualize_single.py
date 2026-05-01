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

parser = argparse.ArgumentParser()
parser.add_argument('--kitti_path', default='/mnt/e/Dataset/kitti2015/training')
parser.add_argument('--checkpoint', default='finetune_checkpoints_v2/best_model.tar')
parser.add_argument('--idx',        type=int, required=True)
parser.add_argument('--maxdisp',    type=int, default=192)
parser.add_argument('--output',     default=None)
parser.add_argument('--lr_thresh',  type=float, default=1.0)
parser.add_argument('--median_k',   type=int,   default=5)
parser.add_argument('--half',       action='store_true', default=True)
parser.add_argument('--no-half',    dest='half', action='store_false')
args = parser.parse_args()

if args.output is None:
    args.output = f'presentation_{args.idx}.png'

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = stackhourglass(args.maxdisp).to(device)
ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
model.load_state_dict(ckpt['state_dict'])
model.eval()
if args.half and device.type == 'cuda':
    model.half()

img2_dir = os.path.join(args.kitti_path, 'image_2')
img3_dir = os.path.join(args.kitti_path, 'image_3')
disp_dir = os.path.join(args.kitti_path, 'disp_occ_0')
names    = sorted(f for f in os.listdir(img2_dir) if f.endswith('_10.png'))
entry    = {'left':  os.path.join(img2_dir, names[args.idx]),
            'right': os.path.join(img3_dir, names[args.idx]),
            'disp':  os.path.join(disp_dir, names[args.idx]),
            'name':  names[args.idx]}

transform = preprocess.get_transform(augment=False)

left_img  = Image.open(entry['left']).convert('RGB')
right_img = Image.open(entry['right']).convert('RGB')
gt_disp   = np.array(Image.open(entry['disp']), dtype=np.float32) / 256.0

imgL = transform(left_img).unsqueeze(0).to(device)
imgR = transform(right_img).unsqueeze(0).to(device)
if args.half and device.type == 'cuda':
    imgL, imgR = imgL.half(), imgR.half()

H, W      = imgL.shape[2], imgL.shape[3]
top_pad   = (16 - H % 16) % 16
right_pad = (16 - W % 16) % 16

def pad(t): return F.pad(t, (0, right_pad, top_pad, 0))
def unpad(t):
    if top_pad   > 0: t = t[:, top_pad:, :]
    if right_pad > 0: t = t[:, :, :-right_pad]
    return t

if device.type == 'cuda':
    torch.cuda.empty_cache()

with torch.no_grad():
    pred_L = unpad(model(pad(imgL), pad(imgR))[0].float().squeeze(1)).squeeze(0).cpu().numpy()

# right disparity via flipped inference
imgR_f, imgL_f = torch.flip(imgR, [3]), torch.flip(imgL, [3])
with torch.no_grad():
    pred_R_f = unpad(model(pad(imgR_f), pad(imgL_f))[0].float().squeeze(1)).squeeze(0).cpu().numpy()
pred_R = pred_R_f[:, ::-1]

# LR consistency hole-fill
pred_smooth = median_filter(pred_L, size=args.median_k) if args.median_k > 0 else pred_L.copy()
xs = np.arange(W)
reliable = np.zeros((H, W), dtype=bool)
for y in range(H):
    d     = pred_L[y].astype(np.int32)
    xR    = xs - d
    valid = (xR >= 0) & (xR < W)
    reliable[y, valid] = np.abs(pred_L[y, valid] - pred_R[y, xR[valid]]) < args.lr_thresh
pred_np = pred_L.copy()
pred_np[~reliable] = pred_smooth[~reliable]

mask = (gt_disp > 0) & (gt_disp < args.maxdisp)
epe  = np.abs(pred_np[mask] - gt_disp[mask]).mean()
err3 = (np.abs(pred_np[mask] - gt_disp[mask]) > 3).mean() * 100
print(f'[{args.idx}] {entry["name"]}  EPE={epe:.2f}px  3px={err3:.1f}%')

vmin = 0
vmax = float(gt_disp[mask].max()) if mask.any() else args.maxdisp

fig, axes = plt.subplots(3, 1, figsize=(14, 18))

axes[0].imshow(left_img)
axes[0].set_title('Input Image', fontsize=18, fontweight='bold', pad=12)

im1 = axes[1].imshow(np.where(mask, gt_disp, np.nan), cmap='plasma', vmin=vmin, vmax=vmax)
axes[1].set_title('Ground Truth Disparity', fontsize=18, fontweight='bold', pad=12)
plt.colorbar(im1, ax=axes[1], fraction=0.025, pad=0.02, label='Disparity (px)')

im2 = axes[2].imshow(pred_np, cmap='plasma', vmin=vmin, vmax=vmax)
axes[2].set_title(f'Predicted Disparity   EPE={epe:.2f}px  |  3-px error={err3:.1f}%',
                  fontsize=18, fontweight='bold', pad=12)
plt.colorbar(im2, ax=axes[2], fraction=0.025, pad=0.02, label='Disparity (px)')

for ax in axes:
    ax.axis('off')

plt.suptitle(f'GCNet + AdaBins  —  KITTI 2015  —  {entry["name"]}',
             fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig(args.output, dpi=200, bbox_inches='tight')
print(f'Saved to {args.output}')
