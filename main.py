from __future__ import print_function
import argparse
import os
import time
import torch
import torch.optim as optim
import torch.nn.functional as F

# ---- updated imports ----
from dataloader import listflowfile as lt
from dataloader import SceneFlowLoader as DA
from dataloader import SampledSceneFlowLoader as SDA   # NEW: sampled loader
from models import *

parser = argparse.ArgumentParser(description='GC-Net + AdaBins-style stereo training')

parser.add_argument('--maxdisp',          type=int,   default=192,
                    help='maximum disparity')
parser.add_argument('--model',            default='stackhourglass',
                    help='kept for repo compatibility')
parser.add_argument('--datapath',         default=None,
                    help='Scene Flow root path (used when NOT using --sampled_list)')

# ---- NEW argument ----
parser.add_argument('--sampled_list',     default=None,
                    help='Path to sampled_1000.json produced by '
                         'compute_depth_distribution.py. '
                         'When supplied, --datapath is ignored for the '
                         'train split and only the 1,000 sampled images '
                         'are used for training.')

parser.add_argument('--epochs',           type=int,   default=10,
                    help='number of epochs to train')
parser.add_argument('--loadmodel',        default=None,
                    help='load checkpoint')
parser.add_argument('--savemodel',        default='./checkpoints',
                    help='save directory')
parser.add_argument('--batchsize',        type=int,   default=2,
                    help='training batch size')
parser.add_argument('--test_batchsize',   type=int,   default=1,
                    help='test batch size')
parser.add_argument('--seed',             type=int,   default=1,
                    help='random seed')
parser.add_argument('--num_workers',      type=int,   default=2,
                    help='train dataloader workers')
parser.add_argument('--test_num_workers', type=int,   default=1,
                    help='test dataloader workers')
parser.add_argument('--lr',               type=float, default=0.001,
                    help='learning rate')
parser.add_argument('--alpha',            type=float, default=0.1,
                    help='Chamfer loss weight')
parser.add_argument('--eps',              type=float, default=1e-6,
                    help='stability epsilon for SiLog')
parser.add_argument('--gt_bin_samples',   type=int,   default=64,
                    help='number of GT disparity samples per image for Chamfer')
parser.add_argument('--beta',             type=float, default=0.5,
                    help='auxiliary soft-argmax loss weight on raw cost volume')

args = parser.parse_args()

# ---- validate arguments ----
if args.sampled_list is None and args.datapath is None:
    raise ValueError('You must supply either --datapath or --sampled_list.')

torch.manual_seed(args.seed)

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

print('Using device:', device)

os.makedirs(args.savemodel, exist_ok=True)


# ------------------------------------------------------------------ #
#  Dataset                                                             #
# ------------------------------------------------------------------ #
if args.sampled_list is not None:
    # ---- NEW path: use the 1,000 stratified-sampled images ----
    print('\n[Dataset] Using SAMPLED list:', args.sampled_list)
    TrainImgLoader = torch.utils.data.DataLoader(
        SDA.myImageFloder(args.sampled_list, training=True),
        batch_size=args.batchsize,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False
    )

    # For the test split we still need datapath if provided; otherwise
    # use a validation subset of the sampled list (last 10 %).
    if args.datapath is not None:
        _, _, _, test_left_img, test_right_img, test_left_disp = \
            lt.dataloader(args.datapath)
        TestImgLoader = torch.utils.data.DataLoader(
            DA.myImageFloder(test_left_img, test_right_img, test_left_disp, False),
            batch_size=args.test_batchsize,
            shuffle=False,
            num_workers=args.test_num_workers,
            drop_last=False
        )
        print('[Dataset] Test split loaded from full Scene Flow (datapath).')
    else:
        # Use the last 10 % of sampled images as a lightweight val set
        import json
        with open(args.sampled_list, 'r') as f:
            all_entries = json.load(f)
        split      = int(len(all_entries) * 0.9)
        val_entries = all_entries[split:]

        import tempfile, json as _json
        tmp = tempfile.NamedTemporaryFile(
            mode='w', suffix='.json', delete=False)
        _json.dump(val_entries, tmp)
        tmp.close()
        TestImgLoader = torch.utils.data.DataLoader(
            SDA.myImageFloder(tmp.name, training=False),
            batch_size=args.test_batchsize,
            shuffle=False,
            num_workers=args.test_num_workers,
            drop_last=False
        )
        print('[Dataset] Test split = last 10 % of sampled list '
              '({} images).'.format(len(val_entries)))

else:
    # ---- ORIGINAL path: use full ~35,000-image dataset ----
    print('\n[Dataset] Using FULL Scene Flow dataset from:', args.datapath)
    all_left_img, all_right_img, all_left_disp, \
    test_left_img, test_right_img, test_left_disp = lt.dataloader(args.datapath)

    TrainImgLoader = torch.utils.data.DataLoader(
        DA.myImageFloder(all_left_img, all_right_img, all_left_disp, True),
        batch_size=args.batchsize,
        shuffle=True,
        num_workers=args.num_workers,
        drop_last=False
    )
    TestImgLoader = torch.utils.data.DataLoader(
        DA.myImageFloder(test_left_img, test_right_img, test_left_disp, False),
        batch_size=args.test_batchsize,
        shuffle=False,
        num_workers=args.test_num_workers,
        drop_last=False
    )

print('[Dataset] Train batches: {}  |  Test batches: {}'.format(
    len(TrainImgLoader), len(TestImgLoader)))


# ------------------------------------------------------------------ #
#  Model                                                               #
# ------------------------------------------------------------------ #
if args.model == 'stackhourglass':
    model = stackhourglass(args.maxdisp)
elif args.model == 'basic':
    model = basic(args.maxdisp)
else:
    raise ValueError('Unknown model: {}'.format(args.model))

model = model.to(device)

if args.loadmodel is not None:
    print('Loading pretrained model:', args.loadmodel)
    state = torch.load(args.loadmodel, map_location=device)
    model.load_state_dict(state['state_dict'])

print('Number of model parameters: {:,}'.format(
    sum(p.numel() for p in model.parameters())))

optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)


# ------------------------------------------------------------------ #
#  Loss functions                                                      #
# ------------------------------------------------------------------ #
def compute_mask(disp_true):
    return (disp_true > 0) & (disp_true < args.maxdisp)


def silog_loss(pred, target, mask, eps=1e-6):
    pred_valid   = pred[mask].clamp_min(eps)
    target_valid = target[mask].clamp_min(eps)
    g = torch.log(pred_valid) - torch.log(target_valid)
    return torch.sqrt(torch.mean(g * g) - 0.85 * (torch.mean(g) ** 2) + eps)


def sample_gt_bins(disp_true, mask, num_samples=64):
    """Build image-level GT disparity samples for Chamfer loss.
    Returns [B, num_samples]"""
    B       = disp_true.shape[0]
    samples = []
    for b in range(B):
        vals = disp_true[b][mask[b]]
        if vals.numel() == 0:
            vals = torch.zeros(num_samples,
                               device=disp_true.device,
                               dtype=disp_true.dtype)
        else:
            vals_sorted, _ = torch.sort(vals)
            if vals_sorted.numel() >= num_samples:
                idx  = torch.linspace(0, vals_sorted.numel() - 1,
                                      steps=num_samples,
                                      device=disp_true.device).long()
                vals = vals_sorted[idx]
            else:
                pad_count = num_samples - vals_sorted.numel()
                vals      = torch.cat(
                    [vals_sorted, vals_sorted[-1].repeat(pad_count)], dim=0)
        samples.append(vals.unsqueeze(0))
    return torch.cat(samples, dim=0)   # [B, num_samples]


def chamfer_1d_loss(pred_centers, gt_samples):
    """pred_centers: [B,K]  gt_samples: [B,M]"""
    dist        = torch.abs(pred_centers.unsqueeze(2) -
                            gt_samples.unsqueeze(1))   # [B,K,M]
    pred_to_gt  = dist.min(dim=2)[0]                   # [B,K]
    gt_to_pred  = dist.min(dim=1)[0]                   # [B,M]
    return pred_to_gt.mean() + gt_to_pred.mean()


def soft_argmax_disp(raw_cost, maxdisp):
    """Soft-argmax regression on the raw cost volume from GCNet3DRegularizer.
    raw_cost: [B, 1, D, H, W] at half spatial resolution (D = maxdisp // 2).
    Returns: [B, H_full, W_full] disparity map at full resolution.
    """
    D = raw_cost.shape[2]
    # Lower cost = better match; negate before softmax so argmin becomes argmax
    prob = F.softmax(-raw_cost.squeeze(1), dim=1)              # [B, D, H, W]
    # Disparity values scaled back to full resolution (features are at 1/2 res)
    disp_vals = torch.arange(D, device=raw_cost.device,
                             dtype=raw_cost.dtype).mul_(2.0)
    disp_vals = disp_vals.view(1, D, 1, 1)
    pred = (prob * disp_vals).sum(dim=1, keepdim=True)         # [B, 1, H, W]
    pred = F.interpolate(pred, scale_factor=2,
                         mode='bilinear', align_corners=False)
    return pred.squeeze(1)                                      # [B, H_full, W_full]


# ------------------------------------------------------------------ #
#  Train / Test steps                                                  #
# ------------------------------------------------------------------ #
def train(imgL, imgR, disp_true):
    model.train()
    imgL      = imgL.to(device)
    imgR      = imgR.to(device)
    disp_true = disp_true.to(device)
    mask      = compute_mask(disp_true)

    optimizer.zero_grad()

    pred_disp, bin_centers, attn, raw_cost = model(imgL, imgR)
    pred_disp = torch.squeeze(pred_disp, 1)

    if mask.sum() == 0:
        return 0.0, 0.0, 0.0, 0.0

    loss_silog   = silog_loss(pred_disp, disp_true, mask, eps=args.eps)
    gt_samples   = sample_gt_bins(disp_true, mask, num_samples=args.gt_bin_samples)
    loss_chamfer = chamfer_1d_loss(bin_centers, gt_samples)

    # Auxiliary soft-argmax loss: supervises the 3D regularizer's classify branch
    aux_pred  = soft_argmax_disp(raw_cost, args.maxdisp)
    loss_aux  = silog_loss(aux_pred, disp_true, mask, eps=args.eps)

    loss = loss_silog + args.alpha * loss_chamfer + args.beta * loss_aux
    loss.backward()
    optimizer.step()

    return loss.item(), loss_silog.item(), loss_chamfer.item(), loss_aux.item()


def test(imgL, imgR, disp_true):
    model.eval()
    imgL      = imgL.to(device)
    imgR      = imgR.to(device)
    disp_true = disp_true.to(device)

    if imgL.shape[2] % 16 != 0:
        top_pad = ((imgL.shape[2] // 16) + 1) * 16 - imgL.shape[2]
    else:
        top_pad = 0
    if imgL.shape[3] % 16 != 0:
        right_pad = ((imgL.shape[3] // 16) + 1) * 16 - imgL.shape[3]
    else:
        right_pad = 0

    imgL_pad = F.pad(imgL, (0, right_pad, top_pad, 0))
    imgR_pad = F.pad(imgR, (0, right_pad, top_pad, 0))

    with torch.no_grad():
        pred_disp, bin_centers, attn, _ = model(imgL_pad, imgR_pad)
        pred_disp = torch.squeeze(pred_disp, 1)

    if top_pad   != 0: pred_disp = pred_disp[:, top_pad:, :]
    if right_pad != 0: pred_disp = pred_disp[:, :, :-right_pad]

    mask = compute_mask(disp_true)
    if mask.sum() == 0:
        return 0.0

    return F.l1_loss(pred_disp[mask], disp_true[mask]).item()


# ------------------------------------------------------------------ #
#  Main loop                                                           #
# ------------------------------------------------------------------ #
def main():
    start_full_time = time.time()

    for epoch in range(args.epochs):
        current_lr = optimizer.param_groups[0]['lr']
        print('Epoch {} | lr = {:.2e}'.format(epoch, current_lr))
        total_train_loss    = 0.0
        total_silog_loss    = 0.0
        total_chamfer_loss  = 0.0
        total_aux_loss      = 0.0

        # -------- train --------
        for batch_idx, (imgL_crop, imgR_crop, disp_crop_L) in enumerate(TrainImgLoader):
            start_time = time.time()
            loss, silog_val, chamfer_val, aux_val = train(imgL_crop, imgR_crop, disp_crop_L)

            print('Iter {} total = {:.4f}, silog = {:.4f}, '
                  'chamfer = {:.4f}, aux = {:.4f}, time = {:.2f}'.format(
                      batch_idx, loss, silog_val, chamfer_val, aux_val,
                      time.time() - start_time))

            total_train_loss   += loss
            total_silog_loss   += silog_val
            total_chamfer_loss += chamfer_val
            total_aux_loss     += aux_val

        scheduler.step()

        n = len(TrainImgLoader)
        print('epoch {} avg total loss = {:.4f}'.format(epoch, total_train_loss   / n))
        print('epoch {} avg silog loss = {:.4f}'.format(epoch, total_silog_loss   / n))
        print('epoch {} avg chamfer    = {:.4f}'.format(epoch, total_chamfer_loss / n))
        print('epoch {} avg aux loss   = {:.4f}'.format(epoch, total_aux_loss     / n))

        torch.save({
            'epoch':         epoch,
            'state_dict':    model.state_dict(),
            'train_loss':    total_train_loss   / n,
            'silog_loss':    total_silog_loss   / n,
            'chamfer_loss':  total_chamfer_loss / n,
            'aux_loss':      total_aux_loss     / n,
        }, os.path.join(args.savemodel, 'checkpoint_{}.tar'.format(epoch)))

    print('full training time = {:.2f} HR'.format(
        (time.time() - start_full_time) / 3600.0))

    # -------- test --------
    total_test_loss = 0.0
    for batch_idx, (imgL, imgR, disp_L) in enumerate(TestImgLoader):
        test_loss = test(imgL, imgR, disp_L)
        print('Iter {} test EPE/L1 loss = {:.4f}'.format(batch_idx, test_loss))
        total_test_loss += test_loss

    avg_test_loss = total_test_loss / len(TestImgLoader)
    print('total test loss = {:.4f}'.format(avg_test_loss))

    torch.save({'test_loss': avg_test_loss},
               os.path.join(args.savemodel, 'testinformation.tar'))


if __name__ == '__main__':
    main()
