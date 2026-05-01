from __future__ import print_function
import argparse
import gc
import os
import copy
import time
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.amp import autocast, GradScaler

from dataloader import KITTILoader as DA
from models import *

parser = argparse.ArgumentParser(description='GC-Net + AdaBins-style KITTI finetuning')

parser.add_argument('--maxdisp',          type=int,   default=192)
parser.add_argument('--model',            default='stackhourglass')
parser.add_argument('--datatype',         default='2015', help='2015 or 2012')
parser.add_argument('--datapath',         required=True, help='KITTI training folder path')
parser.add_argument('--epochs',           type=int,   default=300)
parser.add_argument('--loadmodel',        default=None)
parser.add_argument('--savemodel',        default='./finetune_checkpoints')
parser.add_argument('--seed',             type=int,   default=1)
parser.add_argument('--batchsize',        type=int,   default=2)
parser.add_argument('--test_batchsize',   type=int,   default=1)
parser.add_argument('--num_workers',      type=int,   default=2)
parser.add_argument('--test_num_workers', type=int,   default=1)
parser.add_argument('--lr',               type=float, default=0.001)
parser.add_argument('--alpha',            type=float, default=0.1,  help='Chamfer loss weight')
parser.add_argument('--beta',             type=float, default=0.5,  help='Aux SiLog loss weight')
parser.add_argument('--eps',              type=float, default=1e-6)
parser.add_argument('--gt_bin_samples',   type=int,   default=64)
parser.add_argument('--patience',         type=int,   default=10,
                    help='early stopping: epochs without improvement before stopping')
parser.add_argument('--clip_grad',        type=float, default=1.0,
                    help='max gradient norm for clipping (0 = disabled)')

args = parser.parse_args()

torch.manual_seed(args.seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

os.makedirs(args.savemodel, exist_ok=True)

if args.datatype == '2015':
    from dataloader import KITTIloader2015 as ls
elif args.datatype == '2012':
    from dataloader import KITTIloader2012 as ls
else:
    raise ValueError("datatype must be '2015' or '2012'")

all_left_img, all_right_img, all_left_disp, \
val_left_img,  val_right_img,  val_left_disp  = ls.dataloader(args.datapath)

print('[Dataset] Train pairs: {}  |  Val pairs: {}'.format(
    len(all_left_img), len(val_left_img)))

TrainImgLoader = torch.utils.data.DataLoader(
    DA.myImageFloder(all_left_img, all_right_img, all_left_disp, True),
    batch_size=args.batchsize, shuffle=True,
    num_workers=args.num_workers, drop_last=False,
    persistent_workers=(args.num_workers > 0)
)

ValImgLoader = torch.utils.data.DataLoader(
    DA.myImageFloder(val_left_img, val_right_img, val_left_disp, False),
    batch_size=args.test_batchsize, shuffle=False,
    num_workers=args.test_num_workers, drop_last=False,
    persistent_workers=(args.test_num_workers > 0)
)

if args.model == 'stackhourglass':
    model = stackhourglass(args.maxdisp)
elif args.model == 'basic':
    model = basic(args.maxdisp)
else:
    raise ValueError('Unknown model: {}'.format(args.model))

model = model.to(device)

loaded_best_error = float('inf')
if args.loadmodel is not None:
    print('Loading checkpoint:', args.loadmodel)
    state = torch.load(args.loadmodel, map_location=device, weights_only=False)
    model.load_state_dict(state['state_dict'])
    if 'val_3px_error' in state:
        loaded_best_error = state['val_3px_error'] / 100.0
        print('  Model weights loaded. Seeding best_error = {:.3f}%'.format(state['val_3px_error']))
    else:
        print('  Model weights loaded.')

print('Number of model parameters: {:,}'.format(
    sum(p.numel() for p in model.parameters())))

optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
scaler    = GradScaler(device='cuda')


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
    B       = disp_true.shape[0]
    samples = []
    for b in range(B):
        vals = disp_true[b][mask[b]]
        if vals.numel() == 0:
            vals = torch.zeros(num_samples, device=disp_true.device,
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
    return torch.cat(samples, dim=0)


def chamfer_1d_loss(pred_centers, gt_samples):
    dist       = torch.abs(pred_centers.unsqueeze(2) - gt_samples.unsqueeze(1))
    pred_to_gt = dist.min(dim=2)[0]
    gt_to_pred = dist.min(dim=1)[0]
    return pred_to_gt.mean() + gt_to_pred.mean()


def soft_argmax_disp(raw_cost, maxdisp):
    D         = raw_cost.shape[2]
    prob      = F.softmax(-raw_cost.squeeze(1), dim=1)
    disp_vals = torch.arange(D, device=raw_cost.device,
                             dtype=raw_cost.dtype).mul_(2.0).view(1, D, 1, 1)
    pred      = (prob * disp_vals).sum(dim=1, keepdim=True)
    pred      = F.interpolate(pred, scale_factor=2,
                              mode='bilinear', align_corners=False)
    return pred.squeeze(1)


# ------------------------------------------------------------------ #
#  Train / Val steps                                                   #
# ------------------------------------------------------------------ #
def train(imgL, imgR, disp_true):
    model.train()
    imgL      = imgL.to(device)
    imgR      = imgR.to(device)
    disp_true = disp_true.to(device)
    mask      = compute_mask(disp_true)

    optimizer.zero_grad()

    with autocast(device_type='cuda'):
        pred_disp, bin_centers, attn, raw_cost = model(imgL, imgR)
        pred_disp = torch.squeeze(pred_disp, 1)

        if mask.sum() == 0:
            return 0.0, 0.0, 0.0, 0.0

        loss_silog   = silog_loss(pred_disp, disp_true, mask, eps=args.eps)
        gt_samples   = sample_gt_bins(disp_true, mask, num_samples=args.gt_bin_samples)
        loss_chamfer = chamfer_1d_loss(bin_centers, gt_samples)
        aux_pred     = soft_argmax_disp(raw_cost, args.maxdisp)
        loss_aux     = silog_loss(aux_pred, disp_true, mask, eps=args.eps)
        loss         = loss_silog + args.alpha * loss_chamfer + args.beta * loss_aux

    scaler.scale(loss).backward()
    if args.clip_grad > 0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)
    scaler.step(optimizer)
    scaler.update()

    return loss.item(), loss_silog.item(), loss_chamfer.item(), loss_aux.item()


def validate(imgL, imgR, disp_true):
    model.eval()
    imgL = imgL.to(device)
    imgR = imgR.to(device)

    with torch.no_grad(), autocast(device_type='cuda'):
        pred_disp, _, _, _ = model(imgL, imgR)

    pred_disp = torch.squeeze(pred_disp, 1).float().detach().cpu().numpy()
    true_disp = copy.deepcopy(disp_true.numpy())

    index = np.argwhere(true_disp > 0)
    if len(index) == 0:
        return 0.0

    err = np.abs(
        true_disp[index[:, 0], index[:, 1], index[:, 2]] -
        pred_disp[index[:, 0], index[:, 1], index[:, 2]]
    )
    thresh = np.logical_or(
        err < 3.0,
        err < true_disp[index[:, 0], index[:, 1], index[:, 2]] * 0.05
    )
    return 1.0 - float(np.sum(thresh)) / float(len(index))


def adjust_learning_rate(optimizer, epoch):
    lr = args.lr if epoch <= 200 else args.lr * 0.1
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    return lr


# ------------------------------------------------------------------ #
#  Main loop                                                           #
# ------------------------------------------------------------------ #
def main():
    best_error       = loaded_best_error
    best_epoch       = -1
    patience_counter = 0
    start_full_time  = time.time()

    for epoch in range(1, args.epochs + 1):
        total_train_loss   = 0.0
        total_silog_loss   = 0.0
        total_chamfer_loss = 0.0
        total_aux_loss     = 0.0
        total_val_error    = 0.0

        current_lr = adjust_learning_rate(optimizer, epoch)
        print('\nEpoch {} | lr = {:.2e}'.format(epoch, current_lr))

        for batch_idx, (imgL_crop, imgR_crop, disp_crop_L) in enumerate(TrainImgLoader):
            start_time = time.time()
            loss, silog_val, chamfer_val, aux_val = train(imgL_crop, imgR_crop, disp_crop_L)
            print('Iter {} total={:.4f} silog={:.4f} chamfer={:.4f} aux={:.4f} time={:.2f}'.format(
                batch_idx, loss, silog_val, chamfer_val, aux_val,
                time.time() - start_time))
            total_train_loss   += loss
            total_silog_loss   += silog_val
            total_chamfer_loss += chamfer_val
            total_aux_loss     += aux_val

        n = len(TrainImgLoader)
        avg_train = total_train_loss   / n
        print('epoch {} avg total  = {:.4f}'.format(epoch, avg_train))
        print('epoch {} avg silog  = {:.4f}'.format(epoch, total_silog_loss   / n))
        print('epoch {} avg chamfer= {:.4f}'.format(epoch, total_chamfer_loss / n))
        print('epoch {} avg aux    = {:.4f}'.format(epoch, total_aux_loss     / n))

        gc.collect()
        torch.cuda.empty_cache()
        for batch_idx, (imgL, imgR, disp_L) in enumerate(ValImgLoader):
            val_err = validate(imgL, imgR, disp_L)
            print('Val iter {} 3-px error = {:.3f}%'.format(batch_idx, val_err * 100.0))
            total_val_error += val_err
        torch.cuda.empty_cache()

        avg_val_error = total_val_error / len(ValImgLoader)
        print('epoch {} avg 3-px error = {:.3f}%'.format(epoch, avg_val_error * 100.0))

        checkpoint = {
            'epoch':        epoch,
            'state_dict':   model.state_dict(),
            'train_loss':   avg_train,
            'val_3px_error': avg_val_error * 100.0,
        }
        torch.save(checkpoint,
                   os.path.join(args.savemodel, 'finetune_{}.tar'.format(epoch)))

        if avg_val_error < best_error:
            best_error       = avg_val_error
            best_epoch       = epoch
            patience_counter = 0
            torch.save(checkpoint,
                       os.path.join(args.savemodel, 'best_model.tar'))
            print('  -> new best 3-px error = {:.3f}%, saved best_model.tar'.format(
                best_error * 100.0))
        else:
            patience_counter += 1
            print('  -> no improvement ({}/{}), best = {:.3f}% at epoch {}'.format(
                patience_counter, args.patience, best_error * 100.0, best_epoch))
            if patience_counter >= args.patience:
                print('Early stopping triggered at epoch {}.'.format(epoch))
                break

    print('\nFull finetune time = {:.2f} HR'.format(
        (time.time() - start_full_time) / 3600.0))
    print('Best epoch: {}  |  Best 3-px error: {:.3f}%'.format(
        best_epoch, best_error * 100.0))


if __name__ == '__main__':
    main()
