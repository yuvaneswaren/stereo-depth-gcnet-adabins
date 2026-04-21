from __future__ import print_function
import argparse
import os
import copy
import time
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F

from dataloader import KITTILoader as DA
from models import *

parser = argparse.ArgumentParser(description='GC-Net + AdaBins-style KITTI finetuning')

parser.add_argument('--maxdisp', type=int, default=192, help='maximum disparity')
parser.add_argument('--model', default='stackhourglass', help='kept for repo compatibility')
parser.add_argument('--datatype', default='2015', help='KITTI version: 2015 or 2012')
parser.add_argument('--datapath', required=True, help='KITTI training folder path')
parser.add_argument('--epochs', type=int, default=300, help='number of finetuning epochs')
parser.add_argument('--loadmodel', default=None, help='checkpoint to load')
parser.add_argument('--savemodel', default='./finetune_checkpoints', help='save directory')
parser.add_argument('--seed', type=int, default=1, help='random seed')
parser.add_argument('--batchsize', type=int, default=2, help='training batch size')
parser.add_argument('--test_batchsize', type=int, default=1, help='validation batch size')
parser.add_argument('--num_workers', type=int, default=2, help='train dataloader workers')
parser.add_argument('--test_num_workers', type=int, default=1, help='val dataloader workers')
parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
parser.add_argument('--alpha', type=float, default=0.1, help='Chamfer loss weight')
parser.add_argument('--eps', type=float, default=1e-6, help='stability epsilon for SiLog')
parser.add_argument('--gt_bin_samples', type=int, default=64, help='number of GT disparity samples per image for Chamfer')

args = parser.parse_args()

torch.manual_seed(args.seed)

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)
os.makedirs(args.savemodel, exist_ok=True)

if args.datatype == '2015':
    from dataloader import KITTIloader2015 as ls
elif args.datatype == '2012':
    from dataloader import KITTIloader2012 as ls
else:
    raise ValueError("datatype must be '2015' or '2012'")

all_left_img, all_right_img, all_left_disp, \
test_left_img, test_right_img, test_left_disp = ls.dataloader(args.datapath)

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

if args.model == 'stackhourglass':
    model = stackhourglass(args.maxdisp)
elif args.model == 'basic':
    model = basic(args.maxdisp)
else:
    raise ValueError("Unknown model: {}".format(args.model))

model = model.to(device)

if args.loadmodel is not None:
    print("Loading checkpoint:", args.loadmodel)
    state = torch.load(args.loadmodel, map_location=device)
    model.load_state_dict(state['state_dict'])

print('Number of model parameters: {}'.format(sum(p.numel() for p in model.parameters())))

optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))


def compute_mask(disp_true):
    return (disp_true > 0) & (disp_true < args.maxdisp)


def silog_loss(pred, target, mask, eps=1e-6):
    pred_valid = pred[mask].clamp_min(eps)
    target_valid = target[mask].clamp_min(eps)

    g = torch.log(pred_valid) - torch.log(target_valid)
    return torch.sqrt(torch.mean(g * g) - 0.85 * (torch.mean(g) ** 2) + eps)


def sample_gt_bins(disp_true, mask, num_samples=64):
    B = disp_true.shape[0]
    samples = []

    for b in range(B):
        vals = disp_true[b][mask[b]]
        if vals.numel() == 0:
            vals = torch.zeros(num_samples, device=disp_true.device, dtype=disp_true.dtype)
        else:
            vals_sorted, _ = torch.sort(vals)
            if vals_sorted.numel() >= num_samples:
                idx = torch.linspace(
                    0, vals_sorted.numel() - 1,
                    steps=num_samples,
                    device=disp_true.device
                ).long()
                vals = vals_sorted[idx]
            else:
                pad_count = num_samples - vals_sorted.numel()
                pad_vals = vals_sorted[-1].repeat(pad_count)
                vals = torch.cat([vals_sorted, pad_vals], dim=0)
        samples.append(vals.unsqueeze(0))

    return torch.cat(samples, dim=0)


def chamfer_1d_loss(pred_centers, gt_samples):
    dist = torch.abs(pred_centers.unsqueeze(2) - gt_samples.unsqueeze(1))
    pred_to_gt = dist.min(dim=2)[0]
    gt_to_pred = dist.min(dim=1)[0]
    return pred_to_gt.mean() + gt_to_pred.mean()


def train(imgL, imgR, disp_true):
    model.train()

    imgL = imgL.to(device)
    imgR = imgR.to(device)
    disp_true = disp_true.to(device)

    mask = compute_mask(disp_true)

    optimizer.zero_grad()

    pred_disp, bin_centers, attn = model(imgL, imgR)
    pred_disp = torch.squeeze(pred_disp, 1)

    if mask.sum() == 0:
        return 0.0, 0.0, 0.0

    loss_silog = silog_loss(pred_disp, disp_true, mask, eps=args.eps)
    gt_samples = sample_gt_bins(disp_true, mask, num_samples=args.gt_bin_samples)
    loss_chamfer = chamfer_1d_loss(bin_centers, gt_samples)

    loss = loss_silog + args.alpha * loss_chamfer
    loss.backward()
    optimizer.step()

    return loss.item(), loss_silog.item(), loss_chamfer.item()


def test(imgL, imgR, disp_true):
    model.eval()

    imgL = imgL.to(device)
    imgR = imgR.to(device)

    with torch.no_grad():
        pred_disp, bin_centers, attn = model(imgL, imgR)

    pred_disp = torch.squeeze(pred_disp, 1).detach().cpu().numpy()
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
    if epoch <= 200:
        lr = args.lr
    else:
        lr = args.lr * 0.1

    print("Learning rate =", lr)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def main():
    best_error = float('inf')
    best_epoch = -1
    start_full_time = time.time()

    for epoch in range(1, args.epochs + 1):
        total_train_loss = 0.0
        total_silog_loss = 0.0
        total_chamfer_loss = 0.0
        total_test_loss = 0.0

        print("\nEpoch {}".format(epoch))
        adjust_learning_rate(optimizer, epoch)

        for batch_idx, (imgL_crop, imgR_crop, disp_crop_L) in enumerate(TrainImgLoader):
            start_time = time.time()
            loss, silog_val, chamfer_val = train(imgL_crop, imgR_crop, disp_crop_L)

            print(
                'Iter {} total = {:.4f}, silog = {:.4f}, chamfer = {:.4f}, time = {:.2f}'.format(
                    batch_idx, loss, silog_val, chamfer_val, time.time() - start_time
                )
            )

            total_train_loss += loss
            total_silog_loss += silog_val
            total_chamfer_loss += chamfer_val

        avg_train_loss = total_train_loss / len(TrainImgLoader)
        avg_silog_loss = total_silog_loss / len(TrainImgLoader)
        avg_chamfer_loss = total_chamfer_loss / len(TrainImgLoader)

        print('epoch {} avg total training loss = {:.4f}'.format(epoch, avg_train_loss))
        print('epoch {} avg silog loss = {:.4f}'.format(epoch, avg_silog_loss))
        print('epoch {} avg chamfer loss = {:.4f}'.format(epoch, avg_chamfer_loss))

        for batch_idx, (imgL, imgR, disp_L) in enumerate(TestImgLoader):
            test_loss = test(imgL, imgR, disp_L)
            print('Iter {} 3-px error in val = {:.3f}'.format(batch_idx, test_loss * 100.0))
            total_test_loss += test_loss

        avg_test_error = total_test_loss / len(TestImgLoader)
        print('epoch {} total 3-px error in val = {:.3f}'.format(epoch, avg_test_error * 100.0))

        if avg_test_error < best_error:
            best_error = avg_test_error
            best_epoch = epoch

        print('BEST epoch {} total val 3-px error = {:.3f}'.format(best_epoch, best_error * 100.0))

        savefilename = os.path.join(args.savemodel, 'finetune_{}.tar'.format(epoch))
        torch.save({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'train_loss': avg_train_loss,
            'silog_loss': avg_silog_loss,
            'chamfer_loss': avg_chamfer_loss,
            'test_loss': avg_test_error * 100.0,
        }, savefilename)

    print('full finetune time = {:.2f} HR'.format((time.time() - start_full_time) / 3600.0))
    print("Best epoch:", best_epoch)
    print("Best 3-px error (%):", best_error * 100.0)


if __name__ == '__main__':
    main()