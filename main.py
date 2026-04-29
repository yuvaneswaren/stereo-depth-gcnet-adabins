from __future__ import print_function
import argparse
import os
import time
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.amp import autocast, GradScaler

from dataloader import listflowfile as lt
from dataloader import SceneFlowLoader as DA
from dataloader import SampledSceneFlowLoader as SDA
from models import *

parser = argparse.ArgumentParser(description='GC-Net + AdaBins-style stereo training')

parser.add_argument('--maxdisp',          type=int,   default=192)
parser.add_argument('--model',            default='stackhourglass')
parser.add_argument('--datapath',         default=None,
                    help='Scene Flow root path (used when NOT using --sampled_list)')
parser.add_argument('--sampled_list',     default=None,
                    help='Path to sampled_1000.json')
parser.add_argument('--epochs',           type=int,   default=10,
                    help='total epochs to train (inclusive of any already-completed epochs)')
parser.add_argument('--loadmodel',        default=None,
                    help='checkpoint to resume from')
parser.add_argument('--eval_only',        action='store_true',
                    help='skip training and run test phase only')
parser.add_argument('--savemodel',        default='./checkpoints')
parser.add_argument('--batchsize',        type=int,   default=1)
parser.add_argument('--test_batchsize',   type=int,   default=1)
parser.add_argument('--seed',             type=int,   default=1)
parser.add_argument('--num_workers',      type=int,   default=2)
parser.add_argument('--test_num_workers', type=int,   default=1)
parser.add_argument('--lr',               type=float, default=0.001)
parser.add_argument('--alpha',            type=float, default=0.1,
                    help='Chamfer loss weight')
parser.add_argument('--eps',              type=float, default=1e-6,
                    help='stability epsilon for SiLog')
parser.add_argument('--gt_bin_samples',   type=int,   default=64)
parser.add_argument('--beta',             type=float, default=0.5,
                    help='auxiliary soft-argmax loss weight')
parser.add_argument('--patience',         type=int,   default=5,
                    help='early stopping: epochs without improvement before stopping')

args = parser.parse_args()

if args.sampled_list is None and args.datapath is None:
    raise ValueError('You must supply either --datapath or --sampled_list.')

torch.manual_seed(args.seed)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Using device:', device)

os.makedirs(args.savemodel, exist_ok=True)


# ------------------------------------------------------------------ #
#  Dataset                                                             #
# ------------------------------------------------------------------ #
if args.sampled_list is not None:
    print('\n[Dataset] Using SAMPLED list:', args.sampled_list)
    TrainImgLoader = torch.utils.data.DataLoader(
        SDA.myImageFloder(args.sampled_list, training=True),
        batch_size=args.batchsize, shuffle=True,
        num_workers=args.num_workers, drop_last=False
    )

    if args.datapath is not None:
        _, _, _, test_left_img, test_right_img, test_left_disp = \
            lt.dataloader(args.datapath)
        TestImgLoader = torch.utils.data.DataLoader(
            DA.myImageFloder(test_left_img, test_right_img, test_left_disp, False),
            batch_size=args.test_batchsize, shuffle=False,
            num_workers=args.test_num_workers, drop_last=False
        )
        print('[Dataset] Test split loaded from full Scene Flow (datapath).')
    else:
        import json, tempfile
        with open(args.sampled_list, 'r') as f:
            all_entries = json.load(f)
        split       = int(len(all_entries) * 0.9)
        val_entries = all_entries[split:]
        tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False)
        json.dump(val_entries, tmp)
        tmp.close()
        TestImgLoader = torch.utils.data.DataLoader(
            SDA.myImageFloder(tmp.name, training=False),
            batch_size=args.test_batchsize, shuffle=False,
            num_workers=args.test_num_workers, drop_last=False
        )
        print('[Dataset] Test split = last 10 % of sampled list ({} images).'.format(
            len(val_entries)))
else:
    print('\n[Dataset] Using FULL Scene Flow dataset from:', args.datapath)
    all_left_img, all_right_img, all_left_disp, \
    test_left_img, test_right_img, test_left_disp = lt.dataloader(args.datapath)

    TrainImgLoader = torch.utils.data.DataLoader(
        DA.myImageFloder(all_left_img, all_right_img, all_left_disp, True),
        batch_size=args.batchsize, shuffle=True,
        num_workers=args.num_workers, drop_last=False
    )
    TestImgLoader = torch.utils.data.DataLoader(
        DA.myImageFloder(test_left_img, test_right_img, test_left_disp, False),
        batch_size=args.test_batchsize, shuffle=False,
        num_workers=args.test_num_workers, drop_last=False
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

# Load checkpoint before building optimizer so we can restore full state
start_epoch = 0
_checkpoint  = None
if args.loadmodel is not None:
    print('Loading checkpoint:', args.loadmodel)
    _checkpoint = torch.load(args.loadmodel, map_location=device, weights_only=False)
    model.load_state_dict(_checkpoint['state_dict'])
    start_epoch = _checkpoint['epoch'] + 1
    print('  Resuming from epoch {}'.format(start_epoch))

print('Number of model parameters: {:,}'.format(
    sum(p.numel() for p in model.parameters())))

optimizer = optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
scheduler = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)
scaler    = GradScaler(device='cuda')

if _checkpoint is not None and 'optimizer' in _checkpoint:
    optimizer.load_state_dict(_checkpoint['optimizer'])
    scheduler.load_state_dict(_checkpoint['scheduler'])
    scaler.load_state_dict(_checkpoint['scaler'])
    print('  Optimizer / scheduler / scaler state restored.')
else:
    if _checkpoint is not None:
        print('  No optimizer state in checkpoint — optimizer starts fresh.')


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
    dist       = torch.abs(pred_centers.unsqueeze(2) -
                           gt_samples.unsqueeze(1))
    pred_to_gt = dist.min(dim=2)[0]
    gt_to_pred = dist.min(dim=1)[0]
    return pred_to_gt.mean() + gt_to_pred.mean()


def soft_argmax_disp(raw_cost, maxdisp):
    D        = raw_cost.shape[2]
    prob     = F.softmax(-raw_cost.squeeze(1), dim=1)
    disp_vals = torch.arange(D, device=raw_cost.device,
                             dtype=raw_cost.dtype).mul_(2.0).view(1, D, 1, 1)
    pred     = (prob * disp_vals).sum(dim=1, keepdim=True)
    pred     = F.interpolate(pred, scale_factor=2,
                             mode='bilinear', align_corners=False)
    return pred.squeeze(1)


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
    scaler.step(optimizer)
    scaler.update()

    return loss.item(), loss_silog.item(), loss_chamfer.item(), loss_aux.item()


def test(imgL, imgR, disp_true):
    model.eval()
    imgL      = imgL.to(device)
    imgR      = imgR.to(device)
    disp_true = disp_true.to(device)

    crop_h, crop_w = 256, 384
    _, _, H, W = imgL.shape
    top  = (H - crop_h) // 2 if H > crop_h else 0
    left = (W - crop_w) // 2 if W > crop_w else 0
    imgL      = imgL[:,  :, top:top+crop_h, left:left+crop_w]
    imgR      = imgR[:,  :, top:top+crop_h, left:left+crop_w]
    disp_true = disp_true[:, top:top+crop_h, left:left+crop_w]

    top_pad   = (((imgL.shape[2] // 16) + 1) * 16 - imgL.shape[2]) \
                if imgL.shape[2] % 16 != 0 else 0
    right_pad = (((imgL.shape[3] // 16) + 1) * 16 - imgL.shape[3]) \
                if imgL.shape[3] % 16 != 0 else 0

    imgL_pad = F.pad(imgL, (0, right_pad, top_pad, 0))
    imgR_pad = F.pad(imgR, (0, right_pad, top_pad, 0))

    with torch.no_grad():
        with autocast(device_type='cuda'):
            pred_disp, _, _, _ = model(imgL_pad, imgR_pad)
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
    global optimizer, scheduler, scaler
    start_full_time  = time.time()
    best_loss        = float('inf')
    patience_counter = 0
    stopped_early    = False

    if args.eval_only:
        print('Skipping training — eval only mode.')

    for epoch in range(start_epoch, args.epochs if not args.eval_only else start_epoch):
        current_lr = optimizer.param_groups[0]['lr']
        print('Epoch {} | lr = {:.2e}'.format(epoch, current_lr))
        total_train_loss   = 0.0
        total_silog_loss   = 0.0
        total_chamfer_loss = 0.0
        total_aux_loss     = 0.0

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

        n        = len(TrainImgLoader)
        avg_loss = total_train_loss / n
        print('epoch {} avg total loss = {:.4f}'.format(epoch, avg_loss))
        print('epoch {} avg silog loss = {:.4f}'.format(epoch, total_silog_loss   / n))
        print('epoch {} avg chamfer    = {:.4f}'.format(epoch, total_chamfer_loss / n))
        print('epoch {} avg aux loss   = {:.4f}'.format(epoch, total_aux_loss     / n))

        checkpoint = {
            'epoch':        epoch,
            'state_dict':   model.state_dict(),
            'optimizer':    optimizer.state_dict(),
            'scheduler':    scheduler.state_dict(),
            'scaler':       scaler.state_dict(),
            'train_loss':   avg_loss,
            'silog_loss':   total_silog_loss   / n,
            'chamfer_loss': total_chamfer_loss / n,
            'aux_loss':     total_aux_loss     / n,
        }
        torch.save(checkpoint,
                   os.path.join(args.savemodel, 'checkpoint_{}.tar'.format(epoch)))

        # ---- early stopping ----
        if avg_loss < best_loss - 1e-4:
            best_loss        = avg_loss
            patience_counter = 0
            torch.save(checkpoint,
                       os.path.join(args.savemodel, 'best_model.tar'))
            print('  -> new best loss {:.4f}, saved best_model.tar'.format(best_loss))
        else:
            patience_counter += 1
            print('  -> no improvement ({}/{}), best = {:.4f}'.format(
                patience_counter, args.patience, best_loss))
            if patience_counter >= args.patience:
                print('Early stopping triggered at epoch {}.'.format(epoch))
                stopped_early = True
                break

    print('full training time = {:.2f} HR'.format(
        (time.time() - start_full_time) / 3600.0))
    if stopped_early:
        print('Training stopped early. Best model saved as best_model.tar.')

    # -------- test --------
    del optimizer
    del scheduler
    torch.cuda.empty_cache()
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
