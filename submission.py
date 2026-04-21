from __future__ import print_function
import argparse
import os
import time

import torch
import torchvision.transforms as transforms
import torch.nn.functional as F

from models import *
from PIL import Image

parser = argparse.ArgumentParser(description='GC-Net + AdaBins-style stereo inference')

parser.add_argument('--KITTI', default='2015', help='KITTI version')
parser.add_argument('--datapath', required=True, help='path to KITTI testing folder')
parser.add_argument('--loadmodel', required=True, help='path to trained checkpoint')
parser.add_argument('--model', default='stackhourglass', help='kept for repo compatibility')
parser.add_argument('--maxdisp', type=int, default=192, help='maximum disparity')
parser.add_argument('--seed', type=int, default=1, metavar='S', help='random seed')
parser.add_argument('--outdir', default='./submission_results', help='directory to save disparity maps')

args = parser.parse_args()

torch.manual_seed(args.seed)

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Using device:", device)
os.makedirs(args.outdir, exist_ok=True)

if args.KITTI == '2015':
    from dataloader import KITTI_submission_loader as DA
else:
    from dataloader import KITTI_submission_loader2012 as DA

test_left_img, test_right_img = DA.dataloader(args.datapath)

if args.model == 'stackhourglass':
    model = stackhourglass(args.maxdisp)
elif args.model == 'basic':
    model = basic(args.maxdisp)
else:
    raise ValueError("Unknown model: {}".format(args.model))

model = model.to(device)

print("Loading checkpoint:", args.loadmodel)
state = torch.load(args.loadmodel, map_location=device)
model.load_state_dict(state['state_dict'])

print('Number of model parameters: {}'.format(sum(p.numel() for p in model.parameters())))


def test(imgL, imgR):
    model.eval()

    imgL = imgL.to(device)
    imgR = imgR.to(device)

    with torch.no_grad():
        pred_disp, bin_centers, attn = model(imgL, imgR)

    pred_disp = torch.squeeze(pred_disp, 1).detach().cpu().numpy()
    return pred_disp


def main():
    normal_mean_var = {
        'mean': [0.485, 0.456, 0.406],
        'std': [0.229, 0.224, 0.225]
    }

    infer_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(**normal_mean_var)
    ])

    for inx in range(len(test_left_img)):
        imgL_o = Image.open(test_left_img[inx]).convert('RGB')
        imgR_o = Image.open(test_right_img[inx]).convert('RGB')

        imgL = infer_transform(imgL_o)
        imgR = infer_transform(imgR_o)

        if imgL.shape[1] % 16 != 0:
            top_pad = ((imgL.shape[1] // 16) + 1) * 16 - imgL.shape[1]
        else:
            top_pad = 0

        if imgL.shape[2] % 16 != 0:
            right_pad = ((imgL.shape[2] // 16) + 1) * 16 - imgL.shape[2]
        else:
            right_pad = 0

        imgL = F.pad(imgL, (0, right_pad, top_pad, 0)).unsqueeze(0)
        imgR = F.pad(imgR, (0, right_pad, top_pad, 0)).unsqueeze(0)

        start_time = time.time()
        pred_disp = test(imgL, imgR)[0]
        print('Sample {} time = {:.2f}'.format(inx, time.time() - start_time))

        if top_pad != 0:
            pred_disp = pred_disp[top_pad:, :]
        if right_pad != 0:
            pred_disp = pred_disp[:, :-right_pad]

        pred_disp = (pred_disp * 256).astype('uint16')
        pred_disp = Image.fromarray(pred_disp)

        outname = os.path.basename(test_left_img[inx])
        pred_disp.save(os.path.join(args.outdir, outname))


if __name__ == '__main__':
    main()