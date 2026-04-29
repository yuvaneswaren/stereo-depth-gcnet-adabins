"""
dataloader/SampledSceneFlowLoader.py
======================================
A drop-in replacement for SceneFlowLoader.py that loads images from
the JSON file produced by compute_depth_distribution.py instead of
scanning the full 35,000-image dataset.

The JSON file contains a list of dicts, each with keys:
    { "left": <path>, "right": <path>, "disp": <path> }

Usage in main.py:
    from dataloader import SampledSceneFlowLoader as DA
    ...
    TrainImgLoader = torch.utils.data.DataLoader(
        DA.myImageFloder(sampled_json_path, training=True), ...
    )
"""

import os
import json
import random
import numpy as np
import torch
import torch.utils.data as data
from PIL import Image

from . import preprocess
from . import readpfm as rp

IMG_EXTENSIONS = (
    '.jpg', '.JPG', '.jpeg', '.JPEG',
    '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP',
)


def is_image_file(filename):
    return filename.endswith(IMG_EXTENSIONS)


def default_loader(path):
    return Image.open(path).convert('RGB')


def disparity_loader(path):
    return rp.readPFM(path)


def load_sampled_list(json_path):
    """
    Load the sampled entry list produced by compute_depth_distribution.py.
    Returns three parallel lists: left_imgs, right_imgs, disp_paths.
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            'Sampled list not found: {}\n'
            'Run compute_depth_distribution.py first.'.format(json_path)
        )

    with open(json_path, 'r') as f:
        entries = json.load(f)

    left_imgs  = [e['left']  for e in entries]
    right_imgs = [e['right'] for e in entries]
    disp_paths = [e['disp']  for e in entries]

    print('[SampledLoader] Loaded {:,} entries from {}'.format(
        len(entries), json_path))

    return left_imgs, right_imgs, disp_paths


class myImageFloder(data.Dataset):
    """
    Dataset that reads from a pre-sampled JSON list.
    Interface is identical to SceneFlowLoader.myImageFloder so that
    main.py needs minimal changes.

    Args:
        json_path (str)  : path to sampled_1000.json
        training  (bool) : if True, applies random crops (train mode)
                           if False, returns full images (test/val mode)
        loader           : image loader function
        dploader         : disparity loader function
    """

    def __init__(self, json_path, training,
                 loader=default_loader, dploader=disparity_loader):

        self.left, self.right, self.disp_L = load_sampled_list(json_path)
        self.training = training
        self.loader   = loader
        self.dploader = dploader

    def __getitem__(self, index):
        left_path  = self.left[index]
        right_path = self.right[index]
        disp_path  = self.disp_L[index]

        left_img  = self.loader(left_path)
        right_img = self.loader(right_path)

        dataL, _ = self.dploader(disp_path)
        dataL    = np.ascontiguousarray(dataL, dtype=np.float32)

        if self.training:
            w, h   = left_img.size
            th, tw = 256, 384

            # guard against images smaller than the crop size
            tw = min(tw, w)
            th = min(th, h)

            x1 = random.randint(0, w - tw)
            y1 = random.randint(0, h - th)

            left_img  = left_img.crop((x1, y1, x1 + tw, y1 + th))
            right_img = right_img.crop((x1, y1, x1 + tw, y1 + th))
            dataL     = dataL[y1:y1 + th, x1:x1 + tw]

            processed = preprocess.get_transform(augment=False)
            left_img  = processed(left_img)
            right_img = processed(right_img)

        else:
            processed = preprocess.get_transform(augment=False)
            left_img  = processed(left_img)
            right_img = processed(right_img)

        return left_img, right_img, dataL

    def __len__(self):
        return len(self.left)
