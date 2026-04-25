"""
compute_depth_distribution.py
=================================
Step 1: Scan all ~35,000 Scene Flow disparity (.pfm) files and compute
        the average disparity (mean depth proxy) for each image.
Step 2: Plot the distribution of average disparities across the dataset.
Step 3: Stratified-sample 1,000 images that represent the full distribution.
Step 4: Save the sampled image paths to a JSON file for use in training.

Run this BEFORE main.py. No GPU needed.

Usage:
    python compute_depth_distribution.py --datapath /path/to/sceneflow/ \
                                         --num_samples 1000 \
                                         --output_dir ./distribution_output
"""

import os
import re
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ------------------------------------------------------------------ #
#  Argument parsing                                                    #
# ------------------------------------------------------------------ #
parser = argparse.ArgumentParser(description='Scene Flow depth distribution analysis')
parser.add_argument('--datapath',    required=True,
                    help='Root folder of the Scene Flow dataset')
parser.add_argument('--num_samples', type=int, default=1000,
                    help='Number of images to sample from the distribution (default: 1000)')
parser.add_argument('--num_bins',    type=int, default=20,
                    help='Number of histogram bins for stratified sampling (default: 20)')
parser.add_argument('--output_dir',  default='./distribution_output',
                    help='Folder to save plots and the sampled list JSON')
args = parser.parse_args()

os.makedirs(args.output_dir, exist_ok=True)


# ------------------------------------------------------------------ #
#  PFM reader (reused from dataloader/readpfm.py)                     #
# ------------------------------------------------------------------ #
def readPFM(file):
    """Read a .pfm disparity file and return (data_array, scale)."""
    with open(file, 'rb') as f:
        header = f.readline().rstrip()
        try:
            header = header.decode('utf-8')
        except Exception:
            import chardet
            enc = chardet.detect(header)['encoding']
            header = header.decode(enc)

        if header == 'PF':
            color = True
        elif header == 'Pf':
            color = False
        else:
            raise ValueError('Not a PFM file: {}'.format(file))

        dim_match = re.match(r'^(\d+)\s(\d+)\s$', f.readline().decode('utf-8'))
        if not dim_match:
            raise ValueError('Malformed PFM header in: {}'.format(file))
        width, height = map(int, dim_match.groups())

        scale = float(f.readline().rstrip().decode('utf-8'))
        endian = '<' if scale < 0 else '>'
        scale = abs(scale)

        data = np.fromfile(f, endian + 'f')
        shape = (height, width, 3) if color else (height, width)
        data = np.flipud(np.reshape(data, shape))
    return data, scale


# ------------------------------------------------------------------ #
#  Collect all disparity file paths (mirrors listflowfile.py logic)   #
# ------------------------------------------------------------------ #
IMG_EXTENSIONS = ('.jpg', '.JPG', '.jpeg', '.JPEG',
                  '.png', '.PNG', '.ppm', '.PPM', '.bmp', '.BMP')

def is_image_file(filename):
    return filename.endswith(IMG_EXTENSIONS)


def collect_all_entries(filepath):
    """
    Walk the Scene Flow folder structure and return a list of dicts:
        { 'left': <path>, 'right': <path>, 'disp': <path> }
    Mirrors the logic in dataloader/listflowfile.py so the same images
    are picked up.
    """
    entries = []
    filepath = filepath if filepath.endswith('/') else filepath + '/'

    classes = [d for d in os.listdir(filepath)
               if os.path.isdir(os.path.join(filepath, d))]
    image_dirs = [x for x in classes if 'frames_cleanpass' in x]
    disp_dirs  = [x for x in classes if 'disparity'        in x]

    # ---------- Monkaa ----------
    try:
        monkaa_img  = filepath + [x for x in image_dirs if 'monkaa' in x][0]
        monkaa_disp = filepath + [x for x in disp_dirs  if 'monkaa' in x][0]
        for dd in os.listdir(monkaa_img):
            left_dir = os.path.join(monkaa_img, dd, 'left')
            if not os.path.isdir(left_dir):
                continue
            for im in os.listdir(left_dir):
                if not is_image_file(im):
                    continue
                entries.append({
                    'left':  os.path.join(monkaa_img,  dd, 'left',  im),
                    'right': os.path.join(monkaa_img,  dd, 'right', im),
                    'disp':  os.path.join(monkaa_disp, dd, 'left',
                                          im.rsplit('.', 1)[0] + '.pfm'),
                })
    except IndexError:
        print('[WARN] Monkaa subset not found – skipping.')

    # ---------- FlyingThings3D (TRAIN split only) ----------
    try:
        flying_img  = filepath + [x for x in image_dirs
                                   if x == 'frames_cleanpass'][0]
        flying_disp = filepath + [x for x in disp_dirs
                                   if x == 'frames_disparity'][0]
        for ss in ['A', 'B', 'C']:
            train_dir = os.path.join(flying_img, 'TRAIN', ss)
            if not os.path.isdir(train_dir):
                continue
            for ff in os.listdir(train_dir):
                left_dir = os.path.join(train_dir, ff, 'left')
                if not os.path.isdir(left_dir):
                    continue
                for im in os.listdir(left_dir):
                    if not is_image_file(im):
                        continue
                    entries.append({
                        'left':  os.path.join(flying_img,  'TRAIN', ss, ff, 'left',  im),
                        'right': os.path.join(flying_img,  'TRAIN', ss, ff, 'right', im),
                        'disp':  os.path.join(flying_disp, 'TRAIN', ss, ff, 'left',
                                              im.rsplit('.', 1)[0] + '.pfm'),
                    })
    except IndexError:
        print('[WARN] FlyingThings3D subset not found – skipping.')

    # ---------- Driving ----------
    try:
        driving_img  = filepath + [x for x in image_dirs if 'driving' in x][0] + '/'
        driving_disp = filepath + [x for x in disp_dirs  if 'driving' in x][0]
        for focal in ['35mm_focallength', '15mm_focallength']:
            for direction in ['scene_backwards', 'scene_forwards']:
                for speed in ['fast', 'slow']:
                    left_dir = os.path.join(driving_img, focal, direction, speed, 'left')
                    if not os.path.isdir(left_dir):
                        continue
                    for im in os.listdir(left_dir):
                        if not is_image_file(im):
                            continue
                        entries.append({
                            'left':  os.path.join(driving_img, focal, direction, speed, 'left',  im),
                            'right': os.path.join(driving_img, focal, direction, speed, 'right', im),
                            'disp':  os.path.join(driving_disp, focal, direction, speed, 'left',
                                                  im.rsplit('.', 1)[0] + '.pfm'),
                        })
    except IndexError:
        print('[WARN] Driving subset not found – skipping.')

    return entries


# ------------------------------------------------------------------ #
#  Compute average disparity per image                                 #
# ------------------------------------------------------------------ #
def compute_average_disparities(entries):
    """
    For each entry, load the .pfm disparity map, mask out invalid pixels
    (disp <= 0 or disp >= 1e6), and compute the mean disparity.

    Returns two parallel lists:
        valid_entries     – subset of entries where pfm loaded successfully
        avg_disparities   – corresponding mean disparity values (float list)
    """
    valid_entries   = []
    avg_disparities = []

    print('\n[1/3] Computing average disparity for {:,} images...'.format(len(entries)))

    for entry in tqdm(entries, unit='img'):
        disp_path = entry['disp']
        if not os.path.exists(disp_path):
            continue
        try:
            disp, _ = readPFM(disp_path)
            # mask out invalid regions (infinity, zeros, negatives)
            valid_mask = (disp > 0) & (disp < 1e6)
            if valid_mask.sum() == 0:
                continue
            avg_disp = float(np.mean(disp[valid_mask]))
            valid_entries.append(entry)
            avg_disparities.append(avg_disp)
        except Exception as e:
            # skip corrupted files silently
            continue

    print('  -> {:,} images with valid disparity data'.format(len(valid_entries)))
    return valid_entries, avg_disparities


# ------------------------------------------------------------------ #
#  Plot the distribution                                               #
# ------------------------------------------------------------------ #
def plot_distribution(avg_disparities, output_dir, num_bins):
    """Save a histogram of average disparities."""
    print('\n[2/3] Plotting distribution...')

    avg_arr = np.array(avg_disparities)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Scene Flow – Average Disparity Distribution\n'
                 '({:,} images)'.format(len(avg_arr)), fontsize=13)

    # Raw histogram
    axes[0].hist(avg_arr, bins=num_bins, color='steelblue', edgecolor='white', linewidth=0.5)
    axes[0].set_xlabel('Average Disparity (pixels)')
    axes[0].set_ylabel('Number of Images')
    axes[0].set_title('Full Distribution')
    axes[0].axvline(np.mean(avg_arr),   color='red',    linestyle='--', label='Mean')
    axes[0].axvline(np.median(avg_arr), color='orange', linestyle='--', label='Median')
    axes[0].legend()

    # Cumulative distribution
    sorted_arr = np.sort(avg_arr)
    cdf = np.arange(1, len(sorted_arr) + 1) / len(sorted_arr)
    axes[1].plot(sorted_arr, cdf, color='steelblue', linewidth=1.5)
    axes[1].set_xlabel('Average Disparity (pixels)')
    axes[1].set_ylabel('Cumulative Fraction')
    axes[1].set_title('Cumulative Distribution (CDF)')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, 'disparity_distribution.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print('  -> Distribution plot saved to:', save_path)

    # Print summary statistics
    print('\n  Distribution Summary:')
    print('    Min    : {:.2f}'.format(np.min(avg_arr)))
    print('    Max    : {:.2f}'.format(np.max(avg_arr)))
    print('    Mean   : {:.2f}'.format(np.mean(avg_arr)))
    print('    Median : {:.2f}'.format(np.median(avg_arr)))
    print('    Std Dev: {:.2f}'.format(np.std(avg_arr)))


# ------------------------------------------------------------------ #
#  Stratified sampling                                                 #
# ------------------------------------------------------------------ #
def stratified_sample(valid_entries, avg_disparities, num_samples, num_bins):
    """
    Divide the disparity range into num_bins equal-width bins.
    Allocate samples proportionally to each bin's image count
    (so every part of the distribution is fairly represented).
    Returns the sampled subset of entries.
    """
    print('\n[3/3] Stratified sampling {:,} images from {:,} total...'.format(
        num_samples, len(valid_entries)))

    avg_arr = np.array(avg_disparities)
    bin_edges = np.linspace(avg_arr.min(), avg_arr.max() + 1e-6, num_bins + 1)

    # assign each image to a bin
    bin_indices = np.digitize(avg_arr, bin_edges) - 1   # 0-indexed

    # collect images per bin
    bins = {}
    for img_idx, b in enumerate(bin_indices):
        bins.setdefault(b, []).append(img_idx)

    # proportional allocation: bins with more images get more samples
    total = len(valid_entries)
    sampled_img_indices = []

    for b in range(num_bins):
        if b not in bins:
            continue
        bin_images = bins[b]
        proportion  = len(bin_images) / total
        quota       = max(1, round(proportion * num_samples))
        quota       = min(quota, len(bin_images))

        rng = np.random.default_rng(seed=42 + b)   # reproducible
        chosen = rng.choice(bin_images, size=quota, replace=False).tolist()
        sampled_img_indices.extend(chosen)

    # if rounding gave us too many or too few, trim / top-up randomly
    rng = np.random.default_rng(seed=0)
    if len(sampled_img_indices) > num_samples:
        sampled_img_indices = rng.choice(
            sampled_img_indices, size=num_samples, replace=False).tolist()
    elif len(sampled_img_indices) < num_samples:
        remaining = list(set(range(total)) - set(sampled_img_indices))
        extra = rng.choice(
            remaining,
            size=min(num_samples - len(sampled_img_indices), len(remaining)),
            replace=False).tolist()
        sampled_img_indices.extend(extra)

    sampled_entries = [valid_entries[i] for i in sampled_img_indices]

    # print how many came from each bin
    print('\n  Samples per disparity bin:')
    sampled_bins = [bin_indices[i] for i in sampled_img_indices]
    for b in range(num_bins):
        count_total   = len(bins.get(b, []))
        count_sampled = sampled_bins.count(b)
        lo = bin_edges[b]
        hi = bin_edges[b + 1]
        print('    Bin {:2d} [{:6.1f} – {:6.1f}]:  {:5,} total  ->  {:3d} sampled'.format(
            b, lo, hi, count_total, count_sampled))

    print('\n  Total sampled: {:,}'.format(len(sampled_entries)))
    return sampled_entries


# ------------------------------------------------------------------ #
#  Save sampled list to JSON                                           #
# ------------------------------------------------------------------ #
def save_sampled_list(sampled_entries, output_dir):
    out_path = os.path.join(output_dir, 'sampled_1000.json')
    with open(out_path, 'w') as f:
        json.dump(sampled_entries, f, indent=2)
    print('\n  Sampled list saved to:', out_path)
    print('  Format: list of dicts with keys "left", "right", "disp"')
    return out_path


# ------------------------------------------------------------------ #
#  Main                                                                #
# ------------------------------------------------------------------ #
def main():
    print('=' * 60)
    print('  Scene Flow Depth Distribution Analysis')
    print('  Dataset path :', args.datapath)
    print('  Target samples:', args.num_samples)
    print('  Histogram bins:', args.num_bins)
    print('  Output dir   :', args.output_dir)
    print('=' * 60)

    # 1. Collect all file paths
    print('\nScanning dataset directory...')
    entries = collect_all_entries(args.datapath)
    print('  -> Found {:,} stereo pairs total'.format(len(entries)))

    if len(entries) == 0:
        print('\n[ERROR] No images found. Check --datapath and folder names.')
        print('  Expected subfolders like: frames_cleanpass, frames_disparity,')
        print('  monkaa_frames_cleanpass, monkaa_disparity, driving_frames_cleanpass, etc.')
        return

    # 2. Compute average disparity per image
    valid_entries, avg_disparities = compute_average_disparities(entries)

    if len(valid_entries) == 0:
        print('\n[ERROR] No valid disparity files found.')
        return

    # 3. Plot distribution
    plot_distribution(avg_disparities, args.output_dir, args.num_bins)

    # 4. Stratified sample
    sampled_entries = stratified_sample(
        valid_entries, avg_disparities, args.num_samples, args.num_bins)

    # 5. Save sampled list
    out_path = save_sampled_list(sampled_entries, args.output_dir)

    print('\n' + '=' * 60)
    print('  DONE.')
    print('  Next step: run main.py with --sampled_list', out_path)
    print('=' * 60)


if __name__ == '__main__':
    main()
