from __future__ import print_function
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .submodule import convbn, convbn_3d


class GCNetFeature(nn.Module):
    """
    Simpler Siamese feature extractor for GC-Net-style stereo.
    Produces 1/2-resolution feature maps.
    """
    def __init__(self):
        super(GCNetFeature, self).__init__()

        self.features = nn.Sequential(
            convbn(3, 32, 5, 2, 2, 1),
            nn.ReLU(inplace=True),

            convbn(32, 32, 3, 1, 1, 1),
            nn.ReLU(inplace=True),

            convbn(32, 32, 3, 1, 1, 1),
            nn.ReLU(inplace=True),

            convbn(32, 32, 3, 1, 1, 1),
            nn.ReLU(inplace=True),

            convbn(32, 32, 3, 1, 1, 1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False)
        )

    def forward(self, x):
        return self.features(x)


class GCNet3DRegularizer(nn.Module):
    """
    3D encoder-decoder regularizer.
    Returns both the internal feature map and the final cost tensor.
    """
    def __init__(self):
        super(GCNet3DRegularizer, self).__init__()

        self.conv_start = nn.Sequential(
            convbn_3d(64, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            convbn_3d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True)
        )

        self.down1 = nn.Sequential(
            convbn_3d(32, 64, 3, 2, 1),
            nn.ReLU(inplace=True),
            convbn_3d(64, 64, 3, 1, 1),
            nn.ReLU(inplace=True)
        )

        self.down2 = nn.Sequential(
            convbn_3d(64, 64, 3, 2, 1),
            nn.ReLU(inplace=True),
            convbn_3d(64, 64, 3, 1, 1),
            nn.ReLU(inplace=True)
        )

        self.down3 = nn.Sequential(
            convbn_3d(64, 128, 3, 2, 1),
            nn.ReLU(inplace=True),
            convbn_3d(128, 128, 3, 1, 1),
            nn.ReLU(inplace=True)
        )

        self.bottleneck = nn.Sequential(
            convbn_3d(128, 128, 3, 1, 1),
            nn.ReLU(inplace=True),
            convbn_3d(128, 128, 3, 1, 1),
            nn.ReLU(inplace=True)
        )

        self.up3 = nn.Sequential(
            nn.ConvTranspose3d(
                128, 64, kernel_size=3, stride=2,
                padding=1, output_padding=1, bias=False
            ),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True)
        )

        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(
                64, 64, kernel_size=3, stride=2,
                padding=1, output_padding=1, bias=False
            ),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True)
        )

        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(
                64, 32, kernel_size=3, stride=2,
                padding=1, output_padding=1, bias=False
            ),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True)
        )

        self.classify = nn.Sequential(
            convbn_3d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 1, kernel_size=3, stride=1, padding=1, bias=False)
        )

    def forward(self, x):
        x0 = self.conv_start(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)

        x4 = self.bottleneck(x3)

        x = self.up3(x4) + x2
        x = self.up2(x) + x1
        x = self.up1(x) + x0

        cost = self.classify(x)
        return x, cost


class AdaptiveBinsHead(nn.Module):
    """
    Predicts:
    1) image-adaptive bin centers
    2) per-pixel bin attention
    3) final disparity as weighted sum of bin centers
    """
    def __init__(self, in_channels=32, num_bins=64, maxdisp=192):
        super(AdaptiveBinsHead, self).__init__()
        self.num_bins = num_bins
        self.maxdisp = maxdisp

        # global branch -> bin widths
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.bin_mlp = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, num_bins, kernel_size=1, bias=True)
        )

        # local branch -> per-pixel attention over bins
        self.pixel_head = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_bins, kernel_size=1, bias=True)
        )

    def forward(self, feat3d, out_h, out_w):
        """
        feat3d: [B, C, D, H, W]
        returns:
            pred_disp:   [B, 1, H_full, W_full]
            bin_centers: [B, K]
            attn:        [B, K, H_full, W_full]
        """
        B, C, D, H, W = feat3d.shape

        # ---- predict adaptive bin widths ----
        pooled = self.global_pool(feat3d)                     # [B,C,1,1,1]
        bin_logits = self.bin_mlp(pooled).view(B, self.num_bins)  # [B,K]

        bin_widths = F.softmax(bin_logits, dim=1) * float(self.maxdisp)
        bin_edges = torch.cumsum(bin_widths, dim=1)           # [B,K]
        left_edges = torch.cat(
            [torch.zeros(B, 1, device=feat3d.device, dtype=feat3d.dtype),
             bin_edges[:, :-1]],
            dim=1
        )
        bin_centers = 0.5 * (left_edges + bin_edges)          # [B,K]

        # ---- collapse 3D features to 2D for per-pixel bin attention ----
        feat2d = torch.mean(feat3d, dim=2)                    # [B,C,H,W]
        feat2d = F.interpolate(
            feat2d, size=(out_h, out_w),
            mode='bilinear', align_corners=False
        )

        attn_logits = self.pixel_head(feat2d)                 # [B,K,H,W]
        attn = F.softmax(attn_logits, dim=1)

        # weighted sum of adaptive bin centers
        centers = bin_centers.unsqueeze(-1).unsqueeze(-1)     # [B,K,1,1]
        pred_disp = torch.sum(attn * centers, dim=1, keepdim=True)  # [B,1,H,W]

        return pred_disp, bin_centers, attn


class GCNetAdaBins(nn.Module):
    def __init__(self, maxdisp, num_bins=64):
        super(GCNetAdaBins, self).__init__()
        self.maxdisp = maxdisp
        self.num_bins = num_bins

        self.feature_extraction = GCNetFeature()
        self.cost_regularization = GCNet3DRegularizer()
        self.adabins_head = AdaptiveBinsHead(
            in_channels=32,
            num_bins=num_bins,
            maxdisp=maxdisp
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.Conv3d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.ConvTranspose3d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1.0)
                m.bias.data.zero_()
            elif isinstance(m, nn.BatchNorm3d):
                m.weight.data.fill_(1.0)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.bias.data.zero_()

    def build_cost_volume(self, left_feat, right_feat):
        B, C, H, W = left_feat.shape
        D = self.maxdisp // 2

        # Pad right feature with D-1 zeros on the left → [B, C, H, W+D-1]
        right_padded = F.pad(right_feat, (D - 1, 0))

        # Unfold along width: produces [B, C, H, D, W] where index d gives
        # right_feat shifted by d (zero-padded for invalid positions).
        # unfold gives windows in ascending shift order, flip reverses to
        # match disparity index d = shift amount.
        right_shifted = right_padded.unfold(3, W, 1).flip(3)  # [B, C, H, D, W]
        right_shifted = right_shifted.permute(0, 1, 3, 2, 4).contiguous()  # [B, C, D, H, W]

        left_expanded = left_feat.unsqueeze(2).expand(B, C, D, H, W)

        cost = torch.cat([left_expanded, right_shifted], dim=1)  # [B, 2C, D, H, W]
        return cost.contiguous()

    def forward(self, left, right):
        left_feat = self.feature_extraction(left)
        right_feat = self.feature_extraction(right)

        cost = self.build_cost_volume(left_feat, right_feat)

        feat3d, raw_cost = self.cost_regularization(cost)

        pred_disp, bin_centers, attn = self.adabins_head(
            feat3d,
            out_h=left.size(2),
            out_w=left.size(3)
        )

        return pred_disp, bin_centers, attn, raw_cost


def stackhourglass(maxdisp):
    return GCNetAdaBins(maxdisp=maxdisp, num_bins=64)