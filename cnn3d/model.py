"""Small residual 3D U-Net; newest-frame segmentation from a causal RGB clip."""

import torch
from torch import nn
from torch.nn import functional as F

def conv_block(in_channels, out_channels, stride=1):
    groups = min(4, out_channels)
    while out_channels % groups:
        groups -= 1
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(groups, out_channels),
        nn.LeakyReLU(.01, inplace=True),
    )

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.first = conv_block(in_channels, out_channels, stride)
        groups = min(4, out_channels)
        while out_channels % groups:
            groups -= 1

        self.second = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(groups, out_channels),
        )

        self.skip = (nn.Identity() if in_channels == out_channels and stride == 1 else
                     nn.Conv3d(in_channels, out_channels, 1, stride=stride, bias=False))
        self.activation = nn.LeakyReLU(.01, inplace=True)

    def forward(self, x):
        return self.activation(self.second(self.first(x)) + self.skip(x))


class SmallResEncUNet(nn.Module):
    def __init__(self, base_channels=8):
        super().__init__()
        if base_channels < 1:
            raise ValueError("base_channels must be positive")

        channels = [base_channels * 2**i for i in range(4)]
        self.encoder = nn.ModuleList([ResidualBlock(3, channels[0])])

        for previous, current in zip(channels, channels[1:]):
            self.encoder.append(nn.Sequential(
                ResidualBlock(previous, current, stride=(2, 2, 2)),
                ResidualBlock(current, current),
            ))

        self.decoder = nn.ModuleList([
            nn.Sequential(conv_block(channels[i+1] + channels[i], channels[i]),
                          conv_block(channels[i], channels[i]))
            for i in reversed(range(3))
        ])

        self.head = nn.Conv3d(channels[0], 1, 1)

    def forward(self, x):
        if x.ndim != 5 or x.shape[1] != 3:
            raise ValueError("Expected B × 3 × time × height × width RGB clips")
        
        skips = []
       
        for block in self.encoder:
            x = block(x)
            skips.append(x)
        
        for block, skip in zip(self.decoder, reversed(skips[:-1])):
            # Restore exact time/height/width sizes, including odd dimensions.
            x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
            x = block(torch.cat([x, skip], dim=1))

        return self.head(x)[:, :, -1]  # B × 1 × H × W logits for newest frame.


def masked_loss(logits, target, valid, dice_weight=1.0):
    """FP32 masked BCE + weighted per-image foreground soft Dice.

    Ignore labels never contribute to either term. Images with no valid pixels
    contribute zero. FP32 reductions avoid overflow under CUDA mixed precision.
    """
    if logits.shape != target.shape or logits.shape != valid.shape or logits.ndim != 4:
        raise ValueError("Expected matching B x 1 x H x W tensors")
    if dice_weight < 0:
        raise ValueError("dice_weight must be nonnegative")
    mask = valid.bool()
    scores = torch.where(mask, logits.float(), 0.)
    target = torch.where(mask, target.float(), 0.)
    weights = mask.float()
    bce = (F.binary_cross_entropy_with_logits(scores, target, reduction="none") * weights).sum()
    bce = bce / weights.sum().clamp_min(1)
    probability = torch.sigmoid(scores)
    dimensions = (1, 2, 3)
    intersection = (probability * target * weights).sum(dimensions)
    denominator = ((probability + target) * weights).sum(dimensions)
    dice = 1 - (2 * intersection + 1) / (denominator + 1)
    nonempty = weights.sum(dimensions) > 0
    dice = (dice * nonempty).sum() / nonempty.sum().clamp_min(1)
    return bce + dice_weight * dice
