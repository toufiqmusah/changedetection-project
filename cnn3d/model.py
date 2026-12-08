"""
ResEnc Inspired Architecture.
"""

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
                ResidualBlock(previous, current, stride=(1, 2, 2)),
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
            # Preserve temporal depth, restore the exact spatial skip dimensions.
            x = F.interpolate(x, size=skip.shape[2:], mode="nearest")
            x = block(torch.cat([x, skip], dim=1))

        return self.head(x)[:, :, -1]  # B × 1 × H × W logits for newest frame.


def masked_loss(logits, target, valid):
    """Mean BCE plus per-image soft Dice, excluding ignored pixels from both."""
    valid = valid.to(logits.dtype)
    target = target.to(logits.dtype)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum()
    bce = bce / valid.sum().clamp_min(1)
    probability = torch.sigmoid(logits)
    dimensions = (1, 2, 3)
    intersection = (probability * target * valid).sum(dimensions)
    denominator = ((probability + target) * valid).sum(dimensions)
    dice = 1 - (2 * intersection + 1) / (denominator + 1)
    nonempty = valid.sum(dimensions) > 0
    dice = (dice * nonempty).sum() / nonempty.sum().clamp_min(1)
    return bce + dice
