"""SAR water U-Net shared by training (training/train_sar_water.py) and the app.

Keeping the architecture and normalisation here guarantees that inference uses
exactly the preprocessing the model was trained with.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VV_MEAN, VV_STD = -12.5, 5.0
VH_MEAN, VH_STD = -20.0, 5.0


def normalise_sar(vv_db: np.ndarray, vh_db: np.ndarray | None) -> np.ndarray:
    """Return a (3, H, W) float32 array: [VV, VH, vh_available]."""
    vv = (np.clip(np.nan_to_num(vv_db, nan=VV_MEAN), -50, 5) - VV_MEAN) / VV_STD
    if vh_db is None:
        vh = np.zeros_like(vv)
        flag = np.zeros_like(vv)
    else:
        vh = (np.clip(np.nan_to_num(vh_db, nan=VH_MEAN), -50, 5) - VH_MEAN) / VH_STD
        flag = np.ones_like(vv)
    return np.stack([vv, vh, flag]).astype("float32")


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SmallUNet(nn.Module):
    """Four-level U-Net (~1.9M parameters) suitable for CPU training."""

    def __init__(self, in_channels: int = 3, widths=(16, 32, 64, 128)) -> None:
        super().__init__()
        self.downs = nn.ModuleList()
        c = in_channels
        for w in widths:
            self.downs.append(_block(c, w))
            c = w
        self.bottleneck = _block(widths[-1], widths[-1] * 2)
        self.ups = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        c = widths[-1] * 2
        for w in reversed(widths):
            self.ups.append(nn.ConvTranspose2d(c, w, 2, stride=2))
            self.up_blocks.append(_block(w * 2, w))
            c = w
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        pad_h, pad_w = (-h) % 16, (-w) % 16
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
        skips = []
        for down in self.downs:
            x = down(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, block, skip in zip(self.ups, self.up_blocks, reversed(skips)):
            x = block(torch.cat([up(x), skip], dim=1))
        return self.head(x)[..., :h, :w]
