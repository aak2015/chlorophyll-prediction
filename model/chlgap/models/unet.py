"""Residual U-Net with GroupNorm (the original model).

Model-file contract (every file in this folder follows it):
    build(in_channels, **params) -> torch.nn.Module
    forward(x[B, C, H, W]) returns either
        (mu, log_sigma), each [B, 1, H, W]   -> mean + uncertainty, or
        one tensor [B, 1, H, W]               -> mean only (no uncertainty)
    Any H, W must work (pad internally if the network needs multiples of 2^k).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, groups=8, drop=0.0):
        super().__init__()
        g = min(groups, cout)
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(g, cout), nn.SiLU(),
            nn.Dropout2d(drop) if drop else nn.Identity(),
            nn.Conv2d(cout, cout, 3, padding=1, padding_mode="replicate", bias=False),
            nn.GroupNorm(g, cout), nn.SiLU(),
        )
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        return self.net(x) + self.skip(x)          # residual block


class UNet(nn.Module):
    """Standard U-Net (Ronneberger et al., 2015) with residual conv blocks,
    GroupNorm (stable at batch sizes of 2-8) and replicate padding to limit
    edge artifacts. Output: [mean anomaly, log sigma]."""

    def __init__(self, cin, base=32, depth=4, drop=0.1):
        super().__init__()
        self.depth = depth
        ch = [base * 2 ** i for i in range(depth + 1)]
        self.inc = ConvBlock(cin, ch[0])
        self.downs = nn.ModuleList(ConvBlock(ch[i], ch[i + 1], drop=drop if i == depth - 1 else 0)
                                   for i in range(depth))
        self.ups = nn.ModuleList(nn.ConvTranspose2d(ch[i + 1], ch[i], 2, stride=2)
                                 for i in reversed(range(depth)))
        self.decs = nn.ModuleList(ConvBlock(2 * ch[i], ch[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(ch[0], 2, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)  # start = climatology

    def forward(self, x):
        H, W = x.shape[-2:]
        m = 2 ** self.depth
        ph, pw = (-H) % m, (-W) % m
        x = F.pad(x, (0, pw, 0, ph), mode="replicate")
        skips = [self.inc(x)]
        for d in self.downs:
            skips.append(d(F.max_pool2d(skips[-1], 2)))
        h = skips.pop()
        for up, dec in zip(self.ups, self.decs):
            h = dec(torch.cat([up(h), skips.pop()], 1))
        out = self.head(h)[..., :H, :W]
        mu, logsig = out[:, :1], out[:, 1:].clamp(-5, 3)
        return mu, logsig


def build(in_channels, base=32, depth=3, dropout=0.1):
    return UNet(in_channels, base=base, depth=depth, drop=dropout)
