"""Builds one input stack per day and hides pixels behind real cloud shapes."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset

from .preprocess import Cube


class GapDataset(Dataset):
    """days = {'chl': (first, last), 'sst': (...), 'wind': (...)}, offsets from
    the target day t (config.day_ranges). chl must include 0."""

    def __init__(self, cube: Cube, idx, days, train=True, patch=None,
                 min_obs_frac=0.05, seed=0):
        self.c, self.days = cube, days
        self.train, self.patch = train, patch
        self.rng = np.random.default_rng(seed)
        T = len(cube.time)
        lo = max(0, -min(a for a, _ in days.values()))
        hi = T - max(0, max(b for _, b in days.values()))
        sea_n = cube.sea.sum()
        frac = cube.obs.reshape(T, -1).sum(1) / max(sea_n, 1)
        idx = np.asarray(idx)
        idx = idx[(idx >= lo) & (idx < hi)]
        self.idx = idx[frac[idx] >= min_obs_frac] if train else idx
        self.donors = np.where((frac > 0.02) & (frac < 0.95))[0]

    def __len__(self):
        return len(self.idx)

    @staticmethod
    def n_channels(days, n_wind):
        """Number of input layers for these day ranges."""
        n = {k: b - a + 1 for k, (a, b) in days.items()}
        return 2 * n["chl"] + n["sst"] + n["wind"] * n_wind + 4

    def _inputs(self, t, hide=None):
        """Input stack for day t; `hide` erases those pixels on day t only."""
        c = self.c
        span = lambda k: list(range(t + self.days[k][0], t + self.days[k][1] + 1))
        tc, ts, tw = span("chl"), span("sst"), span("wind")
        anom = c.anom[tc].copy(); obs = c.obs[tc].astype(np.float32).copy()
        if hide is not None:
            k = -self.days["chl"][0]
            anom[k][hide] = 0.0; obs[k][hide] = 0.0
        sea = c.sea.astype(np.float32)
        ang = 2 * np.pi * c.doy[t] / 365.25
        H, W = sea.shape
        x = np.concatenate([
            anom, obs,
            c.sst[ts],
            c.wind[tw].reshape(-1, H, W),
            c.clim_t[t][None],
            sea[None],
            np.full((1, H, W), math.sin(ang), np.float32),
            np.full((1, H, W), math.cos(ang), np.float32),
        ], 0)
        x *= sea[None]
        return x.astype(np.float32)

    def __getitem__(self, i):
        """One sample: (input, truth, hidden mask, visible mask, day index)."""
        t = int(self.idx[i]); c = self.c
        obs_t = c.obs[t] & c.sea
        hide = np.zeros_like(obs_t)
        if self.train:
            for _ in range(self.rng.integers(1, 3)):
                d = int(self.rng.choice(self.donors))
                hide |= ~c.obs[d]
            hide &= obs_t
            if hide.sum() < 0.1 * obs_t.sum():
                blob = ndimage.gaussian_filter(
                    self.rng.standard_normal(obs_t.shape), 4) > 0.3
                hide |= blob & obs_t
        x = self._inputs(t, hide if self.train else None)
        y = np.where(obs_t, c.anom[t], 0.0).astype(np.float32)
        m_hid = (hide & obs_t).astype(np.float32)
        m_vis = (obs_t & ~hide).astype(np.float32)
        out = [x, y[None], m_hid[None], m_vis[None]]
        if self.patch and self.train:
            H, W = obs_t.shape; p = self.patch
            if H > p and W > p:
                i0 = self.rng.integers(0, H - p + 1); j0 = self.rng.integers(0, W - p + 1)
                out = [a[:, i0:i0 + p, j0:j0 + p] for a in out]
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in out) + (t,)
