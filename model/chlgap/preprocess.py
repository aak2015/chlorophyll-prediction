"""log10 transform, reference map (climatology), standardization."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .data import fill_dynamic

LOG_FLOOR, LOG_CEIL = 1e-3, 100.0   # mg m^-3 clip range before log10


@dataclass
class Prep:
    clim_mode: str = "seasonal"      # "seasonal" (day-of-year) or "mean" (one map)
    clim_smooth_days: int = 31
    chl_mu: float = 0.0
    chl_sd: float = 1.0
    sst_mu: float = 0.0
    sst_sd: float = 1.0
    wind_mu: list = field(default_factory=list)
    wind_sd: list = field(default_factory=list)


def doy_climatology(logc: np.ndarray, doy: np.ndarray, train_idx: np.ndarray,
                    smooth: int, mode: str = "seasonal") -> np.ndarray:
    """Reference ("normal") log10 chl, shape (366, H, W), from training days only.

    mode="seasonal": a separate map per day of year, circularly smoothed over
        `smooth` days. Needs several years: with ~1 year it is just a smoothed
        copy of the training data, so training anomalies are tiny while
        held-out anomalies are large, and the network learns nothing useful.
    mode="mean": one per-pixel average map, repeated for every day. Keeps the
        spatial pattern (high nearshore, low offshore); the season still reaches
        the network through the sin/cos day-of-year input channels.
    Gaps are filled from the nearest pixel, then with the global mean."""
    H, W = logc.shape[1:]
    if mode == "mean":
        with warnings.catch_warnings():          # land pixels: all-NaN mean
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(logc[train_idx], axis=0)
        bad = ~np.isfinite(m)
        if bad.all():
            m[:] = 0.0
        elif bad.any():
            _, (ii, jj) = ndimage.distance_transform_edt(bad, return_indices=True)
            m = m[ii, jj]
        return np.broadcast_to(m, (366, H, W)).astype(np.float32).copy()
    s = np.zeros((366, H, W)); n = np.zeros((366, H, W))
    for t in train_idx:
        ok = np.isfinite(logc[t])
        s[doy[t] - 1][ok] += logc[t][ok]
        n[doy[t] - 1][ok] += 1
    k = np.ones(smooth)
    s = ndimage.convolve1d(s, k, axis=0, mode="wrap")
    n = ndimage.convolve1d(n, k, axis=0, mode="wrap")
    clim = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    gm = np.nanmean(logc[train_idx])
    for d in range(366):
        f = clim[d]
        bad = ~np.isfinite(f)
        if bad.all():
            clim[d] = gm
        elif bad.any():
            _, (ii, jj) = ndimage.distance_transform_edt(bad, return_indices=True)
            clim[d] = f[ii, jj]
    return clim.astype(np.float32)


class Cube:
    """Holds the preprocessed, normalized arrays for one dataset."""

    def __init__(self, raw, prep: Prep | None, train_idx=None, clim=None,
                 sea=None, clim_mode="auto"):
        self.time = raw["time"]; self.lat = raw["lat"]; self.lon = raw["lon"]
        T = len(self.time)
        self.doy = np.asarray(self.time.dayofyear)
        logc = np.log10(np.clip(raw["chl"], LOG_FLOOR, LOG_CEIL))
        logc[~np.isfinite(raw["chl"]) | (raw["chl"] <= 0)] = np.nan
        self.obs = np.isfinite(logc)

        # sea mask: pixels ever observed in chl. Never-observed pixels (land,
        # permanent flags) are excluded from inputs, loss and output.
        self.sea = sea if sea is not None else (self.obs.mean(0) > 0.0)

        if prep is None:   # fit on training indices
            prep = Prep()
            tr = np.zeros(T, bool); tr[train_idx] = True
            v = logc[tr][np.isfinite(logc[tr])]
            prep.chl_mu, prep.chl_sd = float(v.mean()), float(v.std() + 1e-6)
            s = raw["sst"][tr]; s = s[np.isfinite(s)]
            prep.sst_mu, prep.sst_sd = float(s.mean()), float(s.std() + 1e-6)
            prep.wind_mu, prep.wind_sd = [], []
            for c in range(raw["wind"].shape[1]):
                w = raw["wind"][tr, c]; w = w[np.isfinite(w)]
                prep.wind_mu.append(float(w.mean()))
                prep.wind_sd.append(float(w.std() + 1e-6))
            if clim_mode == "auto":   # seasonal only with >= 3 years of training data
                span = (self.time[train_idx[-1]] - self.time[train_idx[0]]).days
                clim_mode = "seasonal" if span >= 3 * 365 else "mean"
            prep.clim_mode = clim_mode
            clim = doy_climatology(logc, self.doy, train_idx, prep.clim_smooth_days,
                                   clim_mode)
        self.prep, self.clim = prep, clim

        self.logc = logc
        clim_t = clim[self.doy - 1]                              # (T,H,W)
        self.clim_t = ((clim_t - prep.chl_mu) / prep.chl_sd).astype(np.float32)
        anom = (logc - clim_t) / prep.chl_sd
        self.anom = np.where(self.obs, anom, 0.0).astype(np.float32)

        sst = fill_dynamic(raw["sst"], self.sea)
        self.sst = ((sst - prep.sst_mu) / prep.sst_sd).astype(np.float32)
        w = np.stack([fill_dynamic(raw["wind"][:, c], self.sea)
                      for c in range(raw["wind"].shape[1])], 1)
        mu = np.array(prep.wind_mu, np.float32)[None, :, None, None]
        sd = np.array(prep.wind_sd, np.float32)[None, :, None, None]
        self.wind = ((w - mu) / sd).astype(np.float32)
        self.n_wind = w.shape[1]
