"""Held-out skill on hidden pixels vs. climatology and persistence baselines."""
from __future__ import annotations

import numpy as np
import torch

from .dataset import GapDataset
from .preprocess import Cube


@torch.no_grad()
def evaluate(model, cube: Cube, ds: GapDataset, dev, tag=""):
    """Skill on artificially hidden pixels, log10(chl) space, vs. baselines.
    Uses a fixed RNG so model and baselines see identical hidden pixels."""
    model.eval()
    ds.rng = np.random.default_rng(1234)
    sd = cube.prep.chl_sd
    two_sided = ds.days["chl"][1] > 0
    errs = {"model": [], "clim": [], "persist": []}; truth = []; z = []
    if two_sided:
        errs["interp"] = []
    last_valid = _persistence_field(cube)
    prev_v, prev_age = _carry(cube, reverse=False)
    next_v, next_age = _carry(cube, reverse=True)
    for i in range(len(ds)):
        x, y, mh, _, t = ds[i]
        m = mh[0].numpy() > 0
        if not m.any():
            continue
        mu, ls = model(x[None].to(dev))
        mu = mu[0, 0].cpu().numpy(); s = ls[0, 0].exp().cpu().numpy()
        yt = y[0].numpy()
        truth.append(yt[m] * sd)
        errs["model"].append((mu[m] - yt[m]) * sd)
        errs["clim"].append((0.0 - yt[m]) * sd)
        pv = last_valid[t - 1]
        ok = np.isfinite(pv[m])
        pe = np.full(m.sum(), np.nan, np.float32)
        pe[ok] = (pv[m][ok] - yt[m][ok]) * sd
        errs["persist"].append(pe)
        if two_sided:
            T = len(cube.time)
            a = prev_v[t - 1][m] if t > 0 else np.full(m.sum(), np.nan)
            b = next_v[t + 1][m] if t + 1 < T else np.full(m.sum(), np.nan)
            da = (prev_age[t - 1][m] + 1.0) if t > 0 else np.full(m.sum(), np.nan)
            db = (next_age[t + 1][m] + 1.0) if t + 1 < T else np.full(m.sum(), np.nan)
            both = np.isfinite(a) & np.isfinite(b)
            iv = np.where(np.isfinite(a), a, b)
            iv[both] = (a[both] * db[both] + b[both] * da[both]) / (da[both] + db[both])
            errs["interp"].append((iv - yt[m]) * sd)
        z.append((mu[m] - yt[m]) / s[m])
    if not truth:
        print(f"[{tag}] no evaluable pixels"); return {}
    tr = np.concatenate(truth)
    res = {}
    for k, e in errs.items():
        e = np.concatenate(e); ok = np.isfinite(e)
        rmse = float(np.sqrt(np.mean(e[ok] ** 2)))
        res[k] = {"rmse_log10": rmse, "bias_log10": float(np.mean(e[ok])),
                  "r2_anom": float(1 - np.mean(e[ok] ** 2) / np.var(tr[ok])),
                  "n": int(ok.sum())}
    z = np.concatenate(z)
    res["model"]["z_std"] = float(np.std(z))
    res["model"]["cover_68"] = float(np.mean(np.abs(z) < 1))
    print(f"[{tag}] hidden-pixel skill, log10(chl) space; anomaly R^2 vs clim")
    for k, r in res.items():
        print(f"   {k:8s} RMSE={r['rmse_log10']:.3f}  bias={r['bias_log10']:+.3f}  "
              f"R2={r['r2_anom']:+.3f}  n={r['n']}"
              + (f"  z_std={r['z_std']:.2f} 68%cov={r['cover_68']:.2f}" if k == "model" else ""))
    return res


def _carry(cube: Cube, reverse=False, max_age=10):
    """Last (or, reverse=True, next) valid normalized anomaly at each pixel and
    its age in days, carried at most max_age days; NaN beyond that."""
    T = len(cube.time)
    val = np.full(cube.anom.shape, np.nan, np.float32)
    age = np.full(cube.anom.shape, np.nan, np.float32)
    cur = np.full(cube.anom.shape[1:], np.nan, np.float32)
    a = np.full(cube.anom.shape[1:], 999.0, np.float32)
    for t in (range(T - 1, -1, -1) if reverse else range(T)):
        o = cube.obs[t]
        cur[o] = cube.anom[t][o]; a[o] = 0; a[~o] += 1
        ok = a <= max_age
        val[t] = np.where(ok, cur, np.nan); age[t] = np.where(ok, a, np.nan)
    return val, age


def _persistence_field(cube: Cube):
    """Last valid normalized anomaly at each pixel, carried forward (<=10 d)."""
    T = len(cube.time)
    out = np.full(cube.anom.shape, np.nan, np.float32)
    cur = np.full(cube.anom.shape[1:], np.nan, np.float32)
    age = np.full(cube.anom.shape[1:], 999)
    for t in range(T):
        o = cube.obs[t]
        cur[o] = cube.anom[t][o]; age[o] = 0; age[~o] += 1
        f = cur.copy(); f[age > 10] = np.nan
        out[t] = f
    return out
