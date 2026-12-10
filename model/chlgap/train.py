"""Training loop: split by time, fit preprocessing, train, select, evaluate."""
from __future__ import annotations

import json
import math
import os
import time as _time
from dataclasses import asdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import day_ranges
from .data import load_stack
from .dataset import GapDataset
from .evaluate import evaluate
from .losses import nll_loss
from .models import build_model
from .preprocess import Cube
from .utils import pick_device


def split_indices(time: pd.DatetimeIndex, val_years, test_years,
                  val_dates=None, test_dates=None):
    yr = np.asarray(time.year)
    val = np.isin(yr, val_years); test = np.isin(yr, test_years)
    for rng, m in ((val_dates, val), (test_dates, test)):
        for a, b in (rng or []):
            m |= np.asarray((time >= pd.Timestamp(a)) & (time <= pd.Timestamp(b)))
    if (val & test).any():
        raise ValueError("validation and test periods overlap")
    train = ~(val | test)
    if not train.any():
        raise ValueError("no training days left after val/test split")
    return np.where(train)[0], np.where(val)[0], np.where(test)[0]


def run_epoch(model, loader, opt, sched, dev, vis_weight):
    """One pass. Returns (mean NLL per sample, MSE of mu on hidden pixels)."""
    train = opt is not None
    model.train(train)
    tot, n, se, nh = 0.0, 0, 0.0, 0.0
    for x, y, mh, mv, _ in loader:
        x, y, mh, mv = x.to(dev), y.to(dev), mh.to(dev), mv.to(dev)
        with torch.set_grad_enabled(train):
            mu, ls = model(x)
            loss = nll_loss(mu, ls, y, mh + vis_weight * mv)
            if train:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
        tot += loss.item() * x.shape[0]; n += x.shape[0]
        se += float((((mu.detach() - y) ** 2) * mh).sum()); nh += float(mh.sum())
    return tot / max(n, 1), se / max(nh, 1.0)


def train(cfg: dict):
    """Train, keep the best epoch, score on held-out periods, save checkpoint and metrics."""
    D, S, I, T, O = (cfg[k] for k in ("data", "split", "inputs", "training", "output"))
    torch.manual_seed(T["seed"]); np.random.seed(T["seed"])

    raw = load_stack(D["files"], D["chl"], D["sst"], D["u"], D["v"], D["wspd"], D["bbox"])
    tr, va, te = split_indices(raw["time"], S["val_years"], S["test_years"],
                               S["val_dates"], S["test_dates"])
    cube = Cube(raw, None, train_idx=tr, clim_mode=I["clim"])
    nT, H, W = cube.anom.shape
    print(f"grid {H}x{W}, {nT} days ({raw['time'][0].date()}..{raw['time'][-1].date()}); "
          f"sea pixels {cube.sea.sum()}, mean chl coverage "
          f"{cube.obs[:, cube.sea].mean():.1%}; train/val/test days {len(tr)}/{len(va)}/{len(te)}; "
          f"climatology: {cube.prep.clim_mode}")

    days = day_ranges(I)
    kw = dict(days=days)
    print(f"input days relative to t: chl {days['chl']}, sst {days['sst']}, wind {days['wind']}")
    ahead = max(0, max(b for _, b in days.values()))
    tr_s = tr
    if ahead:
        held = np.zeros(nT, bool); held[va] = True; held[te] = True
        tr_s = np.array([t for t in tr if not held[t + 1:t + 1 + ahead].any()])
        if len(tr_s) < len(tr):
            print(f"dropped {len(tr) - len(tr_s)} training days next to held-out periods")
    dtr = GapDataset(cube, tr_s, train=True, patch=T["patch"], seed=T["seed"], **kw)
    dva = GapDataset(cube, va, train=True, seed=T["seed"] + 1, **kw) if len(va) else None
    cin = GapDataset.n_channels(days, cube.n_wind)

    dev = pick_device()
    model = build_model(cfg["model"], cin).to(dev)
    print(f"model '{cfg['model']['name']}': {cin} input channels, "
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M params, device {dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=T["lr"], total_steps=T["epochs"] * math.ceil(len(dtr) / T["batch"]),
        pct_start=0.1)
    warmup_epochs = math.ceil(0.1 * T["epochs"])
    ltr = DataLoader(dtr, batch_size=T["batch"], shuffle=True, num_workers=T["workers"])
    lva = DataLoader(dva, batch_size=T["batch"], num_workers=T["workers"]) if dva else None

    ckpt = O["checkpoint"]
    os.makedirs(os.path.dirname(os.path.abspath(ckpt)), exist_ok=True)
    meta = {"config": cfg, "prep": asdict(cube.prep), "cin": cin, "n_wind": cube.n_wind}
    best, bad, sd = float("inf"), 0, cube.prep.chl_sd
    for ep in range(1, T["epochs"] + 1):
        t0 = _time.time()
        l_tr, mse_tr = run_epoch(model, ltr, opt, sched, dev, T["vis_weight"])
        if lva:
            dva.rng = np.random.default_rng(99)
            l_va, mse_va = run_epoch(model, lva, None, None, dev, T["vis_weight"])
        else:
            l_va, mse_va = l_tr, mse_tr
        print(f"ep {ep:3d}  NLL train {l_tr:+.3f} val {l_va:+.3f}  |  hidden-pixel RMSE "
              f"log10 train {math.sqrt(mse_tr)*sd:.3f} val {math.sqrt(mse_va)*sd:.3f}  "
              f"({_time.time()-t0:.0f}s)")
        if mse_va < best - 1e-6:
            best, bad = mse_va, 0
            meta["has_sigma"] = bool(model.has_sigma)
            torch.save({"state": model.state_dict(), "meta": meta,
                        "clim": cube.clim, "sea": cube.sea}, ckpt)
        else:
            bad += 1
            if bad >= T["patience"] and ep > warmup_epochs:
                print("early stop"); break

    model.load_state_dict(torch.load(ckpt, map_location=dev, weights_only=False)["state"])
    results = {}
    for name, idx in (("val", va), ("test", te)):
        if len(idx):
            results[name] = evaluate(model, cube, GapDataset(cube, idx, train=True, seed=7, **kw),
                                     dev, name)
    results["config"] = cfg
    with open(ckpt + ".metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {ckpt} (+ .metrics.json)")
    return results
