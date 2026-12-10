"""Fill the gaps with a trained checkpoint and write a NetCDF file."""
from __future__ import annotations

import os
import sys

import numpy as np
import torch
import xarray as xr

from .config import day_ranges
from .data import load_stack
from .dataset import GapDataset
from .models import build_model
from .preprocess import Cube, Prep
from .utils import pick_device


@torch.no_grad()
def predict(ckpt_path: str, files: list[str] | None = None, out_path: str | None = None):
    """Everything (variables, windows, model) comes from the checkpoint;
    `files` and `out_path` default to the ones in the training config."""
    dev = pick_device()
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    meta = ck["meta"]
    if "config" not in meta:
        sys.exit("this checkpoint was made by the old single-file script; retrain with run.py")
    cfg = meta["config"]; D, I = cfg["data"], cfg["inputs"]
    files = files or D["files"]
    out_path = out_path or cfg["output"]["filled"]

    raw = load_stack(files, D["chl"], D["sst"], D["u"], D["v"], D["wspd"], D["bbox"])
    prep = Prep(**meta["prep"])
    cube = Cube(raw, prep, clim=ck["clim"], sea=ck["sea"])
    if cube.anom.shape[1:] != ck["sea"].shape:
        sys.exit("grid differs from training grid; retrain or regrid")

    model = build_model(cfg["model"], meta["cin"]).to(dev)
    model.load_state_dict(ck["state"]); model.eval()
    has_sigma = meta.get("has_sigma", True)

    days = day_ranges(I)
    ds = GapDataset(cube, np.arange(len(cube.time)), days=days, train=False)
    T, H, W = cube.anom.shape
    mu_log = np.full((T, H, W), np.nan, np.float32)
    sig_log = np.full((T, H, W), np.nan, np.float32)
    for i in range(len(ds)):
        x, *_, t = ds[i]
        mu, ls = model(x[None].to(dev))
        clim_log = cube.clim_t[t] * prep.chl_sd + prep.chl_mu
        mu_log[t] = clim_log + mu[0, 0].cpu().numpy() * prep.chl_sd
        if has_sigma:
            sig_log[t] = ls[0, 0].exp().cpu().numpy() * prep.chl_sd
    mu_log[:, ~cube.sea] = np.nan; sig_log[:, ~cube.sea] = np.nan

    obs = cube.obs
    filled_log = np.where(obs, cube.logc, mu_log)
    flag = np.where(obs, 1, np.where(np.isfinite(mu_log), 2, 0)).astype(np.int8)
    dims = ("time", "lat", "lon")
    out = xr.Dataset(
        {"chl_filled": (dims, 10 ** filled_log, {"units": "mg m-3",
            "long_name": "chlorophyll-a: observed where available, model elsewhere"}),
         "chl_model": (dims, 10 ** mu_log, {"units": "mg m-3",
            "long_name": "model reconstruction (median in linear space)"}),
         "log10_chl_sigma": (dims, sig_log, {"long_name": "1-sigma uncertainty of log10(chl)"
            + ("" if has_sigma else " (not estimated by this model: all NaN)")}),
         "fill_flag": (dims, flag, {"flag_values": "0 1 2",
            "flag_meanings": "no_value observed reconstructed"})},
        coords={"time": cube.time, "lat": cube.lat, "lon": cube.lon},
        attrs={"source": "chlgap", "model": cfg["model"]["name"],
               "checkpoint": os.path.basename(ckpt_path),
               "input_days": f"chl {days['chl']}, sst {days['sst']}, wind {days['wind']} "
                             "(offsets from the filled day)",
               "edge_days_note": f"first {max(0, -min(a for a, _ in days.values()))} and last "
                                 f"{max(0, max(b for _, b in days.values()))} days lack a full "
                                 "input window and are not reconstructed"})
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out.to_netcdf(out_path, encoding={v: {"zlib": True, "complevel": 4} for v in out.data_vars})
    print(f"wrote {out_path}: {int((flag == 2).sum())} pixel-days filled, "
          f"{int((flag == 1).sum())} observed kept")
