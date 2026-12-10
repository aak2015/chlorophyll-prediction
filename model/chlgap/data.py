"""Reading NetCDF stacks and aligning them on one grid and one daily calendar."""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
import xarray as xr
from scipy import ndimage


def _std_coords(ds: xr.Dataset) -> xr.Dataset:
    ren = {}
    for c in ds.coords:
        lc = c.lower()
        if lc in ("latitude", "lat", "y", "nav_lat") and c != "lat":
            ren[c] = "lat"
        elif lc in ("longitude", "lon", "x", "nav_lon") and c != "lon":
            ren[c] = "lon"
        elif lc in ("time", "t", "date", "valid_time") and c != "time":
            ren[c] = "time"
    ds = ds.rename(ren)
    # stacks that store time as a variable along another dimension
    # (e.g. time(day)): promote it to the time dimension
    if "time" in ds.data_vars or ("time" in ds.coords and "time" not in ds.dims):
        tv = ds["time"]
        if tv.ndim != 1:
            raise ValueError("'time' must be 1-D")
        ds = ds.set_coords("time")
        if tv.dims[0] != "time":
            ds = ds.swap_dims({tv.dims[0]: "time"})
            ds = ds.drop_vars([d for d in [tv.dims[0]] if d in ds.coords])
        ds = ds.isel(time=np.where(~pd.isnull(ds["time"].values))[0])
    for dim in ("lat", "lon"):
        if dim in ds.dims and dim not in ds.coords:
            raise ValueError(f"dimension '{dim}' has no coordinate values; "
                             "the file needs lat/lon coordinates to align grids")
    if "lon" in ds.coords and float(ds.lon.max()) > 180:
        ds = ds.assign_coords(lon=(((ds.lon + 180) % 360) - 180))
    for c in ("lat", "lon", "time"):           # sort 1-D axes (swath lat/lon are 2-D)
        if c in ds.coords and ds[c].ndim == 1 and c in ds.dims:
            ds = ds.sortby(c)
    return ds


def load_stack(paths, chl, sst, u=None, v=None, wspd=None, bbox=None):
    """Return dict of numpy arrays (T, H, W) on the chl grid, daily time axis."""
    dss = [_std_coords(xr.open_dataset(p)) for p in paths]

    def find(name):
        # a variable may be split across several files (e.g. one per year);
        # concatenate every piece along time
        parts = [d[name] for d in dss if name in d.data_vars]
        if not parts:
            raise KeyError(f"variable '{name}' not found in {paths}")
        if len(parts) == 1:
            return parts[0]
        days = [set(pd.to_datetime(p.time.values).normalize()) for p in parts]
        overlap = sum(len(days[i] & days[j]) for i in range(len(days))
                      for j in range(i + 1, len(days)))
        if overlap:
            print(f"WARNING: '{name}' appears in {len(parts)} files with {overlap} "
                  "overlapping days; they will be AVERAGED. If these are different "
                  "products, pass only one file with --nc.", file=sys.stderr)
        return xr.concat(parts, dim="time").sortby("time")

    c = find(chl).squeeze(drop=True)
    if bbox:
        lon0, lon1, lat0, lat1 = bbox
        c = c.sel(lon=slice(lon0, lon1), lat=slice(lat0, lat1))
    # daily, regular time axis; missing days become all-NaN frames
    c["time"] = pd.to_datetime(c.time.values).normalize()
    c = c.groupby("time").mean()
    days = pd.date_range(c.time.values[0], c.time.values[-1], freq="D")
    c = c.reindex(time=days)

    def to_chl_grid(da):
        name = da.name
        da = da.squeeze(drop=True)
        da["time"] = pd.to_datetime(da.time.values).normalize()
        da = da.groupby("time").mean()   # e.g. hourly/6-hourly wind -> daily mean
        da = da.interp(lat=c.lat, lon=c.lon, method="linear")
        da = da.reindex(time=days)
        have = np.isfinite(da.values).any(axis=(1, 2))
        if have.mean() < 0.9:
            first, last = days[have][[0, -1]] if have.any() else (None, None)
            print(f"WARNING: '{name}' is missing on {int((~have).sum())} of {len(days)} "
                  f"chlorophyll days (it has data {first.date() if first is not None else '-'}"
                  f"..{last.date() if last is not None else '-'}); missing days are filled by "
                  "interpolation in time, held constant before/after its first/last day.",
                  file=sys.stderr)
        return da

    out = {"time": days, "lat": c.lat.values, "lon": c.lon.values,
           "chl": c.values.astype(np.float32)}
    s = to_chl_grid(find(sst)).values.astype(np.float32)
    if np.nanmedian(s) > 200:      # Kelvin -> Celsius
        s = s - 273.15
    out["sst"] = s
    winds = []
    if u and v:
        winds += [to_chl_grid(find(u)).values, to_chl_grid(find(v)).values]
    if wspd:
        winds += [to_chl_grid(find(wspd)).values]
    if not winds:
        raise ValueError("give --u and --v, or --wspd")
    out["wind"] = np.stack(winds, axis=1).astype(np.float32)   # (T, Cw, H, W)
    return out


def fill_dynamic(x: np.ndarray, sea: np.ndarray) -> np.ndarray:
    """Gap-fill a forcing field (T,H,W): linear in time, then nearest in
    space, then field mean. For SST/wind only; never used on chl."""
    T = x.shape[0]
    y = x.copy()
    flat = y.reshape(T, -1)
    idx = np.arange(T)
    for j in range(flat.shape[1]):
        col = flat[:, j]
        ok = np.isfinite(col)
        if ok.sum() >= 2 and not ok.all():
            col[~ok] = np.interp(idx[~ok], idx[ok], col[ok])
    y = flat.reshape(x.shape)
    for t in range(T):
        f = y[t]
        bad = ~np.isfinite(f)
        if bad.all():
            continue
        if bad.any():
            _, (ii, jj) = ndimage.distance_transform_edt(bad, return_indices=True)
            y[t] = f[ii, jj]
    y[~np.isfinite(y)] = np.nanmean(y) if np.isfinite(y).any() else 0.0
    return y
