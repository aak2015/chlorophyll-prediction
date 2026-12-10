#!/usr/bin/env python3
"""Stack daily CCMP V3.1 wind files onto the chlorophyll grid and dates.

Run from the project root:
  python ccmpdatastacker.py \
      --raw "data/raw/ccmp/CCMP_Wind_Analysis_*_V03.1_L4.nc" \
      --grid data/datastacks/stacked_chlorophyll.nc \
      --out data/datastacks/stacked_wind_ccmp.nc

Output has the same layout as the other stacks (dims day, lat, lon; time(day)):
  wind_u, wind_v   daily mean of the 6-hourly components (m/s)
  wind_speed       daily mean of the 6-hourly speed `ws` (m/s)
  n_obs            daily sum of `nobs` (satellite observations behind the analysis)
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr

p = argparse.ArgumentParser()
p.add_argument("--raw", required=True, help='quoted pattern of CCMP files')
p.add_argument("--grid", required=True, help="chlorophyll stack: target lat/lon and dates")
p.add_argument("--out", required=True)
a = p.parse_args()

# 1. target grid and dates from the chlorophyll stack
g = xr.open_dataset(a.grid)
lat, lon = g["lat"].values, g["lon"].values
dates = pd.to_datetime(g["time"].values).normalize()
days = pd.date_range(dates.min(), dates.max(), freq="D")
lon360 = lon % 360                                     # CCMP normally uses 0..360

# 2. CCMP files by the date in their names, limited to those days
files = {}
for f in glob.glob(a.raw):
    m = re.search(r"_(\d{8})_", os.path.basename(f))
    if m:
        files[pd.Timestamp(m.group(1))] = f
missing = [d for d in days if d not in files]
print(f"chl dates {days[0].date()}..{days[-1].date()} ({len(days)} days); "
      f"CCMP files found for {len(days) - len(missing)}, missing {len(missing)}")
if missing:
    print("  missing:", ", ".join(str(d.date()) for d in missing[:10]),
          "..." if len(missing) > 10 else "")

# 3. each day: crop, average the 6-hourly steps, interpolate to the chl grid
out = {k: np.full((len(days), len(lat), len(lon)), np.nan, np.float32)
       for k in ("wind_u", "wind_v", "wind_speed", "n_obs")}
for i, day in enumerate(days):
    if day not in files:
        continue
    ds = xr.open_dataset(files[day]).rename({"latitude": "lat", "longitude": "lon"})
    ds = ds.sortby("lat")
    tlon = lon360 if float(ds.lon.max()) > 180 else lon   # 0..360 (CCMP) or -180..180
    ds = ds.sel(lat=slice(lat.min() - 0.5, lat.max() + 0.5),
                lon=slice(tlon.min() - 0.5, tlon.max() + 0.5))
    if ds.sizes["lat"] < 2 or ds.sizes["lon"] < 2:
        raise SystemExit(f"{files[day]} does not cover the chlorophyll area")
    daily = {"wind_u": ds["uwnd"].mean("time"), "wind_v": ds["vwnd"].mean("time"),
             "wind_speed": ds["ws"].mean("time"), "n_obs": ds["nobs"].sum("time")}
    for k, da in daily.items():
        lin = da.interp(lat=lat, lon=tlon, method="linear")
        near = da.interp(lat=lat, lon=tlon, method="nearest")   # fills edge/coast holes
        out[k][i] = lin.fillna(near).values
    if (i + 1) % 50 == 0 or i + 1 == len(days):
        print(f"  {i + 1}/{len(days)} days")

# 4. write in the same layout as the other stacks
units = {"wind_u": "m s-1", "wind_v": "m s-1", "wind_speed": "m s-1", "n_obs": "count"}
stack = xr.Dataset(
    {k: (("day", "lat", "lon"), v, {"units": units[k]}) for k, v in out.items()},
    coords={"lat": lat, "lon": lon})
stack["time"] = ("day", days.values)
stack.attrs = {"source": "CCMP V3.1 L4, daily means of 6-hourly fields, "
                         "bilinear to chlorophyll grid", "days": "UTC"}
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
stack.to_netcdf(a.out, encoding={k: {"zlib": True} for k in out})
ws = out["wind_speed"]
print(f"wrote {a.out}: {len(days)} days x {len(lat)} x {len(lon)}; "
      f"mean speed {np.nanmean(ws):.2f} m/s, empty days {int(np.isnan(ws).all(axis=(1, 2)).sum())}")