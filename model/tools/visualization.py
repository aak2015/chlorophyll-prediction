import os

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

OUT_DIR = "data/output/figures"

# name -> (file, variable, output folder)
PRODUCTS = {
    "before": ("data/datastacks/stacked_chlorophyll.nc", "chlor_a", "pre-gapfill"),
    "after": ("data/output/monterey_bay_chl_gapfilled_ccmp_twosided.nc", "chl_filled", "post-gapfill"),
}


def open_stack(path):
    ds = xr.open_dataset(path)
    # In the stacked files the dimension is called "day" and "time" is a
    # separate variable on it. The model output already uses "time".
    if "day" in ds.dims:
        ds = ds.swap_dims({"day": "time"})
    return ds


def day_index(ds, day):
    """Position of a given date in this stack, or None if the date is absent."""
    dates = ds["time"].values.astype("datetime64[D]")
    hits = np.flatnonzero(dates == day)
    return int(hits[0]) if hits.size else None


stacks = {name: open_stack(spec[0]) for name, spec in PRODUCTS.items()}

# ---- one color scale for every image ----
# Same 5-95% rule as before, but over all days of the satellite data, so a
# value has the same color before and after, and on every day.
chl = stacks["before"]["chlor_a"].values
finite = chl[np.isfinite(chl) & (chl > 0)]
vmin, vmax = np.nanpercentile(finite, [5, 95])
norm = colors.LogNorm(vmin=max(vmin, 1e-3), vmax=vmax)

lon = stacks["after"]["lon"].values
lat = stacks["after"]["lat"].values
extent = [lon.min(), lon.max(), lat.min(), lat.max()]
for spec in PRODUCTS.values():
    os.makedirs(os.path.join(OUT_DIR, spec[2]), exist_ok=True)

# ---- draw: one image per day for before and after ----
days = stacks["after"]["time"].values.astype("datetime64[D]")
for day in days:
    for name, (fname, var, folder) in PRODUCTS.items():
        ds = stacks[name]
        # fixed 6 x 6 in at 150 dpi = 900 x 900 px: every frame identical in size
        # (and even-sized, which video encoders require)
        fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": ccrs.PlateCarree()},
                               constrained_layout=True)
        ax.set_extent(extent, crs=ccrs.PlateCarree())
        ax.set_title(f"Chlorophyll  {day}  ({name} gap fill)")

        k = day_index(ds, day)
        if k is None:
            ax.text(0.5, 0.5, "no data this day", ha="center", va="center", transform=ax.transAxes)
            field = np.full((lat.size, lon.size), np.nan)      # empty map, same layout
        else:
            field = ds[var].isel(time=k)
            field = field.where(field > 0)
        graph = ax.pcolormesh(lon, lat, field, transform=ccrs.PlateCarree(),
                              cmap="viridis", shading="nearest", norm=norm)
        # colorbar on every frame, so the map never shifts between frames
        fig.colorbar(graph, ax=ax, label="chlor_a [mg m$^{-3}$]", shrink=0.8)

        # 10 m land: the default 110 m outline is so coarse that it would cover
        # real ocean pixels around Monterey Bay.
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="lightgray", zorder=2)
        ax.add_feature(cfeature.COASTLINE.with_scale("10m"), linewidth=0.5, zorder=3)

        plt.savefig(os.path.join(OUT_DIR, folder, f"{day}.{name}.png"), dpi=150)
        plt.close(fig)
    print("done", day)