"""Chlorophyll distribution of the gap-filled output: observed vs. filled pixels.

Run from the project root:
    python model/tools/plot_chl_distribution.py [path/to/output.nc]
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

path = sys.argv[1] if len(sys.argv) > 1 else "data/output/monterey_bay_chl_gapfilled.nc"
d = xr.open_dataset(path)
chl, flag = d["chl_filled"].values, d["fill_flag"].values
groups = {"observed (satellite)": chl[flag == 1], "filled (model)": chl[flag == 2]}

lo, hi = np.nanpercentile(chl[flag > 0], [0.5, 99.5])
bins = np.logspace(np.log10(lo), np.log10(hi), 60)

fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
for (name, v), style in zip(groups.items(), ("-", "--")):
    ax.hist(v, bins=bins, density=True, histtype="step", color="black", linestyle=style,
            linewidth=1.5, label=f"{name}, n = {v.size:,}")
    p5, p50, p95 = np.nanpercentile(v, [5, 50, 95])
    print(f"{name:22s} n={v.size:9,d}  median {p50:.2f}  5-95% {p5:.2f}-{p95:.2f} mg m-3")
ax.set_xscale("log")
ax.set_xlabel("chlorophyll-a (mg m$^{-3}$, log scale)")
ax.set_ylabel("density")
ax.set_title(f"Chlorophyll distribution, {str(d.time.values[0])[:10]} to {str(d.time.values[-1])[:10]}")
ax.legend(frameon=False)

out = os.path.join(os.path.dirname(path) or ".", "chl_distribution.png")
fig.savefig(out, dpi=150)
print("saved", out)
