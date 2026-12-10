"""Configuration: defaults, JSON config files, command-line overrides.

Settings
    data.files         NetCDF stacks to read
    data.chl/sst       variable names for chlorophyll (raw mg m-3) and SST
    data.u/v/wspd      wind components and/or wind speed
    data.bbox          optional crop [lon0, lon1, lat0, lat1]
    split.*            validation/test periods as years or date ranges
    inputs.chl_days    [first, last] day offsets from the filled day t; must include 0
    inputs.sst_days    [first, last] day offsets for SST
    inputs.wind_days   [first, last] day offsets for wind
    inputs.clim        reference map: auto, seasonal or mean
    model.name/params  model file in chlgap/models/ (or a .py path) and its settings
    training.*         epochs, batch size, learning rate, early stopping, seed
    output.*           checkpoint and filled NetCDF paths

Positive day offsets use later days: the model can then fill past records
but cannot run in real time.
"""
from __future__ import annotations

import copy
import json

DEFAULTS = {
    "data": {
        "files": [],
        "chl": "chlor_a",
        "sst": "sst",
        "u": None, "v": None,
        "wspd": None,
        "bbox": None,
    },
    "split": {
        "val_years": [], "test_years": [],
        "val_dates": [],
        "test_dates": [],
    },
    "inputs": {
        "chl_days": [-2, 2],
        "sst_days": [-5, 0],
        "wind_days": [-5, 0],
        "clim": "auto",
    },
    "model": {
        "name": "unet",
        "params": {},
    },
    "training": {
        "epochs": 60, "batch": 8, "lr": 2e-3, "weight_decay": 1e-4,
        "patience": 10, "vis_weight": 0.1, "patch": None,
        "workers": 0, "seed": 0,
    },
    "output": {
        "checkpoint": "model/checkpoints/monterey_bay_chl_gapfill_unet.pt",
        "filled": "data/output/monterey_bay_chl_gapfilled.nc",
    },
}


def _merge(base: dict, new: dict, path=""):
    """Lay `new` over `base`; unknown keys are an error."""
    for k, v in new.items():
        if k not in base:
            raise KeyError(f"unknown config key '{path}{k}'")
        if isinstance(base[k], dict) and isinstance(v, dict) and k != "params":
            _merge(base[k], v, f"{path}{k}.")
        else:
            base[k] = v


def _parse_value(text: str):
    """Read an override value as JSON, falling back to a plain string."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def day_ranges(inputs: dict) -> dict:
    """{'chl': (first, last), 'sst': (...), 'wind': (...)} as day offsets from t.

    Also reads the old keys (window, forcing_window, future) so old configs and
    checkpoints keep working: window=7, future=0 -> chl (-6, 0)."""
    if "chl_days" in inputs:
        r = {k: tuple(int(d) for d in inputs[f"{k}_days"]) for k in ("chl", "sst", "wind")}
    else:
        fut = int(inputs.get("future", 0))
        cw, fw = int(inputs.get("window", 7)), int(inputs.get("forcing_window", 10))
        r = {"chl": (1 - cw, fut), "sst": (1 - fw, fut), "wind": (1 - fw, fut)}
    for k, (a, b) in r.items():
        if a > b:
            raise ValueError(f"inputs.{k}_days: first day {a} is after last day {b}")
    if not r["chl"][0] <= 0 <= r["chl"][1]:
        raise ValueError("inputs.chl_days must include 0, the day being filled")
    return r


def _upgrade_inputs(new: dict):
    """Translate old 'window/forcing_window/future' keys in a JSON config."""
    inp = new.get("inputs", {})
    if any(k in inp for k in ("window", "forcing_window", "future")):
        r = day_ranges(inp)
        for k in ("window", "forcing_window", "future"):
            inp.pop(k, None)
        for k, v in r.items():
            inp[f"{k}_days"] = list(v)
        print(f"note: old window settings converted to {r}")


def load_config(path: str | None = None, overrides: list[str] | None = None) -> dict:
    """DEFAULTS <- JSON file <- 'section.key=value' overrides."""
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            new = json.load(f)
        _upgrade_inputs(new)
        _merge(cfg, new)
    keys = [o.split("=", 1)[0] for o in overrides or []]
    if "model.name" in keys and not any(k.startswith("model.params") for k in keys):
        cfg["model"]["params"] = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like section.key=value, got '{item}'")
        key, value = item.split("=", 1)
        *parents, last = key.split(".")
        d = cfg
        for p in parents:
            if p not in d:
                raise KeyError(f"unknown config section '{p}' in '{key}'")
            d = d[p]
        if last not in d and parents[-1:] != ["params"]:
            raise KeyError(f"unknown config key '{key}'")
        d[last] = _parse_value(value)
    day_ranges(cfg["inputs"])
    return cfg
