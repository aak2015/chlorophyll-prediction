"""Model registry: pick a network by name (a file in this folder) or by path.

Config:  "model": {"name": "unet",       "params": {...}}   -> chlgap/models/unet.py
         "model": {"name": "unet_basic", "params": {...}}   -> chlgap/models/unet_basic.py
         "model": {"name": "path/to/my_net.py", ...}        -> any file on disk

Every model file must define  build(in_channels, **params) -> nn.Module.
Its forward may return (mu, log_sigma) or a single mean tensor; ModelAdapter
turns either into (mu, log_sigma) so training/prediction never need to change.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import os

import torch
import torch.nn as nn


def _load_module(name: str):
    if name.endswith(".py") or os.sep in name or "/" in name:
        path = os.path.abspath(name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"model file not found: {path}")
        spec = importlib.util.spec_from_file_location("user_model", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    return importlib.import_module(f"{__name__}.{name}")


def available():
    here = os.path.dirname(__file__)
    return sorted(f[:-3] for f in os.listdir(here)
                  if f.endswith(".py") and not f.startswith("_"))


class ModelAdapter(nn.Module):
    """Gives every model the same output: (mu, log_sigma), each [B, 1, H, W].

    Models that return only a mean get log_sigma = 0 (sigma = 1 in standardized
    units); then the NLL loss is just 0.5 * squared error, and the output file
    marks the uncertainty as not estimated."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net
        self.has_sigma = None          # learned on the first forward pass

    def forward(self, x):
        out = self.net(x)
        if isinstance(out, (tuple, list)):
            mu, log_sigma = out
        else:
            if out.dim() == 3:                         # [B, H, W] -> [B, 1, H, W]
                out = out[:, None]
            if out.shape[1] == 2:
                mu, log_sigma = out[:, :1], out[:, 1:]
            elif out.shape[1] == 1:
                mu, log_sigma = out, None
            else:
                raise ValueError(f"model returned {out.shape[1]} channels; expected 1 or 2")
        if mu.shape[-2:] != x.shape[-2:]:
            raise ValueError(f"model output size {tuple(mu.shape[-2:])} != input "
                             f"size {tuple(x.shape[-2:])}; pad/crop inside the model")
        self.has_sigma = log_sigma is not None
        if log_sigma is None:
            log_sigma = torch.zeros_like(mu)
        return mu, log_sigma.clamp(-5, 3)


def build_model(spec: dict, in_channels: int) -> ModelAdapter:
    mod = _load_module(spec["name"])
    if not hasattr(mod, "build"):
        raise AttributeError(f"model '{spec['name']}' has no build(in_channels, **params)")
    params = spec.get("params", {})
    sig = inspect.signature(mod.build)
    takes_any = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    allowed = [n for n in list(sig.parameters)[1:]
               if sig.parameters[n].kind != inspect.Parameter.VAR_KEYWORD]
    unknown = [k for k in params if k not in allowed]
    if unknown and not takes_any:
        raise TypeError(f"model '{spec['name']}' does not take {unknown}; "
                        f"its settings are {allowed}")
    return ModelAdapter(mod.build(in_channels, **params))
