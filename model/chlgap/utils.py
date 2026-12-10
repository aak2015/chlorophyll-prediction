"""Small helpers."""
from __future__ import annotations

import torch


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")          # Apple-silicon GPU
    return torch.device("cpu")
