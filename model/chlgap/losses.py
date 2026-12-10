"""Training loss."""
from __future__ import annotations


def nll_loss(mu, logsig, y, w):
    nll = 0.5 * ((y - mu) / logsig.exp()) ** 2 + logsig
    return (nll * w).sum() / w.sum().clamp_min(1.0)
