from __future__ import annotations
import numpy as np


def estimate_ambient(X: np.ndarray, frac: float = 0.1) -> np.ndarray:
    """
    Simple ambient profile: mean of the lowest-RNA fraction of spots.
    """
    totals = X.sum(axis=1)
    k = max(1, int(len(totals) * frac))
    idx = np.argsort(totals)[:k]
    return X[idx].mean(axis=0)
