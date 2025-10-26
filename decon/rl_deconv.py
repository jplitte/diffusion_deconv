from __future__ import annotations
import numpy as np
from .kernels_backend import conv2d, Backend


def richardson_lucy(
    Y, K, n_iter: int = 25, backend: Backend = "scipy", eps: float = 1e-8
):
    """
    Basic non-negative RL deconvolution.
    Y: (G,H,W) or (H,W); K: (H,W) normalized.
    """
    if Y.ndim == 2:
        Y = Y[None, ...]
    X = np.maximum(Y.copy(), eps)
    K_flip = K[::-1, ::-1]
    for _ in range(n_iter):
        conv_X = np.clip(conv2d(X, K, backend), eps, None)
        ratio = Y / conv_X
        X = X * conv2d(ratio, K_flip, backend)
        X = np.clip(X, 0, None)
    return X.squeeze(0) if X.shape[0] == 1 else X
