from __future__ import annotations
from pathlib import Path
import numpy as np
import anndata as ad
from .io import read_h5ad, write_h5ad
from .kernels_backend import get_backend, make_kernel_gaussian, conv2d
from .rl_deconv import richardson_lucy


def fit_kernel_once(
    Y_GHW: np.ndarray, sigma_xy, alpha: float, backend
) -> tuple[np.ndarray, dict]:
    """
    One E-step with effective kernel (delta + alpha*K), no M-step (stub).
    """
    H, W = Y_GHW.shape[-2:]
    K = make_kernel_gaussian((H, W), sigma_xy, backend)
    # Effective kernel ~ delta + alpha*K
    if backend == "torch":
        import torch

        Keff = K.clone()
        Keff[H // 2, W // 2] += 1.0 / max(alpha, 1e-6)  # crude delta embedding
        X = richardson_lucy(Y_GHW, Keff.cpu().numpy(), n_iter=25, backend="scipy")
    else:
        Keff = K.copy()
        Keff[H // 2, W // 2] += 1.0 / max(alpha, 1e-6)
        X = richardson_lucy(Y_GHW, Keff, n_iter=25, backend=backend)
    theta = {
        "sigma_x": float(sigma_xy[0]),
        "sigma_y": float(sigma_xy[1]),
        "alpha": float(alpha),
    }
    return X, theta


def fit_kernel_main(
    in_h5ad: Path,
    out_h5ad: Path,
    device: str = "auto",
    init_sigma: tuple[float, float] = (1.5, 1.5),
    init_alpha: float = 0.2,
    rl_iters: int = 25,
    outer_iters: int = 5,
):
    """
    Minimal stub: runs a single RL deconvolution with a fixed kernel.
    Replace later with alternating E/M loop and tiling.
    """
    backend = get_backend(device)
    adata: ad.AnnData = read_h5ad(in_h5ad)

    # choose input: prefer X (raw) or 'spotclean' layer if exists; this is just a stub
    X_in = adata.X.A if hasattr(adata.X, "A") else adata.X
    import numpy as np

    X_in = np.asarray(X_in, dtype=np.float32)

    # project to a coarse 3D tensor (G,H,W) via a naive reshape if a grid is present
    # in real code, map per-spot counts to a canvas using obsm['spatial'] and spot radius
    G = min(128, X_in.shape[1])  # small subset for the stub
    Y = X_in[:, :G].T  # (G, spots) -> we pretend it's already on a grid
    # fake grid: treat spots as a 1D line folded to square (demo only)
    S = Y.shape[1]
    H = int(np.floor(np.sqrt(S)))
    W = H
    Y = Y[:, : H * W].reshape(G, H, W)

    # run deconvolution
    X_clean, theta = fit_kernel_once(Y, init_sigma, init_alpha, backend)

    # put back as a layer (demo: flatten back)
    flat = X_clean.reshape(G, H * W).T
    # write to a new layer with zeros-padded shape
    X_pad = np.zeros_like(X_in, dtype=np.float32)
    X_pad[:, :G] = flat[: X_pad.shape[0], :G]
    adata.layers["X_clean"] = X_pad

    # save theta in .uns
    adata.uns.setdefault("kernel_fit", {}).update(theta)
    write_h5ad(adata, out_h5ad)
