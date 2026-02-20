from __future__ import annotations
from typing import Literal, Tuple
import importlib

Backend = Literal["torch", "scipy"]


def get_backend(device: str = "auto") -> Backend:
    has_torch = importlib.util.find_spec("torch") is not None
    has_cuda = False
    if has_torch:
        import torch

        has_cuda = torch.cuda.is_available()
    if device == "cuda" and has_torch:
        return "torch"
    if device == "auto" and has_cuda:
        return "torch"
    return "scipy"


def make_kernel_gaussian(
    hw: Tuple[int, int], sigma_xy: Tuple[float, float], backend: Backend
):
    H, W = hw
    import numpy as np

    y = np.arange(H) - (H - 1) / 2
    x = np.arange(W) - (W - 1) / 2
    Y, X = np.meshgrid(y, x, indexing="ij")
    sx, sy = sigma_xy
    K = np.exp(-(X**2) / (2 * sx**2) - (Y**2) / (2 * sy**2))
    K /= K.sum() + 1e-12
    if backend == "torch":
        import torch

        return torch.from_numpy(K.astype("float32"))
    return K.astype("float32")


def conv2d(img, ker, backend: Backend):
    """
    img: (H,W) or (G,H,W), ker: (H,W)
    circular conv via FFT (sufficient for our tiles)
    """
    if backend == "torch":
        import torch, torch.fft as fft

        if not torch.is_tensor(img):
            img = torch.from_numpy(img)
        if not torch.is_tensor(ker):
            ker = torch.from_numpy(ker)
        img = img.to(dtype=torch.float32)
        ker = ker.to(dtype=torch.float32)
        if img.ndim == 2:
            Ik = fft.rfftn(img, dim=(-2, -1))
            Kk = fft.rfftn(ker, dim=(-2, -1))
            out = fft.irfftn(Ik * Kk, s=img.shape[-2:])
        else:
            Ik = fft.rfftn(img, dim=(-2, -1))
            Kk = fft.rfftn(ker, dim=(-2, -1))
            out = fft.irfftn(Ik * Kk, s=img.shape[-2:])
        return out
    else:
        import numpy as np
        from scipy.signal import fftconvolve

        if img.ndim == 2:
            return fftconvolve(img, ker, mode="same")
        else:
            return np.stack(
                [fftconvolve(img[i], ker, mode="same") for i in range(img.shape[0])],
                axis=0,
            )
