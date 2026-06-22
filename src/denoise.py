"""WaveAtom--CycleSpin denoiser (the paper's contribution).

A single pass (:func:`denoise_single`) performs: transform analysis, robust per-subband threshold
estimation (MAD, Eq. 5--6), adaptive exponential shrinkage (Eq. 7), and synthesis (Eq. 8).
:func:`denoise` wraps this in cycle-spinning (Eq. 9): the image is circularly shifted over a grid
of |S| = R*R shifts, each shift is denoised and shifted back, and the results are averaged to
restore approximate translation invariance and suppress pseudo-Gibbs ringing.
"""
from __future__ import annotations
from itertools import product
import numpy as np

from . import shrinkage
from .transforms import build_transform

MAD_SCALE = 0.6745  # median absolute deviation -> Gaussian sigma


def _sigma_mad(detail: np.ndarray) -> float:
    """Robust noise-sigma estimate for a subband (Eq. 5)."""
    return float(np.median(np.abs(detail - np.median(detail))) / MAD_SCALE)


def denoise_single(image: np.ndarray, transform, rule: str = "exponential", beta: float = 1.0):
    """One pass: analyse, shrink every detail subband with a universal threshold, synthesise."""
    coeffs = transform.forward(image)
    out = []
    for sub in coeffs[:-1]:                     # all detail subbands
        sub = np.asarray(sub, dtype=float)
        sigma = _sigma_mad(sub)
        n = sub.size
        lam = sigma * np.sqrt(2.0 * np.log(max(n, 2)))      # universal threshold (Eq. 6)
        out.append(shrinkage.apply(sub, lam, rule=rule, beta=beta))
    out.append(coeffs[-1])                       # keep the approximation untouched
    rec = transform.inverse(out)
    return np.asarray(rec)[: image.shape[0], : image.shape[1]]


def denoise(image: np.ndarray, *, transform_cfg: dict | None = None, rule: str = "exponential",
            beta: float = 1.0, shifts: int = 4) -> np.ndarray:
    """Cycle-spinning denoiser (Eq. 9).

    Parameters
    ----------
    image : 2-D float array (single-channel mammogram, 0--255).
    transform_cfg : transform back-end config (default: wavelet db4, level 4).
    rule : shrinkage operator name (``'exponential'`` is the proposed rule).
    beta : exponential-shrinkage transition parameter.
    shifts : R, the per-axis shift count; the spin set has ``|S| = R * R`` shifts.
    """
    image = np.asarray(image, dtype=float)
    transform = build_transform(transform_cfg or {"backend": "wavelet", "wavelet": "db4", "level": 4})
    acc = np.zeros_like(image)
    offsets = range(shifts)
    for p, q in product(offsets, offsets):
        shifted = np.roll(np.roll(image, p, axis=0), q, axis=1)
        rec = denoise_single(shifted, transform, rule=rule, beta=beta)
        acc += np.roll(np.roll(rec, -p, axis=0), -q, axis=1)   # back-shift and accumulate
    return acc / (shifts * shifts)
