"""Noise model (Section 3.2): additive Gaussian and salt-and-pepper (impulsive) corruption.

All randomness goes through an explicit ``numpy.random.Generator`` seeded from ``config.yaml`` so
that the corrupted images -- and therefore every reported number -- are exactly reproducible.
"""
from __future__ import annotations
import numpy as np


def add_gaussian(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """g = f + N(0, sigma^2), clipped to [0, 255] (Eq. 1)."""
    noisy = image.astype(float) + rng.normal(0.0, sigma, image.shape)
    return np.clip(noisy, 0, 255)


def add_salt_pepper(image: np.ndarray, density: float, rng: np.random.Generator) -> np.ndarray:
    """Replace a pixel by 0 or 255 each with probability d/2 (Eq. 2)."""
    out = image.astype(float).copy()
    u = rng.random(image.shape)
    out[u < density / 2.0] = 0.0
    out[u > 1.0 - density / 2.0] = 255.0
    return out


def corrupt(image: np.ndarray, sigma: float, density: float, seed: int) -> np.ndarray:
    """Apply Gaussian then impulsive noise with a fixed seed (the mixed operating point)."""
    rng = np.random.default_rng(seed)
    return add_salt_pepper(add_gaussian(image, sigma, rng), density, rng)
