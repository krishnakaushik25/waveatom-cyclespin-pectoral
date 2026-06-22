"""Coefficient shrinkage operators for transform-domain denoising.

The proposed rule is :func:`exponential` (Eq. 7 of the paper): a subband-adaptive operator that is
soft-like just above the threshold and hard-like for large coefficients. The other operators are
provided for the component-wise shrinkage ablation (Table 4): soft, hard, non-negative garrote
[Gao 1998], SCAD [Fan & Li 2001] and smooth-sigmoid [Atto et al. 2008].

All functions take a real coefficient array ``c`` and a positive threshold ``lam`` (lambda_j,
estimated per subband) and return the shrunk coefficients with the same shape.
"""
from __future__ import annotations
import numpy as np

__all__ = ["exponential", "soft", "hard", "garrote", "scad", "sigmoid", "apply"]


def soft(c: np.ndarray, lam: float) -> np.ndarray:
    """Soft (VisuShrink) thresholding: continuous, but biases large coefficients toward zero."""
    return np.sign(c) * np.maximum(np.abs(c) - lam, 0.0)


def hard(c: np.ndarray, lam: float) -> np.ndarray:
    """Hard thresholding: unbiased for large coefficients but discontinuous at lambda."""
    return np.where(np.abs(c) > lam, c, 0.0)


def exponential(c: np.ndarray, lam: float, beta: float = 1.0) -> np.ndarray:
    """Proposed adaptive exponential shrinkage (Eq. 7).

    For ``|c| > lam``::

        Theta(c) = sign(c) * (|c| - lam * exp(-(|c| - lam) / (beta * lam)))

    and 0 otherwise. As ``|c| -> lam`` the output tends to 0 (soft-like continuity); as
    ``|c| >> lam`` the exponential term vanishes and the coefficient is preserved (hard-like
    fidelity). ``beta`` sets the soft-to-hard transition scale.
    """
    a = np.abs(c)
    out = np.sign(c) * (a - lam * np.exp(-(a - lam) / (beta * lam)))
    return np.where(a > lam, out, 0.0)


def garrote(c: np.ndarray, lam: float) -> np.ndarray:
    """Non-negative garrote [Gao 1998]: ``c * (1 - lam^2 / c^2)`` for ``|c| > lam``."""
    a = np.abs(c)
    out = c * (1.0 - (lam ** 2) / np.maximum(a ** 2, 1e-12))
    return np.where(a > lam, out, 0.0)


def scad(c: np.ndarray, lam: float, a: float = 3.7) -> np.ndarray:
    """Smoothly clipped absolute deviation thresholding [Fan & Li 2001] (a = 3.7 by convention)."""
    x = np.abs(c)
    s = np.sign(c)
    out = np.zeros_like(c)
    m1 = x <= 2 * lam
    out = np.where(m1, s * np.maximum(x - lam, 0.0), out)
    m2 = (x > 2 * lam) & (x <= a * lam)
    out = np.where(m2, ((a - 1) * c - s * a * lam) / (a - 2), out)
    out = np.where(x > a * lam, c, out)
    return out


def sigmoid(c: np.ndarray, lam: float, tau: float = 4.0) -> np.ndarray:
    """Smooth-sigmoid shrinkage [Atto et al. 2008]: a smooth gate that ramps from 0 to 1 about lam."""
    a = np.abs(c)
    gate = 1.0 / (1.0 + np.exp(-tau * (a - lam) / np.maximum(lam, 1e-12)))
    return c * gate


_OPS = {"exponential": exponential, "soft": soft, "hard": hard,
        "garrote": garrote, "scad": scad, "sigmoid": sigmoid}


def apply(c: np.ndarray, lam: float, rule: str = "exponential", **kw) -> np.ndarray:
    """Dispatch to a shrinkage operator by name (used by the denoiser and the ablation)."""
    if rule not in _OPS:
        raise ValueError(f"unknown shrinkage rule {rule!r}; choose from {sorted(_OPS)}")
    if rule == "exponential":
        return exponential(c, lam, beta=kw.get("beta", 1.0))
    if rule == "scad":
        return scad(c, lam, a=kw.get("a", 3.7))
    if rule == "sigmoid":
        return sigmoid(c, lam, tau=kw.get("tau", 4.0))
    return _OPS[rule](c, lam)
