"""Preprocessing (Section 3.1): breast-region extraction, cropping and orientation normalisation.

Otsu thresholding + morphology isolate the largest connected component (the breast); the image is
cropped to it and oriented so the chest wall lies on the left and the pectoral apex upper-left
(Algorithm 1). The same crop/flip is applied to the ground-truth mask so pixels stay aligned.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

try:
    from skimage.filters import threshold_otsu
except Exception:                                   # pragma: no cover
    threshold_otsu = None


def _otsu(image: np.ndarray) -> float:
    if threshold_otsu is not None:
        return float(threshold_otsu(image))
    # fallback Otsu on a 256-bin histogram
    hist, edges = np.histogram(image, bins=256, range=(0, 255))
    p = hist / max(hist.sum(), 1)
    omega = np.cumsum(p)
    mu = np.cumsum(p * (edges[:-1]))
    mu_t = mu[-1]
    sigma_b = (mu_t * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
    return float(edges[:-1][np.argmax(sigma_b)])


def breast_mask(image: np.ndarray) -> np.ndarray:
    """Largest connected foreground component after Otsu + morphological cleaning."""
    thr = _otsu(image)
    fg = ndi.binary_opening(image > max(thr * 0.5, 10), iterations=2)
    lbl, n = ndi.label(fg)
    if n == 0:
        return np.ones_like(image, bool)
    sizes = ndi.sum(np.ones_like(lbl), lbl, index=range(1, n + 1))
    return lbl == (1 + int(np.argmax(sizes)))


def orient_chest_wall_left(image: np.ndarray, mask: np.ndarray | None = None):
    """Algorithm 1: flip horizontally if the foreground mass is on the right half."""
    w = image.shape[1]
    left, right = image[:, : w // 2].sum(), image[:, w // 2:].sum()
    if right > left:
        image = np.fliplr(image)
        if mask is not None:
            mask = np.fliplr(mask)
    return (image, mask) if mask is not None else image


def crop_to_breast(image: np.ndarray, mask: np.ndarray | None = None, pad: int = 4):
    """Crop image (and optional GT mask) to the breast bounding box."""
    bm = breast_mask(image)
    ys, xs = np.where(bm)
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, image.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, image.shape[1])
    img = image[y0:y1, x0:x1]
    if mask is not None:
        return img, mask[y0:y1, x0:x1]
    return img


def preprocess(image: np.ndarray, gt_mask: np.ndarray | None = None):
    """Full Section 3.1 pipeline: crop to breast, then orient chest-wall-left."""
    if gt_mask is not None:
        img, gt = crop_to_breast(image, gt_mask)
        return orient_chest_wall_left(img, gt)
    return orient_chest_wall_left(crop_to_breast(image))
