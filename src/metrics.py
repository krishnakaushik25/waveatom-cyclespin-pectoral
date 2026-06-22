"""Evaluation metrics (Section 3.5).

Segmentation: Dice, Jaccard/IoU, sensitivity, specificity, precision, pixel accuracy from the
per-image confusion-matrix counts (Eqs 17--21). Denoising: PSNR and SSIM (Eqs 14--16).
Dice and Jaccard are the primary measures; pixel accuracy is reported for completeness.
"""
from __future__ import annotations
import numpy as np

try:
    from skimage.metrics import structural_similarity as _ssim
except Exception:                                   # pragma: no cover
    _ssim = None


def confusion(pred: np.ndarray, gt: np.ndarray):
    """Pixel TP, TN, FP, FN for boolean pectoral masks."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = int(np.sum(pred & gt)); tn = int(np.sum(~pred & ~gt))
    fp = int(np.sum(pred & ~gt)); fn = int(np.sum(~pred & gt))
    return tp, tn, fp, fn


def segmentation_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """All per-image segmentation metrics as a dict (percent units)."""
    tp, tn, fp, fn = confusion(pred, gt)
    eps = 1e-12
    return {
        "dice": 100.0 * 2 * tp / (2 * tp + fp + fn + eps),
        "iou": 100.0 * tp / (tp + fp + fn + eps),
        "sensitivity": 100.0 * tp / (tp + fn + eps),
        "specificity": 100.0 * tn / (tn + fp + eps),
        "precision": 100.0 * tp / (tp + fp + eps),
        "accuracy": 100.0 * (tp + tn) / (tp + tn + fp + fn + eps),
    }


def psnr(reference: np.ndarray, test: np.ndarray, L: float = 255.0) -> float:
    """Peak signal-to-noise ratio in dB (Eqs 14--15)."""
    mse = float(np.mean((reference.astype(float) - test.astype(float)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(L * L / mse)


def ssim(reference: np.ndarray, test: np.ndarray, L: float = 255.0) -> float:
    """Structural similarity index (Eq. 16)."""
    if _ssim is None:                               # pragma: no cover
        raise RuntimeError("scikit-image is required for SSIM.")
    return float(_ssim(reference.astype(float), test.astype(float), data_range=L))
