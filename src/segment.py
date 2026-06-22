"""Hybrid MSER--Hough pectoral-muscle segmentation (Section 3.4).

A region-based mask from Maximally Stable Extremal Regions and an edge-based mask from a Canny +
Hough straight-line fit are reconciled by the conservative larger-area rule (Eq. 13). This stage
is from the authors' prior work [27], [28]; it is reproduced here so the denoising front-end can
be evaluated end-to-end. Requires OpenCV.
"""
from __future__ import annotations
import numpy as np

try:
    import cv2
except Exception:                                   # pragma: no cover
    cv2 = None


def _require_cv2():
    if cv2 is None:
        raise RuntimeError("OpenCV (opencv-python) is required for segmentation.")


def mser_mask(image: np.ndarray, delta=5, min_area=1000, max_area=50000, max_variation=0.25):
    """Intensity-based mask: the stable bright region anchored in the upper-left corner."""
    _require_cv2()
    img8 = np.clip(image, 0, 255).astype(np.uint8)
    mser = cv2.MSER_create(delta=delta, min_area=min_area, max_area=max_area,
                           max_variation=max_variation)
    regions, _ = mser.detectRegions(img8)
    h, w = img8.shape
    best, best_score = None, -1.0
    for pts in regions:
        m = np.zeros((h, w), np.uint8)
        m[pts[:, 1], pts[:, 0]] = 1
        ys, xs = pts[:, 1], pts[:, 0]
        # prefer large, bright regions near the (oriented) upper-left corner
        corner = 1.0 / (1.0 + (ys.min() + xs.min()) / 50.0)
        score = m.sum() * corner * float(img8[m.astype(bool)].mean())
        if score > best_score:
            best, best_score = m, score
    if best is None:
        return np.zeros((h, w), bool)
    return cv2.morphologyEx(best, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)


def hough_mask(image: np.ndarray, canny=(50, 150), theta_range=(15, 75), votes=80):
    """Edge-based mask: region above the dominant pectoral line from Canny + Hough (Eqs 11--12)."""
    _require_cv2()
    img8 = np.clip(image, 0, 255).astype(np.uint8)
    edges = cv2.Canny(img8, canny[0], canny[1])
    h, w = img8.shape
    lines = cv2.HoughLines(edges, 1, np.pi / 180.0, votes)
    if lines is None:
        return np.zeros((h, w), bool)
    lo, hi = np.deg2rad(theta_range[0]), np.deg2rad(theta_range[1])
    for rho, theta in lines[:, 0, :]:
        if lo <= theta <= hi:
            yy, xx = np.mgrid[0:h, 0:w]
            return (xx * np.cos(theta) + yy * np.sin(theta) <= rho)
    return np.zeros((h, w), bool)


def segment_pectoral(image: np.ndarray, *, detector="hybrid", mser_kw=None, hough_kw=None):
    """Return the pectoral mask. ``detector`` in {'hybrid','mser','hough'} (for the Table-4 ablation).

    The hybrid rule keeps the larger-area mask (Eq. 13), reflecting that under-segmentation is more
    harmful downstream than mild over-segmentation.
    """
    mser_kw, hough_kw = mser_kw or {}, hough_kw or {}
    if detector == "mser":
        return mser_mask(image, **mser_kw)
    if detector == "hough":
        return hough_mask(image, **hough_kw)
    m_int, m_edge = mser_mask(image, **mser_kw), hough_mask(image, **hough_kw)
    return m_int if m_int.sum() >= m_edge.sum() else m_edge
