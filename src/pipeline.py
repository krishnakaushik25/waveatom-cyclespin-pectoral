"""End-to-end per-image pipeline tying together preprocessing, noise, denoising, segmentation
and evaluation (Figure 1). Used by ``run_all.py`` to produce the per-image results CSV.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .preprocess import preprocess
from .noise import corrupt
from .denoise import denoise
from .segment import segment_pectoral
from .metrics import segmentation_metrics, psnr, ssim


@dataclass
class PipelineConfig:
    sigma: float = 20.0
    density: float = 0.10
    seed: int = 12345
    beta: float = 1.0
    shifts: int = 4                       # |S| = shifts**2
    transform: dict = None                # e.g. {"backend": "waveatom"} or {"backend": "wavelet"}
    shrinkage: str = "exponential"
    detector: str = "hybrid"

    def transform_cfg(self):
        return self.transform or {"backend": "wavelet", "wavelet": "db4", "level": 4}


def run_one(image_id, image, gt_mask, cfg: PipelineConfig, *, denoise_on=True):
    """Process one mammogram and return a flat dict of per-image metrics (one CSV row)."""
    clean, gt = preprocess(image, gt_mask)
    noisy = corrupt(clean, cfg.sigma, cfg.density, cfg.seed + hash(str(image_id)) % 100000)
    if denoise_on:
        restored = denoise(noisy, transform_cfg=cfg.transform_cfg(), rule=cfg.shrinkage,
                           beta=cfg.beta, shifts=cfg.shifts)
    else:
        restored = noisy
    pred = segment_pectoral(restored, detector=cfg.detector)
    row = {"image_id": image_id, "denoising": denoise_on, "shrinkage": cfg.shrinkage,
           "transform": cfg.transform_cfg()["backend"], "detector": cfg.detector}
    row.update(segmentation_metrics(pred, gt))
    row["psnr"] = psnr(clean, restored)
    try:
        row["ssim"] = ssim(clean, restored)
    except Exception:
        row["ssim"] = float("nan")
    return row
