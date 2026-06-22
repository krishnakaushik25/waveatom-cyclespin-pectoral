"""Unit + smoke tests. Run: pytest -q  (uses the pure-Python wavelet back-end, no MATLAB needed)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import shrinkage
from src.metrics import segmentation_metrics, psnr
from src.noise import corrupt
from src.denoise import denoise


def test_dice_perfect_and_known():
    gt = np.zeros((10, 10), bool); gt[2:8, 2:8] = True
    assert abs(segmentation_metrics(gt, gt)["dice"] - 100.0) < 1e-6
    pred = gt.copy(); pred[2:8, 2:5] = False                  # drop half -> Dice = 2*18/(2*18+0+18)
    m = segmentation_metrics(pred, gt)
    assert abs(m["dice"] - (2 * 18) / (2 * 18 + 18) * 100) < 1e-6


def test_shrinkage_kills_below_threshold_keeps_large():
    c = np.array([-5.0, -0.5, 0.0, 0.4, 3.0])
    out = shrinkage.exponential(c, lam=1.0, beta=1.0)
    assert np.all(out[np.abs(c) <= 1.0] == 0.0)               # below threshold -> 0
    assert abs(out[0]) > 4.0 and out[-1] > 2.0                # large coefficients ~ preserved


def test_all_shrinkage_rules_run():
    c = np.linspace(-4, 4, 50)
    for rule in ["exponential", "soft", "hard", "garrote", "scad", "sigmoid"]:
        out = shrinkage.apply(c, 1.0, rule=rule)
        assert out.shape == c.shape and np.all(np.isfinite(out))


def test_denoise_improves_psnr():
    rng = np.random.default_rng(0)
    clean = np.clip(128 + 40 * rng.standard_normal((64, 64)).cumsum(1) / 8, 0, 255)
    noisy = corrupt(clean, sigma=20, density=0.05, seed=1)
    restored = denoise(noisy, rule="exponential", beta=1.0, shifts=2)
    assert psnr(clean, restored) > psnr(clean, noisy)         # denoising must raise PSNR
