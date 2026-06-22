#!/usr/bin/env python
"""Reproduce the paper's results end-to-end and write the per-image results CSV.

Usage
-----
    python run_all.py                 # uses config.yaml, all images in data/
    python run_all.py --limit 20      # quick smoke test on 20 images

Outputs ``results/per_image_results.csv`` -- one row per (image, condition, variant) with Dice,
IoU, sensitivity, specificity, precision, accuracy, PSNR and SSIM -- the artefact promised in the
Code Availability statement -- and prints the Table-3 summary (mean +/- SD).
"""
from __future__ import annotations
import argparse, glob, os, sys
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.pipeline import PipelineConfig, run_one

try:
    from PIL import Image
except Exception:                                   # pragma: no cover
    Image = None

HERE = os.path.dirname(os.path.abspath(__file__))


def load_image(path):
    return np.asarray(Image.open(path).convert("L")).astype(float)


def load_pair(img_path, masks_dir):
    """Load a mammogram and its ground-truth pectoral mask (matched by stem)."""
    stem = os.path.splitext(os.path.basename(img_path))[0]
    cands = glob.glob(os.path.join(masks_dir, stem + ".*"))
    if not cands:
        return None
    img = load_image(img_path)
    gt = load_image(cands[0]) > 127
    return img, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "config.yaml"))
    ap.add_argument("--limit", type=int, default=0, help="process at most N images (0 = all)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "per_image_results.csv"))
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    images_dir = os.path.join(HERE, cfg["dataset"]["images_dir"])
    masks_dir = os.path.join(HERE, cfg["dataset"]["masks_dir"])
    files = sorted(glob.glob(os.path.join(images_dir, "*.*")))
    if args.limit:
        files = files[: args.limit]
    if not files:
        sys.exit(f"No images in {images_dir}. Run: python scripts/download_mias.py")

    base = PipelineConfig(
        sigma=cfg["noise"]["sigma"], density=cfg["noise"]["density"], seed=cfg["seed"],
        beta=cfg["denoiser"]["beta"], shifts=cfg["denoiser"]["shifts"],
        transform=cfg["denoiser"]["transform"], shrinkage=cfg["denoiser"]["shrinkage"],
        detector=cfg["segmentation"]["detector"])

    rows = []
    for i, f in enumerate(files, 1):
        pair = load_pair(f, masks_dir)
        if pair is None:
            print(f"  [skip] no GT mask for {os.path.basename(f)}"); continue
        img, gt = pair
        stem = os.path.splitext(os.path.basename(f))[0]
        rows.append(run_one(stem, img, gt, base, denoise_on=False))   # without denoising
        rows.append(run_one(stem, img, gt, base, denoise_on=True))    # with proposed denoising
        if i % 10 == 0:
            print(f"  processed {i}/{len(files)}")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"\nwrote {args.out}  ({len(df)} rows)")

    # Table-3 style summary
    print("\n=== Segmentation summary (mean +/- SD) ===")
    for on in (False, True):
        sub = df[df.denoising == on]
        if len(sub):
            print(f"  denoising={on}: "
                  f"Dice {sub.dice.mean():.1f}±{sub.dice.std():.1f}  "
                  f"IoU {sub.iou.mean():.1f}±{sub.iou.std():.1f}  "
                  f"Sens {sub.sensitivity.mean():.1f}  Spec {sub.specificity.mean():.1f}  "
                  f"Prec {sub.precision.mean():.1f}  Acc {sub.accuracy.mean():.2f}")


if __name__ == "__main__":
    main()
