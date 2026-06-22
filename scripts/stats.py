#!/usr/bin/env python
"""Statistical-significance analysis (Table 6): Wilcoxon signed-rank tests on per-image Dice,
with Holm-Bonferroni correction across the comparisons.

    python scripts/stats.py results/per_image_dice_by_method.csv

Expects a wide CSV with one column of per-image Dice per method (column 'proposed' required).
"""
from __future__ import annotations
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm_bonferroni(pvals):
    """Return Holm-adjusted p-values preserving input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj


def main(path):
    df = pd.read_csv(path)
    if "proposed" not in df.columns:
        sys.exit("CSV must contain a 'proposed' column of per-image Dice.")
    numeric = df.select_dtypes("number").columns          # ignore id / label columns
    others = [c for c in numeric if c != "proposed"]
    raw = [wilcoxon(df["proposed"], df[c]).pvalue for c in others]
    adj = holm_bonferroni(raw)
    print(f"{'comparison':<34}{'raw p':>12}{'adj p (Holm)':>16}{'sig?':>7}")
    for c, r, a in zip(others, raw, adj):
        print(f"proposed vs {c:<22}{r:>12.4g}{a:>16.4g}{'  yes' if a < 0.05 else '   no':>7}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/per_image_dice_by_method.csv")
