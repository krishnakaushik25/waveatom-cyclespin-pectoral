#!/usr/bin/env python
"""Fetch the mini-MIAS mammograms into data/images/.

The canonical source is the PEIPA archive (http://peipa.essex.ac.uk/pix/mias/all-mias.tar.gz).
When that host is unreachable, the individual PGMs are mirrored on GitHub. Pectoral-muscle
ground-truth masks must be obtained separately from Aliniya et al. [25]
(J. Imaging 2024, 10(12):331) and placed in data/masks/ with filenames matching the images.
"""
from __future__ import annotations
import os, sys, tarfile, urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES = os.path.join(HERE, "data", "images")
PEIPA = "http://peipa.essex.ac.uk/pix/mias/all-mias.tar.gz"
GH_RAW = "https://raw.githubusercontent.com/changocoder/databases/master"   # mdb001.pgm ... mdb322.pgm


def from_peipa():
    os.makedirs(IMAGES, exist_ok=True)
    tgz = os.path.join(IMAGES, "all-mias.tar.gz")
    print(f"downloading {PEIPA} ...")
    urllib.request.urlretrieve(PEIPA, tgz)
    with tarfile.open(tgz) as t:
        t.extractall(IMAGES)
    os.remove(tgz)
    print("extracted PEIPA archive.")


def from_github(n=322):
    os.makedirs(IMAGES, exist_ok=True)
    print(f"downloading {n} PGMs from GitHub mirror ...")
    for i in range(1, n + 1):
        name = f"mdb{i:03d}.pgm"
        dst = os.path.join(IMAGES, name)
        if os.path.exists(dst):
            continue
        try:
            urllib.request.urlretrieve(f"{GH_RAW}/{name}", dst)
        except Exception as exc:                    # pragma: no cover
            print(f"  [warn] {name}: {exc}")
    print("done.")


if __name__ == "__main__":
    try:
        from_peipa()
    except Exception as exc:
        print(f"PEIPA failed ({exc}); falling back to GitHub mirror.")
        from_github()
    print(f"\nImages in {IMAGES}. Place Aliniya et al. [25] GT masks in data/masks/.")
