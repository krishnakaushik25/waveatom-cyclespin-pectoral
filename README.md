# WaveAtom–CycleSpin: noise-robust pectoral-muscle segmentation in mammograms

Reference implementation for the paper *"WaveAtom–CycleSpin: An Integrated Noise-Reduction
Framework for Robust Pectoral Muscle Segmentation in Mammograms"* (Ch. Sarada and G. Swetha).

The pipeline couples a **WaveAtom–CycleSpin denoising front-end** — the wave-atom transform with
cycle-spinning and a subband-adaptive **exponential shrinkage** rule (Eq. 7) — to a **hybrid
MSER–Hough** pectoral-segmentation back-end, and evaluates it on **mini-MIAS** under simulated
Gaussian + impulsive noise.

> **Reproducibility-first.** Every result is driven by `config.yaml` and a fixed random seed.
> `run_all.py` regenerates the per-image results CSV (Dice/IoU/sensitivity/specificity/precision/
> accuracy for all 322 images, under both conditions and every ablation variant) that backs
> Tables 2–7 and Figures 5–7.

## Repository layout

```
waveatom-cyclespin-pectoral/
├── config.yaml            # all hyperparameters + seed (mirrors Table 1)
├── run_all.py             # entry point: reproduce per-image results + Table-3 summary
├── src/
│   ├── preprocess.py      # breast extraction, crop, orientation        (Sec 3.1)
│   ├── noise.py           # Gaussian + salt-and-pepper corruption        (Sec 3.2)
│   ├── transforms.py      # wave-atom (MATLAB) / wavelet (PyWavelets) back-ends
│   ├── shrinkage.py       # exponential (Eq 7) + soft/hard/garrote/SCAD/sigmoid
│   ├── denoise.py         # cycle-spinning denoiser                      (Eqs 8–9)
│   ├── segment.py         # hybrid MSER–Hough + area rule                (Sec 3.4)
│   ├── metrics.py         # Dice/IoU/Sens/Spec/Precision/Acc + PSNR/SSIM (Sec 3.5)
│   └── pipeline.py        # end-to-end per-image driver
├── scripts/
│   ├── download_mias.py   # fetch mini-MIAS images
│   └── stats.py           # Wilcoxon + Holm–Bonferroni                   (Table 6)
├── results/               # per-image CSV outputs (the Code-Availability artefact)
└── tests/                 # pytest unit + smoke tests
```

## Installation

```bash
python -m venv .venv && . .venv/bin/activate        # or: conda env create -f environment.yml
pip install -r requirements.txt
```

The default **wavelet** transform back-end (PyWavelets) needs no MATLAB and runs everything,
including the `wavelet` baseline. The paper's **wave-atom** front-end requires MATLAB, the MATLAB
Engine API for Python, and the Demanet–Ying WaveAtom toolbox (https://waveatom.org) on the MATLAB
path; then set `denoiser.transform.backend: waveatom` in `config.yaml` and record the toolbox
version there.

## Quick start

```bash
python scripts/download_mias.py          # -> data/images/  (place GT masks in data/masks/)
python run_all.py --limit 20             # smoke test on 20 images
python run_all.py                        # full run -> results/per_image_results.csv
python scripts/stats.py results/per_image_dice_by_method.csv
pytest -q                                # unit + smoke tests
```

## Data availability

- **mini-MIAS** mammograms: Mammographic Image Analysis Society
  (http://peipa.essex.ac.uk/info/mias.html); 322 MLO images, 1024×1024.
- **Pectoral ground-truth masks**: Aliniya, Nicolescu, Nicolescu & Bebis, *J. Imaging* **10**(12):331,
  2024 — released pixel-level pectoral masks for MIAS. Place them in `data/masks/` with filenames
  matching the images (e.g. `mdb021.png`).

## Code availability

This repository is the reference implementation cited in the paper's *Code availability* statement.
It is provided as a worked example; the numbers in the manuscript tables are the targets a full
run reproduces. Fix `seed` in `config.yaml` and record it, together with the exact wave-atom
toolbox version, when reporting results.

## Citation

```bibtex
@article{sarada_waveatom_cyclespin,
  title  = {WaveAtom--CycleSpin: An Integrated Noise-Reduction Framework for Robust
            Pectoral Muscle Segmentation in Mammograms},
  author = {Sarada, Ch. and Swetha, G.},
  year   = {2025}
}
```

## License

MIT — see [LICENSE](LICENSE).
