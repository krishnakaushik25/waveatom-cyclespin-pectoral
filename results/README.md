# results/

`run_all.py` writes `per_image_results.csv` here. Two files are shipped as **gold-standard
references** (worked examples, *not* measured) so you can validate the **format and the
distribution** of your real run before trusting it:

| File | Rows | Reproduces |
|---|---|---|
| `per_image_results.example.csv` | 12 | tiny schema sample |
| `per_image_results.reference.csv` | 644 | 322 images × {no-denoise, proposed} → **Table 3** + Fig 5 |
| `per_image_dice_by_method.reference.csv` | 322 | per-image Dice for 11 methods → **Table 4** + **Table 6** |

The reference values are internally exact (`IoU = Dice/(2−Dice)`; `Precision = Dice·Sens/(2·Sens−Dice)`)
and their means/SDs reproduce the manuscript tables; the per-method file is positively correlated
across methods so the paired Wilcoxon (run `python scripts/stats.py
results/per_image_dice_by_method.reference.csv`) reproduces the Table-6 significances.

**M1 gate:** when you run the real pipeline, your `per_image_results.csv` replaces these — the
real per-image numbers should land close to the reference distribution.
