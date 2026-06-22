"""WaveAtom-CycleSpin pectoral-muscle segmentation: reference implementation.

Modules
-------
preprocess : breast extraction, cropping, orientation (Sec 3.1)
noise      : Gaussian + salt-and-pepper corruption (Sec 3.2)
transforms : wave-atom (MATLAB) / wavelet (PyWavelets) back-ends
shrinkage  : exponential (Eq 7) + soft/hard/garrote/SCAD/sigmoid (ablation)
denoise    : cycle-spinning denoiser (Eqs 8-9)
segment    : hybrid MSER-Hough segmentation (Sec 3.4)
metrics    : Dice/IoU/Sens/Spec/Precision/Accuracy + PSNR/SSIM (Sec 3.5)
pipeline   : end-to-end per-image driver
"""
__version__ = "0.1.0"
