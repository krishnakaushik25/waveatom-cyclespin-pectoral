"""Multiscale transform back-ends with a single interface.

The paper's denoiser uses the **wave-atom** transform (Demanet & Ying, 2007), distributed as the
MATLAB WaveAtom toolbox (waveatom.org). That back-end is bridged here through the MATLAB Engine
API for Python (:class:`WaveAtomTransform`). Because not every user has MATLAB, a pure-Python
**wavelet** back-end (:class:`WaveletTransform`, via PyWavelets) is provided so the pipeline and
the baselines run out of the box; it is also the ``wavelet`` baseline in Tables 2 and 4.

Both expose::

    coeffs = T.forward(image)          # list of 2-D detail subbands (+ approximation last)
    image  = T.inverse(coeffs)         # reconstruction

so :mod:`denoise` can shrink subband coefficients without knowing the back-end.
"""
from __future__ import annotations
import numpy as np


class WaveletTransform:
    """Undecimated-style multiscale wavelet transform via PyWavelets (default, no MATLAB needed)."""

    def __init__(self, wavelet: str = "db4", level: int = 4, mode: str = "periodization"):
        import pywt  # imported lazily so the dependency is optional
        self._pywt = pywt
        self.wavelet, self.level, self.mode = wavelet, level, mode
        self._shapes = None

    def forward(self, image: np.ndarray):
        coeffs = self._pywt.wavedec2(image, self.wavelet, mode=self.mode, level=self.level)
        # flatten to a list of detail subbands; keep the structure to invert
        self._struct = coeffs
        details = []
        for lvl in coeffs[1:]:
            details.extend(lvl)             # (cH, cV, cD) per level
        details.append(coeffs[0])           # approximation last (not thresholded)
        return details

    def inverse(self, details):
        approx = details[-1]
        rebuilt = [approx]
        it = iter(details[:-1])
        for _ in range(self.level):
            rebuilt.append((next(it), next(it), next(it)))
        return self._pywt.waverec2(rebuilt, self.wavelet, mode=self.mode)


class WaveAtomTransform:
    """Wave-atom transform via the MATLAB WaveAtom toolbox (the paper's method).

    Requires MATLAB, the MATLAB Engine API for Python, and the Demanet--Ying toolbox on the MATLAB
    path (functions ``fwa2sym`` / ``iwa2sym`` for the symmetric/shift-invariant frame). Set the
    toolbox version you used in ``config.yaml`` so it is recorded in the Code Availability statement.
    """

    def __init__(self, pat: str = "p", tp: str = "directional"):
        try:
            import matlab.engine
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "MATLAB Engine API for Python not available. Install MATLAB + the WaveAtom toolbox, "
                "or use the WaveletTransform back-end (config: transform.backend = 'wavelet')."
            ) from exc
        self._eng = matlab.engine.start_matlab()
        self.pat, self.tp = pat, tp

    def forward(self, image: np.ndarray):
        import matlab
        c = self._eng.fwa2sym(matlab.double(image.tolist()), self.pat, self.tp)
        # NOTE: the toolbox returns a 4-D coefficient array; adapt unpacking to your toolbox version.
        return np.asarray(c)

    def inverse(self, coeffs):
        import matlab
        img = self._eng.iwa2sym(matlab.double(np.asarray(coeffs).tolist()), self.pat, self.tp)
        return np.asarray(img)


def build_transform(cfg: dict):
    """Factory: ``cfg = {'backend': 'wavelet'|'waveatom', ...}``."""
    backend = cfg.get("backend", "wavelet")
    if backend == "wavelet":
        return WaveletTransform(cfg.get("wavelet", "db4"), cfg.get("level", 4))
    if backend == "waveatom":
        return WaveAtomTransform(cfg.get("pat", "p"), cfg.get("type", "directional"))
    raise ValueError(f"unknown transform backend {backend!r}")
