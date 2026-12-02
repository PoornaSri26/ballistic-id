"""Topography preprocessing: outliers, levelling, band-pass, annulus crop, resample.

Order matters and is the same for real X3P data and for the synthetic arrays:

1. **outlier removal** (sensor spikes / dropout) -- robust z clipping;
2. **levelling** -- remove the best-fit plane (form), otherwise the tilt dominates correlation;
3. **band-pass filter** -- keep the toolmark band, drop roughness below the instrument's
   lateral resolution and form above the texture scale;
4. **annulus crop** -- breech-face data is a ring around the firing-pin aperture; outside it
   is either the aperture (no signal) or the case rim (different entity);
5. **resample** to a fixed grid so every casing is a comparable tensor.

X3P reading is deliberately not implemented: `read_x3p` raises with the exact steps, because a
silent fallback would quietly produce plausible-looking numbers from unlevelled data.
"""

from __future__ import annotations

import numpy as np

from .data import _bilinear


def read_x3p(path: str) -> np.ndarray:
    """Read an X3P topography file into a float height map.

    Requires the `x3p` (Python) or an ISO 5436 reader; X3P is an XML container holding a
    matrix of surface heights in metres plus a feature-type dictionary. Steps:

        pip install x3p            # or read the .x3p zip/XML directly
        surf = x3p.read_x3p(path)  # -> dict with 'surface' (H, W) in metres
        z = surf["surface"] * 1e6  # -> micrometres, then `preprocess_array`

    Refusing instead of guessing keeps `reports/` honest.
    """
    raise NotImplementedError(
        "X3P reading is not bundled. Install the `x3p` package (or parse the XML container), "
        "convert heights to micrometres, then call preprocess_array(). See the docstring."
    )


def clip_outliers(z: np.ndarray, k: float = 4.0) -> np.ndarray:
    med = np.median(z)
    mad = np.median(np.abs(z - med)) + 1e-9
    return np.clip(z, med - k * 1.4826 * mad, med + k * 1.4826 * mad)


def level_plane(z: np.ndarray) -> np.ndarray:
    """Least-squares plane removal; leaves the toolmark texture."""
    h, w = z.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    A = np.stack([np.ones(h * w), xx.ravel(), yy.ravel()], axis=1)
    coeffs, *_ = np.linalg.lstsq(A, z.ravel().astype(np.float64), rcond=None)
    plane = (A @ coeffs).reshape(h, w)
    return (z - plane).astype(np.float32)


def bandpass_gaussian(z: np.ndarray, lo: float = 0.05, hi: float = 0.35) -> np.ndarray:
    """Isotropic band-pass in the Fourier domain (radial frequencies in cycles/pixel)."""
    fy = np.fft.fftfreq(z.shape[0])[:, None]
    fx = np.fft.fftfreq(z.shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    mid, width = (lo + hi) / 2.0, max(1e-6, (hi - lo) / 2.0)
    filt = np.exp(-0.5 * ((r - mid) / width) ** 2)
    out = np.real(np.fft.ifft2(np.fft.fft2(z) * filt))
    return (out - out.mean()).astype(np.float32)


def crop_annulus(z: np.ndarray, inner: float = 0.18, outer: float = 0.95) -> np.ndarray:
    """Keep the breech-face ring; zero the firing-pin aperture and the rim."""
    h, w = z.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.sqrt(((yy - (h - 1) / 2) / (h / 2)) ** 2 + ((xx - (w - 1) / 2) / (w / 2)) ** 2)
    mask = (rr >= inner) & (rr <= outer)
    out = z * mask
    if mask.any():
        out = out - out[mask].mean()
    return out.astype(np.float32)


def resample(z: np.ndarray, size: int) -> np.ndarray:
    h, w = z.shape
    ys = np.linspace(0, h - 1, size)
    xs = np.linspace(0, w - 1, size)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return _bilinear(z, yy, xx).astype(np.float32)


def preprocess_array(z: np.ndarray, size: int = 96) -> np.ndarray:
    """Full chain, then z-score so amplitude differences between scans do not matter."""
    z = clip_outliers(z.astype(np.float32))
    z = level_plane(z)
    z = bandpass_gaussian(z)
    z = crop_annulus(z)
    z = resample(z, size)
    return (z - z.mean()) / (z.std() + 1e-9)
