"""Detector-resolution EO/IR display. Drawing never consumes simulation RNG state.

Optimized for high-resolution staring FPAs (e.g. 512x480) via float32 SIMD math,
ROI-cropped Gaussian PSF/wake/bloom convolutions, and minimal transient buffers.
"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from estimation import SeekerCameraState

FloatArray = NDArray[np.float64]
Float32Array = NDArray[np.float32]


@lru_cache(maxsize=8)
def _grid(w: int, h: int, fov_deg: float) -> tuple[Float32Array, Float32Array, Float32Array]:
    """Pixel-centre rays in rectilinear camera coordinates (float32 for high FPS)."""
    pitch = 2.0 * math.tan(math.radians(fov_deg) * 0.5) / w
    x = ((np.arange(w, dtype=np.float32) + np.float32(0.5 - 0.5 * w)) * np.float32(pitch))
    y = ((np.float32(0.5 * h - 0.5) - np.arange(h, dtype=np.float32)) * np.float32(pitch))[:, None]
    inv_norm = (np.float32(1.0) / np.sqrt(np.float32(1.0) + x * x + y * y)).astype(np.float32, copy=False)
    return x, y, inv_norm


@lru_cache(maxsize=4)
def _fixed_pattern(w: int, h: int) -> Float32Array:
    return np.random.default_rng(42).standard_normal((h, w), dtype=np.float32)


def _gaussian_roi_inplace(arr: Float32Array, sigma: float | tuple[float, float]) -> None:
    """Convolve only the nonzero bounding box (+5 sigma margin) in place."""
    if isinstance(sigma, tuple):
        sy, sx = float(sigma[0]), float(sigma[1])
    else:
        sy = sx = float(sigma)
    if sy <= 0.0 and sx <= 0.0:
        return
    nz_y, nz_x = np.nonzero(arr)
    if nz_y.size == 0:
        return
    h, w = arr.shape
    pad_y = int(math.ceil(4.5 * sy)) + 2
    pad_x = int(math.ceil(4.5 * sx)) + 2
    y0 = max(0, int(nz_y.min()) - pad_y)
    y1 = min(h, int(nz_y.max()) + pad_y + 1)
    x0 = max(0, int(nz_x.min()) - pad_x)
    x1 = min(w, int(nz_x.max()) + pad_x + 1)
    # Fall back to full-frame filter when ROI covers most of the array
    if (y1 - y0) * (x1 - x0) >= (h * w) // 2:
        gaussian_filter(arr, sigma, mode="nearest", output=arr)
    else:
        sub = arr[y0:y1, x0:x1]
        gaussian_filter(sub, sigma, mode="nearest", output=sub)


def detector_frame(
    cam: SeekerCameraState, r_m: FloatArray, r_t: FloatArray, r_earth: float
) -> NDArray[np.uint8]:
    """Render one reproducible, log-compressed image before any HUD overlays.

    Collect photoelectrons and quantize the raw well before subtracting the
    calibrated pedestal. Each pixel has its own photon shot noise.
    """
    w, h = cam.detector_width_px, cam.detector_height_px
    signal = cam.signal
    if signal is None or cam.visibility == "OFF":
        return np.zeros((h, w), dtype=np.uint8)
    x, y, inv_norm = _grid(w, h, cam.fov_deg)

    def ray_cos(direction: FloatArray) -> Float32Array:
        c_ax = np.float32(direction @ cam.camera_axis)
        c_r = np.float32(direction @ cam.cam_right)
        c_u = np.float32(direction @ cam.cam_up)
        out = np.empty((h, w), dtype=np.float32)
        np.add(c_ax, x * c_r, out=out)
        out += y * c_u
        out *= inv_norm
        return out

    r_norm = max(float(np.linalg.norm(r_m)), r_earth)
    limb = np.float32(-math.sqrt(max(0.0, 1.0 - (r_earth / r_norm) ** 2)))
    earth = ray_cos(r_m / r_norm) < limb

    source = np.zeros((h, w), dtype=np.float32)
    if cam.target_in_fov and signal.peak_signal_e > 0.0:
        if cam.fills_aperture:
            source.fill(np.float32(1.0))
        else:
            dr = r_t - r_m
            cosines = ray_cos(dr / max(float(np.linalg.norm(dr)), 1e-9))
            source[cosines >= np.float32(math.cos(cam.geom_ang_radius_rad))] = np.float32(1.0)
            if not source.any():
                # An unresolved or grazing source still illuminates one pixel.
                source.flat[int(cosines.argmax())] = np.float32(1.0)
            if cam.psf_sigma_det_px > 0.0:
                _gaussian_roi_inplace(source, cam.psf_sigma_det_px)
            s_max = float(source.max())
            if s_max > 1e-12:
                source *= np.float32(1.0 / s_max)
            if cam.wake_vector_m is not None and cam.wake_fraction > 0.0:
                # Deposit the linearly fading emission in the detector plane.
                u = (np.arange(96, dtype=np.float64) + 0.5) / 96.0
                points = dr + u[:, None] * cam.wake_vector_m
                depth = points @ cam.camera_axis
                focal = w / (2.0 * math.tan(math.radians(cam.fov_deg) * 0.5))
                scale = focal / np.maximum(depth, 1e-6)
                px = np.floor(0.5 * w + (points @ cam.cam_right) * scale).astype(int)
                py = np.floor(0.5 * h - (points @ cam.cam_up) * scale).astype(int)
                mask = (depth > 0.0) & (px >= 0) & (px < w) & (py >= 0) & (py < h)
                if mask.any():
                    wake = np.zeros((h, w), dtype=np.float32)
                    np.add.at(wake, (py[mask], px[mask]), (2.0 * (1.0 - u[mask]) / u.size).astype(np.float32))
                    _gaussian_roi_inplace(wake, max(0.5, cam.psf_sigma_det_px, 0.18 * cam.detector_diam_px))
                    wf = np.float32(cam.wake_fraction)
                    s_sum = np.float32(float(source.sum()) * cam.wake_fraction)
                    source *= np.float32(1.0 - cam.wake_fraction)
                    source += wake * s_sum
        source *= np.float32(signal.peak_signal_e)

    # Timestamp seeding keeps paused repaints stable and leaves the EKF RNG alone.
    rng = np.random.default_rng(max(0, round(cam.t_cam * 1e6)))
    dome_e = np.float32(signal.dome_e)
    earth_bg = np.float32(signal.dome_e + signal.earth_e)
    sky_bg = np.float32(signal.dome_e + signal.sky_e)
    background = np.where(earth, earth_bg, sky_bg)
    electrons = background + source
    read2 = np.float32(signal.read_noise_e * signal.read_noise_e)
    noise_sigma = np.sqrt(electrons + read2)
    electrons += rng.standard_normal((h, w), dtype=np.float32) * noise_sigma
    if signal.nuc_e != 0.0:
        electrons += _fixed_pattern(w, h) * np.float32(signal.nuc_e)

    full = np.float32(signal.full_scale)
    well = np.float32(signal.full_well_e)
    inv_well = np.float32(1.0 / max(signal.full_well_e, 1.0))
    if float(electrons.max()) > signal.full_well_e:
        excess = np.clip(electrons - well, np.float32(0.0), well)
        _gaussian_roi_inplace(excess, (1.3, 0.6))
        electrons += np.float32(0.12) * excess

    raw = np.rint(np.clip(electrons * inv_well, np.float32(0.0), np.float32(1.0)) * full)
    dc = np.rint(np.minimum(background * inv_well, np.float32(1.0)) * full)
    counts = np.maximum(np.float32(0.0), raw - dc)
    # Low-level pedestal retains the geometric sky/Earth limb in all palettes.
    pedestal = np.where(earth, np.float32(38.0), np.float32(4.0))
    denom = np.log1p(np.maximum(np.float32(1.0), full - dc))
    video = pedestal + (np.float32(255.0) - pedestal) * (np.log1p(counts) / denom)
    video[raw >= full] = np.float32(255.0)
    return np.rint(video).astype(np.uint8)
