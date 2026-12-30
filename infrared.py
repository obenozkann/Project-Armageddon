"""Rectangular detector geometry and an illustrative two-band thermal camera.

The equilibrium temperature is bolometric. Detector inputs below are in-band
irradiances at the entrance pupil, per detector pixel unless stated otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np
from numpy.typing import NDArray

from config import PhysicsConfig, SeekerCameraConfig
from physics import air_velocity_scalars, atmospheric_density, sound_speed_us76

FloatArray = NDArray[np.float64]
_H = 6.62607015e-34
_C = 299792458.0
_K = 1.380649e-23
_BANDS = {"MWIR": (3e-6, 5e-6), "LWIR": (8e-6, 12e-6)}
_nodes, _weights = np.polynomial.legendre.leggauss(12)
_QUAD = tuple(zip((0.5 * (_nodes + 1)).tolist(), (0.5 * _weights).tolist()))


@lru_cache(maxsize=2)
def _planck_terms(band: str) -> tuple[tuple[float, float], ...]:
    if band not in _BANDS:
        raise ValueError("IR band must be MWIR or LWIR")
    lo, hi = _BANDS[band]
    terms = []
    for u, w in _QUAD:
        wavelength = lo + (hi - lo) * u
        terms.append((
            w * (hi - lo) * 2 * math.pi * _H * _C**2 / wavelength**5,
            _H * _C / (_K * wavelength),
        ))
    return tuple(terms)


@lru_cache(maxsize=256)
def band_exitance(temp_k: float, band: str) -> float:
    """Integrate pi times Planck spectral radiance over a rectangular band [W/m²]."""
    return sum(
        a / math.expm1(b / temp_k)
        for a, b in _planck_terms(band) if temp_k > b / 700.0
    )


def path_transmission(
    r_m: FloatArray, dr: FloatArray, distance_m: float, r_earth: float, extinction_km: float,
    low_alt_per_km: float = 0.0,
) -> float:
    """Beer–Lambert transmission along the straight ECI ray over spherical Earth."""
    r2 = float(r_m @ r_m)
    cross = 2.0 * float(r_m @ dr)
    d2 = distance_m * distance_m
    column = haze = 0.0
    for u, w in _QUAD:
        h = math.sqrt(max(0.0, r2 + u * (cross + u * d2))) - r_earth
        column += w * math.exp(-max(h, 0.0) / 12_000.0)
        haze += w * math.exp(-max(h, 0.0) / 2_500.0)
    optical_depth = column / max(extinction_km, 1e-9) + haze * max(0.0, low_alt_per_km)
    return math.exp(-optical_depth * distance_m * 1e-3)


def disk_visibility(
    x: float, y: float, z: float, tx: float, ty: float, radius: float
) -> tuple[bool, bool, bool]:
    """Return overlap, aperture filled, and disk contained for a unit camera ray.

    Compare the angular disk to the *finite* edges of the rectangular pyramid.
    Testing its four side planes alone would admit false positives at corners.
    """
    x, y = abs(x), abs(y)
    sx = (z * tx - x) / math.hypot(1.0, tx)
    sy = (z * ty - y) / math.hypot(1.0, ty)
    margin = min(sx, sy)
    if margin < -math.sin(radius):
        return False, False, False
    if margin >= math.sin(radius):
        return True, False, True
    limit = math.cos(radius)
    corner_norm = math.sqrt(1.0 + tx * tx + ty * ty)
    if (z - x * tx - y * ty) / corner_norm >= limit:
        return True, True, False
    if margin >= 0.0:
        return True, False, False

    # Maximise ray cosine on each near edge. The stationary point is the
    # projection onto its plane, or the shared corner when outside the edge.
    def edge_cos(a: float, b: float, ta: float, tb: float) -> float:
        base = z + a * ta
        scale = 1.0 + ta * ta
        if base > 0 and b * scale <= tb * base:
            return math.hypot(base / math.sqrt(scale), b)
        return (base + b * tb) / corner_norm

    return max(edge_cos(x, y, tx, ty), edge_cos(y, x, ty, tx)) >= limit, False, False


@dataclass(frozen=True)
class IRSignal:
    transmission: float
    dome_temp_k: float
    looking_at_earth: bool
    background_w_m2: float
    dome_w_m2: float
    noise_w_m2: float
    signal_w_m2: float
    snr: float
    bearing_sigma_rad: float
    full_scale: int
    exposure_s: float
    full_well_e: float
    sky_e: float
    earth_e: float
    dome_e: float
    peak_signal_e: float
    read_noise_e: float
    nuc_e: float
    background_saturated: bool
    peak_saturated: bool


def dome_equilibrium_k(
    cfg: SeekerCameraConfig, physics: PhysicsConfig, r_m: FloatArray, v_m: FloatArray,
) -> float:
    """Recovery temperature towards which the window relaxes."""
    if cfg.dome_recovery_factor <= 0.0:
        return cfg.temp_ambient_k
    h = max(0.0, float(np.linalg.norm(r_m)) - physics.r_earth)
    air = air_velocity_scalars(
        *r_m, h, physics.earth_rotation_enabled, physics.wind_enabled, physics.wind_peak_mps
    )
    speed = float(np.linalg.norm(v_m - air))
    sound = sound_speed_us76(h)
    air_k = sound**2 / (1.4 * 287.05287)
    density = atmospheric_density(
        h, physics.rho0, physics.h_scale, physics.atmosphere_model == "us76", physics.density_scale
    )
    # Recovery-temperature proxy. Suppress continuum heating in thin air.
    coupling = min(1.0, math.sqrt(max(0.0, density) / 0.1))
    recovery_k = air_k * (1 + 0.2 * cfg.dome_recovery_factor * (speed / sound)**2)
    return cfg.temp_ambient_k + coupling * max(0.0, recovery_k - cfg.temp_ambient_k)


def detector_signal(
    cfg: SeekerCameraConfig, physics: PhysicsConfig, r_m: FloatArray, v_m: FloatArray,
    dr: FloatArray, distance_m: float, r_earth: float, target_temp_k: float,
    angular_radius: float, ifov: float, dome_k: float | None = None,
) -> IRSignal:
    """Integrate charge, clip to the pixel well, then remove the background."""
    if dome_k is None:
        dome_k = dome_equilibrium_k(cfg, physics, r_m, v_m)
    r_norm = max(float(np.linalg.norm(r_m)), r_earth)
    dome_eps = min(1.0, max(0.0, cfg.dome_emissivity))
    # The ray *beyond* the target determines the background it displaces.
    looking_down = float(r_m @ dr) < -distance_m * math.sqrt(max(0.0, r_norm**2 - r_earth**2))
    bg_exitance = band_exitance(cfg.earth_temp_k if looking_down else cfg.sky_temp_k, cfg.ir_band)
    solid_angle = ifov**2
    background = (1 - dome_eps) * bg_exitance * solid_angle / math.pi
    dome = dome_eps * band_exitance(dome_k, cfg.ir_band) * solid_angle / math.pi
    transmission = path_transmission(
        r_m, dr, distance_m, r_earth, cfg.atmo_extinction_km, cfg.low_alt_extinction_per_km,
    )
    contrast = cfg.emissivity * (band_exitance(target_temp_k, cfg.ir_band) - bg_exitance)
    # Conserve point-source power, capping peak irradiance at a filled pixel.
    area_px = math.pi * math.sin(angular_radius)**2 / solid_angle
    spread = 1.0 + 2.0 * math.pi * (cfg.psf_sigma_rad / ifov)**2
    filling = min(1.0, area_px / spread)
    signal = max(0.0, contrast) * (1 - dome_eps) * transmission * solid_angle * filling / math.pi

    # Integration time can shorten before charge collection. Digital gain
    # cannot recover contrast once the background alone has filled the well.
    exposure = max(cfg.exposure_time_s, 1e-9)
    photon_j = _H * _C / (0.5 * sum(_BANDS[cfg.ir_band]))
    conversion = max(cfg.effective_aperture_m2, 1e-12) / photon_j
    well = max(1.0, cfg.full_well_e)
    if cfg.auto_exposure:
        gated = 0.5 * well / max((background + dome) * conversion, 1e-30)
        exposure = min(exposure, max(gated, cfg.min_exposure_s, 1e-9))
    gain = conversion * exposure
    bg_e = (background + dome) * gain
    signal_e = signal * gain
    usable_e = min(signal_e, max(0.0, well - bg_e))
    scene_gain = (1.0 - dome_eps) * solid_angle * gain / math.pi
    sky_e = band_exitance(cfg.sky_temp_k, cfg.ir_band) * scene_gain
    earth_e = band_exitance(cfg.earth_temp_k, cfg.ir_band) * scene_gain
    full_scale = (1 << max(1, min(24, cfg.detector_bits))) - 1
    nef = cfg.detector_nef_w_m2 * math.sqrt(max(cfg.exposure_ref_s, 1e-9) / exposure)
    read_e = math.hypot(cfg.background_flux_w_m2, nef) * gain
    nuc_e = max(0.0, cfg.dome_nuc_fraction) * dome * gain
    noise_e = math.hypot(math.sqrt(bg_e + usable_e), read_e, nuc_e, well / full_scale / math.sqrt(12))
    noise = noise_e / gain
    snr = usable_e / noise_e
    # Independent pixel quantisation and finite-SNR centroid uncertainty.
    sigma = math.hypot(ifov / math.sqrt(12), cfg.psf_sigma_rad / math.sqrt(max(snr, 1e-12)))
    return IRSignal(
        transmission, dome_k, looking_down, background, dome, noise, signal, snr, sigma,
        full_scale, exposure, well, sky_e, earth_e, dome * gain, signal_e, read_e, nuc_e,
        bg_e >= well, bg_e + signal_e >= well,
    )
