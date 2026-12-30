"""ECI Newtonian gravitation, layered US76/exponential atmosphere, force-mass
and ideal-accel coupled RK4, pad normal-reaction constraint, TVC gimbal cone
limiting on realized thrust, and unified sub-step Hermite event detection.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from config import G0, H_SCALE, MU, OMEGA_EARTH, R_EARTH, RHO0, PhysicsConfig, VehicleConfig

FloatArray = NDArray[np.float64]

EventType = Literal[
    "NONE",
    "PHYSICAL_CONTACT",
    "CLOSEST_APPROACH",
    "ASTEROID_GROUND_IMPACT",
    "KV_GROUND_IMPACT",
]

# US Standard Atmosphere 1976 + Jacchia reference table
_US76_ALT_M: tuple[float, ...] = (
    0.0, 2_000.0, 4_000.0, 6_000.0, 8_000.0, 10_000.0, 11_000.0, 12_500.0,
    15_000.0, 20_000.0, 25_000.0, 30_000.0, 35_000.0, 40_000.0, 45_000.0,
    50_000.0, 60_000.0, 70_000.0, 80_000.0, 90_000.0, 100_000.0, 120_000.0,
    150_000.0, 200_000.0, 300_000.0, 500_000.0,
)
_US76_RHO: tuple[float, ...] = (
    1.2250, 1.0065, 8.1913e-1, 6.5970e-1, 5.2517e-1, 4.1271e-1, 3.6392e-1, 2.8800e-1,
    1.9476e-1, 8.8035e-2, 3.9466e-2, 1.8012e-2, 8.2139e-3, 3.8510e-3, 1.8813e-3,
    9.7752e-4, 2.8832e-4, 7.4243e-5, 1.5700e-5, 3.4160e-6, 5.6040e-7, 2.2220e-8,
    2.0760e-9, 2.5410e-10, 1.9160e-11, 5.2150e-13,
)
_US76_TEMP_K: tuple[float, ...] = (
    288.15, 275.15, 262.17, 249.19, 236.22, 223.25, 216.65, 216.65,
    216.65, 216.65, 221.55, 226.51, 236.51, 250.35, 264.16,
    270.65, 247.02, 219.58, 198.64, 186.87, 195.08, 360.0,
    634.0, 854.0, 976.0, 999.0,
)
_US76_N: int = len(_US76_ALT_M)
_US76_INV_H: tuple[float, ...] = tuple(
    -math.log(_US76_RHO[i + 1] / _US76_RHO[i]) / (_US76_ALT_M[i + 1] - _US76_ALT_M[i])
    for i in range(_US76_N - 1)
)


def _us76_layer(altitude_m: float) -> int:
    """Index of the lower knot, clamped to the table endpoints."""
    if altitude_m <= 0.0:
        return 0
    if altitude_m >= _US76_ALT_M[-1]:
        return _US76_N - 1
    lo = 0
    hi = _US76_N - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if _US76_ALT_M[mid] <= altitude_m:
            lo = mid
        else:
            hi = mid

    return lo


def _us76_temperature(altitude_m: float, i: int) -> float:
    if altitude_m <= 0.0 or i == _US76_N - 1:
        return _US76_TEMP_K[i]
    frac = (altitude_m - _US76_ALT_M[i]) / (_US76_ALT_M[i + 1] - _US76_ALT_M[i])
    return _US76_TEMP_K[i] + frac * (_US76_TEMP_K[i + 1] - _US76_TEMP_K[i])


def _us76_density(altitude_m: float, i: int, density_scale: float) -> float:
    # Continue the final exponential above the table, anchored at its last knot.
    inv_h = _US76_INV_H[-1] if i == _US76_N - 1 else _US76_INV_H[i]
    arg = -(max(altitude_m, -10_000.0) - _US76_ALT_M[i]) * inv_h
    return 0.0 if arg < -700.0 else density_scale * _US76_RHO[i] * math.exp(arg)


def _exponential_density(altitude_m: float, rho0: float, h_scale: float, density_scale: float) -> float:
    arg = -max(altitude_m, -10_000.0) / h_scale
    return 0.0 if arg < -700.0 else density_scale * rho0 * math.exp(arg)


def atmosphere_density_and_scale_height(
    altitude_m: float,
    rho0: float = RHO0,
    h_scale: float = H_SCALE,
    use_us76: bool = False,
    density_scale: float = 1.0,
) -> tuple[float, float]:
    """Return ``(rho [kg/m^3], local_scale_height [m])`` for either model."""
    if not use_us76:
        return _exponential_density(altitude_m, rho0, h_scale, density_scale), h_scale
    i = _us76_layer(altitude_m)
    inv_h = _US76_INV_H[-1] if i == _US76_N - 1 else _US76_INV_H[i]
    return _us76_density(altitude_m, i, density_scale), 1.0 / inv_h


def sound_speed_us76(altitude_m: float) -> float:
    """Compute local speed of sound ``c_s(h) = sqrt(gamma * R * T(h))`` [m/s]."""
    temp_k = _us76_temperature(altitude_m, _us76_layer(altitude_m))
    return math.sqrt(1.4 * 287.05287 * temp_k)


def atmosphere_state_us76_or_exp(
    altitude_m: float,
    rho0: float = RHO0,
    h_scale: float = H_SCALE,
    use_us76: bool = False,
    density_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Return density [kg/m³], pressure [Pa] and sound speed [m/s].

    The US76 model interpolates temperature and log density in the same
    layer. The exponential model assumes an isothermal 288.15 K atmosphere.
    Density scaling also scales pressure and leaves sound speed unchanged.
    """
    if use_us76:
        i = _us76_layer(altitude_m)
        rho = _us76_density(altitude_m, i, density_scale)
        temp_k = _us76_temperature(altitude_m, i)
    else:
        rho = _exponential_density(altitude_m, rho0, h_scale, density_scale)
        temp_k = 288.15
    return rho, rho * 287.05287 * temp_k, math.sqrt(1.4 * 287.05287 * temp_k)


_R_AIR_SPECIFIC: float = 287.05287
_GAMMA_R_AIR: float = 1.4 * _R_AIR_SPECIFIC
_ISO_TEMP_K: float = 288.15
_ISO_SOUND_SPEED: float = math.sqrt(_GAMMA_R_AIR * _ISO_TEMP_K)


def atmosphere_state_scalars(
    altitude_m: float,
    rho0: float = RHO0,
    h_scale: float = H_SCALE,
    use_us76: bool = False,
    density_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Single-pass scalar ``(rho [kg/m^3], pressure [Pa], sound_speed [m/s])``."""
    if not use_us76:
        h = max(altitude_m, -10_000.0)
        arg = -h / h_scale
        if arg < -700.0:
            return 0.0, 0.0, _ISO_SOUND_SPEED
        rho = density_scale * rho0 * math.exp(arg)
        return rho, rho * _R_AIR_SPECIFIC * _ISO_TEMP_K, _ISO_SOUND_SPEED

    if altitude_m <= 0.0:
        h = max(altitude_m, -10_000.0)
        rho = density_scale * _US76_RHO[0] * math.exp(-h * _US76_INV_H[0])
        temp_k = _US76_TEMP_K[0]
        return rho, rho * _R_AIR_SPECIFIC * temp_k, math.sqrt(_GAMMA_R_AIR * temp_k)

    if altitude_m >= _US76_ALT_M[-1]:
        arg = -(altitude_m - _US76_ALT_M[-1]) * _US76_INV_H[-1]
        temp_k = _US76_TEMP_K[-1]
        c_s = math.sqrt(_GAMMA_R_AIR * temp_k)
        if arg < -700.0:
            return 0.0, 0.0, c_s
        rho = density_scale * _US76_RHO[-1] * math.exp(arg)
        return rho, rho * _R_AIR_SPECIFIC * temp_k, c_s

    lo = 0
    hi = _US76_N - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if _US76_ALT_M[mid] <= altitude_m:
            lo = mid
        else:
            hi = mid

    alt_lo = _US76_ALT_M[lo]
    dh = altitude_m - alt_lo
    rho = density_scale * _US76_RHO[lo] * math.exp(-dh * _US76_INV_H[lo])
    frac = dh / (_US76_ALT_M[hi] - alt_lo)
    temp_k = _US76_TEMP_K[lo] + frac * (_US76_TEMP_K[hi] - _US76_TEMP_K[lo])
    return rho, rho * _R_AIR_SPECIFIC * temp_k, math.sqrt(_GAMMA_R_AIR * temp_k)


def kv_cd0_mach(mach: float, base_cd: float) -> float:
    """Smooth analytical slender-body zero-lift drag coefficient ``C_D0(M)``.

    Models subsonic baseline, transonic wave-drag rise near ``M ~= 1.05`` (~3x),
    and supersonic/hypersonic decay back toward ``base_cd``.
    """
    m = mach if mach > 0.0 else 0.0
    dm = (m - 1.05) * (1.0 / 0.22)
    trans = 1.80 * math.exp(-dm * dm) if dm * dm < 60.0 else 0.0
    arg_w = -10.0 * (m - 0.95)
    w_sup = 0.0 if arg_w > 60.0 else (1.0 if arg_w < -60.0 else 1.0 / (1.0 + math.exp(arg_w)))
    m2_m1 = m * m - 1.0
    sup_wave = 0.45 * w_sup / math.sqrt(m2_m1 if m2_m1 > 0.25 else 0.25)
    return base_cd * (0.85 + trans + sup_wave)


def kv_cn_alpha_mach(mach: float, base_cn_slope: float) -> float:
    """Smooth analytical Mach-dependent normal-force slope ``C_N_alpha(M)``."""
    m = mach if mach > 0.0 else 0.0
    m2_m1 = m * m - 1.0
    return base_cn_slope * (1.0 + 0.60 / math.sqrt(m2_m1 if m2_m1 > 0.36 else 0.36))


def ambient_pressure_pa(r: FloatArray, physics: PhysicsConfig) -> float:
    """Ambient nozzle pressure at the current ECI location."""
    return atmosphere_state_scalars(
        float(np.linalg.norm(r)) - physics.r_earth, physics.rho0, physics.h_scale,
        use_us76=physics.atmosphere_model == "us76", density_scale=physics.density_scale,
    )[1]


def altitude_thrust_and_isp(
    t_vac_N: float,
    isp_vac_s: float,
    pressure_pa: float,
    nozzle_exit_area_m2: float,
) -> tuple[float, float]:
    """Altitude-dependent nozzle pressure thrust & Isp (Yanushevsky Eq. 9.1)."""
    if t_vac_N <= 0.0:
        return 0.0, isp_vac_s
    t_eff = t_vac_N - pressure_pa * nozzle_exit_area_m2
    if t_eff <= 0.0:
        return 0.0, 0.0
    return t_eff, isp_vac_s * (t_eff / t_vac_N)


def propulsion_limits(
    mass_kg: float, pressure_pa: float, is_midcourse: bool, force_mass: bool,
    a_mid: float, a_lat: float, a_ax: float,
    thrust_mid: float, thrust_lat: float, thrust_ax: float,
    isp_s: float, vehicle: VehicleConfig | None,
) -> tuple[float, float, float, float]:
    """Common acceleration ceilings (m/s²) and Isp (s) for commands and RK4."""
    if vehicle is not None and vehicle.use_altitude_thrust and is_midcourse and thrust_mid > 0:
        vacuum = thrust_mid
        thrust_mid, isp_s = altitude_thrust_and_isp(
            vacuum, isp_s, pressure_pa, vehicle.effective_nozzle_exit_area_m2
        )
        if not force_mass:
            a_mid *= thrust_mid / vacuum
    if force_mass:
        mass = max(mass_kg, 1.0)
        a_mid = min(a_mid, thrust_mid / mass)
        a_lat = min(a_lat, thrust_lat / mass)
        a_ax = min(a_ax, thrust_ax / mass)
    if vehicle is not None and vehicle.enforce_structural_g_limits:
        a_mid = min(a_mid, vehicle.a_midcourse_struct_max_g * G0)
        a_lat = min(a_lat, vehicle.a_lat_struct_max_g * G0)
    return max(0.0, a_mid), max(0.0, a_lat), max(0.0, a_ax), isp_s


def hybrid_aero_maneuver_max_scalars(
    q_pa: float,
    mach: float,
    mass_kg: float,
    ref_area_m2: float,
    aero_cn_alpha_per_rad: float,
    alpha_max_rad: float,
    q_alpha_limit_pa_rad: float,
    use_mach_aero: bool = False,
) -> tuple[float, float, float]:
    """Return ``(a_aero_max [m/s^2], cn_eff [1/rad], alpha_lim [rad])``."""
    cn_eff = kv_cn_alpha_mach(mach, aero_cn_alpha_per_rad) if use_mach_aero else aero_cn_alpha_per_rad
    if q_pa <= 1e-6 or mass_kg <= 0.0 or ref_area_m2 <= 0.0 or cn_eff <= 0.0:
        return 0.0, cn_eff, alpha_max_rad
    q_lim = q_alpha_limit_pa_rad / (q_pa if q_pa > 1.0 else 1.0)
    alpha_lim = alpha_max_rad if alpha_max_rad < q_lim else q_lim
    if alpha_lim <= 0.0:
        return 0.0, cn_eff, 0.0
    a_aero_max = (0.5 * q_pa * ref_area_m2 * cn_eff * math.sin(2.0 * alpha_lim)) / mass_kg
    return a_aero_max, cn_eff, alpha_lim


def atmospheric_density(
    altitude_m: float,
    rho0: float = RHO0,
    h_scale: float = H_SCALE,
    use_us76: bool = False,
    density_scale: float = 1.0,
) -> float:
    """Compute atmospheric density [kg/m^3] for exponential or US76 model."""
    if use_us76:
        return _us76_density(altitude_m, _us76_layer(altitude_m), density_scale)
    return _exponential_density(altitude_m, rho0, h_scale, density_scale)


def air_velocity_scalars(
    rx: float,
    ry: float,
    rz: float,
    alt_m: float,
    earth_rotation: bool,
    wind_enabled: bool,
    wind_peak_mps: float,
) -> tuple[float, float, float]:
    """Compute local atmospheric air velocity in ECI [m/s] (rotation + jet wind)."""
    wax = 0.0
    way = 0.0
    waz = 0.0
    if earth_rotation:
        wax += -OMEGA_EARTH * ry
        way += OMEGA_EARTH * rx
    if wind_enabled and wind_peak_mps != 0.0 and alt_m < 40_000.0:
        z_norm = (alt_m - 11_000.0) / 4_500.0
        w_mag = wind_peak_mps * math.exp(-0.5 * z_norm * z_norm)
        wax += w_mag
    return wax, way, waz


def air_velocity_jacobian_r(
    r: FloatArray,
    alt_m: float,
    earth_rotation: bool,
    wind_enabled: bool,
    wind_peak_mps: float,
) -> FloatArray:
    """Compute exact 3x3 analytical Jacobian ``d(v_air)/dr`` for EKF covariance."""
    J = np.zeros((3, 3), dtype=np.float64)
    if earth_rotation:
        # d(omega_E x r)/dr = [[0, -w, 0], [w, 0, 0], [0, 0, 0]]
        J[0, 1] -= OMEGA_EARTH
        J[1, 0] += OMEGA_EARTH
    if wind_enabled and wind_peak_mps != 0.0 and alt_m < 40_000.0:
        # w_x(h) = w_peak * exp(-0.5 * ((h - 11000)/4500)^2), dh/dr = u_r^T
        r_mag = max(float(np.linalg.norm(r)), 1.0)
        u_r = r / r_mag
        z_norm = (alt_m - 11_000.0) / 4_500.0
        dw_dh = -wind_peak_mps * (z_norm / 4_500.0) * math.exp(-0.5 * z_norm * z_norm)
        J[0, :] += dw_dh * u_r
    return J


def rotate_eci_point_earth(r: FloatArray, dt: float) -> tuple[FloatArray, FloatArray]:
    """Rotate a surface-fixed point in ECI by ``OMEGA_EARTH * dt`` and return ``(r_new, v_pad)``."""
    theta = OMEGA_EARTH * dt
    c = math.cos(theta)
    s = math.sin(theta)
    rx, ry, rz = float(r[0]), float(r[1]), float(r[2])
    nx = c * rx - s * ry
    ny = s * rx + c * ry
    r_new = np.array([nx, ny, rz], dtype=np.float64)
    v_pad = np.array([-OMEGA_EARTH * ny, OMEGA_EARTH * nx, 0.0], dtype=np.float64)
    return r_new, v_pad


def gravity_accel(r: FloatArray, mu: float = MU) -> FloatArray:
    """Compute 3D ECI Newtonian gravitational acceleration [m/s^2]."""
    rx, ry, rz = float(r[0]), float(r[1]), float(r[2])
    r2 = rx * rx + ry * ry + rz * rz
    r_mag = math.sqrt(r2)
    inv_r3 = -mu / (r2 * r_mag)
    return np.array([inv_r3 * rx, inv_r3 * ry, inv_r3 * rz], dtype=np.float64)


def drag_accel(
    r: FloatArray,
    v: FloatArray,
    beta: float,
    r_earth: float = R_EARTH,
    rho0: float = RHO0,
    h_scale: float = H_SCALE,
    use_us76: bool = False,
    density_scale: float = 1.0,
    earth_rotation: bool = False,
    wind_enabled: bool = False,
    wind_peak_mps: float = 35.0,
) -> FloatArray:
    """Compute 3D atmospheric drag acceleration [m/s^2] using air-relative speed."""
    rx, ry, rz = float(r[0]), float(r[1]), float(r[2])
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    alt = math.sqrt(rx * rx + ry * ry + rz * rz) - r_earth
    rho = atmospheric_density(alt, rho0, h_scale, use_us76=use_us76, density_scale=density_scale)
    if rho == 0.0 or beta <= 0.0:
        return np.zeros(3, dtype=np.float64)
    wax, way, waz = air_velocity_scalars(rx, ry, rz, alt, earth_rotation, wind_enabled, wind_peak_mps)
    vrx = vx - wax
    vry = vy - way
    vrz = vz - waz
    v_mag = math.sqrt(vrx * vrx + vry * vry + vrz * vrz)
    k = -0.5 * rho * v_mag / beta
    return np.array([k * vrx, k * vry, k * vrz], dtype=np.float64)


def env_accel_scalars(
    rx: float,
    ry: float,
    rz: float,
    vx: float,
    vy: float,
    vz: float,
    beta: float,
    mu: float,
    r_earth: float,
    rho0: float,
    h_scale: float,
    drag_enabled: bool,
    use_us76: bool = False,
    density_scale: float = 1.0,
    earth_rotation: bool = False,
    wind_enabled: bool = False,
    wind_peak_mps: float = 35.0,
    body: tuple[float, float, float] | FloatArray | None = None,
    vehicle: VehicleConfig | None = None,
    vehicle_mass_kg: float | None = None,
    ref_area_m2: float | None = None,
    rho_p_cs: tuple[float, float, float] | None = None,
) -> tuple[float, float, float]:
    """Allocation-free scalar kernel for gravity + layered/exponential drag [m/s^2]."""
    r2 = rx * rx + ry * ry + rz * rz
    r_mag = math.sqrt(r2)
    inv_r3 = -mu / (r2 * r_mag)
    ax = inv_r3 * rx
    ay = inv_r3 * ry
    az = inv_r3 * rz

    if drag_enabled and beta > 0.0:
        alt = r_mag - r_earth
        use_mach = (vehicle is not None) and vehicle.use_mach_aero
        if rho_p_cs is not None:
            rho, _, c_s = rho_p_cs
        elif use_mach:
            rho, _, c_s = atmosphere_state_scalars(
                alt, rho0, h_scale, use_us76=use_us76, density_scale=density_scale
            )
        else:
            rho = atmospheric_density(
                alt, rho0, h_scale, use_us76=use_us76, density_scale=density_scale
            )
            c_s = _ISO_SOUND_SPEED
        if rho > 0.0:
            if earth_rotation or wind_enabled:
                wax, way, waz = air_velocity_scalars(
                    rx, ry, rz, alt, earth_rotation, wind_enabled, wind_peak_mps
                )
                vrx = vx - wax
                vry = vy - way
                vrz = vz - waz
            else:
                vrx, vry, vrz = vx, vy, vz
            v_mag = math.sqrt(vrx * vrx + vry * vry + vrz * vrz)
            k = -0.5 * rho * v_mag / beta
            mach = (v_mag / (c_s if c_s > 1.0 else 1.0)) if use_mach else 0.0
            if use_mach and vehicle is not None and vehicle.kv_cd > 1e-6:
                k *= kv_cd0_mach(mach, vehicle.kv_cd) / vehicle.kv_cd
            ax += k * vrx
            ay += k * vry
            az += k * vrz
            if body is not None and vehicle is not None and v_mag > 1.0:
                # Project a body-normal CN = slope * sin(alpha) into wind
                # axes. The lift component carries an extra cos(alpha).
                ux, uy, uz = vrx / v_mag, vry / v_mag, vrz / v_mag
                nx, ny, nz = body
                cosine = max(-1.0, min(1.0, ux * nx + uy * ny + uz * nz))
                mass = vehicle_mass_kg
                if mass is None:
                    mass = vehicle.dry_mass_kg + max(0.0, vehicle.propellant_mass_kg)
                area = vehicle.kv_ref_area_m2 if ref_area_m2 is None else ref_area_m2
                q_pa = 0.5 * rho * v_mag * v_mag
                q_area_mass = q_pa * area / max(mass, 1.0)
                cn_slope = (
                    kv_cn_alpha_mach(mach, vehicle.kv_normal_slope)
                    if use_mach
                    else vehicle.kv_normal_slope
                )
                sin2 = 1.0 - cosine * cosine
                scale_inc = 1.0
                if vehicle.use_hybrid_aero_maneuver and q_pa > 1.0 and sin2 > 1e-12:
                    sin_a = math.sqrt(sin2)
                    q_alpha_lim_rad = vehicle.q_alpha_struct_limit_kpa_deg * 1000.0 * (math.pi / 180.0)
                    alpha_rad = math.asin(min(1.0, sin_a))
                    alpha_cap = min(math.radians(vehicle.alpha_max_deg), q_alpha_lim_rad / q_pa)
                    if alpha_rad > alpha_cap:
                        scale_inc = alpha_cap / alpha_rad
                normal = q_area_mass * cn_slope * cosine * scale_inc
                drag = q_area_mass * vehicle.kv_induced_drag_k * sin2 * (scale_inc * scale_inc)
                ax += normal * (nx - cosine * ux) - drag * ux
                ay += normal * (ny - cosine * uy) - drag * uy
                az += normal * (nz - cosine * uz) - drag * uz

    return ax, ay, az


def total_env_accel(
    r: FloatArray,
    v: FloatArray,
    beta: float,
    physics_cfg: PhysicsConfig,
    drag_enabled: bool = True,
    body: FloatArray | None = None,
    vehicle: VehicleConfig | None = None,
    vehicle_mass_kg: float | None = None,
    ref_area_m2: float | None = None,
) -> FloatArray:
    """Gravity and aerodynamics. Standalone incidence queries default to wet mass."""
    ax, ay, az = env_accel_scalars(
        float(r[0]), float(r[1]), float(r[2]),
        float(v[0]), float(v[1]), float(v[2]),
        beta,
        physics_cfg.mu,
        physics_cfg.r_earth,
        physics_cfg.rho0,
        physics_cfg.h_scale,
        drag_enabled,
        use_us76=(physics_cfg.atmosphere_model == "us76"),
        density_scale=physics_cfg.density_scale,
        earth_rotation=physics_cfg.earth_rotation_enabled,
        wind_enabled=physics_cfg.wind_enabled,
        wind_peak_mps=physics_cfg.wind_peak_mps,
        body=body, vehicle=vehicle, vehicle_mass_kg=vehicle_mass_kg,
        ref_area_m2=ref_area_m2,
    )
    return np.array([ax, ay, az], dtype=np.float64)


def body_incidence_deg(r: FloatArray, v: FloatArray, nose: FloatArray, p: PhysicsConfig) -> float:
    """Unsigned angle between body and air-relative velocity (combined AoA and sideslip)."""
    if p.earth_rotation_enabled or p.wind_enabled:
        h = float(np.linalg.norm(r)) - p.r_earth
        v = v - air_velocity_scalars(*r, h, p.earth_rotation_enabled, p.wind_enabled, p.wind_peak_mps)
    speed = float(np.linalg.norm(v))
    if speed <= 1.0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(v @ nose) / speed))))


def select_timestep(t_go: float, physics_cfg: PhysicsConfig) -> float:
    """Select RK4 step size using Zarchan's endgame refinement rule."""
    if t_go <= physics_cfg.t_go_refine:
        return physics_cfg.dt_fine
    return physics_cfg.dt_coarse


def compute_body_nose_axis_scalars(
    rmx: float,
    rmy: float,
    rmz: float,
    vmx: float,
    vmy: float,
    vmz: float,
    kv_launched: bool = True,
    speed_threshold_mps: float = 1.0,
) -> tuple[float, float, float]:
    """Initial body direction and flight-path reference for the attitude model.

    Points along the inertial velocity vector once airborne above
    ``speed_threshold_mps``, and along the local radial vertical while on pad
    or near-zero speed.
    """
    if kv_launched:
        vmag = math.sqrt(vmx * vmx + vmy * vmy + vmz * vmz)
        if vmag > speed_threshold_mps:
            inv_v = 1.0 / vmag
            return vmx * inv_v, vmy * inv_v, vmz * inv_v
    rmag = max(math.sqrt(rmx * rmx + rmy * rmy + rmz * rmz), 1.0)
    inv_r = 1.0 / rmag
    return rmx * inv_r, rmy * inv_r, rmz * inv_r


def compute_body_nose_axis(
    r_m: FloatArray,
    v_m: FloatArray,
    kv_launched: bool = True,
    speed_threshold_mps: float = 1.0,
) -> FloatArray:
    """Vector wrapper around ``compute_body_nose_axis_scalars``."""
    nx, ny, nz = compute_body_nose_axis_scalars(
        float(r_m[0]), float(r_m[1]), float(r_m[2]),
        float(v_m[0]), float(v_m[1]), float(v_m[2]),
        kv_launched=kv_launched,
        speed_threshold_mps=speed_threshold_mps,
    )
    return np.array([nx, ny, nz], dtype=np.float64)


def hunter_ground_angles(
    r_m: FloatArray, nose: FloatArray, t: float, earth_rotation_enabled: bool,
) -> tuple[float, float | None]:
    """Signed nose elevation and azimuth in degrees in the local ground frame.

    Azimuth starts at the horizontal projection of Earth-fixed +X and increases
    toward +Y at the map center. A vertical nose has no azimuth.
    """
    up = r_m / np.linalg.norm(r_m)
    vertical = float(nose @ up)
    horizontal = nose - vertical * up
    span = float(np.linalg.norm(horizontal))
    elevation = math.degrees(math.atan2(vertical, span))
    if span < 1e-10:
        return elevation, None

    theta = OMEGA_EARTH * t if earth_rotation_enabled else 0.0
    ground_x = np.array([math.cos(theta), math.sin(theta), 0.0])
    local_x = ground_x - float(ground_x @ up) * up
    if np.linalg.norm(local_x) < 1e-10:
        return elevation, None
    local_y = np.cross(up, local_x)
    # Both basis vectors have the same length, which cancels in atan2.
    azimuth = math.degrees(math.atan2(float(horizontal @ local_y), float(horizontal @ local_x)))
    return elevation, azimuth % 360.0


def is_earth_occluded(
    r_obs: FloatArray,
    r_tgt: FloatArray,
    r_earth: float = R_EARTH,
) -> bool:
    """Return True iff the line-of-sight segment ``r_obs -> r_tgt`` intersects Earth."""
    ax, ay, az = float(r_obs[0]), float(r_obs[1]), float(r_obs[2])
    dx = float(r_tgt[0]) - ax
    dy = float(r_tgt[1]) - ay
    dz = float(r_tgt[2]) - az
    len_sq = dx * dx + dy * dy + dz * dz
    if len_sq < 1e-12:
        return False
    s = -(ax * dx + ay * dy + az * dz) / len_sq
    if s <= 0.0:
        s = 0.0
    elif s >= 1.0:
        s = 1.0
    cx = ax + s * dx
    cy = ay + s * dy
    cz = az + s * dz
    r_lim = r_earth - 1.0
    return (cx * cx + cy * cy + cz * cz) < (r_lim * r_lim)


def clamp_cone_scalars(
    ax: float,
    ay: float,
    az: float,
    refx: float,
    refy: float,
    refz: float,
    max_angle_rad: float,
) -> tuple[float, float, float]:
    """Clamp direction of ``(ax, ay, az)`` within ``max_angle_rad`` of unit ``ref``.

    Handles zero magnitude and exact 180-deg antiparallel vectors cleanly without NaN.
    """
    mag = math.sqrt(ax * ax + ay * ay + az * az)
    if mag < 1e-12:
        return 0.0, 0.0, 0.0
    ux, uy, uz = ax / mag, ay / mag, az / mag
    cos_a = ux * refx + uy * refy + uz * refz
    if cos_a >= 1.0:
        return ax, ay, az
    if cos_a < -1.0:
        cos_a = -1.0
    ang = math.acos(cos_a)
    if ang <= max_angle_rad:
        return ax, ay, az

    px = ux - cos_a * refx
    py = uy - cos_a * refy
    pz = uz - cos_a * refz
    p_mag = math.sqrt(px * px + py * py + pz * pz)
    if p_mag < 1e-12:
        # Exact antiparallel: pick deterministic orthogonal axis
        if abs(refz) < 0.9:
            px, py, pz = -refy, refx, 0.0
        else:
            px, py, pz = 0.0, -refz, refy
        p_mag = math.sqrt(px * px + py * py + pz * pz)
    px /= p_mag
    py /= p_mag
    pz /= p_mag
    c = math.cos(max_angle_rad)
    s = math.sin(max_angle_rad)
    return mag * (c * refx + s * px), mag * (c * refy + s * py), mag * (c * refz + s * pz)


def clamp_physical_thrust_scalars_checked(
    ax: float,
    ay: float,
    az: float,
    lx: float,
    ly: float,
    lz: float,
    is_midcourse: bool,
    use_axial: bool,
    a_mid_max: float,
    a_lat_max: float,
    a_ax_max: float,
    propellant_ok: bool,
    enforce_tvc_slew: bool = False,
    tvc_slew_rad: float = 0.2094395,
    vel_ref_x: float = 0.0,
    vel_ref_y: float = 0.0,
    vel_ref_z: float = 1.0,
    has_vel_ref: bool = False,
    has_prev_nozzle: bool = False,
    prev_nx: float = 0.0,
    prev_ny: float = 0.0,
    prev_nz: float = 1.0,
    max_slew_step_rad: float = math.pi,
) -> tuple[float, float, float, bool]:
    """Enforce ALL active physical thrust, axial, lateral, cone, and slew-rate limits jointly.

    Guarantees on the returned vector ``(ox, oy, oz)``:
      - Midcourse: ``||o|| <= a_mid_max``, cone angle ``<= tvc_slew_rad``,
        angular step from ``prev_nozzle`` ``<= max_slew_step_rad``.
      - Terminal: ``|o . L| <= a_ax_lim`` (exact ``0.0`` if ``use_axial=False``),
        ``||o_perp|| <= a_lat_max``, cone angle ``<= tvc_slew_rad``, and
        angular step from ``prev_nozzle`` ``<= max_slew_step_rad``.
      - Returns ``infeasible = True`` and ``(0, 0, 0)`` if the active constraints
        have an empty nonzero intersection (e.g., ``use_axial=False`` when the
        TVC cone around ``vel_ref`` does not intersect the plane ``perp L``).
    """
    if not propellant_ok:
        return 0.0, 0.0, 0.0, False

    def _apply_cone_and_rate(vx: float, vy: float, vz: float) -> tuple[float, float, float]:
        # 1. Hard mechanical gimbal stop around body nose reference
        cx, cy, cz = clamp_cone_scalars(vx, vy, vz, vel_ref_x, vel_ref_y, vel_ref_z, tvc_slew_rad)
        # 2. Nozzle angular slew-rate limit relative to previous nozzle direction
        if has_prev_nozzle and max_slew_step_rad < math.pi - 1e-9:
            cmag = math.sqrt(cx * cx + cy * cy + cz * cz)
            if cmag < 1e-12:
                return 0.0, 0.0, 0.0
            # Anchor previous nozzle inside current body mechanical stop (geodesic convexity of cap)
            pnx, pny, pnz = clamp_cone_scalars(
                prev_nx, prev_ny, prev_nz, vel_ref_x, vel_ref_y, vel_ref_z, tvc_slew_rad
            )
            pmag = math.sqrt(pnx * pnx + pny * pny + pnz * pnz)
            if pmag > 1e-12:
                pnx /= pmag
                pny /= pmag
                pnz /= pmag
                cx, cy, cz = clamp_cone_scalars(cx, cy, cz, pnx, pny, pnz, max(0.0, max_slew_step_rad))
        return cx, cy, cz

    if is_midcourse:
        mag = math.sqrt(ax * ax + ay * ay + az * az)
        if mag < 1e-12:
            return 0.0, 0.0, 0.0, False
        if mag > a_mid_max:
            s = a_mid_max / mag
            ax, ay, az = ax * s, ay * s, az * s
        if enforce_tvc_slew and has_vel_ref:
            ax, ay, az = _apply_cone_and_rate(ax, ay, az)
        return ax, ay, az, False

    # Terminal / rendezvous: decompose along LOS unit vector (lx, ly, lz)
    a_ax_lim = a_ax_max if use_axial else 0.0
    a_ax = ax * lx + ay * ly + az * lz
    latx = ax - a_ax * lx
    laty = ay - a_ax * ly
    latz = az - a_ax * lz
    lat_mag = math.sqrt(latx * latx + laty * laty + latz * latz)
    if lat_mag > a_lat_max and lat_mag > 0.0:
        s = a_lat_max / lat_mag
        latx *= s
        laty *= s
        latz *= s

    if use_axial:
        if a_ax > a_ax_max:
            a_ax = a_ax_max
        elif a_ax < -a_ax_max:
            a_ax = -a_ax_max
    else:
        a_ax = 0.0

    ox = latx + a_ax * lx
    oy = laty + a_ax * ly
    oz = latz + a_ax * lz
    o_mag = math.sqrt(ox * ox + oy * oy + oz * oz)
    if o_mag < 1e-12:
        return 0.0, 0.0, 0.0, False

    if not (enforce_tvc_slew and has_vel_ref):
        return ox, oy, oz, False

    # Apply mechanical cone + slew-rate limit
    cx, cy, cz = _apply_cone_and_rate(ox, oy, oz)
    c_mag = math.sqrt(cx * cx + cy * cy + cz * cz)
    if c_mag < 1e-12:
        return 0.0, 0.0, 0.0, False

    ux, uy, uz = cx / c_mag, cy / c_mag, cz / c_mag
    u_ax = ux * lx + uy * ly + uz * lz
    abs_u_ax = abs(u_ax)

    # If axial limit is violated (including strict zero axial when use_axial=False),
    # solve joint intersection of cone C_V(tvc_slew_rad) with axial slab |u . L| <= a_ax_lim
    if not use_axial and abs_u_ax > 1e-9:
        cos_vl = vel_ref_x * lx + vel_ref_y * ly + vel_ref_z * lz
        sin_theta = math.sin(tvc_slew_rad)
        if abs(cos_vl) > sin_theta + 1e-12:
            # Entire cone sits strictly off the zero-axial plane -> no nonzero feasible thrust!
            return 0.0, 0.0, 0.0, True

        # Zero-axial plane intersects the cone along an arc centered on v_perp
        vpx = vel_ref_x - cos_vl * lx
        vpy = vel_ref_y - cos_vl * ly
        vpz = vel_ref_z - cos_vl * lz
        vp_mag = math.sqrt(vpx * vpx + vpy * vpy + vpz * vpz)
        if vp_mag < 1e-12:
            return 0.0, 0.0, 0.0, True
        vpx /= vp_mag
        vpy /= vp_mag
        vpz /= vp_mag

        cos_arc = max(-1.0, min(1.0, math.cos(tvc_slew_rad) / vp_mag))
        max_arc_rad = math.acos(cos_arc)

        # Project desired lateral direction onto feasible zero-axial arc inside cone
        if lat_mag > 1e-12:
            dx, dy, dz = latx / lat_mag, laty / lat_mag, latz / lat_mag
        else:
            dx, dy, dz = vpx, vpy, vpz
        fx, fy, fz = clamp_cone_scalars(dx, dy, dz, vpx, vpy, vpz, max_arc_rad)
        # Re-orthogonalize numerically against L
        f_ax = fx * lx + fy * ly + fz * lz
        fx -= f_ax * lx
        fy -= f_ax * ly
        fz -= f_ax * lz
        f_mag = math.sqrt(fx * fx + fy * fy + fz * fz)
        if f_mag < 1e-12:
            return 0.0, 0.0, 0.0, True
        ux, uy, uz = fx / f_mag, fy / f_mag, fz / f_mag

        # Verify angular slew-rate feasibility if enabled
        if has_prev_nozzle and max_slew_step_rad < math.pi - 1e-9:
            pnx, pny, pnz = clamp_cone_scalars(
                prev_nx, prev_ny, prev_nz, vel_ref_x, vel_ref_y, vel_ref_z, tvc_slew_rad
            )
            pmag = math.sqrt(pnx * pnx + pny * pny + pnz * pnz)
            if pmag > 1e-12:
                pnx /= pmag
                pny /= pmag
                pnz /= pmag
                cos_step = max(-1.0, min(1.0, ux * pnx + uy * pny + uz * pnz))
                if math.acos(cos_step) > max_slew_step_rad + 1e-9:
                    # Nozzle cannot reach zero-axial plane within this step
                    return 0.0, 0.0, 0.0, True

        u_ax = 0.0
        abs_u_ax = 0.0

    # Joint magnitude scaling on final feasible unit direction (u_x, u_y, u_z)
    # Guarantees |o . L| <= a_ax_lim AND ||o_perp|| <= a_lat_max WITHOUT altering cone angle!
    u_lat = math.sqrt(max(0.0, 1.0 - abs_u_ax * abs_u_ax))
    m_lim = c_mag
    if abs_u_ax > 1e-12:
        ax_cap = a_ax_lim / abs_u_ax
        if ax_cap < m_lim:
            m_lim = ax_cap
    if u_lat > 1e-12:
        lat_cap = a_lat_max / u_lat
        if lat_cap < m_lim:
            m_lim = lat_cap
    if m_lim <= 1e-12:
        return 0.0, 0.0, 0.0, (not use_axial)
    return m_lim * ux, m_lim * uy, m_lim * uz, False


def clamp_physical_thrust_scalars(
    ax: float,
    ay: float,
    az: float,
    lx: float,
    ly: float,
    lz: float,
    is_midcourse: bool,
    use_axial: bool,
    a_mid_max: float,
    a_lat_max: float,
    a_ax_max: float,
    propellant_ok: bool,
    enforce_tvc_slew: bool = False,
    tvc_slew_rad: float = 0.2094395,
    vel_ref_x: float = 0.0,
    vel_ref_y: float = 0.0,
    vel_ref_z: float = 1.0,
    has_vel_ref: bool = False,
    has_prev_nozzle: bool = False,
    prev_nx: float = 0.0,
    prev_ny: float = 0.0,
    prev_nz: float = 1.0,
    max_slew_step_rad: float = math.pi,
) -> tuple[float, float, float]:
    """Enforce physical thruster limits & TVC gimbal cone identically in EOM and telemetry."""
    ox, oy, oz, _ = clamp_physical_thrust_scalars_checked(
        ax, ay, az, lx, ly, lz,
        is_midcourse, use_axial, a_mid_max, a_lat_max, a_ax_max,
        propellant_ok, enforce_tvc_slew, tvc_slew_rad,
        vel_ref_x, vel_ref_y, vel_ref_z, has_vel_ref,
        has_prev_nozzle, prev_nx, prev_ny, prev_nz, max_slew_step_rad,
    )
    return ox, oy, oz


def rk4_step_body_scalars(
    rx: float,
    ry: float,
    rz: float,
    vx: float,
    vy: float,
    vz: float,
    beta: float,
    dt: float,
    mu: float,
    r_earth: float,
    rho0: float,
    h_scale: float,
    drag_enabled: bool,
    a_ext_x: float = 0.0,
    a_ext_y: float = 0.0,
    a_ext_z: float = 0.0,
    use_us76: bool = False,
    density_scale: float = 1.0,
    earth_rotation: bool = False,
    wind_enabled: bool = False,
    wind_peak_mps: float = 35.0,
) -> tuple[float, float, float, float, float, float]:
    """Single allocation-free 4th-order Runge-Kutta step for one 3D body."""
    half = 0.5 * dt
    sixth = dt / 6.0

    k1ax, k1ay, k1az = env_accel_scalars(
        rx, ry, rz, vx, vy, vz, beta, mu, r_earth, rho0, h_scale, drag_enabled,
        use_us76, density_scale, earth_rotation, wind_enabled, wind_peak_mps,
    )
    k1ax += a_ext_x
    k1ay += a_ext_y
    k1az += a_ext_z
    k1rx, k1ry, k1rz = vx, vy, vz

    r2x = rx + half * k1rx
    r2y = ry + half * k1ry
    r2z = rz + half * k1rz
    v2x = vx + half * k1ax
    v2y = vy + half * k1ay
    v2z = vz + half * k1az
    k2ax, k2ay, k2az = env_accel_scalars(
        r2x, r2y, r2z, v2x, v2y, v2z, beta, mu, r_earth, rho0, h_scale, drag_enabled,
        use_us76, density_scale, earth_rotation, wind_enabled, wind_peak_mps,
    )
    k2ax += a_ext_x
    k2ay += a_ext_y
    k2az += a_ext_z
    k2rx, k2ry, k2rz = v2x, v2y, v2z

    r3x = rx + half * k2rx
    r3y = ry + half * k2ry
    r3z = rz + half * k2rz
    v3x = vx + half * k2ax
    v3y = vy + half * k2ay
    v3z = vz + half * k2az
    k3ax, k3ay, k3az = env_accel_scalars(
        r3x, r3y, r3z, v3x, v3y, v3z, beta, mu, r_earth, rho0, h_scale, drag_enabled,
        use_us76, density_scale, earth_rotation, wind_enabled, wind_peak_mps,
    )
    k3ax += a_ext_x
    k3ay += a_ext_y
    k3az += a_ext_z
    k3rx, k3ry, k3rz = v3x, v3y, v3z

    r4x = rx + dt * k3rx
    r4y = ry + dt * k3ry
    r4z = rz + dt * k3rz
    v4x = vx + dt * k3ax
    v4y = vy + dt * k3ay
    v4z = vz + dt * k3az
    k4ax, k4ay, k4az = env_accel_scalars(
        r4x, r4y, r4z, v4x, v4y, v4z, beta, mu, r_earth, rho0, h_scale, drag_enabled,
        use_us76, density_scale, earth_rotation, wind_enabled, wind_peak_mps,
    )
    k4ax += a_ext_x
    k4ay += a_ext_y
    k4az += a_ext_z
    k4rx, k4ry, k4rz = v4x, v4y, v4z

    nx = rx + sixth * (k1rx + 2.0 * (k2rx + k3rx) + k4rx)
    ny = ry + sixth * (k1ry + 2.0 * (k2ry + k3ry) + k4ry)
    nz = rz + sixth * (k1rz + 2.0 * (k2rz + k3rz) + k4rz)
    nvx = vx + sixth * (k1ax + 2.0 * (k2ax + k3ax) + k4ax)
    nvy = vy + sixth * (k1ay + 2.0 * (k2ay + k3ay) + k4ay)
    nvz = vz + sixth * (k1az + 2.0 * (k2az + k3az) + k4az)
    return nx, ny, nz, nvx, nvy, nvz


def rk4_step_body(
    r: FloatArray,
    v: FloatArray,
    beta: float,
    dt: float,
    physics_cfg: PhysicsConfig,
    drag_enabled: bool = True,
    a_ext: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Advance one 3D body forward by ``dt`` using 4th-order Runge-Kutta."""
    ex = 0.0 if a_ext is None else float(a_ext[0])
    ey = 0.0 if a_ext is None else float(a_ext[1])
    ez = 0.0 if a_ext is None else float(a_ext[2])
    nx, ny, nz, nvx, nvy, nvz = rk4_step_body_scalars(
        float(r[0]), float(r[1]), float(r[2]),
        float(v[0]), float(v[1]), float(v[2]),
        beta, dt,
        physics_cfg.mu, physics_cfg.r_earth, physics_cfg.rho0, physics_cfg.h_scale,
        drag_enabled, ex, ey, ez,
        use_us76=(physics_cfg.atmosphere_model == "us76"),
        density_scale=physics_cfg.density_scale,
        earth_rotation=physics_cfg.earth_rotation_enabled,
        wind_enabled=physics_cfg.wind_enabled,
        wind_peak_mps=physics_cfg.wind_peak_mps,
    )
    return (
        np.array([nx, ny, nz], dtype=np.float64),
        np.array([nvx, nvy, nvz], dtype=np.float64),
    )


def _asteroid_stage_accel_and_dm(
    rx: float,
    ry: float,
    rz: float,
    vx: float,
    vy: float,
    vz: float,
    m_ast: float,
    beta_init: float,
    ast_mass0: float,
    ast_area0: float,
    ast_density: float,
    ast_cd: float,
    use_physical_beta: bool,
    ablation_enabled: bool,
    ast_ch: float,
    ast_q_abl: float,
    mu: float,
    r_earth: float,
    rho0: float,
    h_scale: float,
    drag_enabled: bool,
    use_us76: bool,
    density_scale: float,
    earth_rotation: bool,
    wind_enabled: bool,
    wind_peak_mps: float,
) -> tuple[float, float, float, float]:
    """Compute coupled asteroid gravity, air-relative drag, and mass-ablation rate ``dm/dt``."""
    r2 = rx * rx + ry * ry + rz * rz
    r_mag = math.sqrt(r2)
    r_safe = r_mag if r_mag > 1.0 else 1.0
    g_fac = -mu / (r_safe * r_safe * r_safe)
    ax = g_fac * rx
    ay = g_fac * ry
    az = g_fac * rz

    if not drag_enabled:
        return ax, ay, az, 0.0

    alt = r_safe - r_earth
    rho = atmospheric_density(
        alt, rho0, h_scale, use_us76=use_us76, density_scale=density_scale
    )
    if rho <= 0.0:
        return ax, ay, az, 0.0

    if earth_rotation or wind_enabled:
        wax, way, waz = air_velocity_scalars(
            rx, ry, rz, alt, earth_rotation, wind_enabled, wind_peak_mps
        )
        vrx = vx - wax
        vry = vy - way
        vrz = vz - waz
    else:
        vrx, vry, vrz = vx, vy, vz

    v_air = math.sqrt(vrx * vrx + vry * vry + vrz * vrz)
    if v_air <= 1e-12:
        return ax, ay, az, 0.0

    m_safe = m_ast if m_ast > 1.0 else 1.0
    if ablation_enabled:
        r_ast = ((3.0 * m_safe) / (4.0 * math.pi * max(ast_density, 1.0))) ** (1.0 / 3.0)
        area_ast = math.pi * r_ast * r_ast
        if use_physical_beta and ast_cd > 0.0:
            beta_stage = m_safe / (ast_cd * max(area_ast, 1e-4))
        else:
            m_rat = m_safe / max(ast_mass0, 1.0)
            a_rat = max(area_ast, 1e-4) / max(ast_area0, 1e-4)
            beta_stage = max(10.0, beta_init * (m_rat / a_rat))
        dm_dt = (
            -(0.5 * ast_ch * rho * area_ast * (v_air * v_air * v_air) / max(ast_q_abl, 1e3))
            if m_ast > 1.0
            else 0.0
        )
    else:
        beta_stage = beta_init
        dm_dt = 0.0

    d_fac = -(0.5 * rho * v_air) / max(beta_stage, 1e-6)
    return ax + d_fac * vrx, ay + d_fac * vry, az + d_fac * vrz, dm_dt


def rk4_step_asteroid_scalars(
    rx: float,
    ry: float,
    rz: float,
    vx: float,
    vy: float,
    vz: float,
    m_ast: float,
    beta_init: float,
    ast_mass0: float,
    ast_area0: float,
    ast_density: float,
    ast_cd: float,
    use_physical_beta: bool,
    ablation_enabled: bool,
    ast_ch: float,
    ast_q_abl: float,
    dt: float,
    mu: float,
    r_earth: float,
    rho0: float,
    h_scale: float,
    drag_enabled: bool,
    a_ext_x: float = 0.0,
    a_ext_y: float = 0.0,
    a_ext_z: float = 0.0,
    use_us76: bool = False,
    density_scale: float = 1.0,
    earth_rotation: bool = False,
    wind_enabled: bool = False,
    wind_peak_mps: float = 35.0,
) -> tuple[float, float, float, float, float, float, float]:
    """Coupled 4th-order RK4 step integrating asteroid ``(r, v, mass)`` simultaneously."""
    half = 0.5 * dt
    sixth = dt / 6.0

    def _ev(_rx: float, _ry: float, _rz: float, _vx: float, _vy: float, _vz: float, _m: float) -> tuple[float, float, float, float]:
        ax, ay, az, dm = _asteroid_stage_accel_and_dm(
            _rx, _ry, _rz, _vx, _vy, _vz, _m,
            beta_init, ast_mass0, ast_area0, ast_density, ast_cd,
            use_physical_beta, ablation_enabled, ast_ch, ast_q_abl,
            mu, r_earth, rho0, h_scale, drag_enabled,
            use_us76, density_scale, earth_rotation, wind_enabled, wind_peak_mps,
        )
        return ax + a_ext_x, ay + a_ext_y, az + a_ext_z, dm

    k1ax, k1ay, k1az, k1m = _ev(rx, ry, rz, vx, vy, vz, m_ast)
    k1rx, k1ry, k1rz = vx, vy, vz

    m2 = max(1.0, m_ast + half * k1m)
    k2ax, k2ay, k2az, k2m = _ev(
        rx + half * k1rx, ry + half * k1ry, rz + half * k1rz,
        vx + half * k1ax, vy + half * k1ay, vz + half * k1az, m2,
    )
    k2rx, k2ry, k2rz = vx + half * k1ax, vy + half * k1ay, vz + half * k1az

    m3 = max(1.0, m_ast + half * k2m)
    k3ax, k3ay, k3az, k3m = _ev(
        rx + half * k2rx, ry + half * k2ry, rz + half * k2rz,
        vx + half * k2ax, vy + half * k2ay, vz + half * k2az, m3,
    )
    k3rx, k3ry, k3rz = vx + half * k2ax, vy + half * k2ay, vz + half * k2az

    m4 = max(1.0, m_ast + dt * k3m)
    k4ax, k4ay, k4az, k4m = _ev(
        rx + dt * k3rx, ry + dt * k3ry, rz + dt * k3rz,
        vx + dt * k3ax, vy + dt * k3ay, vz + dt * k3az, m4,
    )
    k4rx, k4ry, k4rz = vx + dt * k3ax, vy + dt * k3ay, vz + dt * k3az

    nx = rx + sixth * (k1rx + 2.0 * (k2rx + k3rx) + k4rx)
    ny = ry + sixth * (k1ry + 2.0 * (k2ry + k3ry) + k4ry)
    nz = rz + sixth * (k1rz + 2.0 * (k2rz + k3rz) + k4rz)
    nvx = vx + sixth * (k1ax + 2.0 * (k2ax + k3ax) + k4ax)
    nvy = vy + sixth * (k1ay + 2.0 * (k2ay + k3ay) + k4ay)
    nvz = vz + sixth * (k1az + 2.0 * (k2az + k3az) + k4az)
    nm = max(1.0, m_ast + sixth * (k1m + 2.0 * (k2m + k3m) + k4m))
    return nx, ny, nz, nvx, nvy, nvz, nm


@dataclass(frozen=True)
class BodyTurn:
    """Rate-limited first-order rotation towards a held unit direction, without roll."""

    nose: FloatArray
    goal: FloatArray
    tau_s: float
    rate_rad_s: float

    def at(self, dt: float, nozzle: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Transport the previous nozzle with the body before applying gimbal slew."""
        error = math.acos(max(-1.0, min(1.0, float(self.nose @ self.goal))))
        step = min(error * -math.expm1(-dt / max(self.tau_s, 1e-9)), max(0.0, self.rate_rad_s) * dt)
        if step < 1e-12:
            return self.nose, nozzle
        nose = np.array(clamp_cone_scalars(*self.goal, *self.nose, step))
        # Minimal rotation applied to the nozzle using the two unit axes.
        bisector = self.nose + nose
        if float(bisector @ bisector) < 1e-12:
            return nose, -nozzle
        moved = nozzle - float(nozzle @ bisector) / (1.0 + float(self.nose @ nose)) * bisector
        moved += 2 * float(nozzle @ self.nose) * nose
        return nose, moved


def rk4_step_coupled(
    r_t: FloatArray,
    v_t: FloatArray,
    beta_t: float,
    target_drag: bool,
    a_t_man: FloatArray,
    r_m: FloatArray,
    v_m: FloatArray,
    beta_m: float,
    kv_drag: bool,
    a_f: FloatArray,
    a_m_act: FloatArray,
    j_m_act: FloatArray,
    a_cmd_lim: FloatArray,
    tau_seeker: float,
    omega_m: float,
    zeta: float,
    dt: float,
    physics_cfg: PhysicsConfig,
    los_unit: FloatArray | None = None,
    is_midcourse: bool = False,
    use_axial: bool = True,
    a_mid_max: float = 1e9,
    a_lat_max: float = 1e9,
    a_ax_max: float = 1e9,
    propellant_ok: bool = True,
    # Force-mass propulsion & dynamic aero extensions
    force_mass_mode: bool = False,
    kv_mass_kg: float = 770.0,
    kv_dry_mass_kg: float = 120.0,
    kv_isp_s: float = 300.0,
    max_mid_thrust_N: float = 215_000.0,
    max_lat_thrust_N: float = 95_000.0,
    max_ax_thrust_N: float = 20_000.0,
    use_mass_drag: bool = False,
    kv_cd_area: float = 0.02,
    enforce_tvc_slew: bool = False,
    tvc_slew_rad: float = 0.2094395,
    on_pad_constraint: bool = False,
    prev_nozzle_dir: FloatArray | None = None,
    tvc_slew_rate_rad_s: float = 2.0943951,
    track_propellant_mass: bool = True,
    # Coupled 4th-order asteroid thermal mass ablation parameters
    ast_ablation: bool = False,
    ast_mass_kg: float = 1.0e5,
    ast_mass0_kg: float = 1.0e5,
    ast_area0_m2: float = 1.0,
    ast_density_kg_m3: float = 3300.0,
    ast_cd: float = 1.0,
    ast_use_physical_beta: bool = False,
    ast_ch: float = 0.05,
    ast_q_abl: float = 8.0e6,
    ast_beta_init: float | None = None,
    boost_turn: BodyTurn | None = None,
    vehicle: VehicleConfig | None = None,
    rail_axis: FloatArray | None = None,
    kv_ref_area_m2: float | None = None,
) -> tuple[
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    FloatArray,
    float,
    float,
    float,
    bool,
    float,
]:
    """Coupled 4th-order RK4 step for target, KV kinematics, mass, and 3rd-order FCS.

    Supports both ``ideal_accel`` and ``force_mass`` (thrust force [N] divided
    by instantaneous vehicle mass ``m(t)`` with live mass-flow ODE and
    mass-dependent aerodynamic drag ``beta_m(t) = m(t)/(Cd*A_ref)``).
    Enforces identical physical limits & TVC cone constraints in every RK4 stage.

    Returns:
        ``(new_rt, new_vt, new_rm, new_vm, new_af, new_am, new_jm,
           a_phys_end, dv_actual_step, new_mass_kg, impulse_Ns_step, lifted_off)``.
    """
    mu = physics_cfg.mu
    r_e = physics_cfg.r_earth
    rho0 = physics_cfg.rho0
    hs = physics_cfg.h_scale
    use_us76 = physics_cfg.atmosphere_model == "us76"
    d_scale = physics_cfg.density_scale
    rot = physics_cfg.earth_rotation_enabled
    wind = physics_cfg.wind_enabled
    w_peak = physics_cfg.wind_peak_mps

    inv_tau = 1.0 / max(tau_seeker, 1e-6)
    w2 = omega_m * omega_m
    two_zw = 2.0 * zeta * omega_m

    # Pre-hoist optional high-realism scalar flags & constants outside RK4 stages
    _sqrt = math.sqrt
    _sin = math.sin
    use_mach_aero = (vehicle is not None) and vehicle.use_mach_aero
    kv_norm_slope = vehicle.kv_normal_slope if vehicle is not None else 1.0
    kv_ind_drag_k = vehicle.kv_induced_drag_k if vehicle is not None else 0.5
    use_alt_thrust = (vehicle is not None) and vehicle.use_altitude_thrust

    def _limits(mass: float, pressure: float) -> tuple[float, float, float, float]:
        return propulsion_limits(
            mass, pressure, is_midcourse, force_mass_mode,
            a_mid_max, a_lat_max, a_ax_max,
            max_mid_thrust_N, max_lat_thrust_N, max_ax_thrust_N, kv_isp_s, vehicle,
        )

    use_hybrid_aero = (vehicle is not None) and vehicle.use_hybrid_aero_maneuver
    aero_cn_base = vehicle.aero_cn_alpha_per_rad if (use_hybrid_aero and vehicle is not None) else 0.0
    alpha_max_rad = math.radians(vehicle.alpha_max_deg) if (use_hybrid_aero and vehicle is not None) else 0.0
    q_alpha_lim_pa_rad = (
        vehicle.q_alpha_struct_limit_kpa_deg * 1000.0 * (math.pi / 180.0)
        if (use_hybrid_aero and vehicle is not None)
        else 1e18
    )
    aero_k_ind = vehicle.aero_induced_drag_factor if (use_hybrid_aero and vehicle is not None) else 0.0
    use_rhp_zero = (vehicle is not None) and vehicle.use_airframe_rhp_zero
    wz_ref2 = (vehicle.omega_z_ref_rad_s * vehicle.omega_z_ref_rad_s) if (use_rhp_zero and vehicle is not None) else 625.0
    wz_min2 = (vehicle.omega_z_min_rad_s * vehicle.omega_z_min_rad_s) if (use_rhp_zero and vehicle is not None) else 64.0
    inv_q_ref = (1.0 / max(vehicle.q_ref_pa, 1.0)) if (use_rhp_zero and vehicle is not None) else 1e-5
    ref_area_m2 = (
        kv_ref_area_m2
        if kv_ref_area_m2 is not None
        else (vehicle.kv_ref_area_m2 if vehicle is not None else 0.08)
    )
    need_atmo_state = use_mach_aero or use_alt_thrust or use_hybrid_aero or use_rhp_zero

    lx, ly, lz = (
        (float(los_unit[0]), float(los_unit[1]), float(los_unit[2]))
        if los_unit is not None
        else (1.0, 0.0, 0.0)
    )

    half = 0.5 * dt
    sixth = dt / 6.0

    rtx, rty, rtz = float(r_t[0]), float(r_t[1]), float(r_t[2])
    vtx, vty, vtz = float(v_t[0]), float(v_t[1]), float(v_t[2])
    atmx, atmy, atmz = float(a_t_man[0]), float(a_t_man[1]), float(a_t_man[2])
    beta_ast_base = beta_t if ast_beta_init is None else ast_beta_init

    rmx, rmy, rmz = float(r_m[0]), float(r_m[1]), float(r_m[2])
    vmx, vmy, vmz = float(v_m[0]), float(v_m[1]), float(v_m[2])

    afx, afy, afz = float(a_f[0]), float(a_f[1]), float(a_f[2])
    amx, amy, amz = float(a_m_act[0]), float(a_m_act[1]), float(a_m_act[2])
    jmx, jmy, jmz = float(j_m_act[0]), float(j_m_act[1]), float(j_m_act[2])
    acx, acy, acz = float(a_cmd_lim[0]), float(a_cmd_lim[1]), float(a_cmd_lim[2])

    # Only the main booster uses the gimbal. Terminal lateral and axial
    # thrusters have independent bounds and share the remaining mass budget.
    # Body attitude still affects aerodynamics after booster cutoff.
    model_attitude = enforce_tvc_slew
    enforce_tvc_slew = model_attitude and is_midcourse
    vref_x, vref_y, vref_z = compute_body_nose_axis_scalars(
        rmx, rmy, rmz, vmx, vmy, vmz, kv_launched=(not on_pad_constraint), speed_threshold_mps=1.0
    )
    if on_pad_constraint and boost_turn is not None:
        # A stationary vehicle is constrained to its rail until liftoff.
        vref_x, vref_y, vref_z = boost_turn.nose
    has_vref = True

    has_prev_nozzle = prev_nozzle_dir is not None
    if prev_nozzle_dir is not None:
        pnx, pny, pnz = float(prev_nozzle_dir[0]), float(prev_nozzle_dir[1]), float(prev_nozzle_dir[2])
    else:
        pnx, pny, pnz = vref_x, vref_y, vref_z
    max_slew_step_rad = max(0.0, tvc_slew_rate_rad_s * dt) if enforce_tvc_slew else math.pi

    def _gimbal_frame(elapsed: float) -> tuple[float, ...]:
        if model_attitude and boost_turn is not None and not on_pad_constraint:
            nozzle = prev_nozzle_dir if prev_nozzle_dir is not None else boost_turn.nose
            axis, anchor = boost_turn.at(elapsed, nozzle)
            return (*axis, *anchor, max(0.0, tvc_slew_rate_rad_s * elapsed))
        return vref_x, vref_y, vref_z, pnx, pny, pnz, max_slew_step_rad

    frame_start = _gimbal_frame(0.0)
    frame_half = _gimbal_frame(half)
    frame_end = _gimbal_frame(dt)

    # Check pad normal-reaction constraint if resting on ground at start of step
    lifted_off = not on_pad_constraint
    if on_pad_constraint:
        rm0_mag = max(math.sqrt(rmx * rmx + rmy * rmy + rmz * rmz), 1.0)
        ux, uy, uz = rmx / rm0_mag, rmy / rm0_mag, rmz / rm0_mag
        g_loc = mu / (rm0_mag * rm0_mag)
        m_safe = max(kv_mass_kg, kv_dry_mass_kg, 1.0)
        p_pad = 0.0
        if use_alt_thrust and is_midcourse:
            _, p_pad, _ = atmosphere_state_scalars(
                rm0_mag - r_e, rho0, hs, use_us76=use_us76, density_scale=d_scale
            )
        a_mid_eff, a_lat_eff, a_ax_eff, isp_pad = _limits(m_safe, p_pad)
        inv_ve_pad = 1.0 / max(isp_pad * G0, 1.0)
        p0x, p0y, p0z = clamp_physical_thrust_scalars(
            amx, amy, amz, lx, ly, lz,
            is_midcourse, use_axial, a_mid_eff, a_lat_eff, a_ax_eff,
            propellant_ok, enforce_tvc_slew, tvc_slew_rad, vref_x, vref_y, vref_z, has_vref,
            has_prev_nozzle, pnx, pny, pnz, max_slew_step_rad,
        )
        # Only gravity projected along the guide opposes release from rest.
        gx, gy, gz = (ux, uy, uz) if rail_axis is None else rail_axis
        along = (p0x - g_loc * ux) * gx + (p0y - g_loc * uy) * gy + (p0z - g_loc * uz) * gz
        if along > 1e-9:
            lifted_off = True
        else:
            # Pad normal reaction supports vehicle against gravity: stay on pad while engine ramps up!
            nx_a, ny_a, nz_a, nvx_a, nvy_a, nvz_a, nm_a = rk4_step_asteroid_scalars(
                rtx, rty, rtz, vtx, vty, vtz, ast_mass_kg,
                beta_ast_base, ast_mass0_kg, ast_area0_m2, ast_density_kg_m3, ast_cd,
                ast_use_physical_beta, ast_ablation, ast_ch, ast_q_abl, dt,
                mu, r_e, rho0, hs, target_drag, atmx, atmy, atmz,
                use_us76, d_scale, rot, wind, w_peak,
            )
            new_rt_s = np.array([nx_a, ny_a, nz_a], dtype=np.float64)
            new_vt_s = np.array([nvx_a, nvy_a, nvz_a], dtype=np.float64)
            # Still advance FCS filter & actuator states so engine ramps up past T/W > 1!
            def _fcs_d(_afx: float, _afy: float, _afz: float, _amx: float, _amy: float, _amz: float, _jmx: float, _jmy: float, _jmz: float) -> tuple[float, ...]:
                return (
                    (acx - _afx) * inv_tau, (acy - _afy) * inv_tau, (acz - _afz) * inv_tau,
                    _jmx, _jmy, _jmz,
                    w2 * (_afx - _amx) - two_zw * _jmx,
                    w2 * (_afy - _amy) - two_zw * _jmy,
                    w2 * (_afz - _amz) - two_zw * _jmz,
                )
            f1 = _fcs_d(afx, afy, afz, amx, amy, amz, jmx, jmy, jmz)
            f2 = _fcs_d(afx + half * f1[0], afy + half * f1[1], afz + half * f1[2], amx + half * f1[3], amy + half * f1[4], amz + half * f1[5], jmx + half * f1[6], jmy + half * f1[7], jmz + half * f1[8])
            f3 = _fcs_d(afx + half * f2[0], afy + half * f2[1], afz + half * f2[2], amx + half * f2[3], amy + half * f2[4], amz + half * f2[5], jmx + half * f2[6], jmy + half * f2[7], jmz + half * f2[8])
            f4 = _fcs_d(afx + dt * f3[0], afy + dt * f3[1], afz + dt * f3[2], amx + dt * f3[3], amy + dt * f3[4], amz + dt * f3[5], jmx + dt * f3[6], jmy + dt * f3[7], jmz + dt * f3[8])
            new_af = np.array([afx + sixth * (f1[0] + 2.0 * (f2[0] + f3[0]) + f4[0]), afy + sixth * (f1[1] + 2.0 * (f2[1] + f3[1]) + f4[1]), afz + sixth * (f1[2] + 2.0 * (f2[2] + f3[2]) + f4[2])], dtype=np.float64)
            new_am = np.array([amx + sixth * (f1[3] + 2.0 * (f2[3] + f3[3]) + f4[3]), amy + sixth * (f1[4] + 2.0 * (f2[4] + f3[4]) + f4[4]), amz + sixth * (f1[5] + 2.0 * (f2[5] + f3[5]) + f4[5])], dtype=np.float64)
            new_jm = np.array([jmx + sixth * (f1[6] + 2.0 * (f2[6] + f3[6]) + f4[6]), jmy + sixth * (f1[7] + 2.0 * (f2[7] + f3[7]) + f4[7]), jmz + sixth * (f1[8] + 2.0 * (f2[8] + f3[8]) + f4[8])], dtype=np.float64)

            if rot:
                new_rm_pad, new_vm_pad = rotate_eci_point_earth(r_m, dt)
            else:
                new_rm_pad = r_m.copy()
                new_vm_pad = np.zeros(3, dtype=np.float64)

            p_mag = math.sqrt(p0x * p0x + p0y * p0y + p0z * p0z)
            # Even while clamped on pad during ignition ramp, propellant burns if thrust > 0
            f_mag = m_safe * p_mag
            dm_pad = (f_mag * inv_ve_pad) * dt if (propellant_ok and track_propellant_mass) else 0.0
            new_m_pad = max(kv_dry_mass_kg, kv_mass_kg - dm_pad)
            return (
                new_rt_s, new_vt_s, new_rm_pad, new_vm_pad,
                new_af, new_am, new_jm,
                np.array([p0x, p0y, p0z], dtype=np.float64),
                p_mag * dt,
                new_m_pad,
                f_mag * dt,
                False,
                nm_a,
            )

    def _deriv(
        _rtx: float, _rty: float, _rtz: float,
        _vtx: float, _vty: float, _vtz: float,
        _rmx: float, _rmy: float, _rmz: float,
        _vmx: float, _vmy: float, _vmz: float,
        _afx: float, _afy: float, _afz: float,
        _amx: float, _amy: float, _amz: float,
        _jmx: float, _jmy: float, _jmz: float,
        _mass: float,
        _m_ast: float,
        frame: tuple[float, ...],
    ) -> tuple[float, ...]:
        atx, aty, atz, dm_ast_dt = _asteroid_stage_accel_and_dm(
            _rtx, _rty, _rtz, _vtx, _vty, _vtz, _m_ast,
            beta_ast_base, ast_mass0_kg, ast_area0_m2, ast_density_kg_m3, ast_cd,
            ast_use_physical_beta, ast_ablation, ast_ch, ast_q_abl,
            mu, r_e, rho0, hs, target_drag,
            use_us76, d_scale, rot, wind, w_peak,
        )
        atx += atmx
        aty += atmy
        atz += atmz

        m_safe = max(_mass, kv_dry_mass_kg, 1.0)
        beta_m_now = (m_safe / max(kv_cd_area, 1e-6)) if use_mass_drag else beta_m

        # Precompute FCS derivatives (only depend on FCS states; needed for optional RHP zero)
        dafx = (acx - _afx) * inv_tau
        dafy = (acy - _afy) * inv_tau
        dafz = (acz - _afz) * inv_tau
        djmx = w2 * (_afx - _amx) - two_zw * _jmx
        djmy = w2 * (_afy - _amy) - two_zw * _jmy
        djmz = w2 * (_afz - _amz) - two_zw * _jmz

        rho_m = 0.0
        p_a = 0.0
        c_s = _ISO_SOUND_SPEED
        vrx, vry, vrz = _vmx, _vmy, _vmz
        v_air = 0.0
        q_pa = 0.0
        mach_m = 0.0
        if need_atmo_state:
            # Single-pass gravity + atmosphere + Mach drag (zero redundant sqrt/lookup/tuple)
            r2_m = _rmx * _rmx + _rmy * _rmy + _rmz * _rmz
            rm_mag = _sqrt(r2_m)
            inv_r3_m = -mu / (r2_m * rm_mag)
            amex = inv_r3_m * _rmx
            amey = inv_r3_m * _rmy
            amez = inv_r3_m * _rmz
            alt_m = rm_mag - r_e
            rho_m, p_a, c_s = atmosphere_state_scalars(
                alt_m, rho0, hs, use_us76=use_us76, density_scale=d_scale
            )
            if rho_m > 0.0 and ((kv_drag and beta_m_now > 0.0) or use_hybrid_aero or use_rhp_zero):
                if rot or wind:
                    wax, way, waz = air_velocity_scalars(
                        _rmx, _rmy, _rmz, alt_m, rot, wind, w_peak
                    )
                    vrx = _vmx - wax
                    vry = _vmy - way
                    vrz = _vmz - waz
                v_air = _sqrt(vrx * vrx + vry * vry + vrz * vrz)
                q_pa = 0.5 * rho_m * v_air * v_air
                mach_m = v_air / (c_s if c_s > 1.0 else 1.0)
                if kv_drag and beta_m_now > 0.0:
                    k_drag = -0.5 * rho_m * v_air / beta_m_now
                    if use_mach_aero:
                        k_drag *= kv_cd0_mach(mach_m, 1.0)
                    amex += k_drag * vrx
                    amey += k_drag * vry
                    amez += k_drag * vrz
                    if model_attitude and v_air > 1.0:
                        inv_va0 = 1.0 / v_air
                        ux, uy, uz = vrx * inv_va0, vry * inv_va0, vrz * inv_va0
                        bx, by, bz = frame[0], frame[1], frame[2]
                        cos_b = ux * bx + uy * by + uz * bz
                        if cos_b > 1.0:
                            cos_b = 1.0
                        elif cos_b < -1.0:
                            cos_b = -1.0
                        q_am = q_pa * ref_area_m2 / m_safe
                        cn_b = kv_cn_alpha_mach(mach_m, kv_norm_slope) if use_mach_aero else kv_norm_slope
                        sin2_b = 1.0 - cos_b * cos_b
                        sc_inc = 1.0
                        if use_hybrid_aero and q_pa > 1.0 and sin2_b > 1e-12:
                            a_rad = math.asin(min(1.0, _sqrt(sin2_b)))
                            q_cap = q_alpha_lim_pa_rad / q_pa
                            a_cap = alpha_max_rad if alpha_max_rad < q_cap else q_cap
                            if a_rad > a_cap:
                                sc_inc = a_cap / a_rad
                        n_term = q_am * cn_b * cos_b * sc_inc
                        d_term = q_am * kv_ind_drag_k * sin2_b * (sc_inc * sc_inc)
                        amex += n_term * (bx - cos_b * ux) - d_term * ux
                        amey += n_term * (by - cos_b * uy) - d_term * uy
                        amez += n_term * (bz - cos_b * uz) - d_term * uz
        else:
            amex, amey, amez = env_accel_scalars(
                _rmx, _rmy, _rmz, _vmx, _vmy, _vmz, beta_m_now, mu, r_e, rho0, hs, kv_drag,
                use_us76, d_scale, rot, wind, w_peak,
                body=frame[:3] if model_attitude else None,
                vehicle=vehicle,
                vehicle_mass_kg=m_safe,
                ref_area_m2=ref_area_m2,
            )

        a_mid_eff, a_lat_eff, a_ax_eff, isp_now = _limits(m_safe, p_a)
        inv_ve_now = 1.0 / max(isp_now * G0, 1.0)

        # Hybrid altitude/dynamic-pressure aero + DACS lateral envelope (terminal phase)
        a_aero_max = 0.0
        cn_eff = aero_cn_base
        prop_ok_clamp = propellant_ok
        if use_hybrid_aero and (not is_midcourse):
            if use_mach_aero:
                m2c = mach_m * mach_m - 1.0
                cn_eff = aero_cn_base * (1.0 + 0.60 / _sqrt(m2c if m2c > 0.36 else 0.36))
            if q_pa > 1e-6 and ref_area_m2 > 0.0 and cn_eff > 0.0:
                q_lim = q_alpha_lim_pa_rad / (q_pa if q_pa > 1.0 else 1.0)
                a_lim = alpha_max_rad if alpha_max_rad < q_lim else q_lim
                if a_lim > 0.0:
                    a_aero_max = (0.5 * q_pa * ref_area_m2 * cn_eff * _sin(2.0 * a_lim)) / m_safe
            a_dacs_avail = a_lat_eff if propellant_ok else 0.0
            a_lat_eff = a_aero_max + a_dacs_avail
            a_lat_eff = min(a_lat_eff, a_lat_max)
            if vehicle is not None and vehicle.enforce_structural_g_limits:
                a_lat_eff = min(a_lat_eff, vehicle.a_lat_struct_max_g * G0)
            if not propellant_ok:
                a_mid_eff = 0.0
                a_ax_eff = 0.0
                prop_ok_clamp = a_aero_max > 1e-9

        # Optional zero-extra-state tail-controlled RHP zero (Yanushevsky Eq. 5.96)
        am_in_x, am_in_y, am_in_z = _amx, _amy, _amz
        if use_rhp_zero and (not is_midcourse) and (not on_pad_constraint) and q_pa > 10.0:
            if use_hybrid_aero:
                f_aero = (a_aero_max / a_lat_eff) if a_lat_eff > 1e-6 else 0.0
                if f_aero > 1.0:
                    f_aero = 1.0
            else:
                q_rat = q_pa * inv_q_ref
                f_aero = 1.0 if q_rat > 1.0 else q_rat
            if f_aero > 1e-6:
                wz2 = wz_ref2 * (q_pa * inv_q_ref)
                if wz2 < wz_min2:
                    wz2 = wz_min2
                rhp_k = f_aero / wz2
                djm_dot_l = djmx * lx + djmy * ly + djmz * lz
                am_in_x -= rhp_k * (djmx - djm_dot_l * lx)
                am_in_y -= rhp_k * (djmy - djm_dot_l * ly)
                am_in_z -= rhp_k * (djmz - djm_dot_l * lz)

        nx, ny, nz, ox, oy, oz, slew = frame
        px, py, pz = clamp_physical_thrust_scalars(
            am_in_x, am_in_y, am_in_z, lx, ly, lz,
            is_midcourse, use_axial, a_mid_eff, a_lat_eff, a_ax_eff,
            prop_ok_clamp, enforce_tvc_slew, tvc_slew_rad, nx, ny, nz, has_vref,
            has_prev_nozzle, ox, oy, oz, slew,
        )
        amex += px
        amey += py
        amez += pz

        if use_hybrid_aero and (not is_midcourse):
            p_ax = px * lx + py * ly + pz * lz
            plx = px - p_ax * lx
            ply = py - p_ax * ly
            plz = pz - p_ax * lz
            p_lat_mag = math.sqrt(plx * plx + ply * ply + plz * plz)
            a_aero_used = p_lat_mag if p_lat_mag < a_aero_max else a_aero_max
            a_dacs_lat = p_lat_mag - a_aero_used
            if a_dacs_lat < 0.0:
                a_dacs_lat = 0.0
            p_mag = math.sqrt(p_ax * p_ax + a_dacs_lat * a_dacs_lat) if propellant_ok else 0.0
            if a_aero_used > 1e-9 and v_air > 1.0 and q_pa > 1e-6 and cn_eff > 1e-6:
                da_ind = aero_k_ind * (a_aero_used * a_aero_used * m_safe) / max(q_pa * ref_area_m2 * cn_eff, 1e-6)
                inv_va = 1.0 / v_air
                amex -= da_ind * (vrx * inv_va)
                amey -= da_ind * (vry * inv_va)
                amez -= da_ind * (vrz * inv_va)
        else:
            p_mag = math.sqrt(px * px + py * py + pz * pz)

        f_mag = m_safe * p_mag
        dm_dt = -(f_mag * inv_ve_now) if (propellant_ok and track_propellant_mass and m_safe > kv_dry_mass_kg + 1e-9) else 0.0

        return (
            _vtx, _vty, _vtz,
            atx, aty, atz,
            _vmx, _vmy, _vmz,
            amex, amey, amez,
            dafx, dafy, dafz,
            _jmx, _jmy, _jmz,
            djmx, djmy, djmz,
            dm_dt,
            p_mag,
            f_mag,
            dm_ast_dt,
        )

    k1 = _deriv(
        rtx, rty, rtz, vtx, vty, vtz,
        rmx, rmy, rmz, vmx, vmy, vmz,
        afx, afy, afz, amx, amy, amz, jmx, jmy, jmz, kv_mass_kg, ast_mass_kg, frame_start,
    )
    k2 = _deriv(
        rtx + half * k1[0], rty + half * k1[1], rtz + half * k1[2],
        vtx + half * k1[3], vty + half * k1[4], vtz + half * k1[5],
        rmx + half * k1[6], rmy + half * k1[7], rmz + half * k1[8],
        vmx + half * k1[9], vmy + half * k1[10], vmz + half * k1[11],
        afx + half * k1[12], afy + half * k1[13], afz + half * k1[14],
        amx + half * k1[15], amy + half * k1[16], amz + half * k1[17],
        jmx + half * k1[18], jmy + half * k1[19], jmz + half * k1[20],
        max(kv_dry_mass_kg, kv_mass_kg + half * k1[21]),
        max(1.0, ast_mass_kg + half * k1[24]), frame_half,
    )
    k3 = _deriv(
        rtx + half * k2[0], rty + half * k2[1], rtz + half * k2[2],
        vtx + half * k2[3], vty + half * k2[4], vtz + half * k2[5],
        rmx + half * k2[6], rmy + half * k2[7], rmz + half * k2[8],
        vmx + half * k2[9], vmy + half * k2[10], vmz + half * k2[11],
        afx + half * k2[12], afy + half * k2[13], afz + half * k2[14],
        amx + half * k2[15], amy + half * k2[16], amz + half * k2[17],
        jmx + half * k2[18], jmy + half * k2[19], jmz + half * k2[20],
        max(kv_dry_mass_kg, kv_mass_kg + half * k2[21]),
        max(1.0, ast_mass_kg + half * k2[24]), frame_half,
    )
    k4 = _deriv(
        rtx + dt * k3[0], rty + dt * k3[1], rtz + dt * k3[2],
        vtx + dt * k3[3], vty + dt * k3[4], vtz + dt * k3[5],
        rmx + dt * k3[6], rmy + dt * k3[7], rmz + dt * k3[8],
        vmx + dt * k3[9], vmy + dt * k3[10], vmz + dt * k3[11],
        afx + dt * k3[12], afy + dt * k3[13], afz + dt * k3[14],
        amx + dt * k3[15], amy + dt * k3[16], amz + dt * k3[17],
        jmx + dt * k3[18], jmy + dt * k3[19], jmz + dt * k3[20],
        max(kv_dry_mass_kg, kv_mass_kg + dt * k3[21]),
        max(1.0, ast_mass_kg + dt * k3[24]), frame_end,
    )

    def _upd(val: float, idx: int) -> float:
        return val + sixth * (k1[idx] + 2.0 * (k2[idx] + k3[idx]) + k4[idx])

    new_rt = np.array([_upd(rtx, 0), _upd(rty, 1), _upd(rtz, 2)], dtype=np.float64)
    new_vt = np.array([_upd(vtx, 3), _upd(vty, 4), _upd(vtz, 5)], dtype=np.float64)
    new_rm = np.array([_upd(rmx, 6), _upd(rmy, 7), _upd(rmz, 8)], dtype=np.float64)
    new_vm = np.array([_upd(vmx, 9), _upd(vmy, 10), _upd(vmz, 11)], dtype=np.float64)
    new_af = np.array([_upd(afx, 12), _upd(afy, 13), _upd(afz, 14)], dtype=np.float64)
    new_am = np.array([_upd(amx, 15), _upd(amy, 16), _upd(amz, 17)], dtype=np.float64)
    new_jm = np.array([_upd(jmx, 18), _upd(jmy, 19), _upd(jmz, 20)], dtype=np.float64)
    new_mass = max(kv_dry_mass_kg, _upd(kv_mass_kg, 21))
    dv_actual_step = sixth * (k1[22] + 2.0 * (k2[22] + k3[22]) + k4[22])
    impulse_step = sixth * (k1[23] + 2.0 * (k2[23] + k3[23]) + k4[23])
    new_ast_mass = max(1.0, _upd(ast_mass_kg, 24)) if ast_ablation else ast_mass_kg

    # Evaluate exact physical thrust at the last RK stage's attitude and final mass.
    m_end = max(new_mass, kv_dry_mass_kg, 1.0)
    rm_end_x, rm_end_y, rm_end_z = float(new_rm[0]), float(new_rm[1]), float(new_rm[2])
    vm_end_x, vm_end_y, vm_end_z = float(new_vm[0]), float(new_vm[1]), float(new_vm[2])
    p_a_end = 0.0
    q_end = 0.0
    mach_end = 0.0
    if need_atmo_state:
        alt_end = math.sqrt(rm_end_x * rm_end_x + rm_end_y * rm_end_y + rm_end_z * rm_end_z) - r_e
        rho_end, p_a_end, cs_end = atmosphere_state_scalars(
            alt_end, rho0, hs, use_us76=use_us76, density_scale=d_scale
        )
        if rho_end > 0.0 and (use_hybrid_aero or use_rhp_zero):
            if rot or wind:
                wax, way, waz = air_velocity_scalars(rm_end_x, rm_end_y, rm_end_z, alt_end, rot, wind, w_peak)
                erx, ery, erz = vm_end_x - wax, vm_end_y - way, vm_end_z - waz
            else:
                erx, ery, erz = vm_end_x, vm_end_y, vm_end_z
            va_end = math.sqrt(erx * erx + ery * ery + erz * erz)
            q_end = 0.5 * rho_end * va_end * va_end
            mach_end = va_end / (cs_end if cs_end > 1.0 else 1.0)

    a_mid_end, a_lat_end, a_ax_end, _ = _limits(m_end, p_a_end)

    a_aero_end = 0.0
    prop_ok_end = propellant_ok
    if use_hybrid_aero and (not is_midcourse):
        a_aero_end, _, _ = hybrid_aero_maneuver_max_scalars(
            q_end, mach_end, m_end, ref_area_m2,
            aero_cn_base, alpha_max_rad, q_alpha_lim_pa_rad,
            use_mach_aero=use_mach_aero,
        )
        a_dacs_end = a_lat_end if propellant_ok else 0.0
        a_lat_end = a_aero_end + a_dacs_end
        a_lat_end = min(a_lat_end, a_lat_max)
        if vehicle is not None and vehicle.enforce_structural_g_limits:
            a_lat_end = min(a_lat_end, vehicle.a_lat_struct_max_g * G0)
        if not propellant_ok:
            a_mid_end = 0.0
            a_ax_end = 0.0
            prop_ok_end = a_aero_end > 1e-9

    emx, emy, emz = float(new_am[0]), float(new_am[1]), float(new_am[2])
    if use_rhp_zero and (not is_midcourse) and (not on_pad_constraint) and q_end > 10.0:
        if use_hybrid_aero:
            f_aero_end = (a_aero_end / a_lat_end) if a_lat_end > 1e-6 else 0.0
            if f_aero_end > 1.0:
                f_aero_end = 1.0
        else:
            q_rat_e = q_end * inv_q_ref
            f_aero_end = 1.0 if q_rat_e > 1.0 else q_rat_e
        if f_aero_end > 1e-6:
            wz2_e = wz_ref2 * (q_end * inv_q_ref)
            if wz2_e < wz_min2:
                wz2_e = wz_min2
            rhp_ke = f_aero_end / wz2_e
            djm_ex = w2 * (float(new_af[0]) - emx) - two_zw * float(new_jm[0])
            djm_ey = w2 * (float(new_af[1]) - emy) - two_zw * float(new_jm[1])
            djm_ez = w2 * (float(new_af[2]) - emz) - two_zw * float(new_jm[2])
            djm_edot = djm_ex * lx + djm_ey * ly + djm_ez * lz
            emx -= rhp_ke * (djm_ex - djm_edot * lx)
            emy -= rhp_ke * (djm_ey - djm_edot * ly)
            emz -= rhp_ke * (djm_ez - djm_edot * lz)

    nx, ny, nz, ox, oy, oz, slew = frame_end
    p_end_x, p_end_y, p_end_z = clamp_physical_thrust_scalars(
        emx, emy, emz,
        lx, ly, lz, is_midcourse, use_axial, a_mid_end, a_lat_end, a_ax_end,
        prop_ok_end, enforce_tvc_slew, tvc_slew_rad, nx, ny, nz, has_vref,
        has_prev_nozzle, ox, oy, oz, slew,
    )
    a_phys_end = np.array([p_end_x, p_end_y, p_end_z], dtype=np.float64)
    return (
        new_rt, new_vt, new_rm, new_vm,
        new_af, new_am, new_jm,
        a_phys_end, dv_actual_step, new_mass, impulse_step, lifted_off, new_ast_mass,
    )


# ---------------------------------------------------------------------------
# Unified Exact Sub-Step Event Detection (Shared by simulate.py & realtime_engine.py)
# ---------------------------------------------------------------------------
@dataclass
class StepEvent:
    """Exact sub-step interpolated event (contact, closest approach, or ground hit)."""

    event_type: EventType
    alpha: float
    t: float
    r_t: FloatArray
    v_t: FloatArray
    r_m: FloatArray
    v_m: FloatArray
    alt_t_km: float
    alt_m_km: float
    separation_m: float
    closing_rate_mps: float
    rel_speed_mps: float


def _hermite_pos_vel(
    r0: FloatArray,
    v0: FloatArray,
    r1: FloatArray,
    v1: FloatArray,
    dt: float,
    alpha: float,
) -> tuple[FloatArray, FloatArray]:
    """Evaluate cubic Hermite position and consistent derivative velocity at ``alpha``."""
    a = alpha
    a2 = a * a
    a3 = a2 * a
    h00 = 2.0 * a3 - 3.0 * a2 + 1.0
    h10 = a3 - 2.0 * a2 + a
    h01 = -2.0 * a3 + 3.0 * a2
    h11 = a3 - a2
    r = h00 * r0 + h10 * dt * v0 + h01 * r1 + h11 * dt * v1

    if dt > 1e-15:
        dh00 = (6.0 * a2 - 6.0 * a) / dt
        dh10 = 3.0 * a2 - 4.0 * a + 1.0
        dh01 = (-6.0 * a2 + 6.0 * a) / dt
        dh11 = 3.0 * a2 - 2.0 * a
        v = dh00 * r0 + dh10 * v0 + dh01 * r1 + dh11 * v1
    else:
        v = (1.0 - a) * v0 + a * v1
    return r, v


def _find_surface_crossing_alpha(
    r0: FloatArray,
    v0: FloatArray,
    r1: FloatArray,
    v1: FloatArray,
    dt: float,
    r_earth: float,
) -> float | None:
    """Find first ``alpha in [0, 1]`` where ``||r(alpha)|| <= r_earth``."""
    alt0 = float(np.linalg.norm(r0)) - r_earth
    alt1 = float(np.linalg.norm(r1)) - r_earth
    if alt0 <= -1e-6:
        return 0.0
    if alt1 > 0.0:
        return None
    if alt0 <= 0.0 and alt1 < -1e-6:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        rm, _ = _hermite_pos_vel(r0, v0, r1, v1, dt, mid)
        if float(np.linalg.norm(rm)) - r_earth <= 0.0:
            hi = mid
        else:
            lo = mid
    return hi


def _build_step_event(
    event_type: EventType,
    alpha: float,
    t0: float,
    dt: float,
    r_t0: FloatArray,
    v_t0: FloatArray,
    r_t1: FloatArray,
    v_t1: FloatArray,
    r_m0: FloatArray,
    v_m0: FloatArray,
    r_m1: FloatArray,
    v_m1: FloatArray,
    r_earth: float,
) -> StepEvent:
    rt, vt = _hermite_pos_vel(r_t0, v_t0, r_t1, v_t1, dt, alpha)
    rm, vm = _hermite_pos_vel(r_m0, v_m0, r_m1, v_m1, dt, alpha)
    r_rel = rt - rm
    v_rel = vt - vm
    sep = float(np.linalg.norm(r_rel))
    rel_spd = float(np.linalg.norm(v_rel))
    v_cl = -float(np.dot(r_rel, v_rel)) / sep if sep > 1e-12 else rel_spd
    return StepEvent(
        event_type=event_type,
        alpha=alpha,
        t=t0 + alpha * dt,
        r_t=rt,
        v_t=vt,
        r_m=rm,
        v_m=vm,
        alt_t_km=(float(np.linalg.norm(rt)) - r_earth) * 1e-3,
        alt_m_km=(float(np.linalg.norm(rm)) - r_earth) * 1e-3,
        separation_m=sep,
        closing_rate_mps=v_cl,
        rel_speed_mps=rel_spd,
    )


def detect_step_events(
    t0: float,
    dt: float,
    r_t0: FloatArray,
    v_t0: FloatArray,
    r_t1: FloatArray,
    v_t1: FloatArray,
    r_m0: FloatArray,
    v_m0: FloatArray,
    r_m1: FloatArray,
    v_m1: FloatArray,
    r_earth: float,
    kv_launched: bool,
    check_proximity: bool,
    contact_radius_m: float | None,
    kv_on_pad: bool = False,
    kv_radius_m: float = 0.0,
) -> list[StepEvent]:
    """Detect and time-order ALL physical events inside ``[t0, t0 + dt]``.

    Note: KV Earth-surface checking is completely decoupled from ``check_proximity``
    so an airborne KV can never descend underground during the first 0.5 s,
    during rendezvous, or after a missed intercept.
    """
    events: list[StepEvent] = []

    # 1. Asteroid Earth-surface impact
    alpha_t_surf = _find_surface_crossing_alpha(r_t0, v_t0, r_t1, v_t1, dt, r_earth)
    if alpha_t_surf is not None:
        events.append(_build_step_event(
            "ASTEROID_GROUND_IMPACT", alpha_t_surf, t0, dt,
            r_t0, v_t0, r_t1, v_t1, r_m0, v_m0, r_m1, v_m1, r_earth,
        ))

    # 2. KV Earth-surface impact (independent of mission phase / check_proximity!)
    if kv_launched and not kv_on_pad:
        shell = r_earth + max(0.0, kv_radius_m)
        clearance0 = float(np.linalg.norm(r_m0)) - shell
        clearance1 = float(np.linalg.norm(r_m1)) - shell
        if clearance0 < -1e-6 or (clearance1 <= 0.0 and clearance1 < clearance0):
            alpha_m_surf = _find_surface_crossing_alpha(r_m0, v_m0, r_m1, v_m1, dt, shell)
            if alpha_m_surf is not None:
                events.append(_build_step_event(
                    "KV_GROUND_IMPACT", alpha_m_surf, t0, dt,
                    r_t0, v_t0, r_t1, v_t1, r_m0, v_m0, r_m1, v_m1, r_earth,
                ))

    # 3. Contact & Closest Approach checks
    if kv_launched and check_proximity:
        r0_rel = r_t0 - r_m0
        v0_rel = v_t0 - v_m0
        r1_rel = r_t1 - r_m1
        v1_rel = v_t1 - v_m1

        d0 = float(np.linalg.norm(r0_rel))
        d1 = float(np.linalg.norm(r1_rel))
        f0 = float(np.dot(r0_rel, v0_rel))
        f1 = float(np.dot(r1_rel, v1_rel))

        has_pca = (f0 < 0.0 and f1 >= 0.0)
        alpha_min: float | None = None
        d_min = min(d0, d1)
        if has_pca:
            lo, hi = 0.0, 1.0
            for _ in range(36):
                mid = 0.5 * (lo + hi)
                rmid, vmid = _hermite_pos_vel(r0_rel, v0_rel, r1_rel, v1_rel, dt, mid)
                if float(np.dot(rmid, vmid)) < 0.0:
                    lo = mid
                else:
                    hi = mid
            alpha_min = 0.5 * (lo + hi)
            r_ca, _ = _hermite_pos_vel(r0_rel, v0_rel, r1_rel, v1_rel, dt, alpha_min)
            d_min = float(np.linalg.norm(r_ca))

        contact_hit = (
            contact_radius_m is not None
            and contact_radius_m > 0.0
            and (d0 <= contact_radius_m or d1 <= contact_radius_m or d_min <= contact_radius_m)
        )
        if contact_hit and contact_radius_m is not None:
            if d0 <= contact_radius_m:
                alpha_hit = 0.0
            else:
                hi_b = alpha_min if (alpha_min is not None and d_min <= contact_radius_m) else 1.0
                lo_b = 0.0
                for _ in range(36):
                    mid = 0.5 * (lo_b + hi_b)
                    rmid, _ = _hermite_pos_vel(r0_rel, v0_rel, r1_rel, v1_rel, dt, mid)
                    if float(np.linalg.norm(rmid)) <= contact_radius_m:
                        hi_b = mid
                    else:
                        lo_b = mid
                alpha_hit = hi_b
            events.append(_build_step_event(
                "PHYSICAL_CONTACT", alpha_hit, t0, dt,
                r_t0, v_t0, r_t1, v_t1, r_m0, v_m0, r_m1, v_m1, r_earth,
            ))
        elif has_pca and alpha_min is not None:
            events.append(_build_step_event(
                "CLOSEST_APPROACH", alpha_min, t0, dt,
                r_t0, v_t0, r_t1, v_t1, r_m0, v_m0, r_m1, v_m1, r_earth,
            ))

    events.sort(key=lambda ev: ev.alpha)
    return events


def interpolate_closest_approach(
    t0: float,
    r0_rel: FloatArray,
    v0_rel: FloatArray,
    t1: float,
    r1_rel: FloatArray,
    v1_rel: FloatArray,
) -> tuple[float, float, float, float]:
    """Interpolate exact closest-approach time, miss distance, closing rate, and rel speed."""
    dt = t1 - t0
    if dt <= 0.0:
        r_mag = float(np.linalg.norm(r1_rel))
        v_mag = float(np.linalg.norm(v1_rel))
        return t1, r_mag, 0.0, v_mag

    lo, hi = 0.0, 1.0
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        rmid, vmid = _hermite_pos_vel(r0_rel, v0_rel, r1_rel, v1_rel, dt, mid)
        if float(np.dot(rmid, vmid)) < 0.0:
            lo = mid
        else:
            hi = mid
    alpha = 0.5 * (lo + hi)
    r_ca, v_ca = _hermite_pos_vel(r0_rel, v0_rel, r1_rel, v1_rel, dt, alpha)

    d0 = float(np.linalg.norm(r0_rel))
    v_cl0 = -float(np.dot(r0_rel, v0_rel)) / max(d0, 1e-12)
    return t0 + alpha * dt, float(np.linalg.norm(r_ca)), v_cl0, float(np.linalg.norm(v_ca))
