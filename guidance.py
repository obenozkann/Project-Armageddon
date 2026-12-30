"""Midcourse PREDICT+LAMBERT and terminal/rendezvous guidance laws.

Implements exact mathematical formulations for proportional navigation,
augmented proportional navigation, and 3D Lyapunov-based cubic guidance
from classical aerospace guidance literature (Zarchan; Yanushevsky).

All vectors are 3D ECI Cartesian ``np.float64``.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares

from config import G0, MU, GuidanceConfig, PhysicsConfig
from physics import rk4_step_body_scalars

FloatArray = NDArray[np.float64]


def compute_los_kinematics(
    r_t: FloatArray,
    v_t: FloatArray,
    r_m: FloatArray,
    v_m: FloatArray,
) -> tuple[FloatArray, float, FloatArray, FloatArray, float, FloatArray, float]:
    """Compute relative range, LOS unit vector, closing speed, and LOS rate.

    Returns:
        Tuple ``(r_vec, r_mag, lam, v_rel, v_cl, lam_dot, lam_dot_norm)``.
    """
    r_vec = r_t - r_m
    r_mag = float(math.sqrt(
        r_vec[0] * r_vec[0] + r_vec[1] * r_vec[1] + r_vec[2] * r_vec[2]
    ))
    r_safe = max(r_mag, 1e-6)
    lam = r_vec / r_safe
    v_rel = v_t - v_m
    v_cl = -float(r_vec[0] * v_rel[0] + r_vec[1] * v_rel[1] + r_vec[2] * v_rel[2]) / r_safe
    lam_dot = (v_rel + lam * v_cl) / r_safe
    lam_dot_norm = float(math.sqrt(
        lam_dot[0] * lam_dot[0] + lam_dot[1] * lam_dot[1] + lam_dot[2] * lam_dot[2]
    ))
    return r_vec, r_mag, lam, v_rel, v_cl, lam_dot, lam_dot_norm


def predict_pip(
    r_t: FloatArray,
    v_t: FloatArray,
    beta_t: float,
    t_current: float,
    t_f: float,
    physics_cfg: PhysicsConfig,
    dt_pred: float = 0.05,
    drag_enabled: bool = True,
) -> tuple[FloatArray, FloatArray]:
    """Zarchan/Yanushevsky ``PREDICT`` routine: forward RK4 asteroid propagation.

    Integrates the asteroid's ECI equations of motion from ``t_current`` to
    ``t_f`` to obtain the Predicted Intercept Point (PIP) ``(r_TF, v_TF)``.
    """
    tof = t_f - t_current
    if tof <= 0.0:
        return r_t.copy(), v_t.copy()

    n_steps = max(1, int(math.ceil(tof / dt_pred)))
    dt = tof / n_steps

    rx, ry, rz = float(r_t[0]), float(r_t[1]), float(r_t[2])
    vx, vy, vz = float(v_t[0]), float(v_t[1]), float(v_t[2])
    mu = physics_cfg.mu
    r_e = physics_cfg.r_earth
    rho0 = physics_cfg.rho0
    hs = physics_cfg.h_scale
    use_us76 = physics_cfg.atmosphere_model == "us76"
    d_scale = physics_cfg.density_scale
    rot = physics_cfg.earth_rotation_enabled
    wind = physics_cfg.wind_enabled
    w_peak = physics_cfg.wind_peak_mps

    for _ in range(n_steps):
        rx, ry, rz, vx, vy, vz = rk4_step_body_scalars(
            rx, ry, rz, vx, vy, vz, beta_t, dt, mu, r_e, rho0, hs, drag_enabled,
            use_us76=use_us76, density_scale=d_scale,
            earth_rotation=rot, wind_enabled=wind, wind_peak_mps=w_peak,
        )

    return (
        np.array([rx, ry, rz], dtype=np.float64),
        np.array([vx, vy, vz], dtype=np.float64),
    )


def _stumpff_c_s(z: float) -> tuple[float, float]:
    """Evaluate Stumpff functions ``C(z)`` and ``S(z)`` stably near ``z = 0``."""
    if abs(z) < 1e-3:
        z2 = z * z
        z3 = z2 * z
        z4 = z3 * z
        c = (
            1.0 / 2.0
            - z / 24.0
            + z2 / 720.0
            - z3 / 40320.0
            + z4 / 3628800.0
        )
        s = (
            1.0 / 6.0
            - z / 120.0
            + z2 / 5040.0
            - z3 / 362880.0
            + z4 / 39916800.0
        )
        return c, s
    if z > 0.0:
        sz = math.sqrt(z)
        return (1.0 - math.cos(sz)) / z, (sz - math.sin(sz)) / (sz * z)
    sz = math.sqrt(-z)
    return (math.cosh(sz) - 1.0) / (-z), (math.sinh(sz) - sz) / ((-z) * sz)


def lambert_solve_universal(
    r1: FloatArray,
    r2: FloatArray,
    tof: float,
    mu: float = MU,
    short_way: bool = True,
    max_iter: int = 60,
    tol: float = 1e-12,
) -> tuple[FloatArray, FloatArray]:
    """Solve the 3D two-body Lambert boundary-value problem (Universal Variables).

    Uses 5-term Taylor Stumpff functions near ``z = 0``, half-angle ``A``,
    safeguarded Newton-Raphson with analytical derivative, and cancellation-free
    ``v1`` computation. For ballistic intercept problems, ``short_way=True``
    always selects the direct ``0 < dnu < pi`` transfer regardless of ECI
    azimuth/orientation near the poles.
    """
    if tof <= 0.0:
        raise ValueError(f"Lambert time-of-flight must be positive, got {tof}")

    r1_norm = float(np.linalg.norm(r1))
    r2_norm = float(np.linalg.norm(r2))
    cos_dnu = float(np.dot(r1, r2)) / (r1_norm * r2_norm)
    cos_dnu = max(-1.0, min(1.0, cos_dnu))

    # Half-angle parameter A: positive for short-way (0 < dnu < pi)
    a_mag = math.sqrt(max(0.0, r1_norm * r2_norm * (1.0 + cos_dnu)))
    a = a_mag if short_way else -a_mag

    if abs(a) < 1e-9:
        # Degenerate near-180-deg transfer fallback: linear chord estimate
        v_avg = (r2 - r1) / tof
        return v_avg, v_avg

    sqrt_mu = math.sqrt(mu)

    def _y_of_z(z_val: float, c_val: float, s_val: float) -> float:
        return r1_norm + r2_norm + a * (z_val * s_val - 1.0) / math.sqrt(c_val)

    def _tof_of_z(z_val: float) -> tuple[float, float, float, float]:
        c_val, s_val = _stumpff_c_s(z_val)
        y_val = _y_of_z(z_val, c_val, s_val)
        if y_val < 0.0:
            return float("nan"), y_val, c_val, s_val
        x_val = math.sqrt(y_val / c_val)
        t_val = (x_val * x_val * x_val * s_val + a * math.sqrt(y_val)) / sqrt_mu
        return t_val, y_val, c_val, s_val

    def _d_tof_dz(z_val: float, y_val: float, c_val: float, s_val: float) -> float:
        if abs(z_val) < 1e-6:
            sqrt_y = math.sqrt(max(y_val, 1e-30))
            return (
                (math.sqrt(2.0) / 40.0) * (y_val ** 1.5)
                + (a / 8.0) * (sqrt_y + a * math.sqrt(1.0 / (2.0 * max(y_val, 1e-30))))
            ) / sqrt_mu
        x_val = math.sqrt(y_val / c_val)
        x3 = x_val * x_val * x_val
        return (
            x3 * ((1.0 / (2.0 * z_val)) * (c_val - 1.5 * s_val / c_val) + 0.75 * s_val * s_val / c_val)
            + (a / 8.0) * (3.0 * s_val * math.sqrt(y_val) / c_val + a / max(x_val, 1e-30))
        ) / sqrt_mu

    # Safeguarded Newton-Raphson with bracket expansion for short-time transfers
    z_low = -4.0 * math.pi * math.pi
    z_high = 4.0 * math.pi * math.pi

    # Ensure lower bound gives y > 0
    z = 0.0
    t_z, y_z, c_z, s_z = _tof_of_z(z)
    if math.isnan(y_z) or y_z < 0.0:
        z = 0.5
        while True:
            t_z, y_z, c_z, s_z = _tof_of_z(z)
            if not math.isnan(t_z) and y_z > 0.0:
                break
            z += 0.5
            if z > z_high:
                break

    # Tighten lower bound for Newton fallback
    while True:
        t_lo, y_lo, _, _ = _tof_of_z(z_low)
        if not math.isnan(t_lo) and y_lo > 0.0 and t_lo < tof:
            break
        z_low = 0.5 * (z_low + z)
        if abs(z - z_low) < 1e-12:
            break

    for _ in range(max_iter):
        t_z, y_z, c_z, s_z = _tof_of_z(z)
        if math.isnan(t_z):
            z = 0.5 * (z + z_high)
            continue
        f_val = t_z - tof
        if abs(f_val) <= tol * max(1.0, tof):
            break
        if f_val < 0.0:
            z_low = z
        else:
            z_high = z

        df = _d_tof_dz(z, y_z, c_z, s_z)
        if abs(df) > 1e-18 and math.isfinite(df):
            z_new = z - f_val / df
        else:
            z_new = 0.5 * (z_low + z_high)

        if not (z_low < z_new < z_high):
            z_new = 0.5 * (z_low + z_high)
        if abs(z_new - z) < 1e-14:
            z = z_new
            break
        z = z_new

    _, y_z, c_z, s_z = _tof_of_z(z)
    y_safe = max(y_z, 1e-30)

    # Cancellation-free Lagrange coefficients (f - 1 = -y/r1, g = A*sqrt(y/mu))
    g = a * math.sqrt(y_safe / mu)
    g_dot = 1.0 - y_safe / r2_norm
    v1 = ((r2 - r1) + (y_safe / r1_norm) * r1) / g
    v2 = (g_dot * r2 - r1) / g
    return v1.astype(np.float64), v2.astype(np.float64)


def lambert_solve_shooting(
    r1: FloatArray,
    r2: FloatArray,
    tof: float,
    physics_cfg: PhysicsConfig,
    v0_guess: FloatArray | None = None,
    beta_m: float | None = None,
    drag_enabled: bool = False,
    dt_step: float = 0.05,
) -> FloatArray:
    """Solve 3D Lambert BVP by iterative minimization of terminal miss error.

    Minimizes ``||r2 - r(t_F; v0)||^2`` using ``scipy.optimize.least_squares``
    over the full ECI gravity (and optional drag) equations of motion.
    """
    if v0_guess is None:
        v0_guess, _ = lambert_solve_universal(r1, r2, tof, mu=physics_cfg.mu)

    n_steps = max(1, int(math.ceil(tof / dt_step)))
    dt = tof / n_steps
    mu = physics_cfg.mu
    r_e = physics_cfg.r_earth
    rho0 = physics_cfg.rho0
    hs = physics_cfg.h_scale
    use_us76 = physics_cfg.atmosphere_model == "us76"
    d_scale = physics_cfg.density_scale
    rot = physics_cfg.earth_rotation_enabled
    wind = physics_cfg.wind_enabled
    w_peak = physics_cfg.wind_peak_mps
    beta = physics_cfg.kv_beta if beta_m is None else beta_m

    r1x, r1y, r1z = float(r1[0]), float(r1[1]), float(r1[2])
    r2x, r2y, r2z = float(r2[0]), float(r2[1]), float(r2[2])

    def _residual(v_cand: FloatArray) -> FloatArray:
        rx, ry, rz = r1x, r1y, r1z
        vx, vy, vz = float(v_cand[0]), float(v_cand[1]), float(v_cand[2])
        for _ in range(n_steps):
            rx, ry, rz, vx, vy, vz = rk4_step_body_scalars(
                rx, ry, rz, vx, vy, vz, beta, dt, mu, r_e, rho0, hs, drag_enabled,
                use_us76=use_us76, density_scale=d_scale,
                earth_rotation=rot, wind_enabled=wind, wind_peak_mps=w_peak,
            )
        return np.array([rx - r2x, ry - r2y, rz - r2z], dtype=np.float64)

    sol = least_squares(
        _residual,
        x0=np.asarray(v0_guess, dtype=np.float64),
        method="lm",
        xtol=1e-11,
        ftol=1e-11,
        gtol=1e-11,
        max_nfev=40,
    )
    return sol.x.astype(np.float64)


def should_handover_to_terminal(
    dv_mid_mag: float,
    t_go_est: float,
    t_current: float,
    t_f: float,
    t_launch: float,
    guidance_cfg: GuidanceConfig,
) -> tuple[bool, str]:
    """Unified midcourse -> terminal handover predicate shared by all runners.

    Returns:
        Tuple ``(should_handover, reason)`` where ``reason`` is one of
        ``"NONE"``, ``"DV_CUTOFF"``, ``"T_GO_THRESHOLD"``, or ``"TIME_REACHED"``.
    """
    if dv_mid_mag <= guidance_cfg.midcourse_dv_cutoff:
        return True, "DV_CUTOFF"
    if t_go_est <= guidance_cfg.terminal_handover_tgo:
        return True, "T_GO_THRESHOLD"
    if t_current >= t_f - 0.5:
        return True, "TIME_REACHED"
    return False, "NONE"


def lambert_guidance(
    r_t: FloatArray,
    v_t: FloatArray,
    beta_t: float,
    r_m: FloatArray,
    v_m: FloatArray,
    t_current: float,
    t_f: float,
    a_midcourse_mag: float,
    dt_step: float,
    physics_cfg: PhysicsConfig,
    guidance_cfg: GuidanceConfig,
    target_drag: bool = True,
    beta_m: float | None = None,
) -> tuple[FloatArray, FloatArray, FloatArray, float]:
    """Midcourse ``PREDICT`` + ``LAMBERT`` velocity-to-be-gained steering.

    Computes ``delta_V_M = V_req - V_M`` and aligns thrust acceleration:

    .. math::
        \\mathbf{a}_M(t_{i+1}) = \\|\\mathbf{a}_M(t_i)\\|
        \\frac{\\Delta \\mathbf{V}_M}{\\|\\Delta \\mathbf{V}_M\\|}

    Returns:
        Tuple ``(a_cmd, r_pip, delta_v_vec, delta_v_mag)``.
    """
    tof_raw = t_f - t_current
    if tof_raw <= 0.05:
        # Target time reached or passed: return zero midcourse command & current target pos
        return np.zeros(3, dtype=np.float64), r_t.copy(), np.zeros(3, dtype=np.float64), 0.0

    tof = tof_raw
    r_pip, _ = predict_pip(
        r_t=r_t,
        v_t=v_t,
        beta_t=beta_t,
        t_current=t_current,
        t_f=t_f,
        physics_cfg=physics_cfg,
        dt_pred=guidance_cfg.pip_dt,
        drag_enabled=target_drag,
    )

    if guidance_cfg.lambert_method == "shooting":
        v_req = lambert_solve_shooting(
            r_m, r_pip, tof, physics_cfg,
            # Hold the current vehicle beta fixed over this shooting solve.
            beta_m=beta_m,
            drag_enabled=physics_cfg.kv_drag_enabled,
        )
    else:
        v_req, _ = lambert_solve_universal(r_m, r_pip, tof, mu=physics_cfg.mu)

    dv_vec = v_req - v_m
    dv_mag = float(np.linalg.norm(dv_vec))
    if dv_mag < 1e-9:
        return np.zeros(3, dtype=np.float64), r_pip, dv_vec, dv_mag

    # Throttle down smoothly on the final step if residual dv < a_mag * dt
    accel_mag = min(a_midcourse_mag, dv_mag / max(dt_step, 1e-6))
    a_cmd = accel_mag * (dv_vec / dv_mag)
    return a_cmd, r_pip, dv_vec, dv_mag


def pn_3d(
    r_t: FloatArray,
    v_t: FloatArray,
    r_m: FloatArray,
    v_m: FloatArray,
    N: float = 12.5,
    los_override: tuple[FloatArray, FloatArray] | None = None,
) -> FloatArray:
    """Classical 3D Proportional Navigation (PN).

    .. math::
        \\mathbf{a}_{\\text{cmd}} = N v_{cl} \\dot{\\boldsymbol{\\lambda}}
    """
    _, _, _, _, v_cl, lam_dot, _ = compute_los_kinematics(r_t, v_t, r_m, v_m)
    if los_override is not None:
        _, lam_dot = los_override
    return (N * v_cl) * lam_dot


def apn_3d(
    r_t: FloatArray,
    v_t: FloatArray,
    a_t_eff: FloatArray,
    r_m: FloatArray,
    v_m: FloatArray,
    N: float = 12.5,
    los_override: tuple[FloatArray, FloatArray] | None = None,
) -> FloatArray:
    """Classical 3D Augmented Proportional Navigation (APN).

    .. math::
        \\mathbf{a}_{\\text{cmd}} = N v_{cl} \\dot{\\boldsymbol{\\lambda}}
        + 0.5 N \\mathbf{a}_{Tt}

    Note:
        ``a_t_eff`` must be the **differential** target acceleration
        ``a_T_total - a_M_env`` so shared Earth gravity cancels.
    """
    _, _, lam, _, v_cl, lam_dot, _ = compute_los_kinematics(r_t, v_t, r_m, v_m)
    if los_override is not None:
        lam, lam_dot = los_override
    a_tr = float(np.dot(a_t_eff, lam))
    a_tt = a_t_eff - a_tr * lam
    return (N * v_cl) * lam_dot + (0.5 * N) * a_tt


def tune_n1_for_limit(
    lam_dot_0_norm: float,
    a_cubic_budget_mps2: float,
    min_n1: float = 0.0,
    max_n1: float = 1.0e14,
) -> float:
    """Select cubic gain ``N1 > 0`` so ``N1 * ||lam_dot_0||^3 ~= a_cubic_budget``."""
    if lam_dot_0_norm < 1e-8:
        return min_n1
    n1 = a_cubic_budget_mps2 / (lam_dot_0_norm ** 3)
    return float(max(min_n1, min(max_n1, n1)))


def yanushevsky_lyapunov_cubic_3d_with_gains(
    r_t: FloatArray,
    v_t: FloatArray,
    a_t_eff: FloatArray,
    r_m: FloatArray,
    v_m: FloatArray,
    guidance_cfg: GuidanceConfig,
    axial_control: bool = False,
    *,
    n1_active: float | None = None,
    los_override: tuple[FloatArray, FloatArray] | None = None,
) -> tuple[FloatArray, tuple[float, float, float], tuple[float, float, float]]:
    """Yanushevsky's 3D ECI Lyapunov-based cubic guidance law returning active gains.

    Returns ``(a_cmd, n2_active, n3_active)`` so telemetry always matches the
    exact switching coefficients used by both ``cartesian_component`` and
    ``vector_norm`` formulations. With lateral authority only, N2 = 1
    denotes zero radial shaping. The final command is normal to the LOS.
    """
    _, r_mag, lam, _, v_cl, lam_dot, _ = compute_los_kinematics(r_t, v_t, r_m, v_m)
    if los_override is not None:
        lam, lam_dot = los_override

    # Decompose effective target acceleration along and normal to LOS
    a_tr_scalar = float(np.dot(a_t_eff, lam))
    a_tr_vec = a_tr_scalar * lam
    a_tt_vec = a_t_eff - a_tr_vec

    lam_dot_sq_sum = float(np.dot(lam_dot, lam_dot))
    k1 = guidance_cfg.k1 if axial_control else 0.0
    if axial_control and not (math.isfinite(k1) and k1 > 1.0):
        raise ValueError("Axial cubic guidance requires a finite k1 > 1.")
    N = guidance_cfg.N
    N1 = guidance_cfg.N1 if n1_active is None else n1_active
    N2_hi = guidance_cfg.N2_high
    N2_lo = guidance_cfg.N2_low
    N3_hi = guidance_cfg.N3_high
    N3_lo = guidance_cfg.N3_low

    if guidance_cfg.cubic_formulation == "vector_norm":
        # SO(3) rotationally invariant vector form
        dot_att_ld = float(np.dot(a_tt_vec, lam_dot))
        n3_vec = N3_lo if dot_att_ld <= 0.0 else N3_hi
        a_cmd = (N * v_cl + N1 * lam_dot_sq_sum) * lam_dot + n3_vec * a_tt_vec
        n2 = 1.0
        if axial_control:
            # Scalar variant: oppose the uncontrolled range acceleration
            # r'' = a_Tr + r |lambda_dot|², independent of ECI orientation.
            transverse = r_mag * lam_dot_sq_sum
            n2 = N2_lo if a_tr_scalar + transverse > 0.0 else N2_hi
            a_cmd += ((1.0 - n2) * transverse + k1 * a_tr_scalar) * lam
        return a_cmd, (n2,) * 3, (n3_vec,) * 3

    a_cmd = np.empty(3, dtype=np.float64)
    n2_list: list[float] = []
    n3_list: list[float] = []
    for s in range(3):
        ls = float(lam[s])
        lds = float(lam_dot[s])
        a_tts = float(a_tt_vec[s])
        a_trs = float(a_tr_vec[s])

        # Applying unequal gains to the components of a radial vector
        # would leave a lateral residual even after the axial clamp.
        n2_s = 1.0
        if axial_control:
            n2_s = N2_hi if (ls * lds) <= 0.0 else N2_lo
        # Bang-bang target-maneuver compensation gain N_3s
        n3_s = N3_lo if (a_tts * lds) <= 0.0 else N3_hi
        n2_list.append(n2_s)
        n3_list.append(n3_s)

        a_cmd[s] = (
            N * v_cl * lds
            + N1 * (lds * lds * lds)
            + (1.0 - n2_s) * r_mag * lam_dot_sq_sum * ls
            + k1 * a_trs
            + n3_s * a_tts
        )

    if not axial_control:
        a_cmd -= float(np.dot(a_cmd, lam)) * lam
    return a_cmd, (n2_list[0], n2_list[1], n2_list[2]), (n3_list[0], n3_list[1], n3_list[2])


def yanushevsky_lyapunov_cubic_3d(
    r_t: FloatArray,
    v_t: FloatArray,
    a_t_eff: FloatArray,
    r_m: FloatArray,
    v_m: FloatArray,
    guidance_cfg: GuidanceConfig,
    axial_control: bool = False,
) -> FloatArray:
    """Yanushevsky's 3D ECI Lyapunov-based cubic guidance law."""
    a_cmd, _, _ = yanushevsky_lyapunov_cubic_3d_with_gains(
        r_t, v_t, a_t_eff, r_m, v_m, guidance_cfg, axial_control=axial_control
    )
    return a_cmd


def yanushevsky_rendezvous_3d(
    r_t: FloatArray,
    v_t: FloatArray,
    a_t_eff: FloatArray,
    r_m: FloatArray,
    v_m: FloatArray,
    r0: float,
    lam0: FloatArray,
    guidance_cfg: GuidanceConfig,
) -> tuple[FloatArray, float, FloatArray, FloatArray]:
    """Yanushevsky's 3D conditional soft-capture rendezvous guidance law.

    Guides the KV to a fictitious target ``R^f = R_T - r0 * lam0`` so that
    ``r_f -> 0`` and ``V_M -> V_T``. Near capture, Cartesian feedback avoids
    the singular LOS rate as the vehicle crosses the fictitious target.

    Returns:
        Tuple ``(a_cmd, r_f, lam_f, lam_dot_f)``.
    """
    lam0_unit = lam0 / max(float(np.linalg.norm(lam0)), 1e-12)
    r_f_vec = (r_t - r0 * lam0_unit) - r_m
    r_f = float(np.linalg.norm(r_f_vec))
    v_rel = v_t - v_m
    k2, k3 = guidance_cfg.k2, guidance_cfg.k3
    a_hold = a_t_eff + k2 * v_rel + k3 * r_f_vec

    if r_f < 1e-3:
        return a_hold, r_f, lam0_unit, np.zeros(3, dtype=np.float64)

    lam_f = r_f_vec / r_f
    r_f_dot = float(np.dot(lam_f, v_rel))
    lam_dot_f = (v_rel - lam_f * r_f_dot) / r_f

    # Use Cartesian control within one response time of crossing, or where
    # N1*(v_tol/r)^3 would exceed the linear damping k2*v_tol. Blend over
    # the next such distance so there is no command jump at the boundary.
    v_tol = guidance_cfg.rendezvous_vel_tol_mps
    hold_radius = max(
        guidance_cfg.rendezvous_pos_tol_m,
        float(np.linalg.norm(v_rel)) / math.sqrt(max(k3, 1e-12)),
        (max(guidance_cfg.N1, 0.0) * v_tol**2 / max(k2, 1e-12)) ** (1.0 / 3.0),
        1e-3,
    )
    if r_f <= hold_radius:
        return a_hold, r_f, lam_f, lam_dot_f

    # The hold law already damps transverse velocity by k2. Add only
    # the excess PN gain so opening range never switches damping off.
    extra_pn = max(-guidance_cfg.N * r_f_dot - k2 * r_f, 0.0)
    correction = (
        extra_pn * lam_dot_f
        + guidance_cfg.N1 * (lam_dot_f ** 3)
        + (1.0 - guidance_cfg.rendezvous_N2) * r_f * float(lam_dot_f @ lam_dot_f) * lam_f
    )
    weight = min(r_f / hold_radius - 1.0, 1.0)
    a_cmd = a_hold + weight * correction
    return a_cmd, r_f, lam_f, lam_dot_f
