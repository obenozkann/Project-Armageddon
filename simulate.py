"""Main 3-DOF Guidance & Intercept Simulator runner, benchmark suite, and CLI.

Shares the exact same:
  - decoupled guidance clock (``guidance_dt``)
  - unified midcourse -> terminal handover predicate (``should_handover_to_terminal``)
  - sub-step burnout / max-burn-time splitting
  - force-mass & ideal-accel coupled RK4 integrator with pad normal reaction
  - sub-step Hermite event detector & event-instant state/budget alignment
  - timestamped EKF retrodiction & onboard vs. truth environment separation
with ``realtime_engine.py``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from config import (
    G0,
    LAUNCH_ANGLES_DEG,
    GuidanceLawName,
    SimConfig,
    StateSource,
    build_default_intercept_config,
    build_default_rendezvous_config,
    build_initial_states,
    build_sea_level_intercept_config,
    find_intercept_time_for_altitude,
    launch_rail_axis,
)
from estimation import (
    BallisticEKF,
    MeasurementPacket,
    ObservabilityResult,
    OpticalLosTracker,
    RadarSeekerSensor,
    SeekerCameraModel,
    SeekerCameraState,
    TrackEvent,
    TrackStateManager,
    run_observability_diagnostic,
)
from guidance import (
    apn_3d,
    compute_los_kinematics,
    lambert_guidance,
    pn_3d,
    should_handover_to_terminal,
    tune_n1_for_limit,
    yanushevsky_lyapunov_cubic_3d_with_gains,
    yanushevsky_rendezvous_3d,
)
from physics import (
    ambient_pressure_pa,
    body_incidence_deg,
    air_velocity_scalars,
    atmospheric_density,
    compute_body_nose_axis,
    detect_step_events,
    rk4_step_asteroid_scalars,
    rk4_step_coupled,
    rotate_eci_point_earth,
    select_timestep,
    sound_speed_us76,
    total_env_accel,
)
from vehicle import HunterVehicleDynamics

FloatArray = NDArray[np.float64]

OutcomeType = Literal[
    "PHYSICAL_CONTACT",
    "CLOSEST_APPROACH_ONLY",
    "MISSED_GROUND_IMPACT",
    "MISSED_FLYBY",
    "ASTEROID_GROUND_IMPACT",
    "KV_GROUND_IMPACT",
    "LAUNCH_FAILED_NO_LIFTOFF",
    "RENDEZVOUS_ACHIEVED",
    "TIME_LIMIT",
]


def compute_asteroid_beta(
    beta_init: float,
    ast_mass_kg: float,
    ast_area_m2: float,
    ast_mass0_kg: float,
    ast_area0_m2: float,
    cfg: SimConfig,
) -> float:
    """Return consistent asteroid ballistic coefficient ``beta(t)`` with/without ablation.

    Guarantees ``beta(0) == cfg.asteroid.effective_beta`` identically for both
    ``use_physical_beta=True`` and ``use_physical_beta=False``, preventing a
    t=0 jump between initial planning and dynamics when ablation is enabled.
    """
    ast = cfg.asteroid
    if not ast.ablation_enabled:
        return beta_init
    if ast.use_physical_beta and ast.cd > 0.0 and ast_mass_kg > 1.0:
        return ast_mass_kg / (ast.cd * max(ast_area_m2, 1e-4))
    m_ratio = max(ast_mass_kg, 1.0) / max(ast_mass0_kg, 1.0)
    a_ratio = max(ast_area_m2, 1e-4) / max(ast_area0_m2, 1e-4)
    return max(10.0, beta_init * (m_ratio / a_ratio))


def compute_asteroid_aero_state(
    r_t: FloatArray,
    v_t: FloatArray,
    beta_now: float,
    ast_mass_kg: float,
    cfg: SimConfig,
) -> tuple[float, float, float, float, float, float]:
    """Unified asteroid aerodynamic state using air-relative speed everywhere.

    Returns:
        ``(rho_t, v_air_t, q_dyn_air_pa, hypothetical_drag_mps2,
           applied_drag_mps2, applied_energy_dep_watts)``.
        When ``cfg.asteroid.drag_enabled`` is False, ``applied_drag_mps2`` and
        ``applied_energy_dep_watts`` are strictly ``0.0`` while ``q_dyn_air_pa``
        and ``hypothetical_drag_mps2`` remain available as clearly distinguished
        reference loads.
    """
    p = cfg.physics
    alt = float(np.linalg.norm(r_t)) - p.r_earth
    rho_t = atmospheric_density(
        alt, p.rho0, p.h_scale,
        use_us76=(p.atmosphere_model == "us76"),
        density_scale=p.density_scale,
    )
    if p.earth_rotation_enabled or p.wind_enabled:
        wax, way, waz = air_velocity_scalars(
            float(r_t[0]), float(r_t[1]), float(r_t[2]), alt,
            p.earth_rotation_enabled, p.wind_enabled, p.wind_peak_mps,
        )
        v_air_t = math.sqrt(
            (float(v_t[0]) - wax) ** 2
            + (float(v_t[1]) - way) ** 2
            + (float(v_t[2]) - waz) ** 2
        )
    else:
        v_air_t = float(np.linalg.norm(v_t))

    q_dyn_air_pa = 0.5 * rho_t * v_air_t * v_air_t
    hyp_drag = q_dyn_air_pa / max(beta_now, 1e-6)
    if cfg.asteroid.drag_enabled:
        app_drag = hyp_drag
        app_power = ast_mass_kg * app_drag * v_air_t
    else:
        app_drag = 0.0
        app_power = 0.0
    return rho_t, v_air_t, q_dyn_air_pa, hyp_drag, app_drag, app_power


def build_ground_radar_station_eci(cfg: SimConfig, r_m_init: FloatArray) -> FloatArray:
    """Return fixed Earth-anchored ground radar ECI position (separate from moving KV)."""
    r_e = cfg.physics.r_earth
    if cfg.ekf.ground_radar_offset_m is not None:
        gx, gy, galt = cfg.ekf.ground_radar_offset_m
        r_shell = r_e + galt
        z_sq = max(r_shell * r_shell - gx * gx - gy * gy, 1.0)
        return np.array([gx, gy, math.sqrt(z_sq)], dtype=np.float64)
    # Place ground radar on Earth surface beneath the initial launch/staging site
    gx = float(r_m_init[0])
    gy = float(r_m_init[1])
    z_sq = max(r_e * r_e - gx * gx - gy * gy, 1.0)
    return np.array([gx, gy, math.sqrt(z_sq)], dtype=np.float64)


def asteroid_geom_from_mass(mass_kg: float, density_kg_m3: float) -> tuple[float, float]:
    """Compute sphere ``(area_m2, radius_m)`` from instantaneous ablated mass."""
    m_safe = max(mass_kg, 1.0)
    r_now = ((3.0 * m_safe) / (4.0 * math.pi * max(density_kg_m3, 1.0))) ** (1.0 / 3.0)
    return math.pi * r_now * r_now, r_now


def step_asteroid_ablation(
    r_t: FloatArray,
    v_t: FloatArray,
    mass_kg: float,
    area_m2: float,
    dt: float,
    cfg: SimConfig,
) -> tuple[float, float, float]:
    """Advance asteroid thermal mass ablation identically during standby and flight.

    Returns:
        ``(new_mass_kg, new_area_m2, new_radius_m)``.
    """
    ast = cfg.asteroid
    if (not ast.ablation_enabled) or (not ast.drag_enabled) or mass_kg <= 1.0:
        r_now = math.sqrt(max(area_m2, 0.0) / math.pi)
        return mass_kg, area_m2, r_now

    rho, v_air, _, _, _, _ = compute_asteroid_aero_state(
        r_t, v_t, ast.effective_beta, mass_kg, cfg
    )
    dm = (0.5 * ast.heat_transfer_ch * rho * area_m2 * (v_air ** 3) / max(ast.ablation_heat_q, 1e3)) * dt
    new_mass = max(1.0, mass_kg - dm)
    new_r = ((3.0 * new_mass) / (4.0 * math.pi * max(ast.density_kg_m3, 1.0))) ** (1.0 / 3.0)
    return new_mass, math.pi * new_r * new_r, new_r


def compute_kv_aero_state(
    r_m: FloatArray, v_m: FloatArray, cfg: SimConfig
) -> tuple[float, float, float]:
    """Return ``(air_speed_mps, q_dyn_kv_pa, mach_kv)`` for the Asteroid Hunter craft."""
    p = cfg.physics
    alt = float(np.linalg.norm(r_m)) - p.r_earth
    rho = atmospheric_density(
        alt, p.rho0, p.h_scale,
        use_us76=(p.atmosphere_model == "us76"),
        density_scale=p.density_scale,
    )
    if p.earth_rotation_enabled or p.wind_enabled:
        wax, way, waz = air_velocity_scalars(
            float(r_m[0]), float(r_m[1]), float(r_m[2]), alt,
            p.earth_rotation_enabled, p.wind_enabled, p.wind_peak_mps,
        )
        v_air = math.sqrt(
            (float(v_m[0]) - wax) ** 2
            + (float(v_m[1]) - way) ** 2
            + (float(v_m[2]) - waz) ** 2
        )
    else:
        v_air = float(np.linalg.norm(v_m))
    q_dyn = 0.5 * rho * v_air * v_air
    mach = v_air / max(sound_speed_us76(alt), 1.0)
    return v_air, q_dyn, mach


def compute_initial_intercept_target_time(
    r_t_ref: FloatArray,
    v_t_ref: FloatArray,
    beta_ref: float,
    t_now: float,
    cfg: SimConfig,
) -> tuple[bool, float]:
    """Compute target intercept time using ONLY onboard-accessible state & atmosphere."""
    onboard_phys = cfg.get_onboard_physics()
    if cfg.target_intercept_alt_m is None:
        return True, max(cfg.t_intercept_nominal, t_now + 1.5)

    cur_alt_t = float(np.linalg.norm(r_t_ref)) - onboard_phys.r_earth
    target_alt = cfg.target_intercept_alt_m
    if cur_alt_t <= target_alt + 500.0:
        target_alt = max(1_000.0, cur_alt_t * 0.45)

    reached, dt_rem, _, _ = find_intercept_time_for_altitude(
        r_t0=r_t_ref,
        v_t0=v_t_ref,
        beta_t=beta_ref,
        target_alt_m=target_alt,
        physics_cfg=onboard_phys,
        drag_enabled=cfg.asteroid.drag_enabled,
    )
    if reached:
        return True, t_now + max(dt_rem, 1.5)
    return False, t_now + 15.0


@dataclass
class SimulationResult:
    """Complete telemetry and summary metrics from a single 3-DOF run."""

    label: str
    mode: str
    law: str
    state_source: str
    outcome: OutcomeType
    corridor_alt_km: tuple[float, float]
    t: FloatArray
    r_t: FloatArray
    v_t: FloatArray
    r_m: FloatArray
    v_m: FloatArray
    alt_t_km: FloatArray
    alt_m_km: FloatArray
    range_m: FloatArray             # True separation ||r_t - r_m|| [m]
    standoff_error_m: FloatArray    # Rendezvous r_f (equals range_m in intercept)
    v_rel_norm: FloatArray
    los_rate_norm: FloatArray
    a_cmd_g: FloatArray
    a_act_g: FloatArray
    delta_v_cmd: FloatArray
    delta_v_act: FloatArray
    phase: FloatArray               # 0 = midcourse, 1 = terminal / rendezvous
    beta_hat: FloatArray
    sigma_beta: FloatArray
    r_pip_last: FloatArray
    # Summary metrics (aligned at exact event instant)
    intercept_time_s: float
    intercept_alt_km: float
    miss_distance_m: float
    true_final_range_m: float
    closest_approach_m: float
    closest_approach_time_s: float
    surface_clearance_m: float      # max(0, closest_approach_m - contact_radius)
    closing_speed_mps: float        # -dr/dt [m/s]
    final_rel_speed_mps: float      # ||v_t - v_m|| [m/s]
    total_dv_cmd_mps: float
    total_dv_act_mps: float
    total_impulse_Ns: float
    handover_time_s: float
    handover_reason: str
    min_dt_s: float
    wall_time_s: float
    contact_radius_m: float | None = None
    propellant_remaining_kg: float = 0.0
    propellant_consumed_kg: float = 0.0
    burn_time_s: float = 0.0
    engine_burnout: bool = False
    burnout_reason: str = "NONE"
    kv_max_q_dyn_pa: float = 0.0
    kv_max_aoa_deg: float = 0.0
    kv_max_q_alpha_kpa_deg: float = 0.0
    kv_t_max_q_s: float = 0.0
    kv_max_mach: float = 0.0
    # Audit-3 provenance, constraint, sensor, and track integrity records
    active_models: dict[str, str] = field(default_factory=dict)
    budget_mode_label: str = "CONSTANT_MASS_UNLIMITED"
    strength_exceeded: bool = False
    strength_exceeded_time_s: float = float("nan")
    max_ast_q_dyn_pa: float = 0.0
    infeasible_cmd_count: int = 0
    max_nozzle_slew_rate_deg_s: float = 0.0
    track_state_final: str = "IDEAL_TRUTH"
    last_obs_source: str = "ideal_truth"
    last_obs_age_s: float = 0.0
    valid_obs_count: int = 0
    passive_ir_obs_count: int = 0
    obs_counts_by_source: dict[str, int] = field(default_factory=dict)
    obs_ages_s: list[float] = field(default_factory=list)
    max_coast_duration_s: float = 0.0
    unverified_lock_duration_s: float = 0.0
    track_events: list[TrackEvent] = field(default_factory=list)
    guidance_update_times: list[tuple[float, float]] = field(default_factory=list)
    packet_log: list[tuple[float, float, float, str, bool]] = field(default_factory=list)
    ekf_err_sigma_ratios: list[float] = field(default_factory=list)
    # Audit-4 ballistic provenance, liftoff, clock alignment, and separate IR freshness
    asteroid_r0_eci: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    asteroid_v0_eci: FloatArray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    asteroid_beta_source: str = "explicit_effective_beta"
    asteroid_beta_init: float = 0.0
    asteroid_cd_effective: float = 1.0
    asteroid_mass_final_kg: float = 0.0
    single_body_post_strength: bool = False
    liftoff_time_s: float = 0.0
    initial_rail_speed_mps: float = 0.0
    ekf_time_final_s: float = 0.0
    camera_time_final_s: float = 0.0
    ir_track_active_final: bool = False
    ir_track_state_final: str = "IDEAL_NO_SENSOR"
    last_ir_age_s: float = float("inf")
    stage_separated: bool = False
    stage_separation_time_s: float = -1.0
    ir_terminal_active: bool = False
    ir_handover_time_s: float = -1.0
    optical_tracker_updates: int = 0
    clamped_ir_frame_count: int = 0


class _HistoryBuffer:
    """Growable preallocated ``float64`` telemetry buffer for low overhead."""

    def __init__(self, initial_cap: int = 8192) -> None:
        self.cap = initial_cap
        self.n = 0
        self._alloc(initial_cap)

    def _alloc(self, cap: int) -> None:
        self.t = np.empty(cap, dtype=np.float64)
        self.r_t = np.empty((cap, 3), dtype=np.float64)
        self.v_t = np.empty((cap, 3), dtype=np.float64)
        self.r_m = np.empty((cap, 3), dtype=np.float64)
        self.v_m = np.empty((cap, 3), dtype=np.float64)
        self.alt_t_km = np.empty(cap, dtype=np.float64)
        self.alt_m_km = np.empty(cap, dtype=np.float64)
        self.range_m = np.empty(cap, dtype=np.float64)
        self.standoff_error_m = np.empty(cap, dtype=np.float64)
        self.v_rel_norm = np.empty(cap, dtype=np.float64)
        self.los_rate_norm = np.empty(cap, dtype=np.float64)
        self.a_cmd_g = np.empty(cap, dtype=np.float64)
        self.a_act_g = np.empty(cap, dtype=np.float64)
        self.delta_v_cmd = np.empty(cap, dtype=np.float64)
        self.delta_v_act = np.empty(cap, dtype=np.float64)
        self.phase = np.empty(cap, dtype=np.float64)
        self.beta_hat = np.empty(cap, dtype=np.float64)
        self.sigma_beta = np.empty(cap, dtype=np.float64)

    def _grow(self) -> None:
        new_cap = self.cap * 2
        old_n = self.n
        arrays_1d = [
            "t", "alt_t_km", "alt_m_km", "range_m", "standoff_error_m",
            "v_rel_norm", "los_rate_norm", "a_cmd_g", "a_act_g",
            "delta_v_cmd", "delta_v_act", "phase", "beta_hat", "sigma_beta",
        ]
        arrays_2d = ["r_t", "v_t", "r_m", "v_m"]
        for name in arrays_1d:
            old = getattr(self, name)
            new = np.empty(new_cap, dtype=np.float64)
            new[:old_n] = old[:old_n]
            setattr(self, name, new)
        for name in arrays_2d:
            old = getattr(self, name)
            new = np.empty((new_cap, 3), dtype=np.float64)
            new[:old_n] = old[:old_n]
            setattr(self, name, new)
        self.cap = new_cap

    def append(
        self,
        t: float,
        r_t: FloatArray,
        v_t: FloatArray,
        r_m: FloatArray,
        v_m: FloatArray,
        alt_t_km: float,
        alt_m_km: float,
        rng_m: float,
        standoff_err_m: float,
        v_rel_norm: float,
        los_rate: float,
        a_cmd_g: float,
        a_act_g: float,
        dv_cmd: float,
        dv_act: float,
        phase: float,
        beta_hat: float,
        sigma_beta: float,
    ) -> None:
        if self.n >= self.cap:
            self._grow()
        i = self.n
        self.t[i] = t
        self.r_t[i] = r_t
        self.v_t[i] = v_t
        self.r_m[i] = r_m
        self.v_m[i] = v_m
        self.alt_t_km[i] = alt_t_km
        self.alt_m_km[i] = alt_m_km
        self.range_m[i] = rng_m
        self.standoff_error_m[i] = standoff_err_m
        self.v_rel_norm[i] = v_rel_norm
        self.los_rate_norm[i] = los_rate
        self.a_cmd_g[i] = a_cmd_g
        self.a_act_g[i] = a_act_g
        self.delta_v_cmd[i] = dv_cmd
        self.delta_v_act[i] = dv_act
        self.phase[i] = phase
        self.beta_hat[i] = beta_hat
        self.sigma_beta[i] = sigma_beta
        self.n = i + 1


def _target_maneuver_accel(
    r_t: FloatArray, v_t: FloatArray, mag_mps2: float
) -> FloatArray:
    """Optional transverse perturbation acceleration perpendicular to velocity."""
    if mag_mps2 == 0.0:
        return np.zeros(3, dtype=np.float64)
    v_norm = float(np.linalg.norm(v_t))
    if v_norm < 1e-6:
        return np.zeros(3, dtype=np.float64)
    v_hat = v_t / v_norm
    r_hat = r_t / max(float(np.linalg.norm(r_t)), 1.0)
    perp = np.cross(v_hat, r_hat)
    p_norm = float(np.linalg.norm(perp))
    if p_norm < 1e-9:
        return np.zeros(3, dtype=np.float64)
    return mag_mps2 * (perp / p_norm)


def _format_label(cfg: SimConfig) -> str:
    law_map = {
        "pn": "PN (3D)",
        "apn": "APN (3D)",
        "yanushevsky_cubic": "Yanushevsky Cubic",
        "rendezvous": "Yanushevsky Rendezvous",
    }
    law_str = law_map.get(cfg.guidance.law, cfg.guidance.law)
    src_str = "EKF" if cfg.state_source == "ekf" else "Ideal"
    if cfg.vehicle.axial_control and cfg.mode == "intercept":
        return f"{law_str} + Axial [{src_str}]"
    return f"{law_str} [{src_str}]"


def run_simulation(
    cfg: SimConfig,
    label: str | None = None,
) -> SimulationResult:
    """Execute one complete 3-DOF intercept or rendezvous simulation."""
    t_wall_start = time.perf_counter()

    r_t, v_t, r_m, v_m = build_initial_states(cfg)
    r_t0_rec = r_t.copy()
    v_t0_rec = v_t.copy()
    kv = HunterVehicleDynamics(cfg.vehicle)
    buf = _HistoryBuffer(initial_cap=8192)

    is_rendezvous = cfg.mode == "rendezvous"
    use_ekf = cfg.state_source == "ekf"
    physics = cfg.physics
    onboard_phys = cfg.get_onboard_physics()
    gcfg = cfg.guidance
    vcfg = cfg.vehicle
    r_e = physics.r_earth
    beta_t_true_init = cfg.asteroid.effective_beta
    beta_m = physics.kv_beta

    force_mass_mode = vcfg.propulsion_model == "force_mass"
    use_mass_drag = vcfg.use_mass_dependent_drag or force_mass_mode
    kv_cd_area = max(vcfg.kv_cd * vcfg.kv_ref_area_m2, 1e-6)

    # Asteroid mass / ablating radius state & strength-threshold tracking
    ast_mass0_kg = cfg.asteroid.mass_kg
    ast_area0_m2 = cfg.asteroid.area_m2
    ast_mass_kg = ast_mass0_kg
    ast_area_m2 = ast_area0_m2
    ast_radius_m = cfg.asteroid.radius_m
    strength_exceeded = False
    strength_exceeded_time_s = float("nan")
    max_ast_q_dyn_pa = 0.0

    # Pad resting constraint (true rest launch when kv_launch_from_rest and rail_speed==0)
    on_pad = (
        cfg.kv_launch_from_rest
        and cfg.kv_rail_speed_mps <= 1e-6
        and cfg.kv_launch_alt_m <= 1.0
    )
    liftoff_time_s = float("nan") if on_pad else 0.0
    initial_rail_speed_mps = cfg.kv_rail_speed_mps if cfg.kv_launch_from_rest else float(np.linalg.norm(v_m))
    init_nose = (
        launch_rail_axis(cfg, r_m) if cfg.kv_launch_from_rest
        else compute_body_nose_axis(r_m, v_m, kv_launched=True)
    )
    kv.init_nozzle_direction(init_nose)

    # Fixed Earth-anchored ground radar station (independent from moving KV)
    r_radar_station = build_ground_radar_station_eci(cfg, r_m)

    # Engine-owned persistent seeker camera & track lifecycle manager
    seeker_cam = SeekerCameraModel(cfg.seeker, cfg.physics)
    seeker_cam.reset(init_nose)
    track_mgr = TrackStateManager(cfg.state_source, cfg.ekf, ir_stale_timeout_s=cfg.seeker.ir_stale_timeout_s)

    # Initialize EKF + sensor (using onboard nominal physics — no truth leakage!)
    ekf: BallisticEKF | None = None
    sensor: RadarSeekerSensor | None = None
    ekf_sample_idx = 1
    next_ekf_t = cfg.ekf.ts
    if use_ekf:
        sensor = RadarSeekerSensor(cfg.ekf, r_earth=r_e)
        init_pos_noise = sensor.rng.normal(0.0, 2.0, size=3).astype(np.float64)
        init_vel_noise = sensor.rng.normal(0.0, 1.0, size=3).astype(np.float64)
        x0 = np.concatenate([
            r_t + init_pos_noise,
            v_t + init_vel_noise,
            np.array([cfg.ekf.beta_init], dtype=np.float64),
        ])
        ekf = BallisticEKF(x0, cfg.ekf, onboard_phys, t0=0.0)

    # Determine initial intercept target time from onboard-available state ONLY
    r_t_plan0 = ekf.r_hat if (use_ekf and ekf is not None) else r_t
    v_t_plan0 = ekf.v_hat if (use_ekf and ekf is not None) else v_t
    beta_plan0 = ekf.beta_hat if (use_ekf and ekf is not None) else beta_t_true_init
    reached_plan, t_intercept_target = compute_initial_intercept_target_time(
        r_t_plan0, v_t_plan0, beta_plan0, 0.0, cfg
    )

    in_midcourse = (not is_rendezvous) and gcfg.midcourse_enabled and reached_plan
    handover_time = 0.0 if not in_midcourse else -1.0
    handover_reason = "NONE" if in_midcourse else "DIRECT_TERMINAL"
    n1_tuned = (not gcfg.auto_tune_N1) or is_rendezvous
    n1_active = gcfg.N1

    # Independent flight-computer clocks (fixed integer grids — never drift!)
    g_dt = max(gcfg.guidance_dt, 1e-6)
    guidance_anchor_t = 0.0
    guidance_tick_idx = 0
    next_guidance_t = 0.0
    next_midcourse_t = 0.0
    a_mid_cached = np.zeros(3, dtype=np.float64)
    a_cmd_held = np.zeros(3, dtype=np.float64)
    r_pip_last = r_t.copy()
    dv_mid_mag = float("inf")
    optical_tracker = OpticalLosTracker(seed=cfg.ekf.seed)
    ir_terminal_active = False
    ir_handover_time_s = -1.0
    guidance_update_times: list[tuple[float, float]] = []
    packet_log: list[tuple[float, float, float, str, bool]] = []
    ekf_err_sigma_ratios: list[float] = []

    # Initialize seeker camera at t = 0
    _, _, q_ast0, _, _, p_ast0 = compute_asteroid_aero_state(r_t, v_t, beta_t_true_init, ast_mass_kg, cfg)
    max_ast_q_dyn_pa = q_ast0
    if q_ast0 > cfg.asteroid.strength_pa:
        strength_exceeded = True
        strength_exceeded_time_s = 0.0
    cam_state: SeekerCameraState = seeker_cam.update(
        0.0, r_m, v_m, True, r_t, r_t_plan0, ast_radius_m, p_ast0,
        r_e, cfg.state_source, track_mgr.track_state, is_midcourse=in_midcourse,
        body_axis=init_nose,
        v_t_true=v_t,
        in_free_flight=(not on_pad), t_now=0.0,
    )

    t = 0.0
    min_dt_used = physics.dt_coarse
    outcome: OutcomeType = "TIME_LIMIT"

    t_event = cfg.t_max
    alt_event_km = (float(np.linalg.norm(r_t)) - r_e) * 1e-3
    miss_dist = float(np.linalg.norm(r_t - r_m))
    true_final_range = miss_dist
    best_ca_m = float("inf")
    best_ca_t = 0.0
    missed_pass = False
    v_cl_event = 0.0
    v_rel_event = 0.0
    rv_dwell_elapsed = 0.0

    lam0 = np.asarray(gcfg.rendezvous_los_unit, dtype=np.float64)
    lam0 = lam0 / max(float(np.linalg.norm(lam0)), 1e-12)
    r0_standoff = gcfg.rendezvous_standoff_m
    capture_axis = lam0

    step_idx = 0
    zero_vec = np.zeros(3, dtype=np.float64)
    a_phys_prev = np.zeros(3, dtype=np.float64)

    while t < cfg.t_max - 1e-12:
        # Consistent asteroid beta(t) and physical contact radius (updating with ablation!)
        beta_now = compute_asteroid_beta(
            beta_t_true_init, ast_mass_kg, ast_area_m2, ast_mass0_kg, ast_area0_m2, cfg
        )
        contact_radius_now: float | None = (
            (ast_radius_m + max(vcfg.kv_radius_m, 0.0))
            if (ast_radius_m + max(vcfg.kv_radius_m, 0.0)) > 0.0
            else None
        )

        # Record asteroid & KV aero load telemetry strictly in the physics step
        _, _, q_ast_now, _, _, p_ast_now = compute_asteroid_aero_state(
            r_t, v_t, beta_now, ast_mass_kg, cfg
        )
        if q_ast_now > max_ast_q_dyn_pa:
            max_ast_q_dyn_pa = q_ast_now
        if (not strength_exceeded) and q_ast_now > cfg.asteroid.strength_pa:
            strength_exceeded = True
            strength_exceeded_time_s = t

        _, kv_q_dyn, kv_mach = compute_kv_aero_state(r_m, v_m, cfg)
        kv.record_aero_load(kv_q_dyn, kv_mach, t, body_incidence_deg(r_m, v_m, cam_state.body_nose_axis, physics))
        kv_p_amb = ambient_pressure_pa(r_m, physics) if vcfg.use_altitude_thrust else 0.0

        # Select state fed into onboard guidance
        if use_ekf and ekf is not None:
            r_t_g = ekf.r_hat
            v_t_g = ekf.v_hat
            beta_t_g = ekf.beta_hat
            sigma_b_g = ekf.sigma_beta
        else:
            r_t_g = r_t
            v_t_g = v_t
            beta_t_g = beta_now
            sigma_b_g = 0.0

        _, rng_true, lam_true, v_rel_true, v_cl_true, lam_dot_true_vec, lam_dot_norm_true = (
            compute_los_kinematics(r_t, v_t, r_m, v_m)
        )
        v_rel_norm_true = float(np.linalg.norm(v_rel_true))

        if rng_true < best_ca_m:
            best_ca_m = rng_true
            best_ca_t = t

        if use_ekf:
            _, rng_g, lam_g, _, v_cl_g, lam_dot_g, lam_dot_norm_g = compute_los_kinematics(
                r_t_g, v_t_g, r_m, v_m
            )
        else:
            rng_g = rng_true
            lam_g = lam_true
            v_cl_g = v_cl_true
            lam_dot_g = lam_dot_true_vec
            lam_dot_norm_g = lam_dot_norm_true

        # Radar Cutoff (default 25 km) -> Pure IR-only gimbal-angle + FPA pixel guidance handover
        if (
            (not ir_terminal_active)
            and use_ekf
            and (not is_rendezvous)
            and cfg.seeker.use_passive_ir_measurement
            and cfg.ekf.radar_cutoff_range_m > 0.0
            and (not on_pad)
            and rng_g <= cfg.ekf.radar_cutoff_range_m
        ):
            ir_terminal_active = True
            ir_handover_time_s = t
            optical_tracker.activate(lam_g, lam_dot_g)
            if in_midcourse:
                in_midcourse = False
                handover_time = t
                handover_reason = "IR_HANDOVER"
                guidance_anchor_t = t
                guidance_tick_idx = 0
                next_guidance_t = t
                if vcfg.staging_enabled and vcfg.separate_on_handover and kv.stage_index == 1:
                    kv.separate_stage(t)
                vel_u = compute_body_nose_axis(r_m, v_m, kv_launched=(not on_pad))
                kv.on_phase_transition(
                    los_unit=lam_g,
                    is_midcourse=False,
                    vel_unit=vel_u,
                    axial_control_override=None,
                    pressure_pa=kv_p_amb,
                    q_pa=kv_q_dyn,
                    mach=kv_mach,
                )

        # Zarchan adaptive physics timestep
        if is_rendezvous or missed_pass or on_pad:
            dt_base = physics.dt_coarse
        else:
            t_go = (rng_true / v_cl_true) if v_cl_true > 1.0 else float("inf")
            dt_base = select_timestep(t_go, physics)
        if dt_base < min_dt_used:
            min_dt_used = dt_base

        # Unified midcourse -> terminal handover check (exact same predicate as realtime_engine)
        if in_midcourse:
            t_go_est = (rng_g / v_cl_g) if v_cl_g > 1.0 else float("inf")
            if t >= next_midcourse_t - 1e-12:
                a_mid_cached, r_pip_last, _, dv_mid_mag = lambert_guidance(
                    r_t=r_t_g,
                    v_t=v_t_g,
                    beta_t=beta_t_g,
                    r_m=r_m,
                    v_m=v_m,
                    t_current=t,
                    t_f=t_intercept_target,
                    a_midcourse_mag=kv.acceleration_limits(kv_p_amb)[0],
                    dt_step=max(g_dt, dt_base),
                    physics_cfg=onboard_phys,
                    guidance_cfg=gcfg,
                    target_drag=cfg.asteroid.drag_enabled,
                    beta_m=kv.drag_beta(onboard_phys.kv_beta),
                )
                next_midcourse_t = t + gcfg.midcourse_update_dt

            do_ho, ho_reason = should_handover_to_terminal(
                dv_mid_mag, t_go_est, t, t_intercept_target, 0.0, gcfg
            )
            if do_ho:
                in_midcourse = False
                handover_time = t
                handover_reason = ho_reason
                guidance_anchor_t = t
                guidance_tick_idx = 0
                next_guidance_t = t  # Immediately compute first terminal guidance command
                if vcfg.staging_enabled and vcfg.separate_on_handover and kv.stage_index == 1:
                    kv.separate_stage(t)
                vel_u = compute_body_nose_axis(r_m, v_m, kv_launched=(not on_pad))
                kv.on_phase_transition(
                    los_unit=lam_g,
                    is_midcourse=False,
                    vel_unit=vel_u,
                    axial_control_override=True if is_rendezvous else None,
                    pressure_pa=kv_p_amb,
                    q_pa=kv_q_dyn,
                    mach=kv_mach,
                )

        # True perturbation vs onboard assumed target acceleration (no truth leakage in EKF!)
        a_t_man_true = _target_maneuver_accel(r_t, v_t, cfg.asteroid.a_maneuver_mps2)
        a_t_man_onboard = zero_vec if use_ekf else a_t_man_true

        # Decoupled fixed-rate flight-computer guidance update (exact integer grid!)
        vel_unit = compute_body_nose_axis(r_m, v_m, kv_launched=(not on_pad))
        use_axial_now = True if is_rendezvous else vcfg.axial_control
        if t >= next_guidance_t - 1e-12:
            t_planned_g = next_guidance_t
            a_t_env_g = total_env_accel(
                r_t_g, v_t_g, beta_t_g, onboard_phys, drag_enabled=cfg.asteroid.drag_enabled
            )
            beta_m_onboard = kv.drag_beta(onboard_phys.kv_beta)
            a_m_env_g = total_env_accel(
                r_m, v_m, beta_m_onboard, onboard_phys, drag_enabled=onboard_phys.kv_drag_enabled,
                body=kv.body_axis if vcfg.enforce_tvc_slew else None,
                vehicle=vcfg, vehicle_mass_kg=kv.current_mass_kg,
                ref_area_m2=kv.active_ref_area_m2,
            )
            a_t_eff = (a_t_env_g + a_t_man_onboard) - a_m_env_g

            can_steer_now = kv.propellant_available or (
                vcfg.use_hybrid_aero_maneuver and (not in_midcourse) and kv_q_dyn > 1.0
            )
            if missed_pass or not can_steer_now:
                a_cmd_raw = zero_vec
            elif in_midcourse:
                a_cmd_raw = a_mid_cached
            elif is_rendezvous:
                a_cmd_raw, _, capture_axis, _ = yanushevsky_rendezvous_3d(
                    r_t=r_t_g,
                    v_t=v_t_g,
                    a_t_eff=a_t_eff,
                    r_m=r_m,
                    v_m=v_m,
                    r0=r0_standoff,
                    lam0=lam0,
                    guidance_cfg=gcfg,
                )
            else:
                los_override: tuple[FloatArray, FloatArray] | None = None
                if ir_terminal_active:
                    lam_opt, lam_dot_opt = optical_tracker.step(
                        g_dt, cam_state, b_sig_floor_rad=cfg.ekf.optical_angle_sigma_rad,
                    )
                    los_override = (lam_opt, lam_dot_opt)
                    lam_g = lam_opt
                    lam_dot_norm_g = float(np.linalg.norm(lam_dot_opt))

                if not n1_tuned and gcfg.law == "yanushevsky_cubic":
                    n1_active = tune_n1_for_limit(lam_dot_norm_g, gcfg.N1_budget_g * G0)
                    n1_tuned = True

                if gcfg.law == "pn":
                    a_cmd_raw = pn_3d(r_t_g, v_t_g, r_m, v_m, N=gcfg.N, los_override=los_override)
                elif gcfg.law == "apn":
                    a_cmd_raw = apn_3d(r_t_g, v_t_g, a_t_eff, r_m, v_m, N=gcfg.N, los_override=los_override)
                elif gcfg.law == "yanushevsky_cubic":
                    a_cmd_raw, _, _ = yanushevsky_lyapunov_cubic_3d_with_gains(
                        r_t=r_t_g,
                        v_t=v_t_g,
                        a_t_eff=a_t_eff,
                        r_m=r_m,
                        v_m=v_m,
                        guidance_cfg=gcfg,
                        axial_control=vcfg.axial_control,
                        n1_active=n1_active,
                        los_override=los_override,
                    )
                else:
                    raise ValueError(f"Unsupported guidance law: {gcfg.law}")

            a_cmd_held = kv.saturate_command(
                a_cmd_raw,
                los_unit=capture_axis if is_rendezvous else lam_g,
                vel_unit=vel_unit,
                is_midcourse=in_midcourse,
                axial_control_override=use_axial_now,
                dt_slew=g_dt,
                pressure_pa=kv_p_amb,
                q_pa=kv_q_dyn,
                mach=kv_mach,
            )
            guidance_update_times.append((t_planned_g, t))
            guidance_tick_idx += 1
            next_guidance_t = guidance_anchor_t + guidance_tick_idx * g_dt

        # Hold the active optical/fictitious LOS with the command between computer ticks.
        if is_rendezvous:
            lam_g = capture_axis
        elif ir_terminal_active:
            lam_g = optical_tracker.lam_hat

        # Event-aligned physics step clamping: hit exact guidance, EKF sample, and packet delivery times!
        dt_target = dt_base
        if next_guidance_t > t + 1e-12 and (next_guidance_t - t) < dt_target:
            dt_target = next_guidance_t - t
        if use_ekf and sensor is not None:
            if next_ekf_t > t + 1e-12 and (next_ekf_t - t) < dt_target:
                dt_target = next_ekf_t - t
            t_deliv = sensor.next_delivery_time()
            if t_deliv > t + 1e-12 and (t_deliv - t) < dt_target:
                dt_target = t_deliv - t
        if t + dt_target > cfg.t_max:
            dt_target = max(1e-9, cfg.t_max - t)

        can_actuate = kv.propellant_available or (
            vcfg.use_hybrid_aero_maneuver and (not in_midcourse) and kv_q_dyn > 1.0
        )
        a_cmd_lim = a_cmd_held if can_actuate else zero_vec

        # Check no-liftoff condition if resting on sea-level pad with no propellant
        if on_pad and not kv.propellant_available:
            outcome = "LAUNCH_FAILED_NO_LIFTOFF"
            t_event = t
            alt_event_km = (float(np.linalg.norm(r_t)) - r_e) * 1e-3
            true_final_range = rng_true
            miss_dist = rng_true
            v_rel_event = v_rel_norm_true
            v_cl_event = v_cl_true
            buf.append(
                t=t, r_t=r_t, v_t=v_t, r_m=r_m, v_m=v_m,
                alt_t_km=alt_event_km, alt_m_km=(float(np.linalg.norm(r_m)) - r_e) * 1e-3,
                rng_m=rng_true, standoff_err_m=rng_true,
                v_rel_norm=v_rel_norm_true, los_rate=lam_dot_norm_true,
                a_cmd_g=0.0, a_act_g=0.0, dv_cmd=kv.delta_v_cmd, dv_act=kv.delta_v_actual,
                phase=0.0, beta_hat=beta_t_g, sigma_beta=sigma_b_g,
            )
            break

        # Log telemetry at start of step
        record_now = (dt_target >= physics.dt_coarse) or (step_idx % 5 == 0)
        if record_now:
            alt_t_km = (float(np.linalg.norm(r_t)) - r_e) * 1e-3
            alt_m_km = (float(np.linalg.norm(r_m)) - r_e) * 1e-3
            standoff_err = (
                float(np.linalg.norm((r_t - r0_standoff * lam0) - r_m))
                if is_rendezvous
                else rng_true
            )
            a_act_now = kv.clamp_actual_accel(
                lam_g, vel_unit=vel_unit, is_midcourse=in_midcourse, axial_control_override=use_axial_now,
                pressure_pa=kv_p_amb, q_pa=kv_q_dyn, mach=kv_mach,
            )
            buf.append(
                t=t, r_t=r_t, v_t=v_t, r_m=r_m, v_m=v_m,
                alt_t_km=alt_t_km, alt_m_km=alt_m_km,
                rng_m=rng_true, standoff_err_m=standoff_err,
                v_rel_norm=v_rel_norm_true, los_rate=lam_dot_norm_true,
                a_cmd_g=float(np.linalg.norm(a_cmd_lim)) / G0,
                a_act_g=float(np.linalg.norm(a_act_now)) / G0,
                dv_cmd=kv.delta_v_cmd, dv_act=kv.delta_v_actual,
                phase=0.0 if in_midcourse else 1.0,
                beta_hat=beta_t_g, sigma_beta=sigma_b_g,
            )

        # Sub-step burnout splitting (exact max_burn_time_s + exact RK4 propellant depletion!)
        a_act_curr = kv.clamp_actual_accel(
            lam_g, vel_unit=vel_unit, is_midcourse=in_midcourse, axial_control_override=use_axial_now,
            pressure_pa=kv_p_amb, q_pa=kv_q_dyn, mach=kv_mach,
        )
        dt_burn, burn_reason = kv.compute_burn_substep_dt(dt_target, a_cmd_lim, a_act_curr)
        if burn_reason != "NONE" and dt_burn < dt_target - 1e-12:
            substeps: list[tuple[float, bool, str]] = []
            if dt_burn > 1e-12:
                substeps.append((dt_burn, True, burn_reason))
            else:
                kv.force_burnout(burn_reason)
            rem_dt = dt_target - dt_burn
            if rem_dt > 1e-12:
                substeps.append((rem_dt, False, "NONE"))
        else:
            substeps = [(dt_target, kv.propellant_available, "NONE")]

        terminated = False
        sub_idx = 0
        while sub_idx < len(substeps):
            dt_sub, prop_flag, force_reason_after = substeps[sub_idx]
            sub_idx += 1
            cmd_sub = (
                a_cmd_lim
                if (prop_flag or (vcfg.use_hybrid_aero_maneuver and (not in_midcourse)))
                else zero_vec
            )
            step_dry_mass = kv.active_dry_mass_kg
            step_isp_s = kv.acceleration_limits(kv_p_amb, in_midcourse)[3]
            step_cd_area = kv.active_cd_area
            step_ref_area = kv.active_ref_area_m2
            (
                new_rt, new_vt, new_rm, new_vm,
                new_af, new_am, new_jm,
                a_phys_end, dv_actual_step, new_mass, impulse_step, lifted_off, new_ast_mass,
            ) = rk4_step_coupled(
                r_t=r_t, v_t=v_t, beta_t=beta_now, target_drag=cfg.asteroid.drag_enabled,
                a_t_man=a_t_man_true if cfg.asteroid.a_maneuver_mps2 != 0.0 else zero_vec,
                r_m=r_m, v_m=v_m, beta_m=beta_m, kv_drag=physics.kv_drag_enabled,
                a_f=kv.a_f, a_m_act=kv.a_act, j_m_act=kv.j_act, a_cmd_lim=cmd_sub,
                tau_seeker=vcfg.tau_seeker, omega_m=vcfg.omega_m, zeta=vcfg.zeta,
                dt=dt_sub, physics_cfg=physics,
                los_unit=lam_g, is_midcourse=in_midcourse, use_axial=use_axial_now,
                a_mid_max=kv.a_midcourse_max, a_lat_max=kv.a_lat_max, a_ax_max=kv.a_axial_max,
                propellant_ok=prop_flag,
                force_mass_mode=force_mass_mode,
                kv_mass_kg=kv.current_mass_kg,
                kv_dry_mass_kg=step_dry_mass,
                kv_isp_s=vcfg.isp_s,
                max_mid_thrust_N=vcfg.max_midcourse_thrust_N,
                max_lat_thrust_N=vcfg.max_lateral_thrust_N,
                max_ax_thrust_N=vcfg.max_axial_thrust_N,
                use_mass_drag=use_mass_drag,
                kv_cd_area=step_cd_area,
                enforce_tvc_slew=vcfg.enforce_tvc_slew,
                tvc_slew_rad=kv.tvc_slew_rad,
                on_pad_constraint=on_pad,
                boost_turn=kv.attitude_turn(vel_unit),
                vehicle=vcfg, rail_axis=kv.body_axis if on_pad else None,
                kv_ref_area_m2=step_ref_area,
                prev_nozzle_dir=kv.nozzle_dir,
                tvc_slew_rate_rad_s=kv.tvc_slew_rate_rad_s,
                track_propellant_mass=vcfg.mass_depletion_active,
                ast_ablation=cfg.asteroid.ablation_enabled,
                ast_mass_kg=ast_mass_kg,
                ast_mass0_kg=ast_mass0_kg,
                ast_area0_m2=ast_area0_m2,
                ast_density_kg_m3=cfg.asteroid.density_kg_m3,
                ast_cd=cfg.asteroid.cd,
                ast_use_physical_beta=cfg.asteroid.use_physical_beta,
                ast_ch=cfg.asteroid.heat_transfer_ch,
                ast_q_abl=cfg.asteroid.ablation_heat_q,
                ast_beta_init=beta_t_true_init,
            )
            # Exact sub-step propellant depletion split if dv_actual_step > remaining budget!
            if prop_flag and vcfg.enforce_propellant_budget:
                dv_rem = kv.dv_budget_at_isp(step_isp_s)
                if dv_actual_step > dv_rem * (1.0 + 1e-4) and dv_rem > 0.0:
                    # Bisect exact dt_fuel in [0, dt_sub] where dv_actual(dt_fuel) == dv_rem
                    lo_f, hi_f = 0.0, dt_sub
                    for _ in range(18):
                        mid_f = 0.5 * (lo_f + hi_f)
                        res_mid = rk4_step_coupled(
                            r_t=r_t, v_t=v_t, beta_t=beta_now, target_drag=cfg.asteroid.drag_enabled,
                            a_t_man=a_t_man_true if cfg.asteroid.a_maneuver_mps2 != 0.0 else zero_vec,
                            r_m=r_m, v_m=v_m, beta_m=beta_m, kv_drag=physics.kv_drag_enabled,
                            a_f=kv.a_f, a_m_act=kv.a_act, j_m_act=kv.j_act, a_cmd_lim=cmd_sub,
                            tau_seeker=vcfg.tau_seeker, omega_m=vcfg.omega_m, zeta=vcfg.zeta,
                            dt=mid_f, physics_cfg=physics,
                            los_unit=lam_g, is_midcourse=in_midcourse, use_axial=use_axial_now,
                            a_mid_max=kv.a_midcourse_max, a_lat_max=kv.a_lat_max, a_ax_max=kv.a_axial_max,
                            propellant_ok=True,
                            force_mass_mode=force_mass_mode,
                            kv_mass_kg=kv.current_mass_kg,
                            kv_dry_mass_kg=step_dry_mass,
                            kv_isp_s=vcfg.isp_s,
                            max_mid_thrust_N=vcfg.max_midcourse_thrust_N,
                            max_lat_thrust_N=vcfg.max_lateral_thrust_N,
                            max_ax_thrust_N=vcfg.max_axial_thrust_N,
                            use_mass_drag=use_mass_drag,
                            kv_cd_area=step_cd_area,
                            enforce_tvc_slew=vcfg.enforce_tvc_slew,
                            tvc_slew_rad=kv.tvc_slew_rad,
                            on_pad_constraint=on_pad,
                            boost_turn=kv.attitude_turn(vel_unit),
                            vehicle=vcfg, rail_axis=kv.body_axis if on_pad else None,
                            kv_ref_area_m2=step_ref_area,
                            prev_nozzle_dir=kv.nozzle_dir,
                            tvc_slew_rate_rad_s=kv.tvc_slew_rate_rad_s,
                            track_propellant_mass=vcfg.mass_depletion_active,
                            ast_ablation=cfg.asteroid.ablation_enabled,
                            ast_mass_kg=ast_mass_kg,
                            ast_mass0_kg=ast_mass0_kg,
                            ast_area0_m2=ast_area0_m2,
                            ast_density_kg_m3=cfg.asteroid.density_kg_m3,
                            ast_cd=cfg.asteroid.cd,
                            ast_use_physical_beta=cfg.asteroid.use_physical_beta,
                            ast_ch=cfg.asteroid.heat_transfer_ch,
                            ast_q_abl=cfg.asteroid.ablation_heat_q,
                            ast_beta_init=beta_t_true_init,
                        )
                        if res_mid[8] <= dv_rem:
                            lo_f = mid_f
                        else:
                            hi_f = mid_f
                    dt_fuel = lo_f
                    rem_after = dt_sub - dt_fuel
                    if rem_after > 1e-12:
                        substeps.insert(sub_idx, (rem_after, False, "NONE"))
                    dt_sub = dt_fuel
                    force_reason_after = "PROPELLANT_DEPLETED"
                    (
                        new_rt, new_vt, new_rm, new_vm,
                        new_af, new_am, new_jm,
                        a_phys_end, dv_actual_step, new_mass, impulse_step, lifted_off, new_ast_mass,
                    ) = rk4_step_coupled(
                        r_t=r_t, v_t=v_t, beta_t=beta_now, target_drag=cfg.asteroid.drag_enabled,
                        a_t_man=a_t_man_true if cfg.asteroid.a_maneuver_mps2 != 0.0 else zero_vec,
                        r_m=r_m, v_m=v_m, beta_m=beta_m, kv_drag=physics.kv_drag_enabled,
                        a_f=kv.a_f, a_m_act=kv.a_act, j_m_act=kv.j_act, a_cmd_lim=cmd_sub,
                        tau_seeker=vcfg.tau_seeker, omega_m=vcfg.omega_m, zeta=vcfg.zeta,
                        dt=dt_sub, physics_cfg=physics,
                        los_unit=lam_g, is_midcourse=in_midcourse, use_axial=use_axial_now,
                        a_mid_max=kv.a_midcourse_max, a_lat_max=kv.a_lat_max, a_ax_max=kv.a_axial_max,
                        propellant_ok=True,
                        force_mass_mode=force_mass_mode,
                        kv_mass_kg=kv.current_mass_kg,
                        kv_dry_mass_kg=step_dry_mass,
                        kv_isp_s=vcfg.isp_s,
                        max_mid_thrust_N=vcfg.max_midcourse_thrust_N,
                        max_lat_thrust_N=vcfg.max_lateral_thrust_N,
                        max_ax_thrust_N=vcfg.max_axial_thrust_N,
                        use_mass_drag=use_mass_drag,
                        kv_cd_area=step_cd_area,
                        enforce_tvc_slew=vcfg.enforce_tvc_slew,
                        tvc_slew_rad=kv.tvc_slew_rad,
                        on_pad_constraint=on_pad,
                        boost_turn=kv.attitude_turn(vel_unit),
                        vehicle=vcfg, rail_axis=kv.body_axis if on_pad else None,
                        kv_ref_area_m2=step_ref_area,
                        prev_nozzle_dir=kv.nozzle_dir,
                        tvc_slew_rate_rad_s=kv.tvc_slew_rate_rad_s,
                        track_propellant_mass=vcfg.mass_depletion_active,
                        ast_ablation=cfg.asteroid.ablation_enabled,
                        ast_mass_kg=ast_mass_kg,
                        ast_mass0_kg=ast_mass0_kg,
                        ast_area0_m2=ast_area0_m2,
                        ast_density_kg_m3=cfg.asteroid.density_kg_m3,
                        ast_cd=cfg.asteroid.cd,
                        ast_use_physical_beta=cfg.asteroid.use_physical_beta,
                        ast_ch=cfg.asteroid.heat_transfer_ch,
                        ast_q_abl=cfg.asteroid.ablation_heat_q,
                        ast_beta_init=beta_t_true_init,
                    )
            started_on_pad = on_pad
            if lifted_off and on_pad:
                on_pad = False
                liftoff_time_s = t + dt_sub

            def _sync_terminal_event_clocks(
                _ev_t: float, _ev_alpha: float,
                _ev_rt: FloatArray, _ev_vt: FloatArray,
                _ev_rm: FloatArray, _ev_vm: FloatArray,
            ) -> None:
                nonlocal ast_mass_kg, ast_area_m2, ast_radius_m, cam_state
                dt_ev = dt_sub * _ev_alpha
                if cfg.asteroid.ablation_enabled and dt_ev > 1e-12:
                    _, _, _, _, _, _, ast_mass_kg = rk4_step_asteroid_scalars(
                        float(r_t[0]), float(r_t[1]), float(r_t[2]),
                        float(v_t[0]), float(v_t[1]), float(v_t[2]),
                        ast_mass_kg, beta_t_true_init, ast_mass0_kg, ast_area0_m2,
                        cfg.asteroid.density_kg_m3, cfg.asteroid.cd,
                        cfg.asteroid.use_physical_beta, True,
                        cfg.asteroid.heat_transfer_ch, cfg.asteroid.ablation_heat_q,
                        dt_ev, physics.mu, r_e, physics.rho0, physics.h_scale,
                        cfg.asteroid.drag_enabled,
                        float(a_t_man_true[0]), float(a_t_man_true[1]), float(a_t_man_true[2]),
                        use_us76=(physics.atmosphere_model == "us76"),
                        density_scale=physics.density_scale,
                        earth_rotation=physics.earth_rotation_enabled,
                        wind_enabled=physics.wind_enabled, wind_peak_mps=physics.wind_peak_mps,
                    )
                    ast_area_m2, ast_radius_m = asteroid_geom_from_mass(ast_mass_kg, cfg.asteroid.density_kg_m3)
                b_ev = compute_asteroid_beta(
                    beta_t_true_init, ast_mass_kg, ast_area_m2, ast_mass0_kg, ast_area0_m2, cfg
                )
                _, _, _, _, _, p_ev = compute_asteroid_aero_state(_ev_rt, _ev_vt, b_ev, ast_mass_kg, cfg)
                if use_ekf and ekf is not None:
                    if dt_ev > 1e-12:
                        ekf.propagate_state_only(dt_ev, drag_enabled=cfg.asteroid.drag_enabled)
                    r_g_ev = ekf.r_hat
                else:
                    r_g_ev = _ev_rt
                cam_state = seeker_cam.update(
                    dt_ev, _ev_rm, _ev_vm, True, _ev_rt, r_g_ev, ast_radius_m, p_ev,
                    r_e, cfg.state_source, track_mgr.track_state, is_midcourse=in_midcourse,
                    body_axis=kv.body_axis if vcfg.enforce_tvc_slew else None,
                    v_t_true=_ev_vt,
                    in_free_flight=(not on_pad), t_now=_ev_t,
                )
                track_mgr.advance_time(_ev_t, dt_ev, cam_state=cam_state)

            # Unified exact sub-step event detection BEFORE full commit (aligns burn_time & fuel!)
            events = detect_step_events(
                t0=t, dt=dt_sub,
                r_t0=r_t, v_t0=v_t, r_t1=new_rt, v_t1=new_vt,
                r_m0=r_m, v_m0=v_m, r_m1=new_rm, v_m1=new_vm,
                r_earth=r_e,
                kv_launched=True,
                check_proximity=(not is_rendezvous) and (not missed_pass) and (t > 0.5),
                contact_radius_m=contact_radius_now,
                kv_on_pad=on_pad,
                kv_radius_m=vcfg.kv_radius_m,
            )

            ev_rt_end = new_rt
            ev_vt_end = new_vt
            ev_rm_end = new_rm
            ev_vm_end = new_vm
            for ev in events:
                if ev.event_type == "PHYSICAL_CONTACT":
                    a_phys_prev = kv.commit_step(
                        new_af, new_am, new_jm, cmd_sub, a_phys_end,
                        dv_actual_step, new_mass, impulse_step, dt_sub, scale_fraction=ev.alpha,
                        body_nose_unit=compute_body_nose_axis(ev.r_m, ev.v_m, kv_launched=not on_pad),
                        on_pad=started_on_pad, step_isp_s=step_isp_s,
                    )
                    _sync_terminal_event_clocks(ev.t, ev.alpha, ev.r_t, ev.v_t, ev.r_m, ev.v_m)
                    outcome = "PHYSICAL_CONTACT"
                    t_event = ev.t
                    alt_event_km = ev.alt_t_km
                    miss_dist = ev.separation_m
                    true_final_range = ev.separation_m
                    if ev.separation_m < best_ca_m:
                        best_ca_m = ev.separation_m
                        best_ca_t = ev.t
                    v_cl_event = ev.closing_rate_mps
                    v_rel_event = ev.rel_speed_mps
                    ev_rt_end, ev_vt_end, ev_rm_end, ev_vm_end = ev.r_t, ev.v_t, ev.r_m, ev.v_m
                    buf.append(
                        t=ev.t, r_t=ev.r_t, v_t=ev.v_t, r_m=ev.r_m, v_m=ev.v_m,
                        alt_t_km=ev.alt_t_km, alt_m_km=ev.alt_m_km,
                        rng_m=ev.separation_m, standoff_err_m=ev.separation_m,
                        v_rel_norm=ev.rel_speed_mps, los_rate=lam_dot_norm_true,
                        a_cmd_g=float(np.linalg.norm(cmd_sub)) / G0,
                        a_act_g=float(np.linalg.norm(a_phys_prev)) / G0,
                        dv_cmd=kv.delta_v_cmd, dv_act=kv.delta_v_actual,
                        phase=1.0,
                        beta_hat=ekf.beta_hat if (use_ekf and ekf is not None) else beta_now,
                        sigma_beta=ekf.sigma_beta if (use_ekf and ekf is not None) else 0.0,
                    )
                    terminated = True
                    break

                if ev.event_type == "CLOSEST_APPROACH":
                    if ev.separation_m < best_ca_m:
                        best_ca_m = ev.separation_m
                        best_ca_t = ev.t
                    if contact_radius_now is None:
                        a_phys_prev = kv.commit_step(
                            new_af, new_am, new_jm, cmd_sub, a_phys_end,
                            dv_actual_step, new_mass, impulse_step, dt_sub, scale_fraction=ev.alpha,
                            body_nose_unit=compute_body_nose_axis(ev.r_m, ev.v_m, kv_launched=not on_pad),
                            on_pad=started_on_pad, step_isp_s=step_isp_s,
                        )
                        _sync_terminal_event_clocks(ev.t, ev.alpha, ev.r_t, ev.v_t, ev.r_m, ev.v_m)
                        outcome = "CLOSEST_APPROACH_ONLY"
                        t_event = ev.t
                        alt_event_km = ev.alt_t_km
                        miss_dist = ev.separation_m
                        true_final_range = ev.separation_m
                        v_cl_event = ev.closing_rate_mps
                        v_rel_event = ev.rel_speed_mps
                        ev_rt_end, ev_vt_end, ev_rm_end, ev_vm_end = ev.r_t, ev.v_t, ev.r_m, ev.v_m
                        buf.append(
                            t=ev.t, r_t=ev.r_t, v_t=ev.v_t, r_m=ev.r_m, v_m=ev.v_m,
                            alt_t_km=ev.alt_t_km, alt_m_km=ev.alt_m_km,
                            rng_m=ev.separation_m, standoff_err_m=ev.separation_m,
                            v_rel_norm=ev.rel_speed_mps, los_rate=lam_dot_norm_true,
                            a_cmd_g=float(np.linalg.norm(cmd_sub)) / G0,
                            a_act_g=float(np.linalg.norm(a_phys_prev)) / G0,
                            dv_cmd=kv.delta_v_cmd, dv_act=kv.delta_v_actual,
                            phase=1.0,
                            beta_hat=ekf.beta_hat if (use_ekf and ekf is not None) else beta_now,
                            sigma_beta=ekf.sigma_beta if (use_ekf and ekf is not None) else 0.0,
                        )
                        terminated = True
                        break
                    missed_pass = True
                    v_cl_event = ev.closing_rate_mps
                    v_rel_event = ev.rel_speed_mps
                    buf.append(
                        t=ev.t, r_t=ev.r_t, v_t=ev.v_t, r_m=ev.r_m, v_m=ev.v_m,
                        alt_t_km=ev.alt_t_km, alt_m_km=ev.alt_m_km,
                        rng_m=ev.separation_m, standoff_err_m=ev.separation_m,
                        v_rel_norm=ev.rel_speed_mps, los_rate=lam_dot_norm_true,
                        a_cmd_g=float(np.linalg.norm(cmd_sub)) / G0,
                        a_act_g=float(np.linalg.norm(a_phys_end)) / G0,
                        dv_cmd=kv.delta_v_cmd, dv_act=kv.delta_v_actual,
                        phase=1.0,
                        beta_hat=ekf.beta_hat if (use_ekf and ekf is not None) else beta_now,
                        sigma_beta=ekf.sigma_beta if (use_ekf and ekf is not None) else 0.0,
                    )
                    continue

                if ev.event_type in ("ASTEROID_GROUND_IMPACT", "KV_GROUND_IMPACT"):
                    a_phys_prev = kv.commit_step(
                        new_af, new_am, new_jm, cmd_sub, a_phys_end,
                        dv_actual_step, new_mass, impulse_step, dt_sub, scale_fraction=ev.alpha,
                        body_nose_unit=compute_body_nose_axis(ev.r_m, ev.v_m, kv_launched=not on_pad),
                        on_pad=started_on_pad, step_isp_s=step_isp_s,
                    )
                    _sync_terminal_event_clocks(ev.t, ev.alpha, ev.r_t, ev.v_t, ev.r_m, ev.v_m)
                    if ev.event_type == "ASTEROID_GROUND_IMPACT":
                        outcome = "MISSED_GROUND_IMPACT" if missed_pass else "ASTEROID_GROUND_IMPACT"
                        alt_event_km = max(0.0, ev.alt_t_km)
                        alt_m_rec = ev.alt_m_km
                    else:
                        outcome = "KV_GROUND_IMPACT"
                        alt_event_km = ev.alt_t_km
                        alt_m_rec = ev.alt_m_km
                    t_event = ev.t
                    true_final_range = ev.separation_m
                    miss_dist = best_ca_m if missed_pass else ev.separation_m
                    v_cl_event = ev.closing_rate_mps
                    v_rel_event = ev.rel_speed_mps
                    ev_rt_end, ev_vt_end, ev_rm_end, ev_vm_end = ev.r_t, ev.v_t, ev.r_m, ev.v_m
                    buf.append(
                        t=ev.t, r_t=ev.r_t, v_t=ev.v_t, r_m=ev.r_m, v_m=ev.v_m,
                        alt_t_km=alt_event_km, alt_m_km=alt_m_rec,
                        rng_m=ev.separation_m, standoff_err_m=ev.separation_m,
                        v_rel_norm=ev.rel_speed_mps, los_rate=lam_dot_norm_true,
                        a_cmd_g=float(np.linalg.norm(cmd_sub)) / G0,
                        a_act_g=float(np.linalg.norm(a_phys_prev)) / G0,
                        dv_cmd=kv.delta_v_cmd, dv_act=kv.delta_v_actual,
                        phase=1.0,
                        beta_hat=ekf.beta_hat if (use_ekf and ekf is not None) else beta_now,
                        sigma_beta=ekf.sigma_beta if (use_ekf and ekf is not None) else 0.0,
                    )
                    terminated = True
                    break

            if terminated:
                r_t, v_t, r_m, v_m = ev_rt_end, ev_vt_end, ev_rm_end, ev_vm_end
                t = t_event
                break

            # Commit full sub-step (coupled 4th-order ablated asteroid mass!)
            nose_end = (
                launch_rail_axis(cfg, new_rm) if on_pad or (started_on_pad and vcfg.enforce_tvc_slew)
                else compute_body_nose_axis(new_rm, new_vm, kv_launched=True)
            )
            a_phys_prev = kv.commit_step(
                new_af, new_am, new_jm, cmd_sub, a_phys_end,
                dv_actual_step, new_mass, impulse_step, dt_sub, scale_fraction=1.0,
                body_nose_unit=nose_end, on_pad=started_on_pad, step_isp_s=step_isp_s,
            )
            if force_reason_after != "NONE":
                kv.force_burnout(force_reason_after)  # type: ignore[arg-type]
                a_phys_prev = zero_vec

            # Two-stage booster burnout separation (jettison stage 1 & enter terminal KV stage)
            if vcfg.staging_enabled and kv.stage_index == 1 and kv.booster_prop_remaining_kg <= 1e-6:
                kv.separate_stage(t + dt_sub)
                if in_midcourse:
                    in_midcourse = False
                    handover_time = t + dt_sub
                    handover_reason = "STAGE_SEPARATION"
                    guidance_anchor_t = t + dt_sub
                    guidance_tick_idx = 0
                    next_guidance_t = t + dt_sub
                    kv.on_phase_transition(
                        los_unit=lam_g,
                        is_midcourse=False,
                        vel_unit=nose_end,
                        axial_control_override=True if is_rendezvous else None,
                        pressure_pa=kv_p_amb,
                        q_pa=kv_q_dyn,
                        mach=kv_mach,
                    )

            if cfg.asteroid.ablation_enabled:
                ast_mass_kg = new_ast_mass
                ast_area_m2, ast_radius_m = asteroid_geom_from_mass(ast_mass_kg, cfg.asteroid.density_kg_m3)
            if physics.earth_rotation_enabled:
                r_radar_station, _ = rotate_eci_point_earth(r_radar_station, dt_sub)

            t_next = t + dt_sub

            # Update persistent engine-side EO/IR camera & track clock identically to realtime_engine
            beta_post = compute_asteroid_beta(
                beta_t_true_init, ast_mass_kg, ast_area_m2, ast_mass0_kg, ast_area0_m2, cfg
            )
            _, _, _, _, _, p_ast_post = compute_asteroid_aero_state(
                new_rt, new_vt, beta_post, ast_mass_kg, cfg
            )

            # Smooth EKF state coasting + exact event-timed sampling & packet delivery
            if use_ekf and ekf is not None and sensor is not None:
                ekf.propagate_state_only(dt_sub, drag_enabled=cfg.asteroid.drag_enabled)
                if ir_terminal_active and optical_tracker.locked:
                    r_cam_cue = new_rm + max(float(np.linalg.norm(ekf.r_hat - new_rm)), 50.0) * optical_tracker.lam_hat
                else:
                    r_cam_cue = ekf.r_hat
                cam_state = seeker_cam.update(
                    dt_sub, new_rm, new_vm, True, new_rt, r_cam_cue, ast_radius_m, p_ast_post,
                    r_e, cfg.state_source, track_mgr.track_state, is_midcourse=in_midcourse,
                    body_axis=kv.body_axis if vcfg.enforce_tvc_slew or on_pad else None,
                    v_t_true=new_vt,
                    in_free_flight=(not on_pad), t_now=t_next,
                )
                track_mgr.advance_time(t_next, dt_sub, cam_state=cam_state)

                if t_next >= next_ekf_t - 1e-12:
                    ekf.sync_covariance(drag_enabled=cfg.asteroid.drag_enabled)
                    sensor.sample_only(
                        new_rt, new_rm, t_now=t_next,
                        r_radar_station=r_radar_station,
                        kv_launched=True,
                        camera=cam_state,
                        require_ir_for_optical=cfg.seeker.use_passive_ir_measurement,
                        radar_suppressed=ir_terminal_active,
                    )
                    ekf_sample_idx += 1
                    next_ekf_t = ekf_sample_idx * cfg.ekf.ts
                    sig_p = ekf.sigma_pos_norm
                    if sig_p > 1e-9:
                        ekf_err_sigma_ratios.append(float(np.linalg.norm(ekf.r_hat - new_rt)) / sig_p)

                # Deliver due packets at their EXACT t_deliver (zero undocumented scan wait!)
                if t_next >= sensor.next_delivery_time() - 1e-12:
                    ekf.sync_covariance(drag_enabled=cfg.asteroid.drag_enabled)
                    pkts = sensor.deliver_due_packets(t_next)
                    for pkt in pkts:
                        ekf.update_packet(pkt, t_now=t_next, drag_enabled=cfg.asteroid.drag_enabled)
                        track_mgr.record_packet(pkt, t_next, cam_state)
                        packet_log.append((pkt.t_sample, pkt.t_deliver, t_next, pkt.sensor_id, pkt.has_passive_ir))
            else:
                cam_state = seeker_cam.update(
                    dt_sub, new_rm, new_vm, True, new_rt, new_rt, ast_radius_m, p_ast_post,
                    r_e, cfg.state_source, track_mgr.track_state, is_midcourse=in_midcourse,
                    body_axis=kv.body_axis if vcfg.enforce_tvc_slew or on_pad else None,
                    v_t_true=new_vt,
                    in_free_flight=(not on_pad), t_now=t_next,
                )
                track_mgr.advance_time(t_next, dt_sub, cam_state=cam_state)

            # Rendezvous dwell-time capture check
            if is_rendezvous:
                r_f_now = float(np.linalg.norm((new_rt - r0_standoff * lam0) - new_rm))
                v_rel_now = float(np.linalg.norm(new_vt - new_vm))
                if (
                    r_f_now <= gcfg.rendezvous_pos_tol_m
                    and v_rel_now <= gcfg.rendezvous_vel_tol_mps
                ):
                    rv_dwell_elapsed += dt_sub
                    if rv_dwell_elapsed >= gcfg.rendezvous_dwell_s:
                        outcome = "RENDEZVOUS_ACHIEVED"
                        t_event = t_next
                        alt_event_km = (float(np.linalg.norm(new_rt)) - r_e) * 1e-3
                        true_final_range = float(np.linalg.norm(new_rt - new_rm))
                        miss_dist = r_f_now
                        v_rel_event = v_rel_now
                        v_cl_event = -float(np.dot(new_rt - new_rm, new_vt - new_vm)) / max(true_final_range, 1e-12)
                        buf.append(
                            t=t_next, r_t=new_rt, v_t=new_vt, r_m=new_rm, v_m=new_vm,
                            alt_t_km=alt_event_km,
                            alt_m_km=(float(np.linalg.norm(new_rm)) - r_e) * 1e-3,
                            rng_m=true_final_range, standoff_err_m=r_f_now,
                            v_rel_norm=v_rel_now, los_rate=lam_dot_norm_true,
                            a_cmd_g=float(np.linalg.norm(cmd_sub)) / G0,
                            a_act_g=float(np.linalg.norm(a_phys_prev)) / G0,
                            dv_cmd=kv.delta_v_cmd, dv_act=kv.delta_v_actual,
                            phase=1.0,
                            beta_hat=ekf.beta_hat if (use_ekf and ekf is not None) else beta_now,
                            sigma_beta=ekf.sigma_beta if (use_ekf and ekf is not None) else 0.0,
                        )
                        r_t, v_t, r_m, v_m = new_rt, new_vt, new_rm, new_vm
                        t = t_next
                        terminated = True
                        break
                else:
                    rv_dwell_elapsed = 0.0

            r_t, v_t, r_m, v_m = new_rt, new_vt, new_rm, new_vm
            t = t_next

        if terminated:
            break
        step_idx += 1

    # Finalize if loop hit t_max without terminal event
    if outcome == "TIME_LIMIT":
        t_event = t
        alt_event_km = (float(np.linalg.norm(r_t)) - r_e) * 1e-3
        true_final_range = float(np.linalg.norm(r_t - r_m))
        v_rel_event = float(np.linalg.norm(v_t - v_m))
        v_cl_event = -float(np.dot(r_t - r_m, v_t - v_m)) / max(true_final_range, 1e-12)
        if is_rendezvous:
            miss_dist = float(np.linalg.norm((r_t - r0_standoff * lam0) - r_m))
        elif missed_pass:
            outcome = "MISSED_FLYBY"
            miss_dist = best_ca_m
        else:
            miss_dist = true_final_range
        buf.append(
            t=t_event, r_t=r_t, v_t=v_t, r_m=r_m, v_m=v_m,
            alt_t_km=alt_event_km,
            alt_m_km=(float(np.linalg.norm(r_m)) - r_e) * 1e-3,
            rng_m=true_final_range,
            standoff_err_m=miss_dist if is_rendezvous else true_final_range,
            v_rel_norm=v_rel_event, los_rate=0.0,
            a_cmd_g=0.0, a_act_g=float(np.linalg.norm(a_phys_prev)) / G0,
            dv_cmd=kv.delta_v_cmd, dv_act=kv.delta_v_actual,
            phase=1.0,
            beta_hat=ekf.beta_hat if (use_ekf and ekf is not None) else beta_t_true_init,
            sigma_beta=ekf.sigma_beta if (use_ekf and ekf is not None) else 0.0,
        )

    final_contact_r = (ast_radius_m + max(vcfg.kv_radius_m, 0.0)) if (ast_radius_m + max(vcfg.kv_radius_m, 0.0)) > 0.0 else None
    clearance = max(0.0, best_ca_m - (final_contact_r or 0.0)) if math.isfinite(best_ca_m) else float("inf")
    n = buf.n
    wall_time = time.perf_counter() - t_wall_start
    return SimulationResult(
        label=label if label is not None else _format_label(cfg),
        mode=cfg.mode,
        law=cfg.guidance.law,
        state_source=cfg.state_source,
        outcome=outcome,
        corridor_alt_km=cfg.corridor_alt_km,
        t=buf.t[:n],
        r_t=buf.r_t[:n],
        v_t=buf.v_t[:n],
        r_m=buf.r_m[:n],
        v_m=buf.v_m[:n],
        alt_t_km=buf.alt_t_km[:n],
        alt_m_km=buf.alt_m_km[:n],
        range_m=buf.range_m[:n],
        standoff_error_m=buf.standoff_error_m[:n],
        v_rel_norm=buf.v_rel_norm[:n],
        los_rate_norm=buf.los_rate_norm[:n],
        a_cmd_g=buf.a_cmd_g[:n],
        a_act_g=buf.a_act_g[:n],
        delta_v_cmd=buf.delta_v_cmd[:n],
        delta_v_act=buf.delta_v_act[:n],
        phase=buf.phase[:n],
        beta_hat=buf.beta_hat[:n],
        sigma_beta=buf.sigma_beta[:n],
        r_pip_last=r_pip_last,
        intercept_time_s=t_event,
        intercept_alt_km=alt_event_km,
        miss_distance_m=miss_dist,
        true_final_range_m=true_final_range,
        closest_approach_m=best_ca_m,
        closest_approach_time_s=best_ca_t,
        surface_clearance_m=clearance,
        closing_speed_mps=v_cl_event,
        final_rel_speed_mps=v_rel_event,
        total_dv_cmd_mps=kv.delta_v_cmd,
        total_dv_act_mps=kv.delta_v_actual,
        total_impulse_Ns=kv.total_impulse_Ns,
        handover_time_s=handover_time,
        handover_reason=handover_reason,
        min_dt_s=min_dt_used,
        wall_time_s=wall_time,
        contact_radius_m=final_contact_r,
        propellant_remaining_kg=kv.propellant_remaining_kg,
        propellant_consumed_kg=kv.propellant_consumed_kg,
        burn_time_s=kv.burn_time_s,
        engine_burnout=kv.engine_burnout,
        burnout_reason=kv.burnout_reason,
        kv_max_q_dyn_pa=kv.max_q_dyn_pa,
        kv_max_aoa_deg=kv.max_aoa_deg,
        kv_max_q_alpha_kpa_deg=kv.max_q_alpha_kpa_deg,
        kv_t_max_q_s=kv.t_max_q_dyn_s,
        kv_max_mach=kv.max_mach,
        active_models=cfg.active_models_summary(),
        budget_mode_label=vcfg.budget_mode_label,
        strength_exceeded=strength_exceeded,
        strength_exceeded_time_s=strength_exceeded_time_s,
        max_ast_q_dyn_pa=max_ast_q_dyn_pa,
        infeasible_cmd_count=kv.infeasible_cmd_count,
        max_nozzle_slew_rate_deg_s=kv.max_observed_slew_rate_deg_s,
        track_state_final=track_mgr.track_state,
        last_obs_source=track_mgr.last_obs_source,
        last_obs_age_s=track_mgr.last_obs_age_s,
        valid_obs_count=track_mgr.valid_obs_count,
        passive_ir_obs_count=track_mgr.passive_ir_obs_count,
        obs_counts_by_source=dict(track_mgr.obs_counts_by_source),
        obs_ages_s=list(track_mgr.obs_ages_s),
        max_coast_duration_s=track_mgr.max_coast_duration_s,
        unverified_lock_duration_s=track_mgr.unverified_lock_duration_s,
        track_events=list(track_mgr.events),
        guidance_update_times=guidance_update_times,
        packet_log=packet_log,
        ekf_err_sigma_ratios=ekf_err_sigma_ratios,
        asteroid_r0_eci=r_t0_rec,
        asteroid_v0_eci=v_t0_rec,
        asteroid_beta_source=cfg.asteroid.beta_source_label,
        asteroid_beta_init=beta_t_true_init,
        asteroid_cd_effective=cfg.asteroid.effective_cd,
        asteroid_mass_final_kg=ast_mass_kg,
        single_body_post_strength=strength_exceeded,
        liftoff_time_s=liftoff_time_s,
        initial_rail_speed_mps=initial_rail_speed_mps,
        ekf_time_final_s=ekf.t if (use_ekf and ekf is not None) else t_event,
        camera_time_final_s=seeker_cam.last_state.t_cam,
        ir_track_active_final=track_mgr.ir_track_active,
        ir_track_state_final=track_mgr.ir_track_state,
        last_ir_age_s=track_mgr.last_ir_age_s,
        clamped_ir_frame_count=seeker_cam.clamped_frame_count,
        stage_separated=kv.stage_separated,
        stage_separation_time_s=kv.stage_separation_time_s,
        ir_terminal_active=ir_terminal_active,
        ir_handover_time_s=ir_handover_time_s,
        optical_tracker_updates=optical_tracker.update_count,
    )


def print_summary_table(results: list[SimulationResult]) -> None:
    """Print a clean formatted console comparison table across guidance laws."""
    header = (
        f"{'Guidance Law / Mode':<28} | {'Outcome':<24} | {'t [s]':>7} | {'h [km]':>7} | "
        f"{'Clear/r_f [m]':>13} | {'V_rel [m/s]':>11} | {'dV_act [m/s]':>12}"
    )
    sep = "-" * len(header)
    print("\n" + sep)
    print("3-DOF ASTEROID INTERCEPT / RENDEZVOUS BENCHMARK SUMMARY")
    print(sep)
    print(header)
    print(sep)
    for res in results:
        metric_m = res.miss_distance_m if res.mode == "rendezvous" else res.surface_clearance_m
        print(
            f"{res.label:<28} | "
            f"{res.outcome:<24} | "
            f"{res.intercept_time_s:>7.3f} | "
            f"{res.intercept_alt_km:>7.2f} | "
            f"{metric_m:>13.4f} | "
            f"{res.final_rel_speed_mps:>11.1f} | "
            f"{res.total_dv_act_mps:>12.1f}"
        )
    print(sep + "\n")


def run_benchmark_suite() -> tuple[list[SimulationResult], SimulationResult, ObservabilityResult]:
    """Run PN, APN, and Yanushevsky Cubic (Ideal & EKF), Rendezvous, and EKF Obs."""
    results: list[SimulationResult] = []
    laws: list[GuidanceLawName] = ["pn", "apn", "yanushevsky_cubic"]
    sources: list[StateSource] = ["ideal_state", "ekf"]

    for src in sources:
        for law in laws:
            cfg = build_default_intercept_config(law=law, state_source=src)
            results.append(run_simulation(cfg))

    rv_cfg = build_default_rendezvous_config(state_source="ideal_state")
    rv_result = run_simulation(rv_cfg)

    obs_cfg = build_default_intercept_config(law="yanushevsky_cubic", state_source="ekf")
    obs_result = run_observability_diagnostic(obs_cfg, h_min_m=25_000.0, t_max=95.0)
    return results, rv_result, obs_result


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3-DOF Asteroid Upper-Atmosphere Guidance & Intercept Simulator"
    )
    parser.add_argument("--mode", choices=["all", "intercept", "rendezvous"], default="all")
    parser.add_argument("--law", choices=["pn", "apn", "yanushevsky_cubic"], default="yanushevsky_cubic")
    parser.add_argument("--state", choices=["ideal_state", "ekf"], default="ideal_state")
    parser.add_argument("--preset", choices=["upper_atmo", "sea_level"], default="upper_atmo")
    parser.add_argument("--propulsion", choices=["ideal_accel", "force_mass"], default="ideal_accel")
    parser.add_argument(
        "--sensor", choices=["radar_lidar", "radar_ir", "ir_only"],
        help="EKF observations. radar_ir fuses ground radar and passive bearings on the same scan.",
    )
    parser.add_argument("--ir-band", choices=["MWIR", "LWIR"], help="Thermal camera passband")
    parser.add_argument("--tvc", action="store_true", help="Enable rate-limited boost pitch and nozzle slew")
    parser.add_argument("--atmosphere", choices=["exponential", "us76"], default=None)
    parser.add_argument("--launch-x", type=float, default=22.0)
    parser.add_argument("--launch-y", type=float, default=6.0)
    parser.add_argument("--launch-alt", type=float, default=0.0)
    parser.add_argument(
        "--launch-angle", type=int, choices=LAUNCH_ANGLES_DEG, default=90,
        help="Sea-level rail elevation above the local horizon in degrees (default 90)",
    )
    parser.add_argument("--intercept-alt", type=float, default=12.5)
    parser.add_argument("--asteroid-speed", type=float, default=None)
    parser.add_argument("--fixed-orbit", action="store_true")
    parser.add_argument("--axial-control", action="store_true")
    parser.add_argument("--monte-carlo", type=int, default=0)
    parser.add_argument("--output-dir", type=str, default="figures")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.launch_angle != 90 and (args.preset != "sea_level" or (args.mode != "intercept" and not args.monte_carlo)):
        parser.error("--launch-angle requires --preset sea_level and --mode intercept or --monte-carlo")
    if args.mode == "all" and not args.monte_carlo and (args.sensor or args.ir_band or args.tvc):
        parser.error("Select --mode intercept or --mode rendezvous to override the benchmark presets")
    if args.sensor and args.state != "ekf":
        parser.error("--sensor requires --state ekf")
    return args


def _apply_sensor_and_tvc_options(cfg: SimConfig, args: argparse.Namespace) -> None:
    if args.sensor:
        cfg.ekf.sensor_mode = "radar_optical"
        cfg.ekf.use_range_dependent_noise = True
        cfg.ekf.ground_radar_enabled = args.sensor != "ir_only"
        cfg.seeker.use_passive_ir_measurement = args.sensor != "radar_lidar"
    if args.ir_band:
        cfg.seeker.ir_band = args.ir_band
    if args.tvc:
        cfg.vehicle.enforce_tvc_slew = True


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.output_dir)

    if args.monte_carlo > 0:
        from monte_carlo import print_monte_carlo_summary, run_monte_carlo

        if args.preset == "sea_level":
            v0_mps = 12_000.0 if args.asteroid_speed is None else args.asteroid_speed * 1e3
            cfg = build_sea_level_intercept_config(
                law=args.law,
                state_source=args.state,
                launch_x_km=args.launch_x,
                launch_y_km=args.launch_y,
                launch_alt_km=args.launch_alt,
                launch_angle_deg=args.launch_angle,
                intercept_alt_km=args.intercept_alt,
                asteroid_speed_mps=v0_mps,
                axial_control=args.axial_control,
                fixed_asteroid_orbit=args.fixed_orbit,
                propulsion_model=args.propulsion,
            )
        else:
            cfg = build_default_intercept_config(
                law=args.law, state_source=args.state, axial_control=args.axial_control
            )
            cfg.fixed_asteroid_orbit = args.fixed_orbit
            cfg.vehicle.propulsion_model = args.propulsion
        if args.atmosphere is not None:
            cfg.physics.atmosphere_model = args.atmosphere
        _apply_sensor_and_tvc_options(cfg, args)
        summary = run_monte_carlo(cfg, n_samples=args.monte_carlo)
        print_monte_carlo_summary(summary)
        return

    if args.mode == "all":
        intercept_results, rv_result, obs_result = run_benchmark_suite()
        print_summary_table(intercept_results + [rv_result])
        if not args.no_plots:
            from plotting import generate_all_figures

            paths = generate_all_figures(
                intercept_results=intercept_results,
                rv_result=rv_result,
                obs_result=obs_result,
                output_dir=out_dir,
            )
            print("Saved diagnostic figures:")
            for p in paths:
                print(f"  - {p}")
    elif args.mode == "intercept":
        if args.preset == "sea_level":
            v0_mps = 12_000.0 if args.asteroid_speed is None else args.asteroid_speed * 1e3
            cfg = build_sea_level_intercept_config(
                law=args.law,
                state_source=args.state,
                launch_x_km=args.launch_x,
                launch_y_km=args.launch_y,
                launch_alt_km=args.launch_alt,
                launch_angle_deg=args.launch_angle,
                intercept_alt_km=args.intercept_alt,
                asteroid_speed_mps=v0_mps,
                axial_control=args.axial_control,
                fixed_asteroid_orbit=args.fixed_orbit,
                propulsion_model=args.propulsion,
            )
        else:
            cfg = build_default_intercept_config(
                law=args.law,
                state_source=args.state,
                axial_control=args.axial_control,
            )
            cfg.fixed_asteroid_orbit = args.fixed_orbit
            cfg.vehicle.propulsion_model = args.propulsion
            if args.asteroid_speed is not None:
                cfg.asteroid.v0 = args.asteroid_speed * 1e3
        if args.atmosphere is not None:
            cfg.physics.atmosphere_model = args.atmosphere
        _apply_sensor_and_tvc_options(cfg, args)
        res = run_simulation(cfg)
        print_summary_table([res])
        if not args.no_plots:
            from plotting import export_single_run_figures

            export_single_run_figures(res, output_dir=out_dir)
    else:
        cfg = build_default_rendezvous_config(state_source=args.state)
        _apply_sensor_and_tvc_options(cfg, args)
        rv_res = run_simulation(cfg)
        print_summary_table([rv_res])
        if not args.no_plots:
            from plotting import export_single_run_figures

            export_single_run_figures(rv_res, output_dir=out_dir)


if __name__ == "__main__":
    main()
