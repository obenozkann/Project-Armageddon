"""High-performance incremental real-time 3-DOF simulation engine for the PyQt6 GUI.

Implements all P0 and P1 engineering guarantees from GERCEKCILIK_INCELEMESI2.md:
  - Decoupled flight-computer guidance clock (``guidance_dt``) independent of RK4 ``dt``
  - Identical ``should_handover_to_terminal`` phase logic as ``simulate.py``
  - Sub-step burnout / max-burn-time splitting and exact event-instant alignment
  - Force-mass propulsion (Newton thrust / instantaneous mass ``m(t)``) + ideal-accel mode
  - Dynamic mass-dependent KV aerodynamic drag + KV dynamic pressure / Mach telemetry
  - Rotating Earth pad kinematics during standby (zero air-relative speed on pad)
  - Pad normal-reaction ground constraint (zero underground sink on rest launch)
  - Unified asteroid ablation in BOTH standby and airborne flight + dynamic contact radius
  - Timestamped EKF retrodiction for delayed measurements + onboard vs. truth env separation
  - Strictly idempotent ``update_live_guidance`` (never overwrites auto-tuned ``N1`` on unchanged edits)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from config import (
    G0,
    LAUNCH_ANGLES_DEG,
    GuidanceLawName,
    SimConfig,
    build_default_intercept_config,
    build_initial_states,
    launch_pad_position,
    launch_pad_velocity,
    launch_rail_axis,
    launch_rail_velocity,
)
from estimation import (
    BallisticEKF,
    OpticalLosTracker,
    RadarSeekerSensor,
    SeekerCameraModel,
    SeekerCameraState,
    TrackEvent,
    TrackStateManager,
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
    compute_body_nose_axis,
    detect_step_events,
    rk4_step_asteroid_scalars,
    rk4_step_coupled,
    hunter_ground_angles,
    rotate_eci_point_earth,
    select_timestep,
    total_env_accel,
)
from simulate import (
    OutcomeType,
    SimulationResult,
    _format_label,
    _target_maneuver_accel,
    asteroid_geom_from_mass,
    build_ground_radar_station_eci,
    compute_asteroid_aero_state,
    compute_asteroid_beta,
    compute_initial_intercept_target_time,
    compute_kv_aero_state,
)
from vehicle import HunterVehicleDynamics

FloatArray = NDArray[np.float64]

PhaseLabel = Literal[
    "READY",
    "ASTEROID INBOUND (KV ON PAD)",
    "MIDCOURSE (PREDICT+LAMBERT)",
    "TERMINAL HOMING",
    "ENDGAME (FINE RK4)",
    "MISSED — ASTEROID CONTINUING",
    "SOFT-CAPTURE RENDEZVOUS",
    "PHYSICAL CONTACT (POST-IMPACT UNMODELED)",
    "CLOSEST APPROACH",
    "MISSED -> GROUND IMPACT",
    "MISSED (FLYBY)",
    "ASTEROID IMPACTED GROUND",
    "KV IMPACTED GROUND",
    "LAUNCH FAILED (NO LIFTOFF)",
    "RENDEZVOUS ACHIEVED",
    "TIME LIMIT",
]


@dataclass
class PadRelocationEvent:
    """Timestamped record of a live launch-pad move while KV is on standby."""

    t: float
    x_km: float
    y_km: float
    alt_km: float


@dataclass
class TelemetrySnapshot:
    """Instantaneous live state and active guidance parameters for HUD display."""

    t: float
    dt: float
    t_go: float
    phase_label: PhaseLabel
    outcome: OutcomeType | None
    is_midcourse: bool
    kv_launched: bool
    kv_launch_time: float
    missed_pass: bool
    finished: bool

    # Asteroid state & atmospheric physics (air-relative speed, applied vs reference)
    r_t: FloatArray
    v_t: FloatArray
    alt_t_km: float
    speed_t_mps: float
    v_air_t_mps: float
    rho_t: float
    drag_t_mps2: float               # Applied drag acceleration (0 when drag_enabled=False)
    hypothetical_drag_t_mps2: float  # Reference drag if drag were enabled
    dyn_pressure_pa: float           # Air-relative dynamic pressure 0.5*rho*v_air^2
    energy_dep_watts: float          # Applied air-relative drag power (0 when drag_enabled=False)
    fragmented: bool                 # Backward-compatible alias for strength_exceeded
    strength_exceeded: bool          # True once q_dyn_air > strength_pa (single-body model continues)
    strength_exceeded_time_s: float
    max_ast_q_dyn_pa: float
    asteroid_mass_kg: float
    asteroid_radius_m: float         # Current live ablated radius [m]
    asteroid_area_m2: float          # Current live ablated cross-sectional area [m^2]

    # Asteroid Hunter craft state, propulsion & aero load
    r_m: FloatArray
    v_m: FloatArray
    alt_m_km: float
    hunter_elevation_deg: float
    hunter_azimuth_deg: float | None
    speed_m_mps: float
    kv_mass_kg: float
    kv_q_dyn_pa: float
    kv_max_q_dyn_pa: float
    kv_aoa_deg: float
    kv_max_aoa_deg: float
    kv_max_q_alpha_kpa_deg: float
    kv_mach: float
    a_cmd_raw_vec: FloatArray
    a_cmd_vec: FloatArray
    a_act_vec: FloatArray
    a_env_m_vec: FloatArray
    a_cmd_g: float
    a_act_g: float
    a_limit_g: float
    delta_v_cmd: float
    delta_v_act: float
    total_impulse_Ns: float
    dv_mid_rem: float
    r_pip: FloatArray
    propellant_remaining_kg: float
    propellant_consumed_kg: float
    burn_time_s: float
    engine_burnout: bool
    burnout_reason: str
    budget_mode_label: str
    nozzle_angle_deg: float
    max_nozzle_slew_rate_deg_s: float
    infeasible_cmd_count: int
    last_cmd_infeasible: bool

    # Relative & LOS kinematics
    true_range_m: float
    standoff_error_m: float
    closing_speed_mps: float    # -d(||r_t - r_m||)/dt
    rel_speed_mps: float        # ||v_t - v_m||
    los_rate_radps: float
    closest_approach_m: float
    closest_approach_time_s: float
    rendezvous_dwell_s: float

    # Live guidance parameters
    law: str
    N: float
    N1: float
    n2_active: tuple[float, float, float]
    n3_active: tuple[float, float, float]
    k1_active: float
    k2: float
    k3: float
    axial_control: bool
    a_lat_max_g: float
    a_axial_max_g: float

    # EKF state & uncertainty
    ekf_enabled: bool
    r_t_hat: FloatArray
    ekf_sigma_pos_m: float
    beta_true: float
    beta_hat: float
    sigma_beta: float
    ekf_pos_err_m: float
    ekf_vel_err_mps: float

    # Terminal outcome summary
    miss_distance_m: float
    intercept_time_s: float
    intercept_alt_km: float
    handover_time_s: float
    handover_reason: str

    # Separate Engine-Owned Sensor Observation, Visibility & Track Lifecycle (Audit-3 & 4)
    flight_phase: str
    seeker_camera: SeekerCameraState
    track_state: str
    track_reason: str
    last_obs_source: str
    last_obs_platform: str
    last_obs_range_source: str
    last_obs_t_sample: float
    last_obs_t_deliver: float
    last_obs_age_s: float
    valid_obs_count: int
    passive_ir_obs_count: int
    obs_counts_by_source: dict[str, int]
    coast_duration_s: float
    max_coast_duration_s: float
    active_models: dict[str, str]
    # Audit-4 separate IR freshness, clock alignment, liftoff, and ballistic provenance
    ir_track_active: bool
    ir_track_state: str
    last_ir_t_sample: float
    last_ir_age_s: float
    last_cam_detect_age_s: float
    unverified_lock_duration_s: float
    ekf_time_s: float
    camera_time_s: float
    liftoff_time_s: float
    initial_rail_speed_mps: float
    asteroid_beta_source: str
    asteroid_beta_init: float
    asteroid_cd_effective: float
    single_body_post_strength: bool
    ir_terminal_active: bool = False
    ir_handover_time_s: float = -1.0
    optical_tracker_locked: bool = False


class RealtimeSimEngine:
    """Step-by-step double-precision simulation engine optimized for 60 FPS UI."""

    def __init__(self, cfg: SimConfig | None = None, manual_launch: bool = False) -> None:
        self.cfg: SimConfig = cfg if cfg is not None else build_default_intercept_config()
        self.manual_launch: bool = manual_launch
        self._cap = 16384
        self._alloc_buffers(self._cap)
        self.reset(self.cfg)

    def _alloc_buffers(self, cap: int) -> None:
        self._cap = cap
        self.hist_t = np.empty(cap, dtype=np.float64)
        self.hist_rt = np.empty((cap, 3), dtype=np.float64)
        self.hist_vt = np.empty((cap, 3), dtype=np.float64)
        self.hist_rm = np.empty((cap, 3), dtype=np.float64)
        self.hist_vm = np.empty((cap, 3), dtype=np.float64)
        self.hist_alt_t = np.empty(cap, dtype=np.float64)
        self.hist_alt_m = np.empty(cap, dtype=np.float64)
        self.hist_x_t = np.empty(cap, dtype=np.float64)
        self.hist_x_m = np.empty(cap, dtype=np.float64)
        self.hist_range = np.empty(cap, dtype=np.float64)
        self.hist_standoff = np.empty(cap, dtype=np.float64)
        self.hist_v_rel = np.empty(cap, dtype=np.float64)
        self.hist_los_rate = np.empty(cap, dtype=np.float64)
        self.hist_a_cmd_g = np.empty(cap, dtype=np.float64)
        self.hist_a_act_g = np.empty(cap, dtype=np.float64)
        self.hist_a_limit_g = np.empty(cap, dtype=np.float64)
        self.hist_dv_cmd = np.empty(cap, dtype=np.float64)
        self.hist_dv_act = np.empty(cap, dtype=np.float64)
        self.hist_beta_hat = np.empty(cap, dtype=np.float64)
        self.hist_sigma_beta = np.empty(cap, dtype=np.float64)
        self.hist_hunter_elev_deg = np.empty(cap, dtype=np.float64)
        self.hist_hunter_az_deg = np.empty(cap, dtype=np.float64)
        self.hist_gimbal_pitch_deg = np.empty(cap, dtype=np.float64)
        self.hist_gimbal_yaw_deg = np.empty(cap, dtype=np.float64)
        self.hist_phase = np.empty(cap, dtype=np.int8)

    def _grow_buffers(self) -> None:
        new_cap = self._cap * 2
        n = self.n_hist
        fields_1d = [
            "hist_t", "hist_alt_t", "hist_alt_m", "hist_x_t", "hist_x_m",
            "hist_range", "hist_standoff", "hist_v_rel", "hist_los_rate",
            "hist_a_cmd_g", "hist_a_act_g", "hist_a_limit_g", "hist_dv_cmd", "hist_dv_act",
            "hist_beta_hat", "hist_sigma_beta",
            "hist_hunter_elev_deg", "hist_hunter_az_deg",
            "hist_gimbal_pitch_deg", "hist_gimbal_yaw_deg",
            "hist_phase",
        ]
        fields_2d = ["hist_rt", "hist_vt", "hist_rm", "hist_vm"]
        for name in fields_1d:
            old = getattr(self, name)
            new = np.empty(new_cap, dtype=old.dtype)
            new[:n] = old[:n]
            setattr(self, name, new)
        for name in fields_2d:
            old = getattr(self, name)
            new = np.empty((new_cap, 3), dtype=old.dtype)
            new[:n] = old[:n]
            setattr(self, name, new)
        self._cap = new_cap

    def reset(
        self,
        cfg: SimConfig | None = None,
        manual_launch: bool | None = None,
    ) -> TelemetrySnapshot:
        """Reset simulation state, KV FCS, EKF, clock accumulator, and buffers."""
        if cfg is not None:
            self.cfg = cfg
        if manual_launch is not None:
            self.manual_launch = manual_launch

        self.onboard_phys = self.cfg.get_onboard_physics()
        self.r_t, self.v_t, self.r_m, self.v_m = build_initial_states(self.cfg)
        self.r_t0_rec = self.r_t.copy()
        self.v_t0_rec = self.v_t.copy()
        self.kv = HunterVehicleDynamics(self.cfg.vehicle)
        self.n_hist = 0
        self.step_count = 0
        self._time_accumulator = 0.0
        self.pad_events: list[PadRelocationEvent] = [
            PadRelocationEvent(
                t=0.0,
                x_km=float(self.r_m[0]) * 1e-3,
                y_km=float(self.r_m[1]) * 1e-3,
                alt_km=(float(np.linalg.norm(self.r_m)) - self.cfg.physics.r_earth) * 1e-3,
            )
        ]

        self.is_rendezvous = self.cfg.mode == "rendezvous"
        self.use_ekf = self.cfg.state_source == "ekf"
        self.beta_t_true_init = self.cfg.asteroid.effective_beta
        self.ast_mass0_kg = self.cfg.asteroid.mass_kg
        self.ast_area0_m2 = self.cfg.asteroid.area_m2
        self.ast_mass_kg = self.ast_mass0_kg
        self.ast_area_m2 = self.ast_area0_m2
        self.ast_radius_m = self.cfg.asteroid.radius_m
        self.strength_exceeded = False
        self.strength_exceeded_time_s = float("nan")
        self.max_ast_q_dyn_pa = 0.0
        self.fragmented = False  # Alias kept synced with strength_exceeded

        self.kv_launched = self.is_rendezvous or (not self.manual_launch)
        self.kv_launch_time = 0.0 if self.kv_launched else -1.0
        self._v_m_initial_staged = self.v_m.copy()
        self.on_pad = (
            self.cfg.kv_launch_from_rest
            and self.cfg.kv_rail_speed_mps <= 1e-6
            and self.cfg.kv_launch_alt_m <= 1.0
        )
        self.liftoff_time_s = (
            0.0 if (self.kv_launched and not self.on_pad) else float("nan")
        )
        self.initial_rail_speed_mps = (
            self.cfg.kv_rail_speed_mps
            if self.cfg.kv_launch_from_rest
            else float(np.linalg.norm(self._v_m_initial_staged))
        )

        if not self.kv_launched:
            self.v_m = self._standby_velocity()

        init_free_flight = self.kv_launched and (not self.on_pad)
        init_nose = (
            launch_rail_axis(self.cfg, self.r_m) if self.cfg.kv_launch_from_rest
            else compute_body_nose_axis(self.r_m, self.v_m, kv_launched=init_free_flight)
        )
        self.kv.init_nozzle_direction(init_nose)
        self.r_radar_station = build_ground_radar_station_eci(self.cfg, self.r_m)
        self.seeker_cam = SeekerCameraModel(self.cfg.seeker, self.cfg.physics)
        self.seeker_cam.reset(init_nose)
        self.track_mgr = TrackStateManager(
            self.cfg.state_source, self.cfg.ekf, ir_stale_timeout_s=self.cfg.seeker.ir_stale_timeout_s
        )

        self.t = 0.0
        self.dt = self.cfg.physics.dt_coarse
        self.min_dt_used = self.cfg.physics.dt_coarse
        self.finished = False
        self.outcome: OutcomeType | None = None
        self.missed_pass = False
        self.best_ca_m = float("inf")
        self.best_ca_t = 0.0
        self.rv_dwell_elapsed = 0.0
        self.miss_distance_m = float("nan")
        self.intercept_time_s = float("nan")
        self.intercept_alt_km = float("nan")
        self.guidance_update_times: list[tuple[float, float]] = []
        self.packet_log: list[tuple[float, float, float, str, bool]] = []
        self.ekf_err_sigma_ratios: list[float] = []

        # EKF initialization (using onboard nominal physics)
        self.ekf: BallisticEKF | None = None
        self.sensor: RadarSeekerSensor | None = None
        self.ekf_sample_idx = 1
        self.next_ekf_t = self.cfg.ekf.ts
        if self.use_ekf:
            self.sensor = RadarSeekerSensor(self.cfg.ekf, r_earth=self.cfg.physics.r_earth)
            x0 = np.concatenate([
                self.r_t + self.sensor.rng.normal(0.0, 2.0, size=3),
                self.v_t + self.sensor.rng.normal(0.0, 1.0, size=3),
                np.array([self.cfg.ekf.beta_init], dtype=np.float64),
            ])
            self.ekf = BallisticEKF(x0, self.cfg.ekf, self.onboard_phys, t0=0.0)

        # Compute initial intercept target time identically from onboard-available state ONLY
        r_plan = self.ekf.r_hat if (self.use_ekf and self.ekf is not None) else self.r_t
        v_plan = self.ekf.v_hat if (self.use_ekf and self.ekf is not None) else self.v_t
        b_plan = self.ekf.beta_hat if (self.use_ekf and self.ekf is not None) else self.beta_t_true_init
        reached_plan, self.t_intercept_target = compute_initial_intercept_target_time(
            r_plan, v_plan, b_plan, 0.0, self.cfg
        )

        self.in_midcourse = (not self.is_rendezvous) and self.cfg.guidance.midcourse_enabled and reached_plan
        self.handover_time = 0.0 if not self.in_midcourse else -1.0
        self.handover_reason = "NONE" if self.in_midcourse else "DIRECT_TERMINAL"
        self.handover_idx = -1
        self.n1_active = self.cfg.guidance.N1
        self.n1_tuning_rate: float | None = None

        self.next_midcourse_t = 0.0
        self.guidance_anchor_t = 0.0
        self.guidance_tick_idx = 0
        self.next_guidance_t = 0.0
        self.a_mid_cached = np.zeros(3, dtype=np.float64)
        self.a_cmd_held = np.zeros(3, dtype=np.float64)
        self.capture_axis = self.cfg.guidance.rendezvous_los_unit.copy()
        self.r_pip_last = self.r_t.copy()
        self.dv_mid_mag = float("inf")
        self.optical_tracker = OpticalLosTracker(seed=self.cfg.ekf.seed)
        self.ir_terminal_active: bool = False
        self.ir_handover_time_s: float = -1.0

        self.last_a_cmd_raw = np.zeros(3, dtype=np.float64)
        self.last_a_cmd_lim = np.zeros(3, dtype=np.float64)
        self.last_a_act_disp = np.zeros(3, dtype=np.float64)
        self.last_n2 = (1.0, 1.0, 1.0)
        self.last_n3 = (self.cfg.guidance.N3_low, self.cfg.guidance.N3_low, self.cfg.guidance.N3_low)

        # Record initial aero loads & initialize persistent seeker camera state at t=0
        _, _, q_ast0, _, _, p_ast0 = compute_asteroid_aero_state(
            self.r_t, self.v_t, self._current_beta_t_true, self.ast_mass_kg, self.cfg
        )
        self.max_ast_q_dyn_pa = q_ast0
        if q_ast0 > self.cfg.asteroid.strength_pa:
            self.strength_exceeded = True
            self.fragmented = True
            self.strength_exceeded_time_s = 0.0
        _, kv_q0, kv_m0 = compute_kv_aero_state(self.r_m, self.v_m, self.cfg)
        self.kv.record_aero_load(kv_q0, kv_m0, 0.0)
        self.seeker_cam.update(
            0.0, self.r_m, self.v_m, self.kv_launched, self.r_t, r_plan,
            self.ast_radius_m, p_ast0, self.cfg.physics.r_earth,
            self.cfg.state_source, self.track_mgr.track_state,
            is_midcourse=self.in_midcourse,
            body_axis=init_nose,
            v_t_true=self.v_t,
            in_free_flight=init_free_flight,
            t_now=0.0,
        )

        if self.in_midcourse:
            self.a_mid_cached, self.r_pip_last, _, self.dv_mid_mag = lambert_guidance(
                r_t=r_plan,
                v_t=v_plan,
                beta_t=b_plan,
                r_m=self.r_m,
                v_m=self._v_m_initial_staged,
                t_current=0.0,
                t_f=self.t_intercept_target,
                a_midcourse_mag=self.kv.acceleration_limits(
                    ambient_pressure_pa(self.r_m, self.cfg.physics) if self.cfg.vehicle.use_altitude_thrust else 0.0
                )[0],
                dt_step=max(self.cfg.guidance.guidance_dt, self.dt),
                physics_cfg=self.onboard_phys,
                guidance_cfg=self.cfg.guidance,
                target_drag=self.cfg.asteroid.drag_enabled,
                beta_m=self.kv.drag_beta(self.onboard_phys.kv_beta),
            )
            if not self.kv_launched:
                self.a_mid_cached = np.zeros(3, dtype=np.float64)
            self.next_midcourse_t = self.cfg.guidance.midcourse_update_dt

        self.snapshot = self._build_snapshot(phase_override="READY")
        self._append_history(self.snapshot)
        return self.snapshot

    @property
    def _current_beta_t_true(self) -> float:
        return compute_asteroid_beta(
            self.beta_t_true_init,
            self.ast_mass_kg,
            self.ast_area_m2,
            self.ast_mass0_kg,
            self.ast_area0_m2,
            self.cfg,
        )

    @property
    def _current_contact_radius(self) -> float | None:
        r_sum = self.ast_radius_m + max(self.cfg.vehicle.kv_radius_m, 0.0)
        return r_sum if r_sum > 0.0 else None

    def _standby_velocity(self) -> FloatArray:
        if self.cfg.kv_launch_from_rest or self.cfg.kv_launch_alt_m <= 500.0:
            return launch_pad_velocity(self.cfg, self.r_m)
        return np.zeros(3)

    def _refresh_waiting_hunter(self) -> None:
        """Reorient the hunter craft and camera without advancing the flight or tracker."""
        self.v_m = self._standby_velocity()
        axis = launch_rail_axis(self.cfg, self.r_m)
        self._v_m_initial_staged = self.v_m + self.cfg.kv_rail_speed_mps * axis
        self.kv.init_nozzle_direction(axis)
        target = self.ekf.r_hat if self.ekf is not None else self.r_t
        self.seeker_cam.update(
            0.0, self.r_m, self.v_m, False, self.r_t, target,
            self.ast_radius_m, self.snapshot.energy_dep_watts, self.cfg.physics.r_earth,
            self.cfg.state_source, self.track_mgr.track_state,
            is_midcourse=True, in_free_flight=False, body_axis=axis, t_now=self.t,
            v_t_true=self.v_t,
        )
        self.snapshot = self._build_snapshot()

    def set_launch_angle_on_pad(self, angle_deg: int) -> bool:
        """Tilt a waiting hunter craft in place, including on a rotating launch pad."""
        if self.kv_launched or self.finished or not self.cfg.kv_launch_from_rest:
            return False
        if angle_deg not in LAUNCH_ANGLES_DEG:
            raise ValueError(f"Launch elevation must be one of {LAUNCH_ANGLES_DEG} degrees")
        self.cfg.kv_launch_angle_deg = angle_deg
        self.r_m = launch_pad_position(self.cfg, current_pad=self.r_m)
        self._refresh_waiting_hunter()
        return True

    def relocate_launch_pad_on_pad(self, x_km: float, y_km: float, alt_km: float = 0.0) -> bool:
        """Move the waiting hunter craft to a new launch pad as a timestamped event."""
        if self.kv_launched or self.finished or self.is_rendezvous:
            return False
        self.cfg.kv_downrange_offset_m = x_km * 1e3
        self.cfg.kv_crossrange_offset_m = y_km * 1e3
        self.cfg.kv_launch_alt_m = alt_km * 1e3
        self.r_m = launch_pad_position(self.cfg)
        self.pad_events.append(PadRelocationEvent(t=self.t, x_km=x_km, y_km=y_km, alt_km=alt_km))
        self._refresh_waiting_hunter()
        self._append_history(self.snapshot)
        return True

    def launch_hunter(self) -> bool:
        """Ignite and release the Asteroid Hunter craft from the pad at current time ``t``."""
        if self.kv_launched or self.finished or self.is_rendezvous:
            return False

        self.kv_launched = True
        self.kv_launch_time = self.t
        self.kv.reset()

        if self.cfg.kv_launch_from_rest:
            self.v_m = launch_rail_velocity(self.cfg, self.r_m)
            self.on_pad = self.cfg.kv_rail_speed_mps <= 1e-6 and self.cfg.kv_launch_alt_m <= 1.0
        else:
            self.v_m = self._v_m_initial_staged.copy()
            self.on_pad = False

        r_t_ref = self.ekf.r_hat if (self.use_ekf and self.ekf is not None) else self.r_t
        v_t_ref = self.ekf.v_hat if (self.use_ekf and self.ekf is not None) else self.v_t
        beta_ref = self.ekf.beta_hat if (self.use_ekf and self.ekf is not None) else self._current_beta_t_true
        reached, self.t_intercept_target = compute_initial_intercept_target_time(
            r_t_ref, v_t_ref, beta_ref, self.t, self.cfg
        )
        if reached:
            self.cfg.t_max = max(self.cfg.t_max, self.t_intercept_target + 15.0)

        dt_rem = self.t_intercept_target - self.t
        self.in_midcourse = self.cfg.guidance.midcourse_enabled and reached and (dt_rem > 2.5)
        self.handover_time = self.t if not self.in_midcourse else -1.0
        self.handover_reason = "NONE" if self.in_midcourse else "DIRECT_TERMINAL"
        self.next_midcourse_t = self.t
        self.guidance_anchor_t = self.t
        self.guidance_tick_idx = 0
        self.next_guidance_t = self.t
        if not self.on_pad:
            self.liftoff_time_s = self.t
        in_ff = not self.on_pad
        nose_now = (
            launch_rail_axis(self.cfg, self.r_m) if self.cfg.kv_launch_from_rest
            else compute_body_nose_axis(self.r_m, self.v_m, kv_launched=in_ff)
        )
        self.kv.init_nozzle_direction(nose_now)
        # Preserve the pad's mount orientation and joint motion through ignition.
        _, _, _, _, _, p_ast = compute_asteroid_aero_state(
            self.r_t, self.v_t, self._current_beta_t_true, self.ast_mass_kg, self.cfg
        )
        self.seeker_cam.update(
            0.0, self.r_m, self.v_m, True, self.r_t, r_t_ref,
            self.ast_radius_m, p_ast, self.cfg.physics.r_earth,
            self.cfg.state_source, self.track_mgr.track_state,
            is_midcourse=self.in_midcourse,
            body_axis=nose_now,
            v_t_true=self.v_t,
            in_free_flight=in_ff,
            t_now=self.t,
        )

        self.snapshot = self._build_snapshot()
        return True

    def update_live_guidance(
        self,
        law: GuidanceLawName | None = None,
        N: float | None = None,
        N1_budget_g: float | None = None,
        N2_high: float | None = None,
        N2_low: float | None = None,
        N3_high: float | None = None,
        N3_low: float | None = None,
        k1: float | None = None,
        k2: float | None = None,
        k3: float | None = None,
        axial_control: bool | None = None,
        a_lat_max_g: float | None = None,
        a_axial_max_g: float | None = None,
        a_midcourse_g: float | None = None,
        enforce_tvc_slew: bool | None = None,
    ) -> None:
        """Hot-update guidance and actuator parameters idempotently.

        Re-sending an unchanged value (e.g., when another GUI widget triggers a
        sync) leaves all internal gains including auto-tuned ``N1`` untouched.
        """
        g = self.cfg.guidance
        v = self.cfg.vehicle
        if law is not None and not self.is_rendezvous and law != g.law:
            g.law = law
        if N is not None and abs(N - g.N) > 1e-12:
            g.N = N
        if N1_budget_g is not None and abs(N1_budget_g - g.N1_budget_g) > 1e-12:
            g.N1_budget_g = N1_budget_g
            if g.auto_tune_N1 and self.n1_tuning_rate is not None:
                # Reuse the original onboard estimate, including its gain limits.
                self.n1_active = tune_n1_for_limit(self.n1_tuning_rate, N1_budget_g * G0)
        if N2_high is not None and abs(N2_high - g.N2_high) > 1e-12:
            g.N2_high = N2_high
        if N2_low is not None and abs(N2_low - g.N2_low) > 1e-12:
            g.N2_low = N2_low
        if N3_high is not None and abs(N3_high - g.N3_high) > 1e-12:
            g.N3_high = N3_high
        if N3_low is not None and abs(N3_low - g.N3_low) > 1e-12:
            g.N3_low = N3_low
        if k1 is not None and abs(k1 - g.k1) > 1e-12:
            g.k1 = k1
        if k2 is not None and abs(k2 - g.k2) > 1e-12:
            g.k2 = k2
        if k3 is not None and abs(k3 - g.k3) > 1e-12:
            g.k3 = k3
        if axial_control is not None and axial_control != v.axial_control:
            v.axial_control = axial_control
        if a_lat_max_g is not None and abs(a_lat_max_g - v.a_lat_max_g) > 1e-12:
            v.a_lat_max_g = a_lat_max_g
            self.kv.a_lat_max = a_lat_max_g * G0
        if a_axial_max_g is not None and abs(a_axial_max_g - v.a_axial_max_g) > 1e-12:
            v.a_axial_max_g = a_axial_max_g
            self.kv.a_axial_max = a_axial_max_g * G0
        if a_midcourse_g is not None and abs(a_midcourse_g - v.a_midcourse_g) > 1e-12:
            v.a_midcourse_g = a_midcourse_g
            self.kv.a_midcourse_max = a_midcourse_g * G0
        if enforce_tvc_slew is not None and enforce_tvc_slew != v.enforce_tvc_slew:
            v.enforce_tvc_slew = enforce_tvc_slew

    def _append_history(self, snap: TelemetrySnapshot) -> None:
        if self.n_hist >= self._cap:
            self._grow_buffers()
        i = self.n_hist
        self.hist_t[i] = snap.t
        self.hist_rt[i] = snap.r_t
        self.hist_vt[i] = snap.v_t
        self.hist_rm[i] = snap.r_m
        self.hist_vm[i] = snap.v_m
        self.hist_alt_t[i] = snap.alt_t_km
        self.hist_alt_m[i] = snap.alt_m_km
        self.hist_x_t[i] = snap.r_t[0] * 1e-3
        self.hist_x_m[i] = snap.r_m[0] * 1e-3
        self.hist_range[i] = snap.true_range_m
        self.hist_standoff[i] = snap.standoff_error_m
        self.hist_v_rel[i] = snap.rel_speed_mps
        self.hist_los_rate[i] = snap.los_rate_radps
        self.hist_a_cmd_g[i] = snap.a_cmd_g
        self.hist_a_act_g[i] = snap.a_act_g
        self.hist_a_limit_g[i] = snap.a_limit_g
        self.hist_dv_cmd[i] = snap.delta_v_cmd
        self.hist_dv_act[i] = snap.delta_v_act
        self.hist_beta_hat[i] = snap.beta_hat
        self.hist_sigma_beta[i] = snap.sigma_beta
        self.hist_hunter_elev_deg[i] = snap.hunter_elevation_deg
        self.hist_hunter_az_deg[i] = snap.hunter_azimuth_deg
        self.hist_gimbal_pitch_deg[i] = snap.seeker_camera.gimbal_pitch_deg
        self.hist_gimbal_yaw_deg[i] = snap.seeker_camera.gimbal_yaw_deg
        self.hist_phase[i] = 0 if snap.is_midcourse else 1
        self.n_hist = i + 1

    def _outcome_to_phase_label(self, outcome: OutcomeType) -> PhaseLabel:
        mapping: dict[OutcomeType, PhaseLabel] = {
            "PHYSICAL_CONTACT": "PHYSICAL CONTACT (POST-IMPACT UNMODELED)",
            "CLOSEST_APPROACH_ONLY": "CLOSEST APPROACH",
            "MISSED_GROUND_IMPACT": "MISSED -> GROUND IMPACT",
            "MISSED_FLYBY": "MISSED (FLYBY)",
            "ASTEROID_GROUND_IMPACT": "ASTEROID IMPACTED GROUND",
            "KV_GROUND_IMPACT": "KV IMPACTED GROUND",
            "LAUNCH_FAILED_NO_LIFTOFF": "LAUNCH FAILED (NO LIFTOFF)",
            "RENDEZVOUS_ACHIEVED": "RENDEZVOUS ACHIEVED",
            "TIME_LIMIT": "TIME LIMIT",
        }
        return mapping[outcome]

    def _build_snapshot(
        self, phase_override: PhaseLabel | None = None
    ) -> TelemetrySnapshot:
        """Pure read-only snapshot builder (NEVER mutates simulation state!)."""
        p = self.cfg.physics
        r_e = p.r_earth
        alt_t_m = float(np.linalg.norm(self.r_t)) - r_e
        alt_m_m = float(np.linalg.norm(self.r_m)) - r_e
        speed_t = float(np.linalg.norm(self.v_t))
        speed_m = float(np.linalg.norm(self.v_m))
        beta_now = self._current_beta_t_true

        rho_t, v_air_t, q_dyn, hyp_drag, app_drag, app_energy_w = compute_asteroid_aero_state(
            self.r_t, self.v_t, beta_now, self.ast_mass_kg, self.cfg
        )
        _, kv_q_dyn, kv_mach = compute_kv_aero_state(self.r_m, self.v_m, self.cfg)

        vcfg = self.cfg.vehicle
        pressure = ambient_pressure_pa(self.r_m, p) if vcfg.use_altitude_thrust and self.in_midcourse else 0.0
        mid, lat, axial = self.kv.maneuver_limits(pressure, self.in_midcourse, kv_q_dyn, kv_mach)
        # The chart shows vector magnitude, so include both enabled terminal axes.
        ceiling = mid if self.in_midcourse else math.hypot(lat, axial if vcfg.axial_control or self.is_rendezvous else 0.0)
        beta_m_now = self.kv.drag_beta(p.kv_beta)
        nose = self.seeker_cam.last_state.body_nose_axis
        incidence = body_incidence_deg(self.r_m, self.v_m, nose, p) if self.kv_launched else 0.0
        a_env_m = total_env_accel(
            self.r_m, self.v_m, beta_m_now, p, drag_enabled=p.kv_drag_enabled,
            body=self.kv.body_axis if vcfg.enforce_tvc_slew else None,
            vehicle=vcfg, vehicle_mass_kg=self.kv.current_mass_kg,
            ref_area_m2=self.kv.active_ref_area_m2,
        )

        _, rng_true, _, v_rel_true, v_cl_true, _, lam_dot_true = compute_los_kinematics(
            self.r_t, self.v_t, self.r_m, self.v_m
        )
        v_rel_norm = float(np.linalg.norm(v_rel_true))

        if self.is_rendezvous:
            lam0 = np.asarray(self.cfg.guidance.rendezvous_los_unit, dtype=np.float64)
            lam0 = lam0 / max(float(np.linalg.norm(lam0)), 1e-12)
            standoff_err = float(np.linalg.norm(
                (self.r_t - self.cfg.guidance.rendezvous_standoff_m * lam0) - self.r_m
            ))
            t_go = max(self.cfg.t_max - self.t, 0.0)
        else:
            standoff_err = rng_true
            t_go = (rng_true / v_cl_true) if (self.kv_launched and v_cl_true > 1.0) else float("inf")

        if self.is_rendezvous:
            flight_phase = "RENDEZVOUS"
        elif not self.kv_launched:
            flight_phase = "PRE_LAUNCH"
        elif self.missed_pass:
            flight_phase = "MISSED_CONTINUING"
        elif self.in_midcourse:
            flight_phase = "MIDCOURSE"
        else:
            flight_phase = "TERMINAL"

        if phase_override is not None:
            phase_label: PhaseLabel = phase_override
        elif self.finished and self.outcome is not None:
            phase_label = self._outcome_to_phase_label(self.outcome)
        elif self.is_rendezvous:
            phase_label = "SOFT-CAPTURE RENDEZVOUS"
        elif not self.kv_launched:
            phase_label = "ASTEROID INBOUND (KV ON PAD)"
        elif self.missed_pass:
            phase_label = "MISSED — ASTEROID CONTINUING"
        elif self.in_midcourse:
            phase_label = "MIDCOURSE (PREDICT+LAMBERT)"
        elif self.dt <= p.dt_fine * 1.1:
            phase_label = "ENDGAME (FINE RK4)"
        else:
            phase_label = "TERMINAL HOMING"

        if self.use_ekf and self.ekf is not None:
            r_t_hat = self.ekf.r_hat.copy()
            sigma_pos = self.ekf.sigma_pos_norm
            beta_hat = self.ekf.beta_hat
            sigma_beta = self.ekf.sigma_beta
            pos_err = float(np.linalg.norm(self.ekf.r_hat - self.r_t))
            vel_err = float(np.linalg.norm(self.ekf.v_hat - self.v_t))
        else:
            r_t_hat = self.r_t.copy()
            sigma_pos = 0.0
            beta_hat = beta_now
            sigma_beta = 0.0
            pos_err = 0.0
            vel_err = 0.0

        tm = self.track_mgr
        elevation, azimuth = hunter_ground_angles(
            self.r_m, self.seeker_cam.last_state.body_nose_axis, self.t, p.earth_rotation_enabled,
        )
        return TelemetrySnapshot(
            t=self.t,
            dt=self.dt,
            t_go=t_go,
            phase_label=phase_label,
            outcome=self.outcome,
            is_midcourse=self.in_midcourse and self.kv_launched and (not self.missed_pass),
            kv_launched=self.kv_launched,
            kv_launch_time=self.kv_launch_time,
            missed_pass=self.missed_pass,
            finished=self.finished,
            r_t=self.r_t.copy(),
            v_t=self.v_t.copy(),
            alt_t_km=alt_t_m * 1e-3,
            speed_t_mps=speed_t,
            v_air_t_mps=v_air_t,
            rho_t=rho_t,
            drag_t_mps2=app_drag,
            hypothetical_drag_t_mps2=hyp_drag,
            dyn_pressure_pa=q_dyn,
            energy_dep_watts=app_energy_w,
            fragmented=self.strength_exceeded,
            strength_exceeded=self.strength_exceeded,
            strength_exceeded_time_s=self.strength_exceeded_time_s,
            max_ast_q_dyn_pa=self.max_ast_q_dyn_pa,
            asteroid_mass_kg=self.ast_mass_kg,
            asteroid_radius_m=self.ast_radius_m,
            asteroid_area_m2=self.ast_area_m2,
            r_m=self.r_m.copy(),
            v_m=self.v_m.copy(),
            alt_m_km=alt_m_m * 1e-3,
            hunter_elevation_deg=elevation,
            hunter_azimuth_deg=azimuth,
            speed_m_mps=speed_m,
            kv_mass_kg=self.kv.current_mass_kg,
            kv_q_dyn_pa=kv_q_dyn,
            kv_max_q_dyn_pa=self.kv.max_q_dyn_pa,
            kv_aoa_deg=incidence,
            kv_max_aoa_deg=max(self.kv.max_aoa_deg, incidence),
            kv_max_q_alpha_kpa_deg=max(self.kv.max_q_alpha_kpa_deg, incidence * kv_q_dyn * 1e-3),
            kv_mach=kv_mach,
            a_cmd_raw_vec=self.last_a_cmd_raw.copy(),
            a_cmd_vec=self.last_a_cmd_lim.copy(),
            a_act_vec=self.last_a_act_disp.copy(),
            a_env_m_vec=a_env_m,
            a_cmd_g=float(np.linalg.norm(self.last_a_cmd_lim)) / G0,
            a_act_g=float(np.linalg.norm(self.last_a_act_disp)) / G0,
            a_limit_g=ceiling / G0,
            delta_v_cmd=self.kv.delta_v_cmd,
            delta_v_act=self.kv.delta_v_actual,
            total_impulse_Ns=self.kv.total_impulse_Ns,
            dv_mid_rem=self.dv_mid_mag if (self.in_midcourse and self.kv_launched) else 0.0,
            r_pip=self.r_pip_last.copy(),
            propellant_remaining_kg=self.kv.propellant_remaining_kg,
            propellant_consumed_kg=self.kv.propellant_consumed_kg,
            burn_time_s=self.kv.burn_time_s,
            engine_burnout=self.kv.engine_burnout,
            burnout_reason=self.kv.burnout_reason,
            budget_mode_label=vcfg.budget_mode_label,
            nozzle_angle_deg=self.kv.nozzle_angle_deg,
            max_nozzle_slew_rate_deg_s=self.kv.max_observed_slew_rate_deg_s,
            infeasible_cmd_count=self.kv.infeasible_cmd_count,
            last_cmd_infeasible=self.kv.last_cmd_infeasible,
            true_range_m=rng_true,
            standoff_error_m=standoff_err,
            closing_speed_mps=v_cl_true,
            rel_speed_mps=v_rel_norm,
            los_rate_radps=lam_dot_true,
            closest_approach_m=self.best_ca_m if math.isfinite(self.best_ca_m) else rng_true,
            closest_approach_time_s=self.best_ca_t,
            rendezvous_dwell_s=self.rv_dwell_elapsed,
            law=self.cfg.guidance.law,
            N=self.cfg.guidance.N,
            N1=self.n1_active,
            n2_active=self.last_n2,
            n3_active=self.last_n3,
            k1_active=self.cfg.guidance.k1 if self.cfg.vehicle.axial_control else 0.0,
            k2=self.cfg.guidance.k2,
            k3=self.cfg.guidance.k3,
            axial_control=self.cfg.vehicle.axial_control,
            a_lat_max_g=self.cfg.vehicle.a_lat_max_g,
            a_axial_max_g=self.cfg.vehicle.a_axial_max_g,
            ekf_enabled=self.use_ekf,
            r_t_hat=r_t_hat,
            ekf_sigma_pos_m=sigma_pos,
            beta_true=beta_now,
            beta_hat=beta_hat,
            sigma_beta=sigma_beta,
            ekf_pos_err_m=pos_err,
            ekf_vel_err_mps=vel_err,
            miss_distance_m=self.miss_distance_m,
            intercept_time_s=self.intercept_time_s,
            intercept_alt_km=self.intercept_alt_km,
            handover_time_s=self.handover_time,
            handover_reason=self.handover_reason,
            flight_phase=flight_phase,
            seeker_camera=self.seeker_cam.last_state,
            track_state=tm.track_state,
            track_reason=tm.track_reason,
            last_obs_source=tm.last_obs_source,
            last_obs_platform=tm.last_obs_platform,
            last_obs_range_source=tm.last_obs_range_source,
            last_obs_t_sample=tm.last_obs_t_sample,
            last_obs_t_deliver=tm.last_obs_t_deliver,
            last_obs_age_s=tm.last_obs_age_s,
            valid_obs_count=tm.valid_obs_count,
            passive_ir_obs_count=tm.passive_ir_obs_count,
            obs_counts_by_source=dict(tm.obs_counts_by_source),
            coast_duration_s=tm.coast_duration_s,
            max_coast_duration_s=tm.max_coast_duration_s,
            active_models=self.cfg.active_models_summary(),
            ir_track_active=tm.ir_track_active,
            ir_track_state=tm.ir_track_state,
            last_ir_t_sample=tm.last_ir_t_sample,
            last_ir_age_s=tm.last_ir_age_s,
            last_cam_detect_age_s=tm.last_cam_detect_age_s,
            unverified_lock_duration_s=tm.unverified_lock_duration_s,
            ekf_time_s=self.ekf.t if (self.use_ekf and self.ekf is not None) else self.t,
            camera_time_s=self.seeker_cam.last_state.t_cam,
            liftoff_time_s=self.liftoff_time_s,
            initial_rail_speed_mps=self.initial_rail_speed_mps,
            asteroid_beta_source=self.cfg.asteroid.beta_source_label,
            asteroid_beta_init=self.beta_t_true_init,
            asteroid_cd_effective=self.cfg.asteroid.effective_cd,
            single_body_post_strength=self.strength_exceeded,
            ir_terminal_active=self.ir_terminal_active,
            ir_handover_time_s=self.ir_handover_time_s,
            optical_tracker_locked=self.optical_tracker.locked,
        )

    def _next_dt(self) -> float:
        p = self.cfg.physics
        if (not self.kv_launched) or self.is_rendezvous or self.missed_pass or self.on_pad:
            dt = p.dt_coarse
        else:
            _, rng_true, _, _, v_cl_true, _, _ = compute_los_kinematics(
                self.r_t, self.v_t, self.r_m, self.v_m
            )
            t_go = (rng_true / v_cl_true) if v_cl_true > 1.0 else float("inf")
            dt = select_timestep(t_go, p)

        # Event-aligned step clamping: hit exact guidance, EKF sample, and packet delivery instants
        if self.kv_launched and self.next_guidance_t > self.t + 1e-12:
            if (self.next_guidance_t - self.t) < dt:
                dt = self.next_guidance_t - self.t
        if self.use_ekf and self.sensor is not None:
            if self.next_ekf_t > self.t + 1e-12 and (self.next_ekf_t - self.t) < dt:
                dt = self.next_ekf_t - self.t
            t_deliv = self.sensor.next_delivery_time()
            if t_deliv > self.t + 1e-12 and (t_deliv - self.t) < dt:
                dt = t_deliv - self.t
        if self.t + dt > self.cfg.t_max:
            dt = max(1e-9, self.cfg.t_max - self.t)
        return dt

    def step_once(self) -> TelemetrySnapshot:
        """Advance the physical simulation by a single adaptive RK4 step."""
        if self.finished:
            return self.snapshot

        physics = self.cfg.physics
        onboard_phys = self.onboard_phys
        gcfg = self.cfg.guidance
        vcfg = self.cfg.vehicle
        r_e = physics.r_earth
        use_us76 = physics.atmosphere_model == "us76"
        beta_now = self._current_beta_t_true
        contact_radius_now = self._current_contact_radius

        # Record asteroid & KV aero loads strictly inside the physics step
        _, _, q_ast_now, _, _, p_ast_now = compute_asteroid_aero_state(
            self.r_t, self.v_t, beta_now, self.ast_mass_kg, self.cfg
        )
        if q_ast_now > self.max_ast_q_dyn_pa:
            self.max_ast_q_dyn_pa = q_ast_now
        if (not self.strength_exceeded) and q_ast_now > self.cfg.asteroid.strength_pa:
            self.strength_exceeded = True
            self.fragmented = True
            self.strength_exceeded_time_s = self.t
        _, kv_q_now, kv_m_now = compute_kv_aero_state(self.r_m, self.v_m, self.cfg)
        self.kv.record_aero_load(kv_q_now, kv_m_now, self.t, self.snapshot.kv_aoa_deg)

        # ------------------------------------------------------------------
        # Pre-Launch Phase: Asteroid descends (with identical ablation!),
        # rotating Earth carries pad & radar, EKF tracks asteroid.
        # ------------------------------------------------------------------
        if not self.kv_launched:
            dt = self._next_dt()
            self.dt = dt
            a_t_man = _target_maneuver_accel(self.r_t, self.v_t, self.cfg.asteroid.a_maneuver_mps2)
            nx, ny, nz, nvx, nvy, nvz, new_ast_mass = rk4_step_asteroid_scalars(
                float(self.r_t[0]), float(self.r_t[1]), float(self.r_t[2]),
                float(self.v_t[0]), float(self.v_t[1]), float(self.v_t[2]),
                self.ast_mass_kg, self.beta_t_true_init, self.ast_mass0_kg, self.ast_area0_m2,
                self.cfg.asteroid.density_kg_m3, self.cfg.asteroid.cd,
                self.cfg.asteroid.use_physical_beta, self.cfg.asteroid.ablation_enabled,
                self.cfg.asteroid.heat_transfer_ch, self.cfg.asteroid.ablation_heat_q,
                dt, physics.mu, r_e, physics.rho0, physics.h_scale,
                self.cfg.asteroid.drag_enabled,
                float(a_t_man[0]), float(a_t_man[1]), float(a_t_man[2]),
                use_us76=use_us76, density_scale=physics.density_scale,
                earth_rotation=physics.earth_rotation_enabled,
                wind_enabled=physics.wind_enabled, wind_peak_mps=physics.wind_peak_mps,
            )
            new_rt = np.array([nx, ny, nz], dtype=np.float64)
            new_vt = np.array([nvx, nvy, nvz], dtype=np.float64)

            # Rotate sea-level pad & ground radar station with Earth
            if physics.earth_rotation_enabled and (self.cfg.kv_launch_from_rest or self.cfg.kv_launch_alt_m <= 500.0):
                new_rm_pad, new_vm_pad = rotate_eci_point_earth(self.r_m, dt)
            else:
                new_rm_pad, new_vm_pad = self.r_m.copy(), self.v_m.copy()
            if physics.earth_rotation_enabled:
                self.r_radar_station, _ = rotate_eci_point_earth(self.r_radar_station, dt)

            t_next = self.t + dt
            events = detect_step_events(
                t0=self.t, dt=dt,
                r_t0=self.r_t, v_t0=self.v_t, r_t1=new_rt, v_t1=new_vt,
                r_m0=self.r_m, v_m0=self.v_m, r_m1=new_rm_pad, v_m1=new_vm_pad,
                r_earth=r_e, kv_launched=False, check_proximity=False,
                contact_radius_m=contact_radius_now, kv_on_pad=True,
            )
            self.last_a_cmd_raw.fill(0.0)
            self.last_a_cmd_lim.fill(0.0)
            self.last_a_act_disp.fill(0.0)

            for ev in events:
                if ev.event_type == "ASTEROID_GROUND_IMPACT":
                    dt_ev = dt * ev.alpha
                    if self.cfg.asteroid.ablation_enabled and dt_ev > 1e-12:
                        _, _, _, _, _, _, self.ast_mass_kg = rk4_step_asteroid_scalars(
                            float(self.r_t[0]), float(self.r_t[1]), float(self.r_t[2]),
                            float(self.v_t[0]), float(self.v_t[1]), float(self.v_t[2]),
                            self.ast_mass_kg, self.beta_t_true_init, self.ast_mass0_kg, self.ast_area0_m2,
                            self.cfg.asteroid.density_kg_m3, self.cfg.asteroid.cd,
                            self.cfg.asteroid.use_physical_beta, True,
                            self.cfg.asteroid.heat_transfer_ch, self.cfg.asteroid.ablation_heat_q,
                            dt_ev, physics.mu, r_e, physics.rho0, physics.h_scale,
                            self.cfg.asteroid.drag_enabled,
                            float(a_t_man[0]), float(a_t_man[1]), float(a_t_man[2]),
                            use_us76=use_us76, density_scale=physics.density_scale,
                            earth_rotation=physics.earth_rotation_enabled,
                            wind_enabled=physics.wind_enabled, wind_peak_mps=physics.wind_peak_mps,
                        )
                        self.ast_area_m2, self.ast_radius_m = asteroid_geom_from_mass(
                            self.ast_mass_kg, self.cfg.asteroid.density_kg_m3
                        )
                    self.r_t, self.v_t = ev.r_t, ev.v_t
                    self.r_m, self.v_m = ev.r_m, ev.v_m
                    self.t = ev.t
                    _, _, _, _, _, p_ev = compute_asteroid_aero_state(
                        ev.r_t, ev.v_t, self._current_beta_t_true, self.ast_mass_kg, self.cfg
                    )
                    if self.use_ekf and self.ekf is not None:
                        if dt_ev > 1e-12:
                            self.ekf.propagate_state_only(dt_ev, drag_enabled=self.cfg.asteroid.drag_enabled)
                        r_g_ev = self.ekf.r_hat
                    else:
                        r_g_ev = ev.r_t
                    cam_ev = self.seeker_cam.update(
                        dt_ev, ev.r_m, ev.v_m, False, ev.r_t, r_g_ev,
                        self.ast_radius_m, p_ev, r_e,
                        self.cfg.state_source, self.track_mgr.track_state,
                        is_midcourse=True, in_free_flight=False, t_now=ev.t,
                        body_axis=launch_rail_axis(self.cfg, ev.r_m),
                        v_t_true=ev.v_t,
                    )
                    self.track_mgr.advance_time(ev.t, dt_ev, cam_state=cam_ev)
                    self.finished = True
                    self.outcome = "ASTEROID_GROUND_IMPACT"
                    self.intercept_time_s = ev.t
                    self.intercept_alt_km = max(0.0, ev.alt_t_km)
                    self.miss_distance_m = ev.separation_m
                    self.snapshot = self._build_snapshot()
                    self._append_history(self.snapshot)
                    return self.snapshot

            # Coupled 4th-order ablated mass identical during standby and flight!
            if self.cfg.asteroid.ablation_enabled:
                self.ast_mass_kg = new_ast_mass
                self.ast_area_m2, self.ast_radius_m = asteroid_geom_from_mass(
                    self.ast_mass_kg, self.cfg.asteroid.density_kg_m3
                )
            _, _, _, _, _, p_ast_post = compute_asteroid_aero_state(
                new_rt, new_vt, self._current_beta_t_true, self.ast_mass_kg, self.cfg
            )
            self.kv.init_nozzle_direction(launch_rail_axis(self.cfg, new_rm_pad))
            if self.use_ekf and self.ekf is not None and self.sensor is not None:
                self.ekf.propagate_state_only(dt, drag_enabled=self.cfg.asteroid.drag_enabled)
                cam_st = self.seeker_cam.update(
                    dt, new_rm_pad, new_vm_pad, False, new_rt, self.ekf.r_hat,
                    self.ast_radius_m, p_ast_post, r_e,
                    self.cfg.state_source, self.track_mgr.track_state,
                    is_midcourse=True, in_free_flight=False, t_now=t_next,
                    body_axis=self.kv.body_axis,
                    v_t_true=new_vt,
                )
                self.track_mgr.advance_time(t_next, dt, cam_state=cam_st)
                if t_next >= self.next_ekf_t - 1e-12:
                    self.ekf.sync_covariance(drag_enabled=self.cfg.asteroid.drag_enabled)
                    self.sensor.sample_only(
                        new_rt, new_rm_pad, t_now=t_next,
                        r_radar_station=self.r_radar_station,
                        kv_launched=False,
                        camera=cam_st,
                        require_ir_for_optical=self.cfg.seeker.use_passive_ir_measurement,
                    )
                    self.ekf_sample_idx += 1
                    self.next_ekf_t = self.ekf_sample_idx * self.cfg.ekf.ts
                    sig_p = self.ekf.sigma_pos_norm
                    if sig_p > 1e-9:
                        self.ekf_err_sigma_ratios.append(float(np.linalg.norm(self.ekf.r_hat - new_rt)) / sig_p)
                if t_next >= self.sensor.next_delivery_time() - 1e-12:
                    self.ekf.sync_covariance(drag_enabled=self.cfg.asteroid.drag_enabled)
                    pkts = self.sensor.deliver_due_packets(t_next)
                    for pkt in pkts:
                        self.ekf.update_packet(pkt, t_now=t_next, drag_enabled=self.cfg.asteroid.drag_enabled)
                        self.track_mgr.record_packet(pkt, t_next, cam_st)
                        self.packet_log.append((pkt.t_sample, pkt.t_deliver, t_next, pkt.sensor_id, pkt.has_passive_ir))
            else:
                cam_st = self.seeker_cam.update(
                    dt, new_rm_pad, new_vm_pad, False, new_rt, new_rt,
                    self.ast_radius_m, p_ast_post, r_e,
                    self.cfg.state_source, self.track_mgr.track_state,
                    is_midcourse=True, in_free_flight=False, t_now=t_next,
                    body_axis=self.kv.body_axis,
                    v_t_true=new_vt,
                )
                self.track_mgr.advance_time(t_next, dt, cam_state=cam_st)

            self.r_t, self.v_t = new_rt, new_vt
            self.r_m, self.v_m = new_rm_pad, new_vm_pad
            self.t = t_next
            self.step_count += 1
            if self.t >= self.cfg.t_max - 1e-12:
                self.finished = True
                self.outcome = "TIME_LIMIT"
                self.intercept_time_s = self.t
                self.intercept_alt_km = (float(np.linalg.norm(new_rt)) - r_e) * 1e-3
                self.miss_distance_m = float(np.linalg.norm(new_rt - self.r_m))
            self.snapshot = self._build_snapshot()
            self._append_history(self.snapshot)
            return self.snapshot

        # ------------------------------------------------------------------
        # Airborne Phase (Intercept or Rendezvous)
        # ------------------------------------------------------------------
        force_mass_mode = vcfg.propulsion_model == "force_mass"
        use_mass_drag = vcfg.use_mass_dependent_drag or force_mass_mode
        zero_vec = np.zeros(3, dtype=np.float64)
        kv_p_amb = ambient_pressure_pa(self.r_m, physics) if vcfg.use_altitude_thrust else 0.0

        if self.use_ekf and self.ekf is not None:
            r_t_g = self.ekf.r_hat
            v_t_g = self.ekf.v_hat
            beta_t_g = self.ekf.beta_hat
        else:
            r_t_g = self.r_t
            v_t_g = self.v_t
            beta_t_g = beta_now

        _, rng_true, lam_true, _, v_cl_true, lam_dot_true_vec, lam_dot_true = compute_los_kinematics(
            self.r_t, self.v_t, self.r_m, self.v_m
        )
        if rng_true < self.best_ca_m:
            self.best_ca_m = rng_true
            self.best_ca_t = self.t

        if self.use_ekf:
            _, rng_g, lam_g, _, v_cl_g, lam_dot_g, lam_dot_norm_g = compute_los_kinematics(
                r_t_g, v_t_g, self.r_m, self.v_m
            )
        else:
            rng_g = rng_true
            lam_g = lam_true
            v_cl_g = v_cl_true
            lam_dot_g = lam_dot_true_vec
            lam_dot_norm_g = lam_dot_true

        # Unified midcourse -> terminal handover check
        g_dt = max(gcfg.guidance_dt, 1e-6)
        # Radar Cutoff (default 25 km) -> Pure IR-only gimbal-angle + FPA pixel guidance handover
        if (
            (not self.ir_terminal_active)
            and self.use_ekf
            and (not self.is_rendezvous)
            and self.cfg.seeker.use_passive_ir_measurement
            and self.cfg.ekf.radar_cutoff_range_m > 0.0
            and (not self.on_pad)
            and rng_g <= self.cfg.ekf.radar_cutoff_range_m
        ):
            self.ir_terminal_active = True
            self.ir_handover_time_s = self.t
            self.optical_tracker.activate(lam_g, lam_dot_g)
            if self.in_midcourse and not self.missed_pass:
                self.in_midcourse = False
                self.handover_time = self.t
                self.handover_reason = "IR_HANDOVER"
                self.handover_idx = self.n_hist
                self.guidance_anchor_t = self.t
                self.guidance_tick_idx = 0
                self.next_guidance_t = self.t
                if vcfg.staging_enabled and vcfg.separate_on_handover and self.kv.stage_index == 1:
                    self.kv.separate_stage(self.t)
                vel_u = compute_body_nose_axis(self.r_m, self.v_m, kv_launched=(not self.on_pad))
                self.kv.on_phase_transition(
                    los_unit=lam_g,
                    is_midcourse=False,
                    vel_unit=vel_u,
                    axial_control_override=None,
                    pressure_pa=kv_p_amb,
                    q_pa=kv_q_now,
                    mach=kv_m_now,
                )

        if self.in_midcourse and not self.missed_pass:
            t_go_est = (rng_g / v_cl_g) if v_cl_g > 1.0 else float("inf")
            if self.t >= self.next_midcourse_t - 1e-12:
                self.a_mid_cached, self.r_pip_last, _, self.dv_mid_mag = lambert_guidance(
                    r_t=r_t_g,
                    v_t=v_t_g,
                    beta_t=beta_t_g,
                    r_m=self.r_m,
                    v_m=self.v_m,
                    t_current=self.t,
                    t_f=self.t_intercept_target,
                    a_midcourse_mag=self.kv.acceleration_limits(kv_p_amb)[0],
                    dt_step=max(g_dt, physics.dt_coarse),
                    physics_cfg=onboard_phys,
                    guidance_cfg=gcfg,
                    target_drag=self.cfg.asteroid.drag_enabled,
                    beta_m=self.kv.drag_beta(onboard_phys.kv_beta),
                )
                self.next_midcourse_t = self.t + gcfg.midcourse_update_dt

            do_ho, ho_reason = should_handover_to_terminal(
                self.dv_mid_mag, t_go_est, self.t, self.t_intercept_target, self.kv_launch_time, gcfg
            )
            if do_ho:
                self.in_midcourse = False
                self.handover_time = self.t
                self.handover_reason = ho_reason
                self.handover_idx = self.n_hist
                self.guidance_anchor_t = self.t
                self.guidance_tick_idx = 0
                self.next_guidance_t = self.t
                if vcfg.staging_enabled and vcfg.separate_on_handover and self.kv.stage_index == 1:
                    self.kv.separate_stage(self.t)
                vel_u = compute_body_nose_axis(self.r_m, self.v_m, kv_launched=(not self.on_pad))
                self.kv.on_phase_transition(
                    los_unit=lam_g,
                    is_midcourse=False,
                    vel_unit=vel_u,
                    axial_control_override=True if self.is_rendezvous else None,
                    pressure_pa=kv_p_amb,
                    q_pa=kv_q_now,
                    mach=kv_m_now,
                )

        a_t_man_true = _target_maneuver_accel(self.r_t, self.v_t, self.cfg.asteroid.a_maneuver_mps2)
        a_t_man_onboard = zero_vec if self.use_ekf else a_t_man_true
        lam0 = np.asarray(gcfg.rendezvous_los_unit, dtype=np.float64)
        lam0 = lam0 / max(float(np.linalg.norm(lam0)), 1e-12)

        vel_unit = compute_body_nose_axis(self.r_m, self.v_m, kv_launched=(not self.on_pad))
        use_axial_now = True if self.is_rendezvous else vcfg.axial_control

        # Decoupled fixed-rate flight-computer guidance clock (exact integer grid)
        if self.t >= self.next_guidance_t - 1e-12:
            t_planned_g = self.next_guidance_t
            a_t_env_g = total_env_accel(
                r_t_g, v_t_g, beta_t_g, onboard_phys, drag_enabled=self.cfg.asteroid.drag_enabled
            )
            beta_m_onboard = self.kv.drag_beta(onboard_phys.kv_beta)
            a_m_env_g = total_env_accel(
                self.r_m, self.v_m, beta_m_onboard, onboard_phys, drag_enabled=onboard_phys.kv_drag_enabled,
                body=self.kv.body_axis if vcfg.enforce_tvc_slew else None,
                vehicle=vcfg, vehicle_mass_kg=self.kv.current_mass_kg,
                ref_area_m2=self.kv.active_ref_area_m2,
            )
            a_t_eff = (a_t_env_g + a_t_man_onboard) - a_m_env_g

            can_steer_now = self.kv.propellant_available or (
                vcfg.use_hybrid_aero_maneuver and (not self.in_midcourse) and kv_q_now > 1.0
            )
            if self.missed_pass or not can_steer_now:
                a_cmd_raw = zero_vec
            elif self.in_midcourse:
                a_cmd_raw = self.a_mid_cached
            elif self.is_rendezvous:
                a_cmd_raw, _, self.capture_axis, _ = yanushevsky_rendezvous_3d(
                    r_t=r_t_g, v_t=v_t_g, a_t_eff=a_t_eff,
                    r_m=self.r_m, v_m=self.v_m,
                    r0=gcfg.rendezvous_standoff_m, lam0=lam0, guidance_cfg=gcfg,
                )
            else:
                los_override: tuple[FloatArray, FloatArray] | None = None
                if self.ir_terminal_active:
                    lam_opt, lam_dot_opt = self.optical_tracker.step(
                        g_dt, self.seeker_cam.last_state, b_sig_floor_rad=self.cfg.ekf.optical_angle_sigma_rad,
                    )
                    los_override = (lam_opt, lam_dot_opt)
                    lam_g = lam_opt
                    lam_dot_norm_g = float(np.linalg.norm(lam_dot_opt))

                if gcfg.auto_tune_N1 and self.n1_tuning_rate is None and gcfg.law == "yanushevsky_cubic":
                    self.n1_tuning_rate = lam_dot_norm_g
                    self.n1_active = tune_n1_for_limit(lam_dot_norm_g, gcfg.N1_budget_g * G0)

                if gcfg.law == "pn":
                    a_cmd_raw = pn_3d(r_t_g, v_t_g, self.r_m, self.v_m, N=gcfg.N, los_override=los_override)
                elif gcfg.law == "apn":
                    a_cmd_raw = apn_3d(r_t_g, v_t_g, a_t_eff, self.r_m, self.v_m, N=gcfg.N, los_override=los_override)
                else:
                    a_cmd_raw, self.last_n2, self.last_n3 = yanushevsky_lyapunov_cubic_3d_with_gains(
                        r_t=r_t_g, v_t=v_t_g, a_t_eff=a_t_eff,
                        r_m=self.r_m, v_m=self.v_m,
                        guidance_cfg=gcfg, axial_control=vcfg.axial_control,
                        n1_active=self.n1_active,
                        los_override=los_override,
                    )

            self.last_a_cmd_raw = a_cmd_raw.copy()
            self.a_cmd_held = self.kv.saturate_command(
                a_cmd_raw,
                los_unit=self.capture_axis if self.is_rendezvous else lam_g,
                vel_unit=vel_unit,
                is_midcourse=self.in_midcourse and (not self.missed_pass),
                axial_control_override=use_axial_now,
                dt_slew=g_dt,
                pressure_pa=kv_p_amb,
                q_pa=kv_q_now,
                mach=kv_m_now,
            )
            self.guidance_update_times.append((t_planned_g, self.t))
            self.guidance_tick_idx += 1
            self.next_guidance_t = self.guidance_anchor_t + self.guidance_tick_idx * g_dt

        if self.is_rendezvous:
            lam_g = self.capture_axis
        elif self.ir_terminal_active:
            lam_g = self.optical_tracker.lam_hat

        dt_target = self._next_dt()
        self.dt = dt_target
        if dt_target < self.min_dt_used:
            self.min_dt_used = dt_target

        can_actuate = self.kv.propellant_available or (
            vcfg.use_hybrid_aero_maneuver and (not self.in_midcourse) and kv_q_now > 1.0
        )
        a_cmd_lim = self.a_cmd_held if can_actuate else zero_vec
        self.last_a_cmd_lim = a_cmd_lim

        # No-liftoff failure when resting on sea-level pad with zero fuel
        if self.on_pad and not self.kv.propellant_available:
            self.finished = True
            self.outcome = "LAUNCH_FAILED_NO_LIFTOFF"
            self.intercept_time_s = self.t
            self.intercept_alt_km = (float(np.linalg.norm(self.r_t)) - r_e) * 1e-3
            self.miss_distance_m = rng_true
            self.snapshot = self._build_snapshot()
            self._append_history(self.snapshot)
            return self.snapshot

        # Exact sub-step burnout splitting
        a_act_curr = self.kv.clamp_actual_accel(
            lam_g, vel_unit=vel_unit,
            is_midcourse=self.in_midcourse and (not self.missed_pass),
            axial_control_override=use_axial_now,
            pressure_pa=kv_p_amb,
            q_pa=kv_q_now,
            mach=kv_m_now,
        )
        dt_burn, burn_reason = self.kv.compute_burn_substep_dt(dt_target, a_cmd_lim, a_act_curr)
        if burn_reason != "NONE" and dt_burn < dt_target - 1e-12:
            substeps: list[tuple[float, bool, str]] = []
            if dt_burn > 1e-12:
                substeps.append((dt_burn, True, burn_reason))
            else:
                self.kv.force_burnout(burn_reason)
            rem_dt = dt_target - dt_burn
            if rem_dt > 1e-12:
                substeps.append((rem_dt, False, "NONE"))
        else:
            substeps = [(dt_target, self.kv.propellant_available, "NONE")]

        sub_idx = 0
        while sub_idx < len(substeps):
            dt_sub, prop_flag, force_reason_after = substeps[sub_idx]
            sub_idx += 1
            cmd_sub = (
                a_cmd_lim
                if (prop_flag or (vcfg.use_hybrid_aero_maneuver and (not self.in_midcourse)))
                else zero_vec
            )
            step_dry_mass = self.kv.active_dry_mass_kg
            step_isp_s = self.kv.acceleration_limits(kv_p_amb, self.in_midcourse)[3]
            step_cd_area = self.kv.active_cd_area
            step_ref_area = self.kv.active_ref_area_m2
            (
                new_rt, new_vt, new_rm, new_vm,
                new_af, new_am, new_jm,
                a_phys_end, dv_actual_step, new_mass, impulse_step, lifted_off, new_ast_mass,
            ) = rk4_step_coupled(
                r_t=self.r_t, v_t=self.v_t, beta_t=beta_now,
                target_drag=self.cfg.asteroid.drag_enabled,
                a_t_man=a_t_man_true,
                r_m=self.r_m, v_m=self.v_m, beta_m=physics.kv_beta,
                kv_drag=physics.kv_drag_enabled,
                a_f=self.kv.a_f, a_m_act=self.kv.a_act, j_m_act=self.kv.j_act,
                a_cmd_lim=cmd_sub,
                tau_seeker=vcfg.tau_seeker, omega_m=vcfg.omega_m, zeta=vcfg.zeta,
                dt=dt_sub, physics_cfg=physics,
                los_unit=lam_g,
                is_midcourse=self.in_midcourse and (not self.missed_pass),
                use_axial=use_axial_now,
                a_mid_max=self.kv.a_midcourse_max,
                a_lat_max=self.kv.a_lat_max,
                a_ax_max=self.kv.a_axial_max,
                propellant_ok=prop_flag,
                force_mass_mode=force_mass_mode,
                kv_mass_kg=self.kv.current_mass_kg,
                kv_dry_mass_kg=step_dry_mass,
                kv_isp_s=vcfg.isp_s,
                max_mid_thrust_N=vcfg.max_midcourse_thrust_N,
                max_lat_thrust_N=vcfg.max_lateral_thrust_N,
                max_ax_thrust_N=vcfg.max_axial_thrust_N,
                use_mass_drag=use_mass_drag,
                kv_cd_area=step_cd_area,
                enforce_tvc_slew=vcfg.enforce_tvc_slew,
                tvc_slew_rad=self.kv.tvc_slew_rad,
                on_pad_constraint=self.on_pad,
                boost_turn=self.kv.attitude_turn(vel_unit),
                vehicle=vcfg, rail_axis=self.kv.body_axis if self.on_pad else None,
                kv_ref_area_m2=step_ref_area,
                prev_nozzle_dir=self.kv.nozzle_dir,
                tvc_slew_rate_rad_s=self.kv.tvc_slew_rate_rad_s,
                track_propellant_mass=vcfg.mass_depletion_active,
                ast_ablation=self.cfg.asteroid.ablation_enabled,
                ast_mass_kg=self.ast_mass_kg,
                ast_mass0_kg=self.ast_mass0_kg,
                ast_area0_m2=self.ast_area0_m2,
                ast_density_kg_m3=self.cfg.asteroid.density_kg_m3,
                ast_cd=self.cfg.asteroid.cd,
                ast_use_physical_beta=self.cfg.asteroid.use_physical_beta,
                ast_ch=self.cfg.asteroid.heat_transfer_ch,
                ast_q_abl=self.cfg.asteroid.ablation_heat_q,
                ast_beta_init=self.beta_t_true_init,
            )
            if prop_flag and vcfg.enforce_propellant_budget:
                dv_rem = self.kv.dv_budget_at_isp(step_isp_s)
                if dv_actual_step > dv_rem * (1.0 + 1e-4) and dv_rem > 0.0:
                    lo_f, hi_f = 0.0, dt_sub
                    for _ in range(18):
                        mid_f = 0.5 * (lo_f + hi_f)
                        res_mid = rk4_step_coupled(
                            r_t=self.r_t, v_t=self.v_t, beta_t=beta_now,
                            target_drag=self.cfg.asteroid.drag_enabled,
                            a_t_man=a_t_man_true,
                            r_m=self.r_m, v_m=self.v_m, beta_m=physics.kv_beta,
                            kv_drag=physics.kv_drag_enabled,
                            a_f=self.kv.a_f, a_m_act=self.kv.a_act, j_m_act=self.kv.j_act,
                            a_cmd_lim=cmd_sub,
                            tau_seeker=vcfg.tau_seeker, omega_m=vcfg.omega_m, zeta=vcfg.zeta,
                            dt=mid_f, physics_cfg=physics,
                            los_unit=lam_g,
                            is_midcourse=self.in_midcourse and (not self.missed_pass),
                            use_axial=use_axial_now,
                            a_mid_max=self.kv.a_midcourse_max,
                            a_lat_max=self.kv.a_lat_max,
                            a_ax_max=self.kv.a_axial_max,
                            propellant_ok=True,
                            force_mass_mode=force_mass_mode,
                            kv_mass_kg=self.kv.current_mass_kg,
                            kv_dry_mass_kg=step_dry_mass,
                            kv_isp_s=vcfg.isp_s,
                            max_mid_thrust_N=vcfg.max_midcourse_thrust_N,
                            max_lat_thrust_N=vcfg.max_lateral_thrust_N,
                            max_ax_thrust_N=vcfg.max_axial_thrust_N,
                            use_mass_drag=use_mass_drag,
                            kv_cd_area=step_cd_area,
                            enforce_tvc_slew=vcfg.enforce_tvc_slew,
                            tvc_slew_rad=self.kv.tvc_slew_rad,
                            on_pad_constraint=self.on_pad,
                            boost_turn=self.kv.attitude_turn(vel_unit),
                            vehicle=vcfg, rail_axis=self.kv.body_axis if self.on_pad else None,
                            kv_ref_area_m2=step_ref_area,
                            prev_nozzle_dir=self.kv.nozzle_dir,
                            tvc_slew_rate_rad_s=self.kv.tvc_slew_rate_rad_s,
                            track_propellant_mass=vcfg.mass_depletion_active,
                            ast_ablation=self.cfg.asteroid.ablation_enabled,
                            ast_mass_kg=self.ast_mass_kg,
                            ast_mass0_kg=self.ast_mass0_kg,
                            ast_area0_m2=self.ast_area0_m2,
                            ast_density_kg_m3=self.cfg.asteroid.density_kg_m3,
                            ast_cd=self.cfg.asteroid.cd,
                            ast_use_physical_beta=self.cfg.asteroid.use_physical_beta,
                            ast_ch=self.cfg.asteroid.heat_transfer_ch,
                            ast_q_abl=self.cfg.asteroid.ablation_heat_q,
                            ast_beta_init=self.beta_t_true_init,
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
                        r_t=self.r_t, v_t=self.v_t, beta_t=beta_now,
                        target_drag=self.cfg.asteroid.drag_enabled,
                        a_t_man=a_t_man_true,
                        r_m=self.r_m, v_m=self.v_m, beta_m=physics.kv_beta,
                        kv_drag=physics.kv_drag_enabled,
                        a_f=self.kv.a_f, a_m_act=self.kv.a_act, j_m_act=self.kv.j_act,
                        a_cmd_lim=cmd_sub,
                        tau_seeker=vcfg.tau_seeker, omega_m=vcfg.omega_m, zeta=vcfg.zeta,
                        dt=dt_sub, physics_cfg=physics,
                        los_unit=lam_g,
                        is_midcourse=self.in_midcourse and (not self.missed_pass),
                        use_axial=use_axial_now,
                        a_mid_max=self.kv.a_midcourse_max,
                        a_lat_max=self.kv.a_lat_max,
                        a_ax_max=self.kv.a_axial_max,
                        propellant_ok=True,
                        force_mass_mode=force_mass_mode,
                        kv_mass_kg=self.kv.current_mass_kg,
                        kv_dry_mass_kg=step_dry_mass,
                        kv_isp_s=vcfg.isp_s,
                        max_mid_thrust_N=vcfg.max_midcourse_thrust_N,
                        max_lat_thrust_N=vcfg.max_lateral_thrust_N,
                        max_ax_thrust_N=vcfg.max_axial_thrust_N,
                        use_mass_drag=use_mass_drag,
                        kv_cd_area=step_cd_area,
                        enforce_tvc_slew=vcfg.enforce_tvc_slew,
                        tvc_slew_rad=self.kv.tvc_slew_rad,
                        on_pad_constraint=self.on_pad,
                        boost_turn=self.kv.attitude_turn(vel_unit),
                        vehicle=vcfg, rail_axis=self.kv.body_axis if self.on_pad else None,
                        kv_ref_area_m2=step_ref_area,
                        prev_nozzle_dir=self.kv.nozzle_dir,
                        tvc_slew_rate_rad_s=self.kv.tvc_slew_rate_rad_s,
                        track_propellant_mass=vcfg.mass_depletion_active,
                        ast_ablation=self.cfg.asteroid.ablation_enabled,
                        ast_mass_kg=self.ast_mass_kg,
                        ast_mass0_kg=self.ast_mass0_kg,
                        ast_area0_m2=self.ast_area0_m2,
                        ast_density_kg_m3=self.cfg.asteroid.density_kg_m3,
                        ast_cd=self.cfg.asteroid.cd,
                        ast_use_physical_beta=self.cfg.asteroid.use_physical_beta,
                        ast_ch=self.cfg.asteroid.heat_transfer_ch,
                        ast_q_abl=self.cfg.asteroid.ablation_heat_q,
                        ast_beta_init=self.beta_t_true_init,
                    )
            started_on_pad = self.on_pad
            if lifted_off and self.on_pad:
                self.on_pad = False
                self.liftoff_time_s = self.t + dt_sub

            def _sync_rt_event_clocks(
                _ev_t: float, _ev_alpha: float,
                _ev_rt: FloatArray, _ev_vt: FloatArray,
                _ev_rm: FloatArray, _ev_vm: FloatArray,
            ) -> None:
                dt_ev = dt_sub * _ev_alpha
                if self.cfg.asteroid.ablation_enabled and dt_ev > 1e-12:
                    _, _, _, _, _, _, self.ast_mass_kg = rk4_step_asteroid_scalars(
                        float(self.r_t[0]), float(self.r_t[1]), float(self.r_t[2]),
                        float(self.v_t[0]), float(self.v_t[1]), float(self.v_t[2]),
                        self.ast_mass_kg, self.beta_t_true_init, self.ast_mass0_kg, self.ast_area0_m2,
                        self.cfg.asteroid.density_kg_m3, self.cfg.asteroid.cd,
                        self.cfg.asteroid.use_physical_beta, True,
                        self.cfg.asteroid.heat_transfer_ch, self.cfg.asteroid.ablation_heat_q,
                        dt_ev, physics.mu, r_e, physics.rho0, physics.h_scale,
                        self.cfg.asteroid.drag_enabled,
                        float(a_t_man_true[0]), float(a_t_man_true[1]), float(a_t_man_true[2]),
                        use_us76=use_us76, density_scale=physics.density_scale,
                        earth_rotation=physics.earth_rotation_enabled,
                        wind_enabled=physics.wind_enabled, wind_peak_mps=physics.wind_peak_mps,
                    )
                    self.ast_area_m2, self.ast_radius_m = asteroid_geom_from_mass(
                        self.ast_mass_kg, self.cfg.asteroid.density_kg_m3
                    )
                _, _, _, _, _, p_ev = compute_asteroid_aero_state(
                    _ev_rt, _ev_vt, self._current_beta_t_true, self.ast_mass_kg, self.cfg
                )
                if self.use_ekf and self.ekf is not None:
                    if dt_ev > 1e-12:
                        self.ekf.propagate_state_only(dt_ev, drag_enabled=self.cfg.asteroid.drag_enabled)
                    r_g_ev = self.ekf.r_hat
                else:
                    r_g_ev = _ev_rt
                cam_ev = self.seeker_cam.update(
                    dt_ev, _ev_rm, _ev_vm, True, _ev_rt, r_g_ev,
                    self.ast_radius_m, p_ev, r_e,
                    self.cfg.state_source, self.track_mgr.track_state,
                    is_midcourse=self.in_midcourse and (not self.missed_pass),
                    body_axis=self.kv.body_axis if vcfg.enforce_tvc_slew else None,
                    v_t_true=_ev_vt,
                    in_free_flight=(not self.on_pad),
                    t_now=_ev_t,
                )
                self.track_mgr.advance_time(_ev_t, dt_ev, cam_state=cam_ev)

            events = detect_step_events(
                t0=self.t, dt=dt_sub,
                r_t0=self.r_t, v_t0=self.v_t, r_t1=new_rt, v_t1=new_vt,
                r_m0=self.r_m, v_m0=self.v_m, r_m1=new_rm, v_m1=new_vm,
                r_earth=r_e, kv_launched=True,
                check_proximity=(
                    (not self.is_rendezvous)
                    and (not self.missed_pass)
                    and ((self.t - self.kv_launch_time) > 0.5)
                ),
                contact_radius_m=contact_radius_now,
                kv_on_pad=self.on_pad,
                kv_radius_m=vcfg.kv_radius_m,
            )

            for ev in events:
                if ev.event_type == "PHYSICAL_CONTACT":
                    self.last_a_act_disp = self.kv.commit_step(
                        new_af, new_am, new_jm, cmd_sub, a_phys_end,
                        dv_actual_step, new_mass, impulse_step, dt_sub, scale_fraction=ev.alpha,
                        body_nose_unit=compute_body_nose_axis(ev.r_m, ev.v_m, kv_launched=not self.on_pad),
                        on_pad=started_on_pad, step_isp_s=step_isp_s,
                    )
                    _sync_rt_event_clocks(ev.t, ev.alpha, ev.r_t, ev.v_t, ev.r_m, ev.v_m)
                    self.r_t, self.v_t, self.r_m, self.v_m = ev.r_t, ev.v_t, ev.r_m, ev.v_m
                    self.t = ev.t
                    self.finished = True
                    self.outcome = "PHYSICAL_CONTACT"
                    self.intercept_time_s = ev.t
                    self.intercept_alt_km = ev.alt_t_km
                    self.miss_distance_m = ev.separation_m
                    if ev.separation_m < self.best_ca_m:
                        self.best_ca_m = ev.separation_m
                        self.best_ca_t = ev.t
                    self.snapshot = self._build_snapshot()
                    self._append_history(self.snapshot)
                    return self.snapshot

                if ev.event_type == "CLOSEST_APPROACH":
                    if ev.separation_m < self.best_ca_m:
                        self.best_ca_m = ev.separation_m
                        self.best_ca_t = ev.t
                    if contact_radius_now is None:
                        self.last_a_act_disp = self.kv.commit_step(
                            new_af, new_am, new_jm, cmd_sub, a_phys_end,
                            dv_actual_step, new_mass, impulse_step, dt_sub, scale_fraction=ev.alpha,
                            body_nose_unit=compute_body_nose_axis(ev.r_m, ev.v_m, kv_launched=not self.on_pad),
                            on_pad=started_on_pad, step_isp_s=step_isp_s,
                        )
                        _sync_rt_event_clocks(ev.t, ev.alpha, ev.r_t, ev.v_t, ev.r_m, ev.v_m)
                        self.r_t, self.v_t, self.r_m, self.v_m = ev.r_t, ev.v_t, ev.r_m, ev.v_m
                        self.t = ev.t
                        self.finished = True
                        self.outcome = "CLOSEST_APPROACH_ONLY"
                        self.intercept_time_s = ev.t
                        self.intercept_alt_km = ev.alt_t_km
                        self.miss_distance_m = ev.separation_m
                        self.snapshot = self._build_snapshot()
                        self._append_history(self.snapshot)
                        return self.snapshot
                    self.missed_pass = True
                    self.miss_distance_m = self.best_ca_m
                    saved = (self.t, self.r_t, self.v_t, self.r_m, self.v_m)
                    self.t, self.r_t, self.v_t, self.r_m, self.v_m = ev.t, ev.r_t, ev.v_t, ev.r_m, ev.v_m
                    self._append_history(self._build_snapshot())
                    self.t, self.r_t, self.v_t, self.r_m, self.v_m = saved
                    continue

                if ev.event_type in ("ASTEROID_GROUND_IMPACT", "KV_GROUND_IMPACT"):
                    self.last_a_act_disp = self.kv.commit_step(
                        new_af, new_am, new_jm, cmd_sub, a_phys_end,
                        dv_actual_step, new_mass, impulse_step, dt_sub, scale_fraction=ev.alpha,
                        body_nose_unit=compute_body_nose_axis(ev.r_m, ev.v_m, kv_launched=not self.on_pad),
                        on_pad=started_on_pad, step_isp_s=step_isp_s,
                    )
                    _sync_rt_event_clocks(ev.t, ev.alpha, ev.r_t, ev.v_t, ev.r_m, ev.v_m)
                    self.r_t, self.v_t, self.r_m, self.v_m = ev.r_t, ev.v_t, ev.r_m, ev.v_m
                    self.t = ev.t
                    self.finished = True
                    if ev.event_type == "ASTEROID_GROUND_IMPACT":
                        self.outcome = "MISSED_GROUND_IMPACT" if self.missed_pass else "ASTEROID_GROUND_IMPACT"
                        self.intercept_alt_km = max(0.0, ev.alt_t_km)
                    else:
                        self.outcome = "KV_GROUND_IMPACT"
                        self.intercept_alt_km = ev.alt_t_km
                    self.intercept_time_s = ev.t
                    self.miss_distance_m = self.best_ca_m if self.missed_pass else ev.separation_m
                    self.snapshot = self._build_snapshot()
                    self._append_history(self.snapshot)
                    return self.snapshot

            nose_end = (
                launch_rail_axis(self.cfg, new_rm) if self.on_pad or (started_on_pad and vcfg.enforce_tvc_slew)
                else compute_body_nose_axis(new_rm, new_vm, kv_launched=True)
            )
            self.last_a_act_disp = self.kv.commit_step(
                new_af, new_am, new_jm, cmd_sub, a_phys_end,
                dv_actual_step, new_mass, impulse_step, dt_sub, scale_fraction=1.0,
                body_nose_unit=nose_end, on_pad=started_on_pad, step_isp_s=step_isp_s,
            )
            if force_reason_after != "NONE":
                self.kv.force_burnout(force_reason_after)  # type: ignore[arg-type]
                self.last_a_act_disp = zero_vec

            if vcfg.staging_enabled and self.kv.stage_index == 1 and self.kv.booster_prop_remaining_kg <= 1e-6:
                self.kv.separate_stage(self.t + dt_sub)
                if self.in_midcourse:
                    self.in_midcourse = False
                    self.handover_time = self.t + dt_sub
                    self.handover_reason = "STAGE_SEPARATION"
                    self.handover_idx = self.n_hist
                    self.guidance_anchor_t = self.t + dt_sub
                    self.guidance_tick_idx = 0
                    self.next_guidance_t = self.t + dt_sub
                    self.kv.on_phase_transition(
                        los_unit=lam_g,
                        is_midcourse=False,
                        vel_unit=nose_end,
                        axial_control_override=True if self.is_rendezvous else None,
                        pressure_pa=kv_p_amb,
                        q_pa=kv_q_now,
                        mach=kv_m_now,
                    )

            if self.cfg.asteroid.ablation_enabled:
                self.ast_mass_kg = new_ast_mass
                self.ast_area_m2, self.ast_radius_m = asteroid_geom_from_mass(
                    self.ast_mass_kg, self.cfg.asteroid.density_kg_m3
                )
            if physics.earth_rotation_enabled:
                self.r_radar_station, _ = rotate_eci_point_earth(self.r_radar_station, dt_sub)

            t_next = self.t + dt_sub
            _, _, _, _, _, p_ast_post = compute_asteroid_aero_state(
                new_rt, new_vt, self._current_beta_t_true, self.ast_mass_kg, self.cfg
            )
            if self.use_ekf and self.ekf is not None and self.sensor is not None:
                self.ekf.propagate_state_only(dt_sub, drag_enabled=self.cfg.asteroid.drag_enabled)
                if self.ir_terminal_active and self.optical_tracker.locked:
                    r_cam_cue = new_rm + max(float(np.linalg.norm(self.ekf.r_hat - new_rm)), 50.0) * self.optical_tracker.lam_hat
                else:
                    r_cam_cue = self.ekf.r_hat
                cam_st = self.seeker_cam.update(
                    dt_sub, new_rm, new_vm, True, new_rt, r_cam_cue,
                    self.ast_radius_m, p_ast_post, r_e,
                    self.cfg.state_source, self.track_mgr.track_state,
                    is_midcourse=self.in_midcourse and (not self.missed_pass),
                    body_axis=self.kv.body_axis if vcfg.enforce_tvc_slew or self.on_pad else None,
                    v_t_true=new_vt,
                    in_free_flight=(not self.on_pad),
                    t_now=t_next,
                )
                self.track_mgr.advance_time(t_next, dt_sub, cam_state=cam_st)
                if t_next >= self.next_ekf_t - 1e-12:
                    self.ekf.sync_covariance(drag_enabled=self.cfg.asteroid.drag_enabled)
                    self.sensor.sample_only(
                        new_rt, new_rm, t_now=t_next,
                        r_radar_station=self.r_radar_station,
                        kv_launched=True,
                        camera=cam_st,
                        require_ir_for_optical=self.cfg.seeker.use_passive_ir_measurement,
                        radar_suppressed=self.ir_terminal_active,
                    )
                    self.ekf_sample_idx += 1
                    self.next_ekf_t = self.ekf_sample_idx * self.cfg.ekf.ts
                    sig_p = self.ekf.sigma_pos_norm
                    if sig_p > 1e-9:
                        self.ekf_err_sigma_ratios.append(float(np.linalg.norm(self.ekf.r_hat - new_rt)) / sig_p)
                if t_next >= self.sensor.next_delivery_time() - 1e-12:
                    self.ekf.sync_covariance(drag_enabled=self.cfg.asteroid.drag_enabled)
                    pkts = self.sensor.deliver_due_packets(t_next)
                    for pkt in pkts:
                        self.ekf.update_packet(pkt, t_now=t_next, drag_enabled=self.cfg.asteroid.drag_enabled)
                        self.track_mgr.record_packet(pkt, t_next, cam_st)
                        self.packet_log.append((pkt.t_sample, pkt.t_deliver, t_next, pkt.sensor_id, pkt.has_passive_ir))
            else:
                cam_st = self.seeker_cam.update(
                    dt_sub, new_rm, new_vm, True, new_rt, new_rt,
                    self.ast_radius_m, p_ast_post, r_e,
                    self.cfg.state_source, self.track_mgr.track_state,
                    is_midcourse=self.in_midcourse and (not self.missed_pass),
                    body_axis=self.kv.body_axis if vcfg.enforce_tvc_slew or self.on_pad else None,
                    v_t_true=new_vt,
                    in_free_flight=(not self.on_pad),
                    t_now=t_next,
                )
                self.track_mgr.advance_time(t_next, dt_sub, cam_state=cam_st)

            self.r_t, self.v_t, self.r_m, self.v_m = new_rt, new_vt, new_rm, new_vm
            self.t = t_next

            if self.is_rendezvous:
                r_f_now = float(np.linalg.norm((new_rt - gcfg.rendezvous_standoff_m * lam0) - new_rm))
                v_rel_now = float(np.linalg.norm(new_vt - new_vm))
                if (
                    r_f_now <= gcfg.rendezvous_pos_tol_m
                    and v_rel_now <= gcfg.rendezvous_vel_tol_mps
                ):
                    self.rv_dwell_elapsed += dt_sub
                    if self.rv_dwell_elapsed >= gcfg.rendezvous_dwell_s:
                        self.finished = True
                        self.outcome = "RENDEZVOUS_ACHIEVED"
                        self.intercept_time_s = self.t
                        self.intercept_alt_km = (float(np.linalg.norm(new_rt)) - r_e) * 1e-3
                        self.miss_distance_m = r_f_now
                        self.snapshot = self._build_snapshot()
                        self._append_history(self.snapshot)
                        return self.snapshot
                else:
                    self.rv_dwell_elapsed = 0.0

        self.step_count += 1
        if self.t >= self.cfg.t_max - 1e-12:
            self.finished = True
            self.intercept_time_s = self.t
            self.intercept_alt_km = (float(np.linalg.norm(self.r_t)) - r_e) * 1e-3
            if self.is_rendezvous:
                self.outcome = "TIME_LIMIT"
                self.miss_distance_m = float(np.linalg.norm(
                    (self.r_t - gcfg.rendezvous_standoff_m * lam0) - self.r_m
                ))
            elif self.missed_pass:
                self.outcome = "MISSED_FLYBY"
                self.miss_distance_m = self.best_ca_m
            else:
                self.outcome = "TIME_LIMIT"
                self.miss_distance_m = float(np.linalg.norm(self.r_t - self.r_m))
            self.snapshot = self._build_snapshot()
            self._append_history(self.snapshot)
            return self.snapshot

        self.snapshot = self._build_snapshot()
        if dt_target >= physics.dt_coarse or (self.step_count % 10 == 0):
            self._append_history(self.snapshot)
        return self.snapshot

    def advance_sim_time(
        self,
        sim_dt_budget: float,
        max_steps: int = 400,
    ) -> TelemetrySnapshot:
        """Advance simulation using a frame-rate-independent fractional clock accumulator."""
        if self.finished or sim_dt_budget <= 0.0:
            return self.snapshot

        self._time_accumulator += sim_dt_budget
        steps = 0
        while not self.finished and steps < max_steps:
            next_dt = self._next_dt()
            if self.t + next_dt > self.cfg.t_max:
                next_dt = max(1e-9, self.cfg.t_max - self.t)
            if self._time_accumulator + 1e-12 < next_dt:
                break
            self.step_once()
            self._time_accumulator = max(0.0, self._time_accumulator - self.dt)
            steps += 1
        return self.snapshot

    def get_strided_slice(self, max_points: int = 1200) -> slice:
        """Return a zero-copy NumPy slice capping rendered points for 60 FPS."""
        n = self.n_hist
        if n <= max_points:
            return slice(0, n, 1)
        stride = max(1, n // max_points)
        return slice(0, n, stride)

    def to_simulation_result(self, label: str | None = None) -> SimulationResult:
        """Convert the currently displayed real-time run into a ``SimulationResult``."""
        n = self.n_hist
        s = self.snapshot
        c_rad = self._current_contact_radius
        clearance = max(0.0, s.closest_approach_m - (c_rad or 0.0))
        return SimulationResult(
            label=label if label is not None else _format_label(self.cfg),
            mode=self.cfg.mode,
            law=self.cfg.guidance.law,
            state_source=self.cfg.state_source,
            outcome=self.outcome if self.outcome is not None else "TIME_LIMIT",
            corridor_alt_km=self.cfg.corridor_alt_km,
            t=self.hist_t[:n].copy(),
            r_t=self.hist_rt[:n].copy(),
            v_t=self.hist_vt[:n].copy(),
            r_m=self.hist_rm[:n].copy(),
            v_m=self.hist_vm[:n].copy(),
            alt_t_km=self.hist_alt_t[:n].copy(),
            alt_m_km=self.hist_alt_m[:n].copy(),
            range_m=self.hist_range[:n].copy(),
            standoff_error_m=self.hist_standoff[:n].copy(),
            v_rel_norm=self.hist_v_rel[:n].copy(),
            los_rate_norm=self.hist_los_rate[:n].copy(),
            a_cmd_g=self.hist_a_cmd_g[:n].copy(),
            a_act_g=self.hist_a_act_g[:n].copy(),
            delta_v_cmd=self.hist_dv_cmd[:n].copy(),
            delta_v_act=self.hist_dv_act[:n].copy(),
            phase=self.hist_phase[:n].astype(np.float64),
            beta_hat=self.hist_beta_hat[:n].copy(),
            sigma_beta=self.hist_sigma_beta[:n].copy(),
            r_pip_last=self.r_pip_last.copy(),
            intercept_time_s=s.intercept_time_s if math.isfinite(s.intercept_time_s) else s.t,
            intercept_alt_km=s.intercept_alt_km if math.isfinite(s.intercept_alt_km) else s.alt_t_km,
            miss_distance_m=s.miss_distance_m if math.isfinite(s.miss_distance_m) else s.true_range_m,
            true_final_range_m=s.true_range_m,
            closest_approach_m=s.closest_approach_m,
            closest_approach_time_s=s.closest_approach_time_s,
            surface_clearance_m=clearance,
            closing_speed_mps=s.closing_speed_mps,
            final_rel_speed_mps=s.rel_speed_mps,
            total_dv_cmd_mps=s.delta_v_cmd,
            total_dv_act_mps=s.delta_v_act,
            total_impulse_Ns=s.total_impulse_Ns,
            handover_time_s=s.handover_time_s,
            handover_reason=s.handover_reason,
            min_dt_s=self.min_dt_used,
            wall_time_s=0.0,
            contact_radius_m=c_rad,
            propellant_remaining_kg=s.propellant_remaining_kg,
            propellant_consumed_kg=self.kv.propellant_consumed_kg,
            burn_time_s=s.burn_time_s,
            engine_burnout=s.engine_burnout,
            burnout_reason=s.burnout_reason,
            kv_max_q_dyn_pa=s.kv_max_q_dyn_pa,
            kv_max_aoa_deg=s.kv_max_aoa_deg,
            kv_max_q_alpha_kpa_deg=s.kv_max_q_alpha_kpa_deg,
            kv_t_max_q_s=self.kv.t_max_q_dyn_s,
            kv_max_mach=self.kv.max_mach,
            active_models=self.cfg.active_models_summary(),
            budget_mode_label=self.cfg.vehicle.budget_mode_label,
            strength_exceeded=self.strength_exceeded,
            strength_exceeded_time_s=self.strength_exceeded_time_s,
            max_ast_q_dyn_pa=self.max_ast_q_dyn_pa,
            infeasible_cmd_count=self.kv.infeasible_cmd_count,
            max_nozzle_slew_rate_deg_s=self.kv.max_observed_slew_rate_deg_s,
            track_state_final=self.track_mgr.track_state,
            last_obs_source=self.track_mgr.last_obs_source,
            last_obs_age_s=self.track_mgr.last_obs_age_s,
            valid_obs_count=self.track_mgr.valid_obs_count,
            passive_ir_obs_count=self.track_mgr.passive_ir_obs_count,
            obs_counts_by_source=dict(self.track_mgr.obs_counts_by_source),
            obs_ages_s=list(self.track_mgr.obs_ages_s),
            max_coast_duration_s=self.track_mgr.max_coast_duration_s,
            unverified_lock_duration_s=self.track_mgr.unverified_lock_duration_s,
            track_events=list(self.track_mgr.events),
            guidance_update_times=list(self.guidance_update_times),
            packet_log=list(self.packet_log),
            ekf_err_sigma_ratios=list(self.ekf_err_sigma_ratios),
            asteroid_r0_eci=self.r_t0_rec.copy(),
            asteroid_v0_eci=self.v_t0_rec.copy(),
            asteroid_beta_source=self.cfg.asteroid.beta_source_label,
            asteroid_beta_init=self.beta_t_true_init,
            asteroid_cd_effective=self.cfg.asteroid.effective_cd,
            asteroid_mass_final_kg=self.ast_mass_kg,
            single_body_post_strength=self.strength_exceeded,
            liftoff_time_s=self.liftoff_time_s,
            initial_rail_speed_mps=self.initial_rail_speed_mps,
            ekf_time_final_s=self.ekf.t if (self.use_ekf and self.ekf is not None) else self.t,
            camera_time_final_s=self.seeker_cam.last_state.t_cam,
            ir_track_active_final=self.track_mgr.ir_track_active,
            ir_track_state_final=self.track_mgr.ir_track_state,
            last_ir_age_s=self.track_mgr.last_ir_age_s,
            clamped_ir_frame_count=self.seeker_cam.clamped_frame_count,
            ir_terminal_active=self.ir_terminal_active,
            ir_handover_time_s=self.ir_handover_time_s,
            optical_tracker_updates=self.optical_tracker.update_count,
        )
