"""Zarchan-style 7-state Extended Kalman Filter (EKF) with Timestamped Delayed
Measurement Retrodiction and Anisotropic Radar/Optical Sensor.

Key improvements from GERCEKCILIK_INCELEMESI2.md:
  - Every measurement carries ``MeasurementPacket(t_sample, t_deliver, z_pos, R, sensor_id)``
  - New-scan random dropout never blocks delivery of already-queued delayed packets
  - ``BallisticEKF`` keeps a rolling state/covariance history buffer and performs
    exact retrodiction (restore at ``t_sample`` -> update -> re-propagate to ``t_now``)
    so 100 ms measurement latency produces ~30 m accuracy instead of ~1.2 km lag error
  - Analytical Jacobian ``F_vr`` includes exact position derivatives of rotating
    Earth air velocity and jet-stream wind, and skips drag terms when ``drag_enabled=False``
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray
from scipy.special import erfcx

from config import EKFConfig, OMEGA_EARTH, PhysicsConfig, SeekerCameraConfig, SimConfig
from infrared import IRSignal, detector_signal, disk_visibility, dome_equilibrium_k
from physics import (
    air_velocity_jacobian_r,
    air_velocity_scalars,
    atmosphere_density_and_scale_height,
    compute_body_nose_axis,
    is_earth_occluded,
    rk4_step_body_scalars,
)

FloatArray = NDArray[np.float64]


@dataclass
class MeasurementPacket:
    """Timestamped ECI position or two-axis bearing with sample-time observer position."""

    t_sample: float
    t_deliver: float
    z_pos: FloatArray | None
    R_mat: FloatArray
    sensor_id: str
    seq_id: int = 0
    t_processed: float = float("nan")
    platform: str = "ground_station"
    range_source: str = "radar_range"
    has_passive_ir: bool = False
    bearing_unit: FloatArray | None = None
    bearing_sigma_rad: float = 0.0
    valid: bool = True
    observer_pos: FloatArray | None = None
    pixel_xy: tuple[float, float] | None = None
    gimbal_angles_deg: tuple[float, float] | None = None


@dataclass
class TrackEvent:
    """Timestamped record of a track-state transition with explicit reason."""

    t: float
    old_state: str
    new_state: str
    reason: str
    source: str
    obs_age_s: float


@dataclass
class SeekerCameraState:
    """Engine-owned, simulation-clock-driven EO/IR seeker geometry & radiometry."""

    t_cam: float = 0.0
    camera_mode: str = "OFF"
    visibility: str = "OFF"
    body_nose_axis: FloatArray = None  # type: ignore[assignment]
    body_right: FloatArray | None = None
    body_up: FloatArray | None = None
    camera_axis: FloatArray = None     # type: ignore[assignment]
    cam_right: FloatArray = None       # type: ignore[assignment]
    cam_up: FloatArray = None          # type: ignore[assignment]
    fov_deg: float = math.degrees(155.0e-6 * 512)  # Single fixed horizontal FOV [deg] (~4.547 deg)
    fov_v_deg: float = math.degrees(2.0 * math.atan(math.tan(0.5 * 155.0e-6 * 512) * 480.0 / 512.0))
    fov_tag: str = "FOV"
    ifov_rad: float = 155.0e-6                     # Fixed instantaneous FOV [rad/px] (155 urad)
    detector_width_px: int = 512
    detector_height_px: int = 480
    off_bore_deg: float = 0.0
    camera_gimbal_deg: float = 0.0   # Combined angular separation from the nose
    gimbal_pitch_deg: float = 0.0
    gimbal_yaw_deg: float = 0.0
    gimbal_pitch_rate_deg_s: float = 0.0
    gimbal_yaw_rate_deg_s: float = 0.0
    gimbal_cue_error_deg: float = float("nan")  # Mechanical tracking error against the active cue
    gimbal_pitch_limited: bool = False
    gimbal_yaw_limited: bool = False
    gimbal_slewing: bool = False
    target_off_optical_deg: float = 0.0
    target_in_front: bool = False
    target_ndc_x: float = float("nan")
    target_ndc_y: float = float("nan")
    target_px_x: float = float("nan")
    target_px_y: float = float("nan")
    est_in_front: bool = False
    est_ndc_x: float = float("nan")
    est_ndc_y: float = float("nan")
    earth_occluded: bool = False
    target_in_fov: bool = False
    radiometry_valid: bool = False
    radiative_power_w: float = 0.0
    est_temp_k: float = 285.0
    temp_clamped: bool = False
    rel_brightness_db: float = -60.0
    signal_vis_alpha: float = 0.0
    ir_detected: bool = False
    geom_ang_radius_rad: float = 0.0
    detector_diam_px: float = 0.0
    psf_sigma_det_px: float = 0.0
    spot_diam_det_px: float = 0.0
    resolved_body: bool = False
    fills_aperture: bool = False
    disk_contained: bool = False
    signal: IRSignal | None = None
    wake_vector_m: FloatArray | None = None
    wake_fraction: float = 0.0


def evaluate_panel_badge(
    ekf_enabled: bool,
    track_state: str,
    last_obs_source: str,
    ir_track_active: bool,
) -> tuple[str, bool]:
    """Return ``(badge_label, displays_active_ir_lock)`` shared by HUD and mismatch auditor.

    Active IR badge ``OPTİK/IR İZ`` is ONLY shown when passive IR is currently
    verified and fresh (``ir_track_active == True``), never merely because a
    cumulative IR count from earlier in the flight is nonzero.
    """
    if not ekf_enabled:
        return "IDEAL/TANILAMA", False
    if track_state == "NO_OBSERVATION":
        return "ÖLÇÜM YOK", False
    if track_state == "CANDIDATE":
        return "ADAY İZ", False
    if track_state == "COASTING_PREDICTION":
        return "YALNIZ TAHMİN", False
    if track_state == "TRACK_LOST":
        return "İZ KAYBI", False
    # CONFIRMED_TRACK
    if ir_track_active and last_obs_source == "optical_lidar_seeker":
        return "LİDAR + IR", True
    if ir_track_active and last_obs_source == "radar_ir":
        return "RADAR + IR", True
    if ir_track_active and last_obs_source == "passive_ir_seeker":
        return "OPTİK/IR İZ", True
    if last_obs_source == "optical_lidar_seeker":
        return "OPTİK/LİDAR İZ", False
    if last_obs_source in ("ground_radar", "radar_ir"):
        return "RADAR İZ", False
    return "DOĞRULANMIŞ İZ", False


def _joint_motion(
    angle: float, rate: float, goal: float, dt: float, speed: float, accel: float,
    goal_rate: float = 0.0,
) -> tuple[float, float]:
    """Sample a trapezoidal or triangular move in the cue's moving frame.

    Goal is the requested position at the end of the interval. Integrate
    each segment analytically, including braking through zero on reversals.
    Angles are in degrees and time is in seconds. Zero goal rate means a
    standard position command ending at rest.
    """
    if dt <= 0.0 or (rate == goal_rate == 0.0 and angle == goal):
        return angle, rate
    if speed <= 0.0 or accel <= 0.0:
        return angle, 0.0
    distance = goal - goal_rate * dt - angle
    rate -= goal_rate
    brake_distance = rate * abs(rate) / (2.0 * accel)
    sign = 1.0 if distance >= brake_distance else -1.0
    v = sign * rate
    speed -= sign * goal_rate
    # d = (peak² - v²)/(2a) + peak * cruise_time + peak²/(2a)
    peak_sq = max(0.0, sign * distance * accel + 0.5 * v * v)
    peak = min(speed, math.sqrt(peak_sq))
    t_ramp = max(0.0, (peak - v) / accel)
    t_cruise = max(0.0, peak_sq - speed * speed) / (accel * speed)
    if dt < t_ramp:
        return angle + (goal_rate + sign * (v + 0.5 * accel * dt)) * dt, goal_rate + sign * (v + accel * dt)
    remaining = t_ramp + t_cruise + peak / accel - dt
    if remaining <= 0.0:
        return goal, goal_rate
    if dt < t_ramp + t_cruise:
        return goal - sign * peak * (remaining - 0.5 * peak / accel), goal_rate + sign * peak
    return goal - sign * 0.5 * accel * remaining**2, goal_rate + sign * accel * remaining


class TwoAxisGimbal:
    """Body-mounted yaw stage carrying the pitch stage and detector."""

    def __init__(self, cfg: SeekerCameraConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self.pitch_deg = self.yaw_deg = 0.0
        self.pitch_rate_deg_s = self.yaw_rate_deg_s = 0.0
        self.pitch_limited = self.yaw_limited = self.slewing = False
        self._nose: FloatArray | None = None
        self._right: FloatArray | None = None
        self.body_right: FloatArray = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.body_up: FloatArray = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        self._initial = True
        self._previous_goal: tuple[float, float] | None = None

    def _body_frame(
        self, nose: FloatArray, position: FloatArray, pad_rotation: float | None,
    ) -> tuple[FloatArray, FloatArray]:
        """The 3-DOF vehicle has no roll state. Carry the mount through each
        nose rotation without rolling it or flipping axes near vertical.
        """
        if pad_rotation is not None or self._right is None or self._nose is None:
            up = position / max(float(np.linalg.norm(position)), 1.0)
            if abs(float(nose @ up)) > 0.99999:
                # While clamped to the rail, the mount rotates with the pad.
                theta = pad_rotation or 0.0
                up = np.array([math.cos(theta), math.sin(theta), 0.0])
                if abs(float(up @ nose)) > 0.9:
                    up = np.array([-math.sin(theta), math.cos(theta), 0.0])
            right = np.cross(nose, up)
        else:
            # Parallel transport the old right axis on the shortest nose arc.
            denom = 1.0 + float(self._nose @ nose)
            right = self._right
            if denom > 1e-10:
                right = right - (float(right @ nose) / denom) * (self._nose + nose)
            right = right - float(right @ nose) * nose
        self._nose = nose.copy()
        self._right = right / np.linalg.norm(right)
        return self._right, np.cross(self._right, nose)

    def update(
        self, dt: float, nose: FloatArray, position: FloatArray, cue: FloatArray | None,
        *, pad_rotation: float | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return detector right, up and forward vectors after both joint motions."""
        right, up = self._body_frame(nose, position, pad_rotation)
        self.body_right = right.copy()
        self.body_up = up.copy()
        p_stop = max(0.0, self.cfg.gimbal_pitch_limit_deg)
        y_stop = max(0.0, self.cfg.gimbal_yaw_limit_deg)
        if cue is None:
            pitch = yaw = 0.0  # Park using the same motor limits as tracking.
        else:
            x, y, z = float(cue @ right), float(cue @ up), float(cue @ nose)
            yaw = math.degrees(math.atan2(x, z)) if math.hypot(x, z) > 1e-12 else self.yaw_deg
            if abs(x) < 1e-12 and z < -1e-12:
                yaw = math.copysign(y_stop, self.yaw_deg)  # tied rearward solutions
            yaw = max(-y_stop, min(y_stop, yaw))
            # Maximize cue · boresight = along*cos(pitch) + y*sin(pitch).
            # After the yaw stop, along is smaller than hypot(x,z).
            a = math.radians(yaw)
            along = z * math.cos(a) + x * math.sin(a)
            pitch = math.degrees(math.atan2(y, along))
            if abs(y) < 1e-12 and along < 0.0:
                pitch = math.copysign(p_stop, self.pitch_deg)
            pitch = max(-p_stop, min(p_stop, pitch))

        if self._initial and self.cfg.pre_slewed_at_init and cue is not None:
            self.pitch_deg, self.yaw_deg = pitch, yaw
        self._initial = False

        speed, accel = self.cfg.gimbal_slew_rate_deg_s, self.cfg.gimbal_accel_deg_s2

        def cue_rate(index: int, goal: float, angle: float, stop: float) -> float:
            # Interpolate successive reachable commands so steady tracking
            # doesn't force the motor to stop at every camera sample. Reserve
            # enough travel for the full step plus braking before either stop.
            if self._previous_goal is None or cue is None or dt <= 0 or accel <= 0:
                return 0.0
            if abs(angle) + speed * dt + speed**2 / (2 * accel) >= stop:
                return 0.0
            demand = (goal - self._previous_goal[index]) / dt
            return demand if abs(demand) < speed else 0.0

        self.pitch_deg, self.pitch_rate_deg_s = _joint_motion(
            self.pitch_deg, self.pitch_rate_deg_s, pitch, dt, speed, accel,
            cue_rate(0, pitch, self.pitch_deg, p_stop),
        )
        self.yaw_deg, self.yaw_rate_deg_s = _joint_motion(
            self.yaw_deg, self.yaw_rate_deg_s, yaw, dt, speed, accel,
            cue_rate(1, yaw, self.yaw_deg, y_stop),
        )
        self._previous_goal = (pitch, yaw) if cue is not None else None
        self.pitch_limited = abs(self.pitch_deg) >= p_stop - 1e-9
        self.yaw_limited = abs(self.yaw_deg) >= y_stop - 1e-9
        self.slewing = (
            abs(pitch - self.pitch_deg) > 1e-9 or abs(yaw - self.yaw_deg) > 1e-9
            or abs(self.pitch_rate_deg_s) > 1e-8 or abs(self.yaw_rate_deg_s) > 1e-8
        )

        p, a = math.radians(self.pitch_deg), math.radians(self.yaw_deg)
        yawed = math.cos(a) * nose + math.sin(a) * right
        cam_right = math.cos(a) * right - math.sin(a) * nose
        cam_up = math.cos(p) * up - math.sin(p) * yawed
        cam_forward = math.cos(p) * yawed + math.sin(p) * up
        return cam_right, cam_up, cam_forward


def _project_unit_to_rect_ndc(
    u_vec: FloatArray,
    s_right: FloatArray,
    s_up: FloatArray,
    s_fwd: FloatArray,
    tan_hx: float,
    tan_hy: float,
) -> tuple[bool, float, float]:
    """Project unit direction onto rectangular detector NDC ``[-1, +1] x [-1, +1]``."""
    depth = float(np.dot(u_vec, s_fwd))
    if depth <= 1e-6:
        return False, float("nan"), float("nan")
    ndc_x = (float(np.dot(u_vec, s_right)) / depth) / max(tan_hx, 1e-9)
    ndc_y = (float(np.dot(u_vec, s_up)) / depth) / max(tan_hy, 1e-9)
    return True, ndc_x, ndc_y


def reconstruct_los_from_gimbal_and_pixel(
    body_right: FloatArray,
    body_up: FloatArray,
    body_nose: FloatArray,
    gimbal_pitch_deg: float,
    gimbal_yaw_deg: float,
    px_x: float,
    px_y: float,
    det_w: int,
    det_h: int,
    fov_rad: float,
) -> FloatArray:
    """Reconstruct ECI line-of-sight strictly from ideal gimbal angles + FPA pixel coordinates.

    Matches ``TwoAxisGimbal`` forward kinematics and ``focal_plane._grid`` pixel-center
    projection to machine precision so guidance and bearing updates depend directly on
    the gimbal pitch/yaw angles and discrete detector pixel coordinates.
    """
    p = math.radians(gimbal_pitch_deg)
    a = math.radians(gimbal_yaw_deg)
    cp, sp = math.cos(p), math.sin(p)
    ca, sa = math.cos(a), math.sin(a)
    yawed = ca * body_nose + sa * body_right
    cam_right = ca * body_right - sa * body_nose
    cam_up = cp * body_up - sp * yawed
    cam_fwd = cp * yawed + sp * body_up
    focal_px = det_w / (2.0 * math.tan(0.5 * max(fov_rad, 1e-4)))
    xc = (px_x - 0.5 * (det_w - 1)) / focal_px
    yc = (0.5 * (det_h - 1) - px_y) / focal_px
    vec = cam_fwd + xc * cam_right + yc * cam_up
    nrm = float(np.linalg.norm(vec))
    return vec / max(nrm, 1e-12)


class OpticalLosTracker:
    """100 Hz gimbal-angle + FPA pixel-centroid optical LOS & LOS-rate tracker.

    Activated in terminal IR-only homing (below ``radar_cutoff_range_m``) so
    guidance is driven strictly by the ideal gimbal angles and where the
    asteroid appears on the 512x480 FPA pixel grid.
    """

    def __init__(self, seed: int = 42, omega_n_rad_s: float = 20.0, zeta: float = 0.75) -> None:
        self.seed = seed
        self.omega_n = omega_n_rad_s
        self.zeta = zeta
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed + 271828)
        self.active: bool = False
        self.locked: bool = False
        self.lam_hat: FloatArray = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.lam_dot_hat: FloatArray = np.zeros(3, dtype=np.float64)
        self.last_pixel_xy: tuple[float, float] = (float("nan"), float("nan"))
        self.last_gimbal_deg: tuple[float, float] = (0.0, 0.0)
        self.coast_time_s: float = 0.0
        self.update_count: int = 0

    def activate(self, lam_init: FloatArray, lam_dot_init: FloatArray) -> None:
        """Bumplessly initialize optical tracker from the last fused LOS state at handover."""
        nrm = float(np.linalg.norm(lam_init))
        self.lam_hat = (lam_init / max(nrm, 1e-12)).copy()
        ld = np.asarray(lam_dot_init, dtype=np.float64)
        self.lam_dot_hat = ld - float(ld @ self.lam_hat) * self.lam_hat
        self.active = True
        self.locked = False
        self.coast_time_s = 0.0

    def step(
        self,
        dt: float,
        cam: SeekerCameraState,
        b_sig_floor_rad: float = 2.5e-5,
    ) -> tuple[FloatArray, FloatArray]:
        """Advance optical LOS & LOS-rate estimate using ONLY gimbal angles + FPA pixels."""
        if dt <= 0.0:
            return self.lam_hat, self.lam_dot_hat

        # Predict step along current optical rotation rate
        lam_pred = self.lam_hat + self.lam_dot_hat * dt
        lam_pred /= max(float(np.linalg.norm(lam_pred)), 1e-12)
        ld_pred = self.lam_dot_hat - float(self.lam_dot_hat @ lam_pred) * lam_pred

        has_pixel = (
            cam.ir_detected
            and cam.target_in_fov
            and (not cam.fills_aperture)
            and cam.body_right is not None
            and cam.body_up is not None
            and math.isfinite(cam.target_px_x)
            and math.isfinite(cam.target_px_y)
        )
        if has_pixel:
            b_sig = b_sig_floor_rad
            if cam.signal is not None:
                b_sig = max(b_sig, cam.signal.bearing_sigma_rad)
            sigma_px = b_sig / max(cam.ifov_rad, 1e-9)
            err_px = self.rng.normal(0.0, sigma_px, size=2)
            px_x = float(max(0.0, min(cam.detector_width_px - 1.0, cam.target_px_x + err_px[0])))
            px_y = float(max(0.0, min(cam.detector_height_px - 1.0, cam.target_px_y + err_px[1])))
            u_meas = reconstruct_los_from_gimbal_and_pixel(
                cam.body_right, cam.body_up, cam.body_nose_axis,
                cam.gimbal_pitch_deg, cam.gimbal_yaw_deg,
                px_x, px_y,
                cam.detector_width_px, cam.detector_height_px,
                math.radians(cam.fov_deg),
            )
            # Tangent residual on the unit sphere
            res = u_meas - float(u_meas @ lam_pred) * lam_pred
            alpha = min(0.65, 2.0 * self.zeta * self.omega_n * dt)
            beta_gain = (self.omega_n * self.omega_n) * dt
            lam_new = lam_pred + alpha * res
            lam_new /= max(float(np.linalg.norm(lam_new)), 1e-12)
            ld_new = ld_pred + beta_gain * res
            ld_new -= float(ld_new @ lam_new) * lam_new
            self.lam_hat = lam_new
            self.lam_dot_hat = ld_new
            self.last_pixel_xy = (px_x, px_y)
            self.last_gimbal_deg = (cam.gimbal_pitch_deg, cam.gimbal_yaw_deg)
            self.coast_time_s = 0.0
            self.locked = True
            self.update_count += 1
        elif cam.fills_aperture and cam.ir_detected:
            # Final blind-range milliseconds where asteroid fills the entire FPA: hold trajectory
            self.lam_hat = lam_pred
            self.lam_dot_hat = ld_pred
            self.locked = True
        else:
            # Target lost from FPA pixels (e.g. gimbal hit stop / lag / dome saturation): coast & decay
            self.lam_hat = lam_pred
            self.lam_dot_hat = ld_pred * math.exp(-dt / 0.25)
            self.coast_time_s += dt
            self.locked = False

        return self.lam_hat, self.lam_dot_hat


class SeekerCameraModel:
    """Persistent simulation-clock EO/IR seeker camera with rectangular FPA & gray-body model."""

    def __init__(self, cfg: SeekerCameraConfig, physics: PhysicsConfig | None = None) -> None:
        self.cfg = cfg
        self.physics = physics or PhysicsConfig()
        self.dome_temp_k = cfg.temp_ambient_k
        self.gimbal = TwoAxisGimbal(cfg)
        self.camera_axis: FloatArray | None = None
        self.clamped_frame_count: int = 0
        self.last_state: SeekerCameraState = SeekerCameraState(
            body_nose_axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            camera_axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            cam_right=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            cam_up=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            fov_deg=cfg.effective_fov_deg,
            fov_v_deg=cfg.effective_fov_v_deg,
            fov_tag="FOV",
            ifov_rad=cfg.effective_ifov_rad,
            detector_width_px=cfg.detector_width_px,
            detector_height_px=cfg.detector_height_px,
        )

    def reset(self, body_nose_init: FloatArray | None = None) -> None:
        self.clamped_frame_count = 0
        self.dome_temp_k = self.cfg.temp_ambient_k
        self.gimbal.reset()
        if body_nose_init is not None:
            nrm = max(float(np.linalg.norm(body_nose_init)), 1e-12)
            self.camera_axis = (body_nose_init / nrm).copy()
        else:
            self.camera_axis = None

    def update(
        self,
        dt: float,
        r_m: FloatArray,
        v_m: FloatArray,
        kv_launched: bool,
        r_t_true: FloatArray,
        r_t_guide: FloatArray,
        ast_radius_m: float,
        applied_energy_dep_watts: float,
        r_earth: float,
        state_source: str,
        track_state: str,
        is_midcourse: bool = True,
        in_free_flight: bool | None = None,
        t_now: float = 0.0,
        body_axis: FloatArray | None = None,
        v_t_true: FloatArray | None = None,
    ) -> SeekerCameraState:
        """Advance persistent camera pointing and compute rectangular-FOV visibility & radiometry."""
        c = self.cfg
        equilibrium = dome_equilibrium_k(c, self.physics, r_m, v_m)
        if c.dome_time_constant_s <= 0:
            self.dome_temp_k = equilibrium
        elif dt > 0:
            self.dome_temp_k += (equilibrium - self.dome_temp_k) * -math.expm1(-dt / c.dome_time_constant_s)
        free_flight = kv_launched if in_free_flight is None else in_free_flight
        body_nose = (
            body_axis.copy() if body_axis is not None
            else compute_body_nose_axis(r_m, v_m, kv_launched=free_flight, speed_threshold_mps=1.0)
        )
        if body_axis is not None:
            norm = float(np.linalg.norm(body_nose))
            if norm < 1e-12 or not math.isfinite(norm):
                raise ValueError("The hunter nose must be a finite, nonzero vector")
            body_nose = body_nose / norm
        dr_true = r_t_true - r_m
        rng_true = max(float(np.linalg.norm(dr_true)), 1e-3)
        los_true = dr_true / rng_true

        dr_est = r_t_guide - r_m
        rng_est = max(float(np.linalg.norm(dr_est)), 1e-3)
        los_est = dr_est / rng_est

        cos_ob = max(-1.0, min(1.0, float(np.dot(body_nose, los_true))))
        off_bore_deg = math.degrees(math.acos(cos_ob))

        # Gray-body radiative equilibrium: eps * sigma * A * (T^4 - T_amb^4) == P_rad
        r_ast = max(ast_radius_m, 0.05)
        area_sheath = max(1.0, 4.0 * math.pi * r_ast * r_ast)
        sigma_sb = 5.670374419e-8
        p_rad = c.radiative_power_frac * max(applied_energy_dep_watts, 0.0)
        t_amb4 = c.temp_ambient_k ** 4
        t_raw = (t_amb4 + p_rad / max(sigma_sb * c.emissivity * area_sheath, 1e-12)) ** 0.25
        temp_clamped = t_raw > c.temp_clamp_k
        est_temp_k = min(c.temp_clamp_k, max(c.temp_ambient_k, t_raw))

        geom_ang_radius_rad = math.atan2(r_ast, rng_true)
        occluded = is_earth_occluded(r_m, r_t_true, r_earth)
        det_w = max(int(c.detector_width_px), 8)
        det_h = max(int(c.detector_height_px), 8)
        diagnostic = state_source == "ideal_state"
        shrouded = not diagnostic and not kv_launched and not c.allow_on_pad
        # Only the diagnostic mode may point at truth. The real camera follows
        # the estimated line of sight even during an optical outage.
        cue = (los_true if diagnostic else los_est) if c.enabled and not shrouded else None
        pad_rotation = None if free_flight else (OMEGA_EARTH * t_now if self.physics.earth_rotation_enabled else 0.0)
        s_r, s_u, self.camera_axis = self.gimbal.update(
            dt, body_nose, r_m, cue, pad_rotation=pad_rotation,
        )
        # Compute residuals in detector coordinates. atan2 retains precision
        # near perfect alignment and correctly distinguishes rearward cues.
        def optical_error(direction: FloatArray) -> float:
            return math.degrees(math.atan2(
                math.hypot(float(s_r @ direction), float(s_u @ direction)),
                float(self.camera_axis @ direction),
            ))

        joint_state = dict(
            camera_gimbal_deg=optical_error(body_nose),
            gimbal_pitch_deg=self.gimbal.pitch_deg,
            gimbal_yaw_deg=self.gimbal.yaw_deg,
            gimbal_pitch_rate_deg_s=self.gimbal.pitch_rate_deg_s,
            gimbal_yaw_rate_deg_s=self.gimbal.yaw_rate_deg_s,
            gimbal_cue_error_deg=optical_error(cue) if cue is not None else math.nan,
            gimbal_pitch_limited=self.gimbal.pitch_limited,
            gimbal_yaw_limited=self.gimbal.yaw_limited,
            gimbal_slewing=self.gimbal.slewing,
        )
        if not c.enabled or shrouded:
            self.last_state = SeekerCameraState(
                t_cam=t_now, camera_mode="STBY_SHROUDED" if c.enabled else "OFF",
                body_nose_axis=body_nose,
                body_right=self.gimbal.body_right.copy(),
                body_up=self.gimbal.body_up.copy(),
                camera_axis=self.camera_axis.copy(),
                cam_right=s_r, cam_up=s_u,
                fov_deg=c.effective_fov_deg,
                fov_v_deg=c.effective_fov_v_deg,
                fov_tag="FOV",
                ifov_rad=c.effective_ifov_rad,
                detector_width_px=det_w, detector_height_px=det_h,
                off_bore_deg=off_bore_deg, target_off_optical_deg=optical_error(los_true),
                **joint_state,
                earth_occluded=occluded, radiative_power_w=p_rad, est_temp_k=est_temp_k,
                temp_clamped=temp_clamped, geom_ang_radius_rad=geom_ang_radius_rad,
            )
            return self.last_state

        # Single fixed staring optical FOV (fixed IFOV, no multi-step zoom switching)
        fov_deg = c.effective_fov_deg
        fov_tag = "FOV"
        fov_rad = c.effective_fov_rad
        tx = math.tan(0.5 * fov_rad)
        ty = tx * det_h / det_w
        fov_v_deg = math.degrees(2 * math.atan(ty))
        axis_unit = self.camera_axis
        t_front, t_nx, t_ny = _project_unit_to_rect_ndc(los_true, s_r, s_u, axis_unit, tx, ty)
        e_front, e_nx, e_ny = _project_unit_to_rect_ndc(los_est, s_r, s_u, axis_unit, tx, ty)
        overlaps, fills, contained = disk_visibility(
            float(los_true @ s_r), float(los_true @ s_u), float(los_true @ axis_unit),
            tx, ty, geom_ang_radius_rad,
        )
        in_fov = not occluded and overlaps
        ifov = c.effective_ifov_rad
        psf_det_px = c.psf_sigma_rad / ifov
        det_diam = 2 * geom_ang_radius_rad / ifov
        spot_diam = math.hypot(det_diam, 2 * psf_det_px)
        signal = detector_signal(
            c, self.physics, r_m, v_m, dr_true, rng_true, r_earth, est_temp_k,
            geom_ang_radius_rad, ifov, self.dome_temp_k,
        )
        # A tapered, optically thin wake has a centroid one third of its
        # length aft. Use the same projected trail for the image and bearing.
        wake_vector = None
        wake_fraction = 0.0
        if v_t_true is not None and p_rad > 0 and c.wake_length_radii > 0 and c.wake_flux_fraction > 0:
            phys = self.physics
            h_t = float(np.linalg.norm(r_t_true)) - r_earth
            air = air_velocity_scalars(
                *r_t_true, h_t, phys.earth_rotation_enabled, phys.wind_enabled, phys.wind_peak_mps,
            )
            relative = v_t_true - air
            speed = float(np.linalg.norm(relative))
            if speed > 1.0:
                wake_vector = relative * (-c.wake_length_radii * r_ast / speed)
                wake_fraction = min(1.0, c.wake_flux_fraction) * min(1.0, (est_temp_k - c.temp_ambient_k) / 1500.0)

        # Project radiant centroid (body + thermal wake) onto discrete FPA pixel grid [0..W-1, 0..H-1]
        rad_rel = dr_true if wake_vector is None else (dr_true + wake_vector * (wake_fraction / 3.0))
        rad_dist = max(float(np.linalg.norm(rad_rel)), 1e-9)
        u_rad = rad_rel / rad_dist
        rad_depth = float(np.dot(u_rad, axis_unit))
        if rad_depth > 1e-6:
            focal_px = det_w / (2.0 * max(tx, 1e-9))
            target_px_x = 0.5 * (det_w - 1) + focal_px * (float(np.dot(u_rad, s_r)) / rad_depth)
            target_px_y = 0.5 * (det_h - 1) - focal_px * (float(np.dot(u_rad, s_u)) / rad_depth)
        else:
            target_px_x = float("nan")
            target_px_y = float("nan")

        b_db = 10 * math.log10(max(signal.snr, 1e-6))
        vis_alpha = min(1.0, max(0.0, (b_db + 6) / (10 * math.log10(signal.full_scale + 1) + 6)))
        vis = "EARTH_OCCLUDED" if occluded else ("IN_FOV" if in_fov else "OUT_OF_FOV")
        ir_detected = not diagnostic and in_fov and not signal.background_saturated and b_db >= c.ir_detect_snr_db
        if in_fov and temp_clamped:
            self.clamped_frame_count += 1

        if diagnostic:
            cam_mode = "DIAGNOSTIC_TRUTH"
        elif track_state in ("NO_OBSERVATION", "TRACK_LOST"):
            cam_mode = "SEARCH"
        elif ir_detected and track_state == "CONFIRMED_TRACK":
            cam_mode = "OPTICAL_IR_TRACK"
        else:
            cam_mode = "CUED_EKF"

        self.last_state = SeekerCameraState(
            t_cam=t_now,
            camera_mode=cam_mode,
            visibility=vis,
            body_nose_axis=body_nose,
            body_right=self.gimbal.body_right.copy(),
            body_up=self.gimbal.body_up.copy(),
            camera_axis=self.camera_axis.copy(),
            cam_right=s_r,
            cam_up=s_u,
            fov_deg=fov_deg,
            fov_v_deg=fov_v_deg,
            fov_tag=fov_tag,
            ifov_rad=ifov,
            detector_width_px=det_w,
            detector_height_px=det_h,
            off_bore_deg=off_bore_deg,
            **joint_state,
            target_off_optical_deg=optical_error(los_true),
            target_in_front=t_front,
            target_ndc_x=t_nx,
            target_ndc_y=t_ny,
            target_px_x=target_px_x,
            target_px_y=target_px_y,
            est_in_front=e_front,
            est_ndc_x=e_nx,
            est_ndc_y=e_ny,
            earth_occluded=occluded,
            target_in_fov=in_fov,
            radiometry_valid=in_fov and not signal.background_saturated,
            wake_vector_m=wake_vector,
            wake_fraction=wake_fraction,
            radiative_power_w=p_rad,
            est_temp_k=est_temp_k,
            temp_clamped=temp_clamped,
            rel_brightness_db=b_db,
            signal_vis_alpha=vis_alpha,
            ir_detected=ir_detected,
            geom_ang_radius_rad=geom_ang_radius_rad,
            detector_diam_px=det_diam,
            psf_sigma_det_px=psf_det_px,
            spot_diam_det_px=spot_diam,
            resolved_body=det_diam >= 2.0,
            fills_aperture=in_fov and fills,
            disk_contained=in_fov and contained,
            signal=signal,
        )
        return self.last_state


class TrackStateManager:
    """Engine-owned sensor observation, IR freshness, and mismatch lifecycle tracker."""

    def __init__(
        self,
        state_source: str,
        ekf_cfg: EKFConfig,
        ir_stale_timeout_s: float = 0.25,
    ) -> None:
        self.state_source = state_source
        self.ekf_cfg = ekf_cfg
        self.ir_stale_timeout_s = ir_stale_timeout_s
        self.reset(state_source, ekf_cfg, ir_stale_timeout_s)

    def reset(
        self,
        state_source: str | None = None,
        ekf_cfg: EKFConfig | None = None,
        ir_stale_timeout_s: float | None = None,
    ) -> None:
        if state_source is not None:
            self.state_source = state_source
        if ekf_cfg is not None:
            self.ekf_cfg = ekf_cfg
        if ir_stale_timeout_s is not None:
            self.ir_stale_timeout_s = ir_stale_timeout_s
        self.valid_obs_count: int = 0
        self.passive_ir_obs_count: int = 0
        self.obs_counts_by_source: dict[str, int] = {}
        self.obs_ages_s: list[float] = []
        self.ever_confirmed: bool = False
        self.last_obs_t_sample: float = float("nan")
        self.last_obs_t_deliver: float = float("nan")
        self.last_obs_t_processed: float = float("nan")
        self.last_obs_age_s: float = float("inf")
        # Independent passive IR freshness & raw camera detection timestamps
        self.last_ir_t_sample: float = float("nan")
        self.last_ir_t_deliver: float = float("nan")
        self.last_ir_age_s: float = float("inf")
        self.last_cam_detect_t: float = float("nan")
        self.last_cam_detect_age_s: float = float("inf")
        self.ir_track_active: bool = False
        self.coast_duration_s: float = 0.0
        self.max_coast_duration_s: float = 0.0
        self.unverified_lock_duration_s: float = 0.0
        self.events: list[TrackEvent] = []

        if self.state_source == "ideal_state":
            self.track_state: str = "IDEAL_TRUTH"
            self.ir_track_state: str = "IDEAL_NO_SENSOR"
            self.track_reason: str = "IDEAL_STATE_NO_SENSOR"
            self.last_obs_source: str = "ideal_truth"
            self.last_obs_platform: str = "simulation_truth"
            self.last_obs_range_source: str = "ideal_truth"
        else:
            self.track_state = "NO_OBSERVATION"
            self.ir_track_state = "NO_IR_OBS"
            self.track_reason = "PRIOR_ONLY"
            self.last_obs_source = "none"
            self.last_obs_platform = "none"
            self.last_obs_range_source = "none"

    def _transition(self, t_now: float, new_state: str, reason: str) -> None:
        if new_state != self.track_state:
            self.events.append(
                TrackEvent(
                    t=t_now,
                    old_state=self.track_state,
                    new_state=new_state,
                    reason=reason,
                    source=self.last_obs_source,
                    obs_age_s=self.last_obs_age_s,
                )
            )
            self.track_state = new_state
            self.track_reason = reason

    def record_packet(
        self, pkt: MeasurementPacket, t_now: float, camera: SeekerCameraState | None = None,
    ) -> None:
        """Record a validated sensor packet delivered to the EKF.

        Crucially, a non-IR lidar/radar packet updates general track freshness
        ONLY and NEVER resets ``last_ir_t_sample`` or ``last_ir_age_s``.
        """
        if self.state_source == "ideal_state" or not pkt.valid:
            return
        self.valid_obs_count += 1
        self.obs_counts_by_source[pkt.sensor_id] = self.obs_counts_by_source.get(pkt.sensor_id, 0) + 1

        age = max(0.0, t_now - pkt.t_sample)
        self.obs_ages_s.append(age)
        fused = (
            pkt.sensor_id == "passive_ir_seeker" and self.last_obs_source == "ground_radar"
            and abs(pkt.t_sample - self.last_obs_t_sample) < 1e-9
        )
        self.last_obs_source = "radar_ir" if fused else pkt.sensor_id
        self.last_obs_platform = "ground_station+hunter_craft" if fused else pkt.platform
        self.last_obs_range_source = "radar_range" if fused else pkt.range_source
        self.last_obs_t_sample = pkt.t_sample
        self.last_obs_t_deliver = pkt.t_deliver
        self.last_obs_t_processed = t_now
        self.last_obs_age_s = age
        self.coast_duration_s = 0.0

        if pkt.has_passive_ir:
            self.passive_ir_obs_count += 1
            self.last_ir_t_sample = pkt.t_sample
            self.last_ir_t_deliver = pkt.t_deliver
            self.last_ir_age_s = age
            # A delayed bearing cannot restore lock after the target left the frame.
            self.ir_track_active = age <= self.ir_stale_timeout_s and (camera is None or camera.ir_detected)
            if self.ir_track_active:
                self.ir_track_state = "IR_ACTIVE"
            elif camera is not None and not camera.target_in_fov:
                self.ir_track_state = "IR_OUT_OF_FOV"
            else:
                self.ir_track_state = "IR_STALE"

        if self.valid_obs_count == 1:
            self._transition(t_now, "CANDIDATE", f"FIRST_OBS:{pkt.sensor_id}")
        else:
            prev = self.track_state
            self.ever_confirmed = True
            if prev in ("COASTING_PREDICTION", "TRACK_LOST"):
                self._transition(t_now, "CONFIRMED_TRACK", f"REACQUIRED:{pkt.sensor_id}")
            elif prev != "CONFIRMED_TRACK":
                self._transition(t_now, "CONFIRMED_TRACK", f"CONFIRMED:{pkt.sensor_id}")
            else:
                self.track_reason = f"OBS_UPDATE:{pkt.sensor_id}"

    def record_display_mismatch(
        self,
        displays_ir_lock: bool,
        cam_state: SeekerCameraState | None,
        dt: float,
    ) -> None:
        """Accumulate ``unverified_lock_duration_s`` if UI displays IR lock without fresh verified IR."""
        if not displays_ir_lock or dt <= 0.0:
            return
        ir_verified = (
            self.state_source != "ideal_state"
            and self.passive_ir_obs_count > 0
            and self.last_ir_age_s <= self.ir_stale_timeout_s
            and (cam_state is not None and cam_state.ir_detected)
        )
        if not ir_verified:
            self.unverified_lock_duration_s += dt

    def advance_time(
        self,
        t_now: float,
        dt: float,
        cam_state: SeekerCameraState | None = None,
        displays_ir_lock_override: bool | None = None,
    ) -> None:
        """Advance general obs age, independent IR age, and audit UI/camera consistency."""
        if self.state_source == "ideal_state":
            self.last_obs_age_s = 0.0
            self.last_ir_age_s = float("inf")
            self.ir_track_active = False
            self.ir_track_state = "IDEAL_NO_SENSOR"
            if displays_ir_lock_override:
                self.record_display_mismatch(True, cam_state, dt)
            return

        # 1. Raw camera detection timestamp
        if cam_state is not None and cam_state.ir_detected:
            self.last_cam_detect_t = t_now
            self.last_cam_detect_age_s = 0.0
        elif not math.isnan(self.last_cam_detect_t):
            self.last_cam_detect_age_s = max(0.0, t_now - self.last_cam_detect_t)
        else:
            self.last_cam_detect_age_s = float("inf")

        # 2. General track age & transitions
        if self.valid_obs_count == 0:
            self.last_obs_age_s = float("inf")
            self.coast_duration_s = t_now
            if self.coast_duration_s > self.max_coast_duration_s:
                self.max_coast_duration_s = self.coast_duration_s
        else:
            age = max(0.0, t_now - self.last_obs_t_sample)
            self.last_obs_age_s = age
            if age > self.ekf_cfg.track_loss_timeout_s and self.ever_confirmed:
                self.coast_duration_s = age
                if age > self.max_coast_duration_s:
                    self.max_coast_duration_s = age
                self._transition(t_now, "TRACK_LOST", f"AGE>{self.ekf_cfg.track_loss_timeout_s:.2f}s")
            elif age > self.ekf_cfg.track_coast_timeout_s:
                self.coast_duration_s = age
                if age > self.max_coast_duration_s:
                    self.max_coast_duration_s = age
                self._transition(t_now, "COASTING_PREDICTION", f"AGE>{self.ekf_cfg.track_coast_timeout_s:.2f}s")
            else:
                self.coast_duration_s = 0.0

        # 3. Independent passive IR freshness & visibility check
        if self.passive_ir_obs_count == 0 or math.isnan(self.last_ir_t_sample):
            self.last_ir_age_s = float("inf")
            self.ir_track_active = False
            self.ir_track_state = "NO_IR_OBS"
        else:
            ir_age = max(0.0, t_now - self.last_ir_t_sample)
            self.last_ir_age_s = ir_age
            cam_ok = (cam_state is None) or cam_state.ir_detected
            if ir_age <= self.ir_stale_timeout_s and cam_ok:
                self.ir_track_active = True
                self.ir_track_state = "IR_ACTIVE"
            else:
                self.ir_track_active = False
                if cam_state is not None and not cam_state.target_in_fov:
                    self.ir_track_state = "IR_OUT_OF_FOV"
                else:
                    self.ir_track_state = "IR_STALE"

        # 4. Audit whether the displayed IR lock status matches verified IR camera/obs truth
        if displays_ir_lock_override is not None:
            shown_ir = displays_ir_lock_override
        else:
            _, shown_ir = evaluate_panel_badge(
                ekf_enabled=True,
                track_state=self.track_state,
                last_obs_source=self.last_obs_source,
                ir_track_active=self.ir_track_active,
            )
        self.record_display_mismatch(shown_ir, cam_state, dt)


def _bearing_basis(u: FloatArray) -> FloatArray:
    """Two orthonormal tangent directions, including at the coordinate poles."""
    ref = [0.0, 1.0, 0.0] if abs(u[2]) > 0.9 else [0.0, 0.0, 1.0]
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1)
    return np.array([e1, np.cross(u, e1)])


class RadarSeekerSensor:
    """Delayed radar/lidar positions or passive camera bearings, with scan dropout."""

    def __init__(self, cfg: EKFConfig, r_earth: float = 6.371e6) -> None:
        self.cfg = cfg
        self.r_earth = r_earth
        self._delay_queue: deque[MeasurementPacket] = deque()
        self.reset()

    def reset(self, seed: int | None = None) -> None:
        seed = self.cfg.seed if seed is None else seed
        self.rng = np.random.default_rng(seed)
        # A camera acquisition or dropout must not alter the radar noise sequence.
        self.ir_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        self._delay_queue.clear()
        self._seq_counter = 0

    def next_delivery_time(self) -> float:
        """Return earliest queued packet ``t_deliver``, or ``+inf`` if queue is empty."""
        if not self._delay_queue:
            return float("inf")
        return self._delay_queue[0].t_deliver

    def _build_anisotropic_R(
        self,
        r_t_true: FloatArray,
        r_m: FloatArray | None,
        r_radar_station: FloatArray | None = None,
        kv_launched: bool = True,
        ir_detect_ok: bool = False,
        allow_lidar: bool = True,
    ) -> tuple[FloatArray, FloatArray, str, str, str, bool, FloatArray | None, float] | None:
        """Build 3x3 covariance R, sqrt factor B, and explicit source/platform/range metadata.

        Returns ``None`` if neither onboard optical/lidar nor ground radar has line-of-sight
        (e.g., Earth occlusion).
        """
        if r_m is None and r_radar_station is None:
            if not self.cfg.ground_radar_enabled:
                return None
            sig = self.cfg.sigma_pos
            R = (sig * sig) * np.eye(3, dtype=np.float64)
            return R, sig * np.eye(3, dtype=np.float64), "ground_radar", "ground_station", "radar_range", False, None, 0.0

        # Check onboard KV optical/lidar availability (off on pad unless explicitly enabled)
        use_onboard = False
        if allow_lidar and r_m is not None and (kv_launched or self.cfg.allow_seeker_on_pad):
            rel_kv = r_t_true - r_m
            rng_kv = max(float(np.linalg.norm(rel_kv)), 1.0)
            if (
                rng_kv <= self.cfg.optical_switch_range_m
                and (not is_earth_occluded(r_m, r_t_true, self.r_earth))
            ):
                use_onboard = True

        if use_onboard and r_m is not None:
            rel = r_t_true - r_m
            rng = max(float(np.linalg.norm(rel)), 1.0)
            u_los = rel / rng
            sig_r = math.hypot(self.cfg.sigma_seeker_pos, 0.0005 * rng)
            sig_t = math.hypot(self.cfg.sigma_seeker_pos, self.cfg.optical_angle_sigma_rad * rng)
            sensor_id = "optical_lidar_seeker"
            platform = "hunter_craft"
            range_src = "lidar_range"
            # Coincident IR detection confirms visibility. The 3D fix and its
            # angular precision are entirely from the independent active lidar.
            has_ir = bool(ir_detect_ok)
            bearing_sig = self.cfg.optical_angle_sigma_rad
        else:
            if not self.cfg.ground_radar_enabled:
                return None
            # Ground radar originates at explicit ground station (NOT the moving hunter craft!)
            station = r_radar_station if r_radar_station is not None else r_m
            assert station is not None
            if is_earth_occluded(station, r_t_true, self.r_earth):
                return None
            rel = r_t_true - station
            rng = max(float(np.linalg.norm(rel)), 1.0)
            u_los = rel / rng
            sig_r = self.cfg.radar_range_sigma_m
            sig_t = math.hypot(self.cfg.radar_range_sigma_m, self.cfg.radar_angle_sigma_rad * rng)
            sensor_id = "ground_radar"
            platform = "ground_station"
            range_src = "radar_range"
            has_ir = False  # Ground radar is NEVER a passive IR observation
            bearing_sig = self.cfg.radar_angle_sigma_rad

        e1, e2 = _bearing_basis(u_los)

        R = (
            (sig_r * sig_r) * np.outer(u_los, u_los)
            + (sig_t * sig_t) * (np.outer(e1, e1) + np.outer(e2, e2))
        )
        B = np.column_stack([sig_r * u_los, sig_t * e1, sig_t * e2])
        return R, B, sensor_id, platform, range_src, has_ir, u_los, bearing_sig

    def sample_only(
        self,
        r_t_true: FloatArray,
        r_m: FloatArray | None = None,
        use_range_dependent: bool | None = None,
        t_now: float = 0.0,
        r_radar_station: FloatArray | None = None,
        kv_launched: bool = True,
        ir_detect_ok: bool = False,
        require_ir_for_optical: bool = False,
        camera: SeekerCameraState | None = None,
        radar_suppressed: bool = False,
    ) -> MeasurementPacket | None:
        """Queue all visible sources. Return the last packet for single-scan callers."""
        range_dep = (
            self.cfg.use_range_dependent_noise
            if use_range_dependent is None
            else use_range_dependent
        )
        passive = self.cfg.sensor_mode == "radar_optical" and require_ir_for_optical
        if camera is not None:
            ir_detect_ok = camera.ir_detected

        # Enforce radar cutoff range (e.g. <= 25 km -> IR-only gimbal+pixel terminal mode)
        cut_radar = radar_suppressed
        if (
            (not cut_radar)
            and passive
            and kv_launched
            and r_m is not None
            and self.cfg.radar_cutoff_range_m > 0.0
        ):
            if float(np.linalg.norm(r_t_true - r_m)) <= self.cfg.radar_cutoff_range_m:
                cut_radar = True

        position = None if cut_radar else self._sample_position(
            r_t_true, r_m, range_dep, t_now, r_radar_station, kv_launched, ir_detect_ok, passive,
        )
        # Passive acquisition depends on visibility, not the lidar range gate.
        # A clipped limb can be bright without yielding a usable centroid.
        if (
            passive and r_m is not None and (kv_launched or self.cfg.allow_seeker_on_pad)
            and ir_detect_ok and (camera is None or camera.disk_contained)
            and not is_earth_occluded(r_m, r_t_true, self.r_earth)
            and (self.cfg.measurement_dropout_prob <= 0 or self.ir_rng.random() >= self.cfg.measurement_dropout_prob)
        ):
            observer = r_m.copy()
            b_sig = self.cfg.optical_angle_sigma_rad
            if camera is not None and camera.signal is not None:
                b_sig = max(b_sig, camera.signal.bearing_sigma_rad)
            pixel_xy: tuple[float, float] | None = None
            gimbal_deg: tuple[float, float] | None = None
            if (
                camera is not None
                and camera.body_right is not None
                and camera.body_up is not None
                and math.isfinite(camera.target_px_x)
                and math.isfinite(camera.target_px_y)
            ):
                # Reconstruct bearing STRICTLY from ideal gimbal angles + FPA pixel centroid!
                sigma_px = b_sig / max(camera.ifov_rad, 1e-9)
                err_px = self.ir_rng.normal(0.0, sigma_px, size=2)
                meas_px_x = float(max(0.0, min(camera.detector_width_px - 1.0, camera.target_px_x + err_px[0])))
                meas_px_y = float(max(0.0, min(camera.detector_height_px - 1.0, camera.target_px_y + err_px[1])))
                bearing_u = reconstruct_los_from_gimbal_and_pixel(
                    camera.body_right, camera.body_up, camera.body_nose_axis,
                    camera.gimbal_pitch_deg, camera.gimbal_yaw_deg,
                    meas_px_x, meas_px_y,
                    camera.detector_width_px, camera.detector_height_px,
                    math.radians(camera.fov_deg),
                )
                pixel_xy = (meas_px_x, meas_px_y)
                gimbal_deg = (camera.gimbal_pitch_deg, camera.gimbal_yaw_deg)
            else:
                rel = r_t_true - observer
                if camera is not None and camera.wake_vector_m is not None:
                    rel += camera.wake_vector_m * (camera.wake_fraction / 3.0)
                distance = float(np.linalg.norm(rel))
                if distance < 1e-9:
                    return position
                u_los = rel / distance
                error = self.ir_rng.normal(0.0, b_sig, size=2)
                bearing_u = u_los + error @ _bearing_basis(u_los)
                bearing_u /= np.linalg.norm(bearing_u)
            return self._enqueue(
                t_now, None, np.eye(2) * b_sig**2, "passive_ir_seeker",
                "hunter_craft", "none", True, bearing_u, b_sig, observer,
                pixel_xy=pixel_xy, gimbal_angles_deg=gimbal_deg,
            )
        return position

    def _sample_position(
        self, r_t_true: FloatArray, r_m: FloatArray | None, range_dep: bool,
        t_now: float, r_radar_station: FloatArray | None, kv_launched: bool,
        ir_detect_ok: bool, passive: bool,
    ) -> MeasurementPacket | None:
        if self.cfg.measurement_dropout_prob > 0 and self.rng.random() < self.cfg.measurement_dropout_prob:
            return None
        if self.cfg.sensor_mode == "radar_optical" and (range_dep or passive):
            built = self._build_anisotropic_R(
                r_t_true,
                r_m,
                r_radar_station=r_radar_station,
                kv_launched=kv_launched,
                ir_detect_ok=ir_detect_ok,
                allow_lidar=not passive,
            )
            if built is None:
                return None
            R, B, sid, platform, range_src, has_ir, u_los, b_sig = built
            z = r_t_true + B @ self.rng.normal(0.0, 1.0, size=3).astype(np.float64)
            bearing_u = None
            if u_los is not None:
                ref_pos = r_m if platform == "hunter_craft" and r_m is not None else (
                    r_radar_station if r_radar_station is not None else r_m
                )
                if ref_pos is not None:
                    rel_z = z - ref_pos
                    rn = float(np.linalg.norm(rel_z))
                    if rn > 1e-6:
                        bearing_u = rel_z / rn
        else:
            station = r_radar_station if r_radar_station is not None else r_m
            if range_dep and r_m is not None:
                if is_earth_occluded(r_m, r_t_true, self.r_earth):
                    return None
                rng_m = float(np.linalg.norm(r_t_true - r_m))
                sigma = math.hypot(
                    self.cfg.sigma_seeker_pos,
                    self.cfg.sigma_seeker_angle * rng_m,
                )
                sid = "range_dep_seeker"
                platform = "hunter_craft"
                range_src = "lidar_range"
                b_sig = self.cfg.sigma_seeker_angle
            else:
                if not self.cfg.ground_radar_enabled or (station is not None and is_earth_occluded(station, r_t_true, self.r_earth)):
                    return None
                sigma = self.cfg.sigma_pos
                sid = "isotropic_radar"
                platform = "ground_station"
                range_src = "radar_range"
                b_sig = 0.0
            R = (sigma * sigma) * np.eye(3, dtype=np.float64)
            z = r_t_true + self.rng.normal(0.0, sigma, size=3).astype(np.float64)
            has_ir = False
            bearing_u = None

        return self._enqueue(t_now, z, R, sid, platform, range_src, has_ir, bearing_u, b_sig)

    def _enqueue(
        self, t_now: float, z: FloatArray | None, R: FloatArray, sid: str, platform: str,
        range_src: str, has_ir: bool, bearing_u: FloatArray | None, b_sig: float,
        observer: FloatArray | None = None,
        pixel_xy: tuple[float, float] | None = None,
        gimbal_angles_deg: tuple[float, float] | None = None,
    ) -> MeasurementPacket:
        self._seq_counter += 1
        pkt = MeasurementPacket(
            t_sample=t_now,
            t_deliver=t_now + max(0.0, self.cfg.measurement_delay_s),
            z_pos=z,
            R_mat=R,
            sensor_id=sid,
            seq_id=self._seq_counter,
            platform=platform,
            range_source=range_src,
            has_passive_ir=has_ir,
            bearing_unit=bearing_u,
            bearing_sigma_rad=b_sig,
            observer_pos=observer,
            pixel_xy=pixel_xy,
            gimbal_angles_deg=gimbal_angles_deg,
            valid=True,
        )
        # Keep delay queue ordered by t_deliver
        if not self._delay_queue or pkt.t_deliver >= self._delay_queue[-1].t_deliver:
            self._delay_queue.append(pkt)
        else:
            inserted = sorted(list(self._delay_queue) + [pkt], key=lambda p: (p.t_deliver, p.seq_id))
            self._delay_queue = deque(inserted)
        return pkt

    def deliver_due_packets(self, t_now: float) -> list[MeasurementPacket]:
        """Pop and return all queued packets whose ``t_deliver <= t_now``."""
        ready: list[MeasurementPacket] = []
        while self._delay_queue and self._delay_queue[0].t_deliver <= t_now + 1e-12:
            ready.append(self._delay_queue.popleft())
        return ready

    def sample_and_deliver(
        self,
        r_t_true: FloatArray,
        r_m: FloatArray | None = None,
        use_range_dependent: bool | None = None,
        t_now: float = 0.0,
        r_radar_station: FloatArray | None = None,
        kv_launched: bool = True,
        ir_detect_ok: bool = False,
        require_ir_for_optical: bool = False,
        camera: SeekerCameraState | None = None,
    ) -> list[MeasurementPacket]:
        """Sample a new observation (subject to dropout) and deliver all due packets."""
        self.sample_only(
            r_t_true,
            r_m=r_m,
            use_range_dependent=use_range_dependent,
            t_now=t_now,
            r_radar_station=r_radar_station,
            kv_launched=kv_launched,
            ir_detect_ok=ir_detect_ok,
            require_ir_for_optical=require_ir_for_optical,
            camera=camera,
        )
        return self.deliver_due_packets(t_now)

    def measure_position(
        self,
        r_t_true: FloatArray,
        r_m: FloatArray | None = None,
        use_range_dependent: bool | None = None,
        t_now: float = 0.0,
    ) -> tuple[FloatArray | None, FloatArray]:
        """Backward-compatible wrapper returning the newest due ``(z_pos, R)``."""
        packets = self.sample_and_deliver(
            r_t_true, r_m=r_m, use_range_dependent=use_range_dependent, t_now=t_now
        )
        if not packets:
            return None, np.eye(3, dtype=np.float64)
        p = packets[-1]
        return p.z_pos, p.R_mat


class BallisticEKF:
    """7-state ECI EKF tracking ``[r_T (3), v_T (3), beta (1)]^T`` with retrodiction."""

    def __init__(
        self,
        x0: FloatArray,
        cfg: EKFConfig,
        physics_cfg: PhysicsConfig,
        t0: float = 0.0,
    ) -> None:
        self.cfg = cfg
        self.physics_cfg = physics_cfg
        self.t: float = t0
        self._t_cov: float = t0
        self.x: FloatArray = np.asarray(x0, dtype=np.float64).copy()
        self.x[6] = float(np.clip(self.x[6], cfg.beta_min, cfg.beta_max))

        self.P: FloatArray = np.diag(
            np.array(
                [
                    cfg.p0_pos, cfg.p0_pos, cfg.p0_pos,
                    cfg.p0_vel, cfg.p0_vel, cfg.p0_vel,
                    cfg.p0_beta,
                ],
                dtype=np.float64,
            )
        )
        self._H: FloatArray = np.zeros((3, 7), dtype=np.float64)
        self._H[0, 0] = 1.0
        self._H[1, 1] = 1.0
        self._H[2, 2] = 1.0
        self._I7: FloatArray = np.eye(7, dtype=np.float64)

        # Strictly monotonic rolling history buffer: (t, x, P, is_post_update)
        self._max_history: int = 240
        self._history: list[tuple[float, FloatArray, FloatArray, bool]] = []
        # Applied observation log for exact out-of-sequence replay (each obs applied strictly once)
        self._applied_packets: list[MeasurementPacket] = []
        self._applied_seq_ids: set[int] = set()
        self._auto_seq: int = 0
        self.dropped_too_old_count: int = 0
        self.too_old_packets: list[tuple[float, float, str, str]] = []
        self._record_snapshot(is_post_update=False)

    def _record_snapshot(self, is_post_update: bool = False) -> None:
        self._history.append((self.t, self.x.copy(), self.P.copy(), is_post_update))
        if len(self._history) > self._max_history:
            drop_n = len(self._history) - self._max_history
            del self._history[:drop_n]
            t_min = self._history[0][0] - 1e-9
            self._applied_packets = [p for p in self._applied_packets if p.t_sample >= t_min]

    @property
    def r_hat(self) -> FloatArray:
        return self.x[0:3]

    @property
    def v_hat(self) -> FloatArray:
        return self.x[3:6]

    @property
    def beta_hat(self) -> float:
        return float(self.x[6])

    @property
    def sigma_beta(self) -> float:
        return math.sqrt(max(float(self.P[6, 6]), 0.0))

    @property
    def sigma_pos_norm(self) -> float:
        return math.sqrt(max(float(self.P[0, 0] + self.P[1, 1] + self.P[2, 2]), 0.0))

    def compute_jacobian(
        self,
        x: FloatArray | None = None,
        drag_enabled: bool = True,
    ) -> FloatArray:
        """Compute exact analytical 7x7 continuous Jacobian ``F(x)``.

        Includes exact position derivatives of Earth rotation and jet-stream
        wind via ``air_velocity_jacobian_r`` and omits drag blocks when
        ``drag_enabled=False``.
        """
        st = self.x if x is None else x
        r = st[0:3]
        v = st[3:6]
        beta = max(float(st[6]), self.cfg.beta_min)

        p = self.physics_cfg
        r_mag = float(np.linalg.norm(r))
        r_safe = max(r_mag, 1.0)
        u_r = r / r_safe
        alt = r_safe - p.r_earth

        F = np.zeros((7, 7), dtype=np.float64)
        I3 = np.eye(3, dtype=np.float64)
        F[0:3, 3:6] = I3

        grav_grad = -(p.mu / (r_safe ** 3)) * (I3 - 3.0 * np.outer(u_r, u_r))
        if not drag_enabled:
            F[3:6, 0:3] = grav_grad
            return F

        rho, h_local = atmosphere_density_and_scale_height(
            alt,
            rho0=p.rho0,
            h_scale=p.h_scale,
            use_us76=(p.atmosphere_model == "us76"),
            density_scale=p.density_scale,
        )
        if rho <= 0.0:
            F[3:6, 0:3] = grav_grad
            return F

        if p.earth_rotation_enabled or p.wind_enabled:
            wax, way, waz = air_velocity_scalars(
                float(r[0]), float(r[1]), float(r[2]), alt,
                p.earth_rotation_enabled, p.wind_enabled, p.wind_peak_mps,
            )
            v_eff = v - np.array([wax, way, waz], dtype=np.float64)
        else:
            v_eff = v

        v_mag = float(np.linalg.norm(v_eff))
        v_safe = max(v_mag, 1e-6)

        F_vv = -(rho / (2.0 * beta)) * (v_mag * I3 + np.outer(v_eff, v_eff) / v_safe)
        drag_r_grad = ((rho * v_mag) / (2.0 * h_local * beta)) * np.outer(v_eff, u_r)

        if p.earth_rotation_enabled or p.wind_enabled:
            dv_air_dr = air_velocity_jacobian_r(
                r, alt, p.earth_rotation_enabled, p.wind_enabled, p.wind_peak_mps
            )
            # da_drag/dr = (da_drag/drho)(drho/dr) + (da_drag/dv_eff)(-dv_air/dr)
            drag_r_grad = drag_r_grad - F_vv @ dv_air_dr

        F[3:6, 0:3] = grav_grad + drag_r_grad
        F[3:6, 3:6] = F_vv
        F[3:6, 6] = (rho * v_mag / (2.0 * beta * beta)) * v_eff
        return F

    def compute_process_noise_Q(self, F: FloatArray, ts: float) -> FloatArray:
        """Build Zarchan's analytical discrete process noise covariance ``Q``."""
        Q = np.zeros((7, 7), dtype=np.float64)
        q_b = self.cfg.q_beta
        if q_b <= 0.0:
            return Q

        f_vb = F[3:6, 6]
        ts2 = ts * ts
        ts3 = ts2 * ts
        Q[3:6, 3:6] = np.outer(f_vb, f_vb) * (q_b * ts3 / 3.0)
        q_vb = f_vb * (q_b * ts2 / 2.0)
        Q[3:6, 6] = q_vb
        Q[6, 3:6] = q_vb
        Q[6, 6] = q_b * ts
        return Q

    def propagate_state_only(self, dt: float, drag_enabled: bool = True) -> None:
        """Smoothly coast the EKF state estimate forward using RK4 between scans."""
        if dt <= 0.0:
            return
        p = self.physics_cfg
        nx, ny, nz, nvx, nvy, nvz = rk4_step_body_scalars(
            float(self.x[0]), float(self.x[1]), float(self.x[2]),
            float(self.x[3]), float(self.x[4]), float(self.x[5]),
            float(self.x[6]),
            dt,
            p.mu, p.r_earth, p.rho0, p.h_scale, drag_enabled,
            use_us76=(p.atmosphere_model == "us76"),
            density_scale=p.density_scale,
            earth_rotation=p.earth_rotation_enabled,
            wind_enabled=p.wind_enabled,
            wind_peak_mps=p.wind_peak_mps,
        )
        self.x[0] = nx
        self.x[1] = ny
        self.x[2] = nz
        self.x[3] = nvx
        self.x[4] = nvy
        self.x[5] = nvz
        self.t += dt

    def propagate_covariance_only(self, ts: float, drag_enabled: bool = True) -> None:
        """Propagate only the EKF covariance ``P`` over ``ts``."""
        if ts <= 0.0:
            return
        F = self.compute_jacobian(self.x, drag_enabled=drag_enabled)
        Phi = self._I7 + F * ts
        Q = self.compute_process_noise_Q(F, ts)
        self.P = Phi @ self.P @ Phi.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self._t_cov = self.t
        self._record_snapshot(is_post_update=False)

    def sync_covariance(self, drag_enabled: bool = True) -> None:
        """Bring covariance ``P`` cleanly up to ``self.t`` if state coasted ahead."""
        dt_cov = self.t - self._t_cov
        if dt_cov > 1e-11:
            self.propagate_covariance_only(dt_cov, drag_enabled=drag_enabled)

    def predict(self, ts: float, drag_enabled: bool = True) -> None:
        """Propagate EKF state (nonlinear RK4) and covariance ``Phi P Phi^T + Q``."""
        if ts <= 0.0:
            return
        F = self.compute_jacobian(self.x, drag_enabled=drag_enabled)
        Phi = self._I7 + F * ts
        Q = self.compute_process_noise_Q(F, ts)

        n_sub = max(1, int(math.ceil(ts / 0.01)))
        dt_sub = ts / n_sub
        for _ in range(n_sub):
            self.propagate_state_only(dt_sub, drag_enabled=drag_enabled)

        self.P = Phi @ self.P @ Phi.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self._t_cov = self.t
        self._record_snapshot(is_post_update=False)

    def update(self, z_pos: FloatArray | None, R_or_sigma: FloatArray | float) -> FloatArray:
        """Perform Joseph-form measurement update with 3D ECI position at current ``t``."""
        if z_pos is None:
            return np.zeros(3, dtype=np.float64)

        if isinstance(R_or_sigma, (int, float)):
            sig = float(R_or_sigma)
            R = (sig * sig) * np.eye(3, dtype=np.float64)
        else:
            R = np.asarray(R_or_sigma, dtype=np.float64)

        return self._correct(z_pos - self.x[:3], self._H, R)

    def _apply_observation(self, pkt: MeasurementPacket) -> FloatArray:
        if pkt.z_pos is not None:
            return self.update(pkt.z_pos, pkt.R_mat)
        if pkt.bearing_unit is None or pkt.observer_pos is None or pkt.R_mat.shape != (2, 2):
            raise ValueError("Bearing observation needs a direction, observer and 2x2 covariance")
        rel = self.x[:3] - pkt.observer_pos
        distance = float(np.linalg.norm(rel))
        if distance < 1e-9:
            return np.zeros(2)
        predicted = rel / distance
        tangent = _bearing_basis(predicted)
        # d(unit LOS)/dr = (I - uuᵀ)/range. Both tangent rows annihilate u,
        # leaving no direct information in the radial direction.
        H = np.zeros((2, 7))
        H[:, :3] = tangent / distance
        innovation = tangent @ (pkt.bearing_unit - predicted)
        return self._correct(innovation, H, pkt.R_mat, bearing_only=True)

    def _correct(
        self, innovation: FloatArray, H: FloatArray, R: FloatArray, *, bearing_only: bool = False
    ) -> FloatArray:
        """Joseph update shared by position fixes and tangent-plane bearings."""
        HP = H @ self.P
        K = np.linalg.solve(HP @ H.T + R, HP).T

        self.x = self.x + K @ innovation

        I_KH = self._I7 - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        if bearing_only and not self.cfg.beta_min <= self.x[6] <= self.cfg.beta_max:
            self._constrain_bearing_beta()
        else:
            self.x[6] = np.clip(self.x[6], self.cfg.beta_min, self.cfg.beta_max)
        self._record_snapshot(is_post_update=True)
        return innovation

    def _constrain_bearing_beta(self) -> None:
        """Condition the posterior on the crossed ballistic-coefficient bound.

        Early bearing-only tracking leaves range and drag strongly correlated.
        Pinning beta alone to its lower limit can produce an extreme drag step.
        Use one-sided truncated Gaussian moments to correct all correlated states.
        """
        bound = min(self.cfg.beta_max, max(self.cfg.beta_min, self.x[6]))
        sigma = math.sqrt(max(float(self.P[6, 6]), 0.0))
        if sigma < 1e-12:
            self.x[6] = bound
            return
        delta = bound - self.x[6]
        a = abs(delta) / sigma
        ratio = math.sqrt(2 / math.pi) / erfcx(a / math.sqrt(2))
        cross = self.P[:, 6] / sigma
        self.x += math.copysign(ratio, delta) * cross
        self.P -= min(1.0, max(0.0, ratio * (ratio - a))) * np.outer(cross, cross)
        self.x[6] = np.clip(self.x[6], self.cfg.beta_min, self.cfg.beta_max)

    def _predict_to_time(self, t_target: float, drag_enabled: bool) -> None:
        """Advance state and covariance cleanly to ``t_target`` in ``<= ts`` chunks."""
        rem = t_target - self.t
        while rem > 1e-11:
            step = min(rem, self.cfg.ts)
            self.predict(step, drag_enabled=drag_enabled)
            rem = t_target - self.t

    def update_packet(
        self,
        pkt: MeasurementPacket,
        t_now: float,
        drag_enabled: bool = True,
    ) -> FloatArray:
        """Process a timestamped ``MeasurementPacket`` with exact sorted-history retrodiction.

        Guarantees:
          - Every packet is applied strictly once (deduplicated by ``seq_id``).
          - Delayed or out-of-sequence packets prune and rewrite the history buffer
            from the rewind point forward while replaying all intervening packets in
            chronological order, matching in-sequence reference filtering to machine
            precision on linear dynamics.
          - Packets older than the history horizon are rejected cleanly and logged in
            ``too_old_packets`` with reason ``"OLDER_THAN_HISTORY_BUFFER"``.
        """
        if pkt.seq_id <= 0:
            self._auto_seq -= 1
            pkt.seq_id = self._auto_seq
        if pkt.seq_id in self._applied_seq_ids:
            return np.zeros(pkt.R_mat.shape[0])

        pkt.t_processed = t_now
        self.sync_covariance(drag_enabled=drag_enabled)
        lag = t_now - pkt.t_sample

        if lag <= 1e-9 or not self._history:
            if t_now > self.t + 1e-11:
                self._predict_to_time(t_now, drag_enabled=drag_enabled)
            innov = self._apply_observation(pkt)
            self._applied_seq_ids.add(pkt.seq_id)
            self._applied_packets.append(pkt)
            return innov

        # Reject packets older than the rolling history window with explicit diagnostic record
        if pkt.t_sample < self._history[0][0] - 1e-9:
            self.dropped_too_old_count += 1
            self.too_old_packets.append((t_now, pkt.t_sample, pkt.sensor_id, "OLDER_THAN_HISTORY_BUFFER"))
            return np.zeros(pkt.R_mat.shape[0])

        # Find latest valid checkpoint <= pkt.t_sample BEFORE any measurement >= pkt.t_sample
        base_idx = 0
        for idx, (ht, _hx, _hP, is_post) in enumerate(self._history):
            if ht < pkt.t_sample - 1e-9:
                base_idx = idx
            elif abs(ht - pkt.t_sample) <= 1e-9 and not is_post:
                base_idx = idx
                break
            else:
                break

        base_t, base_x, base_P, _ = self._history[base_idx]
        # Prune stale history strictly after base_idx so _history stays monotonically sorted!
        del self._history[base_idx + 1:]

        # Gather all already-applied packets at/after base_t (specifically >= pkt.t_sample or > base_t)
        # that occurred after base_idx so every observation is replayed strictly once in order!
        replay_cutoff = pkt.t_sample - 1e-9 if abs(base_t - pkt.t_sample) <= 1e-9 else base_t + 1e-9
        replay_pkts = [p for p in self._applied_packets if p.t_sample >= replay_cutoff]
        replay_pkts.append(pkt)
        replay_pkts.sort(key=lambda p: (p.t_sample, p.seq_id))

        # Rewind filter state to base checkpoint
        self.t = base_t
        self._t_cov = base_t
        self.x = base_x.copy()
        self.P = base_P.copy()

        # Replay all observations in strict chronological order, rebuilding _history cleanly
        target_innov = np.zeros(3, dtype=np.float64)
        for rp in replay_pkts:
            if rp.t_sample > self.t + 1e-11:
                self._predict_to_time(rp.t_sample, drag_enabled=drag_enabled)
            inn = self._apply_observation(rp)
            if rp.seq_id == pkt.seq_id:
                target_innov = inn

        # Re-propagate updated (x, P) forward to t_now
        if t_now > self.t + 1e-11:
            self._predict_to_time(t_now, drag_enabled=drag_enabled)

        self._applied_seq_ids.add(pkt.seq_id)
        self._applied_packets.append(pkt)
        self._applied_packets.sort(key=lambda p: (p.t_sample, p.seq_id))
        return target_innov

    def step(
        self,
        ts: float,
        z_pos: FloatArray | None,
        R_or_sigma: FloatArray | float,
        drag_enabled: bool = True,
    ) -> FloatArray:
        """Combined EKF predict + update cycle over sampling interval ``ts``."""
        self.predict(ts, drag_enabled=drag_enabled)
        return self.update(z_pos, R_or_sigma)


@dataclass
class ObservabilityResult:
    """History recorded during the standalone EKF observability diagnostic."""

    t: FloatArray
    alt_km: FloatArray
    beta_true: float
    beta_hat: FloatArray
    sigma_beta: FloatArray
    pos_err_norm: FloatArray
    vel_err_norm: FloatArray


def run_observability_diagnostic(
    cfg: SimConfig,
    h_min_m: float = 25_000.0,
    t_max: float = 95.0,
    q_beta_override: float | None = None,
) -> ObservabilityResult:
    """Run Zarchan's ballistic observability test from 200 km down to 25 km."""
    from config import build_initial_states

    r_t, v_t, _, _ = build_initial_states(cfg)
    ekf_cfg = EKFConfig(
        ts=cfg.ekf.ts,
        sensor_mode="isotropic",
        sigma_pos=cfg.ekf.sigma_pos,
        sigma_seeker_pos=cfg.ekf.sigma_seeker_pos,
        sigma_seeker_angle=cfg.ekf.sigma_seeker_angle,
        use_range_dependent_noise=False,
        q_beta=cfg.ekf.q_beta if q_beta_override is None else q_beta_override,
        beta_init=cfg.ekf.beta_init,
        beta_min=cfg.ekf.beta_min,
        beta_max=cfg.ekf.beta_max,
        p0_pos=cfg.ekf.p0_pos,
        p0_vel=cfg.ekf.p0_vel,
        p0_beta=cfg.ekf.p0_beta,
        seed=cfg.ekf.seed,
    )
    sensor = RadarSeekerSensor(ekf_cfg)
    x0 = np.concatenate([
        r_t + sensor.rng.normal(0.0, 10.0, size=3),
        v_t + sensor.rng.normal(0.0, 5.0, size=3),
        np.array([ekf_cfg.beta_init], dtype=np.float64),
    ])
    ekf = BallisticEKF(x0, ekf_cfg, cfg.get_onboard_physics(), t0=0.0)

    ts = ekf_cfg.ts
    n_max = int(math.ceil(t_max / ts)) + 2
    t_arr = np.empty(n_max, dtype=np.float64)
    alt_arr = np.empty(n_max, dtype=np.float64)
    bhat_arr = np.empty(n_max, dtype=np.float64)
    bsig_arr = np.empty(n_max, dtype=np.float64)
    perr_arr = np.empty(n_max, dtype=np.float64)
    verr_arr = np.empty(n_max, dtype=np.float64)

    p = cfg.physics
    use_us76 = p.atmosphere_model == "us76"
    beta_true = cfg.asteroid.effective_beta

    rx, ry, rz = float(r_t[0]), float(r_t[1]), float(r_t[2])
    vx, vy, vz = float(v_t[0]), float(v_t[1]), float(v_t[2])

    k = 0
    t = 0.0
    while k < n_max and t <= t_max:
        alt = math.sqrt(rx * rx + ry * ry + rz * rz) - p.r_earth
        r_vec = np.array([rx, ry, rz], dtype=np.float64)
        v_vec = np.array([vx, vy, vz], dtype=np.float64)

        t_arr[k] = t
        alt_arr[k] = alt * 1e-3
        bhat_arr[k] = ekf.beta_hat
        bsig_arr[k] = ekf.sigma_beta
        perr_arr[k] = float(np.linalg.norm(ekf.r_hat - r_vec))
        verr_arr[k] = float(np.linalg.norm(ekf.v_hat - v_vec))
        k += 1

        if alt <= h_min_m:
            break

        dt_sub = ts / 5.0
        for _ in range(5):
            rx, ry, rz, vx, vy, vz = rk4_step_body_scalars(
                rx, ry, rz, vx, vy, vz, beta_true, dt_sub,
                p.mu, p.r_earth, p.rho0, p.h_scale, True,
                use_us76=use_us76, density_scale=p.density_scale,
                earth_rotation=p.earth_rotation_enabled,
                wind_enabled=p.wind_enabled, wind_peak_mps=p.wind_peak_mps,
            )
        t += ts

        r_true_new = np.array([rx, ry, rz], dtype=np.float64)
        pkts = sensor.sample_and_deliver(r_true_new, use_range_dependent=False, t_now=t)
        ekf.predict(ts, drag_enabled=True)
        for pkt in pkts:
            ekf.update_packet(pkt, t_now=t, drag_enabled=True)

    return ObservabilityResult(
        t=t_arr[:k],
        alt_km=alt_arr[:k],
        beta_true=beta_true,
        beta_hat=bhat_arr[:k],
        sigma_beta=bsig_arr[:k],
        pos_err_norm=perr_arr[:k],
        vel_err_norm=verr_arr[:k],
    )
