"""Configuration dataclasses, physical constants, and scenario builders.

All floating-point quantities strictly use IEEE-754 double precision
(``np.float64``) to preserve numerical accuracy during ECI subtraction near
the terminal endgame (Zarchan's strategic intercept requirement).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

# Physical constants (WGS-84 / standard Earth & Zarchan atmosphere parameters)
MU: float = 3.986004418e14          # Earth gravitational parameter [m^3/s^2]
R_EARTH: float = 6.371e6            # Mean Earth radius [m]
OMEGA_EARTH: float = 7.2921159e-5   # Earth sidereal rotation rate [rad/s]
G0: float = 9.80665                 # Standard gravitational acceleration [m/s^2]
RHO0: float = 1.225                 # Sea-level reference density [kg/m^3]
H_SCALE: float = 6705.6             # Zarchan exponential scale height (22,000 ft) [m]
LAUNCH_ANGLES_DEG = (90, 45, 0)    # Rail elevation above the local horizon

GuidanceLawName = Literal["pn", "apn", "yanushevsky_cubic", "rendezvous"]
LambertMethodName = Literal["universal", "shooting"]
SimMode = Literal["intercept", "rendezvous"]
StateSource = Literal["ideal_state", "ekf"]
ScenarioPreset = Literal["sea_level", "upper_atmo", "rendezvous"]
AtmosphereModelName = Literal["exponential", "us76"]
AsteroidMaterialName = Literal["stony", "iron", "porous", "custom"]
SensorModeName = Literal["isotropic", "radar_optical"]
PropulsionModelName = Literal["ideal_accel", "force_mass"]
CubicFormulationName = Literal["cartesian_component", "vector_norm"]

# Material presets: (density [kg/m^3], compressive strength [Pa], heat of ablation [J/kg])
MATERIAL_PRESETS: dict[str, tuple[float, float, float]] = {
    "stony": (3300.0, 2.0e6, 8.0e6),
    "iron": (7800.0, 50.0e6, 7.0e6),
    "porous": (1500.0, 0.3e6, 5.0e6),
}


@dataclass
class PhysicsConfig:
    """Earth gravity, atmosphere model, rotation/wind, and adaptive RK4 settings."""

    mu: float = MU
    r_earth: float = R_EARTH
    rho0: float = RHO0
    h_scale: float = H_SCALE
    atmosphere_model: AtmosphereModelName = "exponential"
    density_scale: float = 1.0          # Multiplicative perturbation for Monte Carlo
    earth_rotation_enabled: bool = False
    wind_enabled: bool = False
    wind_peak_mps: float = 35.0         # Jet-stream peak speed near 11 km [m/s]
    dt_coarse: float = 0.01
    dt_fine: float = 0.0001
    t_go_refine: float = 0.1
    kv_drag_enabled: bool = True
    kv_beta: float = 2500.0


@dataclass
class AsteroidConfig:
    """Incoming asteroid entry conditions, physical size, material, and ablation."""

    h0: float = 200_000.0           # Initial altitude [m]
    v0: float = 15_000.0            # Entry speed [m/s] (natural 11-72 km/s; <11 experimental)
    gamma_deg: float = -15.0        # Local-level flight path angle [deg]
    azimuth_deg: float = 8.0        # Heading azimuth relative to +X [deg]
    beta_true: float = 2000.0       # Explicit ballistic coeff m/(Cd*A) [kg/m^2]
    drag_enabled: bool = True
    a_maneuver_mps2: float = 0.0    # Optional transverse perturbation [m/s^2]

    # Physical body properties (for surface contact, material comparison & ablation)
    material: AsteroidMaterialName = "stony"
    diameter_m: float = 4.0         # Effective diameter [m]
    density_kg_m3: float = 3300.0   # Bulk density [kg/m^3]
    cd: float = 1.0                 # Drag coefficient [-]
    strength_pa: float = 2.0e6      # Aerodynamic fragmentation strength [Pa]
    use_physical_beta: bool = False  # If True, derive beta from diameter/density/Cd
    ablation_enabled: bool = False
    heat_transfer_ch: float = 0.05  # Convective/radiative heat transfer coeff [-]
    ablation_heat_q: float = 8.0e6  # Specific heat of ablation [J/kg]

    @property
    def radius_m(self) -> float:
        return 0.5 * max(self.diameter_m, 0.0)

    @property
    def mass_kg(self) -> float:
        r = self.radius_m
        return (4.0 / 3.0) * math.pi * (r ** 3) * self.density_kg_m3

    @property
    def area_m2(self) -> float:
        r = self.radius_m
        return math.pi * r * r

    @property
    def effective_beta(self) -> float:
        if self.use_physical_beta and self.diameter_m > 0.0 and self.cd > 0.0:
            # For a sphere: m / (Cd * A) = (2/3) * rho * d / Cd
            return (2.0 / 3.0) * self.density_kg_m3 * self.diameter_m / self.cd
        return self.beta_true

    @property
    def beta_source_label(self) -> str:
        return "physical_sphere" if self.use_physical_beta else "explicit_effective_beta"

    @property
    def effective_cd(self) -> float:
        """Effective drag coefficient implied by ``mass / (effective_beta * area)``."""
        denom = max(self.effective_beta * self.area_m2, 1e-12)
        return self.mass_kg / denom

    def apply_material_preset(self, material: AsteroidMaterialName) -> None:
        self.material = material
        if material in MATERIAL_PRESETS:
            rho_m, strength, q_abl = MATERIAL_PRESETS[material]
            self.density_kg_m3 = rho_m
            self.strength_pa = strength
            self.ablation_heat_q = q_abl


@dataclass
class VehicleConfig:
    """Asteroid Hunter spacecraft TVC flight control system, size, propulsion, and aero."""

    propulsion_model: PropulsionModelName = "ideal_accel"
    tau_seeker: float = 0.1         # 1st-order seeker / filter lag [s]
    omega_m: float = 20.0           # 2nd-order autopilot natural frequency [rad/s]
    zeta: float = 0.7               # 2nd-order autopilot damping ratio [-]
    a_lat_max_g: float = 15.0       # Lateral divert acceleration limit [g]
    a_axial_max_g: float = 4.0      # Axial TVC acceleration limit [g]
    a_midcourse_g: float = 8.0      # Midcourse commanded and realized thrust ceiling [g]
    axial_control: bool = False     # Enable axial control (cubic k1 > 1 / rendezvous)
    tvc_slew_limit_deg: float = 12.0       # Nozzle gimbal angle limit [deg]
    tvc_slew_rate_deg_s: float = 120.0     # Nozzle gimbal angular rate limit [deg/s]
    enforce_tvc_slew: bool = False
    attitude_time_constant_s: float = 0.25  # First-order boost pitch response
    attitude_rate_deg_s: float = 45.0       # Body turn rate, independent of nozzle slew

    # Force-based propulsion parameters (used when propulsion_model == "force_mass")
    max_midcourse_thrust_N: float = 215_000.0  # Main booster thrust [N] (assumed curve)
    max_lateral_thrust_N: float = 85_000.0     # Lateral divert thrust [N]
    max_axial_thrust_N: float = 20_000.0       # Terminal axial thrust [N]

    # Aerodynamic reference geometry (decoupled from physical contact radius)
    kv_radius_m: float = 0.5        # Physical contact radius [m]
    kv_ref_area_m2: float = 0.08    # Aerodynamic reference cross-section [m^2]
    kv_cd: float = 0.25             # Supersonic drag coefficient [-]
    kv_induced_drag_k: float = 1.0   # Body-normal force's drag coefficient per sin²(incidence)
    kv_normal_slope: float = 1.0    # Normal coefficient per sin(incidence)
    q_alpha_warn_kpa_deg: float = 3000.0  # Diagnostic threshold, not a certified structural limit
    horizontal_clearance_m: float = 0.75   # Clearance below the airframe at horizontal rail exit
    use_mass_dependent_drag: bool = False  # If True, beta_m(t) = m(t) / (Cd * A_ref)

    # Propellant mass & burn-time budget
    # Separate physical mass depletion (track_propellant_mass) from engine cutoff
    # (enforce_propellant_budget). When track_propellant_mass is None, physical
    # depletion is enabled automatically for force_mass or finite-budget runs.
    enforce_propellant_budget: bool = False
    track_propellant_mass: bool | None = None
    dry_mass_kg: float = 120.0      # Vehicle dry mass (or upper KV dry mass when staging_enabled) [kg]
    propellant_mass_kg: float = 550.0  # Usable propellant mass (total across stages when staging_enabled) [kg]
    isp_s: float = 290.0            # Effective vacuum specific impulse [s]
    max_burn_time_s: float = 60.0   # Maximum active engine burn time [s]

    # 1. Analytical Mach-dependent aerodynamics (transonic wave drag + supersonic C_N_alpha)
    use_mach_aero: bool = False

    # 2. Altitude-dependent nozzle pressure thrust & Isp (Yanushevsky Eq. 9.1)
    use_altitude_thrust: bool = False
    nozzle_exit_area_m2: float = 0.0      # If <= 0, derived from sea_level_thrust_frac
    sea_level_thrust_frac: float = 0.88   # T(0 km) / T_vac when nozzle_exit_area_m2 <= 0

    # 3. Two-stage booster separation & structural g-limits
    staging_enabled: bool = False
    booster_dry_mass_kg: float = 110.0         # Jettisoned stage-1 dry casing mass [kg]
    booster_propellant_mass_kg: float = 520.0  # Stage-1 propellant allocation [kg]
    booster_ref_area_m2: float = 0.14          # Stage-1 aerodynamic reference area [m^2]
    kv_stage_ref_area_m2: float = 0.05         # Stage-2 upper KV reference area [m^2]
    separate_on_handover: bool = True          # Also separate booster on midcourse->terminal handover
    enforce_structural_g_limits: bool = False
    a_midcourse_struct_max_g: float = 35.0     # Axial boost structural g-limit [g]
    a_lat_struct_max_g: float = 40.0           # Lateral airframe structural g-limit [g]

    # 4. Altitude- & dynamic-pressure-dependent hybrid aero + DACS maneuver envelope
    use_hybrid_aero_maneuver: bool = False
    aero_cn_alpha_per_rad: float = 8.0         # Lifting/finned normal-force slope C_N_alpha [1/rad]
    alpha_max_deg: float = 18.0                # Maximum aerodynamic maneuver AoA [deg]
    q_alpha_struct_limit_kpa_deg: float = 3500.0  # Hard structural q*alpha envelope [kPa*deg]
    aero_induced_drag_factor: float = 1.0      # Induced-drag bleed factor for aero lift [-]

    # 5. Zero-extra-state tail-controlled non-minimum-phase RHP zero (Yanushevsky Eq. 5.96)
    use_airframe_rhp_zero: bool = False
    omega_z_ref_rad_s: float = 25.0            # RHP zero frequency at q_ref_pa [rad/s]
    q_ref_pa: float = 100_000.0                # Reference dynamic pressure for omega_z scaling [Pa]
    omega_z_min_rad_s: float = 8.0             # Lower clamp on omega_z(q) [rad/s]

    @property
    def effective_nozzle_exit_area_m2(self) -> float:
        """Nozzle exit area A_e [m^2] for T(h) = T_vac - p_a(h) * A_e."""
        if self.nozzle_exit_area_m2 > 0.0:
            return self.nozzle_exit_area_m2
        frac = max(0.0, min(1.0, self.sea_level_thrust_frac))
        return (1.0 - frac) * max(self.max_midcourse_thrust_N, 0.0) / 101_325.0

    @property
    def mass_depletion_active(self) -> bool:
        if self.track_propellant_mass is not None:
            return self.track_propellant_mass
        return self.enforce_propellant_budget or (self.propulsion_model == "force_mass")

    @property
    def budget_mode_label(self) -> str:
        if self.enforce_propellant_budget:
            if self.mass_depletion_active:
                return "FINITE_BUDGET"
            return "FINITE_BUDGET (CONST_MASS_EOM)"
        if self.mass_depletion_active:
            return "UNLIMITED_CUTOFF_OFF (MASS_DEPLETING)"
        return "CONSTANT_MASS_UNLIMITED"


@dataclass
class GuidanceConfig:
    """Parameters for midcourse PREDICT+LAMBERT and terminal guidance laws."""

    law: GuidanceLawName = "yanushevsky_cubic"
    cubic_formulation: CubicFormulationName = "cartesian_component"
    guidance_dt: float = 0.01       # Fixed flight-computer guidance update period [s] (100 Hz)
    N: float = 12.5                 # Effective navigation ratio (default 12-13)
    N1: float = 1.5e12              # Cubic LOS-rate gain
    auto_tune_N1: bool = True       # Tune N1 from handover LOS rate if desired
    N1_budget_g: float = 4.0        # Target cubic accel contribution at handover [g]
    N2_high: float = 1.5            # Trajectory shaping gain when sign(lam*lam_dot)<=0
    N2_low: float = 0.5             # Trajectory shaping gain when sign(lam*lam_dot)>0
    N3_high: float = 1.8            # Switching accel comp gain when sign(a_Tt*lam_dot)>0
    N3_low: float = 0.2             # Switching accel comp gain when sign(a_Tt*lam_dot)<=0
    k1: float = 2.5                 # Axial cubic target acceleration gain, strictly > 1
    k2: float = 0.70                # Rendezvous range-rate damping gain [1/s]
    k3: float = 0.1225              # Rendezvous range stiffness gain [1/s^2]
    rendezvous_standoff_m: float = 500.0
    rendezvous_N2: float = 0.0
    rendezvous_pos_tol_m: float = 2.0      # Capture position tolerance r_f <= tol [m]
    rendezvous_vel_tol_mps: float = 1.0    # Capture relative speed tolerance [m/s]
    rendezvous_dwell_s: float = 2.0        # Required hold time inside tolerances [s]
    rendezvous_los_unit: FloatArray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    midcourse_enabled: bool = True
    midcourse_dv_cutoff: float = 55.0   # Residual delta-V cutoff [m/s]
    terminal_handover_tgo: float = 12.0 # Force terminal handover below t_go [s]
    midcourse_update_dt: float = 0.1    # PIP/Lambert recompute interval [s]
    lambert_method: LambertMethodName = "universal"
    pip_dt: float = 0.05


@dataclass
class SeekerCameraConfig:
    """Single-FOV staring EO/IR seeker parameters (fixed 155 urad IFOV, 512x480 FPA)."""

    enabled: bool = True
    allow_on_pad: bool = False               # Shroud/cap closed on pad unless explicitly opened
    pre_slewed_at_init: bool = False         # Optional initial condition for an already open camera
    ifov_rad: float = 155.0e-6               # Fixed instantaneous FOV per pixel [rad/px] (155 urad)
    fov_deg: float | None = None             # Optional horizontal FOV override [deg]; None => ifov_rad * detector_width_px
    gimbal_pitch_limit_deg: float = 70.0     # Inner joint, positive towards body up (FOR unchanged)
    gimbal_yaw_limit_deg: float = 50.0       # Outer joint, positive towards body right (FOR unchanged)
    gimbal_slew_rate_deg_s: float = 90.0     # Independent speed limit for each joint [deg/s]
    gimbal_accel_deg_s2: float = 900.0       # Illustrative 0.10 s ramp to 90 deg/s, also used for braking
    detector_width_px: int = 512             # Focal-plane array horizontal pixels
    detector_height_px: int = 480            # Focal-plane array vertical pixels (sets vertical FOV!)
    psf_sigma_rad: float = 1.5e-4            # Optical point-spread function 1-sigma [rad]
    exposure_time_s: float = 0.005           # Detector integration / exposure time [s]
    exposure_ref_s: float = 0.005            # Reference exposure for detector NEF calibration [s]
    emissivity: float = 0.85                 # Effective target thermal emissivity [-]
    radiative_power_frac: float = 0.08       # Bolometric fraction of aero drag power radiated
    temp_ambient_k: float = 285.0            # Ambient unheated body temperature [K]
    temp_clamp_k: float = 6800.0             # Upper radiometric model clamp [K]
    ir_band: Literal["MWIR", "LWIR"] = "MWIR"  # 3–5 or 8–12 micrometres
    sky_temp_k: float = 250.0
    earth_temp_k: float = 280.0
    dome_emissivity: float = 0.05
    dome_recovery_factor: float = 0.85       # 0 for a window held at ambient
    dome_time_constant_s: float = 8.0        # First-order window heating and cooling
    dome_nuc_fraction: float = 0.0005        # RMS residual after nonuniformity correction
    effective_aperture_m2: float = 0.001     # Collecting area including throughput and QE
    detector_bits: int = 14
    full_well_e: float = 1.0e7              # Charge capacity per pixel [electrons]
    auto_exposure: bool = True              # Reserve half the well for scene contrast
    min_exposure_s: float = 1.0e-7
    background_flux_w_m2: float = 1.0e-11    # Residual background noise floor [W/m^2]
    detector_nef_w_m2: float = 2.0e-11       # Detector noise-equivalent flux at exposure_ref_s [W/m^2]
    ir_detect_snr_db: float = 12.0           # Minimum SNR [dB] for passive IR detection
    ir_stale_timeout_s: float = 0.25         # Max passive IR observation age for active IR badge [s]
    atmo_extinction_km: float = 120.0        # Scale length for low-altitude path attenuation [km]
    low_alt_extinction_per_km: float = 0.1   # Extra sea-level optical depth per km
    wake_length_radii: float = 20.0          # Illustrative trailing thermal emission
    wake_flux_fraction: float = 0.04         # Fraction in the wake at high temperature
    use_passive_ir_measurement: bool = False # Fuse bearings with radar whenever both are available

    @property
    def effective_fov_rad(self) -> float:
        """Single fixed horizontal FOV [rad]."""
        det_w = max(int(self.detector_width_px), 8)
        if self.fov_deg is not None:
            return math.radians(max(self.fov_deg, 0.05))
        return max(self.ifov_rad, 1e-7) * det_w

    @property
    def effective_fov_deg(self) -> float:
        """Single fixed horizontal FOV [deg] (default 512 * 155 urad ~= 4.547 deg)."""
        return math.degrees(self.effective_fov_rad)

    @property
    def effective_fov_v_deg(self) -> float:
        """Single fixed vertical FOV [deg] derived from FPA aspect ratio (default ~= 4.263 deg)."""
        det_w = max(int(self.detector_width_px), 8)
        det_h = max(int(self.detector_height_px), 8)
        ty = math.tan(0.5 * self.effective_fov_rad) * det_h / det_w
        return math.degrees(2.0 * math.atan(ty))

    @property
    def effective_ifov_rad(self) -> float:
        """Instantaneous FOV per pixel [rad/px] (fixed 155 urad unless fov_deg is overridden)."""
        if self.fov_deg is None:
            return max(self.ifov_rad, 1e-7)
        det_w = max(int(self.detector_width_px), 8)
        return self.effective_fov_rad / det_w


@dataclass
class EKFConfig:
    """7-state Zarchan-style ballistic asteroid EKF and sensor configuration."""

    ts: float = 0.05                # Measurement sampling interval [s]
    sensor_mode: SensorModeName = "isotropic"
    sigma_pos: float = 10.0         # Standalone radar position noise 1-sigma [m]
    sigma_seeker_pos: float = 0.5   # Seeker range floor noise 1-sigma [m]
    sigma_seeker_angle: float = 3.0e-5  # Seeker angular noise 1-sigma [rad]
    radar_range_sigma_m: float = 12.0   # Radar line-of-sight range noise [m]
    radar_angle_sigma_rad: float = 4.0e-4  # Radar cross-LOS angular noise [rad]
    optical_switch_range_m: float = 60_000.0  # Range below which optical/lidar seeker activates
    optical_angle_sigma_rad: float = 2.5e-5   # Optical seeker angular noise [rad]
    allow_seeker_on_pad: bool = False         # Onboard Hunter optical/lidar seeker off while on pad
    ground_radar_enabled: bool = True         # Disable for onboard-only experiments
    radar_cutoff_range_m: float = 0.0         # If > 0 in Radar+IR mode, cut off ground radar below this range [m] -> IR-only gimbal+pixel guidance
    ground_radar_offset_m: tuple[float, float, float] | None = None  # Explicit station (x,y,alt); None => pad site
    track_coast_timeout_s: float = 0.25       # Obs age above which track enters COASTING_PREDICTION [s]
    track_loss_timeout_s: float = 1.50        # Obs age above which confirmed track becomes TRACK_LOST [s]
    measurement_dropout_prob: float = 0.0     # Random scan dropout probability [0, 1)
    measurement_delay_s: float = 0.0          # Optional measurement latency [s]
    use_range_dependent_noise: bool = True
    q_beta: float = 1.0e5           # Continuous beta spectral density [(kg/m^2)^2/s]
    beta_init: float = 6000.0       # Initial beta estimate (3x true) [kg/m^2]
    beta_min: float = 10.0          # Physical lower clamp [kg/m^2]
    beta_max: float = 1.0e6         # Physical upper clamp [kg/m^2]
    p0_pos: float = 100.0**2        # Initial position variance [m^2]
    p0_vel: float = 50.0**2         # Initial velocity variance [(m/s)^2]
    p0_beta: float = 5000.0**2      # Initial ballistic coeff variance [(kg/m^2)^2]
    seed: int = 42


@dataclass
class SimConfig:
    """Top-level simulator configuration aggregating all subsystems."""

    mode: SimMode = "intercept"
    state_source: StateSource = "ideal_state"
    scenario_preset: ScenarioPreset = "upper_atmo"
    t_intercept_nominal: float = 30.0
    t_max: float = 45.0
    target_intercept_alt_m: float | None = None
    fixed_asteroid_orbit: bool = False  # If True, asteroid IC ignores target_alt / pad
    fixed_start_downrange_km: float = -220.0
    kv_launch_alt_m: float = 55_000.0
    kv_downrange_offset_m: float = 140_000.0
    kv_crossrange_offset_m: float = 25_000.0
    kv_launch_from_rest: bool = False
    kv_rail_speed_mps: float = 60.0     # Rail exit speed at t=0 (0.0 = true rest)
    kv_midcourse_dv_error_mps: float = 1200.0
    rendezvous_init_range_m: float = 3000.0
    rendezvous_init_closing_mps: float = 450.0
    rendezvous_init_lateral_vel_mps: float = 80.0
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    nominal_physics: PhysicsConfig | None = None  # Flight-computer assumed env (None => nominal density_scale=1.0)
    asteroid: AsteroidConfig = field(default_factory=AsteroidConfig)
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    guidance: GuidanceConfig = field(default_factory=GuidanceConfig)
    ekf: EKFConfig = field(default_factory=EKFConfig)
    seeker: SeekerCameraConfig = field(default_factory=SeekerCameraConfig)
    kv_launch_angle_deg: int = 90

    def active_models_summary(self) -> dict[str, str]:
        """Explicit provenance record of active physics, propulsion, guidance, and nav models."""
        return {
            "preset": self.scenario_preset,
            "launch_angle_deg": str(self.kv_launch_angle_deg) if self.kv_launch_from_rest else "staged",
            "mode": self.mode,
            "state_source": self.state_source,
            "sensor_mode": self.ekf.sensor_mode if self.state_source == "ekf" else "none_ideal_truth",
            "ir_band": self.seeker.ir_band,
            "ground_radar": "on" if self.state_source == "ekf" and self.ekf.ground_radar_enabled else "off",
            "attitude": "rate_limited_boost_and_divert" if self.vehicle.enforce_tvc_slew else "velocity_aligned",
            "optical_measurement": (
                "off" if self.state_source != "ekf" or self.ekf.sensor_mode != "radar_optical"
                else "passive_bearing" if self.seeker.use_passive_ir_measurement else "active_lidar"
            ),
            "atmosphere": self.physics.atmosphere_model,
            "propulsion": self.vehicle.propulsion_model,
            "budget_mode": self.vehicle.budget_mode_label,
            "guidance_law": self.guidance.law,
            "cubic_formulation": self.guidance.cubic_formulation,
            "nav_ownship": "perfect_truth_r_m_v_m_body_axis",
            "earth_rotation": "on" if self.physics.earth_rotation_enabled else "off",
            "wind": "on" if self.physics.wind_enabled else "off",
            "asteroid_drag": "on" if self.asteroid.drag_enabled else "off",
            "asteroid_ablation": "on" if self.asteroid.ablation_enabled else "off",
            "asteroid_beta_source": self.asteroid.beta_source_label,
        }

    def get_onboard_physics(self) -> PhysicsConfig:
        """Return the environment model assumed by onboard guidance/EKF (no truth leakage)."""
        if self.nominal_physics is not None:
            return self.nominal_physics
        p = self.physics
        return PhysicsConfig(
            mu=p.mu,
            r_earth=p.r_earth,
            rho0=p.rho0,
            h_scale=p.h_scale,
            atmosphere_model=p.atmosphere_model,
            density_scale=1.0,  # Onboard model never knows true random density perturbation
            earth_rotation_enabled=p.earth_rotation_enabled,
            wind_enabled=p.wind_enabled,
            wind_peak_mps=p.wind_peak_mps,
            dt_coarse=p.dt_coarse,
            dt_fine=p.dt_fine,
            t_go_refine=p.t_go_refine,
            kv_drag_enabled=p.kv_drag_enabled,
            kv_beta=p.kv_beta,
        )

    @property
    def contact_radius_m(self) -> float | None:
        """Combined physical contact radius (asteroid + KV), or None if unmodeled."""
        r_sum = self.asteroid.radius_m + max(self.vehicle.kv_radius_m, 0.0)
        return r_sum if r_sum > 0.0 else None

    @property
    def corridor_alt_km(self) -> tuple[float, float]:
        """Target intercept altitude corridor [km] for plotting and visualization."""
        tgt = self.target_intercept_alt_m
        if (tgt is not None and tgt <= 30_000.0) or self.scenario_preset == "sea_level":
            return (10.0, 15.0)
        return (80.0, 120.0)


def build_default_intercept_config(
    law: GuidanceLawName = "yanushevsky_cubic",
    state_source: StateSource = "ideal_state",
    axial_control: bool = False,
) -> SimConfig:
    """Build the default upper-atmosphere (80-120 km) asteroid intercept config."""
    return SimConfig(
        mode="intercept",
        state_source=state_source,
        scenario_preset="upper_atmo",
        t_intercept_nominal=30.0,
        t_max=45.0,
        target_intercept_alt_m=None,
        physics=PhysicsConfig(atmosphere_model="exponential"),
        asteroid=AsteroidConfig(),
        vehicle=VehicleConfig(axial_control=axial_control),
        guidance=GuidanceConfig(
            law=law,
            N=12.5,
            N1=1.5e12,
            auto_tune_N1=True,
            N1_budget_g=4.0,
            midcourse_enabled=True,
        ),
        ekf=EKFConfig(),
    )


def build_sea_level_intercept_config(
    law: GuidanceLawName = "yanushevsky_cubic",
    state_source: StateSource = "ideal_state",
    launch_x_km: float = 22.0,
    launch_y_km: float = 6.0,
    launch_alt_km: float = 0.0,
    intercept_alt_km: float = 12.5,
    asteroid_speed_mps: float = 12_000.0,
    asteroid_h0_km: float = 120.0,
    asteroid_gamma_deg: float = -25.0,
    asteroid_beta: float = 6000.0,
    axial_control: bool = False,
    atmosphere_model: AtmosphereModelName = "us76",
    fixed_asteroid_orbit: bool = False,
    propulsion_model: PropulsionModelName = "ideal_accel",
    launch_angle_deg: int = 90,
) -> SimConfig:
    """Build a sea-level Asteroid Hunter launch -> low-altitude (10-15 km) intercept config."""
    if launch_angle_deg not in LAUNCH_ANGLES_DEG:
        raise ValueError(f"Launch elevation must be one of {LAUNCH_ANGLES_DEG} degrees")
    v_vert = max(abs(asteroid_speed_mps * math.sin(math.radians(asteroid_gamma_deg))), 300.0)
    default_t_max = max(80.0, 2.2 * (asteroid_h0_km * 1e3) / v_vert + 25.0)
    return SimConfig(
        mode="intercept",
        state_source=state_source,
        scenario_preset="sea_level",
        t_intercept_nominal=25.0,
        t_max=default_t_max,
        target_intercept_alt_m=intercept_alt_km * 1e3,
        fixed_asteroid_orbit=fixed_asteroid_orbit,
        fixed_start_downrange_km=-220.0,
        kv_launch_alt_m=launch_alt_km * 1e3,
        kv_downrange_offset_m=launch_x_km * 1e3,
        kv_crossrange_offset_m=launch_y_km * 1e3,
        kv_launch_from_rest=True,
        kv_launch_angle_deg=launch_angle_deg,
        # Physical launches start on the pad. Preserve the idealized rail-exit benchmark.
        kv_rail_speed_mps=0.0 if propulsion_model == "force_mass" else 60.0,
        physics=PhysicsConfig(
            atmosphere_model=atmosphere_model,
            kv_drag_enabled=True,
            kv_beta=35_000.0,
        ),
        asteroid=AsteroidConfig(
            h0=asteroid_h0_km * 1e3,
            v0=asteroid_speed_mps,
            gamma_deg=asteroid_gamma_deg,
            azimuth_deg=8.0,
            beta_true=asteroid_beta,
            diameter_m=5.0,
            material="stony",
            drag_enabled=True,
        ),
        vehicle=VehicleConfig(
            propulsion_model=propulsion_model,
            tau_seeker=0.1,
            omega_m=20.0,
            zeta=0.7,
            a_lat_max_g=25.0,
            a_axial_max_g=5.0,
            a_midcourse_g=28.0,
            axial_control=axial_control,
            enforce_tvc_slew=(propulsion_model == "force_mass"),
            enforce_structural_g_limits=(propulsion_model == "force_mass"),
            use_mach_aero=(propulsion_model == "force_mass"),
            use_altitude_thrust=(propulsion_model == "force_mass"),
            max_midcourse_thrust_N=215_000.0,
            max_lateral_thrust_N=95_000.0,
            max_axial_thrust_N=20_000.0,
            kv_radius_m=0.5,
            kv_ref_area_m2=0.08,
            kv_cd=0.25,
            use_mass_dependent_drag=(propulsion_model == "force_mass"),
            enforce_propellant_budget=True,
            dry_mass_kg=120.0,
            propellant_mass_kg=650.0,
            isp_s=300.0,
            max_burn_time_s=45.0,
        ),
        guidance=GuidanceConfig(
            law=law,
            N=4.0 if law == "apn" else 12.5,
            N1=1.5e12,
            auto_tune_N1=True,
            N1_budget_g=4.0,
            N2_high=1.25,
            N2_low=0.75,
            N3_high=1.15,
            N3_low=0.85,
            midcourse_enabled=True,
            midcourse_dv_cutoff=25.0,
            terminal_handover_tgo=4.5,
            midcourse_update_dt=0.1,
            lambert_method="universal",
            pip_dt=0.05,
        ),
        ekf=EKFConfig(
            ts=0.05,
            sensor_mode="radar_optical",
            sigma_pos=10.0,
            sigma_seeker_pos=0.5,
            sigma_seeker_angle=3.0e-5,
            use_range_dependent_noise=True,
            q_beta=2.0e5,
            beta_init=12_000.0,
        ),
    )


def build_gui_startup_config() -> SimConfig:
    """Start with ground radar + passive IR, handing over to IR-only gimbal+pixel guidance at 25 km."""
    cfg = build_sea_level_intercept_config(law="apn", state_source="ekf", propulsion_model="force_mass")
    cfg.ekf.ground_radar_enabled = True
    cfg.seeker.use_passive_ir_measurement = True
    cfg.ekf.radar_cutoff_range_m = 25_000.0
    return cfg


def build_default_rendezvous_config(
    state_source: StateSource = "ideal_state",
) -> SimConfig:
    """Build the default soft-capture conditional rendezvous configuration."""
    return SimConfig(
        mode="rendezvous",
        state_source=state_source,
        scenario_preset="rendezvous",
        t_intercept_nominal=30.0,
        t_max=34.0,
        rendezvous_init_closing_mps=350.0,
        physics=PhysicsConfig(atmosphere_model="exponential"),
        asteroid=AsteroidConfig(
            h0=200_000.0,
            v0=15_000.0,
            gamma_deg=-15.0,
            azimuth_deg=8.0,
            beta_true=2000.0,
        ),
        vehicle=VehicleConfig(
            tau_seeker=0.1,
            omega_m=20.0,
            zeta=0.7,
            a_lat_max_g=15.0,
            a_axial_max_g=4.0,
            axial_control=True,
        ),
        guidance=GuidanceConfig(
            law="rendezvous",
            N=12.5,
            N1=1.0e6,
            auto_tune_N1=False,
            k2=0.85,
            k3=0.145,
            rendezvous_standoff_m=500.0,
            rendezvous_N2=0.0,
            rendezvous_pos_tol_m=2.0,
            rendezvous_vel_tol_mps=1.0,
            rendezvous_dwell_s=2.0,
            rendezvous_los_unit=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            midcourse_enabled=False,
        ),
        ekf=EKFConfig(),
    )


def find_intercept_time_for_altitude(
    r_t0: FloatArray,
    v_t0: FloatArray,
    beta_t: float,
    target_alt_m: float,
    physics_cfg: PhysicsConfig,
    drag_enabled: bool = True,
    dt: float = 0.05,
    t_limit: float = 180.0,
) -> tuple[bool, float, FloatArray, FloatArray]:
    """Propagate asteroid forward until it crosses ``target_alt_m``.

    Returns:
        Tuple ``(reached, t_hit, r_hit, v_hit)``. If the asteroid never reaches
        ``target_alt_m`` within ``t_limit`` (e.g., hyperbolic flyby skipping out
        of the atmosphere), ``reached`` is ``False`` so callers never mistake
        the search timeout for an actual altitude crossing.
    """
    from physics import rk4_step_body_scalars

    mu = physics_cfg.mu
    r_e = physics_cfg.r_earth
    rho0 = physics_cfg.rho0
    hs = physics_cfg.h_scale
    use_us76 = physics_cfg.atmosphere_model == "us76"
    d_scale = physics_cfg.density_scale
    rot = physics_cfg.earth_rotation_enabled
    wind = physics_cfg.wind_enabled
    w_peak = physics_cfg.wind_peak_mps

    rx, ry, rz = float(r_t0[0]), float(r_t0[1]), float(r_t0[2])
    vx, vy, vz = float(v_t0[0]), float(v_t0[1]), float(v_t0[2])

    t = 0.0
    prev_alt = math.sqrt(rx * rx + ry * ry + rz * rz) - r_e
    if prev_alt <= target_alt_m:
        return True, 0.0, r_t0.copy(), v_t0.copy()

    while t < t_limit:
        prx, pry, prz = rx, ry, rz
        pvx, pvy, pvz = vx, vy, vz
        rx, ry, rz, vx, vy, vz = rk4_step_body_scalars(
            rx, ry, rz, vx, vy, vz, beta_t, dt, mu, r_e, rho0, hs, drag_enabled,
            use_us76=use_us76, density_scale=d_scale,
            earth_rotation=rot, wind_enabled=wind, wind_peak_mps=w_peak,
        )
        t_next = t + dt
        alt = math.sqrt(rx * rx + ry * ry + rz * rz) - r_e
        if alt <= target_alt_m:
            denom = prev_alt - alt
            alpha = (prev_alt - target_alt_m) / denom if abs(denom) > 1e-12 else 1.0
            alpha = max(0.0, min(1.0, alpha))
            t_hit = t + alpha * dt
            r_hit = np.array([
                prx + alpha * (rx - prx),
                pry + alpha * (ry - pry),
                prz + alpha * (rz - prz),
            ], dtype=np.float64)
            v_hit = np.array([
                pvx + alpha * (vx - pvx),
                pvy + alpha * (vy - pvy),
                pvz + alpha * (vz - pvz),
            ], dtype=np.float64)
            return True, t_hit, r_hit, v_hit
        prev_alt = alt
        t = t_next

    return (
        False,
        t,
        np.array([rx, ry, rz], dtype=np.float64),
        np.array([vx, vy, vz], dtype=np.float64),
    )


def launch_pad_position(cfg: SimConfig, *, current_pad: FloatArray | None = None) -> FloatArray:
    """Rail exit in ECI. Keep the current ground coordinates on a rotating pad."""
    if current_pad is None:
        x, y = cfg.kv_downrange_offset_m, cfg.kv_crossrange_offset_m
    else:
        x, y = current_pad[:2]
    alt = cfg.kv_launch_alt_m
    if cfg.kv_launch_from_rest:
        clearance = cfg.vehicle.horizontal_clearance_m * math.cos(math.radians(cfg.kv_launch_angle_deg))
        alt = max(alt, max(0.0, cfg.vehicle.kv_radius_m) + max(0.0, clearance))
    radius = cfg.physics.r_earth + alt
    return np.array([x, y, math.sqrt(max(radius * radius - x * x - y * y, 1.0))])


def launch_rail_axis(cfg: SimConfig, r_pad: FloatArray) -> FloatArray:
    """Unit rail direction, pitched toward the scenario center (X=Y=0)."""
    up = r_pad / float(np.linalg.norm(r_pad))
    if cfg.kv_launch_angle_deg == 90:
        return up
    x, y, z = up
    h = math.hypot(x, y)
    if h > 1e-12:
        # Normalized projection of +Z onto the local tangent plane.
        forward = np.array([-x * z / h, -y * z / h, h])
    else:
        # At the center, face up the asteroid's incoming ground track.
        az = math.radians(cfg.asteroid.azimuth_deg)
        forward = np.array([-math.cos(az), -math.sin(az), 0.0])
    if cfg.kv_launch_angle_deg == 0:
        return forward
    if cfg.kv_launch_angle_deg == 45:
        return (up + forward) / math.sqrt(2.0)
    raise ValueError(f"Launch elevation must be one of {LAUNCH_ANGLES_DEG} degrees")


def launch_pad_velocity(cfg: SimConfig, r_pad: FloatArray) -> FloatArray:
    """Inertial velocity of a stationary point on the launch pad."""
    if cfg.physics.earth_rotation_enabled:
        return np.array([-OMEGA_EARTH * r_pad[1], OMEGA_EARTH * r_pad[0], 0.0])
    return np.zeros(3)


def launch_rail_velocity(cfg: SimConfig, r_pad: FloatArray) -> FloatArray:
    """Apply the selected exit speed relative to the pad."""
    return launch_pad_velocity(cfg, r_pad) + cfg.kv_rail_speed_mps * launch_rail_axis(cfg, r_pad)


def build_initial_states(
    cfg: SimConfig,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Construct reproducible ECI ``float64`` initial states for target and KV.

    Supports two geometry modes:
      - **Centered training mode** (``fixed_asteroid_orbit=False``, default):
        rotates the asteroid entry point so the nominal crossing of
        ``target_intercept_alt_m`` lands near local origin ``(X=0, Y=0)``.
      - **Fixed-orbit mode** (``fixed_asteroid_orbit=True``): asteroid initial
        position/velocity depend *only* on ``cfg.asteroid`` and
        ``cfg.fixed_start_downrange_km``; changing ``target_intercept_alt_m``
        or the launch pad never alters the asteroid's initial state.
    """
    from guidance import lambert_solve_universal, predict_pip

    r_e = cfg.physics.r_earth
    h0 = cfg.asteroid.h0
    v0 = cfg.asteroid.v0
    gamma = math.radians(cfg.asteroid.gamma_deg)
    az = math.radians(cfg.asteroid.azimuth_deg)
    ux = math.cos(az)
    uy = math.sin(az)
    r0_mag = r_e + h0
    beta_eff = cfg.asteroid.effective_beta

    if cfg.fixed_asteroid_orbit:
        # Fixed asteroid trajectory completely independent of target_alt or launch pad
        d_theta = abs(cfg.fixed_start_downrange_km * 1e3) / r0_mag
        sin_th = math.sin(d_theta)
        cos_th = math.cos(d_theta)
        r_hat = np.array([-ux * sin_th, -uy * sin_th, cos_th], dtype=np.float64)
        h_hat = np.array([ux * cos_th, uy * cos_th, sin_th], dtype=np.float64)
        r_t0 = r0_mag * r_hat
        v_t0 = (v0 * math.cos(gamma)) * h_hat + (v0 * math.sin(gamma)) * r_hat

        if cfg.target_intercept_alt_m is not None and cfg.mode == "intercept":
            eff_target_alt = cfg.target_intercept_alt_m
            if h0 <= eff_target_alt + 500.0:
                eff_target_alt = max(1_000.0, h0 * 0.45)
            reached, t_hit, _, _ = find_intercept_time_for_altitude(
                r_t0=r_t0,
                v_t0=v_t0,
                beta_t=beta_eff,
                target_alt_m=eff_target_alt,
                physics_cfg=cfg.physics,
                drag_enabled=cfg.asteroid.drag_enabled,
            )
            if reached and t_hit > 1.0:
                cfg.t_intercept_nominal = t_hit
    else:
        if cfg.target_intercept_alt_m is not None and cfg.mode == "intercept":
            eff_target_alt = cfg.target_intercept_alt_m
            if h0 <= eff_target_alt + 500.0:
                eff_target_alt = max(1_000.0, h0 * 0.45)
            r_trial = np.array([0.0, 0.0, r0_mag], dtype=np.float64)
            h_trial = np.array([ux, uy, 0.0], dtype=np.float64)
            v_trial = (
                (v0 * math.cos(gamma)) * h_trial
                + (v0 * math.sin(gamma)) * np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
            reached, t_hit, r_hit_trial, _ = find_intercept_time_for_altitude(
                r_t0=r_trial,
                v_t0=v_trial,
                beta_t=beta_eff,
                target_alt_m=eff_target_alt,
                physics_cfg=cfg.physics,
                drag_enabled=cfg.asteroid.drag_enabled,
            )
            if reached and t_hit > 1.0:
                r_hit_unit = r_hit_trial / max(float(np.linalg.norm(r_hit_trial)), 1.0)
                d_theta = math.acos(max(-1.0, min(1.0, float(r_hit_unit[2]))))
                cfg.t_intercept_nominal = t_hit
            else:
                # Target altitude not reached (e.g. shallow skip-out): keep nominal horizon
                v_h0 = v0 * math.cos(gamma)
                d_theta = (v_h0 * cfg.t_intercept_nominal) / (r_e + 0.5 * h0)
        else:
            t_nom = cfg.t_intercept_nominal
            v_h0 = v0 * math.cos(gamma)
            d_theta = (v_h0 * t_nom) / (r_e + 0.5 * (h0 + 95_000.0))

        sin_th = math.sin(d_theta)
        cos_th = math.cos(d_theta)
        r_hat = np.array([-ux * sin_th, -uy * sin_th, cos_th], dtype=np.float64)
        h_hat = np.array([ux * cos_th, uy * cos_th, sin_th], dtype=np.float64)
        r_t0 = r0_mag * r_hat
        v_t0 = (v0 * math.cos(gamma)) * h_hat + (v0 * math.sin(gamma)) * r_hat

    t_nom = cfg.t_intercept_nominal
    r_pip, _ = predict_pip(
        r_t=r_t0,
        v_t=v_t0,
        beta_t=beta_eff,
        t_current=0.0,
        t_f=t_nom,
        physics_cfg=cfg.physics,
        dt_pred=0.05,
        drag_enabled=cfg.asteroid.drag_enabled,
    )

    if cfg.mode == "rendezvous":
        lam0 = np.asarray(cfg.guidance.rendezvous_los_unit, dtype=np.float64)
        lam0 = lam0 / np.linalg.norm(lam0)
        r_f0 = r_t0 - cfg.guidance.rendezvous_standoff_m * lam0
        r_m0 = r_f0 - cfg.rendezvous_init_range_m * lam0
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(np.dot(ref, lam0))) > 0.9:
            ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        lat_dir = np.cross(lam0, ref)
        lat_dir = lat_dir / np.linalg.norm(lat_dir)
        v_m0 = (
            v_t0
            + cfg.rendezvous_init_closing_mps * lam0
            + cfg.rendezvous_init_lateral_vel_mps * lat_dir
        )
        return r_t0, v_t0, r_m0, v_m0

    if cfg.kv_launch_from_rest:
        r_m0 = launch_pad_position(cfg)
        v_m0 = launch_rail_velocity(cfg, r_m0)
        return r_t0, v_t0, r_m0, v_m0

    # Upper-atmosphere exoatmospheric KV staging
    pip_dir = r_pip / np.linalg.norm(r_pip)
    east = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float64), pip_dir)
    if np.linalg.norm(east) < 1e-6:
        east = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        east = east / np.linalg.norm(east)
    north = np.cross(pip_dir, east)
    north = north / np.linalg.norm(north)

    r_m0_raw = (
        (r_e + cfg.kv_launch_alt_m) * pip_dir
        + cfg.kv_downrange_offset_m * east
        + cfg.kv_crossrange_offset_m * north
    )
    r_m0 = (r_e + cfg.kv_launch_alt_m) * (r_m0_raw / np.linalg.norm(r_m0_raw))

    v_req0, _ = lambert_solve_universal(r_m0, r_pip, t_nom, mu=cfg.physics.mu)
    req_norm = float(np.linalg.norm(v_req0))
    v_dir = v_req0 / max(req_norm, 1.0)
    err_lat = np.cross(v_dir, north)
    err_lat = err_lat / max(float(np.linalg.norm(err_lat)), 1e-12)
    dv_err = (
        -0.85 * cfg.kv_midcourse_dv_error_mps * v_dir
        + 0.526 * cfg.kv_midcourse_dv_error_mps * err_lat
    )
    v_m0 = v_req0 + dv_err

    return r_t0, v_t0, r_m0, v_m0
