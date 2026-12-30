"""Asteroid Hunter spacecraft TVC flight control system, force-mass propulsion, and burnout.

Supports both:
  - ``ideal_accel`` mode: acceleration-bounded ideal thrust source
  - ``force_mass`` mode: physical Newton thrust divided by instantaneous vehicle
    mass ``m(t)`` with Tsiolkovsky mass depletion, impulse tracking, and
    exact sub-step burnout / max-burn-time splitting
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from config import G0, VehicleConfig
from physics import (
    BodyTurn,
    propulsion_limits,
    clamp_cone_scalars,
    clamp_physical_thrust_scalars_checked,
    hybrid_aero_maneuver_max_scalars,
)

FloatArray = NDArray[np.float64]
BurnoutReason = Literal["NONE", "PROPELLANT_DEPLETED", "MAX_BURN_TIME"]


class HunterVehicleDynamics:
    """State container, propulsion budget, and saturation logic for the Asteroid Hunter FCS."""

    def __init__(self, cfg: VehicleConfig) -> None:
        self.cfg = cfg
        self.a_lat_max: float = cfg.a_lat_max_g * G0
        self.a_axial_max: float = cfg.a_axial_max_g * G0
        self.a_midcourse_max: float = cfg.a_midcourse_g * G0
        self.tvc_slew_rad: float = math.radians(cfg.tvc_slew_limit_deg)
        self.tvc_slew_rate_rad_s: float = math.radians(cfg.tvc_slew_rate_deg_s)

        # 9 internal FCS states (float64)
        self.a_f: FloatArray = np.zeros(3, dtype=np.float64)
        self.a_act: FloatArray = np.zeros(3, dtype=np.float64)
        self.j_act: FloatArray = np.zeros(3, dtype=np.float64)

        # TVC nozzle state & constraint audit telemetry
        self.body_axis: FloatArray | None = None
        self.boost_target: FloatArray | None = None
        self.nozzle_dir: FloatArray | None = None
        self.nozzle_angle_deg: float = 0.0
        self.max_observed_slew_rate_deg_s: float = 0.0
        self.infeasible_cmd_count: int = 0
        self.last_cmd_infeasible: bool = False

        # Cumulative budgets
        self.delta_v_cmd: float = 0.0
        self.delta_v_actual: float = 0.0
        self.total_impulse_Ns: float = 0.0

        # Mass, propellant, staging & burn-time state
        self.propellant_remaining_kg: float = cfg.propellant_mass_kg
        self.propellant_consumed_kg: float = 0.0
        self.stage_index: int = 1
        self.stage_separated: bool = False
        self.stage_separation_time_s: float = -1.0
        self.jettisoned_mass_kg: float = 0.0
        if cfg.staging_enabled:
            self.booster_prop_remaining_kg: float = min(
                max(0.0, cfg.booster_propellant_mass_kg), max(0.0, cfg.propellant_mass_kg)
            )
            self.kv_prop_remaining_kg: float = max(
                0.0, cfg.propellant_mass_kg - self.booster_prop_remaining_kg
            )
        else:
            self.booster_prop_remaining_kg = 0.0
            self.kv_prop_remaining_kg = cfg.propellant_mass_kg
        self.burn_time_s: float = 0.0
        self.engine_burnout: bool = False
        self.burnout_reason: BurnoutReason = "NONE"

        # Peak aerodynamic load telemetry on the KV itself
        self.max_q_dyn_pa: float = 0.0
        self.t_max_q_dyn_s: float = 0.0
        self.max_mach: float = 0.0
        self.max_aoa_deg = 0.0
        self.max_q_alpha_kpa_deg = 0.0

    def reset(self) -> None:
        """Reset FCS states, propellant mass, burn time, and telemetry accumulators."""
        self.a_f.fill(0.0)
        self.a_act.fill(0.0)
        self.j_act.fill(0.0)
        self.delta_v_cmd = 0.0
        self.delta_v_actual = 0.0
        self.total_impulse_Ns = 0.0
        self.propellant_remaining_kg = self.cfg.propellant_mass_kg
        self.propellant_consumed_kg = 0.0
        self.stage_index = 1
        self.stage_separated = False
        self.stage_separation_time_s = -1.0
        self.jettisoned_mass_kg = 0.0
        if self.cfg.staging_enabled:
            self.booster_prop_remaining_kg = min(
                max(0.0, self.cfg.booster_propellant_mass_kg), max(0.0, self.cfg.propellant_mass_kg)
            )
            self.kv_prop_remaining_kg = max(
                0.0, self.cfg.propellant_mass_kg - self.booster_prop_remaining_kg
            )
        else:
            self.booster_prop_remaining_kg = 0.0
            self.kv_prop_remaining_kg = self.cfg.propellant_mass_kg
        self.burn_time_s = 0.0
        self.engine_burnout = False
        self.burnout_reason = "NONE"
        self.max_q_dyn_pa = 0.0
        self.t_max_q_dyn_s = 0.0
        self.max_mach = 0.0
        self.max_aoa_deg = 0.0
        self.max_q_alpha_kpa_deg = 0.0
        self.body_axis = None
        self.boost_target = None
        self.nozzle_dir = None
        self.nozzle_angle_deg = 0.0
        self.max_observed_slew_rate_deg_s = 0.0
        self.infeasible_cmd_count = 0
        self.last_cmd_infeasible = False

    def init_nozzle_direction(self, body_nose_unit: FloatArray) -> None:
        """Align initial TVC nozzle unit vector with initial body nose axis."""
        nrm = float(np.linalg.norm(body_nose_unit))
        if nrm > 1e-12:
            self.nozzle_dir = (body_nose_unit / nrm).copy()
            self.body_axis = self.nozzle_dir.copy()

    def _turn(self, goal: FloatArray, authority: float = 1.0) -> BodyTurn:
        assert self.body_axis is not None
        return BodyTurn(
            self.body_axis, goal, self.cfg.attitude_time_constant_s,
            math.radians(self.cfg.attitude_rate_deg_s) * authority,
        )

    @property
    def boost_turn(self) -> BodyTurn | None:
        if not self.cfg.enforce_tvc_slew or self.boost_target is None or self.body_axis is None:
            return None
        # The booster cannot steer without thrust. Scale the kinematic rate
        # bound by the available thrust fraction at the start of this step.
        rated_accel = (
            self.cfg.max_midcourse_thrust_N / max(self.current_mass_kg, 1.0)
            if self.cfg.propulsion_model == "force_mass" else self.a_midcourse_max
        )
        fraction = min(1.0, float(np.linalg.norm(self.a_act)) / max(rated_accel, 1e-9))
        return self._turn(self.boost_target, fraction if self.propellant_available else 0.0)

    def attitude_turn(self, flight_direction: FloatArray) -> BodyTurn | None:
        """Predict the body motion used for incidence throughout a physics step."""
        if not self.cfg.enforce_tvc_slew or self.body_axis is None:
            return None
        return self.boost_turn or self._turn(flight_direction)

    @property
    def active_dry_mass_kg(self) -> float:
        if self.cfg.staging_enabled and self.stage_index == 1:
            return self.cfg.dry_mass_kg + max(0.0, self.cfg.booster_dry_mass_kg)
        return self.cfg.dry_mass_kg

    @property
    def active_ref_area_m2(self) -> float:
        if self.cfg.staging_enabled:
            return self.cfg.booster_ref_area_m2 if self.stage_index == 1 else self.cfg.kv_stage_ref_area_m2
        return self.cfg.kv_ref_area_m2

    @property
    def active_cd_area(self) -> float:
        return max(self.cfg.kv_cd * self.active_ref_area_m2, 1e-6)

    def separate_stage(self, t_now: float) -> bool:
        """Jettison stage-1 booster dry casing & any leftover booster fuel."""
        if (not self.cfg.staging_enabled) or self.stage_index != 1:
            return False
        self.jettisoned_mass_kg = max(0.0, self.cfg.booster_dry_mass_kg) + max(0.0, self.booster_prop_remaining_kg)
        self.booster_prop_remaining_kg = 0.0
        self.propellant_remaining_kg = max(0.0, self.kv_prop_remaining_kg)
        self.stage_index = 2
        self.stage_separated = True
        self.stage_separation_time_s = t_now
        return True

    @property
    def current_mass_kg(self) -> float:
        if self.cfg.mass_depletion_active:
            return self.active_dry_mass_kg + max(self.propellant_remaining_kg, 0.0)
        if self.cfg.staging_enabled and self.stage_index == 2:
            return self.active_dry_mass_kg + max(self.kv_prop_remaining_kg, 0.0)
        return self.active_dry_mass_kg + max(self.cfg.propellant_mass_kg, 0.0)

    def drag_beta(self, fixed_beta: float) -> float:
        """Ballistic coefficient at the current guidance or telemetry sample."""
        if self.cfg.use_mass_dependent_drag or self.cfg.propulsion_model == "force_mass":
            return self.current_mass_kg / self.active_cd_area
        return fixed_beta

    @property
    def propellant_available(self) -> bool:
        if not self.cfg.enforce_propellant_budget:
            return True
        return (
            (not self.engine_burnout)
            and (self.propellant_remaining_kg > 1e-9)
            and (self.burn_time_s < self.cfg.max_burn_time_s - 1e-12)
        )

    def acceleration_limits(
        self, pressure_pa: float = 0.0, is_midcourse: bool = True,
    ) -> tuple[float, float, float, float]:
        cfg = self.cfg
        return propulsion_limits(
            self.current_mass_kg, pressure_pa, is_midcourse, cfg.propulsion_model == "force_mass",
            self.a_midcourse_max, self.a_lat_max, self.a_axial_max,
            cfg.max_midcourse_thrust_N, cfg.max_lateral_thrust_N, cfg.max_axial_thrust_N,
            cfg.isp_s, cfg,
        )

    @property
    def effective_a_mid_max(self) -> float:
        return self.acceleration_limits()[0]

    @property
    def effective_a_lat_max(self) -> float:
        return self.acceleration_limits()[1]

    @property
    def effective_a_axial_max(self) -> float:
        return self.acceleration_limits()[2]

    def maneuver_limits(
        self, pressure_pa: float, is_midcourse: bool, q_pa: float, mach: float,
    ) -> tuple[float, float, float]:
        """Available component limits for both the controller and the live plot."""
        a_mid_eff, a_lat_eff, a_ax_eff, _ = self.acceleration_limits(pressure_pa, is_midcourse)
        prop_ok = self.propellant_available
        if self.cfg.use_hybrid_aero_maneuver and (not is_midcourse):
            a_aero_max, _, _ = hybrid_aero_maneuver_max_scalars(
                q_pa, mach, max(self.current_mass_kg, 1.0), self.active_ref_area_m2,
                self.cfg.aero_cn_alpha_per_rad,
                math.radians(self.cfg.alpha_max_deg),
                self.cfg.q_alpha_struct_limit_kpa_deg * 1000.0 * (math.pi / 180.0),
                use_mach_aero=self.cfg.use_mach_aero,
            )
            a_dacs = a_lat_eff if prop_ok else 0.0
            a_lat_eff = min(self.a_lat_max, a_aero_max + a_dacs)
            if self.cfg.enforce_structural_g_limits:
                a_lat_eff = min(a_lat_eff, self.cfg.a_lat_struct_max_g * G0)
            if not prop_ok:
                a_mid_eff = 0.0
                a_ax_eff = 0.0
                prop_ok = a_aero_max > 1e-9
        if not prop_ok:
            return 0.0, 0.0, 0.0
        return a_mid_eff, a_lat_eff, a_ax_eff

    def saturate_command(
        self,
        a_cmd: FloatArray,
        los_unit: FloatArray,
        vel_unit: FloatArray | None = None,
        is_midcourse: bool = False,
        axial_control_override: bool | None = None,
        dt_slew: float | None = None,
        record_infeasible: bool = True,
        pressure_pa: float = 0.0,
        q_pa: float = 0.0,
        mach: float = 0.0,
    ) -> FloatArray:
        """Apply physical TVC acceleration, force/mass, altitude, aero, axial, cone, and slew-rate limits."""
        flight_vel_unit = vel_unit
        if record_infeasible:
            self.boost_target = None
            if is_midcourse and self.propellant_available and self.body_axis is not None:
                # Follow the original request, not the already limited nozzle direction.
                magnitude = float(np.linalg.norm(a_cmd))
                tgt = a_cmd / magnitude if magnitude > 1e-9 else self.body_axis
                if self.cfg.use_hybrid_aero_maneuver and q_pa > 1.0 and flight_vel_unit is not None:
                    q_lim_rad = self.cfg.q_alpha_struct_limit_kpa_deg * 1000.0 * (math.pi / 180.0)
                    a_lim = min(math.radians(self.cfg.alpha_max_deg), q_lim_rad / q_pa)
                    tx, ty, tz = clamp_cone_scalars(
                        float(tgt[0]), float(tgt[1]), float(tgt[2]),
                        float(flight_vel_unit[0]), float(flight_vel_unit[1]), float(flight_vel_unit[2]),
                        a_lim,
                    )
                    tgt = np.array([tx, ty, tz], dtype=np.float64)
                self.boost_target = tgt
        use_tvc = self.cfg.enforce_tvc_slew and is_midcourse
        if use_tvc and self.body_axis is not None:
            vel_unit = self.body_axis

        a_mid_eff, a_lat_eff, a_ax_eff = self.maneuver_limits(pressure_pa, is_midcourse, q_pa, mach)
        if max(a_mid_eff, a_lat_eff, a_ax_eff) <= 0.0:
            if record_infeasible:
                self.last_cmd_infeasible = False
            return np.zeros(3, dtype=np.float64)

        out = np.asarray(a_cmd, dtype=np.float64)
        use_axial = (
            self.cfg.axial_control
            if axial_control_override is None
            else axial_control_override
        )
        has_vel = vel_unit is not None
        vx = float(vel_unit[0]) if vel_unit is not None else 0.0
        vy = float(vel_unit[1]) if vel_unit is not None else 0.0
        vz = float(vel_unit[2]) if vel_unit is not None else 1.0

        has_prev = self.nozzle_dir is not None and (dt_slew is not None)
        pnx = float(self.nozzle_dir[0]) if self.nozzle_dir is not None else vx
        pny = float(self.nozzle_dir[1]) if self.nozzle_dir is not None else vy
        pnz = float(self.nozzle_dir[2]) if self.nozzle_dir is not None else vz
        max_step = (
            max(0.0, self.tvc_slew_rate_rad_s * dt_slew)
            if (self.cfg.enforce_tvc_slew and dt_slew is not None)
            else math.pi
        )

        ox, oy, oz, infeasible = clamp_physical_thrust_scalars_checked(
            float(out[0]), float(out[1]), float(out[2]),
            float(los_unit[0]), float(los_unit[1]), float(los_unit[2]),
            is_midcourse=is_midcourse,
            use_axial=use_axial,
            a_mid_max=a_mid_eff,
            a_lat_max=a_lat_eff,
            a_ax_max=a_ax_eff,
            propellant_ok=True,
            enforce_tvc_slew=use_tvc,
            tvc_slew_rad=self.tvc_slew_rad,
            vel_ref_x=vx, vel_ref_y=vy, vel_ref_z=vz, has_vel_ref=has_vel,
            has_prev_nozzle=has_prev, prev_nx=pnx, prev_ny=pny, prev_nz=pnz,
            max_slew_step_rad=max_step,
        )
        if record_infeasible:
            self.last_cmd_infeasible = infeasible
            if infeasible:
                self.infeasible_cmd_count += 1
        result = np.array([ox, oy, oz], dtype=np.float64)
        if use_tvc and record_infeasible and self.boost_target is not None:
            # Command only the component achievable along the permitted thrust
            # direction. An opposing impulse cannot reduce the velocity error.
            alignment = float(result @ self.boost_target) / max(float(np.linalg.norm(result)), 1e-12)
            result *= max(0.0, min(1.0, alignment))
        return result

    def on_phase_transition(
        self,
        los_unit: FloatArray,
        is_midcourse: bool,
        vel_unit: FloatArray | None = None,
        axial_control_override: bool | None = None,
        pressure_pa: float = 0.0,
        q_pa: float = 0.0,
        mach: float = 0.0,
    ) -> None:
        """Synchronize actuator states cleanly across booster cutoff / handover."""
        self.boost_target = None
        self.a_f = self.saturate_command(
            self.a_f, los_unit=los_unit, vel_unit=vel_unit, is_midcourse=is_midcourse,
            axial_control_override=axial_control_override, record_infeasible=False,
            pressure_pa=pressure_pa, q_pa=q_pa, mach=mach,
        )
        self.a_act = self.saturate_command(
            self.a_act, los_unit=los_unit, vel_unit=vel_unit, is_midcourse=is_midcourse,
            axial_control_override=axial_control_override, record_infeasible=False,
            pressure_pa=pressure_pa, q_pa=q_pa, mach=mach,
        )
        self.j_act.fill(0.0)

    def clamp_actual_accel(
        self,
        los_unit: FloatArray,
        vel_unit: FloatArray | None = None,
        is_midcourse: bool = False,
        axial_control_override: bool | None = None,
        pressure_pa: float = 0.0,
        q_pa: float = 0.0,
        mach: float = 0.0,
    ) -> FloatArray:
        """Return physically bounded actual thrust acceleration."""
        return self.saturate_command(
            self.a_act,
            los_unit=los_unit,
            vel_unit=vel_unit,
            is_midcourse=is_midcourse,
            axial_control_override=axial_control_override,
            record_infeasible=False,
            pressure_pa=pressure_pa,
            q_pa=q_pa,
            mach=mach,
        )

    @property
    def dv_budget_remaining(self) -> float:
        """Remaining vacuum delta-V [m/s]."""
        return self.dv_budget_at_isp(self.cfg.isp_s)

    def dv_budget_at_isp(self, isp_s: float) -> float:
        """Local budget for fuel cutoff within a single physics step."""
        if not self.cfg.enforce_propellant_budget:
            return float("inf")
        if not self.propellant_available:
            return 0.0
        ve = max(isp_s * G0, 1.0)
        if self.cfg.mass_depletion_active:
            m_now = self.current_mass_kg
            m_dry = max(self.active_dry_mass_kg, 1e-6)
            return ve * math.log(max(m_now / m_dry, 1.0))
        # Constant-mass EOM with finite budget: dm = (m_const * dv) / ve
        m_const = max(self.current_mass_kg, 1e-6)
        return (max(self.propellant_remaining_kg, 0.0) * ve) / m_const

    def compute_burn_substep_dt(
        self,
        dt: float,
        a_cmd_lim: FloatArray,
        a_act_now: FloatArray,
    ) -> tuple[float, BurnoutReason]:
        """Compute exact sub-step ``dt_burn <= dt`` for deterministic ``max_burn_time_s`` cutoff.

        Propellant depletion within a step is handled adaptively via exact RK4
        fuel-exhaustion bisecting after evaluating ``dv_actual_step``, avoiding
        false early cutoffs during 3rd-order FCS ignition ramp-up.
        """
        if not self.cfg.enforce_propellant_budget or not self.propellant_available:
            return dt, "NONE"

        cmd_mag = float(np.linalg.norm(a_cmd_lim))
        act_mag = float(np.linalg.norm(a_act_now))
        firing = (cmd_mag > 1e-4) or (act_mag > 1e-4)
        if not firing:
            return dt, "NONE"

        rem_burn = self.cfg.max_burn_time_s - self.burn_time_s
        if rem_burn <= 0.0:
            return 0.0, "MAX_BURN_TIME"
        if rem_burn < dt - 1e-12:
            return rem_burn, "MAX_BURN_TIME"
        return dt, "NONE"

    def force_burnout(self, reason: BurnoutReason) -> None:
        """Cut off motor cleanly and zero actuator thrust states."""
        self.engine_burnout = True
        self.burnout_reason = reason
        if reason == "PROPELLANT_DEPLETED":
            self.propellant_consumed_kg += self.propellant_remaining_kg
            self.propellant_remaining_kg = 0.0
        self.a_f.fill(0.0)
        self.a_act.fill(0.0)
        self.j_act.fill(0.0)

    def commit_step(
        self,
        new_a_f: FloatArray,
        new_a_act: FloatArray,
        new_j_act: FloatArray,
        a_cmd_lim: FloatArray,
        a_phys_end: FloatArray,
        dv_actual_step: float,
        new_mass_kg: float,
        impulse_step_Ns: float,
        dt: float,
        scale_fraction: float = 1.0,
        body_nose_unit: FloatArray | None = None,
        on_pad: bool = False,
        step_isp_s: float | None = None,
    ) -> FloatArray:
        """Commit FCS states, nozzle direction, mass, impulse, and delta-V."""
        frac = max(0.0, min(1.0, scale_fraction))
        dt_eff = dt * frac
        turn = self.boost_turn  # same pre-step thrust fraction as the RK4 frames
        self.a_f = new_a_f
        self.a_act = new_a_act
        self.j_act = new_j_act

        dv_cmd_inc = float(np.linalg.norm(a_cmd_lim)) * dt_eff
        dv_act_inc = dv_actual_step * frac
        imp_inc = impulse_step_Ns * frac

        self.delta_v_cmd += dv_cmd_inc
        self.delta_v_actual += dv_act_inc
        self.total_impulse_Ns += imp_inc

        # Only advance attitude on committed steps, never on fuel bisection trials.
        # During divert the body tends towards the flight path independently of
        # the lateral thrusters. Their resultant is not a booster nozzle angle.
        if self.cfg.enforce_tvc_slew and not on_pad and self.nozzle_dir is not None:
            if turn is None and body_nose_unit is not None:
                turn = self._turn(body_nose_unit)
            if turn is not None:
                body_nose_unit, self.nozzle_dir = turn.at(dt_eff, self.nozzle_dir)
        if body_nose_unit is not None:
            self.body_axis = body_nose_unit
        a_mag = float(np.linalg.norm(a_phys_end))
        if a_mag > 1e-6 and self.boost_target is not None:
            new_ndir = a_phys_end / a_mag
            if self.nozzle_dir is not None and dt_eff > 1e-9:
                cos_d = max(-1.0, min(1.0, float(np.dot(self.nozzle_dir, new_ndir))))
                rate_deg_s = math.degrees(math.acos(cos_d)) / dt_eff
                if rate_deg_s > self.max_observed_slew_rate_deg_s:
                    self.max_observed_slew_rate_deg_s = rate_deg_s
            self.nozzle_dir = new_ndir
            if body_nose_unit is not None:
                cos_n = max(-1.0, min(1.0, float(np.dot(new_ndir, body_nose_unit))))
                self.nozzle_angle_deg = math.degrees(math.acos(cos_n))
        elif body_nose_unit is not None:
            # When unpowered, nozzle centers along body nose axis
            self.nozzle_dir = body_nose_unit.copy()
            self.nozzle_angle_deg = 0.0

        # Track propellant counter whenever finite budget OR physical mass depletion is active!
        # In hybrid aero mode, aerodynamic gliding has dv_act_inc == 0 (only propulsive burns consume fuel).
        burning = (
            (dv_act_inc > 1e-12)
            if self.cfg.use_hybrid_aero_maneuver
            else ((dv_act_inc > 1e-12) or (dv_cmd_inc > 1e-12))
        )
        if burning:
            self.burn_time_s += dt_eff
            if self.cfg.mass_depletion_active or self.cfg.enforce_propellant_budget:
                ve = max((self.cfg.isp_s if step_isp_s is None else step_isp_s) * G0, 1.0)
                if self.cfg.mass_depletion_active:
                    old_m = self.current_mass_kg
                    if self.cfg.propulsion_model == "force_mass":
                        dm = max(0.0, (old_m - new_mass_kg) * frac)
                    else:
                        dm = old_m * (1.0 - math.exp(-dv_act_inc / ve))
                else:
                    # Finite budget with constant-mass EOM: independent impulse-equivalent counter
                    dm = imp_inc / ve
                if self.cfg.enforce_propellant_budget:
                    dm_applied = min(dm, self.propellant_remaining_kg)
                    self.propellant_remaining_kg = max(0.0, self.propellant_remaining_kg - dm_applied)
                    self.propellant_consumed_kg += dm_applied
                else:
                    dm_applied = min(dm, self.propellant_remaining_kg)
                    self.propellant_remaining_kg = max(0.0, self.propellant_remaining_kg - dm_applied)
                    self.propellant_consumed_kg += dm

                if self.cfg.staging_enabled:
                    if self.stage_index == 1:
                        from_b = min(dm_applied, self.booster_prop_remaining_kg)
                        self.booster_prop_remaining_kg = max(0.0, self.booster_prop_remaining_kg - from_b)
                        rem_dm = dm_applied - from_b
                        if rem_dm > 0.0:
                            self.kv_prop_remaining_kg = max(0.0, self.kv_prop_remaining_kg - rem_dm)
                    else:
                        self.kv_prop_remaining_kg = max(0.0, self.kv_prop_remaining_kg - dm_applied)

        if self.cfg.enforce_propellant_budget and burning:
            if self.propellant_remaining_kg <= 1e-9:
                self.force_burnout("PROPELLANT_DEPLETED")
            elif self.burn_time_s >= self.cfg.max_burn_time_s - 1e-12:
                self.force_burnout("MAX_BURN_TIME")

        return np.zeros(3, dtype=np.float64) if self.engine_burnout else a_phys_end

    def record_aero_load(self, q_dyn_pa: float, mach: float, t_now: float, aoa_deg: float = 0.0) -> None:
        aoa_eff = aoa_deg
        if self.cfg.use_hybrid_aero_maneuver and q_dyn_pa > 1.0:
            q_kpa = q_dyn_pa * 1e-3
            aoa_eff = min(aoa_eff, self.cfg.alpha_max_deg, self.cfg.q_alpha_struct_limit_kpa_deg / q_kpa)
        self.max_aoa_deg = max(self.max_aoa_deg, aoa_eff)
        self.max_q_alpha_kpa_deg = max(self.max_q_alpha_kpa_deg, q_dyn_pa * 1e-3 * aoa_eff)
        if q_dyn_pa > self.max_q_dyn_pa:
            self.max_q_dyn_pa = q_dyn_pa
            self.t_max_q_dyn_s = t_now
        if mach > self.max_mach:
            self.max_mach = mach
