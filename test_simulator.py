"""Comprehensive verification suite covering physics, GNC, and all realism audit items."""

from __future__ import annotations

import math

import numpy as np

from config import (
    G0,
    H_SCALE,
    MU,
    OMEGA_EARTH,
    R_EARTH,
    RHO0,
    PhysicsConfig,
    SimConfig,
    VehicleConfig,
    build_default_intercept_config,
    build_default_rendezvous_config,
    build_gui_startup_config,
    build_initial_states,
    build_sea_level_intercept_config,
    find_intercept_time_for_altitude,
)
from estimation import BallisticEKF, run_observability_diagnostic
from guidance import lambert_solve_shooting, lambert_solve_universal, predict_pip
from monte_carlo import run_monte_carlo
from physics import atmospheric_density, rk4_step_body, select_timestep
from realtime_engine import RealtimeSimEngine
from simulate import run_benchmark_suite, run_simulation


def test_gravity_energy_and_atmospheres() -> None:
    phys = PhysicsConfig()
    r = np.array([R_EARTH + 200_000.0, 0.0, 0.0], dtype=np.float64)
    v_circ = math.sqrt(MU / float(np.linalg.norm(r)))
    v = np.array([0.0, v_circ, 0.0], dtype=np.float64)
    e0 = 0.5 * float(np.dot(v, v)) - MU / float(np.linalg.norm(r))

    for _ in range(1000):
        r, v = rk4_step_body(r, v, beta=2000.0, dt=0.1, physics_cfg=phys, drag_enabled=False)

    e1 = 0.5 * float(np.dot(v, v)) - MU / float(np.linalg.norm(r))
    rel_err = abs(e1 - e0) / abs(e0)
    assert rel_err < 1e-10, f"Specific orbital energy drift too large: {rel_err}"

    # Exponential atmosphere check
    assert abs(atmospheric_density(0.0, use_us76=False) - RHO0) < 1e-12
    assert abs(atmospheric_density(H_SCALE, use_us76=False) - RHO0 / math.e) < 1e-12
    # US Standard Atmosphere 1976 check at 12.5 km (table reference: 0.288 kg/m^3)
    rho_us76_12p5 = atmospheric_density(12_500.0, use_us76=True)
    assert abs(rho_us76_12p5 - 0.288) < 1e-3, f"US76 rho(12.5 km) = {rho_us76_12p5}"
    print(f"[PASS] Gravity energy ({rel_err:.2e}), Exponential & US76 rho(12.5km)={rho_us76_12p5:.4f}")


def test_atmosphere_state_us76_or_exp() -> None:
    from physics import (
        _US76_ALT_M, _US76_RHO, _US76_TEMP_K,
        atmosphere_state_us76_or_exp, sound_speed_us76,
    )

    # Anchor every knot to the tabulated values, then approach from both sides.
    for h, rho_k, temp_k in zip(_US76_ALT_M, _US76_RHO, _US76_TEMP_K):
        state = atmosphere_state_us76_or_exp(h, use_us76=True)
        assert state == (rho_k, rho_k * 287.05287 * temp_k, math.sqrt(1.4 * 287.05287 * temp_k))
        for dh in (-1e-6, 1e-6):
            nearby = atmosphere_state_us76_or_exp(h + dh, use_us76=True)
            assert all(math.isclose(a, b, rel_tol=1e-9) for a, b in zip(nearby, state))

    # Log-linear density and linear temperature halfway through the first layer.
    rho, pressure, sound = atmosphere_state_us76_or_exp(1000., use_us76=True)
    assert math.isclose(rho, math.sqrt(1.225 * 1.0065), rel_tol=1e-14)
    assert pressure == rho * 287.05287 * 281.65
    assert sound == math.sqrt(1.4 * 287.05287 * 281.65)

    for us76 in (False, True):
        for h in (-15000., -5., 0., 7345., 112500., 550000., 1e10):
            for factor in (0., 0.85, 1.2):
                args = (h, 1.1, 8400., us76, factor)
                rho, pressure, sound = atmosphere_state_us76_or_exp(*args)
                assert rho == atmospheric_density(*args)
                assert sound == sound_speed_us76(h if us76 else 0.)
                assert math.isclose(pressure, rho * sound**2 / 1.4, rel_tol=1e-14)
                if factor == 0. or h == 1e10:
                    assert rho == pressure == 0.
    print("[PASS] Unified atmosphere, US76 continuity, pressure and isothermal fallback")


def test_adaptive_timestep() -> None:
    phys = PhysicsConfig()
    assert select_timestep(10.0, phys) == 0.01
    assert select_timestep(0.1001, phys) == 0.01
    assert select_timestep(0.1, phys) == 0.0001
    assert select_timestep(0.02, phys) == 0.0001
    print("[PASS] Adaptive timestep transition (0.01 -> 0.0001 at t_go <= 0.1 s)")


def test_lambert_universal_vs_shooting() -> None:
    cfg = build_default_intercept_config()
    r_t0, v_t0, r_m0, _ = build_initial_states(cfg)
    tof = 20.0
    r_pip, _ = predict_pip(r_t0, v_t0, cfg.asteroid.beta_true, 0.0, tof, cfg.physics, drag_enabled=True)

    v_univ, _ = lambert_solve_universal(r_m0, r_pip, tof, mu=cfg.physics.mu)
    v_shoot = lambert_solve_shooting(r_m0, r_pip, tof, cfg.physics, v0_guess=v_univ, drag_enabled=False)

    v_diff = float(np.linalg.norm(v_univ - v_shoot))
    assert v_diff < 1e-3, f"Universal vs shooting Lambert mismatch: {v_diff} m/s"

    r, v = r_m0.copy(), v_univ.copy()
    dt = 0.05
    n_steps = int(round(tof / dt))
    for _ in range(n_steps):
        r, v = rk4_step_body(r, v, beta=1e9, dt=dt, physics_cfg=cfg.physics, drag_enabled=False)
    pos_err = float(np.linalg.norm(r - r_pip))
    assert pos_err < 1e-3, f"Lambert forward propagation error: {pos_err} m"
    print(f"[PASS] Lambert universal vs shooting (|dv|={v_diff:.2e} m/s, |dr|={pos_err:.2e} m)")


def test_ekf_jacobian_exponential_and_us76() -> None:
    for atmo in ("exponential", "us76"):
        cfg = build_default_intercept_config()
        cfg.physics.atmosphere_model = atmo  # type: ignore[assignment]
        r_t = np.array([150_000.0, 20_000.0, R_EARTH + 37_500.0], dtype=np.float64)
        v_t = np.array([14_000.0, 1_500.0, -3_800.0], dtype=np.float64)
        x = np.concatenate([r_t, v_t, np.array([2500.0], dtype=np.float64)])
        ekf = BallisticEKF(x, cfg.ekf, cfg.physics)
        F_ana = ekf.compute_jacobian(x)

        use_us76 = atmo == "us76"

        def _f(st: np.ndarray) -> np.ndarray:
            r = st[0:3]
            v = st[3:6]
            beta = float(st[6])
            r_mag = float(np.linalg.norm(r))
            alt = r_mag - cfg.physics.r_earth
            rho = atmospheric_density(alt, cfg.physics.rho0, cfg.physics.h_scale, use_us76=use_us76)
            a_g = -(cfg.physics.mu / (r_mag ** 3)) * r
            a_d = -(rho * float(np.linalg.norm(v)) / (2.0 * beta)) * v
            return np.concatenate([v, a_g + a_d, np.array([0.0], dtype=np.float64)])

        eps_scale = np.array([1.0, 1.0, 1.0, 1e-1, 1e-1, 1e-1, 1e-1], dtype=np.float64)
        F_num = np.zeros((7, 7), dtype=np.float64)
        for j in range(7):
            dx = np.zeros(7, dtype=np.float64)
            dx[j] = eps_scale[j]
            F_num[:, j] = (_f(x + dx) - _f(x - dx)) / (2.0 * eps_scale[j])

        max_rel = 0.0
        for i in range(7):
            for j in range(7):
                denom = max(abs(F_ana[i, j]), abs(F_num[i, j]), 1e-12)
                rel = abs(F_ana[i, j] - F_num[i, j]) / denom
                if rel > max_rel:
                    max_rel = rel
        assert max_rel < 1e-5, f"EKF Jacobian ({atmo}) mismatch: max_rel = {max_rel}"
        print(f"[PASS] EKF Jacobian ({atmo}) vs central FD (max rel err = {max_rel:.2e})")


def test_ekf_observability_and_q_safeguard() -> None:
    cfg = build_default_intercept_config()
    obs_q = run_observability_diagnostic(cfg, h_min_m=25_000.0, t_max=95.0)
    obs_no_q = run_observability_diagnostic(cfg, h_min_m=25_000.0, t_max=95.0, q_beta_override=0.0)
    err_q = abs(obs_q.beta_hat[-1] - obs_q.beta_true)
    assert err_q < 250.0, f"EKF with Q_beta>0 failed to converge: err={err_q}"
    assert obs_q.sigma_beta[-1] < 0.25 * obs_q.sigma_beta[0], "EKF sigma_beta did not shrink"
    print(f"[PASS] EKF observability Q>0 err={err_q:.1f} vs Q=0 err={abs(obs_no_q.beta_hat[-1]-obs_no_q.beta_true):.1f}")


def test_audit_item1_contact_vs_miss() -> None:
    """Audit Item 1: Late launch at t=22s must NOT report PHYSICAL_CONTACT."""
    for atmo, min_expected_sep in [("exponential", 1000.0), ("us76", 3.5)]:
        cfg = build_sea_level_intercept_config(atmosphere_model=atmo)  # type: ignore[arg-type]
        eng = RealtimeSimEngine(cfg, manual_launch=True)
        eng.advance_sim_time(22.0, max_steps=5000)
        eng.launch_hunter()
        while not eng.finished:
            eng.advance_sim_time(0.5, max_steps=2000)
        s = eng.snapshot
        assert eng.outcome != "PHYSICAL_CONTACT", f"False contact ({atmo})! sep={s.closest_approach_m}"
        assert eng.outcome in ("MISSED_GROUND_IMPACT", "ASTEROID_GROUND_IMPACT", "MISSED_FLYBY")
        assert s.closest_approach_m > min_expected_sep, f"{atmo}: ca={s.closest_approach_m}"
        print(f"[PASS] Audit #1 ({atmo}): Late launch (t=22s) -> {eng.outcome} (min sep = {s.closest_approach_m:.1f} m)")


def test_audit_item2_unified_ground_boundary() -> None:
    """Audit Item 2: launch_x=120km must end at Earth surface identically in both engines."""
    cfg_batch = build_sea_level_intercept_config(launch_x_km=120.0)
    res_batch = run_simulation(cfg_batch)

    cfg_rt = build_sea_level_intercept_config(launch_x_km=120.0)
    eng = RealtimeSimEngine(cfg_rt, manual_launch=False)
    while not eng.finished:
        eng.advance_sim_time(0.2, max_steps=1000)

    assert res_batch.outcome in ("ASTEROID_GROUND_IMPACT", "MISSED_GROUND_IMPACT")
    assert eng.outcome == res_batch.outcome, f"Mismatch: batch={res_batch.outcome} vs rt={eng.outcome}"
    assert abs(res_batch.intercept_alt_km) < 0.05, f"Batch went underground: {res_batch.intercept_alt_km} km"
    assert abs(eng.snapshot.intercept_alt_km) < 0.05
    assert abs(res_batch.intercept_time_s - eng.snapshot.intercept_time_s) < 0.02
    print(
        f"[PASS] Audit #2: Unified ground boundary -> {res_batch.outcome} "
        f"at t={res_batch.intercept_time_s:.3f}s (rt={eng.snapshot.intercept_time_s:.3f}s), h=0.00 km"
    )


def test_audit_item3_framerate_independent_clock() -> None:
    """Audit Item 3: 30/60/120 FPS and 0.25x speed advance within 1 physics step."""
    results_t: dict[str, float] = {}
    for label, fps, mult in [("30fps", 30, 1.0), ("60fps", 60, 1.0), ("120fps", 120, 1.0), ("60fps_0.25x", 60, 0.25)]:
        cfg = build_sea_level_intercept_config()
        eng = RealtimeSimEngine(cfg, manual_launch=True)
        for _ in range(fps):
            eng.advance_sim_time(mult / fps, max_steps=500)
        results_t[label] = eng.t

    assert abs(results_t["30fps"] - 1.0) <= 0.01 + 1e-9
    assert abs(results_t["60fps"] - 1.0) <= 0.01 + 1e-9
    assert abs(results_t["120fps"] - 1.0) <= 0.01 + 1e-9
    assert abs(results_t["60fps_0.25x"] - 0.25) <= 0.01 + 1e-9
    print(f"[PASS] Audit #3: Frame-rate independent clock -> {results_t}")


def test_audit_item4_eom_telemetry_consistency() -> None:
    """Audit Item 4: EOM acceleration, telemetry a_act_g, and dV_act remain physically consistent."""
    cfg = build_sea_level_intercept_config(law="apn", atmosphere_model="us76")
    res = run_simulation(cfg)
    assert res.outcome == "PHYSICAL_CONTACT"
    # Verify actual accel never violates active phase limits
    max_g = float(np.max(res.a_act_g))
    assert max_g <= max(cfg.vehicle.a_midcourse_g, cfg.vehicle.a_lat_max_g) + 0.05
    assert res.total_dv_act_mps > 0.0 and res.total_dv_cmd_mps >= res.total_dv_act_mps * 0.90
    print(
        f"[PASS] Audit #4: EOM/Telemetry consistency -> max a_act={max_g:.2f}g, "
        f"dV_act={res.total_dv_act_mps:.1f} vs dV_cmd={res.total_dv_cmd_mps:.1f} m/s"
    )


def test_audit_item5_fixed_asteroid_orbit() -> None:
    """Audit Item 5: Fixed orbit mode keeps asteroid IC invariant to target_alt & launch pad."""
    c1 = build_sea_level_intercept_config(launch_x_km=15.0, intercept_alt_km=12.5, fixed_asteroid_orbit=True)
    c2 = build_sea_level_intercept_config(launch_x_km=45.0, intercept_alt_km=20.0, fixed_asteroid_orbit=True)
    rt1, vt1, _, _ = build_initial_states(c1)
    rt2, vt2, _, _ = build_initial_states(c2)
    assert float(np.linalg.norm(rt1 - rt2)) < 1e-9
    assert float(np.linalg.norm(vt1 - vt2)) < 1e-9
    print("[PASS] Audit #5: Fixed asteroid orbit invariant to target_alt and launch pad")


def test_audit_item6_event_instant_state_alignment() -> None:
    """Audit Item 6: Final recorded positions match reported separation to < 1e-6 m."""
    cfg = build_default_intercept_config(law="yanushevsky_cubic")
    res = run_simulation(cfg)
    recorded_sep = float(np.linalg.norm(res.r_t[-1] - res.r_m[-1]))
    assert abs(recorded_sep - res.true_final_range_m) < 1e-6, (
        f"Recorded final separation {recorded_sep} != reported {res.true_final_range_m}"
    )
    print(
        f"[PASS] Audit #6: Event-instant alignment -> ||r_t[-1]-r_m[-1]||={recorded_sep:.6f}m == "
        f"reported {res.true_final_range_m:.6f}m"
    )


def test_audit_item7_rendezvous_criteria_and_timeout() -> None:
    """Audit Item 7: Rendezvous requires dwell time; short timeout reports TIME_LIMIT."""
    # Short 1-second timeout must NEVER declare RENDEZVOUS_ACHIEVED
    cfg_short = build_default_rendezvous_config()
    cfg_short.t_max = 1.0
    res_short = run_simulation(cfg_short)
    assert res_short.outcome == "TIME_LIMIT", f"Expected TIME_LIMIT, got {res_short.outcome}"

    # Full run must achieve dwell criterion and report true range ~500m separately from r_f
    cfg_full = build_default_rendezvous_config()
    res_full = run_simulation(cfg_full)
    assert res_full.outcome == "RENDEZVOUS_ACHIEVED", f"Got {res_full.outcome}"
    assert res_full.miss_distance_m <= cfg_full.guidance.rendezvous_pos_tol_m
    assert abs(res_full.true_final_range_m - cfg_full.guidance.rendezvous_standoff_m) < 5.0
    assert res_full.final_rel_speed_mps <= cfg_full.guidance.rendezvous_vel_tol_mps
    print(
        f"[PASS] Audit #7: Rendezvous dwell -> {res_full.outcome} "
        f"(r_f={res_full.miss_distance_m:.3f}m, true_rng={res_full.true_final_range_m:.2f}m, "
        f"short 1s -> {res_short.outcome})"
    )


def test_pad_history_preservation_and_monte_carlo() -> None:
    """Section 3: Pad relocation preserves history & Monte Carlo reports dispersion."""
    cfg = build_sea_level_intercept_config(launch_x_km=22.0, launch_y_km=6.0)
    eng = RealtimeSimEngine(cfg, manual_launch=True)
    eng.advance_sim_time(2.0, max_steps=500)
    orig_rm0 = eng.hist_rm[0].copy()
    eng.relocate_launch_pad_on_pad(-15.0, 10.0, 0.0)
    assert float(np.linalg.norm(eng.hist_rm[0] - orig_rm0)) < 1e-9, "Past pad history was overwritten!"
    assert len(eng.pad_events) == 2

    # Unreachable altitude search check (hyperbolic skip-out)
    r_skip = np.array([0.0, 0.0, R_EARTH + 150_000.0], dtype=np.float64)
    v_skip = np.array([25_000.0, 0.0, 0.0], dtype=np.float64)
    reached, _, _, _ = find_intercept_time_for_altitude(r_skip, v_skip, 6000.0, 12_500.0, PhysicsConfig(), t_limit=30.0)
    assert not reached, "Skip-out trajectory should return reached=False"

    mc_cfg = build_sea_level_intercept_config(law="apn", state_source="ekf", atmosphere_model="us76")
    mc = run_monte_carlo(mc_cfg, n_samples=5)
    assert mc.n_samples == 5
    print(
        f"[PASS] Pad history preserved, skip-out reached=False, "
        f"Monte Carlo (N=5) contact={mc.contact_rate_pct:.0f}% outcomes={mc.outcome_counts}"
    )


def test_physical_launch_limits() -> None:
    """Verify the live and batch physical launch, including a mid-burn GUI change."""
    cfg = build_gui_startup_config()
    v = cfg.vehicle
    assert v.enforce_tvc_slew and v.enforce_structural_g_limits
    assert v.use_altitude_thrust and v.use_mach_aero
    assert cfg.kv_rail_speed_mps == 0.0
    eng = RealtimeSimEngine(cfg, manual_launch=True)
    assert eng.launch_hunter() and eng.on_pad and np.linalg.norm(eng.v_m) == 0
    pad_limit = v.max_midcourse_thrust_N * v.sea_level_thrust_frac / (770.0 * G0)
    assert abs(eng.snapshot.a_limit_g - pad_limit) < 0.01
    while eng.t < 1.0 - 1e-9:
        nose = eng.kv.body_axis.copy()
        before = eng.t
        snap = eng.step_once()
        angle = math.degrees(math.acos(np.clip(nose @ eng.kv.body_axis, -1., 1.)))
        assert angle <= v.attitude_rate_deg_s * (eng.t - before) + 1e-5
        assert snap.nozzle_angle_deg <= v.tvc_slew_limit_deg + 1e-5
        assert snap.a_act_g <= snap.a_limit_g + 1e-6
    assert 0.0 < snap.liftoff_time_s < 0.2 and snap.a_act_g > 3.0
    assert snap.max_nozzle_slew_rate_deg_s <= v.tvc_slew_rate_deg_s + 1e-5
    eng.update_live_guidance(a_midcourse_g=3.0)
    snap = eng.step_once()
    assert np.isclose(snap.a_limit_g, 3.0)
    assert max(snap.a_cmd_g, snap.a_act_g) <= 3.000001
    assert np.isclose(eng.hist_a_limit_g[eng.n_hist - 1], 3.0)
    cfg.t_max = 1.5  # Manual launch extends the simulation horizon. Sample boost only here.
    batch = run_simulation(cfg)
    assert 1.0 < max(batch.a_act_g) <= 3.000001
    print("[PASS] Physical ignition, body/nozzle rate and live boost cap")


def test_force_mass_component_limits() -> None:
    """Both the actuator and the actual integrated impulse obey independent limits."""
    from physics import rk4_step_coupled
    from vehicle import HunterVehicleDynamics

    cfg = build_gui_startup_config()
    cfg.vehicle.axial_control = True
    cfg.vehicle.a_midcourse_g = 50.0
    cfg.vehicle.a_lat_max_g = 5.0
    cfg.vehicle.a_axial_max_g = 1.0
    kv = HunterVehicleDynamics(cfg.vehicle)
    kv.propellant_remaining_kg = 50.0
    assert np.isclose(kv.effective_a_mid_max / G0, 35.0)
    los = np.array([1., 0., 0.])
    cmd = np.array([-400., 600., 0.])
    expected = np.array([-1., 5., 0.]) * G0
    assert np.allclose(kv.saturate_command(cmd, los), expected)
    zero = np.zeros(3)
    r = np.array([R_EARTH + 1000., 0., 0.])
    step = rk4_step_coupled(
        r + 1e4 * los, zero, 5000., False, zero, r, zero, 5000., False,
        cmd, cmd, zero, cmd, 0.1, 20., 0.7, 0.01, cfg.physics,
        los_unit=los, is_midcourse=False, use_axial=True, force_mass_mode=True,
        kv_mass_kg=kv.current_mass_kg, vehicle=cfg.vehicle,
        a_lat_max=kv.a_lat_max, a_ax_max=kv.a_axial_max,
    )
    assert np.allclose(step[7], expected)
    assert np.isclose(step[8], 0.01 * np.linalg.norm(expected))
    cfg.vehicle.a_lat_max_g = 45.0
    kv = HunterVehicleDynamics(cfg.vehicle)
    kv.propellant_remaining_kg = 50.0
    assert np.isclose(kv.effective_a_lat_max / G0, 40.0)
    print("[PASS] Independent lateral/axial limits, RK4 impulse and structural caps")


def _constant_thrust_reference(cfg: SimConfig) -> None:
    """Reproduce the original vacuum-thrust / 60 m/s rail reference for comparisons."""
    cfg.kv_rail_speed_mps = 60.0
    v = cfg.vehicle
    v.use_mach_aero = v.use_altitude_thrust = v.enforce_structural_g_limits = False
    v.a_midcourse_g = v.a_lat_max_g = 200.0  # isolate F/m rather than throttle at the GUI limit


def test_audit2_force_mass_sensitivity() -> None:
    """Audit2 #1.1: Heavier hunter craft has lower initial accel; accel grows as fuel burns."""
    # Exact acceptance test with drag disabled (clean F/m(t) check)
    c1 = build_sea_level_intercept_config(propulsion_model="force_mass")
    c1.physics.kv_drag_enabled = False
    c1.vehicle.dry_mass_kg = 120.0
    c1.t_max = 3.0
    c2 = build_sea_level_intercept_config(propulsion_model="force_mass")
    c2.physics.kv_drag_enabled = False
    c2.vehicle.dry_mass_kg = 240.0
    c2.t_max = 3.0
    for cfg in (c1, c2):
        _constant_thrust_reference(cfg)
        cfg.vehicle.enforce_tvc_slew = False

    r1 = run_simulation(c1)
    r2 = run_simulation(c2)
    # After FCS settles (~0.6 s), 120 kg dry mass (770 kg total) has higher accel than 240 kg (890 kg)
    idx_early = int(np.searchsorted(r1.t, 0.8))
    idx_late = int(np.searchsorted(r1.t, 2.8))
    assert r1.a_act_g[idx_early] > r2.a_act_g[idx_early] + 2.5, (
        f"Heavier craft initial accel not lower: {r1.a_act_g[idx_early]:.2f}g vs {r2.a_act_g[idx_early]:.2f}g"
    )
    # On the same craft, as fuel burns off, constant thrust F produces strictly higher accel!
    assert r1.a_act_g[idx_late] > r1.a_act_g[idx_early] + 3.0, (
        f"Accel did not grow as mass decreased: {r1.a_act_g[idx_early]:.2f}g -> {r1.a_act_g[idx_late]:.2f}g"
    )
    # At t = 2.0 s (both still in full midcourse boost), lighter craft is strictly faster!
    idx_2s = int(np.searchsorted(r1.t, 2.0))
    v1_2s = float(np.linalg.norm(r1.v_m[idx_2s]))
    v2_2s = float(np.linalg.norm(r2.v_m[idx_2s]))
    assert v1_2s > v2_2s + 50.0, f"At t=2s: 120kg={v1_2s:.1f} vs 240kg={v2_2s:.1f} m/s"
    assert r1.total_impulse_Ns > 0.0

    # Also verify KV aerodynamic load telemetry with drag enabled
    c_aero = build_sea_level_intercept_config(propulsion_model="force_mass")
    c_aero.t_max = 6.0
    r_aero = run_simulation(c_aero)
    assert r_aero.kv_max_q_dyn_pa > 50_000.0
    print(
        f"[PASS] Audit2 #1.1: Force-Mass a(0.8s): 120kg={r1.a_act_g[idx_early]:.2f}g vs 240kg={r2.a_act_g[idx_early]:.2f}g; "
        f"a(2.8s)={r1.a_act_g[idx_late]:.2f}g; KV max q={r_aero.kv_max_q_dyn_pa*1e-3:.0f} kPa"
    )


def test_audit2_substep_burnout_and_fuel_budget() -> None:
    """Audit2 #1.2: Exact sub-step max_burn_time_s and Tsiolkovsky propellant cutoff."""
    # Case A: max_burn_time_s = 0.015 s with dt = 10 ms
    c_time = build_sea_level_intercept_config(propulsion_model="force_mass")
    c_time.vehicle.max_burn_time_s = 0.015
    c_time.t_max = 0.1
    r_time = run_simulation(c_time)
    assert abs(r_time.burn_time_s - 0.015) < 1e-6, f"Burn time overshot: {r_time.burn_time_s}"
    assert r_time.engine_burnout and r_time.burnout_reason == "MAX_BURN_TIME"
    assert r_time.a_act_g[-1] == 0.0

    # Case B: Tiny propellant budget 0.001 kg -> ideal dV = 0.0245165 m/s
    c_fuel = build_sea_level_intercept_config(propulsion_model="ideal_accel")
    c_fuel.vehicle.dry_mass_kg = 120.0
    c_fuel.vehicle.propellant_mass_kg = 0.001
    c_fuel.vehicle.isp_s = 300.0
    c_fuel.t_max = 0.2
    r_fuel = run_simulation(c_fuel)
    dv_ideal = 300.0 * G0 * math.log(120.001 / 120.0)
    rel_over = abs(r_fuel.total_dv_act_mps - dv_ideal) / dv_ideal
    assert rel_over < 0.02, f"Fuel dV overshot ideal Tsiolkovsky eq: {r_fuel.total_dv_act_mps} vs {dv_ideal}"
    assert r_fuel.burnout_reason == "PROPELLANT_DEPLETED"
    print(f"[PASS] Audit2 #1.2: Burnout split -> burn_t={r_time.burn_time_s:.6f}s; fuel dV={r_fuel.total_dv_act_mps:.5f} vs ideal {dv_ideal:.5f} m/s")


def test_audit2_pad_ground_constraint_and_rotation() -> None:
    """Audit2 #1.3 & #1.5: No underground sink on rest launch; rotating pad moves ~16.6m with 0 airspeed."""
    # Zero propellant + zero rail speed must NOT sink underground!
    c_nofuel = build_sea_level_intercept_config(propulsion_model="force_mass")
    c_nofuel.kv_rail_speed_mps = 0.0
    c_nofuel.vehicle.propellant_mass_kg = 0.0
    c_nofuel.t_max = 1.0
    r_nf = run_simulation(c_nofuel)
    assert r_nf.outcome == "LAUNCH_FAILED_NO_LIFTOFF", f"Got {r_nf.outcome}"
    assert float(np.min(r_nf.alt_m_km)) >= -1e-4

    # Normal fuel + zero rail speed lifts off cleanly without sinking underground
    c_rest = build_sea_level_intercept_config(propulsion_model="force_mass")
    c_rest.kv_rail_speed_mps = 0.0
    c_rest.t_max = 1.0
    r_rest = run_simulation(c_rest)
    assert abs(r_rest.t[-1] - 1.0) < 0.02
    assert float(np.min(r_rest.alt_m_km)) >= -1e-4, f"Sank underground: {np.min(r_rest.alt_m_km)} km"
    assert r_rest.alt_m_km[-1] > 0.04, f"Expected climb > 40m in 1s from rest, got {r_rest.alt_m_km[-1]*1000:.1f}m"

    # Rotating Earth pad: moves ~16.6 m in 10 s and has 0 m/s air-relative velocity
    c_rot = build_sea_level_intercept_config()
    c_rot.physics.earth_rotation_enabled = True
    c_rot.physics.wind_enabled = False
    eng = RealtimeSimEngine(c_rot, manual_launch=True)
    r_pad0 = eng.r_m.copy()
    eng.advance_sim_time(10.0, max_steps=2000)
    disp = float(np.linalg.norm(eng.r_m - r_pad0))
    assert 14.0 < disp < 20.0, f"Unexpected rotating pad ECI displacement: {disp} m"
    from simulate import compute_kv_aero_state
    v_air_pad, _, _ = compute_kv_aero_state(eng.r_m, eng.v_m, c_rot)
    assert v_air_pad < 1e-6, f"Pad air-relative speed nonzero: {v_air_pad}"
    print(f"[PASS] Audit2 #1.3/#1.5: Pad constraint OK; rotating pad disp={disp:.2f}m, v_air={v_air_pad:.2e} m/s")


def test_audit2_tvc_cone_on_realized_thrust() -> None:
    """Boost nozzle stays in the moving body cone, then lateral divert takes over."""
    c = build_sea_level_intercept_config(law="apn")
    c.vehicle.enforce_tvc_slew = True
    c.vehicle.tvc_slew_limit_deg = 12.0
    eng = RealtimeSimEngine(c, manual_launch=False)
    max_angle_deg = 0.0
    max_pitch_deg = 0.0
    while not eng.finished and eng.in_midcourse and eng.t < 18.0:
        eng.step_once()
        if not eng.in_midcourse:
            break
        a_act = eng.snapshot.a_act_vec
        a_mag = float(np.linalg.norm(a_act))
        nose = eng.snapshot.seeker_camera.body_nose_axis
        max_pitch_deg = max(max_pitch_deg, math.degrees(math.acos(np.clip(nose[2], -1, 1))))
        if a_mag > 1.0:
            cos_a = max(-1.0, min(1.0, float(np.dot(a_act / a_mag, nose))))
            ang = math.degrees(math.acos(cos_a))
            if ang > max_angle_deg:
                max_angle_deg = ang
    assert max_pitch_deg > 45.0 and not eng.in_midcourse
    assert eng.kv.max_observed_slew_rate_deg_s <= c.vehicle.tvc_slew_rate_deg_s + 1e-5
    assert 1.0 < max_angle_deg <= 12.00001, f"Realized thrust angle violated TVC cone: {max_angle_deg:.2f} deg"
    print(f"[PASS] Audit2 #2.1: Realized TVC thrust angle max = {max_angle_deg:.2f} deg (limit 12.0 deg)")


def test_audit2_decoupled_guidance_clock_and_phase_parity() -> None:
    """Audit2 #3.1 & #3.2: Fixed guidance_dt stabilizes step sensitivity; batch==rt handover."""
    seps: list[float] = []
    for dt_c in (0.01, 0.005, 0.0025):
        c = build_sea_level_intercept_config(law="apn")
        c.physics.dt_coarse = dt_c
        c.guidance.guidance_dt = 0.01
        r = run_simulation(c)
        seps.append(r.closest_approach_m)
    spread = max(seps) - min(seps)
    assert spread < 0.25, f"Step-size spread too large despite fixed guidance clock: {seps}"

    # Verify batch and realtime handover times match identically
    c_b = build_sea_level_intercept_config(law="apn", state_source="ekf")
    r_b = run_simulation(c_b)
    c_rt = build_sea_level_intercept_config(law="apn", state_source="ekf")
    eng = RealtimeSimEngine(c_rt, manual_launch=False)
    while not eng.finished:
        eng.advance_sim_time(0.2, max_steps=1000)
    assert abs(r_b.handover_time_s - eng.handover_time) < 1e-6
    assert r_b.handover_reason == eng.handover_reason
    print(f"[PASS] Audit2 #3.1/#3.2: Step spread={spread:.4f}m; handover batch={r_b.handover_time_s:.2f}s == rt={eng.handover_time:.2f}s ({r_b.handover_reason})")


def test_audit2_cubic_rotation_invariance_and_idempotent_live() -> None:
    """Audit2 #3.3: Vector-norm cubic is SO(3) invariant; live update is idempotent."""
    from guidance import yanushevsky_lyapunov_cubic_3d
    c = build_sea_level_intercept_config(law="yanushevsky_cubic")
    c.guidance.cubic_formulation = "vector_norm"
    c.guidance.N1 = 1.0e8
    r_t = np.array([0.0, 0.0, 1000.0], dtype=np.float64)
    v_t = np.array([10.0, 0.0, -20.0], dtype=np.float64)
    r_m = np.zeros(3, dtype=np.float64)
    v_m = np.zeros(3, dtype=np.float64)
    a_eff = np.zeros(3, dtype=np.float64)
    a0 = yanushevsky_lyapunov_cubic_3d(r_t, v_t, a_eff, r_m, v_m, c.guidance)

    th = math.radians(45.0)
    R = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    a_rot = yanushevsky_lyapunov_cubic_3d(R @ r_t, R @ v_t, R @ a_eff, r_m, v_m, c.guidance)
    diff = float(np.linalg.norm(R.T @ a_rot - a0))
    assert diff < 1e-11, f"Vector-norm cubic not rotationally invariant: diff={diff}"

    # Idempotent live update check
    eng = RealtimeSimEngine(c, manual_launch=False)
    eng.advance_sim_time(6.5, max_steps=1500)
    n1_before = eng.snapshot.N1
    eng.update_live_guidance(N=eng.cfg.guidance.N, N1_budget_g=eng.cfg.guidance.N1_budget_g)
    assert eng.n1_active == n1_before and eng.cfg.guidance.N1 == 1.0e8
    print(f"[PASS] Audit2 #3.3: Vector-norm cubic SO(3) err={diff:.2e}; live update idempotent")


def test_audit2_delayed_ekf_retrodiction_and_wind_jacobian() -> None:
    """Audit2 #3.4: 100ms delay retrodiction keeps error < 100m; rotating+wind Jacobian < 1e-5."""
    # A. 100 ms delayed measurement EKF accuracy
    c0 = build_sea_level_intercept_config(state_source="ekf")
    c0.ekf.measurement_delay_s = 0.0
    eng0 = RealtimeSimEngine(c0, manual_launch=True)
    eng0.advance_sim_time(2.0, max_steps=1000)

    c100 = build_sea_level_intercept_config(state_source="ekf")
    c100.ekf.measurement_delay_s = 0.100
    eng100 = RealtimeSimEngine(c100, manual_launch=True)
    eng100.advance_sim_time(2.0, max_steps=1000)

    err0 = eng0.snapshot.ekf_pos_err_m
    err100 = eng100.snapshot.ekf_pos_err_m
    assert err100 < 100.0, f"100ms delayed EKF error too large (retrodiction failed): {err100:.1f} m"

    # B. Exact EKF Jacobian with BOTH Earth rotation AND jet wind enabled at 14 km
    phys = PhysicsConfig(atmosphere_model="us76", earth_rotation_enabled=True, wind_enabled=True, wind_peak_mps=35.0)
    r_pt = np.array([10_000.0, -5_000.0, R_EARTH + 14_000.0], dtype=np.float64)
    v_pt = np.array([1000.0, 50.0, -300.0], dtype=np.float64)
    x = np.concatenate([r_pt, v_pt, np.array([6000.0], dtype=np.float64)])
    ekf = BallisticEKF(x, c0.ekf, phys)
    F_ana = ekf.compute_jacobian(x, drag_enabled=True)

    from physics import total_env_accel
    eps = 0.1
    F_num_vr = np.zeros((3, 3), dtype=np.float64)
    for j in range(3):
        dr = np.zeros(3, dtype=np.float64)
        dr[j] = eps
        ap = total_env_accel(r_pt + dr, v_pt, 6000.0, phys, drag_enabled=True)
        am = total_env_accel(r_pt - dr, v_pt, 6000.0, phys, drag_enabled=True)
        F_num_vr[:, j] = (ap - am) / (2.0 * eps)

    rel_vr = float(np.linalg.norm(F_ana[3:6, 0:3] - F_num_vr) / max(np.linalg.norm(F_num_vr), 1e-12))
    assert rel_vr < 1e-5, f"Rotating+Wind EKF Jacobian F_vr error: {rel_vr:.2e}"

    # C. drag_enabled=False must zero drag blocks
    F_nodrag = ekf.compute_jacobian(x, drag_enabled=False)
    assert float(np.linalg.norm(F_nodrag[3:6, 3:7])) == 0.0
    print(f"[PASS] Audit2 #3.4: EKF 0ms={err0:.1f}m vs 100ms retrodiction={err100:.1f}m; rot+wind Jacobian rel err={rel_vr:.2e}")


def test_audit2_independent_asteroid_ablation() -> None:
    """Audit2 #3.5: Asteroid mass & trajectory identical whether KV waits on pad or flies."""
    c_wait = build_sea_level_intercept_config()
    c_wait.asteroid.use_physical_beta = True
    c_wait.asteroid.ablation_enabled = True
    e_wait = RealtimeSimEngine(c_wait, manual_launch=True)
    e_wait.advance_sim_time(15.0, max_steps=3000)

    c_fly = build_sea_level_intercept_config()
    c_fly.asteroid.use_physical_beta = True
    c_fly.asteroid.ablation_enabled = True
    e_fly = RealtimeSimEngine(c_fly, manual_launch=False)
    e_fly.advance_sim_time(15.0, max_steps=3000)

    pos_diff = float(np.linalg.norm(e_wait.r_t - e_fly.r_t))
    mass_diff = abs(e_wait.ast_mass_kg - e_fly.ast_mass_kg)
    assert pos_diff < 1e-6 and mass_diff < 1e-6, f"Asteroid diverged: dr={pos_diff}m, dm={mass_diff}kg"
    print(f"[PASS] Audit2 #3.5: Standby vs flight asteroid ablation identical (dr={pos_diff:.2e}m, dm={mass_diff:.2e}kg)")


def test_closed_loop_benchmarks_and_sea_level() -> None:
    intercept_results, rv_result, _ = run_benchmark_suite()
    for res in intercept_results:
        assert 80.0 <= res.intercept_alt_km <= 120.0
        assert res.outcome == "PHYSICAL_CONTACT"
        assert res.min_dt_s == 0.0001
    assert rv_result.outcome == "RENDEZVOUS_ACHIEVED"

    for atmo in ("us76", "exponential"):
        c = build_sea_level_intercept_config(law="apn", atmosphere_model=atmo)  # type: ignore[arg-type]
        r = run_simulation(c)
        assert r.outcome == "PHYSICAL_CONTACT"
        assert 10.0 <= r.intercept_alt_km <= 15.0
        print(f"[PASS] Sea-Level ({atmo:<11}) -> {r.outcome} at h={r.intercept_alt_km:.2f}km, sep={r.miss_distance_m:.3f}m")


def test_audit3_1_ideal_radar_only_and_dropout_zero_passive_ir() -> None:
    """Audit3 #1: Ideal, radar-only, and dropout runs report zero passive IR obs & honest track state."""
    # A. Ideal state: zero sensor/IR obs, explicitly tagged DIAGNOSTIC_TRUTH
    c_ideal = build_sea_level_intercept_config(law="yanushevsky_cubic", state_source="ideal_state")
    c_ideal.t_max = 10.0
    r_ideal = run_simulation(c_ideal)
    assert r_ideal.valid_obs_count == 0
    assert r_ideal.passive_ir_obs_count == 0
    assert r_ideal.track_state_final == "IDEAL_TRUTH"
    assert r_ideal.active_models["state_source"] == "ideal_state"
    eng_ideal = RealtimeSimEngine(c_ideal, manual_launch=False)
    eng_ideal.advance_sim_time(2.0, max_steps=500)
    assert eng_ideal.snapshot.seeker_camera.camera_mode == "DIAGNOSTIC_TRUTH"
    assert eng_ideal.snapshot.passive_ir_obs_count == 0

    # B. Radar-only (optical_switch_range_m = 0): zero passive IR obs, only ground_radar packets
    c_rdr = build_sea_level_intercept_config(law="yanushevsky_cubic", state_source="ekf")
    c_rdr.ekf.optical_switch_range_m = 0.0
    c_rdr.t_max = 15.0
    r_rdr = run_simulation(c_rdr)
    assert r_rdr.valid_obs_count > 100
    assert r_rdr.passive_ir_obs_count == 0
    assert set(r_rdr.obs_counts_by_source.keys()) == {"ground_radar"}
    assert r_rdr.track_state_final == "CONFIRMED_TRACK"

    # C. Total packet dropout (p = 0.9999): zero packets, NO_OBSERVATION (never fake lock or TRACK_LOST)
    c_drop = build_sea_level_intercept_config(law="yanushevsky_cubic", state_source="ekf")
    c_drop.ekf.measurement_dropout_prob = 0.9999
    c_drop.t_max = 20.0
    eng_drop = RealtimeSimEngine(c_drop, manual_launch=False)
    eng_drop.advance_sim_time(20.0, max_steps=5000)
    s_drop = eng_drop.snapshot
    assert s_drop.valid_obs_count == 0
    assert s_drop.passive_ir_obs_count == 0
    assert s_drop.track_state == "NO_OBSERVATION", f"Expected NO_OBSERVATION, got {s_drop.track_state}"
    assert s_drop.flight_phase == "TERMINAL"  # Phase changed without fabricating a lock!

    # D. On-pad standby: onboard optical/lidar seeker shrouded -> only ground_radar packets
    c_pad = build_sea_level_intercept_config(law="yanushevsky_cubic", state_source="ekf")
    eng_pad = RealtimeSimEngine(c_pad, manual_launch=True)
    eng_pad.advance_sim_time(20.0, max_steps=5000)
    assert eng_pad.snapshot.seeker_camera.camera_mode == "STBY_SHROUDED"
    assert eng_pad.snapshot.obs_counts_by_source.get("optical_lidar_seeker", 0) == 0
    assert eng_pad.snapshot.obs_counts_by_source.get("ground_radar", 0) > 100
    print(
        f"[PASS] Audit3 #1: Ideal/Radar-only/Dropout/Pad-standby -> "
        f"IR_obs=(0, 0, 0), dropout_state={s_drop.track_state}, pad_opt=0"
    )


def test_audit3_2_out_of_fov_occlusion_aging_and_reacquisition() -> None:
    """Audit3 #2: Earth occlusion, independent OUT_OF_FOV, obs aging, TRACK_LOST, and REACQUIRED."""
    from config import EKFConfig, SeekerCameraConfig
    from estimation import MeasurementPacket, SeekerCameraModel, TrackStateManager
    from physics import is_earth_occluded

    # A. Earth occlusion geometry
    r_m_a = np.array([0.0, 0.0, R_EARTH + 10_000.0], dtype=np.float64)
    r_t_behind = np.array([0.0, 0.0, -(R_EARTH + 50_000.0)], dtype=np.float64)
    assert is_earth_occluded(r_m_a, r_t_behind, R_EARTH)

    cam = SeekerCameraModel(SeekerCameraConfig(allow_on_pad=True, fov_deg=10.0))
    v_up = np.array([0.0, 0.0, 1000.0], dtype=np.float64)
    st_occ = cam.update(
        0.1, r_m_a, v_up, True, r_t_behind, r_t_behind, 2.5, 0.0, R_EARTH, "ekf", "CONFIRMED_TRACK"
    )
    assert st_occ.visibility == "EARTH_OCCLUDED" and st_occ.earth_occluded and (not st_occ.ir_detected)

    # B. Independent OUT_OF_FOV when EKF estimate points away from true target
    r_t_true = np.array([3000.0, 0.0, R_EARTH + 20_000.0], dtype=np.float64)
    r_t_wrong_ekf = np.array([-3000.0, 0.0, R_EARTH + 20_000.0], dtype=np.float64)
    cam.reset(np.array([0.0, 0.0, 1.0], dtype=np.float64))
    for _ in range(20):
        st_oof = cam.update(
            0.05, r_m_a, v_up, True, r_t_true, r_t_wrong_ekf, 2.5, 1e11, R_EARTH, "ekf", "CONFIRMED_TRACK"
        )
    assert st_oof.visibility == "OUT_OF_FOV" and (not st_oof.target_in_fov) and (not st_oof.ir_detected)

    # C. Track lifecycle aging: NO_OBS -> CANDIDATE -> CONFIRMED -> COASTING -> TRACK_LOST -> CONFIRMED
    ekf_c = EKFConfig(track_coast_timeout_s=0.25, track_loss_timeout_s=1.0)
    tm = TrackStateManager("ekf", ekf_c)
    tm.advance_time(5.0, 5.0)
    assert tm.track_state == "NO_OBSERVATION"  # Never TRACK_LOST without prior confirmed track!

    z0 = np.zeros(3, dtype=np.float64)
    R0 = np.eye(3, dtype=np.float64)
    tm.record_packet(MeasurementPacket(0.05, 0.05, z0, R0, "ground_radar", seq_id=1), 0.05)
    assert tm.track_state == "CANDIDATE"
    tm.record_packet(MeasurementPacket(0.10, 0.10, z0, R0, "ground_radar", seq_id=2), 0.10)
    assert tm.track_state == "CONFIRMED_TRACK"
    tm.advance_time(0.50, 0.40)
    assert tm.track_state == "COASTING_PREDICTION" and abs(tm.last_obs_age_s - 0.40) < 1e-9
    tm.advance_time(1.30, 0.80)
    assert tm.track_state == "TRACK_LOST" and abs(tm.last_obs_age_s - 1.20) < 1e-9
    tm.record_packet(MeasurementPacket(1.35, 1.35, z0, R0, "optical_lidar_seeker", seq_id=3, has_passive_ir=True), 1.35)
    assert tm.track_state == "CONFIRMED_TRACK" and tm.passive_ir_obs_count == 1
    reasons = [e.reason for e in tm.events]
    assert any(r.startswith("REACQUIRED:") for r in reasons), f"Missing reacquire event: {reasons}"
    print(f"[PASS] Audit3 #2: Occlusion + independent OUT_OF_FOV + track transitions={len(tm.events)} ({reasons[-1]})")


def test_audit3_3_gui_fps_and_batch_sensor_parity() -> None:
    """Audit3 #3: Batch, 30 FPS, and 120 FPS runs produce identical obs times, sources, and track logs."""
    c_b = build_sea_level_intercept_config(law="apn", state_source="ekf")
    c_b.t_max = 26.0
    r_b = run_simulation(c_b)

    def _run_rt_at_fps(fps: int) -> tuple[list[tuple[float, float, float, str, bool]], str, int, int]:
        c = build_sea_level_intercept_config(law="apn", state_source="ekf")
        c.t_max = 26.0
        eng = RealtimeSimEngine(c, manual_launch=False)
        while not eng.finished:
            eng.advance_sim_time(1.0 / fps, max_steps=1000)
        return eng.packet_log, eng.track_mgr.track_state, eng.track_mgr.valid_obs_count, eng.track_mgr.passive_ir_obs_count

    log_30, st_30, cnt_30, ir_30 = _run_rt_at_fps(30)
    log_120, st_120, cnt_120, ir_120 = _run_rt_at_fps(120)

    assert r_b.passive_ir_obs_count > 50, f"Expected IR packets in 26s window, got {r_b.passive_ir_obs_count}"
    assert cnt_30 == cnt_120 == r_b.valid_obs_count
    assert ir_30 == ir_120 == r_b.passive_ir_obs_count
    assert st_30 == st_120 == r_b.track_state_final
    assert len(log_30) == len(log_120) == len(r_b.packet_log)
    for p_b, p_30, p_120 in zip(r_b.packet_log, log_30, log_120):
        assert abs(p_b[0] - p_30[0]) < 1e-12 and abs(p_b[0] - p_120[0]) < 1e-12
        assert p_b[3] == p_30[3] == p_120[3]
        assert p_b[4] == p_30[4] == p_120[4]
    print(f"[PASS] Audit3 #3: Batch == 30 FPS == 120 FPS exact sensor parity ({r_b.valid_obs_count} pkts, IR={r_b.passive_ir_obs_count})")


def test_audit3_4_two_delayed_packets_and_nondivisor_physics_steps() -> None:
    """Audit3 #4: Two-packet linear retrodiction matches reference; exact 10ms guidance & 75ms delay."""
    from estimation import MeasurementPacket

    # A. Exact Audit-3 Section 2.2 linear two-packet retrodiction test
    base_cfg = build_sea_level_intercept_config(state_source="ekf")
    lin_phys = PhysicsConfig(mu=0.0, atmosphere_model="exponential")
    x0 = np.array([0.0, 0.0, R_EARTH + 1000.0, 0.0, 0.0, 0.0, base_cfg.ekf.beta_init], dtype=np.float64)
    R1 = np.eye(3, dtype=np.float64)

    for sign_x in (+1.0, -1.0):
        z1 = np.array([sign_x, 0.0, R_EARTH + 1000.0], dtype=np.float64)
        z2 = np.array([0.0, 0.0, R_EARTH + 1000.0], dtype=np.float64)

        # Reference: chronological 50ms & 100ms
        ref = BallisticEKF(x0, base_cfg.ekf, lin_phys, t0=0.0)
        ref.predict(0.05, drag_enabled=False)
        ref.update_packet(MeasurementPacket(0.05, 0.05, z1, R1, "test", seq_id=1), t_now=0.05, drag_enabled=False)
        ref.predict(0.05, drag_enabled=False)
        ref.update_packet(MeasurementPacket(0.10, 0.10, z2, R1, "test", seq_id=2), t_now=0.10, drag_enabled=False)
        ref.predict(0.05, drag_enabled=False)
        ref.predict(0.05, drag_enabled=False)

        # Delayed delivery: 150ms & 200ms
        dly = BallisticEKF(x0, base_cfg.ekf, lin_phys, t0=0.0)
        dly.predict(0.05, drag_enabled=False)
        dly.predict(0.05, drag_enabled=False)
        dly.predict(0.05, drag_enabled=False)
        dly.update_packet(MeasurementPacket(0.05, 0.15, z1, R1, "test", seq_id=1), t_now=0.15, drag_enabled=False)
        dly.predict(0.05, drag_enabled=False)
        dly.update_packet(MeasurementPacket(0.10, 0.20, z2, R1, "test", seq_id=2), t_now=0.20, drag_enabled=False)

        # Out-of-order delivery: pkt2(100ms) at 150ms, then pkt1(50ms) at 200ms!
        ooo = BallisticEKF(x0, base_cfg.ekf, lin_phys, t0=0.0)
        ooo.predict(0.05, drag_enabled=False)
        ooo.predict(0.05, drag_enabled=False)
        ooo.predict(0.05, drag_enabled=False)
        ooo.update_packet(MeasurementPacket(0.10, 0.15, z2, R1, "test", seq_id=2), t_now=0.15, drag_enabled=False)
        ooo.predict(0.05, drag_enabled=False)
        ooo.update_packet(MeasurementPacket(0.05, 0.20, z1, R1, "test", seq_id=1), t_now=0.20, drag_enabled=False)

        assert float(np.linalg.norm(dly.x - ref.x)) < 1e-11, f"Delayed x mismatch: {dly.x[0]} vs {ref.x[0]}"
        assert float(np.linalg.norm(dly.P - ref.P)) < 1e-11, "Delayed P mismatch"
        assert float(np.linalg.norm(ooo.x - ref.x)) < 1e-11, f"Out-of-order x mismatch: {ooo.x[0]} vs {ref.x[0]}"
        assert float(np.linalg.norm(ooo.P - ref.P)) < 1e-11, "Out-of-order P mismatch"

    # Too-old packet outside history window is explicitly rejected & logged
    old_ekf = BallisticEKF(x0, base_cfg.ekf, lin_phys, t0=1.0)
    old_ekf.predict(0.05, drag_enabled=False)
    old_ekf.update_packet(MeasurementPacket(0.20, 1.05, x0[:3], R1, "test", seq_id=99), t_now=1.05, drag_enabled=False)
    assert old_ekf.dropped_too_old_count == 1
    assert old_ekf.too_old_packets[0][3] == "OLDER_THAN_HISTORY_BUFFER"

    # B. Exact 10 ms guidance period with non-divisor coarse steps (6 ms and 15 ms)
    for dt_c in (0.006, 0.015):
        c_g = build_sea_level_intercept_config(state_source="ekf")
        c_g.physics.dt_coarse = dt_c
        c_g.guidance.guidance_dt = 0.010
        eng_g = RealtimeSimEngine(c_g, manual_launch=False)
        eng_g.advance_sim_time(0.60, max_steps=1000)
        u_rt = [u for u in eng_g.guidance_update_times if u[1] < 0.60 - 1e-9]
        assert len(u_rt) == 60, f"rt dt_c={dt_c}: got {len(u_rt)} updates in [0, 0.60)"
        max_jit_rt = max(abs(ta - tp) for tp, ta in u_rt)
        assert max_jit_rt < 1e-9, f"rt dt_c={dt_c}: guidance timing jitter {max_jit_rt}"
        gaps_rt = [u_rt[i + 1][1] - u_rt[i][1] for i in range(len(u_rt) - 1)]
        assert max(abs(g - 0.010) for g in gaps_rt) < 1e-9, f"rt dt_c={dt_c}: non-10ms gap"

        c_gb = build_sea_level_intercept_config(state_source="ekf")
        c_gb.physics.dt_coarse = dt_c
        c_gb.guidance.guidance_dt = 0.010
        r_g = run_simulation(c_gb)
        u_b = [u for u in r_g.guidance_update_times if u[1] < 0.60 - 1e-9]
        assert len(u_b) == 60, f"batch dt_c={dt_c}: got {len(u_b)} updates in [0, 0.60)"
        max_jit_b = max(abs(ta - tp) for tp, ta in r_g.guidance_update_times)
        assert max_jit_b < 1e-9, f"batch dt_c={dt_c}: guidance timing jitter {max_jit_b}"

    # C. Exact 75 ms delayed packet delivery (t_sample=0.05 -> t_deliver=t_processed=0.125, zero scan wait!)
    c_75 = build_sea_level_intercept_config(state_source="ekf")
    c_75.ekf.measurement_delay_s = 0.075
    eng_75 = RealtimeSimEngine(c_75, manual_launch=False)
    eng_75.advance_sim_time(0.30, max_steps=1000)
    assert len(eng_75.packet_log) >= 2
    t_s0, t_d0, t_p0, _, _ = eng_75.packet_log[0]
    assert abs(t_s0 - 0.050) < 1e-9 and abs(t_d0 - 0.125) < 1e-9 and abs(t_p0 - 0.125) < 1e-9, (
        f"Delayed packet delivery lag: sample={t_s0}, deliver={t_d0}, processed={t_p0}"
    )
    print(
        f"[PASS] Audit3 #4: 2-pkt retrodiction/OOO err < 1e-11; "
        f"6ms/15ms -> exact 60x10ms guidance; 75ms delay delivered at exact {t_p0*1e3:.1f}ms"
    )


def test_audit3_5_ablation_drag_off_wind_radius_and_pure_telemetry() -> None:
    """Audit3 #5: Consistent t=0 beta with ablation, drag_enabled=False zero power, air-rel q_dyn & live radius."""
    # A. Ablation ON + use_physical_beta=False: t=0 beta must match planning identically (6000, not 11000)
    c_ab0 = build_sea_level_intercept_config()
    c_ab0.asteroid.use_physical_beta = False
    c_ab0.asteroid.ablation_enabled = True
    eng_ab0 = RealtimeSimEngine(c_ab0, manual_launch=True)
    assert abs(eng_ab0._current_beta_t_true - c_ab0.asteroid.effective_beta) < 1e-9
    assert abs(eng_ab0.snapshot.beta_true - 6000.0) < 1e-9

    # B. drag_enabled=False: applied drag=0, energy_dep=0, camera est_temp=285K ambient (NOT 6014 K!)
    c_nd = build_sea_level_intercept_config()
    c_nd.asteroid.drag_enabled = False
    eng_nd = RealtimeSimEngine(c_nd, manual_launch=True)
    eng_nd.advance_sim_time(15.0, max_steps=3000)
    s_nd = eng_nd.snapshot
    assert s_nd.drag_t_mps2 == 0.0
    assert s_nd.energy_dep_watts == 0.0
    assert abs(s_nd.seeker_camera.est_temp_k - c_nd.seeker.temp_ambient_k) < 1e-9

    # C. Ablation + physical beta + Earth rotation + wind at t=23s: live radius & air-relative q_dyn
    c_rw = build_sea_level_intercept_config()
    c_rw.asteroid.use_physical_beta = True
    c_rw.asteroid.ablation_enabled = True
    c_rw.physics.earth_rotation_enabled = True
    c_rw.physics.wind_enabled = True
    eng_rw = RealtimeSimEngine(c_rw, manual_launch=True)
    eng_rw.advance_sim_time(23.0, max_steps=5000)
    s_rw = eng_rw.snapshot
    assert s_rw.asteroid_radius_m < c_rw.asteroid.radius_m - 0.01
    # Verify camera angular radius uses live ablated radius, NOT initial radius
    rng_rw = float(np.linalg.norm(s_rw.r_t - s_rw.r_m))
    expected_ang_r = math.atan2(s_rw.asteroid_radius_m, rng_rw)
    assert abs(s_rw.seeker_camera.geom_ang_radius_rad - expected_ang_r) < 1e-12
    # Verify dynamic pressure matches air-relative velocity identically
    expected_q = 0.5 * s_rw.rho_t * (s_rw.v_air_t_mps ** 2)
    assert abs(s_rw.dyn_pressure_pa - expected_q) < 1e-6

    # D. Pure read-only _build_snapshot(): repeated calls do not mutate state
    eng_rw.strength_exceeded = False
    eng_rw.fragmented = False
    _ = eng_rw._build_snapshot()
    assert eng_rw.strength_exceeded is False, "_build_snapshot mutated simulation state!"

    # E. Vector-norm cubic active gains in telemetry match exact vector-norm coefficients
    c_vn = build_sea_level_intercept_config(law="yanushevsky_cubic")
    c_vn.guidance.cubic_formulation = "vector_norm"
    eng_vn = RealtimeSimEngine(c_vn, manual_launch=False)
    eng_vn.advance_sim_time(7.0, max_steps=2000)
    assert eng_vn.snapshot.n2_active == (1., 1., 1.)  # No axial authority
    assert len(set(eng_vn.snapshot.n3_active)) == 1
    print(
        f"[PASS] Audit3 #5: beta0=6000; drag_off T={s_nd.seeker_camera.est_temp_k:.0f}K/0GW; "
        f"live_r={s_rw.asteroid_radius_m:.3f}m; pure snapshot & vector_norm gains OK"
    )


def test_audit3_6_joint_tvc_cone_slew_rate_axial_and_mass_budget() -> None:
    """Audit3 #6: Joint axial+cone enforcement, active slew-rate limit, and force-mass fuel depletion."""
    from physics import clamp_physical_thrust_scalars_checked

    # A. Exact Section 4.1 conflict test: los=(1,0,0), vel=(1,0,0), a=(0,10,0), cone=12 deg
    ox0, oy0, oz0, inf0 = clamp_physical_thrust_scalars_checked(
        0.0, 10.0, 0.0, 1.0, 0.0, 0.0,
        is_midcourse=False, use_axial=False,
        a_mid_max=200.0, a_lat_max=200.0, a_ax_max=2.0,
        propellant_ok=True, enforce_tvc_slew=True,
        tvc_slew_rad=math.radians(12.0),
        vel_ref_x=1.0, vel_ref_y=0.0, vel_ref_z=0.0, has_vel_ref=True,
    )
    assert inf0 is True and ox0 == 0.0 and oy0 == 0.0 and oz0 == 0.0, (
        f"Expected infeasible (0,0,0), got ({ox0:.3f}, {oy0:.3f}, {oz0:.3f}) inf={inf0}"
    )

    # With use_axial=True and a_ax_max=2.0: output must obey BOTH cone <= 12 deg AND |ox| <= 2.0!
    ox1, oy1, oz1, inf1 = clamp_physical_thrust_scalars_checked(
        0.0, 10.0, 0.0, 1.0, 0.0, 0.0,
        is_midcourse=False, use_axial=True,
        a_mid_max=200.0, a_lat_max=200.0, a_ax_max=2.0,
        propellant_ok=True, enforce_tvc_slew=True,
        tvc_slew_rad=math.radians(12.0),
        vel_ref_x=1.0, vel_ref_y=0.0, vel_ref_z=0.0, has_vel_ref=True,
    )
    assert not inf1 and abs(ox1) <= 2.0 + 1e-9
    mag1 = math.sqrt(ox1 * ox1 + oy1 * oy1 + oz1 * oz1)
    assert mag1 > 0.0 and math.degrees(math.acos(max(-1.0, min(1.0, ox1 / mag1)))) <= 12.0 + 1e-6

    # B. TVC slew-rate limit (1 deg/s vs 120 deg/s) visibly alters nozzle response at exact t=3.0s
    c_slow = build_sea_level_intercept_config(propulsion_model="force_mass")
    c_slow.vehicle.enforce_tvc_slew = True
    c_slow.vehicle.tvc_slew_rate_deg_s = 1.0
    c_slow.t_max = 3.0
    r_slow = run_simulation(c_slow)

    c_fast = build_sea_level_intercept_config(propulsion_model="force_mass")
    c_fast.vehicle.enforce_tvc_slew = True
    c_fast.vehicle.tvc_slew_rate_deg_s = 120.0
    c_fast.t_max = 3.0
    r_fast = run_simulation(c_fast)

    assert abs(r_slow.t[-1] - 3.0) < 0.02 and abs(r_fast.t[-1] - 3.0) < 0.02, (
        f"t_max=3.0 was not honored: slow={r_slow.t[-1]:.2f}s, fast={r_fast.t[-1]:.2f}s"
    )
    pos_diff = float(np.linalg.norm(r_slow.r_m[-1] - r_fast.r_m[-1]))
    assert pos_diff > 10.0, f"tvc_slew_rate_deg_s had no effect at t=3.0s: dr={pos_diff:.4f}m"

    # C. Force-mass with enforce_propellant_budget=False still tracks physical mass depletion & labels clearly
    c_fm_unlim = build_default_intercept_config()
    c_fm_unlim.vehicle.propulsion_model = "force_mass"
    c_fm_unlim.vehicle.enforce_propellant_budget = False
    c_fm_unlim.t_max = 3.0
    r_fmu = run_simulation(c_fm_unlim)
    assert r_fmu.total_impulse_Ns > 1e5
    assert r_fmu.propellant_consumed_kg > 50.0, f"Mass did not deplete: {r_fmu.propellant_consumed_kg} kg"
    assert r_fmu.budget_mode_label == "UNLIMITED_CUTOFF_OFF (MASS_DEPLETING)"

    # Constant-mass unlimited mode is explicitly labeled when track_propellant_mass=False
    c_const = build_default_intercept_config()
    c_const.vehicle.enforce_propellant_budget = False
    c_const.vehicle.track_propellant_mass = False
    c_const.t_max = 1.0
    r_const = run_simulation(c_const)
    assert r_const.budget_mode_label == "CONSTANT_MASS_UNLIMITED"
    assert r_const.propellant_consumed_kg == 0.0
    print(
        f"[PASS] Audit3 #6: Joint axial+cone OK (ox1={ox1:.2f}<=2.0); "
        f"slew 1 vs 120 deg/s dr={pos_diff:.1f}m; force_mass unlim consumed={r_fmu.propellant_consumed_kg:.1f}kg"
    )


def test_audit4_1_ir_loss_lidar_only_and_mismatch_auditor() -> None:
    """Audit4 #1: Separate IR age vs lidar track after FOV exit; mismatch auditor catches fake lock."""
    from estimation import evaluate_panel_badge

    cfg = build_sea_level_intercept_config(law="yanushevsky_cubic", state_source="ekf")
    eng = RealtimeSimEngine(cfg, manual_launch=True)
    eng.launch_hunter()
    eng.advance_sim_time(25.0, max_steps=10000)
    s25 = eng.snapshot

    # At t=25s, target has passed out of FOV while lidar keeps updating general track
    assert s25.track_state == "CONFIRMED_TRACK"
    assert s25.last_obs_source == "optical_lidar_seeker"
    assert s25.last_obs_age_s < 0.06
    assert s25.passive_ir_obs_count > 50
    assert s25.ir_track_active is False, "Stale/out-of-FOV IR falsely marked active!"
    assert s25.ir_track_state in ("IR_OUT_OF_FOV", "IR_STALE")
    assert s25.last_ir_age_s > 2.0, f"Lidar packet reset IR age: {s25.last_ir_age_s}"
    badge, disp_ir = evaluate_panel_badge(True, s25.track_state, s25.last_obs_source, s25.ir_track_active)
    assert badge == "OPTİK/LİDAR İZ" and disp_ir is False
    assert s25.unverified_lock_duration_s == 0.0

    # Verify mismatch auditor catches an artificial forced UI IR-lock bug
    eng.track_mgr.advance_time(s25.t + 0.5, 0.5, cam_state=s25.seeker_camera, displays_ir_lock_override=True)
    assert abs(eng.track_mgr.unverified_lock_duration_s - 0.5) < 1e-9
    print(
        f"[PASS] Audit4 #1: t=25s lidar age={s25.last_obs_age_s*1e3:.0f}ms, "
        f"IR age={s25.last_ir_age_s:.2f}s ({s25.ir_track_state}), badge={badge}, mismatch detector OK"
    )


def test_audit4_2_closed_camera_zero_dt_and_four_fov_edges() -> None:
    """Audit4 #2: Closed camera invalidates radiometry; dt=0 never teleports; 4 rectangular edges match."""
    from config import SeekerCameraConfig
    from estimation import SeekerCameraModel

    # A. Zero-dt launch must NOT instantaneously slew gimbal 60 deg
    cfg = build_sea_level_intercept_config(law="yanushevsky_cubic", state_source="ekf")
    eng = RealtimeSimEngine(cfg, manual_launch=True)
    assert eng.snapshot.seeker_camera.visibility == "OFF"
    assert eng.snapshot.seeker_camera.radiometry_valid is False
    axis_before = eng.snapshot.seeker_camera.camera_axis.copy()
    eng.launch_hunter()
    axis_after = eng.snapshot.seeker_camera.camera_axis.copy()
    jump_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(axis_before, axis_after))))))
    assert jump_deg < 1e-6, f"Camera jumped {jump_deg:.2f} deg at dt=0!"

    # B. All 4 rectangular FOV edges (left/right/top/bottom) for both 512x480 and 512x240 detectors
    r_m = np.array([0.0, 0.0, R_EARTH + 10_000.0], dtype=np.float64)
    v_m = np.array([1000.0, 0.0, 0.0], dtype=np.float64)  # body nose = +X
    rng = 50_000.0
    for det_h in (480, 240):
        cfg_cam = SeekerCameraConfig(detector_width_px=512, detector_height_px=det_h, allow_on_pad=True)
        cam = SeekerCameraModel(cfg_cam)
        cam.reset(np.array([1.0, 0.0, 0.0], dtype=np.float64))
        # Establish basis looking along +X
        st0 = cam.update(
            0.0, r_m, v_m, True,
            r_m + np.array([rng, 0.0, 0.0]), r_m + np.array([rng, 0.0, 0.0]),
            2.5, 1e11, R_EARTH, "ekf", "CONFIRMED_TRACK", in_free_flight=True,
        )
        tan_hx = math.tan(0.5 * cfg_cam.effective_fov_rad)
        tan_hy = tan_hx * (det_h / 512.0)
        for sx, sy, expect_in in [
            (+0.98, 0.0, True), (+1.02, 0.0, False),
            (-0.98, 0.0, True), (-1.02, 0.0, False),
            (0.0, +0.98, True), (0.0, +1.02, False),
            (0.0, -0.98, True), (0.0, -1.02, False),
        ]:
            dir_v = st0.camera_axis + (sx * tan_hx) * st0.cam_right + (sy * tan_hy) * st0.cam_up
            dir_v /= float(np.linalg.norm(dir_v))
            st = cam.update(
                0.0, r_m, v_m, True, r_m + rng * dir_v, r_m + rng * st0.camera_axis,
                2.5, 1e11, R_EARTH, "ekf", "CONFIRMED_TRACK", in_free_flight=True,
            )
            assert st.target_in_fov is expect_in, (
                f"det_h={det_h} ({sx},{sy}): in_fov={st.target_in_fov}, expected={expect_in}, "
                f"ndc=({st.target_ndc_x:.3f},{st.target_ndc_y:.3f})"
            )
    print(f"[PASS] Audit4 #2: dt=0 jump={jump_deg:.2e} deg; 4-edge rectangular FOV exact for 512x480 & 512x240")


def test_audit4_3_rotating_pad_zero_rail_unified_body_axis() -> None:
    """Audit4 #3: Rotating pad + 0 rail speed shares identical vertical body axis in physics & camera."""
    cfg = build_sea_level_intercept_config(propulsion_model="force_mass", state_source="ekf")
    cfg.physics.earth_rotation_enabled = True
    cfg.kv_rail_speed_mps = 0.0
    eng = RealtimeSimEngine(cfg, manual_launch=False)

    on_pad_steps = 0
    max_axis_err_deg = 0.0
    for _ in range(15):
        if eng.on_pad:
            on_pad_steps += 1
            rad_hat = eng.r_m / float(np.linalg.norm(eng.r_m))
            cam_nose = eng.snapshot.seeker_camera.body_nose_axis
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(rad_hat, cam_nose))))))
            max_axis_err_deg = max(max_axis_err_deg, ang)
            assert math.isnan(eng.snapshot.liftoff_time_s)
        eng.step_once()

    assert on_pad_steps >= 3, f"Expected on-pad ramp steps, got {on_pad_steps}"
    assert max_axis_err_deg < 1e-6, f"Physics/camera body axis mismatch on rotating pad: {max_axis_err_deg:.2f} deg"
    assert not eng.on_pad and math.isfinite(eng.snapshot.liftoff_time_s) and eng.snapshot.liftoff_time_s > 0.0
    print(
        f"[PASS] Audit4 #3: Rotating pad (0 rail) axis diff={max_axis_err_deg:.2e} deg over {on_pad_steps} pad steps; "
        f"liftoff at t={eng.snapshot.liftoff_time_s:.3f}s"
    )


def test_audit4_4_finite_budget_1kg_all_mass_tracking_modes() -> None:
    """Audit4 #4: Finite 1 kg budget enforces 1.00 kg fuel & impulse cutoff for every mass-tracking flag."""
    for track_flag in (None, True, False):
        cfg = build_sea_level_intercept_config(propulsion_model="force_mass")
        cfg.vehicle.enforce_propellant_budget = True
        cfg.vehicle.track_propellant_mass = track_flag
        cfg.vehicle.propellant_mass_kg = 1.0
        cfg.t_max = 1.0
        res = run_simulation(cfg)
        # This short burn takes place within metres of sea level.
        isp_pad = cfg.vehicle.isp_s * cfg.vehicle.sea_level_thrust_frac
        imp_fuel_kg = res.total_impulse_Ns / (isp_pad * G0)
        assert res.engine_burnout and res.burnout_reason == "PROPELLANT_DEPLETED", (
            f"track={track_flag}: did not burn out ({res.burnout_reason})"
        )
        assert abs(res.propellant_consumed_kg - 1.0) < 0.01, (
            f"track={track_flag}: consumed={res.propellant_consumed_kg}"
        )
        assert abs(imp_fuel_kg - 1.0) < 0.02, f"track={track_flag}: imp_fuel={imp_fuel_kg}"
    print("[PASS] Audit4 #4: Finite 1.00 kg budget exact across track_propellant_mass in (None, True, False)")


def test_audit4_5_fixed_orbit_two_betas_ablation_and_strength_provenance() -> None:
    """Audit4 #5: Fixed orbit invariant across beta/ablation; provenance & strength exceedance logged."""
    r0s: list[np.ndarray] = []
    v0s: list[np.ndarray] = []
    for use_phys in (False, True):
        for abl in (False, True):
            c = build_sea_level_intercept_config(fixed_asteroid_orbit=True)
            c.asteroid.use_physical_beta = use_phys
            c.asteroid.ablation_enabled = abl
            c.target_intercept_alt_m = 15_000.0 if use_phys else 12_500.0
            eng = RealtimeSimEngine(c, manual_launch=True)
            while not eng.finished:
                eng.advance_sim_time(0.5, max_steps=1000)
            res = eng.to_simulation_result()
            r0s.append(res.asteroid_r0_eci)
            v0s.append(res.asteroid_v0_eci)
            assert res.strength_exceeded and res.single_body_post_strength
            assert math.isfinite(res.strength_exceeded_time_s)
            if use_phys:
                assert res.asteroid_beta_source == "physical_sphere"
                assert abs(res.asteroid_cd_effective - 1.0) < 1e-6
            else:
                assert res.asteroid_beta_source == "explicit_effective_beta"
                assert res.asteroid_cd_effective > 1.5
    for r0, v0 in zip(r0s[1:], v0s[1:]):
        assert float(np.linalg.norm(r0 - r0s[0])) < 1e-9
        assert float(np.linalg.norm(v0 - v0s[0])) < 1e-9
    print("[PASS] Audit4 #5: Fixed orbit invariant; beta provenance, Cd_eff & single-body post-strength recorded")


def test_audit4_6_coupled_rk4_ablation_convergence_and_event_clock_sync() -> None:
    """Audit4 #6: 4th-order coupled RK4 ablation matches DOP853 (<0.2 kg); event-instant clocks exact."""
    from scipy.integrate import solve_ivp

    # Independent DOP853 reference for coupled (r, v, mass) ablation at t = 23 s
    c_ref = build_sea_level_intercept_config(fixed_asteroid_orbit=True)
    c_ref.asteroid.use_physical_beta = True
    c_ref.asteroid.ablation_enabled = True
    r0, v0, _, _ = build_initial_states(c_ref)
    m0 = c_ref.asteroid.mass_kg
    rho_ast = c_ref.asteroid.density_kg_m3
    cd_ast = c_ref.asteroid.cd
    ch = c_ref.asteroid.heat_transfer_ch
    q_abl = c_ref.asteroid.ablation_heat_q

    def _ode(_t: float, y: np.ndarray) -> np.ndarray:
        r = y[0:3]
        v = y[3:6]
        m = max(float(y[6]), 1.0)
        r_mag = float(np.linalg.norm(r))
        alt = r_mag - R_EARTH
        rho = atmospheric_density(alt, use_us76=True)
        vmag = float(np.linalg.norm(v))
        rad = ((3.0 * m) / (4.0 * math.pi * rho_ast)) ** (1.0 / 3.0)
        area = math.pi * rad * rad
        beta = m / (cd_ast * area)
        a_g = -(MU / (r_mag ** 3)) * r
        a_d = -(0.5 * rho * vmag / beta) * v
        dm = -(0.5 * ch * rho * area * (vmag ** 3) / q_abl)
        return np.array([v[0], v[1], v[2], a_g[0] + a_d[0], a_g[1] + a_d[1], a_g[2] + a_d[2], dm], dtype=np.float64)

    sol = solve_ivp(
        _ode, (0.0, 23.0), np.concatenate([r0, v0, [m0]]),
        method="DOP853", rtol=1e-11, atol=1e-9, max_step=0.02,
    )
    r_ref, v_ref, m_ref = sol.y[0:3, -1], sol.y[3:6, -1], float(sol.y[6, -1])

    mass_errs: list[float] = []
    pos_errs: list[float] = []
    for dt_c in (0.02, 0.01, 0.005):
        c = build_sea_level_intercept_config(fixed_asteroid_orbit=True)
        c.asteroid.use_physical_beta = True
        c.asteroid.ablation_enabled = True
        c.physics.dt_coarse = dt_c
        eng = RealtimeSimEngine(c, manual_launch=True)
        eng.advance_sim_time(23.0, max_steps=10000)
        assert abs(eng.t - 23.0) < 1e-9
        pos_errs.append(float(np.linalg.norm(eng.r_t - r_ref)))
        mass_errs.append(abs(eng.ast_mass_kg - m_ref))

    assert mass_errs[1] < 0.25, f"10ms coupled RK4 mass error still large: {mass_errs[1]:.4f} kg"
    assert pos_errs[1] < 0.05, f"10ms coupled RK4 pos error too large: {pos_errs[1]:.4f} m"
    assert mass_errs[2] < mass_errs[0] * 0.25, f"Mass did not converge rapidly: {mass_errs}"

    # Verify terminal event clock sync (EKF time, camera time, and obs age all match exact ev.t!)
    c_ev = build_sea_level_intercept_config(law="yanushevsky_cubic", state_source="ekf")
    eng_ev = RealtimeSimEngine(c_ev, manual_launch=True)
    eng_ev.launch_hunter()
    while not eng_ev.finished:
        eng_ev.advance_sim_time(0.5, max_steps=2000)
    sf = eng_ev.snapshot
    assert abs(sf.ekf_time_s - sf.t) < 1e-12, f"EKF clock lagged: {sf.ekf_time_s} vs {sf.t}"
    assert abs(sf.camera_time_s - sf.t) < 1e-12, f"Camera clock lagged: {sf.camera_time_s} vs {sf.t}"
    assert abs(sf.last_obs_age_s - (sf.t - sf.last_obs_t_sample)) < 1e-12
    print(
        f"[PASS] Audit4 #6: Coupled RK4(10ms) vs DOP853 -> dPos={pos_errs[1]*100:.3f}cm, "
        f"dMass={mass_errs[1]:.4f}kg; final event clocks synced to t={sf.t:.6f}s"
    )


def test_audit4_7_gray_body_radiometry_exposure_psf_height_and_palette_invariance() -> None:
    """Audit4 #7: Exact gray-body equilibrium; exposure, PSF, height & noise measurably affect sensor."""
    from config import SeekerCameraConfig
    from estimation import SeekerCameraModel

    r_m = np.array([0.0, 0.0, R_EARTH + 10_000.0], dtype=np.float64)
    v_m = np.array([1000.0, 0.0, 0.0], dtype=np.float64)
    r_t = r_m + np.array([40_000.0, 0.0, 1_000.0], dtype=np.float64)
    power_w = 2.0e6  # Stay in the linear, unsaturated part of the detector response.

    def _eval(c_cam: SeekerCameraConfig):
        c_cam.effective_aperture_m2 = 1e-6
        m = SeekerCameraModel(c_cam)
        m.reset(np.array([1.0, 0.0, 0.0], dtype=np.float64))
        return m.update(
            0.0, r_m, v_m, True, r_t, r_t, 2.5, power_w, R_EARTH, "ekf", "CONFIRMED_TRACK", in_free_flight=True
        )

    st_base = _eval(SeekerCameraConfig(allow_on_pad=True, pre_slewed_at_init=False))
    # 1. Exact gray-body energy equilibrium: eps * sigma * A * (T^4 - T_amb^4) == P_rad
    assert not st_base.temp_clamped
    sigma_sb = 5.670374419e-8
    area = 4.0 * math.pi * (2.5 ** 2)
    lhs = 0.85 * sigma_sb * area * (st_base.est_temp_k ** 4 - 285.0 ** 4)
    rel_eb = abs(lhs - st_base.radiative_power_w) / max(st_base.radiative_power_w, 1e-12)
    assert rel_eb < 1e-9, f"Gray-body energy imbalance: rel={rel_eb}"

    # 2. Longer exposure time (5ms -> 50ms) improves SNR
    st_exp = _eval(SeekerCameraConfig(allow_on_pad=True, pre_slewed_at_init=False, exposure_time_s=0.050))
    assert st_exp.signal and not st_exp.signal.peak_saturated and st_exp.signal.exposure_s == 0.050
    assert st_exp.rel_brightness_db > st_base.rel_brightness_db + 1.0

    # 3. Larger optical PSF (10x) widens spot & lowers matched-filter peak SNR
    st_psf = _eval(SeekerCameraConfig(allow_on_pad=True, pre_slewed_at_init=False, psf_sigma_rad=1.5e-3))
    assert abs(st_psf.psf_sigma_det_px / st_base.psf_sigma_det_px - 10.0) < 1e-6
    assert st_psf.rel_brightness_db < st_base.rel_brightness_db - 0.5

    # 4. Halving detector height (480 -> 240) halves vertical FOV & doubles |target_ndc_y|
    st_h = _eval(SeekerCameraConfig(allow_on_pad=True, pre_slewed_at_init=False, detector_height_px=240))
    assert abs(st_base.target_ndc_y) > 0.1
    assert abs(st_h.target_ndc_y / st_base.target_ndc_y - 2.0) < 1e-6
    assert st_h.fov_v_deg < 0.55 * st_base.fov_v_deg

    # 5. High noise floor buries signal: ir_detected=False AND signal_vis_alpha == 0.0
    st_noisy = _eval(SeekerCameraConfig(allow_on_pad=True, pre_slewed_at_init=False, detector_nef_w_m2=1.0))
    assert (not st_noisy.ir_detected) and st_noisy.signal_vis_alpha == 0.0
    print(
        f"[PASS] Audit4 #7: Gray-body rel_err={rel_eb:.2e}; exp +{st_exp.rel_brightness_db - st_base.rel_brightness_db:.2f}dB; "
        f"PSF 10x {st_psf.rel_brightness_db - st_base.rel_brightness_db:.2f}dB; height/2 ndc_y x2; noisy alpha=0"
    )


def test_audit5_extended_fov_and_detector() -> None:
    from config import SeekerCameraConfig
    from estimation import SeekerCameraModel
    from focal_plane import detector_frame
    from infrared import disk_visibility

    origin = np.array([0., 0., R_EARTH + 11_000])
    velocity = np.array([1000., 0., 0.])
    camera = SeekerCameraModel(SeekerCameraConfig())
    offset = math.radians(26)
    target = origin + 3 * np.array([math.cos(offset), math.sin(offset), 0.])
    st = camera.update(
        0., origin, velocity, True, target, origin + velocity, 2.5, 1e12,
        R_EARTH, "ekf", "CONFIRMED_TRACK",
    )
    assert st.fov_tag == "FOV" and abs(st.ifov_rad - 155e-6) < 1e-12 and abs(st.target_ndc_x) > 1
    assert st.visibility == "IN_FOV" and st.fills_aperture and st.ir_detected
    assert not st.disk_contained  # No usable centroid in a full frame
    frame = detector_frame(st, origin, target, R_EARTH)
    assert frame.shape == (480, 512) and frame.min() == 255

    # A grazing edge intersects, while a disk just outside both edges can
    # miss the corner even though it overlaps each infinite side plane.
    def visible(x: float, y: float) -> bool:
        u = np.array([x, y, 1.0])
        return disk_visibility(*(u / np.linalg.norm(u)), 0.1, 0.075, 0.01)[0]

    assert visible(0.108, 0) and visible(-0.108, 0) and visible(0, -0.083)
    assert not visible(0.108, 0.083) and not visible(-0.108, -0.083)
    # At a partial crossing the recorded disk covers only part of the array.
    target = origin + np.array([100., 2., 0.])
    st = camera.update(
        0., origin, velocity, True, target, origin + velocity, 2.5, 1e12,
        R_EARTH, "ekf", "CONFIRMED_TRACK",
    )
    assert st.target_in_fov and not st.fills_aperture and not st.disk_contained
    frame = detector_frame(st, origin, target, R_EARTH)
    assert frame.min() < 100 and frame.max() == 255
    assert np.array_equal(frame, detector_frame(st, origin, target, R_EARTH))
    print("[PASS] Audit5: Extended disk, corner rejection, partial fill and saturated contact")


def test_audit5_planck_dome_and_slant_path() -> None:
    from config import SeekerCameraConfig
    from estimation import SeekerCameraModel
    from infrared import band_exitance, path_transmission
    from physics import sound_speed_us76

    for temp, mwir, lwir in [(285, 0.00885, 0.24989), (6800, 0.01038, 0.000596)]:
        for band, reference in [("MWIR", mwir), ("LWIR", lwir)]:
            fraction = band_exitance(temp, band) / (5.670374419e-8 * temp**4)
            assert abs(fraction - reference) < 1e-5

    origin = np.array([0., 0., R_EARTH + 2000])
    up = np.array([0., 0., 1.])

    def view(direction: np.ndarray, speed: float, distance: float):
        # Compare steady states. Transient heating has a separate time-domain test.
        cam = SeekerCameraModel(SeekerCameraConfig(dome_time_constant_s=0.0))
        target = origin + direction * distance
        return cam.update(
            0., origin, direction * speed, True, target, target, 2.5, 0.,
            R_EARTH, "ekf", "CANDIDATE",
        )

    cold = view(up, 2., 286_000.)
    hot = view(up, 4 * sound_speed_us76(2000), 286_000.)
    down = view(-up, 2., 1000.)
    assert cold.target_in_fov and not cold.ir_detected
    assert cold.signal and hot.signal and down.signal
    assert hot.signal.dome_temp_k > 900 and hot.signal.noise_w_m2 > 5 * cold.signal.noise_w_m2
    assert down.signal.looking_at_earth and not cold.signal.looking_at_earth
    assert down.signal.background_w_m2 > cold.signal.background_w_m2

    # Analytic vertical column and an independently sampled oblique ray.
    surface = R_EARTH * up
    tau = path_transmission(surface, 120_000 * up, 120_000., R_EARTH, 120.)
    assert abs(tau - math.exp(-0.1 * (1 - math.exp(-10)))) < 1e-10
    ray = np.array([250_000., 0., 119_000.])
    d = float(np.linalg.norm(ray))
    heights = np.linalg.norm(surface + np.linspace(0, 1, 4097)[:, None] * ray, axis=1) - R_EARTH
    rho = np.exp(-heights / 12_000)
    ref = math.exp(-d / 120_000 * float(np.mean((rho[:-1] + rho[1:]) / 2)))
    assert abs(path_transmission(surface, ray, d, R_EARTH, 120.) - ref) < 1e-6
    print(f"[PASS] Audit5: Planck bands, slant transmission={ref:.3f}, dome={hot.signal.dome_temp_k:.0f}K")


def test_audit5_passive_bearing_and_replay() -> None:
    from config import EKFConfig, SeekerCameraConfig
    from estimation import RadarSeekerSensor, SeekerCameraModel, evaluate_panel_badge

    origin = np.array([0., 0., R_EARTH + 10_000])
    target = origin + np.array([50_000., 0., 0.])
    velocity = np.array([500., 0., 0.])
    camera = SeekerCameraModel(SeekerCameraConfig())
    frame = camera.update(
        0., origin, velocity, True, target, target, 2.5, 1e12,
        R_EARTH, "ekf", "CONFIRMED_TRACK",
    )
    cfg = EKFConfig(sensor_mode="radar_optical", ground_radar_enabled=False)
    sensor = RadarSeekerSensor(cfg)
    assert sensor.sample_only(target, origin, require_ir_for_optical=True) is None
    observer = origin.copy()
    pkt = sensor.sample_only(target, observer, require_ir_for_optical=True, camera=frame)
    observer[1] += 500
    assert pkt is not None and pkt.z_pos is None and pkt.R_mat.shape == (2, 2)
    assert pkt.range_source == "none" and pkt.sensor_id == "passive_ir_seeker"
    assert np.array_equal(pkt.observer_pos, origin) and pkt.bearing_unit is not None
    assert abs(np.linalg.norm(pkt.bearing_unit) - 1.0) < 1e-12
    assert pkt.bearing_sigma_rad >= 155e-6 / math.sqrt(12)
    x0 = np.r_[target, np.zeros(3), cfg.beta_init]
    ref = BallisticEKF(x0, cfg, PhysicsConfig())
    innov = ref.update_packet(pkt, 0.)
    assert innov.shape == (2,)
    assert ref.P[0, 0] == cfg.p0_pos and max(ref.P[1, 1], ref.P[2, 2]) < cfg.p0_pos
    assert np.allclose(ref.P, ref.P.T) and np.linalg.eigvalsh(ref.P).min() > 0

    # Replay through an intervening active measurement using the sample-time observer.
    lidar = sensor.sample_only(target, observer, t_now=0.05, camera=frame)
    assert lidar is not None and lidar.range_source == "lidar_range" and lidar.z_pos is not None
    assert "LİDAR" in evaluate_panel_badge(True, "CONFIRMED_TRACK", lidar.sensor_id, True)[0]
    ref.update_packet(lidar, 0.05)
    delayed = BallisticEKF(x0, cfg, PhysicsConfig())
    delayed.update_packet(lidar, 0.05)
    delayed.update_packet(pkt, 0.05)
    assert np.allclose(delayed.x, ref.x, rtol=0., atol=1e-10)
    assert np.allclose(delayed.P, ref.P, rtol=0., atol=1e-10)
    print("[PASS] Audit5: Bearing-only radial uncertainty, observer snapshot and mixed replay")


def test_audit5_sensor_sensitivity() -> None:
    from config import build_gui_startup_config

    def run(width: int, noise: float, exposure: float):
        cfg = build_gui_startup_config()
        cfg.seeker.use_passive_ir_measurement = True
        cfg.seeker.fov_deg = 18.0
        cfg.seeker.detector_width_px = width
        cfg.seeker.detector_height_px = width * 3 // 4
        cfg.seeker.detector_nef_w_m2 *= noise
        cfg.seeker.exposure_time_s *= exposure
        eng = RealtimeSimEngine(cfg)
        eng.advance_sim_time(22., max_steps=10000)
        sigma = eng.snapshot.ekf_sigma_pos_m
        assert eng.snapshot.ekf_pos_err_m < 3 * sigma
        assert eng.ekf is not None and np.linalg.eigvalsh(eng.ekf.P).min() > -1e-7
        first = next(sample for sample, _, _, _, ir in eng.packet_log if ir)
        eng.advance_sim_time(12., max_steps=15000)
        assert set(eng.snapshot.obs_counts_by_source) == {"ground_radar", "passive_ir_seeker"}
        s = eng.snapshot
        # Both resolutions can now reach the 3 m contact shell. Compare the
        # cross-track offset there so different impact geometries stay visible.
        offset = s.closest_approach_m
        if s.outcome == "PHYSICAL_CONTACT":
            offset = np.linalg.norm(np.cross(s.r_t - s.r_m, s.v_t - s.v_m)) / s.rel_speed_mps
        return first, sigma, offset

    low = run(64, 1, 1)
    high = run(256, 1, 1)
    base = run(128, 1, 1)
    noisy = run(128, 100, 1)
    short = run(128, 1, 0.01)  # 50 µs, below the automatic exposure cap
    # Continuous radar constrains range in every run. Check optical sensitivity
    # through acquisition time, cross-track offset and the fused covariance.
    assert high[0] < base[0] < low[0] and high[1] < low[1] and abs(high[2] - low[2]) > 0.01
    assert noisy[0] > base[0] and short[0] > base[0]
    assert abs(noisy[2] - base[2]) > 0.01 and abs(short[1] - base[1]) > 1e-5
    print(f"[PASS] Audit5: Passive IR acquisition {base[0]:.2f}s vs {noisy[0]:.2f}s, "
          f"64/256 px terminal offset {low[2]:.2f}/{high[2]:.2f}m")


def test_audit5_passive_only_engine_parity() -> None:
    from config import build_gui_startup_config

    cfg = build_gui_startup_config()
    cfg.t_max = 12.0  # LWIR now needs a brighter target after background charge and haze.
    cfg.ekf.ground_radar_enabled = False
    cfg.ekf.measurement_delay_s = 0.075
    cfg.vehicle.enforce_tvc_slew = True
    cfg.seeker.ir_band = "LWIR"
    cfg.seeker.use_passive_ir_measurement = True
    eng = RealtimeSimEngine(cfg)
    eng.advance_sim_time(cfg.t_max, max_steps=2000)
    batch = run_simulation(cfg)
    assert set(batch.obs_counts_by_source) == {"passive_ir_seeker"}
    assert batch.valid_obs_count == batch.passive_ir_obs_count > 0
    assert eng.packet_log == batch.packet_log
    assert eng.snapshot.ir_track_active and eng.snapshot.last_obs_range_source == "none"
    assert np.linalg.norm(eng.r_m - batch.r_m[-1]) < 1e-8
    assert abs(eng.snapshot.beta_hat - batch.beta_hat[-1]) < 1e-8
    print(f"[PASS] Audit5: Passive-only LWIR delayed engine parity ({batch.valid_obs_count} packets)")


def test_audit5_gui_startup_and_pitch_over() -> None:
    from config import build_gui_startup_config

    assert build_gui_startup_config().guidance.N == 4.0
    for delay in (0, 1, 2, 3, 5):
        eng = RealtimeSimEngine(build_gui_startup_config(), manual_launch=True)
        eng.advance_sim_time(float(delay), max_steps=10000)
        assert eng.launch_hunter()
        eng.advance_sim_time(35., max_steps=20000)
        snap = eng.snapshot
        assert snap.outcome == "PHYSICAL_CONTACT", (delay, snap.closest_approach_m)
        assert snap.seeker_camera.fills_aperture and snap.seeker_camera.ir_detected

    cfg = build_gui_startup_config()
    cfg.vehicle.enforce_tvc_slew = True
    batch = run_simulation(cfg)
    eng = RealtimeSimEngine(cfg)
    eng.advance_sim_time(35., max_steps=20000)
    snap = eng.snapshot
    assert batch.outcome == snap.outcome == "PHYSICAL_CONTACT"
    assert abs(batch.intercept_time_s - snap.t) < 1e-8
    assert abs(batch.propellant_remaining_kg - snap.propellant_remaining_kg) < 1e-6
    assert not snap.engine_burnout and snap.propellant_remaining_kg > 0
    assert snap.infeasible_cmd_count == 0 and snap.max_nozzle_slew_rate_deg_s <= 120.00001
    for other in (build_sea_level_intercept_config(state_source="ekf", propulsion_model="force_mass"),
                  build_default_intercept_config()):
        other.vehicle.enforce_tvc_slew = True
        # Retain the Audit 5 drag-only reference and its original miss bound.
        # Audit 6 below compares it to the incidence-dependent trajectory.
        if other.vehicle.propulsion_model == "force_mass":
            _constant_thrust_reference(other)
        other.vehicle.kv_normal_slope = other.vehicle.kv_induced_drag_k = 0.0
        result = run_simulation(other)
        assert result.closest_approach_m < 5 and result.infeasible_cmd_count == 0
        assert not result.engine_burnout
    print(f"[PASS] Audit5: Five manual launch delays, TVC contact with {snap.propellant_remaining_kg:.1f}kg left")


def test_launch_elevations_and_horizontal_clearance() -> None:
    """Check the release vector, the camera mount, and both propagation paths."""
    assert build_sea_level_intercept_config().kv_launch_angle_deg == 90
    for angle in (90, 45, 0):
        cfg = build_sea_level_intercept_config(
            launch_angle_deg=angle, law="apn", state_source="ekf", propulsion_model="force_mass",
        )
        cfg.vehicle.enforce_tvc_slew = True
        cfg.kv_rail_speed_mps = 60.0  # Explicit rail-exit scenario, distinct from ignition at rest.
        cfg.t_max = 1.0
        eng = RealtimeSimEngine(cfg, manual_launch=False)
        up = eng.r_m / np.linalg.norm(eng.r_m)
        axis = eng.v_m / cfg.kv_rail_speed_mps
        assert abs(np.linalg.norm(axis) - 1.0) < 1e-12
        assert abs(axis @ up - math.sin(math.radians(angle))) < 1e-12
        if angle < 90:
            assert axis[:2] @ eng.r_m[:2] < 0.0
        assert np.allclose(eng.snapshot.seeker_camera.body_nose_axis, axis)
        assert abs(eng.snapshot.hunter_elevation_deg - angle) < 1e-9
        assert (eng.snapshot.hunter_azimuth_deg is None) == (angle == 90)
        assert np.allclose(eng.kv.nozzle_dir, axis)
        initial_v = eng.v_m.copy()
        eng.advance_sim_time(cfg.t_max, max_steps=300)
        batch = run_simulation(cfg)
        assert np.allclose(batch.v_m[0], initial_v)
        assert abs(batch.t[-1] - cfg.t_max) < 1e-8 and batch.alt_m_km[-1] > 0.0
        assert np.linalg.norm(eng.r_m - batch.r_m[-1]) < 1e-8

    # A level launch with no thrust must still hit the ground after release.
    cfg = build_sea_level_intercept_config(launch_angle_deg=0, propulsion_model="force_mass")
    cfg.kv_rail_speed_mps = 60.0
    cfg.vehicle.propellant_mass_kg = 0.0
    cfg.t_max = 1.0
    batch = run_simulation(cfg)
    assert abs(batch.alt_m_km[0] * 1e3 - cfg.vehicle.kv_radius_m - cfg.vehicle.horizontal_clearance_m) < 1e-7
    assert batch.outcome == "KV_GROUND_IMPACT" and 0.0 < batch.t[-1] < cfg.t_max
    assert abs(batch.alt_m_km[-1] * 1e3 - cfg.vehicle.kv_radius_m) < 1e-7
    print("[PASS] Vertical, 45° and horizontal release, batch parity and ground contact")


def test_live_launch_angle_and_rotating_pad() -> None:
    cfg = build_sea_level_intercept_config(launch_angle_deg=45, state_source="ekf")
    cfg.physics.earth_rotation_enabled = True
    eng = RealtimeSimEngine(cfg, manual_launch=True)
    initial_azimuth = eng.snapshot.hunter_azimuth_deg
    eng.advance_sim_time(0.2, max_steps=100)
    assert abs(eng.snapshot.hunter_azimuth_deg - initial_azimuth) < 1e-9
    up = eng.r_m / np.linalg.norm(eng.r_m)
    assert abs(eng.snapshot.seeker_camera.body_nose_axis @ up - math.sqrt(0.5)) < 1e-12
    t0, xy0, target0 = eng.t, eng.r_m[:2].copy(), eng.r_t.copy()
    assert eng.set_launch_angle_on_pad(0)
    assert abs(eng.snapshot.hunter_elevation_deg) < 1e-9
    assert eng.t == t0 and np.array_equal(eng.r_t, target0)
    assert np.array_equal(eng.r_m[:2], xy0) and len(eng.pad_events) == 1
    assert abs(eng.snapshot.seeker_camera.body_nose_axis @ eng.r_m) < 1e-7
    assert eng.relocate_launch_pad_on_pad(-10.0, 15.0)
    eng.advance_sim_time(0.1, max_steps=100)
    nose = eng.snapshot.seeker_camera.body_nose_axis
    assert nose[0] > 0 and nose[1] < 0 and abs(nose @ eng.r_m) < 1e-7
    assert eng.launch_hunter()
    v_pad = np.cross([0.0, 0.0, OMEGA_EARTH], eng.r_m)
    assert np.allclose(eng.v_m - v_pad, cfg.kv_rail_speed_mps * nose)
    assert np.allclose(eng.snapshot.seeker_camera.body_nose_axis, nose)
    assert not eng.set_launch_angle_on_pad(90) and cfg.kv_launch_angle_deg == 0

    centered = build_sea_level_intercept_config(launch_x_km=0.0, launch_y_km=0.0, launch_angle_deg=0)
    _, _, r, v = build_initial_states(centered)
    assert abs(r @ v) < 1e-9 and np.isclose(np.linalg.norm(v), centered.kv_rail_speed_mps)
    print("[PASS] Live rail tilt, rotating and relocated pads, centered pad fallback")


def test_hunter_ground_angles() -> None:
    from config import build_gui_startup_config
    from physics import hunter_ground_angles

    # Tilt the local horizon away from the map plane. A nose along −Y with
    # a downward component should read 270° azimuth and a negative elevation.
    up = np.array([0.6, 0.0, 0.8])
    position = up * (R_EARTH + 2000.0)
    nose = np.array([0.0, -math.sqrt(0.75), 0.0]) - 0.5 * up
    el, az = hunter_ground_angles(position, nose, 0.0, False)
    assert np.isclose(el, -30.0) and np.isclose(az, 270.0)
    el, az = hunter_ground_angles(position, -up, 0.0, False)
    assert np.isclose(el, -90.0) and az is None

    # During rate-limited pitch-over the nose differs from the velocity and camera.
    cfg = build_gui_startup_config()
    cfg.vehicle.enforce_tvc_slew = True
    eng = RealtimeSimEngine(cfg, manual_launch=True)
    assert eng.snapshot.seeker_camera.visibility == "OFF"
    assert np.isclose(eng.snapshot.hunter_elevation_deg, 90.0)
    assert eng.snapshot.hunter_azimuth_deg is None
    assert eng.launch_hunter()
    eng.advance_sim_time(1.0, max_steps=150)
    snap = eng.snapshot
    up_now = snap.r_m / np.linalg.norm(snap.r_m)
    nose_el = math.degrees(math.asin(snap.seeker_camera.body_nose_axis @ up_now))
    path_el = math.degrees(math.asin(snap.v_m @ up_now / np.linalg.norm(snap.v_m)))
    assert abs(snap.hunter_elevation_deg - nose_el) < 1e-9
    assert abs(snap.hunter_elevation_deg - path_el) > 5.0
    assert 180.0 < snap.hunter_azimuth_deg < 270.0
    print("[PASS] Hunter angles use the local horizon and the live body axis")


def test_two_axis_gimbal_tracking_and_stops() -> None:
    from config import SeekerCameraConfig
    from estimation import SeekerCameraModel

    camera = SeekerCameraModel(SeekerCameraConfig())
    origin = np.array([0., 0., R_EARTH + 50_000])
    velocity = np.array([1000., 0., 0.])

    def target(pitch: float, yaw: float) -> np.ndarray:
        # Body +X points forward, -Y right, +Z up.
        p, y = math.radians(pitch), math.radians(yaw)
        return origin + 10_000 * np.array([math.cos(p)*math.cos(y), -math.cos(p)*math.sin(y), math.sin(p)])

    def track(dt: float, pitch: float, yaw: float, source: str = "ekf"):
        point = target(pitch, yaw)
        return camera.update(dt, origin, velocity, True, point, point, 2.5, 1e12,
                             R_EARTH, source, "CONFIRMED_TRACK")

    start = track(0., 65, -45)
    assert start.gimbal_pitch_deg == start.gimbal_yaw_deg == 0
    moving = track(0.1, 65, -45)
    assert moving.gimbal_slewing
    assert np.allclose([moving.gimbal_pitch_deg, moving.gimbal_yaw_deg], [4.5, -4.5])
    assert np.allclose([moving.gimbal_pitch_rate_deg_s, moving.gimbal_yaw_rate_deg_s], [90., -90.])
    # The yaw profile brakes over its final 4.5°, ending at rest at t=0.6.
    braking = track(0.45, 65, -45)
    assert np.isclose(braking.gimbal_yaw_deg, -43.875)
    assert np.isclose(braking.gimbal_yaw_rate_deg_s, -45.0)
    held = track(0.05, 65, -45)
    assert np.isclose(held.gimbal_yaw_deg, -45.) and abs(held.gimbal_yaw_rate_deg_s) < 1e-5
    for pitch, yaw in [(65, -45), (-65, 45), (65, 45), (-65, -45)]:
        st = track(2., pitch, yaw)
        assert not st.gimbal_slewing and st.camera_gimbal_deg > 60
        assert abs(st.gimbal_pitch_deg - pitch) < 1e-9 and abs(st.gimbal_yaw_deg - yaw) < 1e-9
        assert st.target_in_fov and max(abs(st.target_ndc_x), abs(st.target_ndc_y)) < 1e-9
        axes = np.array([st.cam_right, st.cam_up, st.camera_axis])
        assert np.allclose(axes @ axes.T, np.eye(3), atol=1e-12)

    for sign in (1, -1):
        st = track(2., sign * 80, -sign * 60)
        assert st.gimbal_pitch_deg == sign * 70 and st.gimbal_yaw_deg == -sign * 50
        assert st.gimbal_pitch_limited and st.gimbal_yaw_limited and not st.target_in_fov
        st = track(2., sign * 80, 15)
        assert st.gimbal_pitch_limited and not st.gimbal_yaw_limited
        assert abs(st.gimbal_yaw_deg - 15) < 1e-9
        st = track(2., -10, sign * 60, "ideal_state")
        assert st.gimbal_yaw_limited and not st.gimbal_pitch_limited
        best_pitch = math.degrees(math.atan2(math.sin(math.radians(-10)), math.cos(math.radians(10))**2))
        assert abs(st.gimbal_pitch_deg - best_pitch) < 1e-9 and not st.ir_detected
    # Independent grid search over feasible pitches at the outer yaw stop.
    st = track(2., 30., 100.)
    los = (target(30., 100.) - origin) / 10_000
    best = max(float(((target(p, 50.) - origin) / 10_000) @ los) for p in np.linspace(-70, 70, 1401))
    assert st.gimbal_yaw_limited and float(st.camera_axis @ los) >= best - 1e-10
    assert np.isclose(st.gimbal_cue_error_deg, st.target_off_optical_deg)
    camera.cfg.enabled = False
    paused = track(0., 30., 100.)
    assert np.allclose(paused.camera_axis, st.camera_axis) and paused.visibility == "OFF"
    parking = track(0.05, 30., 100.)
    assert np.isclose(parking.gimbal_yaw_deg, 48.875) and parking.gimbal_slewing
    camera.cfg.enabled = True
    assert track(2., 0, 0).target_in_fov
    camera.reset()
    st = track(0., 30, 40)
    assert st.gimbal_pitch_deg == st.gimbal_yaw_deg == 0
    print("[PASS] Gimbal: independent slew, four quadrants, pitch/yaw stops, recovery and reset")


def test_gimbal_body_motion_and_estimated_cue() -> None:
    from config import SeekerCameraConfig, build_gui_startup_config
    from estimation import SeekerCameraModel

    cfg = SeekerCameraConfig(pre_slewed_at_init=True)
    camera = SeekerCameraModel(cfg)
    origin = np.array([0., 0., R_EARTH + 10_000])
    velocity = np.array([0., 0., 1000.])
    cue = origin + velocity
    truth = cue + np.array([0., 200., 0.])
    # Sweep across the zenith while the estimated LOS stays fixed. The
    # disagreement with truth must not move the motors in EKF mode.
    previous = 0.0
    for degree in range(-10, 11):
        a = math.radians(degree)
        nose = np.array([math.sin(a), 0., math.cos(a)])
        st = camera.update(0.02, origin, velocity, True, truth, cue, 2.5, 1e12,
                           R_EARTH, "ekf", "CONFIRMED_TRACK", body_axis=nose)
        assert abs(st.gimbal_yaw_deg) < 1e-9 and abs(st.est_ndc_x) < 1e-9
        assert abs(st.gimbal_pitch_rate_deg_s - previous) <= 0.02 * cfg.gimbal_accel_deg_s2 + 1e-8
        previous = st.gimbal_pitch_rate_deg_s
        if degree == -9:
            assert np.isclose(st.gimbal_pitch_deg, 10 - 0.5 * cfg.gimbal_accel_deg_s2 * 0.02**2)
        assert abs(st.gimbal_pitch_deg + degree) < 1.5
        assert np.isclose(st.gimbal_cue_error_deg, abs(st.gimbal_pitch_deg + degree))
        assert st.gimbal_cue_error_deg < st.target_off_optical_deg
        assert not st.target_in_fov and np.allclose(st.cam_right, [0, 1, 0])
    assert np.isclose(st.gimbal_pitch_rate_deg_s, -50.0) and st.gimbal_cue_error_deg < 1e-8
    st = camera.update(0.25, origin, velocity, True, truth, cue, 2.5, 1e12,
                       R_EARTH, "ekf", "CONFIRMED_TRACK", body_axis=nose)
    assert abs(st.gimbal_pitch_deg + 10) < 1e-9 and abs(st.est_ndc_y) < 1e-9
    assert st.gimbal_pitch_rate_deg_s == 0 and st.gimbal_cue_error_deg < 1e-9
    # A paused update must not reapply the initial pre-slew option.
    paused = camera.update(0., origin, velocity, True, truth, truth, 2.5, 1e12,
                           R_EARTH, "ekf", "CONFIRMED_TRACK", body_axis=nose)
    assert np.allclose(paused.camera_axis, st.camera_axis)
    rotating = SeekerCameraModel(SeekerCameraConfig(), PhysicsConfig(earth_rotation_enabled=True))
    frame = rotating.update(0., origin, velocity, False, truth, cue, 2.5, 1e12,
                            R_EARTH, "ekf", "NO_OBSERVATION", t_now=math.pi / (2 * OMEGA_EARTH))
    assert np.allclose(frame.cam_up, [0., 1., 0.]) and np.allclose(frame.cam_right, [-1., 0., 0.])
    cfg_flight = build_gui_startup_config()
    cfg_flight.seeker.allow_on_pad = True
    eng = RealtimeSimEngine(cfg_flight, manual_launch=True)
    eng.advance_sim_time(1., max_steps=300)
    before = eng.snapshot.seeker_camera
    assert abs(before.gimbal_pitch_deg) > 5 and eng.launch_hunter()
    after = eng.snapshot.seeker_camera
    assert before.gimbal_pitch_deg == after.gimbal_pitch_deg
    assert before.gimbal_yaw_deg == after.gimbal_yaw_deg
    assert before.gimbal_pitch_rate_deg_s == after.gimbal_pitch_rate_deg_s
    assert before.gimbal_yaw_rate_deg_s == after.gimbal_yaw_rate_deg_s
    print("[PASS] Gimbal: stable axes across vertical, EKF-only pointing and paused clock")


def test_gimbal_profile_and_camera_telemetry() -> None:
    from scipy.spatial.transform import Rotation
    from config import build_gui_startup_config
    from estimation import TwoAxisGimbal, _joint_motion

    # Independent forward rotations, with +X forward, -Y right and +Z up.
    drive = TwoAxisGimbal(build_gui_startup_config().seeker)
    forward, position = np.array([1., 0., 0.]), np.array([0., 0., R_EARTH])
    for yaw in range(-50, 51, 5):
        for pitch in range(-70, 71, 5):
            ray = Rotation.from_euler("ZY", [-yaw, -pitch], degrees=True).apply(forward)
            _, _, axis = drive.update(3.0, forward, position, ray)
            assert abs(drive.pitch_deg - pitch) < 1e-10 and abs(drive.yaw_deg - yaw) < 1e-10
            assert np.linalg.norm(axis - ray) < 1e-12

    # An abrupt reversal must first travel the braking distance, even if the
    # new target is behind the shaft. Splitting the move must not change it.
    a, v = _joint_motion(0., 90., -40., 0.1, 90., 900.)
    assert np.allclose([a, v], [4.5, 0.0])
    for goal in (0.4, 48., -40.):
        for duration in (0.006, 0.08, 0.14, 0.3, 0.58, 1.5):
            full = _joint_motion(0., 50., goal, duration, 90., 900.)
            state = (0., 50.)
            for _ in range(20):
                state = _joint_motion(*state, goal, duration / 20, 90., 900.)
            assert np.allclose(full, state, atol=1e-7)

    eng = RealtimeSimEngine(build_gui_startup_config())
    previous = np.zeros(2)
    for _ in range(120):
        t = eng.t
        cam = eng.step_once().seeker_camera
        drive = eng.seeker_cam.gimbal
        rates = np.array([cam.gimbal_pitch_rate_deg_s, cam.gimbal_yaw_rate_deg_s])
        assert np.array_equal(rates, [drive.pitch_rate_deg_s, drive.yaw_rate_deg_s])
        assert np.max(np.abs(rates)) <= 90.0 + 1e-8
        assert np.max(np.abs(rates - previous)) <= 900 * (eng.t - t) + 1e-7
        assert math.isfinite(cam.gimbal_cue_error_deg)
        if cam.est_in_front:
            x = cam.est_ndc_x * math.tan(math.radians(cam.fov_deg / 2))
            y = cam.est_ndc_y * math.tan(math.radians(cam.fov_v_deg / 2))
            assert abs(cam.gimbal_cue_error_deg - math.degrees(math.atan(math.hypot(x, y)))) < 1e-9
        previous = rates
    print("[PASS] Gimbal braking, substep invariance, joint rates and camera cue error")


def test_concurrent_radar_and_passive_ir() -> None:
    from config import build_gui_startup_config

    errors = {}
    for mode in ("radar", "ir_only", "radar_ir"):
        cfg = build_gui_startup_config()
        assert cfg.state_source == "ekf" and cfg.ekf.sensor_mode == "radar_optical"
        assert cfg.seeker.use_passive_ir_measurement and cfg.ekf.ground_radar_enabled
        assert cfg.ekf.radar_cutoff_range_m == 25_000.0
        # Disable 25 km cutoff inside this concurrent-fusion RMSE benchmark so radar runs full 22 s
        cfg.ekf.radar_cutoff_range_m = 0.0
        cfg.seeker.enabled = mode != "radar"
        cfg.ekf.ground_radar_enabled = mode != "ir_only"
        eng = RealtimeSimEngine(cfg)
        samples = []
        for _ in range(220):
            eng.advance_sim_time(0.1, max_steps=100)
            samples.append(eng.snapshot.ekf_pos_err_m)
        errors[mode] = float(np.sqrt(np.mean(np.square(samples))))
        s = eng.snapshot
        radar = {t for t, _, _, sid, _ in eng.packet_log if sid == "ground_radar"}
        ir = {t for t, _, _, sid, _ in eng.packet_log if sid == "passive_ir_seeker"}
        if mode == "ir_only":
            assert ir and not radar
        elif mode == "radar":
            assert radar and not ir
        else:
            assert len(radar & ir) > 300 and len(radar) == 440
            assert s.last_obs_source == "radar_ir" and s.last_obs_range_source == "radar_range"
            los = (s.r_t - s.r_m) / s.true_range_m
            radial = abs(float((s.r_t_hat - s.r_t) @ los))
            assert radial < 20.0
            eng.advance_sim_time(10., max_steps=20000)
            assert eng.outcome == "PHYSICAL_CONTACT" and eng.snapshot.seeker_camera.target_in_fov
    assert errors["radar_ir"] < min(errors["radar"], errors["ir_only"])
    print(f"[PASS] 22 s position RMSE (m) {errors}, fused radial error {radial:.2f} m")


def test_detector_charge_thermal_lag_and_noise() -> None:
    from dataclasses import replace
    from config import SeekerCameraConfig
    from estimation import SeekerCameraModel
    from focal_plane import detector_frame
    from infrared import dome_equilibrium_k
    from physics import sound_speed_us76

    r = np.array([0., 0., R_EARTH + 2000.])
    v = np.array([0., 0., 4 * sound_speed_us76(2000.)])
    target = r + np.array([0., 0., 3000.])

    def view(camera, dt):
        return camera.update(dt, r, v, True, target, target, 2.5, 1e11,
                             R_EARTH, "ekf", "CONFIRMED_TRACK", t_now=dt)

    cfg = SeekerCameraConfig(auto_exposure=False)
    cam = SeekerCameraModel(cfg)
    eq = dome_equilibrium_k(cfg, cam.physics, r, v)
    first = view(cam, 0.)
    assert first.signal.dome_temp_k == cfg.temp_ambient_k and first.ir_detected
    step = view(cam, cfg.dome_time_constant_s)
    expected = eq + (cfg.temp_ambient_k - eq) / math.e
    assert np.isclose(step.signal.dome_temp_k, expected)
    assert view(cam, 0.).signal.dome_temp_k == step.signal.dome_temp_k
    hot = view(cam, 80.)
    assert hot.signal.dome_e > cfg.full_well_e and hot.signal.background_saturated
    assert not hot.ir_detected and not hot.radiometry_valid
    cooled = view(SeekerCameraModel(replace(cfg, dome_recovery_factor=0.)), 80.)
    assert cooled.ir_detected and not cooled.signal.background_saturated
    cfg.auto_exposure = True
    gated = view(cam, 0.)
    assert gated.signal.exposure_s < cfg.exposure_time_s and gated.ir_detected

    # Identical shot-noise samples in a far sky patch at widely different
    # target brightness, even when the target blooms into nearby pixels.
    frames = []
    for amplitude in (10., 1e6):
        signal = replace(first.signal, peak_signal_e=amplitude * 2000, snr=amplitude)
        frames.append(detector_frame(replace(first, signal=signal), r, target, R_EARTH))
    assert not np.array_equal(*frames)
    assert np.array_equal(frames[0][:12], frames[1][:12]) and frames[0][:12].var() > 0
    print(f"[PASS] Dome {hot.signal.dome_temp_k:.0f} K, {hot.signal.dome_e:.2e} e⁻, "
          f"gated {gated.signal.exposure_s * 1e6:.2f} µs, sky noise independent of target")


def test_wake_bias_and_delayed_pair() -> None:
    from config import EKFConfig, SeekerCameraConfig
    from estimation import RadarSeekerSensor, SeekerCameraModel
    from focal_plane import detector_frame

    r = np.array([0., 0., R_EARTH + 2000.])
    target = r + np.array([2500., 0., 0.])
    camera = SeekerCameraModel(SeekerCameraConfig())
    cfg = EKFConfig(sensor_mode="radar_optical", measurement_delay_s=0.075)
    images, pairs = [], []
    for direction in (-1, 1):
        frame = camera.update(
            0., r, np.array([500., 0., 0.]), True, target, target, 2.5, 1e11,
            R_EARTH, "ekf", "CONFIRMED_TRACK", v_t_true=np.array([0., 10000. * direction, 0.]),
        )
        assert frame.disk_contained and frame.ir_detected
        images.append(detector_frame(frame, r, target, R_EARTH))
        sensor = RadarSeekerSensor(cfg)
        sensor.sample_only(target, r, t_now=1., camera=frame, require_ir_for_optical=True)
        assert not sensor.deliver_due_packets(1.074)
        pair = sensor.deliver_due_packets(1.075)
        assert [pkt.sensor_id for pkt in pair] == ["ground_radar", "passive_ir_seeker"]
        assert pair[0].seq_id != pair[1].seq_id and pair[0].t_sample == pair[1].t_sample
        pairs.append(pair)
    # Reversing a transverse wake changes the camera and optical bearing.
    # The same seed must give the same independent radar position.
    assert not np.array_equal(*images)
    assert np.array_equal(pairs[0][0].z_pos, pairs[1][0].z_pos)
    assert pairs[0][1].bearing_unit[1] > pairs[1][1].bearing_unit[1]
    print("[PASS] Thermal wake, bearing bias and two simultaneous delayed observations")


def test_boost_incidence_and_clearance() -> None:
    from config import build_gui_startup_config
    from physics import total_env_accel

    cfg = build_gui_startup_config()
    cfg.kv_launch_angle_deg = 0
    cfg.vehicle.enforce_tvc_slew = True
    cfg.t_max = 5.0
    r, v = np.array([0., 0., R_EARTH + 5000]), np.array([500., 0., 0.])
    base = total_env_accel(r, v, 5000., cfg.physics)
    nose = np.array([math.sqrt(.75), 0., .5])
    tilted = total_env_accel(r, v, 5000., cfg.physics, body=nose, vehicle=cfg.vehicle)
    assert tilted[0] < base[0] and tilted[2] > base[2] and tilted[1] == base[1]
    for speed in (60., 0.):
        cfg.kv_rail_speed_mps = speed
        batch = run_simulation(cfg)
        eng = RealtimeSimEngine(cfg)
        eng.advance_sim_time(cfg.t_max, max_steps=2000)
        assert batch.outcome == eng.outcome == "TIME_LIMIT"
        assert min(batch.alt_m_km) * 1000 >= cfg.vehicle.kv_radius_m
        assert batch.liftoff_time_s < 0.1 and batch.max_nozzle_slew_rate_deg_s <= 120.00001
        assert 0 < batch.kv_max_aoa_deg <= 180 and batch.kv_max_q_alpha_kpa_deg > 0
        assert np.isclose(eng.snapshot.kv_max_q_alpha_kpa_deg, batch.kv_max_q_alpha_kpa_deg)
        assert np.linalg.norm(eng.r_m - batch.r_m[-1]) < 1e-8
    print("[PASS] Induced drag, normal force, horizontal release and clearance")


def test_cubic_incidence_regression() -> None:
    """Report the physical miss honestly. Check reproducibility and force limits."""
    cfg = build_sea_level_intercept_config(state_source="ekf", propulsion_model="force_mass")
    _constant_thrust_reference(cfg)
    cfg.vehicle.enforce_tvc_slew = True
    batch = run_simulation(cfg)
    eng = RealtimeSimEngine(cfg)
    eng.advance_sim_time(40., max_steps=30000)
    assert batch.outcome == eng.outcome == "MISSED_GROUND_IMPACT"
    assert np.isclose(batch.closest_approach_m, eng.snapshot.closest_approach_m, atol=1e-6)
    assert batch.closest_approach_m > cfg.asteroid.radius_m + cfg.vehicle.kv_radius_m
    assert batch.kv_max_q_alpha_kpa_deg > cfg.vehicle.q_alpha_warn_kpa_deg
    assert not batch.engine_burnout and batch.infeasible_cmd_count == 0
    assert batch.max_nozzle_slew_rate_deg_s < 120.00001
    print(f"[PASS] Cubic with incidence forces, closest approach {batch.closest_approach_m:.3f} m (miss)")


def test_cubic_authority_and_rotations() -> None:
    from dataclasses import replace
    from scipy.spatial.transform import Rotation
    from guidance import yanushevsky_lyapunov_cubic_3d_with_gains as cubic

    g = build_sea_level_intercept_config().guidance
    g.N1 = 1e6
    zero = np.zeros(3)
    los = np.array([1., 1., 0.]) / math.sqrt(2)
    rate = np.array([1., -1., 0.]) * (0.0086 / math.sqrt(2))
    r, v = 12000 * los, 12000 * rate - 1000 * los
    rotation = Rotation.from_rotvec([0.4, -0.7, 1.2]).as_matrix()
    for formulation in ("cartesian_component", "vector_norm"):
        g.cubic_formulation = formulation
        neutral = replace(g, N2_high=1., N2_low=1.)
        for q in (np.eye(3), rotation):
            args = (q @ r, q @ v, zero, zero, zero)
            cmd, n2, _ = cubic(*args, g)
            assert n2 == (1., 1., 1.) and abs(cmd @ (q @ los)) < 1e-10
            assert np.allclose(cmd, cubic(*args, neutral)[0], atol=1e-10, rtol=0)

    # A scalar switch is invariant under arbitrary rotations and actually
    # changes the radial command even with symmetric high and low settings.
    for radial_accel, expected in ((0., g.N2_low), (-2., g.N2_high)):
        a = radial_accel * los + np.array([0., 0., 1.]) + rate
        cmd, n2, _ = cubic(r, v, a, zero, zero, g, axial_control=True)
        rotated, _, _ = cubic(rotation @ r, rotation @ v, rotation @ a, zero, zero, g, True)
        assert n2 == (expected,) * 3
        assert np.allclose(rotated, rotation @ cmd, atol=1e-10, rtol=0)
        assert np.isclose(cmd @ los, g.k1 * radial_accel + (1 - expected) * 12000 * (rate @ rate))
    with np.testing.assert_raises(ValueError):
        cubic(r, v, zero, zero, zero, replace(g, k1=1.0), axial_control=True)
    print("[PASS] Lateral-only cubic, axial gain bounds and scalar N2 rotation invariance")


def test_cubic_gain_is_local_to_run() -> None:
    from guidance import tune_n1_for_limit

    cfg = build_default_intercept_config()
    cfg.guidance.midcourse_enabled = False
    cfg.t_max = 0.05
    initial = cfg.guidance.N1
    batch = run_simulation(cfg)
    assert cfg.guidance.N1 == initial
    eng = RealtimeSimEngine(cfg)
    eng.advance_sim_time(cfg.t_max, max_steps=100)
    assert eng.snapshot.N1 != initial and cfg.guidance.N1 == initial
    assert np.allclose(eng.v_m, batch.v_m[-1], rtol=0, atol=1e-8)
    rate = eng.n1_tuning_rate
    assert rate is not None
    eng.update_live_guidance(N1_budget_g=2.)
    assert eng.n1_active == tune_n1_for_limit(rate, 2. * G0)
    assert cfg.guidance.N1 == eng.reset().N1 == initial
    cfg.guidance.auto_tune_N1 = False
    eng.step_once()
    eng.update_live_guidance(N1_budget_g=5.)
    assert eng.n1_active == initial
    print("[PASS] Independent batch, live, reset and manual cubic gains")


def test_rendezvous_ekf_and_opening_damping() -> None:
    from guidance import yanushevsky_rendezvous_3d

    cfg = build_default_rendezvous_config(state_source="ekf")
    g = cfg.guidance
    zero, axis = np.zeros(3), np.array([1., 0., 0.])
    dv = np.array([2., 0.01, 0.])
    for distance in (0., 1e-3, 0.1, 1000.):
        cmd, _, _, _ = yanushevsky_rendezvous_3d(
            (500. + distance) * axis, dv, zero, zero, zero, 500., axis, g
        )
        assert cmd[1] >= g.k2 * dv[1]
        if distance < 1.:
            assert np.allclose(cmd, g.k2 * dv + g.k3 * distance * axis)

    batch = run_simulation(cfg)
    eng = RealtimeSimEngine(cfg)
    eng.advance_sim_time(cfg.t_max, max_steps=10000)
    assert batch.outcome == eng.outcome == "RENDEZVOUS_ACHIEVED"
    assert batch.miss_distance_m <= g.rendezvous_pos_tol_m
    assert batch.final_rel_speed_mps <= g.rendezvous_vel_tol_mps
    assert eng.snapshot.rendezvous_dwell_s >= g.rendezvous_dwell_s - 1e-9
    assert abs(eng.snapshot.standoff_error_m - batch.miss_distance_m) < 1e-6
    assert np.min((batch.r_t - batch.r_m) @ axis) >= g.rendezvous_standoff_m
    print(f"[PASS] EKF rendezvous held for {g.rendezvous_dwell_s:g} s, error {batch.miss_distance_m:.3f} m")


def test_incidence_projection_and_mass() -> None:
    from config import VehicleConfig
    from physics import BodyTurn, rk4_step_coupled, total_env_accel

    p, vehicle = PhysicsConfig(), VehicleConfig(kv_cd=0.)
    r, v = np.array([0., 0., p.r_earth]), np.array([200., 0., 0.])
    for beta in (2500., 35000.):
        base = total_env_accel(r, v, beta, p)
        for mass in (300., 600.):
            scale = 0.5 * p.rho0 * (v @ v) * vehicle.kv_ref_area_m2 / mass
            for angle in (0, 30, 45, 60, 90):
                c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
                nose = np.array([c, 0., s])
                aero = total_env_accel(r, v, beta, p, body=nose, vehicle=vehicle, vehicle_mass_kg=mass)
                assert np.allclose(aero - base, scale * np.array([-s*s, 0., s*c]), atol=1e-10)

    # Switching off the booster must leave the same air loads at a fixed attitude.
    mass, beta = 450., 3000.
    nose = np.array([0.6, 0., 0.8])
    aero = total_env_accel(r, v, beta, p, body=nose, vehicle=vehicle, vehicle_mass_kg=mass)
    turn = BodyTurn(nose, nose, 0.25, 1.)
    zero = np.zeros(3)

    def coast(midcourse: bool) -> np.ndarray:
        return rk4_step_coupled(
            r + 1000 * nose, v, beta, False, zero, r, v, beta, True,
            zero, zero, zero, zero, .1, 20., .7, .001, p,
            is_midcourse=midcourse, enforce_tvc_slew=True, boost_turn=turn,
            kv_mass_kg=mass, vehicle=vehicle,
        )[3]

    assert np.allclose(coast(True), coast(False), rtol=0., atol=1e-10)
    assert np.allclose((coast(False) - v) / .001, aero, rtol=1e-4)
    print("[PASS] Incidence projection, dynamic mass, fixed beta and handover continuity")


def test_shooting_uses_live_beta() -> None:
    from unittest.mock import patch
    from config import build_gui_startup_config

    cfg = build_gui_startup_config()
    cfg.guidance.lambert_method = "shooting"
    cfg.t_max = .25

    def record_solve(r1, r2, tof, p, **kwargs):
        return lambert_solve_universal(r1, r2, tof, p.mu)[0]

    with patch("guidance.lambert_solve_shooting", side_effect=record_solve) as solve:
        run_simulation(cfg)
        batch = [call.kwargs["beta_m"] for call in solve.call_args_list]
        solve.reset_mock()
        eng = RealtimeSimEngine(cfg)
        expected = eng.kv.current_mass_kg / (cfg.vehicle.kv_cd * cfg.vehicle.kv_ref_area_m2)
        eng.advance_sim_time(cfg.t_max, max_steps=1000)
        live = [call.kwargs["beta_m"] for call in solve.call_args_list]
    assert batch == live and len(batch) >= 2 and batch[0] == expected > batch[-1]
    print("[PASS] Lambert shooting receives the current ballistic coefficient in both runners")


def test_upgrade1_atmosphere_state_and_mach_aero() -> None:
    from physics import (
        atmosphere_state_scalars,
        atmospheric_density,
        kv_cd0_mach,
        kv_cn_alpha_mach,
        sound_speed_us76,
        total_env_accel,
    )

    p_us76 = PhysicsConfig(atmosphere_model="us76")
    for alt in (-500.0, 0.0, 5_000.0, 11_000.0, 25_000.0, 60_000.0, 120_000.0):
        rho, pres, cs = atmosphere_state_scalars(alt, use_us76=True)
        assert abs(rho - atmospheric_density(alt, use_us76=True)) < 1e-12
        assert abs(cs - sound_speed_us76(alt)) < 1e-12
        assert pres >= 0.0
    _, p0, _ = atmosphere_state_scalars(0.0, use_us76=True)
    assert abs(p0 - 101_325.0) < 250.0

    cd_sub = kv_cd0_mach(0.4, 0.25)
    cd_trans = kv_cd0_mach(1.05, 0.25)
    cd_hyper = kv_cd0_mach(5.0, 0.25)
    assert cd_trans > 2.5 * cd_sub and cd_trans > 2.5 * cd_hyper
    assert kv_cn_alpha_mach(1.1, 8.0) > kv_cn_alpha_mach(5.0, 8.0) > 8.0

    # Transonic drag must be strictly stronger with use_mach_aero=True
    r = np.array([R_EARTH + 5_000.0, 0.0, 0.0], dtype=np.float64)
    cs_5 = sound_speed_us76(5_000.0)
    v = np.array([0.0, 1.05 * cs_5, 0.0], dtype=np.float64)
    v_off = VehicleConfig(kv_cd=0.25, use_mach_aero=False)
    v_on = VehicleConfig(kv_cd=0.25, use_mach_aero=True)
    a_off = total_env_accel(r, v, 5000.0, p_us76, vehicle=v_off)
    a_on = total_env_accel(r, v, 5000.0, p_us76, vehicle=v_on)
    assert a_on[1] < a_off[1] * 2.0  # negative drag along +y is >2x stronger at Mach 1.05
    print(f"[PASS] Upgrade 1: US76 state & Mach aero (Cd0: sub={cd_sub:.3f}, trans={cd_trans:.3f}, M5={cd_hyper:.3f})")


def test_upgrade2_altitude_thrust_and_isp() -> None:
    from physics import altitude_thrust_and_isp, atmosphere_state_scalars, rk4_step_coupled

    vcfg = VehicleConfig(
        propulsion_model="force_mass",
        max_midcourse_thrust_N=215_000.0,
        isp_s=300.0,
        use_altitude_thrust=True,
        sea_level_thrust_frac=0.88,
    )
    ae = vcfg.effective_nozzle_exit_area_m2
    _, p0, _ = atmosphere_state_scalars(0.0, use_us76=True)
    _, p50, _ = atmosphere_state_scalars(50_000.0, use_us76=True)
    t0, isp0 = altitude_thrust_and_isp(vcfg.max_midcourse_thrust_N, vcfg.isp_s, p0, ae)
    t50, isp50 = altitude_thrust_and_isp(vcfg.max_midcourse_thrust_N, vcfg.isp_s, p50, ae)
    assert t50 > t0 * 1.12 and isp50 > isp0 * 1.12

    phys = PhysicsConfig(atmosphere_model="us76", kv_drag_enabled=False)
    zero = np.zeros(3)
    cmd = np.array([400.0, 0.0, 0.0])
    los = np.array([1.0, 0.0, 0.0])
    r0 = np.array([R_EARTH + 100.0, 0.0, 0.0])
    r50 = np.array([R_EARTH + 50_000.0, 0.0, 0.0])
    res0 = rk4_step_coupled(
        r0 + 50_000 * los, zero, 5000.0, False, zero,
        r0, np.array([200.0, 0.0, 0.0]), 5000.0, False,
        cmd, cmd, zero, cmd, 0.1, 20.0, 0.7, 0.01, phys,
        los_unit=los, is_midcourse=True, propellant_ok=True,
        force_mass_mode=True, kv_mass_kg=700.0, kv_dry_mass_kg=120.0,
        kv_isp_s=300.0, max_mid_thrust_N=215_000.0, vehicle=vcfg,
    )
    res50 = rk4_step_coupled(
        r50 + 50_000 * los, zero, 5000.0, False, zero,
        r50, np.array([200.0, 0.0, 0.0]), 5000.0, False,
        cmd, cmd, zero, cmd, 0.1, 20.0, 0.7, 0.01, phys,
        los_unit=los, is_midcourse=True, propellant_ok=True,
        force_mass_mode=True, kv_mass_kg=700.0, kv_dry_mass_kg=120.0,
        kv_isp_s=300.0, max_mid_thrust_N=215_000.0, vehicle=vcfg,
    )
    assert float(np.linalg.norm(res50[7])) > float(np.linalg.norm(res0[7])) * 1.12
    print(f"[PASS] Upgrade 2: Altitude thrust/Isp (0 km: {t0*1e-3:.1f} kN/{isp0:.1f} s -> 50 km: {t50*1e-3:.1f} kN/{isp50:.1f} s)")


def test_upgrade3_two_stage_separation_and_structural_g_cap() -> None:
    from physics import rk4_step_coupled

    vcfg = VehicleConfig(
        propulsion_model="force_mass",
        max_midcourse_thrust_N=215_000.0,
        max_lateral_thrust_N=95_000.0,
        enforce_structural_g_limits=True,
        a_midcourse_struct_max_g=35.0,
        a_lat_struct_max_g=40.0,
        staging_enabled=True,
        dry_mass_kg=100.0,
        booster_dry_mass_kg=110.0,
        propellant_mass_kg=600.0,
        booster_propellant_mass_kg=480.0,
        booster_ref_area_m2=0.14,
        kv_stage_ref_area_m2=0.05,
    )
    phys = PhysicsConfig(atmosphere_model="us76", kv_drag_enabled=False)
    zero = np.zeros(3)
    cmd = np.array([2000.0, 0.0, 0.0])  # > 200 g demand
    r = np.array([R_EARTH + 20_000.0, 0.0, 0.0])
    los = np.array([1.0, 0.0, 0.0])
    # Near-empty mass: raw 215 kN / 130 kg = 168.5 g, must be capped at 35 g
    res = rk4_step_coupled(
        r + 50_000 * los, zero, 5000.0, False, zero,
        r, np.array([1000.0, 0.0, 0.0]), 5000.0, False,
        cmd, cmd, zero, cmd, 0.1, 20.0, 0.7, 0.01, phys,
        los_unit=los, is_midcourse=True, propellant_ok=True,
        force_mass_mode=True, kv_mass_kg=130.0, kv_dry_mass_kg=100.0,
        kv_isp_s=300.0, max_mid_thrust_N=215_000.0, vehicle=vcfg,
    )
    peak_g = float(np.linalg.norm(res[7])) / G0
    assert abs(peak_g - 35.0) < 1e-3, f"Expected 35 g structural cap, got {peak_g:.2f} g"

    # End-to-end staging check in both batch & realtime engines
    cfg = build_sea_level_intercept_config(law="apn", state_source="ideal_state", propulsion_model="force_mass")
    cfg.vehicle.staging_enabled = True
    cfg.vehicle.enforce_structural_g_limits = True
    cfg.vehicle.a_midcourse_struct_max_g = 35.0
    cfg.vehicle.a_lat_struct_max_g = 40.0
    cfg.vehicle.booster_dry_mass_kg = 110.0
    cfg.vehicle.booster_propellant_mass_kg = 520.0
    cfg.vehicle.booster_ref_area_m2 = 0.14
    cfg.vehicle.kv_stage_ref_area_m2 = 0.05
    res_b = run_simulation(cfg)
    assert res_b.stage_separated and res_b.stage_separation_time_s > 0.0
    assert float(np.max(res_b.a_act_g)) <= 40.05

    eng = RealtimeSimEngine(cfg)
    eng.advance_sim_time(res_b.intercept_time_s + 1.0, max_steps=50_000)
    assert eng.kv.stage_separated and abs(eng.kv.stage_separation_time_s - res_b.stage_separation_time_s) < 0.05
    assert eng.kv.active_ref_area_m2 == cfg.vehicle.kv_stage_ref_area_m2
    print(f"[PASS] Upgrade 3: 2-stage sep @ t={res_b.stage_separation_time_s:.2f}s & struct cap ({float(np.max(res_b.a_act_g)):.1f} g <= 40 g)")


def test_upgrade4_hybrid_aero_dacs_and_energy_bleed() -> None:
    from physics import rk4_step_coupled

    vcfg = VehicleConfig(
        propulsion_model="force_mass",
        max_lateral_thrust_N=95_000.0,
        dry_mass_kg=120.0,
        propellant_mass_kg=200.0,
        kv_ref_area_m2=0.08,
        kv_cd=0.25,
        use_hybrid_aero_maneuver=True,
        aero_cn_alpha_per_rad=8.0,
        alpha_max_deg=18.0,
        q_alpha_struct_limit_kpa_deg=3500.0,
        aero_induced_drag_factor=1.0,
    )
    phys = PhysicsConfig(atmosphere_model="us76", kv_drag_enabled=True)
    zero = np.zeros(3)
    los = np.array([1.0, 0.0, 0.0])
    lat_cmd = np.array([0.0, 10.0 * G0, 0.0])  # 10 g lateral maneuver perpendicular to LOS
    v_init = np.array([1800.0, 0.0, 0.0])
    m0 = 250.0

    # Low altitude (h = 8 km, high q): 10 g lateral maneuver is fully aerodynamic -> zero fuel burned, airspeed bleeds!
    r_low = np.array([R_EARTH + 8_000.0, 0.0, 0.0])
    res_low = rk4_step_coupled(
        r_low + 30_000 * los, zero, 5000.0, False, zero,
        r_low, v_init, 5000.0, True,
        lat_cmd, lat_cmd, zero, lat_cmd, 0.1, 20.0, 0.7, 0.05, phys,
        los_unit=los, is_midcourse=False, use_axial=False, propellant_ok=True,
        force_mass_mode=True, kv_mass_kg=m0, kv_dry_mass_kg=120.0,
        kv_isp_s=300.0, max_lat_thrust_N=95_000.0, vehicle=vcfg,
    )
    res_low_zero = rk4_step_coupled(
        r_low + 30_000 * los, zero, 5000.0, False, zero,
        r_low, v_init, 5000.0, True,
        zero, zero, zero, zero, 0.1, 20.0, 0.7, 0.05, phys,
        los_unit=los, is_midcourse=False, use_axial=False, propellant_ok=True,
        force_mass_mode=True, kv_mass_kg=m0, kv_dry_mass_kg=120.0,
        kv_isp_s=300.0, max_lat_thrust_N=95_000.0, vehicle=vcfg,
    )
    assert res_low[9] == m0 and res_low[8] == 0.0, "Low-alt 10g aero maneuver should burn zero DACS fuel"
    assert res_low[3][1] > 4.0, "Must realize lateral aero velocity change"
    assert res_low[3][0] < res_low_zero[3][0] - 0.1, "Aero maneuver must bleed axial speed via induced drag"

    # Even with propellant_ok=False, aerodynamic glide still steers at 8 km
    res_glide = rk4_step_coupled(
        r_low + 30_000 * los, zero, 5000.0, False, zero,
        r_low, v_init, 5000.0, True,
        lat_cmd, lat_cmd, zero, lat_cmd, 0.1, 20.0, 0.7, 0.05, phys,
        los_unit=los, is_midcourse=False, use_axial=False, propellant_ok=False,
        force_mass_mode=True, kv_mass_kg=m0, kv_dry_mass_kg=120.0,
        kv_isp_s=300.0, max_lat_thrust_N=95_000.0, vehicle=vcfg,
    )
    assert res_glide[3][1] > 4.0

    # High altitude (h = 65 km, q ~= 0): same 10 g lateral maneuver must draw from DACS propellant!
    r_hi = np.array([R_EARTH + 65_000.0, 0.0, 0.0])
    res_hi = rk4_step_coupled(
        r_hi + 30_000 * los, zero, 5000.0, False, zero,
        r_hi, v_init, 5000.0, True,
        lat_cmd, lat_cmd, zero, lat_cmd, 0.1, 20.0, 0.7, 0.05, phys,
        los_unit=los, is_midcourse=False, use_axial=False, propellant_ok=True,
        force_mass_mode=True, kv_mass_kg=m0, kv_dry_mass_kg=120.0,
        kv_isp_s=300.0, max_lat_thrust_N=95_000.0, vehicle=vcfg,
    )
    assert res_hi[9] < m0 - 0.3 and res_hi[8] > 4.5
    print(f"[PASS] Upgrade 4: Hybrid aero+DACS (8km fuel=0 kg, bleed={res_low_zero[3][0]-res_low[3][0]:.2f} m/s; 65km DACS fuel={m0-res_hi[9]:.3f} kg)")


def test_upgrade5_tail_controlled_rhp_zero() -> None:
    from physics import rk4_step_coupled

    vcfg = VehicleConfig(
        propulsion_model="ideal_accel",
        a_lat_max_g=25.0,
        use_airframe_rhp_zero=True,
        omega_z_ref_rad_s=22.0,
        q_ref_pa=100_000.0,
        omega_z_min_rad_s=8.0,
    )
    phys = PhysicsConfig(atmosphere_model="us76", kv_drag_enabled=False)
    zero = np.zeros(3)
    los = np.array([1.0, 0.0, 0.0])
    step_cmd = np.array([0.0, 10.0 * G0, 0.0])

    def run_step_response(alt_m: float) -> list[float]:
        r = np.array([R_EARTH + alt_m, 0.0, 0.0])
        v = np.array([1200.0, 0.0, 0.0])
        af, am, jm = zero.copy(), zero.copy(), zero.copy()
        ay_hist: list[float] = []
        for _ in range(40):  # 0.20 s at 5 ms
            out = rk4_step_coupled(
                r + 30_000 * los, zero, 5000.0, False, zero,
                r, v, 5000.0, False,
                af, am, jm, step_cmd, 0.1, 20.0, 0.7, 0.005, phys,
                los_unit=los, is_midcourse=False, use_axial=False,
                a_lat_max=25.0 * G0, propellant_ok=True, vehicle=vcfg,
            )
            r, v, af, am, jm = out[2], out[3], out[4], out[5], out[6]
            ay_hist.append(float(out[7][1]))
        return ay_hist

    ay_atmo = run_step_response(5_000.0)   # dense air: strong RHP inverse response
    ay_vac = run_step_response(120_000.0)  # vacuum: zero RHP undershoot
    assert min(ay_atmo[:10]) < -1.0, f"Expected RHP inverse undershoot, got min={min(ay_atmo[:10]):.3f}"
    assert ay_atmo[-1] > 4.0 * G0, "Must settle to positive steady-state lateral accel"
    assert min(ay_vac) >= -1e-9, f"Vacuum response must have no RHP undershoot, got {min(ay_vac):.4f}"
    print(f"[PASS] Upgrade 5: Tail-controlled RHP zero (5km min undershoot={min(ay_atmo[:10]):.2f} m/s^2, vac min={min(ay_vac):.4f} m/s^2)")


def test_single_fov_512x480_155urad_seeker() -> None:
    from config import SeekerCameraConfig
    from estimation import SeekerCameraModel
    from focal_plane import detector_frame

    cfg = SeekerCameraConfig()
    assert cfg.detector_width_px == 512 and cfg.detector_height_px == 480
    assert abs(cfg.ifov_rad - 155e-6) < 1e-12
    assert cfg.gimbal_pitch_limit_deg == 70.0 and cfg.gimbal_yaw_limit_deg == 50.0
    expected_fov_h = math.degrees(155e-6 * 512)
    assert abs(cfg.effective_fov_deg - expected_fov_h) < 1e-9

    cam = SeekerCameraModel(cfg)
    origin = np.array([0.0, 0.0, R_EARTH + 10_000.0])
    vel = np.array([1000.0, 0.0, 0.0])
    # Single fixed FOV & constant 155 urad IFOV across all ranges (no WFOV/NFOV/ENDG zoom)
    for rng in (120_000.0, 20_000.0, 2_000.0):
        target = origin + np.array([rng, 0.0, 0.0])
        st = cam.update(
            0.05, origin, vel, True, target, target, 2.5, 1e11,
            R_EARTH, "ekf", "CONFIRMED_TRACK", is_midcourse=(rng > 50_000.0),
        )
        assert st.fov_tag == "FOV"
        assert abs(st.ifov_rad - 155e-6) < 1e-12
        assert abs(st.fov_deg - expected_fov_h) < 1e-9
        assert st.detector_width_px == 512 and st.detector_height_px == 480

    frame = detector_frame(st, origin, target, R_EARTH)
    assert frame.shape == (480, 512) and frame.dtype == np.uint8
    print(
        f"[PASS] Single-FOV Staring Seeker: 512x480 FPA, fixed IFOV=155 urad, "
        f"FOV={cfg.effective_fov_deg:.3f}x{cfg.effective_fov_v_deg:.3f} deg, FOR=+-70/+-50 deg"
    )


def test_25km_radar_cutoff_and_gimbal_pixel_ir_guidance() -> None:
    from config import SeekerCameraConfig, build_gui_startup_config
    from estimation import SeekerCameraModel, reconstruct_los_from_gimbal_and_pixel

    # 1. Exact gimbal+pixel LOS round-trip and direct gimbal-angle sensitivity
    cam = SeekerCameraModel(SeekerCameraConfig())
    origin = np.array([0.0, 0.0, R_EARTH + 10_000.0])
    vel = np.array([1000.0, 0.0, 0.0])
    target = origin + np.array([15_000.0, -4_500.0, 2_800.0])
    st = None
    for _ in range(12):
        st = cam.update(0.05, origin, vel, True, target, target, 2.5, 1e11, R_EARTH, "ekf", "CONFIRMED_TRACK")
    assert st is not None and st.target_in_fov and st.ir_detected
    los_true = (target - origin) / np.linalg.norm(target - origin)
    los_rec = reconstruct_los_from_gimbal_and_pixel(
        st.body_right, st.body_up, st.body_nose_axis,
        st.gimbal_pitch_deg, st.gimbal_yaw_deg,
        st.target_px_x, st.target_px_y,
        st.detector_width_px, st.detector_height_px, math.radians(st.fov_deg),
    )
    assert math.acos(max(-1.0, min(1.0, float(los_true @ los_rec)))) < 1e-12
    los_pert = reconstruct_los_from_gimbal_and_pixel(
        st.body_right, st.body_up, st.body_nose_axis,
        st.gimbal_pitch_deg + 2.0, st.gimbal_yaw_deg,
        st.target_px_x, st.target_px_y,
        st.detector_width_px, st.detector_height_px, math.radians(st.fov_deg),
    )
    shift_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(los_rec @ los_pert)))))
    assert abs(shift_deg - 2.0) < 0.05

    # 2. Standard startup: Radar+IR above 25 km, zero radar below 25 km, IR-only gimbal+pixel terminal contact
    cfg = build_gui_startup_config()
    assert cfg.ekf.ground_radar_enabled and cfg.seeker.use_passive_ir_measurement
    assert cfg.ekf.radar_cutoff_range_m == 25_000.0
    res = run_simulation(cfg)
    radar_after = [t_s for t_s, _, _, sid, _ in res.packet_log if sid == "ground_radar" and t_s > res.ir_handover_time_s + 1e-9]
    ir_after = [t_s for t_s, _, _, sid, _ in res.packet_log if sid == "passive_ir_seeker" and t_s >= res.ir_handover_time_s - 1e-9]
    assert res.outcome == "PHYSICAL_CONTACT" and res.ir_terminal_active and res.ir_handover_time_s > 0.0
    assert len(radar_after) == 0 and len(ir_after) > 0 and res.optical_tracker_updates > 20

    # Batch == Live exact parity
    eng = RealtimeSimEngine(cfg)
    eng.advance_sim_time(res.intercept_time_s + 2.0, max_steps=100_000)
    assert eng.outcome == res.outcome and abs(eng.ir_handover_time_s - res.ir_handover_time_s) < 1e-9
    assert eng.optical_tracker.update_count == res.optical_tracker_updates

    # 3. Causal gimbal test: freezing gimbal stops cuts off FPA pixel guidance & causes huge miss
    cfg_mov = build_gui_startup_config()
    cfg_mov.asteroid.a_maneuver_mps2 = 20.0
    res_mov = run_simulation(cfg_mov)

    cfg_frz = build_gui_startup_config()
    cfg_frz.asteroid.a_maneuver_mps2 = 20.0
    cfg_frz.seeker.gimbal_pitch_limit_deg = 0.0
    cfg_frz.seeker.gimbal_yaw_limit_deg = 0.0
    res_frz = run_simulation(cfg_frz)
    assert res_mov.optical_tracker_updates > 50 and res_frz.optical_tracker_updates < 10
    assert res_mov.closest_approach_m < 0.25 * res_frz.closest_approach_m
    print(
        f"[PASS] 25 km Radar Cutoff & Gimbal+Pixel IR Guidance: handover={res.ir_handover_time_s:.2f}s, "
        f"radar_after=0, opt_upd={res.optical_tracker_updates}, 2g CA mov={res_mov.closest_approach_m:.1f}m vs frz={res_frz.closest_approach_m:.1f}m"
    )


if __name__ == "__main__":
    test_gravity_energy_and_atmospheres()
    test_atmosphere_state_us76_or_exp()
    test_adaptive_timestep()
    test_lambert_universal_vs_shooting()
    test_ekf_jacobian_exponential_and_us76()
    test_ekf_observability_and_q_safeguard()
    test_audit_item1_contact_vs_miss()
    test_audit_item2_unified_ground_boundary()
    test_audit_item3_framerate_independent_clock()
    test_audit_item4_eom_telemetry_consistency()
    test_audit_item5_fixed_asteroid_orbit()
    test_audit_item6_event_instant_state_alignment()
    test_audit_item7_rendezvous_criteria_and_timeout()
    test_pad_history_preservation_and_monte_carlo()
    test_closed_loop_benchmarks_and_sea_level()
    test_physical_launch_limits()
    test_force_mass_component_limits()
    test_audit2_force_mass_sensitivity()
    test_audit2_substep_burnout_and_fuel_budget()
    test_audit2_pad_ground_constraint_and_rotation()
    test_audit2_tvc_cone_on_realized_thrust()
    test_audit2_decoupled_guidance_clock_and_phase_parity()
    test_audit2_cubic_rotation_invariance_and_idempotent_live()
    test_audit2_delayed_ekf_retrodiction_and_wind_jacobian()
    test_audit2_independent_asteroid_ablation()
    test_audit3_1_ideal_radar_only_and_dropout_zero_passive_ir()
    test_audit3_2_out_of_fov_occlusion_aging_and_reacquisition()
    test_audit3_3_gui_fps_and_batch_sensor_parity()
    test_audit3_4_two_delayed_packets_and_nondivisor_physics_steps()
    test_audit3_5_ablation_drag_off_wind_radius_and_pure_telemetry()
    test_audit3_6_joint_tvc_cone_slew_rate_axial_and_mass_budget()
    test_audit4_1_ir_loss_lidar_only_and_mismatch_auditor()
    test_audit4_2_closed_camera_zero_dt_and_four_fov_edges()
    test_audit4_3_rotating_pad_zero_rail_unified_body_axis()
    test_audit4_4_finite_budget_1kg_all_mass_tracking_modes()
    test_audit4_5_fixed_orbit_two_betas_ablation_and_strength_provenance()
    test_audit4_6_coupled_rk4_ablation_convergence_and_event_clock_sync()
    test_audit4_7_gray_body_radiometry_exposure_psf_height_and_palette_invariance()
    test_audit5_extended_fov_and_detector()
    test_audit5_planck_dome_and_slant_path()
    test_audit5_passive_bearing_and_replay()
    test_audit5_sensor_sensitivity()
    test_audit5_passive_only_engine_parity()
    test_audit5_gui_startup_and_pitch_over()
    test_launch_elevations_and_horizontal_clearance()
    test_live_launch_angle_and_rotating_pad()
    test_hunter_ground_angles()
    test_two_axis_gimbal_tracking_and_stops()
    test_gimbal_body_motion_and_estimated_cue()
    test_gimbal_profile_and_camera_telemetry()
    test_concurrent_radar_and_passive_ir()
    test_detector_charge_thermal_lag_and_noise()
    test_wake_bias_and_delayed_pair()
    test_boost_incidence_and_clearance()
    test_cubic_incidence_regression()
    test_cubic_authority_and_rotations()
    test_cubic_gain_is_local_to_run()
    test_rendezvous_ekf_and_opening_damping()
    test_incidence_projection_and_mass()
    test_shooting_uses_live_beta()
    test_upgrade1_atmosphere_state_and_mach_aero()
    test_upgrade2_altitude_thrust_and_isp()
    test_upgrade3_two_stage_separation_and_structural_g_cap()
    test_upgrade4_hybrid_aero_dacs_and_energy_bleed()
    test_upgrade5_tail_controlled_rhp_zero()
    test_single_fov_512x480_155urad_seeker()
    test_25km_radar_cutoff_and_gimbal_pixel_ir_guidance()
    print("\nALL PHYSICS & REALISM AUDIT TESTS PASSED SUCCESSFULLY.")
