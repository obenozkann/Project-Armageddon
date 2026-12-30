"""Monte Carlo dispersion analysis separating physical contact from miss clearance.

Perturbs the **truth** environment (density scale, asteroid properties, entry
angle) while keeping the onboard flight computer's assumed atmosphere nominal
(``density_scale = 1.0``, zero truth leakage). Separates:
  - Contact trials: contact rate %, median time, altitude, relative speed, and
    remaining propellant
  - Miss trials: minimum surface clearance ``max(0, sep - r_contact)`` median,
    P5, and P95 (never mixing geometric contact radius into miss statistics!)
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from config import SimConfig
from simulate import OutcomeType, SimulationResult, run_simulation


@dataclass
class MonteCarloSummary:
    """Aggregated dispersion & sensor/track integrity statistics across ``n_samples`` runs."""

    n_samples: int
    base_label: str
    contact_count: int
    contact_rate_pct: float
    miss_count: int
    # Contact-only statistics (NaN if contact_count == 0)
    contact_median_alt_km: float
    contact_median_time_s: float
    contact_median_rel_speed_mps: float
    contact_median_prop_rem_kg: float
    # Miss-only surface clearance statistics (NaN if miss_count == 0)
    miss_clearance_median_m: float
    miss_clearance_p05_m: float
    miss_clearance_p95_m: float
    # Overall metrics
    median_dv_act_mps: float
    outcome_counts: dict[str, int]
    outcome_rates_pct: dict[str, float]
    outcomes: list[OutcomeType]
    # Audit-3 sensor, observation, coasting, and EKF consistency metrics
    active_models: dict[str, str] = field(default_factory=dict)
    total_obs_by_source: dict[str, int] = field(default_factory=dict)
    mean_valid_obs_per_run: float = 0.0
    mean_passive_ir_obs_per_run: float = 0.0
    max_unverified_lock_duration_s: float = 0.0
    max_coast_duration_s: float = 0.0
    median_max_coast_duration_s: float = 0.0
    obs_age_median_ms: float = float("nan")
    obs_age_p95_ms: float = float("nan")
    ekf_err_sigma_median: float = float("nan")
    ekf_err_sigma_p95: float = float("nan")
    strength_exceeded_rate_pct: float = 0.0
    mean_clamped_ir_frames: float = 0.0


def run_monte_carlo(
    base_cfg: SimConfig,
    n_samples: int = 20,
    master_seed: int = 2026,
    density_sigma_frac: float = 0.12,
    beta_sigma_frac: float = 0.15,
    gamma_sigma_deg: float = 0.4,
) -> MonteCarloSummary:
    """Execute ``n_samples`` paired perturbed simulations with nominal onboard assumptions."""
    rng = np.random.default_rng(master_seed)
    contact_alts: list[float] = []
    contact_times: list[float] = []
    contact_vrels: list[float] = []
    contact_props: list[float] = []
    miss_clearances: list[float] = []
    dvs: list[float] = []
    outcomes: list[OutcomeType] = []

    obs_by_source: Counter[str] = Counter()
    valid_obs_counts: list[int] = []
    passive_ir_counts: list[int] = []
    unverified_locks: list[float] = []
    max_coasts: list[float] = []
    all_obs_ages_ms: list[float] = []
    all_err_sigma: list[float] = []
    strength_exceeded_count = 0
    clamped_ir_frames: list[int] = []

    for i in range(n_samples):
        trial_cfg = deepcopy(base_cfg)
        # Keep onboard assumed atmosphere nominal while perturbing true atmosphere
        trial_cfg.nominal_physics = base_cfg.get_onboard_physics()
        trial_cfg.physics.density_scale = float(
            np.clip(rng.normal(1.0, density_sigma_frac), 0.55, 1.65)
        )
        beta_mult = float(np.clip(rng.normal(1.0, beta_sigma_frac), 0.5, 1.8))
        trial_cfg.asteroid.beta_true = base_cfg.asteroid.beta_true * beta_mult
        trial_cfg.asteroid.density_kg_m3 = base_cfg.asteroid.density_kg_m3 * beta_mult
        trial_cfg.asteroid.gamma_deg = base_cfg.asteroid.gamma_deg + float(
            rng.normal(0.0, gamma_sigma_deg)
        )
        trial_cfg.ekf.seed = int(master_seed + 1000 + i)

        res: SimulationResult = run_simulation(trial_cfg)
        dvs.append(res.total_dv_act_mps)
        outcomes.append(res.outcome)

        obs_by_source.update(res.obs_counts_by_source)
        valid_obs_counts.append(res.valid_obs_count)
        passive_ir_counts.append(res.passive_ir_obs_count)
        unverified_locks.append(res.unverified_lock_duration_s)
        max_coasts.append(res.max_coast_duration_s)
        all_obs_ages_ms.extend(a * 1000.0 for a in res.obs_ages_s)
        all_err_sigma.extend(res.ekf_err_sigma_ratios)
        if res.strength_exceeded:
            strength_exceeded_count += 1
        clamped_ir_frames.append(res.clamped_ir_frame_count)

        if res.outcome == "PHYSICAL_CONTACT":
            contact_alts.append(res.intercept_alt_km)
            contact_times.append(res.intercept_time_s)
            contact_vrels.append(res.final_rel_speed_mps)
            contact_props.append(res.propellant_remaining_kg)
        else:
            miss_clearances.append(res.surface_clearance_m)

    counts = dict(Counter(outcomes))
    rates = {k: 100.0 * v / max(n_samples, 1) for k, v in counts.items()}
    n_c = len(contact_alts)
    n_m = len(miss_clearances)

    if n_m > 0:
        arr_clr = np.asarray(miss_clearances, dtype=np.float64)
        mc_med = float(np.percentile(arr_clr, 50))
        mc_p05 = float(np.percentile(arr_clr, 5))
        mc_p95 = float(np.percentile(arr_clr, 95))
    else:
        mc_med = mc_p05 = mc_p95 = float("nan")

    if all_obs_ages_ms:
        age_arr = np.asarray(all_obs_ages_ms, dtype=np.float64)
        age_med = float(np.percentile(age_arr, 50))
        age_p95 = float(np.percentile(age_arr, 95))
    else:
        age_med = age_p95 = float("nan")

    if all_err_sigma:
        es_arr = np.asarray(all_err_sigma, dtype=np.float64)
        es_med = float(np.percentile(es_arr, 50))
        es_p95 = float(np.percentile(es_arr, 95))
    else:
        es_med = es_p95 = float("nan")

    return MonteCarloSummary(
        n_samples=n_samples,
        base_label=(
            f"{base_cfg.scenario_preset}/{base_cfg.guidance.law}/"
            f"{base_cfg.vehicle.propulsion_model}/{base_cfg.state_source}/{base_cfg.physics.atmosphere_model}"
        ),
        contact_count=n_c,
        contact_rate_pct=100.0 * n_c / max(n_samples, 1),
        miss_count=n_m,
        contact_median_alt_km=float(np.median(contact_alts)) if n_c else float("nan"),
        contact_median_time_s=float(np.median(contact_times)) if n_c else float("nan"),
        contact_median_rel_speed_mps=float(np.median(contact_vrels)) if n_c else float("nan"),
        contact_median_prop_rem_kg=float(np.median(contact_props)) if n_c else float("nan"),
        miss_clearance_median_m=mc_med,
        miss_clearance_p05_m=mc_p05,
        miss_clearance_p95_m=mc_p95,
        median_dv_act_mps=float(np.median(dvs)) if dvs else 0.0,
        outcome_counts=counts,
        outcome_rates_pct=rates,
        outcomes=outcomes,
        active_models=base_cfg.active_models_summary(),
        total_obs_by_source=dict(obs_by_source),
        mean_valid_obs_per_run=float(np.mean(valid_obs_counts)) if valid_obs_counts else 0.0,
        mean_passive_ir_obs_per_run=float(np.mean(passive_ir_counts)) if passive_ir_counts else 0.0,
        max_unverified_lock_duration_s=float(max(unverified_locks)) if unverified_locks else 0.0,
        max_coast_duration_s=float(max(max_coasts)) if max_coasts else 0.0,
        median_max_coast_duration_s=float(np.median(max_coasts)) if max_coasts else 0.0,
        obs_age_median_ms=age_med,
        obs_age_p95_ms=age_p95,
        ekf_err_sigma_median=es_med,
        ekf_err_sigma_p95=es_p95,
        strength_exceeded_rate_pct=100.0 * strength_exceeded_count / max(n_samples, 1),
        mean_clamped_ir_frames=float(np.mean(clamped_ir_frames)) if clamped_ir_frames else 0.0,
    )


def print_monte_carlo_summary(summary: MonteCarloSummary) -> None:
    """Print separated contact-trial, miss-clearance, and sensor/track integrity statistics."""
    print("\n" + "=" * 78)
    print(f"MONTE CARLO DISPERSION SUMMARY ({summary.base_label}, N = {summary.n_samples})")
    print("=" * 78)
    print(f"  Physical Contact Rate : {summary.contact_count}/{summary.n_samples} ({summary.contact_rate_pct:.1f}%)")
    if summary.contact_count > 0:
        print(
            f"  Contact Medians       : t={summary.contact_median_time_s:.2f} s | "
            f"h={summary.contact_median_alt_km:.2f} km | V_rel={summary.contact_median_rel_speed_mps:.1f} m/s | "
            f"Prop rem={summary.contact_median_prop_rem_kg:.1f} kg"
        )
    if summary.miss_count > 0:
        print(
            f"  Miss Surface Clearance: Median={summary.miss_clearance_median_m:.3f} m | "
            f"P5={summary.miss_clearance_p05_m:.3f} m | P95={summary.miss_clearance_p95_m:.3f} m"
        )
    print(f"  Median Actual Delta-V : {summary.median_dv_act_mps:.1f} m/s")
    print(
        f"  Sensor / Track Audit  : obs/run={summary.mean_valid_obs_per_run:.1f} | "
        f"passive_ir/run={summary.mean_passive_ir_obs_per_run:.1f} | "
        f"unverified_lock={summary.max_unverified_lock_duration_s:.3f} s | "
        f"max_coast={summary.max_coast_duration_s:.2f} s"
    )
    if summary.total_obs_by_source:
        print(f"  Obs Counts by Source  : {summary.total_obs_by_source}")
        print(
            f"  Obs Age [ms]          : Median={summary.obs_age_median_ms:.1f} ms | P95={summary.obs_age_p95_ms:.1f} ms"
        )
    if not np.isnan(summary.ekf_err_sigma_median):
        print(
            f"  EKF ||err|| / sigma   : Median={summary.ekf_err_sigma_median:.2f} | P95={summary.ekf_err_sigma_p95:.2f}"
        )
    print(
        f"  Aero / IR Audit       : q>sigma_max={summary.strength_exceeded_rate_pct:.1f}% | "
        f"clamped_IR_frames/run={summary.mean_clamped_ir_frames:.1f}"
    )
    print("  Outcome Breakdown:")
    for outcome, count in sorted(summary.outcome_counts.items()):
        pct = summary.outcome_rates_pct[outcome]
        print(f"    - {outcome:<26}: {count:>4d} / {summary.n_samples} ({pct:5.1f}%)")
    print("=" * 78 + "\n")
