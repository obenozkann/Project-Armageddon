"""Diagnostic plotting module generating 4 publication-grade figures.

Figures saved to ``output_dir``:
  1. ``fig1_trajectory_profile.png``: 3D ECI trajectory & altitude vs. downrange
  2. ``fig2_miss_distance_comparison.png``: Miss distance bar chart across guidance
     laws (Ideal & EKF) + rendezvous standoff range & velocity convergence
  3. ``fig3_acceleration_deltav.png``: Commanded vs. actual KV acceleration [g]
     with saturation bounds & cumulative delta-V [m/s]
  4. ``fig4_los_rate_and_ekf_observability.png``: LOS rate convergence & Zarchan
     EKF ballistic coefficient observability (``beta_hat`` +/- sigma vs altitude)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import R_EARTH
from estimation import ObservabilityResult
from simulate import SimulationResult

# Consistent colorblind-friendly palette
_COLORS = {
    "pn": "#1f77b4",
    "apn": "#ff7f0e",
    "yanushevsky_cubic": "#2ca02c",
    "rendezvous": "#9467bd",
}


def _configure_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
        "figure.dpi": 140,
        "savefig.bbox": "tight",
    })


def plot_trajectory_profile(
    ref_result: SimulationResult,
    rv_result: SimulationResult | None,
    output_path: Path,
) -> Path:
    """Figure 1: 3D ECI trajectory & altitude vs. downrange profile."""
    fig = plt.figure(figsize=(13.5, 5.6))

    # Shift ECI Z by R_EARTH for readable kilometer axes centered near +Z
    rt_km = ref_result.r_t.copy()
    rt_km[:, 2] -= R_EARTH
    rt_km *= 1e-3

    rm_km = ref_result.r_m.copy()
    rm_km[:, 2] -= R_EARTH
    rm_km *= 1e-3

    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.plot(rt_km[:, 0], rt_km[:, 1], rt_km[:, 2], color="#d62728", lw=2.2, label="Asteroid (Target)")
    ax3d.plot(rm_km[:, 0], rm_km[:, 1], rm_km[:, 2], color="#1f77b4", lw=2.0, label="Asteroid Hunter")

    # Mark handover point if midcourse occurred
    term_idx = int(np.argmax(ref_result.phase >= 0.5)) if np.any(ref_result.phase >= 0.5) else 0
    if ref_result.handover_time_s > 0.0 and term_idx < len(rm_km):
        ax3d.scatter(
            rm_km[term_idx, 0], rm_km[term_idx, 1], rm_km[term_idx, 2],
            color="#ff7f0e", s=55, marker="^", zorder=5,
            label=f"Midcourse->Terminal ({ref_result.handover_time_s:.1f} s)",
        )

    ax3d.scatter(
        rt_km[-1, 0], rt_km[-1, 1], rt_km[-1, 2],
        color="black", s=95, marker="*", zorder=6,
        label=f"Intercept ({ref_result.intercept_alt_km:.1f} km)",
    )
    ax3d.set_xlabel("Downrange X [km]")
    ax3d.set_ylabel("Crossrange Y [km]")
    ax3d.set_zlabel("Z - R_E [km]")
    ax3d.set_title("3D ECI Trajectory (Local-Vertical Shifted)")
    ax3d.legend(loc="best")
    ax3d.view_init(elev=20, azim=-55)

    # Panel 2: Altitude vs Downrange X (dynamic target corridor from scenario!)
    ax2 = fig.add_subplot(1, 2, 2)
    h_lo, h_hi = ref_result.corridor_alt_km
    band_col = "#fef08a" if h_hi <= 30.0 else "#cfe8f7"
    ax2.axhspan(h_lo, h_hi, color=band_col, alpha=0.55, label=f"Target Corridor ({h_lo:.0f}-{h_hi:.0f} km)")
    if ref_result.strength_exceeded and np.isfinite(ref_result.strength_exceeded_time_s):
        post_mask = ref_result.t >= ref_result.strength_exceeded_time_s
        if np.any(post_mask):
            i_br = int(np.where(post_mask)[0][0])
            ax2.plot(rt_km[:i_br + 1, 0], ref_result.alt_t_km[:i_br + 1], color="#d62728", lw=2.2, label="Asteroid (Intact)")
            ax2.plot(
                rt_km[i_br:, 0], ref_result.alt_t_km[i_br:],
                color="#d62728", lw=2.0, linestyle="--",
                label=f"Post σ>σ_max (1-body, t={ref_result.strength_exceeded_time_s:.1f}s)",
            )
        else:
            ax2.plot(rt_km[:, 0], ref_result.alt_t_km, color="#d62728", lw=2.2, label="Asteroid Altitude")
    else:
        ax2.plot(rt_km[:, 0], ref_result.alt_t_km, color="#d62728", lw=2.2, label="Asteroid Altitude")
    ax2.plot(rm_km[:, 0], ref_result.alt_m_km, color="#1f77b4", lw=2.0, label="KV Altitude")

    if ref_result.handover_time_s > 0.0 and term_idx < len(rm_km):
        ax2.scatter(
            rm_km[term_idx, 0], ref_result.alt_m_km[term_idx],
            color="#ff7f0e", s=60, marker="^", zorder=5,
            label="Terminal Handover",
        )
    ax2.scatter(
        rt_km[-1, 0], ref_result.intercept_alt_km,
        color="black", s=110, marker="*", zorder=6,
        label=f"{ref_result.outcome} ({ref_result.intercept_alt_km:.1f} km, d={ref_result.miss_distance_m:.2f} m)",
    )
    if rv_result is not None and rv_result.mode == "rendezvous":
        rv_km = rv_result.r_m.copy()
        rv_km[:, 2] -= R_EARTH
        rv_km *= 1e-3
        ax2.plot(
            rv_km[-1, 0], rv_result.alt_m_km[-1],
            marker="D", markersize=6.5, color=_COLORS["rendezvous"], linestyle="None",
            label=f"Rendezvous End ({rv_result.alt_m_km[-1]:.1f} km)",
        )

    ax2.set_xlabel("Downrange ECI X [km]")
    ax2.set_ylabel("Altitude [km]")
    ax2.set_title("Altitude vs. Downrange Profile")
    ax2.grid(True)
    ax2.legend(loc="best")

    fig.suptitle(
        f"Upper-Atmosphere Intercept Profile — {ref_result.label}",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_miss_distance_comparison(
    intercept_results: list[SimulationResult],
    rv_result: SimulationResult | None,
    output_path: Path,
) -> Path:
    """Figure 2: Miss distance comparison & rendezvous convergence."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Left: grouped bar chart of final miss distances
    ax = axes[0]
    if intercept_results:
        labels = [r.label for r in intercept_results]
        misses = [r.miss_distance_m for r in intercept_results]
        colors = [
            _COLORS.get(r.law, "#555555") for r in intercept_results
        ]
        hatches = ["//" if r.state_source == "ekf" else "" for r in intercept_results]
        x = np.arange(len(labels))
        bars = ax.bar(x, misses, color=colors, edgecolor="black", linewidth=0.7, alpha=0.88)
        for bar, h in zip(bars, hatches):
            bar.set_hatch(h)

        ymax = max(misses) if max(misses) > 0 else 1.0
        for bar, m in zip(bars, misses):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.025 * ymax,
                f"{m:.3f} m",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold",
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right")
        ax.set_ylim(0.0, ymax * 1.22)
    else:
        ax.text(0.5, 0.5, "No intercept runs provided", ha="center", va="center", transform=ax.transAxes)

    ax.set_ylabel("Final Miss Distance [m]")
    ax.set_title("Miss Distance Comparison (Hatched = 7-State EKF)")
    ax.grid(True, axis="y")

    # Right: Rendezvous standoff range & velocity-matching error convergence
    ax_r = axes[1]
    if rv_result is not None:
        line1 = ax_r.semilogy(
            rv_result.t, np.maximum(rv_result.standoff_error_m, 1e-4),
            color=_COLORS["rendezvous"], lw=2.2,
            label=f"Standoff Error r_f [m] (end: {rv_result.miss_distance_m:.2f} m; true rng {rv_result.true_final_range_m:.1f} m)",
        )
        ax_r.set_xlabel("Simulation Time [s]")
        ax_r.set_ylabel("Standoff Range Error r_f [m]", color=_COLORS["rendezvous"])
        ax_r.tick_params(axis="y", labelcolor=_COLORS["rendezvous"])
        ax_r.grid(True, which="both")

        ax_r2 = ax_r.twinx()
        line2 = ax_r2.semilogy(
            rv_result.t, np.maximum(rv_result.v_rel_norm, 1e-4),
            color="#d62728", lw=2.0, linestyle="--",
            label=f"Relative Speed ||V_T - V_M|| [m/s] (end: {rv_result.final_rel_speed_mps:.2f} m/s)",
        )
        ax_r2.set_ylabel("Relative Speed [m/s]", color="#d62728")
        ax_r2.tick_params(axis="y", labelcolor="#d62728")

        lines = line1 + line2
        lbls = [l.get_label() for l in lines]
        ax_r.legend(lines, lbls, loc="upper right")
        ax_r.set_title("Soft-Capture Rendezvous Convergence (Yanushevsky Law)")
    else:
        ax_r.text(0.5, 0.5, "No rendezvous run provided", ha="center", va="center", transform=ax_r.transAxes)

    fig.suptitle("Guidance Accuracy & Soft-Capture Convergence", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_acceleration_deltav(
    intercept_results: list[SimulationResult],
    output_path: Path,
    a_lat_max_g: float = 15.0,
) -> Path:
    """Figure 3: Commanded vs. actual KV acceleration [g] & cumulative delta-V."""
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True)

    # Pick Yanushevsky Cubic (ideal) as hero curve if present
    hero = intercept_results[0]
    for r in intercept_results:
        if r.law == "yanushevsky_cubic" and r.state_source == "ideal_state":
            hero = r
            break

    ax1 = axes[0]
    ax1.plot(hero.t, hero.a_cmd_g, color="#1f77b4", lw=1.8, alpha=0.85, label=f"Commanded Accel ({hero.label})")
    ax1.plot(hero.t, hero.a_act_g, color="#d62728", lw=1.8, linestyle="--", label="Actual KV Accel (with FCS Lag)")
    ax1.axhline(a_lat_max_g, color="black", lw=1.1, linestyle=":", label=f"Lateral Divert Limit ({a_lat_max_g:.0f} g)")
    if hero.handover_time_s > 0.0:
        ax1.axvline(hero.handover_time_s, color="#ff7f0e", lw=1.2, linestyle="-.", label=f"Terminal Handover ({hero.handover_time_s:.1f} s)")
    ax1.set_ylabel("Acceleration Magnitude [g]")
    ax1.set_title(f"Commanded vs. Actual KV Acceleration — {hero.label}")
    ax1.grid(True)
    ax1.legend(loc="upper right")

    ax2 = axes[1]
    seen_ideal = [r for r in intercept_results if r.state_source == "ideal_state"]
    plot_set = seen_ideal if seen_ideal else intercept_results
    for r in plot_set:
        ax2.plot(
            r.t, r.delta_v_act,
            color=_COLORS.get(r.law, "#444444"),
            lw=2.0,
            label=f"{r.label} (Actual: {r.total_dv_act_mps:.1f} | Cmd: {r.total_dv_cmd_mps:.1f} m/s)",
        )
    if hero.handover_time_s > 0.0:
        ax2.axvline(hero.handover_time_s, color="#ff7f0e", lw=1.2, linestyle="-.")
    ax2.set_xlabel("Simulation Time [s]")
    ax2.set_ylabel("Cumulative ΔV [m/s]")
    ax2.set_title("Cumulative Delta-V Consumption")
    ax2.grid(True)
    ax2.legend(loc="lower right")

    fig.suptitle("Asteroid Hunter Control Effort & Propellant Budget", fontsize=13, fontweight="bold", y=1.01)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_los_rate_and_ekf_observability(
    intercept_results: list[SimulationResult],
    obs_result: ObservabilityResult,
    output_path: Path,
) -> Path:
    """Figure 4: Terminal LOS rate convergence & EKF beta observability vs altitude."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Left: LOS rate convergence (terminal phase)
    ax1 = axes[0]
    plot_set = [r for r in intercept_results if r.state_source == "ideal_state"]
    if not plot_set:
        plot_set = intercept_results
    intercept_alt = plot_set[0].intercept_alt_km if plot_set else 94.0

    for r in plot_set:
        mask = r.phase >= 0.5
        if not np.any(mask):
            mask = np.ones_like(r.t, dtype=bool)
        t_term = r.t[mask]
        lr = np.maximum(r.los_rate_norm[mask], 1e-8)
        ax1.semilogy(
            t_term, lr,
            color=_COLORS.get(r.law, "#444444"),
            lw=2.0,
            label=f"{r.label}",
        )
    ax1.set_xlabel("Simulation Time [s]")
    ax1.set_ylabel("LOS Rate ||λ̇|| [rad/s]")
    ax1.set_title("Terminal Line-of-Sight Rate Convergence")
    ax1.grid(True, which="both")
    ax1.legend(loc="best")

    # Right: Zarchan EKF ballistic coefficient observability vs altitude
    ax2 = axes[1]
    alt = obs_result.alt_km
    err = obs_result.beta_hat - obs_result.beta_true
    sig = obs_result.sigma_beta

    ax2.plot(alt, obs_result.beta_hat, color="#1f77b4", lw=2.2, label="EKF Estimate β̂(h)")
    ax2.axhline(obs_result.beta_true, color="#2ca02c", lw=1.8, linestyle="--", label=f"True β = {obs_result.beta_true:.0f} kg/m²")
    ax2.fill_between(
        alt,
        np.maximum(obs_result.beta_hat - sig, 0.0),
        obs_result.beta_hat + sig,
        color="#1f77b4", alpha=0.22,
        label="±1σ_β Bounds",
    )
    ax2.axvline(50.0, color="#d62728", lw=1.2, linestyle=":", label="~50 km Observability Onset")
    ax2.axvline(intercept_alt, color="black", lw=1.2, linestyle="-.", label=f"Intercept Alt ({intercept_alt:.1f} km)")

    ax2.set_xlabel("Asteroid Altitude [km] (Descending →)")
    ax2.set_ylabel("Ballistic Coefficient β [kg/m²]")
    ax2.set_title("EKF Ballistic Coefficient Observability (Q_β > 0)")
    ax2.set_xlim(float(np.max(alt)), float(np.min(alt)))
    ax2.set_ylim(-500.0, max(obs_result.beta_true * 3.8, float(np.max(obs_result.beta_hat)) * 1.15))
    ax2.grid(True)
    ax2.legend(loc="upper right")

    # Small annotation summarizing final error at low altitude
    final_err = err[-1]
    ax2.annotate(
        f"At {alt[-1]:.0f} km:\nβ̂ = {obs_result.beta_hat[-1]:.0f}\nerr = {final_err:+.0f} kg/m²",
        xy=(alt[-1], obs_result.beta_hat[-1]),
        xytext=(alt[-1] + 35.0, obs_result.beta_true * 0.45),
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888", alpha=0.9),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0),
    )

    fig.suptitle("LOS Rate Convergence & Zarchan EKF Observability", fontsize=13, fontweight="bold", y=1.02)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def export_single_run_figures(
    run_result: SimulationResult,
    output_dir: Path,
    prefix: str = "active_run_",
) -> list[Path]:
    """Export diagnostic figures for the single active simulation run."""
    _configure_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    saved.append(
        plot_trajectory_profile(
            run_result,
            run_result if run_result.mode == "rendezvous" else None,
            output_dir / f"{prefix}trajectory.png",
        )
    )
    saved.append(
        plot_acceleration_deltav(
            [run_result],
            output_dir / f"{prefix}acceleration_deltav.png",
            a_lat_max_g=max(15.0, float(np.max(run_result.a_act_g)) if len(run_result.a_act_g) else 15.0),
        )
    )
    return saved


def generate_all_figures(
    intercept_results: list[SimulationResult],
    rv_result: SimulationResult | None,
    obs_result: ObservabilityResult,
    output_dir: Path,
) -> list[Path]:
    """Generate and save all 4 diagnostic figures to ``output_dir``."""
    _configure_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if intercept_results:
        hero = intercept_results[0]
        for r in intercept_results:
            if r.law == "yanushevsky_cubic" and r.state_source == "ideal_state":
                hero = r
                break
        saved.append(plot_trajectory_profile(hero, rv_result, output_dir / "fig1_trajectory_profile.png"))
        saved.append(plot_miss_distance_comparison(intercept_results, rv_result, output_dir / "fig2_miss_distance_comparison.png"))
        saved.append(plot_acceleration_deltav(intercept_results, output_dir / "fig3_acceleration_deltav.png"))
        saved.append(plot_los_rate_and_ekf_observability(intercept_results, obs_result, output_dir / "fig4_los_rate_and_ekf_observability.png"))
    elif rv_result is not None:
        saved.append(plot_trajectory_profile(rv_result, rv_result, output_dir / "fig1_trajectory_profile.png"))
        saved.append(plot_miss_distance_comparison([], rv_result, output_dir / "fig2_miss_distance_comparison.png"))
        saved.append(plot_acceleration_deltav([rv_result], output_dir / "fig3_acceleration_deltav.png"))
        saved.append(plot_los_rate_and_ekf_observability([rv_result], obs_result, output_dir / "fig4_los_rate_and_ekf_observability.png"))

    return saved
