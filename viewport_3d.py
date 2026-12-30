"""60 FPS Interactive 3D Orbital Mission Viewport built with PyQt6 QPainter.

Renders the full 3D ECI scenario (local-vertical shifted so Z - R_E is
altitude) with vectorized NumPy projection — zero OpenGL driver dependencies
and smooth 60+ FPS performance on Windows:
  - Curved Earth surface mesh & glowing 80-120 km upper-atmosphere band
  - Incoming asteroid entry trail with aerodynamic plasma/fireball glow
  - Asteroid Hunter launch pad, midcourse (cyan) & terminal (emerald) trails
  - Animated Asteroid Hunter craft with live TVC exhaust plume scaled by actual g-load
  - Dynamic LOS laser line, Predicted Intercept Point (PIP) reticle, and
    intercept shockwave / soft-capture ring
  - Interactive orbit camera (left-drag rotate, wheel zoom, right-drag pan)
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PyQt6.QtWidgets import QWidget

from config import R_EARTH
from estimation import evaluate_panel_badge
from focal_plane import detector_frame
from realtime_engine import RealtimeSimEngine, TelemetrySnapshot

FloatArray = NDArray[np.float64]
CameraPreset = Literal["overview", "follow_kv", "endgame", "side"]


def format_hunter_angles(snap: TelemetrySnapshot, decimals: int) -> tuple[str, str]:
    """Keep both EO/IR readouts consistent at zero elevation and azimuth wrap."""
    elevation = round(snap.hunter_elevation_deg, decimals) + 0.0  # suppress negative zero
    azimuth = snap.hunter_azimuth_deg
    az_text = "—" if azimuth is None else f"{round(azimuth, decimals) % 360.0:.{decimals}f}°"
    return f"{elevation:+.{decimals}f}°", az_text


class OrbitalViewport3D(QWidget):
    """High-performance interactive 3D orbital mission display for Asteroid Hunter."""

    launch_site_selected = pyqtSignal(float, float)

    def __init__(self, engine: RealtimeSimEngine, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.engine = engine
        self.setMinimumSize(560, 360)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        # Camera spherical parameters (centered in local-km frame: [X, Y, Z - R_E])
        self.azim_deg: float = -54.0
        self.elev_deg: float = 19.0
        self.cam_dist_km: float = 520.0
        self.cam_target_km: FloatArray = np.array([-85.0, -5.0, 108.0], dtype=np.float64)
        self.camera_mode: CameraPreset = "overview"

        # Interactive launch-pad placement mode (or Shift+Click anytime)
        self.place_launch_mode: bool = False
        self._hover_sea_km: tuple[float, float] | None = None

        # Mouse interaction state
        self._drag_mode: str | None = None
        self._last_mouse: QPointF | None = None

        # Precompute deterministic starfield (normalized screen coordinates)
        rng = np.random.default_rng(7)
        self._stars_x = rng.uniform(0.0, 1.0, 140)
        self._stars_y = rng.uniform(0.0, 0.72, 140)
        self._stars_a = rng.integers(55, 190, 140)
        self._stars_r = rng.uniform(0.7, 1.7, 140)

        # Precompute curved Earth surface + 80 km / 120 km atmosphere grid curves
        self._earth_grid_x = np.linspace(-520.0, 260.0, 28, dtype=np.float64)
        self._earth_grid_y = np.linspace(-180.0, 140.0, 12, dtype=np.float64)

        # Visual effect timer state
        self._anim_phase: float = 0.0
        self._impact_pulse: float = 0.0

        # EO/IR thermal seeker PiP state
        self.show_eoir_pip: bool = True
        self._eoir_palette: str = "IRON"  # Cycles: "IRON" -> "WHOT" -> "NVG"
        self._eoir_rect: QRectF = QRectF()
        self._eoir_aperture_rect: QRectF = QRectF()
        self._palette_tables: dict[str, list[int]] = {}

        # Pre-cached fonts (avoids per-frame QFont allocations in paintEvent)
        self._font_sm = QFont("Consolas", 8)
        self._font_sm_bold = QFont("Consolas", 8, QFont.Weight.Bold)
        self._font_xs = QFont("Consolas", 7)
        self._font_xs_bold = QFont("Consolas", 7, QFont.Weight.Bold)
        self._font_hud = QFont("Consolas", 9)
        self._font_hud_bold = QFont("Consolas", 10, QFont.Weight.Bold)

    def _palette_table(self, pal: dict[str, QColor]) -> list[int]:
        """Map detector levels to display colours only after sampling and clipping."""
        if self._eoir_palette not in self._palette_tables:
            stops = ["space", "earth", "body_rim", "wake_mid", "body_hot"]
            rgb = [pal[key].getRgb()[:3] for key in stops]
            channels = [
                np.interp(np.arange(256), [0, 48, 115, 180, 255], channel)
                for channel in zip(*rgb)
            ]
            self._palette_tables[self._eoir_palette] = [
                QColor(int(r), int(g), int(b)).rgb() for r, g, b in zip(*channels)
            ]
        return self._palette_tables[self._eoir_palette]

    def set_eoir_visible(self, visible: bool) -> None:
        """Show or hide the top-right EO/IR thermal seeker picture-in-picture."""
        self.show_eoir_pip = visible
        self.update()

    def set_place_launch_mode(self, enabled: bool) -> None:
        """Toggle click-on-Earth sea-level launch pad placement mode."""
        self.place_launch_mode = enabled
        self.setCursor(
            Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor
        )
        if not enabled:
            self._hover_sea_km = None
        self.update()

    def _is_low_altitude_scenario(self) -> bool:
        tgt = self.engine.cfg.target_intercept_alt_m
        return (tgt is not None and tgt <= 30_000.0) or self.engine.cfg.scenario_preset == "sea_level"

    def set_camera_preset(self, preset: CameraPreset) -> None:
        """Switch camera view mode (auto-scaled for sea-level vs upper-atmo)."""
        self.camera_mode = preset
        low_alt = self._is_low_altitude_scenario()
        if preset == "overview":
            if low_alt:
                self.azim_deg = -52.0
                self.elev_deg = 22.0
                self.cam_dist_km = 240.0
                self.cam_target_km = np.array([-35.0, 0.0, 38.0], dtype=np.float64)
            else:
                self.azim_deg = -54.0
                self.elev_deg = 19.0
                self.cam_dist_km = 520.0
                self.cam_target_km = np.array([-85.0, -5.0, 108.0], dtype=np.float64)
        elif preset == "side":
            if low_alt:
                self.azim_deg = -90.0
                self.elev_deg = 4.0
                self.cam_dist_km = 230.0
                self.cam_target_km = np.array([-40.0, 0.0, 42.0], dtype=np.float64)
            else:
                self.azim_deg = -90.0
                self.elev_deg = 4.0
                self.cam_dist_km = 620.0
                self.cam_target_km = np.array([-110.0, 0.0, 115.0], dtype=np.float64)
        elif preset == "follow_kv":
            self.azim_deg = -45.0
            self.elev_deg = 16.0
            self.cam_dist_km = 80.0 if low_alt else 160.0
        elif preset == "endgame":
            self.azim_deg = -35.0
            self.elev_deg = 18.0
            self.cam_dist_km = 25.0 if low_alt else 45.0
        self.update()

    def _raycast_sea_level(self, mx: float, my: float) -> tuple[float, float] | None:
        """Intersect mouse screen coordinate with the sea-level Earth sphere (h = 0 km)."""
        w = float(self.width())
        h = float(self.height())
        if w < 10.0 or h < 10.0:
            return None
        cam_pos, right, up, forward = self._build_view_basis()
        focal = 0.88 * min(w, h)
        dx = (mx - 0.5 * w) / focal
        dy = (0.52 * h - my) / focal
        ray_dir = forward + dx * right + dy * up
        ray_dir = ray_dir / max(float(np.linalg.norm(ray_dir)), 1e-12)

        r_e_km = R_EARTH * 1e-3
        center = np.array([0.0, 0.0, -r_e_km], dtype=np.float64)
        oc = cam_pos - center
        b = float(np.dot(oc, ray_dir))
        c = float(np.dot(oc, oc)) - r_e_km * r_e_km
        disc = b * b - c
        if disc < 0.0:
            return None
        s = -b - math.sqrt(disc)
        if s <= 0.0:
            return None
        hit = cam_pos + s * ray_dir
        x_km = max(-180.0, min(180.0, float(hit[0])))
        y_km = max(-180.0, min(180.0, float(hit[1])))
        return x_km, y_km

    def tick_animation(self, dt_wall: float) -> None:
        """Advance plume flicker and impact shockwave pulse."""
        self._anim_phase += dt_wall * 18.0
        if self.engine.finished:
            self._impact_pulse = min(1.0, self._impact_pulse + dt_wall * 1.4)
        else:
            self._impact_pulse = 0.0

    def _to_local_km(self, r_eci: FloatArray) -> FloatArray:
        """Convert 3D ECI meters to local-vertical shifted kilometers."""
        out = r_eci * 1e-3
        if out.ndim == 1:
            out = out.copy()
            out[2] -= R_EARTH * 1e-3
        else:
            out = out.copy()
            out[:, 2] -= R_EARTH * 1e-3
        return out

    def _update_tracking_camera(self) -> None:
        snap = self.engine.snapshot
        if self.camera_mode == "follow_kv":
            rm = self._to_local_km(snap.r_m)
            rt = self._to_local_km(snap.r_t)
            self.cam_target_km = 0.72 * rm + 0.28 * rt
            rng_km = snap.true_range_m * 1e-3
            self.cam_dist_km = max(12.0, min(280.0, 1.35 * rng_km + 18.0))
        elif self.camera_mode == "endgame":
            rm = self._to_local_km(snap.r_m)
            rt = self._to_local_km(snap.r_t)
            self.cam_target_km = 0.5 * (rm + rt)
            rng_km = snap.true_range_m * 1e-3
            self.cam_dist_km = max(3.5, min(140.0, 1.8 * rng_km + 3.0))

    def _build_view_basis(self) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        az = math.radians(self.azim_deg)
        el = math.radians(self.elev_deg)
        cos_el = math.cos(el)
        cam_offset = self.cam_dist_km * np.array(
            [cos_el * math.cos(az), cos_el * math.sin(az), math.sin(el)],
            dtype=np.float64,
        )
        cam_pos = self.cam_target_km + cam_offset
        forward = self.cam_target_km - cam_pos
        forward = forward / max(float(np.linalg.norm(forward)), 1e-9)

        world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right = right / r_norm
        up = np.cross(right, forward)
        return cam_pos, right, up, forward

    def _project_points(
        self,
        pts_km: FloatArray,
        cam_pos: FloatArray,
        right: FloatArray,
        up: FloatArray,
        forward: FloatArray,
        w: float,
        h: float,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Vectorized perspective projection of (N, 3) km points to screen (sx, sy, depth)."""
        rel = pts_km - cam_pos
        z = rel @ forward
        x = rel @ right
        y = rel @ up
        focal = 0.88 * min(w, h)
        z_safe = np.maximum(z, 0.5)
        sx = 0.5 * w + focal * (x / z_safe)
        sy = 0.52 * h - focal * (y / z_safe)
        return sx, sy, z

    def _project_single(
        self,
        pt_km: FloatArray,
        cam_pos: FloatArray,
        right: FloatArray,
        up: FloatArray,
        forward: FloatArray,
        w: float,
        h: float,
    ) -> tuple[float, float, float]:
        rel = pt_km - cam_pos
        z = float(np.dot(rel, forward))
        x = float(np.dot(rel, right))
        y = float(np.dot(rel, up))
        focal = 0.88 * min(w, h)
        z_safe = max(z, 0.5)
        return 0.5 * w + focal * (x / z_safe), 0.52 * h - focal * (y / z_safe), z

    def _draw_polyline(
        self,
        painter: QPainter,
        sx: FloatArray,
        sy: FloatArray,
        z: FloatArray,
        pen: QPen,
    ) -> None:
        if len(sx) < 2:
            return
        painter.setPen(pen)
        path = QPainterPath()
        started = False
        for i in range(len(sx)):
            if z[i] <= 0.6:
                started = False
                continue
            if not started:
                path.moveTo(float(sx[i]), float(sy[i]))
                started = True
            else:
                path.lineTo(float(sx[i]), float(sy[i]))
        painter.drawPath(path)

    def _earth_z_km(self, x_km: FloatArray, y_km: FloatArray, alt_km: float) -> FloatArray:
        r_e_km = R_EARTH * 1e-3
        r_shell = r_e_km + alt_km
        rad_sq = np.maximum(r_shell * r_shell - x_km * x_km - y_km * y_km, 1.0)
        return np.sqrt(rad_sq) - r_e_km

    def paintEvent(self, event) -> None:  # noqa: N802
        self._update_tracking_camera()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())

        # Deep space gradient background
        bg = QLinearGradient(0.0, 0.0, 0.0, h)
        bg.setColorAt(0.0, QColor(7, 11, 22))
        bg.setColorAt(0.65, QColor(12, 20, 38))
        bg.setColorAt(1.0, QColor(18, 34, 58))
        painter.fillRect(self.rect(), bg)

        # Starfield
        painter.setPen(Qt.PenStyle.NoPen)
        for i in range(len(self._stars_x)):
            painter.setBrush(QColor(210, 230, 255, int(self._stars_a[i])))
            r = float(self._stars_r[i])
            painter.drawEllipse(QPointF(self._stars_x[i] * w, self._stars_y[i] * h), r, r)

        cam_pos, right, up, forward = self._build_view_basis()

        # 1. Curved Earth surface wireframe + 80 km & 120 km atmospheric shells
        self._draw_earth_and_atmosphere(painter, cam_pos, right, up, forward, w, h)

        # 2. Historical trajectories (strided for locked 60 FPS)
        sl = self.engine.get_strided_slice(max_points=900)
        n = self.engine.n_hist
        snap = self.engine.snapshot

        if n >= 2:
            rt_km = self._to_local_km(self.engine.hist_rt[sl])
            rm_km = self._to_local_km(self.engine.hist_rm[sl])
            phases = self.engine.hist_phase[sl]

            # Asteroid entry trail: solid while intact, dashed after strength exceedance (single-body)
            ax, ay, az = self._project_points(rt_km, cam_pos, right, up, forward, w, h)
            t_hist = self.engine.hist_t[sl]
            if snap.strength_exceeded and math.isfinite(snap.strength_exceeded_time_s):
                post_mask = t_hist >= snap.strength_exceeded_time_s
                if np.any(post_mask):
                    i_br = int(np.where(post_mask)[0][0])
                    if i_br >= 1:
                        self._draw_polyline(painter, ax[:i_br + 1], ay[:i_br + 1], az[:i_br + 1], QPen(QColor(255, 95, 50, 90), 5.0))
                        self._draw_polyline(painter, ax[:i_br + 1], ay[:i_br + 1], az[:i_br + 1], QPen(QColor(255, 115, 70, 235), 2.2))
                    self._draw_polyline(painter, ax[i_br:], ay[i_br:], az[i_br:], QPen(QColor(248, 113, 113, 210), 2.0, Qt.PenStyle.DashLine))
                else:
                    self._draw_polyline(painter, ax, ay, az, QPen(QColor(255, 95, 50, 90), 5.0))
                    self._draw_polyline(painter, ax, ay, az, QPen(QColor(255, 115, 70, 235), 2.2))
            else:
                self._draw_polyline(painter, ax, ay, az, QPen(QColor(255, 95, 50, 90), 5.0))
                self._draw_polyline(painter, ax, ay, az, QPen(QColor(255, 115, 70, 235), 2.2))

            # KV trajectory split into Midcourse (cyan) and Terminal (bright emerald)
            if snap.kv_launched:
                mx, my, mz = self._project_points(rm_km, cam_pos, right, up, forward, w, h)
                mid_mask = phases == 0
                term_mask = phases == 1
                if np.any(mid_mask):
                    idx_end = int(np.where(mid_mask)[0][-1]) + 1
                    self._draw_polyline(painter, mx[:idx_end], my[:idx_end], mz[:idx_end], QPen(QColor(56, 189, 248, 85), 4.5))
                    self._draw_polyline(painter, mx[:idx_end], my[:idx_end], mz[:idx_end], QPen(QColor(56, 189, 248, 240), 2.1))
                if np.any(term_mask):
                    idx_start = max(0, int(np.where(term_mask)[0][0]) - 1)
                    self._draw_polyline(painter, mx[idx_start:], my[idx_start:], mz[idx_start:], QPen(QColor(52, 211, 153, 95), 4.8))
                    self._draw_polyline(painter, mx[idx_start:], my[idx_start:], mz[idx_start:], QPen(QColor(74, 222, 128, 245), 2.3))
            else:
                mx = np.empty(0, dtype=np.float64)
                my = np.empty(0, dtype=np.float64)
                mz = np.empty(0, dtype=np.float64)
                term_mask = np.zeros(len(phases), dtype=bool)

            # Mark launch staging site (Sea-Level Launch Pad or KV Stage)
            lx, ly, lz = self._project_single(rm_km[0], cam_pos, right, up, forward, w, h)
            if lz > 0.6:
                is_sea = self.engine.cfg.kv_launch_alt_m <= 500.0
                painter.setPen(QPen(QColor(56, 189, 248), 1.8))
                painter.setBrush(QColor(14, 165, 233, 90) if is_sea else QColor(15, 23, 42))
                painter.drawRect(QRectF(lx - 5.0, ly - 5.0, 10.0, 10.0))
                if is_sea:
                    painter.drawEllipse(QPointF(lx, ly), 9.0, 9.0)
                painter.setFont(self._font_sm_bold if is_sea else self._font_sm)
                pad_lbl = (
                    f"LAUNCH PAD ({rm_km[0, 0]:+.0f}, {rm_km[0, 1]:+.0f} km | 0 km)"
                    if is_sea
                    else "KV STAGE"
                )
                painter.drawText(QPointF(lx + 11.0, ly + 4.0), pad_lbl)

            # Mark terminal handover point
            if self.engine.handover_time > 0.0 and np.any(term_mask):
                h_idx = int(np.where(term_mask)[0][0])
                if mz[h_idx] > 0.6:
                    hx, hy = float(mx[h_idx]), float(my[h_idx])
                    tri = QPolygonF([
                        QPointF(hx, hy - 6.5),
                        QPointF(hx - 6.0, hy + 5.0),
                        QPointF(hx + 6.0, hy + 5.0),
                    ])
                    painter.setPen(QPen(QColor(255, 255, 255), 1.0))
                    painter.setBrush(QColor(251, 146, 60))
                    painter.drawPolygon(tri)
                    painter.setFont(self._font_sm)
                    painter.setPen(QColor(253, 186, 116))
                    painter.drawText(QPointF(hx + 8.0, hy + 3.0), f"HANDOVER {self.engine.handover_time:.1f}s")

        # 3. Current positions of Asteroid, KV, PIP, and LOS line
        rt_now = self._to_local_km(snap.r_t)
        rm_now = self._to_local_km(snap.r_m)
        tx, ty, tz = self._project_single(rt_now, cam_pos, right, up, forward, w, h)
        kx, ky, kz = self._project_single(rm_now, cam_pos, right, up, forward, w, h)

        # Predicted Intercept Point (PIP) reticle during pre-launch standby & midcourse
        if (snap.is_midcourse or not snap.kv_launched) and not snap.finished:
            pip_km = self._to_local_km(snap.r_pip)
            px, py, pz = self._project_single(pip_km, cam_pos, right, up, forward, w, h)
            if pz > 0.6:
                pen_pip = QPen(QColor(250, 204, 21, 210), 1.4, Qt.PenStyle.DashLine)
                painter.setPen(pen_pip)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(px, py), 9.0, 9.0)
                painter.drawLine(QPointF(px - 13.0, py), QPointF(px + 13.0, py))
                painter.drawLine(QPointF(px, py - 13.0), QPointF(px, py + 13.0))
                painter.setFont(self._font_sm_bold)
                painter.drawText(QPointF(px + 11.0, py - 7.0), "PIP")

        # Line-of-Sight (LOS) laser vector between KV and Asteroid
        if tz > 0.6 and kz > 0.6 and not snap.finished:
            los_col = QColor(250, 204, 21, 145) if snap.kv_launched else QColor(148, 163, 184, 95)
            los_pen = QPen(los_col, 1.25, Qt.PenStyle.DashLine)
            painter.setPen(los_pen)
            painter.drawLine(QPointF(kx, ky), QPointF(tx, ty))
            mid_x, mid_y = 0.5 * (kx + tx), 0.5 * (ky + ty)
            painter.setFont(self._font_sm)
            painter.setPen(QColor(254, 240, 138))
            rng_str = f"{snap.true_range_m * 1e-3:.1f} km" if snap.true_range_m >= 1000.0 else f"{snap.true_range_m:.1f} m"
            painter.drawText(QPointF(mid_x + 6.0, mid_y - 5.0), f"LOS {rng_str}")

        # Draw EKF estimated target position + 1-sigma uncertainty ring separately from truth
        if snap.ekf_enabled and not snap.finished:
            rhat_km = self._to_local_km(snap.r_t_hat)
            ex, ey, ez = self._project_single(rhat_km, cam_pos, right, up, forward, w, h)
            if ez > 0.6:
                focal = 0.88 * min(w, h)
                rad_px = max(6.0, min(42.0, focal * (snap.ekf_sigma_pos_m * 1e-3) / max(ez, 0.5)))
                painter.setPen(QPen(QColor(245, 158, 11, 190), 1.3, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(245, 158, 11, 28))
                painter.drawEllipse(QPointF(ex, ey), rad_px, rad_px)
                painter.setFont(self._font_sm)
                painter.setPen(QColor(251, 191, 36))
                painter.drawText(QPointF(ex + rad_px + 3.0, ey + 4.0), f"EKF ±{snap.ekf_sigma_pos_m:.0f}m")

        # Draw Asteroid with atmospheric energy-deposition fireball glow
        if tz > 0.6:
            self._draw_asteroid_marker(
                painter, tx, ty, snap.energy_dep_watts, snap.alt_t_km, snap.fragmented
            )

        # Draw Asteroid Hunter craft (either ready on pad or airborne with live TVC plume)
        if kz > 0.6:
            if not snap.kv_launched:
                # Pulsing armed standby ring on sea-level launch pad
                pulse_r = 12.0 + 5.0 * math.sin(self._anim_phase * 0.45)
                painter.setPen(QPen(QColor(245, 158, 11, 210), 1.6, Qt.PenStyle.DashLine))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(kx, ky), pulse_r, pulse_r)
                # Preview the selected rail direction before ignition.
                nose_tip = rm_now + snap.seeker_camera.body_nose_axis * 20.0
                ux_s, uy_s, _ = self._project_single(nose_tip, cam_pos, right, up, forward, w, h)
                heading_rad = math.atan2(uy_s - ky, ux_s - kx)
                self._draw_hunter_marker(painter, kx, ky, heading_rad, heading_rad, 0.0, snap.alt_m_km, on_pad=True)
            else:
                v_tip = rm_now + snap.seeker_camera.body_nose_axis * 22.0
                vx_s, vy_s, _ = self._project_single(v_tip, cam_pos, right, up, forward, w, h)
                heading_rad = math.atan2(vy_s - ky, vx_s - kx)

                a_dir_rad = heading_rad
                if snap.a_act_g > 0.05:
                    a_norm = float(np.linalg.norm(snap.a_act_vec))
                    a_tip = rm_now + (snap.a_act_vec / max(a_norm, 1e-6)) * (12.0 + 1.8 * snap.a_act_g)
                    ax_s, ay_s, _ = self._project_single(a_tip, cam_pos, right, up, forward, w, h)
                    a_dir_rad = math.atan2(ay_s - ky, ax_s - kx)
                    painter.setPen(QPen(QColor(74, 222, 128, 220), 2.0))
                    painter.drawLine(QPointF(kx, ky), QPointF(ax_s, ay_s))

                self._draw_hunter_marker(painter, kx, ky, heading_rad, a_dir_rad, snap.a_act_g, snap.alt_m_km, on_pad=False)

        # Draw terminal event ONLY for actual physical contact, ground impact, or rendezvous
        if snap.finished and tz > 0.6:
            self._draw_terminal_event(painter, tx, ty, snap.outcome)

        # Hover preview cursor on sea-level Earth when placing launch pad
        if self.place_launch_mode and self._hover_sea_km is not None:
            hx_km, hy_km = self._hover_sea_km
            hz_km = float(self._earth_z_km(np.array([hx_km]), np.array([hy_km]), 0.0)[0])
            hsx, hsy, hsz = self._project_single(
                np.array([hx_km, hy_km, hz_km], dtype=np.float64),
                cam_pos, right, up, forward, w, h,
            )
            if hsz > 0.6:
                painter.setPen(QPen(QColor(52, 211, 153, 230), 1.8, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(52, 211, 153, 45))
                painter.drawEllipse(QPointF(hsx, hsy), 11.0, 11.0)
                painter.drawLine(QPointF(hsx - 15.0, hsy), QPointF(hsx + 15.0, hsy))
                painter.drawLine(QPointF(hsx, hsy - 15.0), QPointF(hsx, hsy + 15.0))
                painter.setFont(self._font_sm_bold)
                painter.setPen(QColor(110, 231, 183))
                painter.drawText(
                    QPointF(hsx + 13.0, hsy - 6.0),
                    f"CLICK TO LAUNCH ({hx_km:+.1f}, {hy_km:+.1f} km | Sea Level)",
                )

        # 4. Crisp HUD Overlay on Viewport corners + Top-Right EO/IR Thermal Seeker PiP
        self._draw_hud_overlay(painter, w, h)
        if self.show_eoir_pip:
            self._draw_eoir_seeker_pip(painter, w, h)
        painter.end()

    def _draw_earth_and_atmosphere(
        self,
        painter: QPainter,
        cam_pos: FloatArray,
        right: FloatArray,
        up: FloatArray,
        forward: FloatArray,
        w: float,
        h: float,
    ) -> None:
        # Earth surface grid (altitude = 0 km)
        surf_pen = QPen(QColor(30, 64, 110, 120), 1.0)
        xs = self._earth_grid_x
        ys = self._earth_grid_y

        for y_val in ys[::2]:
            y_arr = np.full_like(xs, y_val)
            z_arr = self._earth_z_km(xs, y_arr, 0.0)
            pts = np.column_stack([xs, y_arr, z_arr])
            sx, sy, z = self._project_points(pts, cam_pos, right, up, forward, w, h)
            self._draw_polyline(painter, sx, sy, z, surf_pen)

        for x_val in xs[::3]:
            x_arr = np.full_like(ys, x_val)
            z_arr = self._earth_z_km(x_arr, ys, 0.0)
            pts = np.column_stack([x_arr, ys, z_arr])
            sx, sy, z = self._project_points(pts, cam_pos, right, up, forward, w, h)
            self._draw_polyline(painter, sx, sy, z, surf_pen)

        # Target Intercept Altitude Corridor along Y = 0
        # 10-15 km in Sea-Level Low-Alt mode; 80-120 km in Upper-Atmosphere mode
        low_alt = self._is_low_altitude_scenario()
        h_lo, h_hi = (10.0, 15.0) if low_alt else (80.0, 120.0)
        corridor_xs = np.linspace(-220.0, 160.0, 28, dtype=np.float64) if low_alt else xs
        y0 = np.zeros_like(corridor_xs)
        z_lo = self._earth_z_km(corridor_xs, y0, h_lo)
        z_hi = self._earth_z_km(corridor_xs, y0, h_hi)
        pts_lo = np.column_stack([corridor_xs, y0, z_lo])
        pts_hi = np.column_stack([corridor_xs, y0, z_hi])

        sx_lo, sy_lo, d_lo = self._project_points(pts_lo, cam_pos, right, up, forward, w, h)
        sx_hi, sy_hi, d_hi = self._project_points(pts_hi, cam_pos, right, up, forward, w, h)

        # Fill translucent atmospheric intercept corridor
        if np.all(d_lo > 0.6) and np.all(d_hi > 0.6):
            poly = QPolygonF()
            for i in range(len(sx_lo)):
                poly.append(QPointF(float(sx_lo[i]), float(sy_lo[i])))
            for i in range(len(sx_hi) - 1, -1, -1):
                poly.append(QPointF(float(sx_hi[i]), float(sy_hi[i])))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(250, 204, 21, 34) if low_alt else QColor(56, 189, 248, 26))
            painter.drawPolygon(poly)

        col_lo = QColor(250, 204, 21, 155) if low_alt else QColor(56, 189, 248, 120)
        col_hi = QColor(253, 224, 71, 165) if low_alt else QColor(125, 211, 252, 130)
        self._draw_polyline(painter, sx_lo, sy_lo, d_lo, QPen(col_lo, 1.3, Qt.PenStyle.DotLine))
        self._draw_polyline(painter, sx_hi, sy_hi, d_hi, QPen(col_hi, 1.3, Qt.PenStyle.DotLine))

        if d_hi[-1] > 0.6:
            painter.setFont(self._font_sm)
            painter.setPen(col_hi)
            painter.drawText(QPointF(float(sx_hi[-1]) + 4.0, float(sy_hi[-1])), f"{h_hi:.0f} km")
        if d_lo[-1] > 0.6:
            painter.setFont(self._font_sm)
            painter.setPen(col_lo)
            painter.drawText(QPointF(float(sx_lo[-1]) + 4.0, float(sy_lo[-1])), f"{h_lo:.0f} km")

    def _draw_asteroid_marker(
        self,
        painter: QPainter,
        x: float,
        y: float,
        energy_dep_watts: float,
        alt_km: float,
        fragmented: bool = False,
    ) -> None:
        # Glow intensity tied directly to atmospheric energy deposition rate P_atm [W]
        # 1 MW -> dim glow; 100 GW+ -> bright bolide fireball
        log_p = math.log10(max(energy_dep_watts, 1.0))
        heat = min(1.0, max(0.18, (log_p - 5.0) / 7.5))
        glow_r = 10.0 + 22.0 * heat + 2.0 * math.sin(self._anim_phase)
        grad = QRadialGradient(QPointF(x, y), glow_r)
        grad.setColorAt(0.0, QColor(255, 245, 200, int(235 * heat)))
        grad.setColorAt(0.4, QColor(255, 110, 40, int(195 * heat)))
        grad.setColorAt(1.0, QColor(255, 60, 20, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(grad))
        painter.drawEllipse(QPointF(x, y), glow_r, glow_r)

        painter.setPen(QPen(QColor(255, 220, 180), 1.2))
        painter.setBrush(QColor(220, 90, 45) if fragmented else QColor(180, 75, 45))
        painter.drawEllipse(QPointF(x, y), 5.5, 5.5)

        painter.setFont(self._font_sm_bold)
        painter.setPen(QColor(255, 180, 140))
        load_tag = " [LOAD>σ]" if fragmented else ""
        painter.drawText(QPointF(x + 10.0, y - 8.0), f"ASTEROID ({alt_km:.1f} km){load_tag}")

    def _draw_hunter_marker(
        self,
        painter: QPainter,
        x: float,
        y: float,
        heading_rad: float,
        accel_rad: float,
        a_act_g: float,
        alt_km: float,
        on_pad: bool = False,
    ) -> None:
        # Live TVC exhaust plume opposite acceleration direction
        if a_act_g > 0.08:
            plume_dir = accel_rad + math.pi
            flicker = 0.85 + 0.30 * math.sin(self._anim_phase * 1.7)
            plume_len = (10.0 + 1.8 * min(a_act_g, 18.0)) * flicker
            px = x + math.cos(plume_dir) * plume_len
            py = y + math.sin(plume_dir) * plume_len
            perp_x = -math.sin(plume_dir) * 4.5
            perp_y = math.cos(plume_dir) * 4.5

            flame = QPolygonF([
                QPointF(x + perp_x, y + perp_y),
                QPointF(px, py),
                QPointF(x - perp_x, y - perp_y),
            ])
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(56, 189, 248, 175))
            painter.drawPolygon(flame)

            inner = QPolygonF([
                QPointF(x + 0.5 * perp_x, y + 0.5 * perp_y),
                QPointF(x + 0.65 * (px - x), y + 0.65 * (py - y)),
                QPointF(x - 0.5 * perp_x, y - 0.5 * perp_y),
            ])
            painter.setBrush(QColor(240, 249, 255, 235))
            painter.drawPolygon(inner)

        # Oriented Asteroid Hunter craft silhouette
        cos_h = math.cos(heading_rad)
        sin_h = math.sin(heading_rad)
        nose = QPointF(x + 10.0 * cos_h, y + 10.0 * sin_h)
        left_fin = QPointF(x - 7.0 * cos_h - 5.0 * sin_h, y - 7.0 * sin_h + 5.0 * cos_h)
        tail = QPointF(x - 4.0 * cos_h, y - 4.0 * sin_h)
        right_fin = QPointF(x - 7.0 * cos_h + 5.0 * sin_h, y - 7.0 * sin_h - 5.0 * cos_h)
        body = QPolygonF([nose, left_fin, tail, right_fin])

        painter.setPen(QPen(QColor(224, 242, 254), 1.3))
        painter.setBrush(QColor(14, 165, 233))
        painter.drawPolygon(body)

        painter.setFont(self._font_sm_bold)
        if on_pad:
            painter.setPen(QColor(251, 191, 36))
            cfg = self.engine.cfg
            angle = f" | {cfg.kv_launch_angle_deg}°" if cfg.kv_launch_from_rest else ""
            painter.drawText(QPointF(x + 12.0, y + 15.0), f"KV ARMED ON PAD ({alt_km:.1f} km{angle})")
        else:
            painter.setPen(QColor(125, 211, 252))
            painter.drawText(QPointF(x + 11.0, y + 14.0), f"KV ({alt_km:.1f} km | {a_act_g:.1f}g)")

    def _draw_terminal_event(
        self, painter: QPainter, x: float, y: float, outcome: str | None
    ) -> None:
        # Never draw an explosion for TIME_LIMIT or MISSED_FLYBY!
        if outcome not in (
            "PHYSICAL_CONTACT",
            "ASTEROID_GROUND_IMPACT",
            "MISSED_GROUND_IMPACT",
            "RENDEZVOUS_ACHIEVED",
        ):
            return
        p = self._impact_pulse
        r_ring = 10.0 + 48.0 * p
        alpha = max(35, int(240 * (1.0 - 0.65 * p)))
        if outcome == "RENDEZVOUS_ACHIEVED":
            painter.setPen(QPen(QColor(74, 222, 128, alpha), 2.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(QPointF(x, y), r_ring, r_ring)
            painter.drawEllipse(QPointF(x, y), r_ring * 0.55, r_ring * 0.55)
        elif outcome in ("ASTEROID_GROUND_IMPACT", "MISSED_GROUND_IMPACT"):
            grad = QRadialGradient(QPointF(x, y), r_ring)
            grad.setColorAt(0.0, QColor(255, 200, 200, alpha))
            grad.setColorAt(0.4, QColor(239, 68, 68, int(alpha * 0.9)))
            grad.setColorAt(1.0, QColor(127, 29, 29, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(grad))
            painter.drawEllipse(QPointF(x, y), r_ring, r_ring)
        else:
            # PHYSICAL_CONTACT kinetic hit flash
            grad = QRadialGradient(QPointF(x, y), r_ring)
            grad.setColorAt(0.0, QColor(255, 255, 240, alpha))
            grad.setColorAt(0.35, QColor(250, 204, 21, int(alpha * 0.85)))
            grad.setColorAt(0.75, QColor(249, 115, 22, int(alpha * 0.45)))
            grad.setColorAt(1.0, QColor(239, 68, 68, 0))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(grad))
            painter.drawEllipse(QPointF(x, y), r_ring, r_ring)

    def _draw_hud_overlay(self, painter: QPainter, w: float, h: float) -> None:
        snap = self.engine.snapshot
        phase_colors = {
            "READY": QColor(148, 163, 184),
            "ASTEROID INBOUND (KV ON PAD)": QColor(251, 191, 36),
            "MIDCOURSE (PREDICT+LAMBERT)": QColor(56, 189, 248),
            "TERMINAL HOMING": QColor(74, 222, 128),
            "ENDGAME (FINE RK4)": QColor(250, 204, 21),
            "MISSED — ASTEROID CONTINUING": QColor(251, 146, 60),
            "SOFT-CAPTURE RENDEZVOUS": QColor(192, 132, 252),
            "PHYSICAL CONTACT (POST-IMPACT UNMODELED)": QColor(52, 211, 153),
            "CLOSEST APPROACH": QColor(56, 189, 248),
            "MISSED -> GROUND IMPACT": QColor(248, 113, 113),
            "MISSED (FLYBY)": QColor(251, 146, 60),
            "ASTEROID IMPACTED GROUND": QColor(248, 113, 113),
            "KV IMPACTED GROUND": QColor(248, 113, 113),
            "RENDEZVOUS ACHIEVED": QColor(192, 132, 252),
            "TIME LIMIT": QColor(148, 163, 184),
        }
        p_col = phase_colors.get(snap.phase_label, QColor(226, 232, 240))

        t_go_str = f"{snap.t_go:6.3f} s" if math.isfinite(snap.t_go) else "   ---  "
        atmo_tag = self.engine.cfg.physics.atmosphere_model.upper()
        line1 = f"● {snap.phase_label}"
        line2 = f"T+ {snap.t:7.3f} s   T_GO: {t_go_str}"
        line3 = f"RK4 dt: {snap.dt:.4f} s  LAW: {snap.law.upper()}  ATMO: {atmo_tag}"
        if snap.finished:
            lbl = "r_f" if self.engine.is_rendezvous else "MIN SEP"
            line4 = f"{lbl}: {snap.miss_distance_m:.3f} m  @ {snap.intercept_alt_km:.2f} km"
        else:
            line4 = f"RNG: {snap.true_range_m * 1e-3:6.2f} km  V_CL: {snap.closing_speed_mps:7.1f} m/s"

        painter.setFont(self._font_hud_bold)
        w1 = painter.fontMetrics().horizontalAdvance(line1)
        painter.setFont(self._font_hud)
        fm = painter.fontMetrics()
        max_w = max(w1, fm.horizontalAdvance(line2), fm.horizontalAdvance(line3), fm.horizontalAdvance(line4))
        badge_w = min(max(350.0, float(max_w) + 24.0), max(350.0, w - 24.0))

        badge_rect = QRectF(12.0, 12.0, badge_w, 86.0)
        painter.setPen(QPen(QColor(51, 65, 85, 200), 1.0))
        painter.setBrush(QColor(11, 17, 30, 195))
        painter.drawRoundedRect(badge_rect, 6.0, 6.0)

        painter.setFont(self._font_hud_bold)
        painter.setPen(p_col)
        painter.drawText(QPointF(22.0, 31.0), line1)

        painter.setFont(self._font_hud)
        painter.setPen(QColor(203, 213, 225))
        painter.drawText(QPointF(22.0, 50.0), line2)
        painter.drawText(QPointF(22.0, 67.0), line3)
        if snap.finished:
            painter.setPen(p_col)
        painter.drawText(QPointF(22.0, 84.0), line4)

        painter.setFont(self._font_sm)
        painter.setPen(QColor(110, 231, 183) if self.place_launch_mode else QColor(148, 163, 184, 190))
        hint = (
            "CLICK ON EARTH GRID TO PLACE SEA-LEVEL LAUNCH PAD (Esc/Button to exit)"
            if self.place_launch_mode
            else "Drag: Orbit | Right-Drag: Pan | Scroll: Zoom | Shift+Click: Launch Pad | Icons not to scale"
        )
        painter.drawText(QPointF(12.0, h - 10.0), hint)

    # ------------------------------------------------------------------
    # Top-Right EO/IR Thermal Seeker Picture-in-Picture (60 FPS)
    # ------------------------------------------------------------------
    def _eoir_colors(self) -> dict[str, QColor]:
        """Return thermal color stops for the active EO/IR palette."""
        if self._eoir_palette == "WHOT":
            return {
                "space": QColor(6, 8, 12),
                "limb": QColor(30, 38, 46),
                "earth": QColor(42, 48, 56),
                "wake_mid": QColor(180, 190, 200, 175),
                "wake_far": QColor(90, 100, 112, 0),
                "body_rim": QColor(200, 210, 220),
                "body_hot": QColor(255, 255, 255),
                "bloom": QColor(220, 230, 240, 130),
                "hud": QColor(226, 232, 240),
                "reticle": QColor(148, 163, 184, 150),
            }
        if self._eoir_palette == "NVG":
            return {
                "space": QColor(2, 12, 5),
                "limb": QColor(14, 52, 24),
                "earth": QColor(18, 62, 28),
                "wake_mid": QColor(74, 222, 128, 185),
                "wake_far": QColor(22, 101, 52, 0),
                "body_rim": QColor(134, 239, 172),
                "body_hot": QColor(236, 253, 245),
                "bloom": QColor(74, 222, 128, 145),
                "hud": QColor(134, 239, 172),
                "reticle": QColor(74, 222, 128, 165),
            }
        # Default: Classic FLIR IRONBOW thermal palette
        return {
            "space": QColor(7, 4, 20),
            "limb": QColor(48, 16, 74),
            "earth": QColor(34, 14, 58),
            "wake_mid": QColor(249, 115, 22, 195),
            "wake_far": QColor(147, 51, 234, 0),
            "body_rim": QColor(239, 68, 68),
            "body_hot": QColor(255, 253, 235),
            "bloom": QColor(251, 146, 60, 160),
            "hud": QColor(253, 224, 71),
            "reticle": QColor(56, 189, 248, 150),
        }

    def _draw_eoir_seeker_pip(self, painter: QPainter, w: float, h: float) -> None:
        """Render the engine-driven 3D boresight EO/IR seeker view (rectangular FPA, layered).

        Strictly separates:
          1. Flight phase (PRE_LAUNCH / MIDCOURSE / TERMINAL / RENDEZVOUS)
          2. General track observation source & age (radar / lidar)
          3. Independent passive IR status & age (never reset by lidar-only packets!)
          4. Rectangular detector aperture preserving ``detector_width_px / detector_height_px``
          5. Sensor signal layer (driven by SNR & PSF) vs. diagnostic model layer vs. mission outcome
        """
        if w < 420.0 or h < 220.0:
            self._eoir_rect = QRectF()
            self._eoir_aperture_rect = QRectF()
            return

        snap = self.engine.snapshot
        cam = snap.seeker_camera
        pal = self._eoir_colors()

        header_h = 17.0
        sub_h = 14.0
        gimbal_h = 25.0
        craft_h = 18.0
        footer_h = 17.0

        # Preserve exact detector aspect ratio inside the sensor aperture!
        det_w = max(cam.detector_width_px, 8)
        det_h = max(cam.detector_height_px, 8)
        aspect_wh = det_w / det_h

        pip_w = min(296.0, max(210.0, w * 0.32))
        sw_target = pip_w - 4.0
        sh_target = round(sw_target / aspect_wh)
        strip_h = header_h + 2.0 * sub_h + gimbal_h + craft_h + footer_h
        max_sh = max(64.0, h - strip_h - 32.0)
        if sh_target > max_sh:
            sh_target = max_sh
            sw_target = round(sh_target * aspect_wh)
            pip_w = sw_target + 4.0

        pip_h = strip_h + sh_target + 2.0
        pip_x = w - pip_w - 12.0
        pip_y = 12.0
        pip_rect = QRectF(pip_x, pip_y, pip_w, pip_h)
        self._eoir_rect = pip_rect

        # --- 1. Single-Source-of-Truth Track Badge (Audit-4 §2.1) ---
        src_labels = {
            "none": "Ölçüm yok",
            "ideal_truth": "İdeal Durum",
            "ground_radar": "Yer Radarı",
            "optical_lidar_seeker": "Optik/Lidar",
            "passive_ir_seeker": "Pasif IR",
            "radar_ir": "Radar + Pasif IR",
            "isotropic_radar": "İzotropik Radar",
            "range_dep_seeker": "Arayıcı",
        }
        phase_short = {
            "PRE_LAUNCH": "RAMPA",
            "MIDCOURSE": "ARA FAZ",
            "TERMINAL": "SON FAZ",
            "RENDEZVOUS": "BULUŞMA",
            "MISSED_CONTINUING": "KAÇIRDI",
        }.get(snap.flight_phase, snap.flight_phase)

        track_badge, is_confirmed_ir = evaluate_panel_badge(
            ekf_enabled=snap.ekf_enabled,
            track_state=snap.track_state,
            last_obs_source=snap.last_obs_source,
            ir_track_active=snap.ir_track_active,
        )
        badge_colors = {
            "IDEAL/TANILAMA": QColor(56, 189, 248),
            "ÖLÇÜM YOK": QColor(251, 146, 60),
            "ADAY İZ": QColor(251, 191, 36),
            "YALNIZ TAHMİN": QColor(251, 191, 36),
            "İZ KAYBI": QColor(248, 113, 113),
            "OPTİK/IR İZ": QColor(74, 222, 128),
            "LİDAR + IR": QColor(74, 222, 128),
            "RADAR + IR": QColor(74, 222, 128),
            "OPTİK/LİDAR İZ": QColor(52, 211, 153),
            "RADAR İZ": QColor(56, 189, 248),
            "DOĞRULANMIŞ İZ": QColor(74, 222, 128),
        }
        mode_col = badge_colors.get(track_badge, QColor(148, 163, 184))

        def _fmt_age(age_s: float) -> str:
            if not math.isfinite(age_s):
                return "---"
            ms = int(round(max(0.0, age_s) * 1000.0))
            return f"{ms}ms" if ms < 2000 else f"{age_s:.2f}s"

        # Line 2: General track source & age
        if not snap.ekf_enabled:
            obs_line = f"{phase_short} · İdeal Model (Sensör Yok)"
            ir_line = "IR: Tanılama katmanı (gerçek ölçüm değil)"
            ir_line_col = QColor(125, 211, 252)
        elif snap.valid_obs_count == 0:
            obs_line = f"{phase_short} · Ölçüm yok (Tahmin {snap.coast_duration_s:.1f}s)"
            ir_line = "IR: Gözlem yok"
            ir_line_col = QColor(251, 146, 60)
        else:
            src_tr = src_labels.get(snap.last_obs_source, snap.last_obs_source)
            obs_line = f"{phase_short} · {src_tr} · son paket {_fmt_age(snap.last_obs_age_s)}"
            if snap.ir_track_active:
                ir_line = f"IR: AKTİF · son IR {_fmt_age(snap.last_ir_age_s)} önce"
                ir_line_col = QColor(74, 222, 128)
            elif snap.passive_ir_obs_count > 0:
                ir_st_tr = "görüş dışı" if snap.ir_track_state == "IR_OUT_OF_FOV" else "eski/yok"
                ir_line = f"IR: {ir_st_tr} · son IR {_fmt_age(snap.last_ir_age_s)} önce"
                ir_line_col = QColor(251, 191, 36)
            else:
                ir_line = "IR: Gözlem yok (henüz IR paketi yok)"
                ir_line_col = QColor(148, 163, 184)

        # --- 2. Engine Camera Orthonormal Basis & Exact Aperture Geometry ---
        s_right = cam.cam_right if cam.cam_right is not None else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        s_up = cam.cam_up if cam.cam_up is not None else np.array([0.0, 1.0, 0.0], dtype=np.float64)

        fov_deg = cam.fov_deg
        fov_rad = math.radians(max(fov_deg, 0.1))
        fov_hdr = "KAPALI" if cam.visibility == "OFF" else f"{cam.fov_tag} {fov_deg:.2f}°×{cam.fov_v_deg:.2f}°"

        # --- 3. Draw Outer Frame, Header, Two Sub-Strips, and Footer ---
        painter.save()
        border_col = mode_col if is_confirmed_ir else QColor(51, 65, 85, 220)
        painter.setPen(QPen(border_col, 1.5))
        painter.setBrush(QColor(8, 12, 22, 240))
        painter.drawRoundedRect(pip_rect, 6.0, 6.0)

        scr = QRectF(
            pip_x + 2.0,
            pip_y + header_h + 2.0 * sub_h,
            sw_target,
            sh_target,
        )
        self._eoir_aperture_rect = scr
        cx = scr.center().x()
        cy = scr.center().y()
        sw = scr.width()
        sh = scr.height()
        focal_ir = (0.5 * sw) / math.tan(0.5 * fov_rad)

        # Row 1: Header (Palette | Single-source Track Badge | H×V FOV)
        hdr_rect = QRectF(pip_x + 6.0, pip_y + 1.0, pip_w - 12.0, header_h - 1.0)
        def strip_text(rect: QRectF, text: str, align=Qt.AlignmentFlag.AlignLeft) -> None:
            label = painter.fontMetrics().elidedText(text, Qt.TextElideMode.ElideMiddle, int(rect.width()))
            painter.drawText(rect, align | Qt.AlignmentFlag.AlignVCenter, label)

        painter.setFont(self._font_xs_bold)
        badge = f"● {track_badge}"
        badge_w = min(hdr_rect.width() * 0.54, painter.fontMetrics().horizontalAdvance(badge) + 6.0)
        painter.setPen(mode_col)
        strip_text(QRectF(hdr_rect.left(), hdr_rect.top(), badge_w, hdr_rect.height()), badge)
        painter.setFont(self._font_xs)
        painter.setPen(pal["hud"])
        right = hdr_rect.adjusted(badge_w, 0, 0, 0)
        title = f"{self.engine.cfg.seeker.ir_band} [{self._eoir_palette}]  {fov_hdr}"
        if painter.fontMetrics().horizontalAdvance(title) > right.width():
            title = f"{self.engine.cfg.seeker.ir_band}  {fov_hdr}"
        strip_text(right, title, Qt.AlignmentFlag.AlignRight)

        # Row 2: General track source & age
        sub1 = QRectF(pip_x + 2.0, pip_y + header_h, pip_w - 4.0, sub_h)
        painter.fillRect(sub1, QColor(15, 23, 42, 235))
        painter.setFont(self._font_xs)
        painter.setPen(QColor(226, 232, 240))
        strip_text(sub1.adjusted(5.0, 0.0, -5.0, 0.0), obs_line)

        # Row 3: Independent passive IR status & age
        sub2 = QRectF(pip_x + 2.0, pip_y + header_h + sub_h, pip_w - 4.0, sub_h)
        painter.fillRect(sub2, QColor(11, 18, 34, 235))
        painter.setPen(ir_line_col)
        strip_text(sub2.adjusted(5.0, 0.0, -5.0, 0.0), ir_line)

        # --- 4. Render Clipped Rectangular Sensor Aperture ---
        painter.save()
        painter.setClipRect(scr)

        if cam.visibility == "OFF":
            painter.fillRect(scr, QColor(7, 10, 18))
            painter.setFont(self._font_sm_bold)
            painter.setPen(QColor(148, 163, 184))
            off_msg = "KAMERA RAMPADA KAPALI" if cam.camera_mode == "STBY_SHROUDED" else "KAMERA KAPALI"
            painter.drawText(scr, Qt.AlignmentFlag.AlignCenter, off_msg)
        else:
            # 4a. Sample at detector resolution before scaling to display pixels.
            pixels = detector_frame(cam, snap.r_m, snap.r_t, self.engine.cfg.physics.r_earth)
            image = QImage(pixels.data, det_w, det_h, pixels.strides[0], QImage.Format.Format_Indexed8)
            image.setColorTable(self._palette_table(pal))
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
            painter.drawImage(scr, image)

            # 4b. Diagnostic EKF estimate circle (using exact engine est_ndc_x/y)
            sig_px = 5.0
            if snap.ekf_enabled and cam.est_in_front and math.isfinite(cam.est_ndc_x) and math.isfinite(cam.est_ndc_y):
                ex_ir = cx + cam.est_ndc_x * (0.5 * sw)
                ey_ir = cy - cam.est_ndc_y * (0.5 * sh)
                if scr.adjusted(-15.0, -15.0, 15.0, 15.0).contains(QPointF(ex_ir, ey_ir)):
                    rng_hat = max(float(np.linalg.norm(snap.r_t_hat - snap.r_m)), 1.0)
                    sig_rad = math.atan2(snap.ekf_sigma_pos_m, rng_hat)
                    sig_px = max(5.0, min(sh * 0.35, sig_rad * focal_ir))
                    painter.setPen(QPen(QColor(56, 189, 248, 165), 1.0, Qt.PenStyle.DashLine))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawEllipse(QPointF(ex_ir, ey_ir), sig_px, sig_px)

            if cam.signal is not None and cam.signal.background_saturated:
                painter.fillRect(scr.adjusted(0, sh / 2 - 10, 0, -sh / 2 + 10), QColor(15, 23, 42))
                painter.setPen(QColor(251, 191, 36))
                painter.drawText(scr, Qt.AlignmentFlag.AlignCenter, "IR BACKGROUND SATURATED")
            elif cam.visibility == "EARTH_OCCLUDED":
                painter.setFont(self._font_xs_bold)
                painter.setPen(QColor(248, 113, 113))
                painter.drawText(scr, Qt.AlignmentFlag.AlignCenter, "DÜNYA ÖRTÜLMESİ")
            elif cam.visibility == "IN_FOV":
                # No truth-centred tracking cue. A clipped target lacks a full centroid.
                if (
                    is_confirmed_ir and cam.ir_detected and cam.disk_contained
                    and cam.est_in_front and abs(cam.est_ndc_x) <= 1 and abs(cam.est_ndc_y) <= 1
                ):
                    gate_x = cx + cam.est_ndc_x * 0.5 * sw
                    gate_y = cy - cam.est_ndc_y * 0.5 * sh
                    gate_r = max(10.0, min(sh * 0.42, sig_px + 5.0))
                    corner = min(9.0, gate_r * 0.42)
                    painter.setPen(QPen(mode_col, 1.5))
                    for sx in (-1, 1):
                        for sy in (-1, 1):
                            gx, gy = gate_x + sx * gate_r, gate_y + sy * gate_r
                            painter.drawLine(QPointF(gx, gy), QPointF(gx - sx * corner, gy))
                            painter.drawLine(QPointF(gx, gy), QPointF(gx, gy - sy * corner))

                # Scale, detection & single-body warning annotations (diagnostic overlay layer)
                if cam.fills_aperture:
                    scale_tag = "TAM ALAN"
                elif cam.resolved_body:
                    scale_tag = f"ÇÖZÜNMÜŞ ({cam.detector_diam_px:.1f}px)"
                elif not cam.ir_detected and snap.ekf_enabled:
                    scale_tag = f"GÜRÜLTÜ ALTI ({cam.rel_brightness_db:.0f}dB)"
                else:
                    scale_tag = f"NOKTASAL ({cam.detector_diam_px:.2f}px · PSF {cam.psf_sigma_det_px:.1f}px)"
                if cam.signal is not None and cam.signal.peak_saturated:
                    scale_tag += " · DOYUM"
                painter.setFont(self._font_xs)
                if cam.fills_aperture:
                    painter.fillRect(QRectF(scr.left(), scr.top(), sw, 25.0), QColor(7, 10, 18, 200))
                painter.setPen(QColor(203, 213, 225))
                strip_text(QRectF(scr.left() + 5, scr.top(), sw - 10, 13), scale_tag)
                if snap.strength_exceeded:
                    painter.setPen(QColor(248, 113, 113))
                    painter.drawText(QPointF(scr.left() + 5.0, scr.top() + 22.0), "YÜK > σ_max (TEK CİSİM)")
            else:
                # OUT_OF_FOV: edge cue arrow toward onboard estimate (or truth in ideal mode)
                cue_vec = (snap.r_t_hat - snap.r_m) if snap.ekf_enabled else (snap.r_t - snap.r_m)
                cue_n = max(float(np.linalg.norm(cue_vec)), 1e-6)
                cue_u = cue_vec / cue_n
                dx_c = float(np.dot(cue_u, s_right))
                dy_c = -float(np.dot(cue_u, s_up))
                ang_c = math.atan2(dy_c, dx_c)
                ex = cx + math.cos(ang_c) * (sw * 0.40)
                ey = cy + math.sin(ang_c) * (sh * 0.36)
                painter.setPen(QPen(mode_col, 1.4))
                painter.setBrush(mode_col)
                tip = QPointF(ex + math.cos(ang_c) * 6.0, ey + math.sin(ang_c) * 6.0)
                p1 = QPointF(ex + math.cos(ang_c + 2.4) * 5.0, ey + math.sin(ang_c + 2.4) * 5.0)
                p2 = QPointF(ex + math.cos(ang_c - 2.4) * 5.0, ey + math.sin(ang_c - 2.4) * 5.0)
                painter.drawPolygon(QPolygonF([tip, p1, p2]))
                painter.setFont(self._font_xs)
                painter.setPen(QColor(251, 191, 36))
                painter.drawText(QPointF(scr.left() + 5.0, scr.top() + 11.0), "GÖRÜŞ DIŞI (OUT OF FOV)")

            # 4e. Center Boresight Crosshairs
            painter.setPen(QPen(pal["reticle"], 1.0))
            gap = 7.0
            arm = 16.0
            painter.drawLine(QPointF(cx - arm, cy), QPointF(cx - gap, cy))
            painter.drawLine(QPointF(cx + gap, cy), QPointF(cx + arm, cy))
            painter.drawLine(QPointF(cx, cy - arm), QPointF(cx, cy - gap))
            painter.drawLine(QPointF(cx, cy + gap), QPointF(cx, cy + arm))
            painter.drawPoint(QPointF(cx, cy))

        # 4f. Separate Mission Outcome Ribbon (never mutates sensor/track state!)
        if snap.finished and snap.outcome is not None:
            ribbon = QRectF(scr.left() + 4.0, scr.bottom() - 15.0, sw - 8.0, 13.0)
            painter.fillRect(ribbon, QColor(11, 17, 30, 215))
            out_col = QColor(52, 211, 153) if snap.outcome in ("PHYSICAL_CONTACT", "RENDEZVOUS_ACHIEVED") else QColor(248, 113, 113)
            painter.setFont(self._font_xs_bold)
            painter.setPen(out_col)
            painter.drawText(ribbon, Qt.AlignmentFlag.AlignCenter, f"GÖREV: {snap.outcome}")

        painter.restore()  # End aperture clip

        # Encoder readouts remain available even with no valid IR observation.
        seeker = self.engine.cfg.seeker
        gauges = (
            ("PITCH", cam.gimbal_pitch_deg, seeker.gimbal_pitch_limit_deg, cam.gimbal_pitch_limited, "#38bdf8"),
            ("YAW", cam.gimbal_yaw_deg, seeker.gimbal_yaw_limit_deg, cam.gimbal_yaw_limited, "#34d399"),
        )
        painter.setFont(self._font_xs_bold)
        painter.fillRect(QRectF(scr.left(), scr.bottom(), sw, gimbal_h), QColor(15, 23, 42))
        for i, (name, angle, limit, at_stop, color) in enumerate(gauges):
            cell = QRectF(scr.left() + i * sw / 2, scr.bottom(), sw / 2, gimbal_h)
            ink = QColor("#fbbf24" if at_stop else color)
            painter.setPen(ink)
            label = f"{name} {angle:+.1f}°"
            if painter.fontMetrics().horizontalAdvance(label) > cell.width() - 4:
                label = f"{name[0]} {angle:+.1f}°"
            strip_text(cell.adjusted(0, 0, 0, -8), label, Qt.AlignmentFlag.AlignHCenter)
            # The white tick marks zero, with negative travel on the left.
            x0, y0 = cell.center().x(), cell.bottom() - 6
            half = max(1.0, cell.width() / 2 - 8)
            tip = x0 + half * angle / max(limit, 1e-9)
            painter.fillRect(QRectF(x0 - half, y0 - 1, 2 * half, 2), QColor("#475569"))
            painter.fillRect(QRectF(min(x0, tip), y0 - 1, abs(tip - x0), 2), ink)
            painter.fillRect(QRectF(x0 - 0.5, y0 - 3, 1, 6), QColor("#cbd5e1"))
            painter.fillRect(QRectF(tip - 1.5, y0 - 2.5, 3, 5), ink)

        # Ground-relative Asteroid Hunter orientation stays visible with the camera parked.
        row = QRectF(scr.left(), scr.bottom() + gimbal_h, sw, craft_h)
        painter.fillRect(row, QColor("#1e293b"))
        painter.setPen(QColor("#fde68a"))
        elevation, azimuth = format_hunter_angles(snap, 1)
        label = f"HUNTER   EL {elevation}   AZ {azimuth}"
        painter.setFont(self._font_sm_bold)
        if painter.fontMetrics().horizontalAdvance(label) > sw - 6:
            painter.setFont(self._font_xs_bold)
            label = f"HUNTER EL {elevation}  AZ {azimuth}"
        strip_text(row, label, Qt.AlignmentFlag.AlignHCenter)

        # Footer — strictly source-grounded (empty '---' when camera OFF or no source!)
        ftr_rect = QRectF(pip_x + 6.0, pip_y + pip_h - footer_h, pip_w - 12.0, footer_h - 1.0)
        painter.setFont(self._font_xs)
        painter.setPen(QColor(203, 213, 225))
        if cam.visibility == "OFF":
            left_ftr = "R: ---   SNR/px: ---"
            right_ftr = "T: ---   OB: ---"
        elif not snap.ekf_enabled:
            rng_mdl = max(float(np.linalg.norm(snap.r_t - snap.r_m)), 1e-3)
            rng_txt = f"{rng_mdl * 1e-3:.1f}km" if rng_mdl >= 1000.0 else f"{rng_mdl:.0f}m"
            t_txt = f"≥{cam.est_temp_k:.0f}K" if cam.temp_clamped else f"{cam.est_temp_k:.0f}K"
            left_ftr = f"MDL R:{rng_txt}  SNR/px:{cam.rel_brightness_db:.0f}dB"
            right_ftr = f"T~{t_txt}  OB:{cam.off_bore_deg:.1f}°"
        else:
            if snap.valid_obs_count > 0:
                rng_est = max(float(np.linalg.norm(snap.r_t_hat - snap.r_m)), 1e-3)
                r_pre = "R" if snap.last_obs_range_source == "lidar_range" else "R̂"
                rng_txt = f"{r_pre}:{rng_est * 1e-3:.1f}km" if rng_est >= 1000.0 else f"{r_pre}:{rng_est:.0f}m"
            else:
                rng_txt = "R:---"
            if cam.radiometry_valid:
                b_txt = f"SNR/px:{cam.rel_brightness_db:.0f}dB"
                t_txt = f"≥{cam.est_temp_k:.0f}K" if cam.temp_clamped else f"{cam.est_temp_k:.0f}K"
                t_str = f"T~{t_txt}"
            else:
                b_txt = "SNR/px:---"
                t_str = "T:---"
            ob_str = f"TILT:{cam.camera_gimbal_deg:.1f}°"
            left_ftr = f"{rng_txt}  {b_txt}"
            right_ftr = f"{t_str}  {ob_str}"

        strip_text(ftr_rect, f"{left_ftr}   {right_ftr}", Qt.AlignmentFlag.AlignHCenter)

        painter.restore()

    # Interactive mouse controls
    def mousePressEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        # Click inside EO/IR PiP cycles thermal palette (IRONBOW -> WHOT -> NVG)
        if (
            event.button() == Qt.MouseButton.LeftButton
            and self.show_eoir_pip
            and self._eoir_rect.contains(pos)
        ):
            palettes = ("IRON", "WHOT", "NVG")
            self._eoir_palette = palettes[(palettes.index(self._eoir_palette) + 1) % len(palettes)]
            self.update()
            return
        is_shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if event.button() == Qt.MouseButton.LeftButton and (self.place_launch_mode or is_shift):
            hit = self._raycast_sea_level(pos.x(), pos.y())
            if hit is not None:
                self.launch_site_selected.emit(hit[0], hit[1])
                return

        self._last_mouse = pos
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_mode = "orbit"
            if self.camera_mode in ("follow_kv", "endgame"):
                self.camera_mode = "overview"
        elif event.button() == Qt.MouseButton.RightButton:
            self._drag_mode = "pan"
            self.camera_mode = "overview"

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self.place_launch_mode:
            self._hover_sea_km = self._raycast_sea_level(pos.x(), pos.y())
            self.update()
            return
        if self._drag_mode is None or self._last_mouse is None:
            return
        dx = pos.x() - self._last_mouse.x()
        dy = pos.y() - self._last_mouse.y()
        self._last_mouse = pos

        if self._drag_mode == "orbit":
            self.azim_deg -= dx * 0.45
            self.elev_deg = max(-10.0, min(85.0, self.elev_deg + dy * 0.35))
        elif self._drag_mode == "pan":
            _, right, up, _ = self._build_view_basis()
            scale = self.cam_dist_km * 0.0016
            self.cam_target_km = self.cam_target_km - right * (dx * scale) + up * (dy * scale)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_mode = None
        self._last_mouse = None

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        factor = 0.88 if delta > 0 else 1.14
        self.cam_dist_km = max(3.0, min(2200.0, self.cam_dist_km * factor))
        if self.camera_mode in ("follow_kv", "endgame"):
            self.camera_mode = "overview"
        self.update()
