"""Interactive 60 FPS PyQt6 Aerospace GNC Mission Control GUI.

Displays in real time:
  - Asteroid upper-atmosphere entry (200 km -> 80-120 km) with plasma glow
  - Asteroid Hunter spacecraft launch, midcourse PREDICT+LAMBERT boost, terminal
    handover, TVC exhaust plume, and intercept / soft-capture rendezvous
  - Live guidance parameters (law, N, N1, switching N2_s/N3_s, k1/k2/k3,
    saturation limits, adaptive RK4 dt, LOS rate, EKF beta_hat +/- sigma)
  - High-speed 60 FPS pyqtgraph telemetry plots & interactive 3D viewport

Launch:
    python gui.py
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from config import (
    AsteroidMaterialName,
    AtmosphereModelName,
    CubicFormulationName,
    GuidanceLawName,
    PropulsionModelName,
    SensorModeName,
    SimConfig,
    StateSource,
    build_default_intercept_config,
    build_default_rendezvous_config,
    build_gui_startup_config,
    build_sea_level_intercept_config,
)
from realtime_engine import RealtimeSimEngine, TelemetrySnapshot
from simulate import SimulationResult, run_benchmark_suite
from viewport_3d import CameraPreset, OrbitalViewport3D, format_hunter_angles

# Dark Aerospace Mission Control Stylesheet
DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0b101b;
    color: #e2e8f0;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 9.5pt;
}
QGroupBox {
    background-color: #111827;
    border: 1px solid #1f2937;
    border-radius: 6px;
    margin-top: 12px;
    padding: 8px 8px 6px 8px;
    font-weight: bold;
    color: #38bdf8;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 5px;
    background-color: #111827;
}
QPushButton {
    background-color: #1e293b;
    border: 1px solid #334155;
    border-radius: 5px;
    padding: 5px 11px;
    color: #f1f5f9;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #29384e;
    border-color: #38bdf8;
}
QPushButton:pressed {
    background-color: #0f172a;
}
QPushButton:checked {
    background-color: #0e4a66;
    border-color: #38bdf8;
    color: #e0f2fe;
}
QPushButton#LaunchBtn {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
}
QPushButton#LaunchBtn:hover {
    background-color: #0369a1;
}
QPushButton#LaunchHunterBtn {
    background-color: #d97706;
    border: 1px solid #fbbf24;
    color: #ffffff;
    font-weight: 700;
    padding: 5px 14px;
}
QPushButton#LaunchHunterBtn:hover {
    background-color: #b45309;
    border-color: #fde68a;
}
QPushButton#LaunchHunterBtn:disabled {
    background-color: #1e293b;
    border-color: #334155;
    color: #64748b;
}
QPushButton#ResetBtn {
    background-color: #7c2d12;
    border-color: #f97316;
}
QPushButton#ResetBtn:hover {
    background-color: #9a3412;
}
QPushButton#BenchBtn {
    background-color: #065f46;
    border-color: #34d399;
}
QPushButton#BenchBtn:hover {
    background-color: #047857;
}
QComboBox, QDoubleSpinBox {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 3px 6px;
    color: #f8fafc;
}
QComboBox:focus, QDoubleSpinBox:focus {
    border-color: #38bdf8;
}
QCheckBox {
    spacing: 6px;
    color: #cbd5e1;
}
QTabWidget::pane {
    border: 1px solid #1f2937;
    background-color: #0f172a;
    border-radius: 4px;
}
QTabBar::tab {
    background-color: #111827;
    color: #94a3b8;
    border: 1px solid #1f2937;
    padding: 5px 12px;
    margin-right: 2px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
}
QTabBar::tab:selected {
    background-color: #1e293b;
    color: #38bdf8;
    font-weight: bold;
}
QTableWidget {
    background-color: #0f172a;
    alternate-background-color: #131d31;
    gridline-color: #1e293b;
    color: #e2e8f0;
    border: none;
}
QHeaderView::section {
    background-color: #1e293b;
    color: #38bdf8;
    padding: 5px;
    border: 1px solid #334155;
    font-weight: bold;
}
QScrollArea {
    border: none;
    background-color: #0b101b;
}
QFrame#HudCard {
    background-color: #111827;
    border: 1px solid #1f2937;
    border-radius: 6px;
}
QStatusBar {
    background-color: #0f172a;
    color: #94a3b8;
    border-top: 1px solid #1f2937;
}
"""


class BenchmarkWorker(QThread):
    """Runs the full comparative benchmark suite off the GUI thread."""

    finished_suite = pyqtSignal(list, object, object)
    failed = pyqtSignal(str)

    def run(self) -> None:
        try:
            intercept_results, rv_result, obs_result = run_benchmark_suite()
            self.finished_suite.emit(intercept_results, rv_result, obs_result)
        except Exception as exc:  # pragma: no cover
            self.failed.emit(str(exc))


class TelemetryReadoutCard(QGroupBox):
    """Compact monospace key-value card with optional 2-line wrapped status banner."""

    def __init__(
        self,
        title: str,
        rows: list[tuple[str, str]],
        parent: QWidget | None = None,
        has_banner: bool = False,
    ) -> None:
        super().__init__(title, parent)
        self._labels: dict[str, QLabel] = {}
        self._banner: QLabel | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)

        grid = QGridLayout(self)
        grid.setContentsMargins(6, 6, 6, 6)
        grid.setVerticalSpacing(4)
        grid.setHorizontalSpacing(6)
        grid.setColumnStretch(0, 4)
        grid.setColumnStretch(1, 5)

        row_offset = 0
        if has_banner:
            banner = QLabel("READY")
            banner.setWordWrap(True)
            banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
            banner.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            # Horizontal Ignored prevents long status strings from widening the card!
            banner.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            banner.setFixedHeight(48)
            banner.setStyleSheet(
                "background-color: #0b1220; color: #94a3b8; "
                "border: 2px solid #334155; border-radius: 6px; "
                "padding: 4px 8px; font-weight: bold;"
            )
            grid.addWidget(banner, 0, 0, 1, 2)
            self._banner = banner
            row_offset = 1

        mono = QFont("Consolas", 8)
        for idx, (key, caption) in enumerate(rows):
            cap_lbl = QLabel(caption)
            cap_lbl.setStyleSheet("color: #94a3b8; font-size: 8.5pt;")
            cap_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            cap_lbl.setFixedHeight(18)
            val_lbl = QLabel("—")
            val_lbl.setFont(mono)
            val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            val_lbl.setStyleSheet("color: #f8fafc;")
            val_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            val_lbl.setFixedHeight(18)
            grid.addWidget(cap_lbl, idx + row_offset, 0)
            grid.addWidget(val_lbl, idx + row_offset, 1)
            self._labels[key] = val_lbl

    def minimumSizeHint(self) -> QSize:
        # Never let a QGroupBox title or child text force QScrollArea wider than its viewport
        return QSize(0, super().minimumSizeHint().height())

    def set_banner(self, text: str, color: str) -> None:
        if self._banner is None:
            return
        # Cleanly break parenthesized subtitles onto line 2 for crisp 2-line readability
        display = text.replace(" (", "\n(") if " (" in text else text
        self._banner.setText(display)
        self._banner.setStyleSheet(
            f"background-color: #0b1220; color: {color}; "
            f"border: 2px solid {color}; border-radius: 6px; "
            f"padding: 4px 8px; font-weight: bold;"
        )

    def set_value(self, key: str, text: str, color: str | None = None) -> None:
        lbl = self._labels.get(key)
        if lbl is None:
            return
        lbl.setText(text)
        if color is not None:
            lbl.setStyleSheet(f"color: {color};")


class AsteroidHunterWindow(QMainWindow):
    """Main PyQt6 Mission Control Window for the 3-DOF Guidance Simulator."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AsteroidHunter — 3-DOF Upper-Atmosphere Guidance & Intercept Mission Control")
        self.resize(1540, 920)

        # Configure pyqtgraph globally for dark aerospace aesthetics + high speed
        pg.setConfigOptions(antialias=True, background="#0f172a", foreground="#cbd5e1")

        # Default to Sea-Level Launch -> 10-15 km Intercept scenario
        self.cfg: SimConfig = build_gui_startup_config()
        self.engine = RealtimeSimEngine(self.cfg, manual_launch=True)
        self._running: bool = False
        self._last_tick_wall: float = time.perf_counter()
        self._plot_frame_counter: int = 0
        self._bench_worker: BenchmarkWorker | None = None
        self._last_bench_data: tuple[list[SimulationResult], SimulationResult, object] | None = None

        self._build_ui()
        self._sync_controls_from_config()
        self._configure_dv_ekf_plot_mode()
        self.viewport.set_camera_preset("overview")
        self._update_corridor_region()
        self._refresh_all_views(force_plots=True)

        # 60 FPS master animation & simulation timer
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_frame_tick)
        self._timer.start()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(8, 6, 8, 6)
        root_layout.setSpacing(6)

        # Top command toolbar
        root_layout.addWidget(self._build_toolbar())

        # Main 3-column splitter: [Controls | Viewport + Plots | Live Telemetry HUD]
        main_split = QSplitter(Qt.Orientation.Horizontal)
        main_split.setHandleWidth(5)

        main_split.addWidget(self._build_left_controls())
        main_split.addWidget(self._build_center_workspace())
        main_split.addWidget(self._build_right_hud())

        main_split.setSizes([335, 855, 350])
        main_split.setStretchFactor(0, 0)
        main_split.setStretchFactor(1, 1)
        main_split.setStretchFactor(2, 0)
        root_layout.addWidget(main_split, stretch=1)

        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Hazır — '▶ Simülasyonu Başlat' ile asteroidi başlatın, istediğiniz anda '🛰️ Avcıyı Gönder' ile fırlatın.")

    def _build_toolbar(self) -> QWidget:
        bar = QFrame()
        bar.setObjectName("HudCard")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(8)

        self.btn_play = QPushButton("▶ Simülasyonu Başlat")
        self.btn_play.setObjectName("LaunchBtn")
        self.btn_play.clicked.connect(self._toggle_play)

        self.btn_launch_hunter = QPushButton("🛰️ Avcıyı Gönder")
        self.btn_launch_hunter.setObjectName("LaunchHunterBtn")
        self.btn_launch_hunter.setToolTip("Asteroid girerken istediğiniz anda Asteroid Hunter aracını rampadan fırlatır.")
        self.btn_launch_hunter.clicked.connect(self._launch_hunter_now)

        self.chk_manual_launch = QCheckBox("Manuel Fırlatma")
        self.chk_manual_launch.setChecked(True)
        self.chk_manual_launch.setToolTip("Açıkken Asteroid Hunter rampada bekler; 'Avcıyı Gönder' tuşuna basınca çıkar.")
        self.chk_manual_launch.toggled.connect(self._on_manual_launch_toggled)

        self.btn_step = QPushButton("⏭ Step (+0.1s)")
        self.btn_step.clicked.connect(self._step_manual)

        self.btn_reset = QPushButton("↺ Sıfırla")
        self.btn_reset.setObjectName("ResetBtn")
        self.btn_reset.clicked.connect(self._reset_simulation)

        self.cmb_speed = QComboBox()
        self.cmb_speed.addItems(["0.25x", "0.5x", "1.0x", "2.0x", "4.0x", "8.0x"])
        self.cmb_speed.setCurrentText("1.0x")

        self.chk_slowmo = QCheckBox("Auto Slow-Mo Endgame")
        self.chk_slowmo.setChecked(True)

        self.btn_bench = QPushButton("⚡ Benchmark")
        self.btn_bench.setObjectName("BenchBtn")
        self.btn_bench.clicked.connect(self._run_benchmark_async)

        self.btn_export = QPushButton("💾 Export Run PNG")
        self.btn_export.setToolTip("Ekrandaki aktif koşunun grafiklerini PNG olarak kaydeder.")
        self.btn_export.clicked.connect(self._export_active_run_plots)

        self.btn_export_bench = QPushButton("📦 Export Bench")
        self.btn_export_bench.setToolTip("Tüm güdüm yasaları karşılaştırma paketinin 4 PNG grafiğini kaydeder.")
        self.btn_export_bench.clicked.connect(self._export_benchmark_plots)

        layout.addWidget(self.btn_play)
        layout.addWidget(self.btn_launch_hunter)
        layout.addWidget(self.chk_manual_launch)
        layout.addWidget(self.btn_step)
        layout.addWidget(self.btn_reset)
        layout.addWidget(QLabel("Speed:"))
        layout.addWidget(self.cmb_speed)
        layout.addWidget(self.chk_slowmo)
        layout.addStretch(1)
        layout.addWidget(self.btn_bench)
        layout.addWidget(self.btn_export)
        layout.addWidget(self.btn_export_bench)
        return bar

    def _make_spin(
        self,
        minimum: float,
        maximum: float,
        step: float,
        decimals: int = 2,
        suffix: str = "",
    ) -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setRange(minimum, maximum)
        sb.setSingleStep(step)
        sb.setDecimals(decimals)
        if suffix:
            sb.setSuffix(suffix)
        return sb

    def _build_left_controls(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(315)
        scroll.setMaximumWidth(380)

        container = QWidget()
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(2, 2, 6, 2)
        vbox.setSpacing(6)

        # 1. Mission Mode & Architecture
        grp_mode = QGroupBox("Mission Scenario & Guidance Mode")
        fm = QFormLayout(grp_mode)
        fm.setSpacing(5)

        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems([
            "Sea-Level Launch (10-15 km Intercept)",
            "Upper-Atmosphere (80-120 km Intercept)",
            "Rendezvous (Soft Capture)",
        ])
        self.cmb_mode.currentIndexChanged.connect(self._on_mode_changed)

        self.cmb_law = QComboBox()
        self.cmb_law.addItems(["Yanushevsky Cubic", "PN (3D)", "APN (3D)"])
        self.cmb_law.currentIndexChanged.connect(self._on_live_param_changed)

        self.cmb_state = QComboBox()
        self.cmb_state.addItems(["Ideal State", "7-State Zarchan EKF"])
        self.cmb_state.currentIndexChanged.connect(self._on_scenario_param_edited)

        self.cmb_atmo = QComboBox()
        self.cmb_atmo.addItems(["US76 Layered (1976)", "Exponential (Zarchan)"])
        self.cmb_atmo.currentIndexChanged.connect(self._on_scenario_param_edited)

        self.cmb_propulsion = QComboBox()
        self.cmb_propulsion.addItems(["Force + Mass (3-DOF)", "Ideal Accel Source"])
        self.cmb_propulsion.currentIndexChanged.connect(self._on_scenario_param_edited)

        self.cmb_cubic_form = QComboBox()
        self.cmb_cubic_form.addItems(["Cartesian (Yanushevsky)", "Vector Norm (SO3 Invariant)"])
        self.cmb_cubic_form.currentIndexChanged.connect(self._on_scenario_param_edited)

        self.cmb_sensor = QComboBox()
        self.cmb_sensor.addItems(["Radar + Lidar", "Isotropic Noise", "Radar + IR (25 km → IR-Only)", "Passive IR Only"])
        self.cmb_sensor.currentIndexChanged.connect(self._on_scenario_param_edited)
        self.cmb_ir_band = QComboBox()
        self.cmb_ir_band.addItems(["MWIR (3–5 µm)", "LWIR (8–12 µm)"])
        self.cmb_ir_band.currentIndexChanged.connect(self._on_scenario_param_edited)

        self.chk_fixed_orbit = QCheckBox("Sabit Yörünge (Hedef/Rampa Bağımsız)")
        self.chk_fixed_orbit.toggled.connect(self._on_scenario_param_edited)

        self.chk_earth_rot = QCheckBox("Dünya Dönüşü (ECEF→ECI)")
        self.chk_earth_rot.toggled.connect(self._on_scenario_param_edited)

        self.chk_wind = QCheckBox("İrtifa Jet Rüzgârı (11 km)")
        self.chk_wind.toggled.connect(self._on_scenario_param_edited)

        self.chk_midcourse = QCheckBox("Midcourse PREDICT + LAMBERT")
        self.chk_midcourse.setChecked(True)

        self.chk_axial = QCheckBox("Axial Control (cubic k1 > 1)")
        self.chk_axial.toggled.connect(self._on_live_param_changed)

        self.chk_slew = QCheckBox("Boost TVC (12°) + Terminal Divert")
        self.chk_slew.toggled.connect(self._on_live_param_changed)

        fm.addRow("Scenario:", self.cmb_mode)
        fm.addRow("Guidance:", self.cmb_law)
        fm.addRow("Cubic Form:", self.cmb_cubic_form)
        fm.addRow("Propulsion:", self.cmb_propulsion)
        fm.addRow("Estimator:", self.cmb_state)
        fm.addRow("Atmosphere:", self.cmb_atmo)
        fm.addRow("Sensor:", self.cmb_sensor)
        fm.addRow("IR band:", self.cmb_ir_band)
        fm.addRow(self.chk_fixed_orbit)
        fm.addRow(self.chk_earth_rot)
        fm.addRow(self.chk_wind)
        fm.addRow(self.chk_midcourse)
        fm.addRow(self.chk_axial)
        fm.addRow(self.chk_slew)
        vbox.addWidget(grp_mode)

        # 1B. Sea-Level Launch Site, Intercept Altitude & Asteroid Speed
        grp_launch = QGroupBox("Launch Pad (Sea Level) & Asteroid Speed")
        fl = QFormLayout(grp_launch)
        fl.setSpacing(5)

        self.spn_launch_x = self._make_spin(-180.0, 180.0, 2.0, 1, " km")
        self.spn_launch_y = self._make_spin(-180.0, 180.0, 2.0, 1, " km")
        self.spn_launch_alt = self._make_spin(0.0, 100.0, 0.5, 1, " km")
        self.cmb_launch_angle = QComboBox()
        self.cmb_launch_angle.addItem("Vertical (90°)", 90)
        self.cmb_launch_angle.addItem("Inclined (45°)", 45)
        self.cmb_launch_angle.addItem("Horizontal (0°)", 0)
        self.cmb_launch_angle.setToolTip(
            "Elevation above the local horizon. Tilted launches point toward the map center.\n"
            "The horizontal rail provides 0.75 m of clearance under the hunter craft."
        )
        self.cmb_launch_angle.currentIndexChanged.connect(self._on_launch_angle_changed)
        self.spn_int_alt = self._make_spin(1.0, 120.0, 0.5, 1, " km")

        self.btn_pick_pad = QPushButton("📍 Click 3D Map to Place Sea-Level Pad")
        self.btn_pick_pad.setCheckable(True)
        self.btn_pick_pad.toggled.connect(self._on_pick_pad_toggled)

        # Asteroid Speed slider + spinbox: 0.5-72 km/s (500 m/s - 72 km/s; natural meteor 11-72 km/s)
        self.spn_v0 = self._make_spin(0.5, 72.0, 0.1, 2, " km/s")
        self.sld_v0 = QSlider(Qt.Orientation.Horizontal)
        self.sld_v0.setRange(5, 720)
        self.sld_v0.setSingleStep(5)
        self.sld_v0.valueChanged.connect(self._on_speed_slider_changed)
        self.spn_v0.valueChanged.connect(self._on_speed_spin_changed)
        self.lbl_speed_band = QLabel("Doğal Meteor Aralığı (11–72 km/s)")
        self.lbl_speed_band.setStyleSheet("color: #38bdf8; font-size: 8pt;")

        for spn in (self.spn_launch_x, self.spn_launch_y, self.spn_launch_alt, self.spn_int_alt):
            spn.valueChanged.connect(self._on_scenario_param_edited)

        fl.addRow("Launch X / Y:", self._pair_row(self.spn_launch_x, self.spn_launch_y))
        fl.addRow("Launch Alt:", self.spn_launch_alt)
        fl.addRow("Launch Angle:", self.cmb_launch_angle)
        fl.addRow(self.btn_pick_pad)
        fl.addRow("Intercept Alt:", self.spn_int_alt)
        fl.addRow("Asteroid Speed:", self.spn_v0)
        fl.addRow(self.sld_v0)
        fl.addRow(self.lbl_speed_band)
        vbox.addWidget(grp_launch)

        # 2. Live Guidance Gains (hot-tunable mid-flight!)
        grp_guid = QGroupBox("Live Guidance Parameters (Hot-Tune)")
        fg = QFormLayout(grp_guid)
        fg.setSpacing(5)

        self.spn_N = self._make_spin(2.5, 25.0, 0.5, 2)
        self.spn_N1_budget = self._make_spin(0.0, 12.0, 0.5, 1, " g")
        self.spn_N2_hi = self._make_spin(1.0, 3.0, 0.1, 2)
        self.spn_N2_lo = self._make_spin(0.0, 1.0, 0.1, 2)
        self.spn_N3_hi = self._make_spin(1.0, 3.5, 0.1, 2)
        self.spn_N3_lo = self._make_spin(0.0, 1.0, 0.1, 2)
        self.spn_k1 = self._make_spin(1.01, 3.0, 0.1, 2)
        self.spn_k2 = self._make_spin(0.1, 3.0, 0.05, 3, " /s")
        self.spn_k3 = self._make_spin(0.01, 2.0, 0.01, 4, " /s²")

        for spn in (
            self.spn_N, self.spn_N1_budget, self.spn_N2_hi, self.spn_N2_lo,
            self.spn_N3_hi, self.spn_N3_lo, self.spn_k1, self.spn_k2, self.spn_k3,
        ):
            spn.valueChanged.connect(self._on_live_param_changed)

        fg.addRow("Nav Ratio N:", self.spn_N)
        fg.addRow("Cubic N1 Budget:", self.spn_N1_budget)
        fg.addRow("N2_high / low:", self._pair_row(self.spn_N2_hi, self.spn_N2_lo))
        fg.addRow("N3_high / low:", self._pair_row(self.spn_N3_hi, self.spn_N3_lo))
        fg.addRow("Axial Gain k1:", self.spn_k1)
        fg.addRow("Rendezvous k2:", self.spn_k2)
        fg.addRow("Rendezvous k3:", self.spn_k3)
        vbox.addWidget(grp_guid)

        # 3. Asteroid Hunter TVC Actuator & Limits
        grp_kv = QGroupBox("Asteroid Hunter TVC Limits")
        fkv = QFormLayout(grp_kv)
        fkv.setSpacing(5)

        self.spn_lat_g = self._make_spin(5.0, 45.0, 1.0, 1, " g")
        self.spn_ax_g = self._make_spin(1.0, 15.0, 0.5, 1, " g")
        self.spn_mid_g = self._make_spin(3.0, 50.0, 1.0, 1, " g")
        self.spn_mid_g.setToolTip("Ana itki ivme sınırı. Force + Mass modunda motor ve gövde sınırları da uygulanır.")
        self.spn_lat_g.setToolTip("Terminal fazda görüş hattına dik ivme sınırı.")
        self.spn_ax_g.setToolTip("Eksenel kontrol açıkken terminal fazda görüş hattı boyunca ivme sınırı.")
        self.spn_lat_g.valueChanged.connect(self._on_live_param_changed)
        self.spn_ax_g.valueChanged.connect(self._on_live_param_changed)
        self.spn_mid_g.valueChanged.connect(self._on_live_param_changed)

        fkv.addRow("Lateral Max:", self.spn_lat_g)
        fkv.addRow("Axial Max:", self.spn_ax_g)
        fkv.addRow("Midcourse Boost:", self.spn_mid_g)
        vbox.addWidget(grp_kv)

        # 4. Asteroid Physical Properties & EKF Conditions
        grp_ast = QGroupBox("Asteroid Material, Entry & EKF")
        fa = QFormLayout(grp_ast)
        fa.setSpacing(5)

        self.cmb_material = QComboBox()
        self.cmb_material.addItems(["Stony (3300 kg/m³)", "Iron (7800 kg/m³)", "Porous (1500 kg/m³)"])
        self.cmb_material.currentIndexChanged.connect(self._on_scenario_param_edited)
        self.spn_diameter = self._make_spin(0.5, 50.0, 0.5, 1, " m")
        self.chk_phys_beta = QCheckBox("β'yı Boyut/Malzemeden Hesapla")
        self.chk_ablation = QCheckBox("Isıl Aşınma (Ablation)")

        self.spn_h0 = self._make_spin(5.0, 280.0, 1.0, 1, " km")
        self.spn_gamma = self._make_spin(-50.0, 0.0, 1.0, 1, " °")
        self.spn_beta_true = self._make_spin(200.0, 50000.0, 200.0, 0, " kg/m²")
        self.spn_beta_init = self._make_spin(200.0, 50000.0, 500.0, 0, " kg/m²")
        self.spn_q_beta = self._make_spin(0.0, 1e7, 5e4, 0)

        for w_s in (self.spn_diameter, self.spn_h0, self.spn_gamma, self.spn_beta_true):
            w_s.valueChanged.connect(self._on_scenario_param_edited)
        self.chk_phys_beta.toggled.connect(self._on_scenario_param_edited)
        self.chk_ablation.toggled.connect(self._on_scenario_param_edited)

        fa.addRow("Material:", self.cmb_material)
        fa.addRow("Diameter:", self.spn_diameter)
        fa.addRow(self.chk_phys_beta)
        fa.addRow(self.chk_ablation)
        fa.addRow("Entry Alt h0:", self.spn_h0)
        fa.addRow("Flight Angle γ:", self.spn_gamma)
        fa.addRow("True β:", self.spn_beta_true)
        fa.addRow("EKF Init β̂0:", self.spn_beta_init)
        fa.addRow("EKF Q_β:", self.spn_q_beta)
        vbox.addWidget(grp_ast)

        vbox.addStretch(1)
        scroll.setWidget(container)
        return scroll

    def _pair_row(self, w1: QWidget, w2: QWidget) -> QWidget:
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        h.addWidget(w1)
        h.addWidget(w2)
        return box

    def _build_center_workspace(self) -> QSplitter:
        split = QSplitter(Qt.Orientation.Vertical)
        split.setHandleWidth(5)

        # Upper: 3D Orbital Mission Viewport + Camera Preset Bar
        vp_frame = QFrame()
        vp_frame.setObjectName("HudCard")
        vp_layout = QVBoxLayout(vp_frame)
        vp_layout.setContentsMargins(4, 4, 4, 4)
        vp_layout.setSpacing(4)

        cam_bar = QHBoxLayout()
        cam_lbl = QLabel("3D ECI Orbital Viewport — Asteroid Entry & Hunter Trajectory")
        cam_lbl.setStyleSheet("color: #38bdf8; font-weight: bold;")
        cam_bar.addWidget(cam_lbl)
        cam_bar.addStretch(1)
        for text, preset in [
            ("Overview", "overview"),
            ("Follow KV", "follow_kv"),
            ("Endgame Zoom", "endgame"),
            ("Side Profile", "side"),
        ]:
            btn = QPushButton(text)
            btn.setFixedHeight(24)
            btn.clicked.connect(lambda _checked=False, p=preset: self._set_camera(p))
            cam_bar.addWidget(btn)

        self.btn_eoir = QPushButton("EO/IR")
        self.btn_eoir.setCheckable(True)
        self.btn_eoir.setChecked(True)
        self.btn_eoir.setFixedHeight(24)
        self.btn_eoir.setToolTip("Asteroid Hunter burun termal elektro-optik arayıcı penceresini aç/kapat (Üzerine tıklayarak IRON/WHOT/NVG paletini değiştirin).")
        self.btn_eoir.toggled.connect(lambda checked: self.viewport.set_eoir_visible(checked))
        cam_bar.addWidget(self.btn_eoir)
        vp_layout.addLayout(cam_bar)

        self.viewport = OrbitalViewport3D(self.engine)
        self.viewport.launch_site_selected.connect(self._on_viewport_launch_selected)
        vp_layout.addWidget(self.viewport, stretch=1)
        split.addWidget(vp_frame)

        # Lower: Real-Time 60 FPS pyqtgraph Telemetry Tabs + Benchmark Table
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_live_plots_tab(), "📈 Real-Time Telemetry Plots")
        self.tabs.addTab(self._build_benchmark_tab(), "📊 All-Laws Benchmark Table")
        split.addWidget(self.tabs)

        split.setSizes([510, 320])
        return split

    def _build_live_plots_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        widget = QWidget()
        grid = QGridLayout(widget)
        grid.setContentsMargins(4, 4, 4, 4)
        grid.setSpacing(6)
        min_plot_h = 155

        # 1. Altitude vs Downrange Profile
        self.plt_alt = pg.PlotWidget(title="Altitude vs. Downrange [km]")
        self.plt_alt.setMinimumHeight(min_plot_h)
        self.plt_alt.setLabel("left", "Altitude", units="km")
        self.plt_alt.setLabel("bottom", "Downrange X", units="km")
        self.plt_alt.showGrid(x=True, y=True, alpha=0.25)
        self.plt_alt.addLegend(offset=(8, 8))
        # Shaded target intercept altitude corridor (10-15 km or 80-120 km)
        self.corridor_region = pg.LinearRegionItem(
            values=(10.0, 15.0),
            orientation="horizontal",
            brush=pg.mkBrush(250, 204, 21, 42),
            movable=False,
        )
        self.plt_alt.addItem(self.corridor_region)
        self.curve_alt_t = self.plt_alt.plot(pen=pg.mkPen("#f97316", width=2.2), name="Asteroid")
        self.curve_alt_t_post = self.plt_alt.plot(
            pen=pg.mkPen("#f87171", width=2.0, style=Qt.PenStyle.DashLine),
            name="Post σ>σ_max (1-body)",
        )
        self.curve_alt_m = self.plt_alt.plot(pen=pg.mkPen("#38bdf8", width=2.2), name="Asteroid Hunter")
        self.dot_alt_t = self.plt_alt.plot(symbol="o", symbolSize=8, symbolBrush="#fb923c", symbolPen="w")
        self.dot_alt_m = self.plt_alt.plot(symbol="t", symbolSize=8, symbolBrush="#38bdf8", symbolPen="w")
        self.dot_alt_pip = self.plt_alt.plot(symbol="star", symbolSize=10, symbolBrush="#facc15", symbolPen="k", name="PIP")
        grid.addWidget(self.plt_alt, 0, 0)

        # 2. KV Acceleration (Cmd vs Act) [g]
        self.plt_acc = pg.PlotWidget(title="KV Acceleration [g] & Saturation")
        self.plt_acc.setMinimumHeight(min_plot_h)
        self.plt_acc.setLabel("left", "Accel", units="g")
        self.plt_acc.setLabel("bottom", "Time", units="s")
        self.plt_acc.showGrid(x=True, y=True, alpha=0.25)
        self.plt_acc.addLegend(offset=(8, 8))
        self.curve_limit = self.plt_acc.plot(
            name="Available [g]",
            pen=pg.mkPen("#facc15", width=1.2, style=Qt.PenStyle.DashLine),
        )
        self.curve_acmd = self.plt_acc.plot(pen=pg.mkPen("#38bdf8", width=1.8), name="Cmd [g]")
        self.curve_aact = self.plt_acc.plot(pen=pg.mkPen("#4ade80", width=2.2), name="Actual [g]")
        grid.addWidget(self.plt_acc, 0, 1)

        # 3. Asteroid Hunter 3-Axis Velocity (Vx, Vy, Vz) vs Time [m/s]
        self.plt_vel = pg.PlotWidget(title="Hunter 3-Axis Velocity (Vx, Vy, Vz) [m/s]")
        self.plt_vel.setMinimumHeight(min_plot_h)
        self.plt_vel.setLabel("left", "Velocity", units="m/s")
        self.plt_vel.setLabel("bottom", "Time", units="s")
        self.plt_vel.showGrid(x=True, y=True, alpha=0.25)
        self.plt_vel.addLegend(offset=(8, 8))
        self.curve_vx = self.plt_vel.plot(pen=pg.mkPen("#f87171", width=2.0), name="Vx")
        self.curve_vy = self.plt_vel.plot(pen=pg.mkPen("#4ade80", width=2.0), name="Vy")
        self.curve_vz = self.plt_vel.plot(pen=pg.mkPen("#38bdf8", width=2.0), name="Vz")
        grid.addWidget(self.plt_vel, 1, 0)

        # 4. Asteroid Hunter Elevation & Azimuth Angles vs Time [deg]
        self.plt_hunter_angles = pg.PlotWidget(title="Hunter Elevation & Azimuth [°]")
        self.plt_hunter_angles.setMinimumHeight(min_plot_h)
        self.plt_hunter_angles.setLabel("left", "Angle", units="°")
        self.plt_hunter_angles.setLabel("bottom", "Time", units="s")
        self.plt_hunter_angles.showGrid(x=True, y=True, alpha=0.25)
        self.plt_hunter_angles.addLegend(offset=(8, 8))
        self.curve_hunter_elev = self.plt_hunter_angles.plot(
            pen=pg.mkPen("#fbbf24", width=2.2), name="Elevation [°]",
        )
        self.curve_hunter_az = self.plt_hunter_angles.plot(
            pen=pg.mkPen("#a78bfa", width=2.0), name="Azimuth [°]",
        )
        grid.addWidget(self.plt_hunter_angles, 1, 1)

        # 5. Gimbal Pitch & Yaw Angles vs Time [deg]
        self.plt_gimbal_angles = pg.PlotWidget(title="Gimbal Pitch & Yaw [°]")
        self.plt_gimbal_angles.setMinimumHeight(min_plot_h)
        self.plt_gimbal_angles.setLabel("left", "Angle", units="°")
        self.plt_gimbal_angles.setLabel("bottom", "Time", units="s")
        self.plt_gimbal_angles.showGrid(x=True, y=True, alpha=0.25)
        self.plt_gimbal_angles.addLegend(offset=(8, 8))
        p_lim = self.cfg.seeker.gimbal_pitch_limit_deg
        y_lim = self.cfg.seeker.gimbal_yaw_limit_deg
        self.line_gp_hi = pg.InfiniteLine(pos=p_lim, angle=0, pen=pg.mkPen(251, 146, 60, 110, style=Qt.PenStyle.DotLine))
        self.line_gp_lo = pg.InfiniteLine(pos=-p_lim, angle=0, pen=pg.mkPen(251, 146, 60, 110, style=Qt.PenStyle.DotLine))
        self.line_gy_hi = pg.InfiniteLine(pos=y_lim, angle=0, pen=pg.mkPen(34, 211, 238, 110, style=Qt.PenStyle.DotLine))
        self.line_gy_lo = pg.InfiniteLine(pos=-y_lim, angle=0, pen=pg.mkPen(34, 211, 238, 110, style=Qt.PenStyle.DotLine))
        self.plt_gimbal_angles.addItem(self.line_gp_hi)
        self.plt_gimbal_angles.addItem(self.line_gp_lo)
        self.plt_gimbal_angles.addItem(self.line_gy_hi)
        self.plt_gimbal_angles.addItem(self.line_gy_lo)
        self.curve_gimbal_pitch = self.plt_gimbal_angles.plot(
            pen=pg.mkPen("#fb923c", width=2.2), name="Pitch [°]",
        )
        self.curve_gimbal_yaw = self.plt_gimbal_angles.plot(
            pen=pg.mkPen("#22d3ee", width=2.2), name="Yaw [°]",
        )
        grid.addWidget(self.plt_gimbal_angles, 2, 0)

        # 6. LOS Rate (log) & Range
        self.plt_los = pg.PlotWidget(title="LOS Rate ||λ̇|| [rad/s] (Log10)")
        self.plt_los.setMinimumHeight(min_plot_h)
        self.plt_los.setLabel("left", "log10(||λ̇||)")
        self.plt_los.setLabel("bottom", "Time", units="s")
        self.plt_los.showGrid(x=True, y=True, alpha=0.25)
        self.curve_los = self.plt_los.plot(pen=pg.mkPen("#c084fc", width=2.0), name="LOS Rate")
        grid.addWidget(self.plt_los, 2, 1)

        # 7. Cumulative Delta-V & EKF Beta Estimate
        self.plt_dv_ekf = pg.PlotWidget(title="Cumulative ΔV [m/s]")
        self.plt_dv_ekf.setMinimumHeight(min_plot_h)
        self.plt_dv_ekf.setLabel("left", "ΔV", units="m/s")
        self.plt_dv_ekf.setLabel("bottom", "Time", units="s")
        self.plt_dv_ekf.showGrid(x=True, y=True, alpha=0.25)
        self.legend_dv_ekf = self.plt_dv_ekf.addLegend(offset=(8, 8))
        self.curve_dv = self.plt_dv_ekf.plot(pen=pg.mkPen("#34d399", width=2.2), name="Cum. ΔV [m/s]")
        self.curve_beta = self.plt_dv_ekf.plot(pen=pg.mkPen("#f59e0b", width=2.0))
        self.curve_beta_hi = self.plt_dv_ekf.plot(pen=pg.mkPen(245, 158, 11, 90, style=Qt.PenStyle.DotLine))
        self.curve_beta_lo = self.plt_dv_ekf.plot(pen=pg.mkPen(245, 158, 11, 90, style=Qt.PenStyle.DotLine))
        self.line_beta_true = pg.InfiniteLine(
            pos=self.cfg.asteroid.effective_beta, angle=0,
            pen=pg.mkPen("#22c55e", width=1.2, style=Qt.PenStyle.DashLine),
        )
        self.plt_dv_ekf.addItem(self.line_beta_true)
        self.line_beta_true.setVisible(False)
        grid.addWidget(self.plt_dv_ekf, 3, 0, 1, 2)

        scroll.setWidget(widget)
        return scroll

    def _build_benchmark_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(6, 6, 6, 6)

        info = QLabel("Click '⚡ Run All-Laws Benchmark' above to compare PN, APN, Yanushevsky Cubic (Ideal & EKF), and Rendezvous.")
        info.setStyleSheet("color: #94a3b8;")
        v.addWidget(info)

        self.tbl_bench = QTableWidget(0, 7)
        self.tbl_bench.setAlternatingRowColors(True)
        self.tbl_bench.setHorizontalHeaderLabels([
            "Guidance Law / Mode", "t_int [s]", "h_int [km]",
            "Miss / r_f [m]", "V_cl [m/s]", "Total ΔV [m/s]", "Wall [s]",
        ])
        hdr = self.tbl_bench.horizontalHeader()
        assert hdr is not None
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, 7):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        v.addWidget(self.tbl_bench, stretch=1)
        return w

    def _build_right_hud(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setMinimumWidth(335)
        scroll.setMaximumWidth(410)

        container = QWidget()
        vbox = QVBoxLayout(container)
        vbox.setContentsMargins(6, 2, 2, 2)
        vbox.setSpacing(6)

        self.card_mission = TelemetryReadoutCard(
            "Mission && Event Status",
            [
                ("clock", "Mission Time t"),
                ("tgo", "Time-to-Go t_go"),
                ("dt", "Adaptive RK4 Δt"),
                ("range", "True Range ||r||"),
                ("standoff", "Standoff / Min Sep"),
            ],
            has_banner=True,
        )
        self.card_gimbal = TelemetryReadoutCard("EO/IR Gimbal", [
            ("pitch", "Pitch  (+ up)"),
            ("yaw", "Yaw  (+ right)"),
            ("rates", "Pitch / Yaw Rate"),
            ("cue_error", "Cue Error"),
            ("drive", "Gimbal Status"),
            ("pixel", "FPA Pixel (u, v)"),
            ("elevation", "Hunter Elevation"),
            ("azimuth", "Hunter Azimuth"),
        ])
        self.card_gimbal.setToolTip(
            "Pitch and yaw show camera angles relative to the hunter nose and their travel limits.\n"
            "Rates are in degrees per second. Cue error is the angle between the camera and its command.\n"
            "In EKF mode the command follows the estimate, independent of IR detection.\n"
            "Hunter elevation measures the nose above (+) or below (−) the local horizon.\n"
            "Azimuth runs from ground +X toward +Y. A vertical craft has no azimuth."
        )
        self.card_asteroid = TelemetryReadoutCard("Asteroid Entry Physics", [
            ("alt", "Altitude h_T"),
            ("speed", "Speed ||v_T||"),
            ("rho", "Atm Density ρ(h)"),
            ("drag", "Drag Accel"),
            ("qdyn", "Dyn Press q_dyn"),
            ("edep", "Atm Energy Dep"),
        ])
        self.card_kv = TelemetryReadoutCard("Asteroid Hunter Dynamics", [
            ("alt", "Altitude h_M"),
            ("speed", "Speed / Mach"),
            ("mass", "Mass / KV q_dyn"),
            ("aoa", "Incidence / Peak"),
            ("qa", "Peak q·α"),
            ("acmd", "Cmd / Actual Accel"),
            ("dv", "ΔV Actual / Cmd"),
            ("prop", "Propellant / Motor"),
            ("dvmid", "Midcourse ΔV_rem"),
        ])
        self.card_guidance = TelemetryReadoutCard("Active Guidance Parameters", [
            ("law", "Guidance Law"),
            ("N", "Nav Ratio N"),
            ("N1", "Cubic Gain N1"),
            ("N2", "Switching N2 [x,y,z]"),
            ("N3", "Switching N3 [x,y,z]"),
            ("k", "Axial / Rv Gains"),
            ("los", "LOS Rate ||λ̇||"),
            ("vcl", "Closing / Rel Spd"),
        ])
        self.card_ekf = TelemetryReadoutCard("7-State Zarchan EKF & Track", [
            ("status", "Estimator Mode"),
            ("track", "Track / Last Obs"),
            ("beta_true", "True β"),
            ("beta_hat", "Est β̂ ± 1σ"),
            ("perr", "Pos Error ||Δr||"),
            ("verr", "Vel Error ||Δv||"),
        ])

        for card in (
            self.card_mission,
            self.card_gimbal,
            self.card_asteroid,
            self.card_kv,
            self.card_guidance,
            self.card_ekf,
        ):
            vbox.addWidget(card)
        vbox.addStretch(1)
        scroll.setWidget(container)
        return scroll

    # ------------------------------------------------------------------
    # Config Synchronization & Control Handlers
    # ------------------------------------------------------------------
    @staticmethod
    def _sensor_index(cfg: SimConfig) -> int:
        if cfg.ekf.sensor_mode == "isotropic":
            return 1
        if cfg.seeker.use_passive_ir_measurement:
            return 2 if cfg.ekf.ground_radar_enabled else 3
        return 0

    def _sync_controls_from_config(self) -> None:
        widgets = [
            self.cmb_mode, self.cmb_law, self.cmb_cubic_form, self.cmb_propulsion,
            self.cmb_state, self.cmb_atmo, self.cmb_sensor, self.cmb_ir_band,
            self.chk_fixed_orbit, self.chk_earth_rot, self.chk_wind,
            self.chk_midcourse, self.chk_axial, self.chk_slew,
            self.spn_launch_x, self.spn_launch_y, self.spn_launch_alt, self.cmb_launch_angle,
            self.spn_int_alt, self.spn_v0, self.sld_v0,
            self.cmb_material, self.spn_diameter, self.chk_phys_beta, self.chk_ablation,
            self.spn_N, self.spn_N1_budget, self.spn_N2_hi, self.spn_N2_lo,
            self.spn_N3_hi, self.spn_N3_lo, self.spn_k1, self.spn_k2, self.spn_k3,
            self.spn_lat_g, self.spn_ax_g, self.spn_mid_g,
            self.spn_h0, self.spn_gamma,
            self.spn_beta_true, self.spn_beta_init, self.spn_q_beta,
        ]
        for w in widgets:
            w.blockSignals(True)

        c = self.cfg
        preset_idx = {"sea_level": 0, "upper_atmo": 1, "rendezvous": 2}.get(c.scenario_preset, 0)
        self.cmb_mode.setCurrentIndex(preset_idx)
        law_idx = {"yanushevsky_cubic": 0, "pn": 1, "apn": 2}.get(c.guidance.law, 0)
        self.cmb_law.setCurrentIndex(law_idx)
        self.cmb_law.setEnabled(c.mode == "intercept")
        self.cmb_cubic_form.setCurrentIndex(1 if c.guidance.cubic_formulation == "vector_norm" else 0)
        self.cmb_propulsion.setCurrentIndex(0 if c.vehicle.propulsion_model == "force_mass" else 1)
        self.cmb_state.setCurrentIndex(1 if c.state_source == "ekf" else 0)
        self.cmb_atmo.setCurrentIndex(0 if c.physics.atmosphere_model == "us76" else 1)
        self.cmb_sensor.setCurrentIndex(self._sensor_index(c))
        self.cmb_ir_band.setCurrentIndex(1 if c.seeker.ir_band == "LWIR" else 0)
        self.chk_fixed_orbit.setChecked(c.fixed_asteroid_orbit)
        self.chk_earth_rot.setChecked(c.physics.earth_rotation_enabled)
        self.chk_wind.setChecked(c.physics.wind_enabled)

        self.chk_midcourse.setChecked(c.guidance.midcourse_enabled)
        self.chk_midcourse.setEnabled(c.mode == "intercept")
        self.chk_axial.setChecked(c.vehicle.axial_control)
        self.chk_slew.setChecked(c.vehicle.enforce_tvc_slew)

        is_intercept = c.mode == "intercept"
        self.spn_launch_x.setValue(c.kv_downrange_offset_m * 1e-3)
        self.spn_launch_y.setValue(c.kv_crossrange_offset_m * 1e-3)
        self.spn_launch_alt.setValue(c.kv_launch_alt_m * 1e-3)
        self.cmb_launch_angle.setCurrentIndex(self.cmb_launch_angle.findData(c.kv_launch_angle_deg))
        self.cmb_launch_angle.setEnabled(c.kv_launch_from_rest)
        self.spn_int_alt.setValue(
            (c.target_intercept_alt_m * 1e-3) if c.target_intercept_alt_m is not None else 94.0
        )
        for w in (self.spn_launch_x, self.spn_launch_y, self.spn_launch_alt, self.spn_int_alt, self.btn_pick_pad):
            w.setEnabled(is_intercept)

        v0_kms = c.asteroid.v0 * 1e-3
        self.spn_v0.setValue(v0_kms)
        self.sld_v0.setValue(int(round(v0_kms * 10.0)))
        self._update_speed_band_label(v0_kms)

        mat_idx = {"stony": 0, "iron": 1, "porous": 2}.get(c.asteroid.material, 0)
        self.cmb_material.setCurrentIndex(mat_idx)
        self.spn_diameter.setValue(c.asteroid.diameter_m)
        self.chk_phys_beta.setChecked(c.asteroid.use_physical_beta)
        self.chk_ablation.setChecked(c.asteroid.ablation_enabled)

        self.spn_N.setValue(c.guidance.N)
        self.spn_N1_budget.setValue(c.guidance.N1_budget_g)
        self.spn_N2_hi.setValue(c.guidance.N2_high)
        self.spn_N2_lo.setValue(c.guidance.N2_low)
        self.spn_N3_hi.setValue(c.guidance.N3_high)
        self.spn_N3_lo.setValue(c.guidance.N3_low)
        self.spn_k1.setValue(c.guidance.k1)
        self.spn_k2.setValue(c.guidance.k2)
        self.spn_k3.setValue(c.guidance.k3)

        self.spn_lat_g.setValue(c.vehicle.a_lat_max_g)
        self.spn_ax_g.setValue(c.vehicle.a_axial_max_g)
        self.spn_mid_g.setValue(c.vehicle.a_midcourse_g)

        self.spn_h0.setValue(c.asteroid.h0 * 1e-3)
        self.spn_gamma.setValue(c.asteroid.gamma_deg)
        self.spn_beta_true.setValue(c.asteroid.effective_beta)
        self.spn_beta_init.setValue(c.ekf.beta_init)
        self.spn_q_beta.setValue(c.ekf.q_beta)

        for w in widgets:
            w.blockSignals(False)

    def _update_speed_band_label(self, v0_kms: float) -> None:
        if v0_kms >= 11.0:
            self.lbl_speed_band.setText("Doğal Meteor Giriş Aralığı (11–72 km/s)")
            self.lbl_speed_band.setStyleSheet("color: #38bdf8; font-size: 8pt;")
        else:
            self.lbl_speed_band.setText("Deney / Yavaşlamış Cisim (<11 km/s)")
            self.lbl_speed_band.setStyleSheet("color: #fbbf24; font-size: 8pt;")

    def _build_config_from_ui(self) -> SimConfig:
        mode_idx = self.cmb_mode.currentIndex()
        src: StateSource = "ekf" if self.cmb_state.currentIndex() == 1 else "ideal_state"
        atmo: AtmosphereModelName = "us76" if self.cmb_atmo.currentIndex() == 0 else "exponential"
        prop_model: PropulsionModelName = "force_mass" if self.cmb_propulsion.currentIndex() == 0 else "ideal_accel"
        cubic_form: CubicFormulationName = "vector_norm" if self.cmb_cubic_form.currentIndex() == 1 else "cartesian_component"
        sensor_idx = self.cmb_sensor.currentIndex()
        sensor_mode: SensorModeName = "isotropic" if sensor_idx == 1 else "radar_optical"
        law_list: list[GuidanceLawName] = ["yanushevsky_cubic", "pn", "apn"]
        law: GuidanceLawName = law_list[self.cmb_law.currentIndex()]
        mat_list: list[AsteroidMaterialName] = ["stony", "iron", "porous"]
        material: AsteroidMaterialName = mat_list[self.cmb_material.currentIndex()]

        if mode_idx == 2:
            cfg = build_default_rendezvous_config(state_source=src)
        elif mode_idx == 0:
            cfg = build_sea_level_intercept_config(
                law=law,
                state_source=src,
                launch_x_km=self.spn_launch_x.value(),
                launch_y_km=self.spn_launch_y.value(),
                launch_alt_km=self.spn_launch_alt.value(),
                launch_angle_deg=self.cmb_launch_angle.currentData(),
                intercept_alt_km=self.spn_int_alt.value(),
                asteroid_speed_mps=self.spn_v0.value() * 1e3,
                asteroid_h0_km=self.spn_h0.value(),
                asteroid_gamma_deg=self.spn_gamma.value(),
                asteroid_beta=self.spn_beta_true.value(),
                axial_control=self.chk_axial.isChecked(),
                atmosphere_model=atmo,
                fixed_asteroid_orbit=self.chk_fixed_orbit.isChecked(),
                propulsion_model=prop_model,
            )
            cfg.guidance.midcourse_enabled = self.chk_midcourse.isChecked()
        else:
            cfg = build_default_intercept_config(
                law=law,
                state_source=src,
                axial_control=self.chk_axial.isChecked(),
            )
            cfg.kv_downrange_offset_m = self.spn_launch_x.value() * 1e3
            cfg.kv_crossrange_offset_m = self.spn_launch_y.value() * 1e3
            cfg.kv_launch_alt_m = self.spn_launch_alt.value() * 1e3
            cfg.target_intercept_alt_m = self.spn_int_alt.value() * 1e3
            cfg.fixed_asteroid_orbit = self.chk_fixed_orbit.isChecked()
            cfg.guidance.midcourse_enabled = self.chk_midcourse.isChecked()

        cfg.physics.atmosphere_model = atmo
        cfg.physics.earth_rotation_enabled = self.chk_earth_rot.isChecked()
        cfg.physics.wind_enabled = self.chk_wind.isChecked()
        cfg.ekf.sensor_mode = sensor_mode
        cfg.ekf.use_range_dependent_noise = sensor_mode == "radar_optical"
        cfg.ekf.ground_radar_enabled = sensor_idx != 3
        cfg.seeker.use_passive_ir_measurement = sensor_idx in (2, 3)
        cfg.ekf.radar_cutoff_range_m = 25_000.0 if sensor_idx == 2 else 0.0
        cfg.seeker.ir_band = "LWIR" if self.cmb_ir_band.currentIndex() == 1 else "MWIR"
        cfg.vehicle.propulsion_model = prop_model
        cfg.vehicle.use_mass_dependent_drag = (prop_model == "force_mass")
        cfg.guidance.cubic_formulation = cubic_form

        cfg.asteroid.apply_material_preset(material)
        cfg.asteroid.diameter_m = self.spn_diameter.value()
        cfg.asteroid.use_physical_beta = self.chk_phys_beta.isChecked()
        cfg.asteroid.ablation_enabled = self.chk_ablation.isChecked()

        cfg.vehicle.axial_control = self.chk_axial.isChecked() or (mode_idx == 2)
        cfg.vehicle.enforce_tvc_slew = self.chk_slew.isChecked()
        cfg.vehicle.a_lat_max_g = self.spn_lat_g.value()
        cfg.vehicle.a_axial_max_g = self.spn_ax_g.value()
        cfg.vehicle.a_midcourse_g = self.spn_mid_g.value()

        cfg.guidance.N = self.spn_N.value()
        cfg.guidance.N1_budget_g = self.spn_N1_budget.value()
        cfg.guidance.N2_high = self.spn_N2_hi.value()
        cfg.guidance.N2_low = self.spn_N2_lo.value()
        cfg.guidance.N3_high = self.spn_N3_hi.value()
        cfg.guidance.N3_low = self.spn_N3_lo.value()
        cfg.guidance.k1 = self.spn_k1.value()
        cfg.guidance.k2 = self.spn_k2.value()
        cfg.guidance.k3 = self.spn_k3.value()

        cfg.asteroid.h0 = self.spn_h0.value() * 1e3
        cfg.asteroid.v0 = self.spn_v0.value() * 1e3
        cfg.asteroid.gamma_deg = self.spn_gamma.value()
        cfg.asteroid.beta_true = self.spn_beta_true.value()
        cfg.ekf.beta_init = self.spn_beta_init.value()
        cfg.ekf.q_beta = self.spn_q_beta.value()
        return cfg

    def _update_corridor_region(self) -> None:
        tgt = self.cfg.target_intercept_alt_m
        low_alt = (tgt is not None and tgt <= 30_000.0) or self.cfg.scenario_preset == "sea_level"
        if low_alt:
            self.corridor_region.setRegion((10.0, 15.0))
            self.corridor_region.setBrush(pg.mkBrush(250, 204, 21, 42))
        else:
            self.corridor_region.setRegion((80.0, 120.0))
            self.corridor_region.setBrush(pg.mkBrush(56, 189, 248, 35))

    def _on_mode_changed(self) -> None:
        mode_idx = self.cmb_mode.currentIndex()
        src: StateSource = "ekf" if self.cmb_state.currentIndex() == 1 else "ideal_state"
        if mode_idx == 0:
            self.cfg = build_gui_startup_config()
            self.cfg.state_source = src
        elif mode_idx == 1:
            self.cfg = build_default_intercept_config(state_source=src)
        else:
            self.cfg = build_default_rendezvous_config(state_source=src)
        self._sync_controls_from_config()
        self._reset_simulation()
        self.viewport.set_camera_preset("overview")

    def _on_pick_pad_toggled(self, checked: bool) -> None:
        self.viewport.set_place_launch_mode(checked)
        self.btn_pick_pad.setText(
            "✓ Click Anywhere on 3D Earth (Active)"
            if checked
            else "📍 Click 3D Map to Place Sea-Level Pad"
        )

    def _on_viewport_launch_selected(self, x_km: float, y_km: float) -> None:
        self.spn_launch_x.blockSignals(True)
        self.spn_launch_y.blockSignals(True)
        self.spn_launch_alt.blockSignals(True)
        self.spn_launch_x.setValue(round(x_km, 1))
        self.spn_launch_y.setValue(round(y_km, 1))
        self.spn_launch_alt.setValue(0.0)  # Exact sea level
        self.spn_launch_x.blockSignals(False)
        self.spn_launch_y.blockSignals(False)
        self.spn_launch_alt.blockSignals(False)

        if self.btn_pick_pad.isChecked():
            self.btn_pick_pad.setChecked(False)

        # If asteroid is already inbound and hunter hasn't launched yet, move pad live without resetting asteroid!
        if not self.engine.kv_launched and self.engine.t > 1e-6 and not self.engine.finished:
            self.engine.relocate_launch_pad_on_pad(x_km, y_km, 0.0)
            self._refresh_all_views(force_plots=True)
            self.status_bar.showMessage(
                f"Fırlatma rampası canlı taşındı: ({x_km:+.1f}, {y_km:+.1f} km, h=0.0 km) — '🛰️ Avcıyı Gönder' hazır!"
            )
            return

        self._reset_simulation()
        self.status_bar.showMessage(
            f"Deniz seviyesi fırlatma rampası: X={x_km:+.1f} km, Y={y_km:+.1f} km (h = 0.0 km)."
        )

    def _on_manual_launch_toggled(self, checked: bool) -> None:
        self.engine.manual_launch = checked
        if not self._running and self.engine.t <= 1e-6:
            self._reset_simulation()
        self._update_launch_button_state()

    def _update_launch_button_state(self) -> None:
        can_launch = (
            (not self.engine.kv_launched)
            and (not self.engine.finished)
            and (not self.engine.is_rendezvous)
        )
        self.btn_launch_hunter.setEnabled(can_launch)
        before_auto_start = not self._running and self.engine.t == 0.0 and not self.engine.manual_launch
        self.cmb_launch_angle.setEnabled(
            self.cfg.kv_launch_from_rest and (can_launch or before_auto_start or self.engine.finished)
        )
        if self.engine.is_rendezvous:
            self.btn_launch_hunter.setText("🛰️ Rendezvous Modu")
        elif self.engine.kv_launched:
            self.btn_launch_hunter.setText(f"✓ Avcı Fırlatıldı (t={self.engine.kv_launch_time:.1f}s)")
        else:
            self.btn_launch_hunter.setText("🛰️ Avcıyı Gönder")

    def _launch_hunter_now(self) -> None:
        if self.engine.finished:
            return
        launched = self.engine.launch_hunter()
        if launched:
            # Automatically start simulation playback if user clicks Avcıyı Gönder while paused
            if not self._running:
                self._running = True
                self._last_tick_wall = time.perf_counter()
                self.btn_play.setText("⏸ Duraklat")
            self._update_launch_button_state()
            self._refresh_all_views(force_plots=True)
            s = self.engine.snapshot
            self.status_bar.showMessage(
                f"🛰️ ASTEROID HUNTER FIRLATILDI! t={s.t:.2f} s | Asteroid irtifa: {s.alt_t_km:.1f} km | "
                f"Hedef yakalama t_F={self.engine.t_intercept_target:.1f} s"
            )

    def _on_speed_slider_changed(self, raw_val: int) -> None:
        kms = raw_val / 10.0
        self.spn_v0.blockSignals(True)
        self.spn_v0.setValue(kms)
        self.spn_v0.blockSignals(False)
        self._update_speed_band_label(kms)
        self._on_scenario_param_edited()

    def _on_speed_spin_changed(self, kms: float) -> None:
        self.sld_v0.blockSignals(True)
        self.sld_v0.setValue(int(round(kms * 10.0)))
        self.sld_v0.blockSignals(False)
        self._update_speed_band_label(kms)
        self._on_scenario_param_edited()

    def _on_launch_angle_changed(self) -> None:
        if self.engine.finished or (not self._running and self.engine.t == 0.0):
            self._reset_simulation()
        elif self.engine.set_launch_angle_on_pad(self.cmb_launch_angle.currentData()):
            self._refresh_all_views(force_plots=True)

    def _on_scenario_param_edited(self) -> None:
        # Allow moving the launch pad live while asteroid is inbound & hunter craft still on pad
        if (not self.engine.kv_launched) and self.engine.t > 1e-6 and not self.engine.finished:
            self.engine.relocate_launch_pad_on_pad(
                self.spn_launch_x.value(),
                self.spn_launch_y.value(),
                self.spn_launch_alt.value(),
            )
            self._refresh_all_views(force_plots=True)
            return
        # Live-preview launch site, intercept altitude, or asteroid speed before start
        if not self._running and self.engine.t <= 1e-6:
            self._reset_simulation()

    def _on_live_param_changed(self) -> None:
        law_list: list[GuidanceLawName] = ["yanushevsky_cubic", "pn", "apn"]
        law = law_list[self.cmb_law.currentIndex()]
        self.engine.update_live_guidance(
            law=law,
            N=self.spn_N.value(),
            N1_budget_g=self.spn_N1_budget.value(),
            N2_high=self.spn_N2_hi.value(),
            N2_low=self.spn_N2_lo.value(),
            N3_high=self.spn_N3_hi.value(),
            N3_low=self.spn_N3_lo.value(),
            k1=self.spn_k1.value(),
            k2=self.spn_k2.value(),
            k3=self.spn_k3.value(),
            axial_control=self.chk_axial.isChecked(),
            a_lat_max_g=self.spn_lat_g.value(),
            a_axial_max_g=self.spn_ax_g.value(),
            a_midcourse_g=self.spn_mid_g.value(),
            enforce_tvc_slew=self.chk_slew.isChecked(),
        )
        self._update_hud(self.engine.snapshot)
        self.viewport.update()

    def _set_camera(self, preset: CameraPreset) -> None:
        self.viewport.set_camera_preset(preset)

    def _toggle_play(self) -> None:
        if self.engine.finished:
            self._reset_simulation()
        self._running = not self._running
        self._update_launch_button_state()
        self._last_tick_wall = time.perf_counter()
        self.btn_play.setText("⏸ Duraklat" if self._running else "▶ Devam Et")
        if self._running:
            msg = (
                "Asteroid girişi başladı — Asteroid Hunter rampada bekliyor! İstediğiniz anda '🛰️ Avcıyı Gönder' tuşuna basın."
                if not self.engine.kv_launched
                else "Simülasyon gerçek zamanlı çalışıyor..."
            )
            self.status_bar.showMessage(msg)
        else:
            self.status_bar.showMessage("Simülasyon duraklatıldı.")

    def _step_manual(self) -> None:
        self._running = False
        self.btn_play.setText("▶ Devam Et")
        self.engine.advance_sim_time(0.10, max_steps=1200)
        self._update_launch_button_state()
        self._refresh_all_views(force_plots=True)

    def _reset_simulation(self) -> None:
        self._running = False
        self.btn_play.setText("▶ Simülasyonu Başlat")
        self.cfg = self._build_config_from_ui()
        self.engine.reset(self.cfg, manual_launch=self.chk_manual_launch.isChecked())
        self._update_launch_button_state()
        self.line_beta_true.setPos(self.cfg.asteroid.effective_beta)
        self._update_corridor_region()
        self._configure_dv_ekf_plot_mode()
        self._refresh_all_views(force_plots=True)
        m = self.cfg.active_models_summary()
        self.status_bar.showMessage(
            f"Hazır — {m['preset'].upper()} | {m['state_source']} | {m['propulsion']} | {m['atmosphere']} | "
            f"{m['guidance_law']} ({m['cubic_formulation']}) | "
            f"Rampa ({self.cfg.kv_downrange_offset_m*1e-3:+.1f}, {self.cfg.kv_crossrange_offset_m*1e-3:+.1f} km)"
        )

    def _configure_dv_ekf_plot_mode(self) -> None:
        self.legend_dv_ekf.clear()
        if self.engine.use_ekf:
            self.plt_dv_ekf.setTitle("EKF β̂(t) vs. True β (±1σ Bounds)")
            self.plt_dv_ekf.setLabel("left", "β", units="kg/m²")
            self.curve_dv.setVisible(False)
            self.curve_beta.setVisible(True)
            self.curve_beta_hi.setVisible(True)
            self.curve_beta_lo.setVisible(True)
            self.line_beta_true.setVisible(True)
            self.legend_dv_ekf.addItem(self.curve_beta, "EKF β̂ [kg/m²]")
            self.legend_dv_ekf.addItem(self.curve_beta_hi, "±1σ_β Bounds")
        else:
            self.plt_dv_ekf.setTitle("Cumulative Propellant Budget ΔV [m/s]")
            self.plt_dv_ekf.setLabel("left", "ΔV", units="m/s")
            self.curve_dv.setVisible(True)
            self.curve_beta.setVisible(False)
            self.curve_beta_hi.setVisible(False)
            self.curve_beta_lo.setVisible(False)
            self.line_beta_true.setVisible(False)
            self.legend_dv_ekf.addItem(self.curve_dv, "Cum. ΔV [m/s]")

    # ------------------------------------------------------------------
    # 60 FPS Master Loop
    # ------------------------------------------------------------------
    def _current_speed_mult(self) -> float:
        txt = self.cmb_speed.currentText().replace("x", "")
        try:
            return float(txt)
        except ValueError:
            return 1.0

    def _on_frame_tick(self) -> None:
        now = time.perf_counter()
        dt_wall = min(0.05, max(0.001, now - self._last_tick_wall))
        self._last_tick_wall = now

        self.viewport.tick_animation(dt_wall)

        if self._running and not self.engine.finished:
            speed = self._current_speed_mult()
            snap = self.engine.snapshot
            # Dramatic auto-slowmo during final second (only once hunter craft is airborne)
            if self.chk_slowmo.isChecked() and self.engine.kv_launched and not self.engine.is_rendezvous:
                if snap.t_go <= 0.12:
                    speed = min(speed, 0.04)
                elif snap.t_go <= 1.0:
                    speed = min(speed, 0.25)

            sim_budget = dt_wall * speed
            # Cap RK4 steps per frame so UI stays locked at 60 FPS even during dt=0.0001s
            self.engine.advance_sim_time(sim_budget, max_steps=260)

            if self.engine.finished:
                self._running = False
                self.btn_play.setText("▶ Tekrar Başlat")
                self._update_launch_button_state()
                s = self.engine.snapshot
                self.status_bar.showMessage(
                    f"{s.phase_label} at t={s.intercept_time_s:.3f} s, h={s.intercept_alt_km:.2f} km, "
                    f"miss/r_f={s.miss_distance_m:.4f} m, ΔV={s.delta_v_cmd:.1f} m/s"
                )
                self._refresh_all_views(force_plots=True)
                return

            self._refresh_all_views(force_plots=False)
        elif self.engine.finished:
            # Keep impact pulse animating smoothly after intercept
            self.viewport.update()

    def _refresh_all_views(self, force_plots: bool = False) -> None:
        snap = self.engine.snapshot
        self.viewport.update()
        self._update_hud(snap)

        # Update pyqtgraph plots at 30 Hz (every 2nd frame) for silky 60 FPS overall
        self._plot_frame_counter += 1
        if force_plots or (self._plot_frame_counter % 2 == 0):
            self._update_plots()

    def _update_hud(self, s: TelemetrySnapshot) -> None:
        phase_col = {
            "READY": "#94a3b8",
            "ASTEROID INBOUND (KV ON PAD)": "#fbbf24",
            "MIDCOURSE (PREDICT+LAMBERT)": "#38bdf8",
            "TERMINAL HOMING": "#4ade80",
            "ENDGAME (FINE RK4)": "#facc15",
            "MISSED — ASTEROID CONTINUING": "#fb923c",
            "SOFT-CAPTURE RENDEZVOUS": "#c084fc",
            "PHYSICAL CONTACT (POST-IMPACT UNMODELED)": "#34d399",
            "CLOSEST APPROACH": "#38bdf8",
            "MISSED -> GROUND IMPACT": "#f87171",
            "MISSED (FLYBY)": "#fb923c",
            "ASTEROID IMPACTED GROUND": "#f87171",
            "KV IMPACTED GROUND": "#f87171",
            "RENDEZVOUS ACHIEVED": "#c084fc",
            "TIME LIMIT": "#94a3b8",
        }.get(s.phase_label, "#f87171")

        self.card_mission.set_banner(s.phase_label, phase_col)
        self.card_mission.set_value("clock", f"{s.t:8.3f} s")
        tgo_txt = f"{s.t_go:8.3f} s" if math.isfinite(s.t_go) else "   ---   "
        self.card_mission.set_value("tgo", tgo_txt, "#facc15" if s.t_go <= 1.0 else "#f8fafc")
        dt_col = "#facc15" if s.dt <= 0.0002 else "#e2e8f0"
        self.card_mission.set_value("dt", f"{s.dt:.4f} s", dt_col)
        rng_txt = f"{s.true_range_m * 1e-3:7.2f} km" if s.true_range_m >= 1000.0 else f"{s.true_range_m:7.2f} m"
        self.card_mission.set_value("range", rng_txt)
        if self.engine.is_rendezvous:
            self.card_mission.set_value(
                "standoff",
                f"r_f={s.standoff_error_m:.2f}m ({s.rendezvous_dwell_s:.1f}s)",
                "#c084fc" if s.outcome == "RENDEZVOUS_ACHIEVED" else "#f8fafc",
            )
        else:
            ca_col = "#4ade80" if s.outcome == "PHYSICAL_CONTACT" else ("#fb923c" if s.missed_pass else "#94a3b8")
            self.card_mission.set_value("standoff", f"{s.closest_approach_m:.3f} m", ca_col)

        cam = s.seeker_camera
        seeker = self.cfg.seeker
        self.card_gimbal.set_value(
            "pitch", f"{cam.gimbal_pitch_deg:+.2f}° / ±{seeker.gimbal_pitch_limit_deg:g}°",
            "#fbbf24" if cam.gimbal_pitch_limited else "#38bdf8",
        )
        self.card_gimbal.set_value(
            "yaw", f"{cam.gimbal_yaw_deg:+.2f}° / ±{seeker.gimbal_yaw_limit_deg:g}°",
            "#fbbf24" if cam.gimbal_yaw_limited else "#34d399",
        )
        self.card_gimbal.set_value(
            "rates", f"{cam.gimbal_pitch_rate_deg_s:+.1f} / {cam.gimbal_yaw_rate_deg_s:+.1f} °/s",
        )
        error = cam.gimbal_cue_error_deg
        self.card_gimbal.set_value("cue_error", f"{error:.3f}°" if math.isfinite(error) else "—")
        if cam.visibility == "OFF":
            drive, color = ("PARKING" if cam.gimbal_slewing else "PARKED"), "#94a3b8"
        elif cam.gimbal_pitch_limited or cam.gimbal_yaw_limited:
            drive, color = "AT LIMIT", "#fbbf24"
        elif cam.gimbal_slewing and error > 0.5 * cam.fov_deg / cam.detector_width_px:
            drive, color = "SLEWING", "#38bdf8"
        elif cam.gimbal_slewing:
            drive, color = "TRACKING", "#34d399"
        else:
            drive, color = "ON CUE", "#34d399"
        self.card_gimbal.set_value("drive", drive, color)
        if cam.ir_detected and cam.target_in_fov and math.isfinite(cam.target_px_x) and math.isfinite(cam.target_px_y):
            px_txt = f"{cam.target_px_x:.1f}, {cam.target_px_y:.1f} px"
            px_col = "#34d399" if s.ir_terminal_active else "#38bdf8"
        else:
            px_txt = "OUT OF FPA" if cam.visibility != "OFF" else "OFF"
            px_col = "#f87171" if s.ir_terminal_active else "#94a3b8"
        self.card_gimbal.set_value("pixel", px_txt, px_col)
        elevation, azimuth = format_hunter_angles(s, 2)
        self.card_gimbal.set_value("elevation", elevation, "#fde68a")
        self.card_gimbal.set_value("azimuth", azimuth, "#fde68a")

        self.card_asteroid.set_value("alt", f"{s.alt_t_km:7.2f} km", "#fb923c")
        self.card_asteroid.set_value("speed", f"{s.speed_t_mps:8.1f} m/s")
        self.card_asteroid.set_value("rho", f"{s.rho_t:.2e} kg/m³")
        drag_txt = f"{s.drag_t_mps2:7.1f} m/s²" if self.cfg.asteroid.drag_enabled else "0.0 m/s² (OFF)"
        self.card_asteroid.set_value("drag", drag_txt)
        load_s = " [LOAD>σ]" if s.strength_exceeded else ""
        self.card_asteroid.set_value(
            "qdyn",
            f"{s.dyn_pressure_pa*1e-6:.2f} MPa{load_s}",
            "#f87171" if s.strength_exceeded else "#f8fafc",
        )
        self.card_asteroid.set_value("edep", f"{s.energy_dep_watts * 1e-9:7.2f} GW")

        self.card_kv.set_value("alt", f"{s.alt_m_km:7.2f} km", "#38bdf8")
        self.card_kv.set_value("speed", f"{s.speed_m_mps:.0f} m/s | M{s.kv_mach:.1f}")
        self.card_kv.set_value("mass", f"{s.kv_mass_kg:.0f} kg | {s.kv_q_dyn_pa*1e-3:.0f} kPa")
        self.card_kv.set_value("aoa", f"{s.kv_aoa_deg:.1f}° / {s.kv_max_aoa_deg:.1f}°")
        load_warn = s.kv_max_q_alpha_kpa_deg > self.cfg.vehicle.q_alpha_warn_kpa_deg
        self.card_kv.set_value(
            "qa", f"{s.kv_max_q_alpha_kpa_deg:.0f} kPa·deg" + ("  HIGH" if load_warn else ""),
            "#f87171" if load_warn else "#e2e8f0",
        )
        act_col = "#facc15" if s.a_limit_g > 0 and s.a_act_g >= 0.95 * s.a_limit_g else "#4ade80"
        infeas_s = " [!]" if s.last_cmd_infeasible else ""
        self.card_kv.set_value("acmd", f"{s.a_cmd_g:.1f}/{s.a_act_g:.1f} g{infeas_s}", "#f87171" if s.last_cmd_infeasible else act_col)
        self.card_kv.set_value("dv", f"{s.delta_v_act:.0f} / {s.delta_v_cmd:.0f} m/s")
        if self.cfg.vehicle.enforce_propellant_budget:
            p_txt = f"BURNOUT ({s.burnout_reason[:4]})" if s.engine_burnout else f"{s.propellant_remaining_kg:.1f} kg"
            self.card_kv.set_value("prop", p_txt, "#f87171" if s.engine_burnout else "#34d399")
        elif self.cfg.vehicle.mass_depletion_active:
            self.card_kv.set_value("prop", f"Unlim (-{s.propellant_consumed_kg:.0f}kg)", "#fbbf24")
        else:
            self.card_kv.set_value("prop", "Unlim (Const-m)", "#94a3b8")
        self.card_kv.set_value("dvmid", f"{s.dv_mid_rem:.1f} m/s" if s.is_midcourse else "CUTOFF")

        law_short = {"yanushevsky_cubic": "YANUSHEVSKY", "pn": "PN (3D)", "apn": "APN (3D)", "rendezvous": "RENDEZVOUS"}.get(s.law, s.law.upper())
        self.card_guidance.set_value("law", law_short, "#38bdf8")
        self.card_guidance.set_value("N", f"{s.N:.2f}")
        cubic = s.law == "yanushevsky_cubic" and not s.is_midcourse
        axial_cubic = cubic and s.axial_control
        self.card_guidance.set_value("N1", f"{s.N1:.2e}" if cubic or self.engine.is_rendezvous else "OFF")
        for key, gains, active in (("N2", s.n2_active, axial_cubic), ("N3", s.n3_active, cubic)):
            value = "[" + ",".join(f"{x:g}" for x in gains) + "]" if active else "OFF"
            self.card_guidance.set_value(key, value)
        if self.engine.is_rendezvous:
            self.card_guidance.set_value("k", f"k2={s.k2:.2f}, k3={s.k3:.3f}")
        else:
            self.card_guidance.set_value("k", f"k1={s.k1_active:.2f}" if axial_cubic else "OFF")
        self.card_guidance.set_value("los", f"{s.los_rate_radps:.2e} rad/s", "#c084fc")
        self.card_guidance.set_value("vcl", f"{s.closing_speed_mps:.0f}/{s.rel_speed_mps:.0f} m/s")

        self.card_ekf.set_value(
            "status",
            f"EKF · {self.cmb_sensor.itemText(self._sensor_index(self.engine.cfg))}" if s.ekf_enabled else "IDEAL TRUTH",
            "#f59e0b" if s.ekf_enabled else "#4ade80",
        )
        if s.ekf_enabled:
            if s.valid_obs_count == 0:
                trk_txt = f"NO_OBS ({s.coast_duration_s:.1f}s)"
                trk_col = "#fb923c"
            else:
                src_s = {
                    "ground_radar": "RDR", "radar_ir": "RDR+IR", "optical_lidar_seeker": "LIDAR",
                    "passive_ir_seeker": "IR", "isotropic_radar": "ISO", "range_dep_seeker": "SKR",
                }.get(s.last_obs_source, s.last_obs_source[:3].upper())
                age_ms = int(round(max(0.0, s.last_obs_age_s) * 1000.0))
                if s.ir_track_active:
                    ir_s = f"IR:{int(round(s.last_ir_age_s * 1000.0))}ms"
                elif s.passive_ir_obs_count > 0 and math.isfinite(s.last_ir_age_s):
                    ir_s = f"IR:{s.last_ir_age_s:.1f}s!"
                else:
                    ir_s = "IR:NO"
                trk_txt = f"{src_s} {age_ms}ms | {ir_s}"
                if s.ir_terminal_active:
                    cut_km = self.engine.cfg.ekf.radar_cutoff_range_m * 1e-3
                    trk_txt = f"IR-ONLY (<{cut_km:.0f}km) | {ir_s}"
                trk_col = "#4ade80" if s.ir_track_active else ("#38bdf8" if s.track_state == "CONFIRMED_TRACK" else ("#f87171" if s.track_state == "TRACK_LOST" else "#fbbf24"))
            self.card_ekf.set_value("track", trk_txt, trk_col)
        else:
            self.card_ekf.set_value("track", "IDEAL (NO SENSOR)", "#38bdf8")
        bsrc_s = "phys" if s.asteroid_beta_source == "physical_sphere" else f"Cd~{s.asteroid_cd_effective:.2f}"
        self.card_ekf.set_value("beta_true", f"{s.beta_true:.0f} ({bsrc_s})")
        if s.ekf_enabled:
            self.card_ekf.set_value("beta_hat", f"{s.beta_hat:.0f} ± {s.sigma_beta:.0f}")
            self.card_ekf.set_value("perr", f"{s.ekf_pos_err_m:.2f} m (±{s.ekf_sigma_pos_m:.1f})")
            self.card_ekf.set_value("verr", f"{s.ekf_vel_err_mps:.2f} m/s")
        else:
            self.card_ekf.set_value("beta_hat", f"{s.beta_true:.0f} (exact)")
            self.card_ekf.set_value("perr", "0.00 m")
            self.card_ekf.set_value("verr", "0.00 m/s")

    def _update_plots(self) -> None:
        sl = self.engine.get_strided_slice(max_points=800)
        n = self.engine.n_hist
        if n == 0:
            return

        t = self.engine.hist_t[sl]
        xt = self.engine.hist_x_t[sl]
        xm = self.engine.hist_x_m[sl]
        at = self.engine.hist_alt_t[sl]
        am = self.engine.hist_alt_m[sl]

        snap = self.engine.snapshot
        if snap.strength_exceeded and math.isfinite(snap.strength_exceeded_time_s):
            post_mask = t >= snap.strength_exceeded_time_s
            if np.any(post_mask):
                i_br = int(np.where(post_mask)[0][0])
                self.curve_alt_t.setData(xt[:i_br + 1], at[:i_br + 1])
                self.curve_alt_t_post.setData(xt[i_br:], at[i_br:])
            else:
                self.curve_alt_t.setData(xt, at)
                self.curve_alt_t_post.setData([], [])
        else:
            self.curve_alt_t.setData(xt, at)
            self.curve_alt_t_post.setData([], [])
        self.curve_alt_m.setData(xm, am)
        self.dot_alt_t.setData([float(self.engine.hist_x_t[n - 1])], [float(self.engine.hist_alt_t[n - 1])])
        self.dot_alt_m.setData([float(self.engine.hist_x_m[n - 1])], [float(self.engine.hist_alt_m[n - 1])])
        pip_alt_km = (float(np.linalg.norm(snap.r_pip)) - self.cfg.physics.r_earth) * 1e-3
        self.dot_alt_pip.setData([float(snap.r_pip[0]) * 1e-3], [pip_alt_km])

        self.curve_acmd.setData(t, self.engine.hist_a_cmd_g[sl])
        self.curve_limit.setData(t, self.engine.hist_a_limit_g[sl])
        self.curve_aact.setData(t, self.engine.hist_a_act_g[sl])

        vm = self.engine.hist_vm[sl]
        self.curve_vx.setData(t, vm[:, 0])
        self.curve_vy.setData(t, vm[:, 1])
        self.curve_vz.setData(t, vm[:, 2])

        self.curve_hunter_elev.setData(t, self.engine.hist_hunter_elev_deg[sl], connect="finite")
        self.curve_hunter_az.setData(t, self.engine.hist_hunter_az_deg[sl], connect="finite")

        self.curve_gimbal_pitch.setData(t, self.engine.hist_gimbal_pitch_deg[sl])
        self.curve_gimbal_yaw.setData(t, self.engine.hist_gimbal_yaw_deg[sl])

        los_log = np.log10(np.maximum(self.engine.hist_los_rate[sl], 1e-8))
        self.curve_los.setData(t, los_log)

        if self.engine.use_ekf:
            self.line_beta_true.setPos(snap.beta_true)
            bhat = self.engine.hist_beta_hat[sl]
            bsig = self.engine.hist_sigma_beta[sl]
            self.curve_beta.setData(t, bhat)
            self.curve_beta_hi.setData(t, bhat + bsig)
            self.curve_beta_lo.setData(t, np.maximum(0.0, bhat - bsig))
        else:
            self.curve_dv.setData(t, self.engine.hist_dv_act[sl])

    # ------------------------------------------------------------------
    # Background Benchmark & Export
    # ------------------------------------------------------------------
    def _run_benchmark_async(self) -> None:
        if self._bench_worker is not None and self._bench_worker.isRunning():
            return
        self.btn_bench.setEnabled(False)
        self.btn_bench.setText("⏳ Running Benchmark...")
        self.status_bar.showMessage("Running full PN / APN / Yanushevsky Cubic (Ideal & EKF) + Rendezvous benchmark...")
        self._bench_worker = BenchmarkWorker(self)
        self._bench_worker.finished_suite.connect(self._on_benchmark_done)
        self._bench_worker.failed.connect(self._on_benchmark_failed)
        self._bench_worker.start()

    def _on_benchmark_done(self, intercept_results: list[SimulationResult], rv_result: SimulationResult, obs_result: object) -> None:
        self._last_bench_data = (intercept_results, rv_result, obs_result)
        all_rows = intercept_results + [rv_result]
        self.tbl_bench.setRowCount(len(all_rows))
        for r_idx, res in enumerate(all_rows):
            vals = [
                res.label,
                f"{res.intercept_time_s:.3f}",
                f"{res.intercept_alt_km:.2f}",
                f"{res.miss_distance_m:.4f}",
                f"{res.closing_speed_mps:.1f}",
                f"{res.total_dv_cmd_mps:.1f}",
                f"{res.wall_time_s:.2f}",
            ]
            for c_idx, val in enumerate(vals):
                item = QTableWidgetItem(val)
                if c_idx > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if c_idx == 3 and res.miss_distance_m < 1.0:
                    item.setForeground(QColor("#4ade80"))
                self.tbl_bench.setItem(r_idx, c_idx, item)

        self.btn_bench.setEnabled(True)
        self.btn_bench.setText("⚡ Run All-Laws Benchmark")
        self.tabs.setCurrentIndex(1)
        self.status_bar.showMessage(f"Benchmark finished across {len(all_rows)} runs.")

    def _on_benchmark_failed(self, msg: str) -> None:
        self.btn_bench.setEnabled(True)
        self.btn_bench.setText("⚡ Run All-Laws Benchmark")
        QMessageBox.warning(self, "Benchmark Error", msg)

    def _export_active_run_plots(self) -> None:
        from plotting import export_single_run_figures

        res = self.engine.to_simulation_result()
        out_dir = Path("figures")
        paths = export_single_run_figures(res, output_dir=out_dir)
        self.status_bar.showMessage(f"Aktif koşu grafikleri kaydedildi ({len(paths)} dosya): {out_dir.resolve()}")

    def _export_benchmark_plots(self) -> None:
        from plotting import generate_all_figures

        if self._last_bench_data is None:
            intercept_results, rv_result, obs_result = run_benchmark_suite()
            self._last_bench_data = (intercept_results, rv_result, obs_result)
        else:
            intercept_results, rv_result, obs_result = self._last_bench_data

        out_dir = Path("figures")
        paths = generate_all_figures(intercept_results, rv_result, obs_result, output_dir=out_dir)
        self.status_bar.showMessage(f"Benchmark grafikleri kaydedildi ({len(paths)} dosya): {out_dir.resolve()}")


def main() -> None:
    app = QApplication(sys.argv)
    app.setStyleSheet(DARK_QSS)
    win = AsteroidHunterWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
