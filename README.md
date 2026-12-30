# Project Armageddon

**High-fidelity 3D planetary-defense & orbital/atmospheric guidance simulator** modeling the launch, midcourse boost, sensor fusion, and terminal optical interception of an incoming Earth-bound asteroid by the **Asteroid Hunter** spacecraft.

Built in Python with an allocation-free scalar coupled RK4 physics engine, a 7-state Zarchan Extended Kalman Filter (EKF) with delayed measurement retrodiction, a `512 × 480` staring IR seeker on a 2-axis mechanical gimbal, and a real-time 60 FPS PyQt6 3D interactive mission cockpit.

---

## Live Simulation Demo

### Full 3D Mission Cockpit & Real-Time Telemetry
Live 60 FPS PyQt6 cockpit capturing launch, midcourse guidance, **25 km Radar → IR-Only handover**, real-time `pyqtgraph` telemetry plots, and terminal physical contact (`MIN SEP: 3.000 m @ 11.49 km`):

![Full 3D Mission Cockpit & Real-Time Telemetry](assets/demo_mission_cockpit.gif)

### 25 km Radar → IR-Only Handover & `512 × 480` Seeker Terminal Lock
Close-up of the 3D orbital viewport and live `512 × 480` (`155 µrad` IFOV, `4.55° × 4.26°` FOV) MWIR focal-plane array during autonomous gimbal + FPA pixel-centroid terminal homing through impact:

![25 km Radar-to-IR Handover & 512x480 Seeker Lock](assets/demo_ir_seeker_terminal.gif)

---

## Key Features

### 1. Guidance, Navigation & Control (GNC)
- **Midcourse Steering:** Universal-variable and drag-aware Levenberg–Marquardt shooting **Lambert** solvers with Predicted Intercept Point (`PREDICT + LAMBERT`) and velocity-to-be-gained cutoff.
- **Terminal & Rendezvous Guidance Laws:**
  - **3D Proportional Navigation (`PN`)**
  - **3D Augmented Proportional Navigation (`APN`)** with differential gravity/drag cancellation
  - **Yanushevsky 3D Lyapunov Cubic Guidance** (`cartesian_component` and $SO(3)$-invariant `vector_norm` formulations)
  - **Conditional Soft-Capture Rendezvous** (fictitious standoff target guidance)
- **Flight Computer Architecture:** Decoupled `100 Hz` fixed-rate flight computer (`guidance_dt = 0.01 s`) with adaptive RK4 sub-stepping down to `1e-4 s` near closest approach and exact Hermite sub-step contact/ground event detection.

### 2. Multi-Sensor Estimation & 25 km Radar → IR-Only Handover
- **7-State Ballistic EKF (`BallisticEKF`):** Estimates 3D position, 3D velocity, and unknown asteroid ballistic coefficient $\beta$ with exact analytical Jacobians (including Earth rotation and 11 km jet-stream wind) and rolling-buffer **delayed measurement retrodiction**.
- **Radar + Passive IR Architecture (Default Startup):**
  - **Range > 25 km:** Ground radar 3D fixes fuse simultaneously with onboard passive IR bearings (`radar_ir`).
  - **Range ≤ 25 km:** Ground radar is permanently cut off (`IR-ONLY (<25km)`), transitioning seamlessly to **100% onboard IR-only terminal homing**.
- **Closed-Loop Gimbal + FPA Pixel Guidance:**
  - Single fixed-FOV staring EO/IR seeker: **`512 × 480` FPA**, fixed **`155 µrad` IFOV** (`4.55° × 4.26°` FOV), MWIR (`3–5 µm`) / LWIR (`8–12 µm`) Planck radiometry, finite full-well (`10⁷ e⁻`) auto-exposure gating, aerodynamic dome heating, and trailing thermal wake bias.
  - **2-Axis Mechanical Gimbal:** Pitch **`±70°`**, Yaw **`±50°`** Field of Regard (`90 °/s`, `900 °/s²` trapezoidal braking).
  - Passive IR bearings and the `100 Hz` **`OpticalLosTracker`** reconstruct the ECI line-of-sight and LOS rate **strictly from the gimbal pitch/yaw angles and discrete `512 × 480` FPA pixel centroid `(u, v)`**—no ground-truth target leakage.

### 3. Coupled Physics & Flight Dynamics Engine
- **Environment:** 3D Newtonian Earth gravitation, layered **US Standard Atmosphere 1976 (US76)** & exponential models, Earth rotation (`ECEF → ECI`), and altitude-dependent jet-stream wind.
- **Asteroid Entry Physics:** Gray-body radiative equilibrium, aerodynamic energy deposition, thermal mass ablation, and dynamic-pressure structural load tracking.
- **Hunter Vehicle Dynamics:**
  - `force_mass` (Tsiolkovsky propellant depletion + exact sub-step burnout bisection) and `ideal_accel` propulsion modes, 3rd-order TVC flight-control dynamics (`τ = 0.1 s`, `ω_m = 20 rad/s`, `ζ = 0.7`), 12° TVC gimbal cone & slew-rate constraints, and pad normal-reaction / rail-angle launch (`90°`, `45°`, `0°`).
  - Low-compute ($O(1)$ scalar) optional extensions: analytical Mach-dependent wave drag $C_{D0}(M)$ & $C_{N\alpha}(M)$, altitude-dependent nozzle pressure thrust & $I_{\text{sp}}(h)$, 2-stage booster separation with structural $g$-caps, dynamic-pressure hybrid aero+DACS maneuver envelope with induced-drag bleed, and zero-extra-state tail-controlled RHP zero dynamics.

### 4. Interactive 60 FPS Cockpit & Telemetry
- **3D Orbital Mission Viewport (`viewport_3d.py`):** Interactive orbit/zoom/pan camera presets, click-to-place sea-level launch pad, live asteroid fireball glow, exhaust plume, and embedded live `512 × 480` EO/IR thermal detector PiP (`IRON` / `WHOT` / `NVG` palettes).
- **Real-Time Telemetry Plots (`gui.py`):** 7 live `pyqtgraph` charts—Altitude vs. Downrange, Acceleration Cmd vs. Act, **3-Axis Velocity (`Vx, Vy, Vz`)**, **Hunter Elevation & Azimuth**, **Gimbal Pitch & Yaw (with `±70°/±50°` FOR bounds)**, Log10 LOS Rate, and EKF $\hat{\beta}(t)$ / Cumulative $\Delta V$.

---

## Project Structure

| File | Description |
|---|---|
| `gui.py` | Real-time PyQt6 interactive mission cockpit, live parameter controls & telemetry plots |
| `viewport_3d.py` | 3D orbital mission renderer (`OrbitalViewport3D`) & EO/IR seeker PiP overlay |
| `realtime_engine.py` | Frame-rate-independent real-time simulation engine (`RealtimeSimEngine`) |
| `simulate.py` | Headless batch simulation runner & multi-law benchmark suite |
| `physics.py` | Scalar allocation-free coupled RK4 integrator, US76 atmosphere, ablation & event detection |
| `guidance.py` | 3D PN, APN, Yanushevsky Lyapunov Cubic, Conditional Rendezvous & Lambert solvers |
| `estimation.py` | 7-state retrodictive EKF, 2-axis gimbal, FPA pixel-centroid LOS reconstruction & `OpticalLosTracker` |
| `infrared.py` | Planck MWIR/LWIR radiometry, slant-path atmospheric extinction, dome heating & SNR model |
| `focal_plane.py` | High-FPS `float32` + ROI-Gaussian `512 × 480` FPA thermal frame renderer |
| `vehicle.py` | `HunterVehicleDynamics` propulsion, 2-stage separation, TVC limits & burnout management |
| `config.py` | Dataclass configurations & scenario builders (`sea_level`, `upper_atmo`, `rendezvous`) |
| `monte_carlo.py` | Randomized Monte Carlo dispersion analysis |
| `plotting.py` | Publication-quality Matplotlib figure exporter |
| `test_simulator.py` | Comprehensive 67-test physics, GNC, sensor-fusion & realism verification suite |

---

## Quick Start

Requires **Python >= 3.10**.

```bash
git clone https://github.com/obenozkann/Project-Armageddon.git
cd Project-Armageddon

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Run the Interactive GUI
```bash
python gui.py
```

### Run Headless Benchmarks or Verification Suite
```bash
python simulate.py
python -B -u test_simulator.py
```
