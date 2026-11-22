# Relativity Studio

Original GPU-accelerated non-linear geodesic ray tracer and relativistic celestial renderer built from scratch in **C++20** and **OpenGL 4.6 Core Compute Shaders** for *Advanced Computer Graphics (Fall 2026) — Topic 4 (ProjectX)*.

---

## Implemented Features (Basic Baseline + All 22 Optional Points)

- **Part 1 — Curved Null-Geodesic Solvers (Basic + 7 pts):**
  - Explicit **RK4** and adaptive **Cash-Karp 4(5)** numerical integrators (`shaders/integrators.glsl`, mirrored in header-only `float`/`double` C++ reference `src/physics/geodesic_reference.hpp`).
  - **Schwarzschild Metric** (3D singularity-free geodesic ODE), **Kerr Spinning Black Hole** (`3 pts`, singularity-free $S^2$-Carter formulation reproducing frame-dragging & D-shaped shadow deformation), and **Morris-Thorne / Ellis Traversable Wormhole** (`2 pts`, radial $l$-coordinate across throat radius $b_0$ imaging two asymptotic universes).
- **Part 2 — Radiative Transfer & Participating Media (Basic + 7 pts):**
  - Equirectangular HDR skybox sampling (`.hdr` loader + procedural dual-universe fallback) and planar equatorial accretion disk.
  - **Relativistic Invariant Radiative Transfer** (`3 pts`): $I_{\text{obs}} = g^4 I_{\text{emit}}$ coupling Keplerian velocity Doppler boosting with gravitational redshift.
  - **Continuous Spectral Blackbody Pipeline** (`2 pts`): 380–780 nm Planck radiation $\times$ CIE 1931 CMFs $\to$ linear sRGB (`512x1` log-spaced GPU LUT for real-time presets + 32-bin direct spectral integration for offline mode, `src/physics/SpectrumLUT.cpp`).
  - **Heterogeneous 3D Volumetric Accretion Disk** (`2 pts`): `128x32x128` Keplerian-sheared fBM density volume (`GL_R16F`) marched with height-normalized Beer-Lambert emission/absorption (`src/physics/VolumeGenerator.cpp`).
- **Part 3 — Acceleration & Dual Profiling (Basic + 2 pts):**
  - Early Ray Termination (`r <= r_trap`, escape sphere, opacity saturation), **Weak-field Leapfrog** (Velocity-Verlet incoming macro-stepping + closed-form 1st-order Born analytical exit), and **`32x16x32` Conservative Chebyshev 3D Occupancy Grid** empty-space skipping.
  - Ring-buffered `GL_TIME_ELAPSED` GPU kernel timer + full-viewport end-to-end FPS telemetry.
- **Part 4 — Relativistic Kinematics, Live Controls & Diagnostics (Basic + 4 pts):**
  - 6-DOF Free-Flight & Orbit camera navigation (`WASD+QE`, drag, scroll wheel), live physics UI (`Dear ImGui`), calibrated **Step-count Heatmap**, **Ray Direction RGB**, and **$g$-Factor Redshift Map** (`2 pts`), plus **Moving Observer Relativistic Aberration** & headlight brightening for $\boldsymbol{\beta} = \mathbf{v}/c$ (`2 pts`).
- **Part 5 — Post-Processing & Offline Sequence Export (Basic + 2 pts):**
  - High-dynamic-range **ACES Filmic** tone mapping, **5-Mip Physical HDR Bloom** (`shaders/bloom.comp`: soft-knee prefilter + Karis firefly suppression + 13-tap Jimenez downsample + progressive `3x3` tent upsample), Halton `(2,3)` static multi-frame accumulation, `.png`/`.hdr` export, and Catmull-Rom keyframed sequence exporter (`src/renderer/SequenceExporter.cpp`).

---

## Build Instructions (CMake + MSVC / Visual Studio 2022)

```powershell
# Configure (pass -DFETCHCONTENT_FULLY_DISCONNECTED=ON once dependencies are cached in build/_deps)
cmake -S Project/relativity-studio -B Project/relativity-studio/build

# Build Release executable (copies shaders/ and assets/ alongside the binary)
cmake --build Project/relativity-studio/build --config Release -j
```

Launch interactive viewer:

```powershell
cd Project/relativity-studio
.\build\Release\relativity_studio.exe
```

### Runtime Presets & Controls
- **Presets:** `Dev-iGPU (0.5x)` (smooth local laptop iteration), `Realtime-1080p (1.0x)` (targeting $\ge 30\text{ fps}$ on **NVIDIA GeForce RTX 5060 Laptop GPU**), `Offline-HQ (Accum)` (`16–256 SPP` + direct 32-bin spectral integration).
- **Controls:** `WASD` + `Q`/`E` (or `Space`/`Ctrl`) movement, Right-drag (or Left-drag in Orbit) rotate, `Scroll` zoom/FOV, `Shift` boost, `R` GLSL hot-reload, `F1` toggle UI.

---

## Automated Verification & Report Figure Generation

All quantitative accuracy, convergence, conservation-drift, ablation, and offline sequence checks are built directly into the binary:

```powershell
cd Project/relativity-studio

# Individual milestone checks:
.\build\Release\relativity_studio.exe --smoke-test
.\build\Release\relativity_studio.exe --verify-m1
.\build\Release\relativity_studio.exe --verify-m2
.\build\Release\relativity_studio.exe --verify-m3
.\build\Release\relativity_studio.exe --verify-m4
.\build\Release\relativity_studio.exe --verify-m5

# Unified full suite (runs M1-M5 sequentially and writes exports/verify_all/summary.json & verification_report.md):
.\build\Release\relativity_studio.exe --verify

# Generate vector SVG + PNG ablation plots and 1920x1080 showcase/diagnostic collages in exports/verify_all/:
python scripts/generate_report_figures.py
```

### Benchmarking on RTX 5060 (Target Hardware Baseline)
1. Plug in the laptop and switch Windows/GPU to **High Performance** mode.
2. Run `.\build\Release\relativity_studio.exe --verify` to record hardware `GL_TIME_ELAPSED` kernel ms, `1920x1080` V-Sync-OFF viewport FPS, and full CSV tables into `exports/verify_all/`, `exports/verify_m2/m2_solver_comparison.csv`, `exports/verify_m4/m4_ablation.csv`, and `exports/verify_m5/m5_bloom_perf.csv`.
3. Optionally run `ffmpeg -y -framerate 30 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 demo.mp4` inside `exports/verify_m5/seq_kerr/` or `seq_wormhole/` (instructions saved in `encode_mp4.txt`).
