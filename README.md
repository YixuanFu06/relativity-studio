# Relativity Studio

**Relativity Studio** is a GPU-accelerated non-linear general-relativistic ray tracer and physically based celestial renderer built from scratch in **C++20** and **OpenGL 4.6 Core Compute Shaders**. It simulates null geodesics across curved spacetimes, relativistic radiative transfer in 3D volumetric accretion disks, observer velocity aberration, and HDR optical post-processing at interactive frame rates.

---

## Visual Showcase

### Kerr Spinning Black Hole ($a/M = 0.99$, Volumetric Disk & Relativistic Beaming)

https://github.com/user-attachments/assets/13196577-5ab0-47e5-a155-4c0ba23777cb

### Morris-Thorne Traversable Wormhole (Dual-Universe 4K HDR Lensing)

https://github.com/user-attachments/assets/3853e4ef-82a6-4cc9-bc84-6cee0bfa2925

---

## Key Capabilities & Architecture

- **Spacetime Metrics & Geodesic Solvers** (`shaders/metrics.glsl`, `shaders/integrators.glsl`)
  - **Metrics:** Flat Minkowski, 3D Cartesian **Schwarzschild**, singularity-free $S^2$-Carter **Kerr** spinning black hole (reproducing frame-dragging and asymmetric D-shaped shadow contours), and **Morris-Thorne / Ellis** traversable wormhole imaging two distinct asymptotic 4K HDR universes.
  - **Integrators:** Explicit fixed-step **RK4** and adaptive **Cash-Karp 4(5)** solvers, paired with a header-only `float`/`double` CPU reference implementation (`src/physics/geodesic_reference.hpp`) for conservation and accuracy validation.
- **Relativistic Radiative Transfer & 3D Volumetric Disk** (`shaders/shading.glsl`, `src/physics/VolumeGenerator.cpp`, `src/physics/SpectrumLUT.cpp`)
  - **Invariant Radiative Transfer:** Computes $I_{\text{obs}} = g^4 I_{\text{emit}}$ coupling orbital Doppler beaming with gravitational redshift.
  - **Continuous Spectral Blackbody Pipeline:** Integrates 380–780 nm Planck radiation against CIE 1931 color matching functions to linear sRGB (`512x1` log-spaced GPU LUT for real-time presets and 32-bin direct spectral integration for offline rendering).
  - **Heterogeneous 3D Volumetric Disk:** Pre-generated `128x32x128` `GL_R16F` turbulence volume combined with dual-phase Keplerian shear flow, `3+1` octave procedural wisps, and height-normalized Beer-Lambert emission/absorption marching (plus an analytical planar thin-disk mode).
- **Empty-Space Acceleration & GPU Profiling** (`shaders/integrators.glsl`, `src/core/GpuResources.cpp`)
  - Multi-stage optimization combining **Early Ray Termination** ($r \le r_{\text{trap}}$, escape sphere, opacity saturation), **Weak-Field Velocity-Verlet Leapfrog** (with analytical 1st-order Born asymptotic exit), and a **`32x16x32` Conservative 3D Chebyshev Occupancy Grid**.
  - Ring-buffered `GL_TIME_ELAPSED` GPU compute kernel timing alongside full-viewport frame telemetry.
- **Interactive Camera, Relativistic Kinematics & Diagnostics** (`src/core/Camera.cpp`, `shaders/raymarch.comp`, `shaders/common.glsl`)
  - **6-DOF Free-Flight** and **Orbit** camera navigation with live **Moving Observer Relativistic Aberration** & headlight beaming ($\boldsymbol{\beta} = \mathbf{v}/c$).
  - Real-time diagnostic views: **Step-count Heatmap**, **Ray Direction RGB**, and **$g$-Factor Redshift Map**.
- **HDR Post-Processing & Sequence Exporter** (`shaders/bloom.comp`, `shaders/tonemap_present.frag`, `src/renderer/SequenceExporter.cpp`)
  - **ACES Filmic** tone mapping, **5-Mip Physical HDR Bloom** (soft-knee prefilter, Karis firefly suppression, 13-tap Jimenez downsample, `3x3` tent upsample), Halton `(2,3)` static progressive accumulation, `.png`/`.hdr` frame export, and Catmull-Rom keyframed camera flyby sequences.

---

## Project Structure

```text
relativity-studio/
├── assets/                 # 4K equirectangular HDR skyboxes (universe_a.hdr, universe_b.hdr)
├── scripts/                # Evaluation, figure generation, CUDA build & local web preview scripts
├── shaders/                # OpenGL 4.6 compute & post-processing GLSL shaders
│   ├── raymarch.comp       # Primary ray generation, dispatch kernel & progressive accumulation
│   ├── metrics.glsl        # Schwarzschild, Wormhole & S^2-Carter Kerr RHS formulations
│   ├── integrators.glsl    # RK4, Cash-Karp 4(5), weak-field leapfrog & early-termination logic
│   ├── shading.glsl        # HDR skybox, CIE blackbody transfer & 3D volumetric disk marching
│   ├── bloom.comp          # 5-level Jimenez 13-tap downsample + 3x3 tent upsample HDR bloom
│   ├── common.glsl         # UBO definitions, Halton sequence, aberration & ACES Filmic helpers
│   └── tonemap_present.frag
├── src/
│   ├── core/               # Camera (Orbit / Free-Flight), ShaderManager, GpuResources
│   ├── physics/            # CPU double geodesic reference, SpectrumLUT, VolumeGenerator
│   ├── renderer/           # RenderPipeline & Catmull-Rom SequenceExporter
│   ├── verification/       # Built-in quantitative regression & ablation suite
│   ├── cuda/               # Optional standalone CUDA geodesic kernel module
│   └── main.cpp            # GLFW/GLAD/ImGui entry point & CLI dispatch
└── web/                    # Lightweight standalone WebGL2 interactive preview (web/index.html)
```

---

## Build & Quick Start

### Prerequisites
- **C++20** compiler (MSVC / Visual Studio 2022 on Windows, or GCC/Clang on Linux/WSL2)
- **CMake >= 3.24**
- **OpenGL 4.6** capable GPU & drivers
- Dependencies (`glfw 3.4`, `glm 1.0.1`, `glad 2.0.8`, `imgui v1.91.5`, `stb`) are fetched automatically via CMake `FetchContent`.

### Build (Windows PowerShell)

```powershell
cmake -S . -B build
cmake --build build --config Release --parallel
.\build\Release\relativity_studio.exe
```

### Build (Linux / WSL2)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j
./build/relativity_studio
```

> Once `FetchContent` dependencies are cached under `build/_deps`, you can pass `-DFETCHCONTENT_FULLY_DISCONNECTED=ON` for offline reconfigures.

---

## Controls & Presets

- **Performance Presets:** `Fast (0.5x)`, `Balanced (0.75x)`, `Ultra (1.0x)` (real-time 1080p target), and `Offline-HQ (Accum)` (progressive multi-sample accumulation + direct 32-bin CIE spectral integration).
- **Navigation:**
  - `Right-Drag` (or `Left-Drag` in Orbit mode): Rotate camera
  - `Scroll Wheel`: Orbit distance / Free-Flight FOV zoom
  - `WASD` + `Q`/`E` (or `Space`/`Ctrl`): Move (`Shift` for 3x boost)
  - `R`: Hot-reload GLSL compute & fragment shaders
  - `F1`: Toggle ImGui HUD overlay

---

## CLI Usage & Automated Verification

All smoke checks, numerical accuracy tests, performance ablations, and offline sequence exports are built into the executable:

```bash
# Quick 1080p GPU dispatch + 4-SPP PNG/HDR smoke test
./build/relativity_studio --smoke-test

# Full verification suite (CPU invariants, convergence, Kerr asymmetry, 1080p ablation, Bloom)
./build/relativity_studio --verify

# Run individual verification stages
./build/relativity_studio --verify-m1   # Camera, HDR skybox, ACES & accumulation
./build/relativity_studio --verify-m2   # Schwarzschild RK4/Cash-Karp & Wormhole
./build/relativity_studio --verify-m3   # Kerr S^2-Carter, g^4 beaming, spectral LUT & aberration
./build/relativity_studio --verify-m4   # 3D volumetric disk convergence & 4-stage ablation
./build/relativity_studio --verify-m5   # Physical Bloom & offline camera sequences

# Export 1080p HDR/PNG stills and offline flyby frame sequences
./build/relativity_studio --export-sequences --seq-preset all --seq-frames 120 --seq-spp 32 --seq-width 1280 --seq-height 720
```

Additional helper scripts in `scripts/`:
- `python scripts/generate_report_figures.py` — Generates SVG/PNG ablation charts and collages from `--verify` outputs.
- `python scripts/run_final_eval.py` — End-to-end automated build, benchmark, figure generation, and MP4 encoding runner.
- `python scripts/serve_web.py` — Serves the lightweight `web/index.html` WebGL2 preview locally.
