# Relativity Studio

Non-linear GPU ray tracer and relativistic celestial renderer built from scratch in C++20 and OpenGL 4.6 Compute Shaders for **Advanced Computer Graphics (Fall 2026) — Topic 4 (ProjectX)**.

## Overview

Relativity Studio simulates curved null-geodesic light propagation and relativistic radiative transfer in strong gravitational fields, supporting both an **Interactive Viewport Mode** ($\ge 30\text{ fps}$ at 1080p on RTX 5060 Laptop GPU) and a **High-Fidelity Offline / Multi-sample Rendering Mode**.

### Planned Capabilities
- **Spacetime Metrics & Numerical Integrators:** Schwarzschild (RK4), Kerr spinning black hole (frame-dragging & D-shaped shadow), adaptive step-size solvers (RKF45 / Cash-Karp), and Morris-Thorne / Ellis traversable wormhole.
- **Radiative Transfer & Participating Media:** HDR equirectangular skybox, planar equatorial disk, Lorentz-invariant $I_{\text{obs}} = g^4 I_{\text{emit}}$ Doppler beaming & gravitational redshift, continuous 380–780 nm blackbody spectral pipeline (CIE 1931 XYZ $\to$ sRGB), and heterogeneous 3D volumetric accretion disk.
- **Acceleration & Benchmarking:** GPU parallel compute pipeline, Early Ray Termination, Weak-field Leapfrog, 3D Occupancy Grid empty-space skipping, and automated `GL_TIMESTAMP` + end-to-end FPS ablation verification.
- **Relativistic Kinematics, Diagnostics & Post-Processing:** 6-DOF / Orbit camera, moving observer relativistic aberration ($\boldsymbol{\beta} = \mathbf{v}/c$), live parameter updates, step-count & $g$-factor false-color diagnostic views, ACES tone mapping, and physically motivated Bloom.

## Tech Stack
- **Language / Build:** C++20, CMake (3.24+), Ninja / MSVC
- **Graphics & Compute:** OpenGL 4.6 Core (Compute Shaders), GLAD
- **Windowing / UI / Math / I/O:** GLFW, Dear ImGui, GLM, stb_image / stb_image_write
- **Verification:** Header-only C++ `double`-precision geodesic reference + Python plotting scripts

## Repository Status
Initialized repository structure (`README.md`, `.gitignore`). Core rendering pipeline and Milestone 1 scaffolding upcoming.
