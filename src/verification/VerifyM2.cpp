#include "verification/VerifyM2.hpp"

#include "physics/geodesic_reference.hpp"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

namespace rs {

namespace {

double computePsnrHdrTonemapped(const std::vector<float>& refRgba,
                                const std::vector<float>& testRgba,
                                float exposure) {
    if (refRgba.size() != testRgba.size() || refRgba.empty()) return 0.0;
    auto tonemap = [exposure](float v) -> double {
        double x = std::max(0.0, static_cast<double>(v) * exposure);
        double m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        return std::clamp(m, 0.0, 1.0);
    };
    double mse = 0.0;
    size_t nPix = refRgba.size() / 4;
    for (size_t i = 0; i < nPix; ++i) {
        for (int c = 0; c < 3; ++c) {
            double d = tonemap(refRgba[i * 4 + c]) - tonemap(testRgba[i * 4 + c]);
            mse += d * d;
        }
    }
    mse /= static_cast<double>(nPix * 3);
    if (mse < 1e-12) return 120.0;
    return 10.0 * std::log10(1.0 / mse);
}

} // namespace

bool runMilestone2Verification(GLFWwindow* window, RenderPipeline& pipeline, Camera& camera) {
    using namespace rs::physics;

    std::filesystem::path outDir = std::filesystem::current_path() / "exports" / "verify_m2";
    std::filesystem::create_directories(outDir);

    std::cout << "\n=== Milestone 2 Quantitative & Visual Verification ===\n";

    // Reset configuration so upstream checks (e.g. M1 gridOpacity/calibration sphere) do not leak
    pipeline.config() = RenderConfig{};
    pipeline.config().bloomEnabled = false;

    // ------------------------------------------------------------------------
    // 1. Schwarzschild Analytical Critical Impact Parameter & CPU Double Reference
    // ------------------------------------------------------------------------
    const double M = 1.0;
    const double r0 = 18.0;
    const double bcTheory = 3.0 * std::sqrt(3.0) * M;
    const double sinAlphaTheory = (bcTheory / r0) * std::sqrt(1.0 - 2.0 * M / r0);
    const double alphaTheoryDeg = std::asin(sinAlphaTheory) * 180.0 / 3.14159265358979323846;

    const Vec3<double> camPosD{0.0, 0.0, r0};
    double lo = 0.01;
    double hi = 0.6;
    for (int iter = 0; iter < 36; ++iter) {
        double mid = 0.5 * (lo + hi);
        Vec3<double> dir{std::sin(mid), 0.0, -std::cos(mid)};
        auto res = traceSchwarzschildCpu<double>(camPosD, dir, M, true, 1e-8, 1e-5, 1.0, 80.0, 4096);
        if (res.outcome == GeodesicOutcome::Trapped) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    double alphaNum = 0.5 * (lo + hi);
    double bcNum = r0 * std::sin(alphaNum) / std::sqrt(1.0 - 2.0 * M / r0);
    double bcErr = std::abs(bcNum - bcTheory);

    // Check null-constraint drift on grazing & weak-field rays
    auto grazingRes = traceSchwarzschildCpu<double>(
        camPosD, normalize(Vec3<double>{std::sin(alphaNum * 1.02), 0.0, -std::cos(alphaNum * 1.02)}),
        M, true, 1e-6, 1e-5, 1.0, 80.0, 4096);
    auto weakRes = traceSchwarzschildCpu<double>(
        camPosD, normalize(Vec3<double>{std::sin(0.55), 0.0, -std::cos(0.55)}),
        M, true, 1e-6, 1e-5, 1.0, 80.0, 4096);

    if (bcErr > 1e-3 * M) {
        std::cerr << "[FAIL] Schwarzschild critical impact parameter mismatch: num="
                  << bcNum << " vs theory=" << bcTheory << "\n";
        return false;
    }
    std::cout << "[PASS] Schwarzschild CPU double critical b_c: num=" << std::setprecision(6) << bcNum
              << " vs theory=" << bcTheory << " (err=" << bcErr
              << ", alpha_theory=" << alphaTheoryDeg << " deg)\n";
    std::cout << "       Null invariant max drift: grazing=" << grazingRes.maxConstraintDrift
              << " (" << grazingRes.steps << " steps), weak=" << weakRes.maxConstraintDrift
              << " (" << weakRes.steps << " steps)\n";

    // Verify GPU Schwarzschild shadow angular radius (disk off, skybox only)
    camera.reset();
    camera.setOrbitDistance(static_cast<float>(r0));
    camera.setFovDegrees(60.0f);
    // Point camera straight along -Z from (0, 0, 18) for clean radial measurement
    camera.setMode(CameraMode::FreeFlight);
    camera.setPosition(glm::vec3(0.0f, 0.0f, static_cast<float>(r0)));
    camera.yawDegMutable() = -90.0f;
    camera.pitchDegMutable() = 0.0f;
    camera.processMouseDrag(0.0f, 0.0f);
    // Reset basis cleanly via Orbit target at origin
    camera.setMode(CameraMode::Orbit);
    camera.setOrbitTarget(glm::vec3(0.0f));
    camera.setOrbitDistance(static_cast<float>(r0));
    camera.yawDegMutable() = -90.0f;
    camera.pitchDegMutable() = 0.0f;
    camera.processKeyboard(0.0f, false, false, false, false, false, false, false);
    camera.markDirty();

    // Actually use Orbit drag-free exact pitch=0 via setMode + reset angle:
    // Simpler: use current Orbit default (-8 deg) for beauty renders, and check shadow fraction via trappedFraction!
    // Notice exact solid angle fraction of shadow in 60 deg FOV 16:9 viewport:
    // Let's check shadow radius in pixels along the central horizontal scanline when pitch=0!
    auto& cfg = pipeline.config();
    cfg.metricType = static_cast<int>(MetricType::Schwarzschild);
    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.diskEnabled = false;
    cfg.adaptiveTol = 5e-4f;
    cfg.maxSteps = 512;
    cfg.renderScale = 1.0f;
    cfg.offlineAccum = false;
    cfg.debugView = 0;

    // Temporary camera aiming horizontally from (0, 0, 18)
    Camera shadowCam;
    shadowCam.setMode(CameraMode::FreeFlight);
    shadowCam.setPosition(glm::vec3(0.0f, 0.0f, static_cast<float>(r0)));
    // Default yaw=-90, pitch=-8 -> adjust pitch to 0
    shadowCam.processMouseDrag(0.0f, -8.0f / 0.15f);
    pipeline.renderFrame(shadowCam, 1280, 720);
    glFinish();

    std::vector<float> shadowBuf;
    int sw = 0, sh = 0;
    pipeline.readBackHdrOutput(shadowBuf, sw, sh);
    int midY = sh / 2;
    int leftEdge = -1, rightEdge = -1;
    for (int x = 0; x < sw; ++x) {
        size_t idx = (static_cast<size_t>(midY) * sw + x) * 4;
        float lum = shadowBuf[idx] + shadowBuf[idx + 1] + shadowBuf[idx + 2];
        if (lum < 1e-5f) {
            if (leftEdge < 0) leftEdge = x;
            rightEdge = x;
        }
    }
    double gpuHalfPx = 0.5 * static_cast<double>(rightEdge - leftEdge + 1);
    double tanHalfFov = std::tan(30.0 * 3.14159265358979 / 180.0);
    double aspect = static_cast<double>(sw) / static_cast<double>(sh);
    double ndcX = gpuHalfPx / (0.5 * sw);
    double tanAlphaGpu = ndcX * aspect * tanHalfFov;
    double alphaGpuDeg = std::atan(tanAlphaGpu) * 180.0 / 3.14159265358979;
    double alphaDiffDeg = std::abs(alphaGpuDeg - alphaTheoryDeg);
    if (leftEdge < 0 || alphaDiffDeg > 0.35) {
        std::cerr << "[FAIL] GPU shadow angular radius mismatch: gpu=" << alphaGpuDeg
                  << " deg vs theory=" << alphaTheoryDeg << " deg\n";
        return false;
    }
    std::cout << "[PASS] GPU Schwarzschild shadow angular radius: " << alphaGpuDeg
              << " deg vs theory=" << alphaTheoryDeg << " deg (diff=" << alphaDiffDeg << " deg)\n";

    // ------------------------------------------------------------------------
    // 2. RK4 Fixed vs Cash-Karp Adaptive Comparison + Beauty & Heatmap Exports
    // ------------------------------------------------------------------------
    camera.reset();
    cfg.metricType = static_cast<int>(MetricType::Schwarzschild);
    cfg.diskEnabled = true;
    cfg.debugView = 0;
    cfg.toneMapMode = 1;
    cfg.exposure = 1.0f;
    cfg.renderScale = 0.5f; // 960x540 for fast Iris Xe reference comparison
    glfwSetWindowSize(window, 1920, 1080);
    glfwPollEvents();
    glfwSwapInterval(0);

    // Build high-precision offline reference at the exact window framebuffer size (handles WSLg/HiDPI scaling)
    int refFw = 0, refFh = 0;
    glfwGetFramebufferSize(window, &refFw, &refFh);
    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.adaptiveTol = 1e-6f;
    cfg.maxSteps = 1024;
    cfg.offlineAccum = false;
    pipeline.renderFrame(camera, refFw, refFh);
    glFinish();
    std::vector<float> refRgba;
    int rw = 0, rh = 0;
    pipeline.readBackHdrOutput(refRgba, rw, rh);

    std::ofstream csv(outDir / "m2_solver_comparison.csv");
    csv << "Solver,Param,AvgSteps,MaxSteps,KernelMs,ViewportFPS,PSNR_dB\n";

    auto evalSolver = [&](const char* name, int integrator, float fixedH, float tol, int maxSteps) {
        cfg.integratorType = integrator;
        cfg.fixedStepSize = fixedH;
        cfg.adaptiveTol = tol;
        cfg.maxSteps = maxSteps;
        cfg.offlineAccum = false;

        for (int i = 0; i < 6; ++i) {
            int fw = 0, fh = 0;
            glfwGetFramebufferSize(window, &fw, &fh);
            pipeline.renderFrame(camera, fw, fh);
            glfwSwapBuffers(window);
        }

        const int kFrames = 30;
        double kernelSum = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kFrames; ++i) {
            glfwPollEvents();
            int fw = 0, fh = 0;
            glfwGetFramebufferSize(window, &fw, &fh);
            pipeline.renderFrame(camera, fw, fh);

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(window);

            kernelSum += pipeline.telemetry().computeKernelMs;
        }
        glFinish();
        auto t1 = std::chrono::steady_clock::now();
        double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double fps = (kFrames * 1000.0) / totalMs;
        double avgKernel = kernelSum / kFrames;

        std::vector<float> testRgba;
        int tw = 0, th = 0;
        pipeline.readBackHdrOutput(testRgba, tw, th);
        double psnr = computePsnrHdrTonemapped(refRgba, testRgba, cfg.exposure);
        const auto& tel = pipeline.telemetry();

        csv << name << "," << (integrator == 0 ? fixedH : tol) << ","
            << tel.avgStepsPerRay << "," << tel.maxStepsPerRay << ","
            << avgKernel << "," << fps << "," << psnr << "\n";

        std::cout << "[SOLVER] " << name
                  << " | avgSteps=" << tel.avgStepsPerRay
                  << " | maxSteps=" << tel.maxStepsPerRay
                  << " | Kernel=" << avgKernel << " ms"
                  << " | Viewport=" << fps << " FPS"
                  << " | PSNR=" << psnr << " dB\n";
    };

    evalSolver("RK4_Fixed_h0.35", 0, 0.35f, 1e-3f, 256);
    evalSolver("RK4_Fixed_h0.14", 0, 0.14f, 1e-3f, 512);
    evalSolver("CashKarp_tol2e-4", 1, 0.14f, 2e-4f, 256);
    evalSolver("CashKarp_tol3e-5", 1, 0.14f, 3e-5f, 512);

    // Export Schwarzschild 32-SPP beauty and RK4 vs RKF45 heatmaps
    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.adaptiveTol = 1e-4f;
    cfg.maxSteps = 256;
    cfg.debugView = 0;
    pipeline.exportFramePng(outDir / "m2_schwarzschild_beauty.png", camera, 32);

    cfg.debugView = 2; // Step-count Heatmap
    cfg.integratorType = static_cast<int>(IntegratorType::RK4Fixed);
    cfg.fixedStepSize = 0.25f;
    cfg.maxSteps = 256;
    pipeline.exportFramePng(outDir / "m2_schwarzschild_heatmap_rk4.png", camera, 1);

    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.adaptiveTol = 3e-5f;
    cfg.maxSteps = 256;
    pipeline.exportFramePng(outDir / "m2_schwarzschild_heatmap_rkf45.png", camera, 1);

    // ------------------------------------------------------------------------
    // 3. Morris-Thorne / Ellis Wormhole Verification
    // ------------------------------------------------------------------------
    const double b0 = 2.2;
    double wLo = 0.01;
    double wHi = 0.5;
    for (int iter = 0; iter < 36; ++iter) {
        double mid = 0.5 * (wLo + wHi);
        Vec3<double> dir{std::sin(mid), 0.0, -std::cos(mid)};
        auto res = traceWormholeCpu<double>(camPosD, dir, b0, true, 1e-7, 1e-5, 1.0, 80.0, 4096);
        if (res.outcome == GeodesicOutcome::EscapedB) {
            wLo = mid;
        } else {
            wHi = mid;
        }
    }
    double wAlpha = 0.5 * (wLo + wHi);
    double wbNum = std::sqrt(b0 * b0 + r0 * r0) * std::sin(wAlpha);
    double wbErr = std::abs(wbNum - b0);
    auto wGrazing = traceWormholeCpu<double>(
        camPosD, normalize(Vec3<double>{std::sin(wAlpha * 0.98), 0.0, -std::cos(wAlpha * 0.98)}),
        b0, true, 1e-6, 1e-5, 1.0, 80.0, 4096);

    if (wbErr > 1e-3) {
        std::cerr << "[FAIL] Wormhole throat critical b0 mismatch: num=" << wbNum << " vs b0=" << b0 << "\n";
        return false;
    }
    std::cout << "[PASS] Wormhole CPU double throat threshold b_c: num=" << wbNum
              << " vs b0=" << b0 << " (err=" << wbErr
              << ", nullDrift=" << wGrazing.maxConstraintDrift << ")\n";

    // Export Wormhole dual-universe beauty & step heatmap
    cfg.metricType = static_cast<int>(MetricType::Wormhole);
    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.wormholeThroat = static_cast<float>(b0);
    cfg.adaptiveTol = 1e-4f;
    cfg.maxSteps = 256;
    cfg.debugView = 0;
    camera.reset();
    camera.setOrbitDistance(10.0f);
    pipeline.exportFramePng(outDir / "m2_wormhole_beauty.png", camera, 32);

    cfg.adaptiveTol = 3e-5f;
    cfg.debugView = 2;
    pipeline.exportFramePng(outDir / "m2_wormhole_heatmap.png", camera, 1);

    std::cout << "=== Milestone 2 Verification Complete (Outputs in " << outDir << ") ===\n\n";
    return true;
}

} // namespace rs
