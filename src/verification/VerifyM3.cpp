#include "verification/VerifyM3.hpp"

#include "physics/SpectrumLUT.hpp"
#include "physics/geodesic_reference.hpp"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>
#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

namespace rs {

namespace {

double computePsnrHdrTonemapped(const std::vector<float>& refRgba,
                                const std::vector<float>& testRgba,
                                float exposure,
                                double& outRmse) {
    if (refRgba.size() != testRgba.size() || refRgba.empty()) {
        outRmse = -1.0;
        return 0.0;
    }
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
    outRmse = std::sqrt(mse);
    if (mse < 1e-12) return 120.0;
    return 10.0 * std::log10(1.0 / mse);
}

glm::vec3 approxBlackbodyCpu(float tempK) {
    float t = std::clamp((tempK - 1800.0f) / 8500.0f, 0.0f, 1.0f);
    glm::vec3 cool(1.15f, 0.36f, 0.08f);
    glm::vec3 mid(1.10f, 0.78f, 0.48f);
    glm::vec3 hot(0.75f, 0.88f, 1.20f);
    return (t < 0.5f) ? glm::mix(cool, mid, t * 2.0f) : glm::mix(mid, hot, (t - 0.5f) * 2.0f);
}

std::uint8_t floatToSrgb8(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<std::uint8_t>(std::round(std::clamp(s, 0.0f, 1.0f) * 255.0f));
}

bool writeSpectralSwatchPng(const std::filesystem::path& path) {
    const int W = 768;
    const int H = 192;
    const int stripH = H / 3;
    std::vector<std::uint8_t> img(static_cast<size_t>(W) * H * 3, 0);

    auto lut = physics::buildBlackbodyLutRgba32f(512, 800.0f, 40000.0f);
    auto sampleLutCpu = [&](float tempK) -> glm::vec3 {
        float tc = std::clamp(tempK, 800.0f, 40000.0f);
        float u = std::log(tc / 800.0f) / std::log(40000.0f / 800.0f);
        float fIdx = u * 511.0f;
        int i0 = std::clamp(static_cast<int>(std::floor(fIdx)), 0, 510);
        float frac = fIdx - static_cast<float>(i0);
        glm::vec3 c0(lut[i0 * 4 + 0], lut[i0 * 4 + 1], lut[i0 * 4 + 2]);
        glm::vec3 c1(lut[(i0 + 1) * 4 + 0], lut[(i0 + 1) * 4 + 1], lut[(i0 + 1) * 4 + 2]);
        return glm::mix(c0, c1, frac);
    };

    for (int x = 0; x < W; ++x) {
        float u = static_cast<float>(x) / static_cast<float>(W - 1);
        float tempK = 1500.0f * std::pow(20000.0f / 1500.0f, u);

        glm::vec3 cNaive = glm::clamp(approxBlackbodyCpu(tempK), 0.0f, 1.0f);
        glm::vec3 cLut = sampleLutCpu(tempK);
        glm::vec3 cDirect = physics::blackbodyToLinearSrgb(tempK, 64);

        for (int y = 0; y < H; ++y) {
            glm::vec3 c = (y < stripH) ? cNaive : ((y < 2 * stripH) ? cLut : cDirect);
            if (y == stripH || y == 2 * stripH) c = glm::vec3(0.05f);
            size_t idx = (static_cast<size_t>(y) * W + x) * 3;
            img[idx + 0] = floatToSrgb8(c.r);
            img[idx + 1] = floatToSrgb8(c.g);
            img[idx + 2] = floatToSrgb8(c.b);
        }
    }
    return stbi_write_png(path.string().c_str(), W, H, 3, img.data(), W * 3) != 0;
}

} // namespace

bool runMilestone3Verification(GLFWwindow* window, RenderPipeline& pipeline, Camera& camera) {
    using namespace rs::physics;

    std::filesystem::path outDir = std::filesystem::current_path() / "exports" / "verify_m3";
    std::filesystem::create_directories(outDir);

    std::cout << "\n=== Milestone 3 Quantitative & Visual Verification ===\n";

    auto& cfg = pipeline.config();
    cfg = RenderConfig{}; // Reset to clean defaults so prior milestone state (e.g., gridOpacity) never leaks

    // ------------------------------------------------------------------------
    // Check 1: Kerr (a = 0) Degeneration vs Schwarzschild
    // ------------------------------------------------------------------------
    camera.reset();
    camera.setBeta(glm::vec3(0.0f));
    cfg.renderScale = 1.0f; // 1080p minimizes discrete shadow-ring aliasing in a=0 check
    cfg.offlineAccum = false;
    cfg.bloomEnabled = false;
    cfg.debugView = 0;
    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.adaptiveTol = 3e-5f;
    cfg.maxSteps = 512;
    cfg.bhMass = 1.0f;
    cfg.spinA = 0.0f;
    cfg.diskInnerR = 6.0f;
    cfg.diskOuterR = 16.0f;
    cfg.diskBaseTemp = 6500.0f;
    cfg.diskBrightness = 2.2f;
    cfg.beamingEnabled = true;
    cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    cfg.aberrationEnabled = true;

    auto compareSchwarzschildVsKerrZero = [&](bool diskOn, const char* label) -> bool {
        cfg.diskEnabled = diskOn;
        cfg.metricType = static_cast<int>(MetricType::Schwarzschild);
        pipeline.renderFrame(camera, 1920, 1080);
        glFinish();
        std::vector<float> refBuf;
        int w = 0, h = 0;
        pipeline.readBackHdrOutput(refBuf, w, h);

        cfg.metricType = static_cast<int>(MetricType::Kerr);
        cfg.spinA = 0.0f;
        pipeline.renderFrame(camera, 1920, 1080);
        glFinish();
        std::vector<float> kerrBuf;
        pipeline.readBackHdrOutput(kerrBuf, w, h);

        double rmse = 0.0;
        double psnr = computePsnrHdrTonemapped(refBuf, kerrBuf, cfg.exposure, rmse);
        if (psnr < 40.0) {
            std::cerr << "[FAIL] Kerr (a=0) degeneration [" << label << "] PSNR="
                      << psnr << " dB (RMSE=" << rmse << ") < 40 dB\n";
            return false;
        }
        std::cout << "[PASS] Kerr (a=0) degeneration [" << label << "]: PSNR="
                  << std::setprecision(4) << psnr << " dB, RMSE=" << rmse << "\n";
        return true;
    };

    if (!compareSchwarzschildVsKerrZero(false, "Disk OFF")) return false;
    if (!compareSchwarzschildVsKerrZero(true, "Disk ON + g^4 + LUT")) return false;

    // ------------------------------------------------------------------------
    // Check 2: Kerr a/M = 0.99 CPU Invariants & GPU D-Shaped Shadow Asymmetry
    // ------------------------------------------------------------------------
    const double M = 1.0;
    const double aSpin = 0.99;
    const Vec3<double> camPosD{0.0, 0.0, 18.0};

    std::ofstream invCsv(outDir / "m3_kerr_invariants.csv");
    invCsv << "RayType,Steps,Outcome,MaxNullResidual\n";

    struct RayCase {
        const char* name;
        Vec3<double> dir;
    };
    const RayCase rayCases[] = {
        {"Prograde_Grazing_Left",  normalize(Vec3<double>{-0.14, 0.0, -1.0})},
        {"Retrograde_Grazing_Right", normalize(Vec3<double>{0.42, 0.0, -1.0})},
        {"Polar_Grazing_Top",      normalize(Vec3<double>{0.0, 0.30, -1.0})},
        {"WeakField_Diagonal",     normalize(Vec3<double>{0.45, 0.30, -1.0})}
    };

    double worstKerrDrift = 0.0;
    for (const auto& rc : rayCases) {
        auto res = traceKerrCpu<double>(camPosD, rc.dir, M, aSpin, true, 1e-8, 1e-5, 0.5, 80.0, 4096);
        worstKerrDrift = std::max(worstKerrDrift, res.maxConstraintDrift);
        invCsv << rc.name << "," << res.steps << "," << static_cast<int>(res.outcome)
               << "," << res.maxConstraintDrift << "\n";
        if (res.maxConstraintDrift > 1e-4) {
            std::cerr << "[FAIL] Kerr CPU invariant drift too high for " << rc.name
                      << ": " << res.maxConstraintDrift << "\n";
            return false;
        }
    }
    std::cout << "[PASS] Kerr (a=0.99) CPU double null invariants: max residual="
              << worstKerrDrift << " (< 1e-4, saved m3_kerr_invariants.csv)\n";

    // GPU D-shaped shadow scanline asymmetry test (horizontal camera, disk off)
    Camera shadowCam;
    shadowCam.setMode(CameraMode::FreeFlight);
    shadowCam.setPosition(glm::vec3(0.0f, 0.0f, 18.0f));
    shadowCam.processMouseDrag(0.0f, -8.0f / 0.15f); // pitch -> 0 deg

    cfg.metricType = static_cast<int>(MetricType::Kerr);
    cfg.spinA = 0.99f;
    cfg.diskEnabled = false;
    cfg.debugView = 0;
    cfg.renderScale = 1.0f;
    cfg.offlineAccum = false;
    pipeline.renderFrame(shadowCam, 1280, 720);
    glFinish();

    std::vector<float> kerrShadowBuf;
    int sw = 0, sh = 0;
    pipeline.readBackHdrOutput(kerrShadowBuf, sw, sh);
    int midY = sh / 2;
    int leftEdge = -1, rightEdge = -1;
    for (int x = 0; x < sw; ++x) {
        size_t idx = (static_cast<size_t>(midY) * sw + x) * 4;
        float lum = kerrShadowBuf[idx] + kerrShadowBuf[idx + 1] + kerrShadowBuf[idx + 2];
        if (lum < 1e-5f) {
            if (leftEdge < 0) leftEdge = x;
            rightEdge = x;
        }
    }
    double centerX = 0.5 * static_cast<double>(sw - 1);
    double leftDistPx = centerX - static_cast<double>(leftEdge);
    double rightDistPx = static_cast<double>(rightEdge) - centerX;
    if (leftEdge < 0 || rightDistPx <= 1.5 * leftDistPx) {
        std::cerr << "[FAIL] Kerr (a=0.99) D-shadow asymmetry check failed: leftDist="
                  << leftDistPx << " px, rightDist=" << rightDistPx << " px\n";
        return false;
    }
    std::cout << "[PASS] Kerr (a=0.99) D-shaped shadow asymmetry: left(prograde)="
              << leftDistPx << " px, right(retrograde)=" << rightDistPx
              << " px (ratio=" << (rightDistPx / leftDistPx) << "x)\n";

    // Export Kerr a=0.99 beauty, g-factor diagnostic, and heatmap
    camera.reset();
    cfg.metricType = static_cast<int>(MetricType::Kerr);
    cfg.spinA = 0.99f;
    cfg.diskEnabled = true;
    cfg.diskInnerR = static_cast<float>(kerrProgradeIsco(1.0, 0.99));
    cfg.diskOuterR = 16.0f;
    cfg.beamingEnabled = true;
    cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    cfg.renderScale = 0.5f;
    cfg.adaptiveTol = 1e-4f;
    cfg.maxSteps = 512;

    cfg.debugView = 0;
    pipeline.exportFramePng(outDir / "m3_kerr_a099_beauty.png", camera, 32);

    cfg.debugView = 3; // g-Factor Redshift Map
    pipeline.exportFramePng(outDir / "m3_kerr_a099_gfactor.png", camera, 1);

    cfg.debugView = 2; // Step-count Heatmap
    pipeline.exportFramePng(outDir / "m3_kerr_a099_heatmap.png", camera, 1);

    // ------------------------------------------------------------------------
    // Check 3: g^4 Doppler Beaming & Spectral CIE Pipeline
    // ------------------------------------------------------------------------
    cfg.debugView = 0;
    cfg.spinA = 0.95f;
    cfg.diskInnerR = static_cast<float>(kerrProgradeIsco(1.0, 0.95));
    cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);

    auto measureHalfLuminance = [&](const std::vector<float>& rgba, int w, int h, double& outLeft, double& outRight) {
        double sumL = 0.0, sumR = 0.0;
        size_t cntL = 0, cntR = 0;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                size_t idx = (static_cast<size_t>(y) * w + x) * 4;
                double lum = 0.2126 * rgba[idx + 0] + 0.7152 * rgba[idx + 1] + 0.0722 * rgba[idx + 2];
                if (x < w / 2) {
                    sumL += lum;
                    ++cntL;
                } else {
                    sumR += lum;
                    ++cntR;
                }
            }
        }
        outLeft = sumL / static_cast<double>(cntL);
        outRight = sumR / static_cast<double>(cntR);
    };

    cfg.beamingEnabled = false;
    pipeline.exportFramePng(outDir / "m3_beaming_off.png", camera, 8);
    std::vector<float> bufBeamOff;
    int bw = 0, bh = 0;
    pipeline.readBackHdrOutput(bufBeamOff, bw, bh);
    double offL = 0.0, offR = 0.0;
    measureHalfLuminance(bufBeamOff, bw, bh, offL, offR);

    cfg.beamingEnabled = true;
    pipeline.exportFramePng(outDir / "m3_beaming_on.png", camera, 8);
    std::vector<float> bufBeamOn;
    pipeline.readBackHdrOutput(bufBeamOn, bw, bh);
    double onL = 0.0, onR = 0.0;
    measureHalfLuminance(bufBeamOn, bw, bh, onL, onR);

    double beamingRatioOn = onL / std::max(onR, 1e-6);
    double beamingRatioOff = offL / std::max(offR, 1e-6);
    if (beamingRatioOn < 2.5) {
        std::cerr << "[FAIL] Doppler beaming asymmetry too weak: left/right=" << beamingRatioOn << "\n";
        return false;
    }
    std::cout << "[PASS] g^4 Relativistic Beaming: Left/Right luminance ratio OFF="
              << beamingRatioOff << " -> ON=" << beamingRatioOn << "x\n";

    // Spectral LUT vs Direct 32-bin CIE 1931 Integration PSNR
    cfg.offlineAccum = false;
    cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    std::vector<float> lutBuf;
    pipeline.readBackHdrOutput(lutBuf, bw, bh);

    cfg.spectralMode = static_cast<int>(SpectralMode::DirectSpectral);
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    std::vector<float> directBuf;
    pipeline.readBackHdrOutput(directBuf, bw, bh);

    double specRmse = 0.0;
    double specPsnr = computePsnrHdrTonemapped(directBuf, lutBuf, cfg.exposure, specRmse);
    if (specPsnr < 45.0) {
        std::cerr << "[FAIL] Spectral LUT vs Direct CIE integration PSNR=" << specPsnr << " dB < 45 dB\n";
        return false;
    }
    std::cout << "[PASS] Spectral Pipeline (512-LUT vs Direct 32-bin CIE 1931): PSNR="
              << specPsnr << " dB (RMSE=" << specRmse << ")\n";

    writeSpectralSwatchPng(outDir / "m3_spectral_swatch.png");
    auto rgb3k = blackbodyToLinearSrgb(3000.0);
    auto rgb65k = blackbodyToLinearSrgb(6500.0);
    auto rgb12k = blackbodyToLinearSrgb(12000.0);
    std::cout << "       Blackbody chromaticity (linear sRGB): "
              << "3000K=(" << rgb3k.r << "," << rgb3k.g << "," << rgb3k.b << ") | "
              << "6500K=(" << rgb65k.r << "," << rgb65k.g << "," << rgb65k.b << ") | "
              << "12000K=(" << rgb12k.r << "," << rgb12k.g << "," << rgb12k.b << ")\n";

    // ------------------------------------------------------------------------
    // Check 4: Moving Observer Relativistic Aberration
    // ------------------------------------------------------------------------
    const double testBetas[3] = {0.0, 0.5, 0.9};
    for (double bVal : testBetas) {
        Vec3<double> nObs = normalize(Vec3<double>{0.6, 0.0, -0.8}); // cos(theta_obs) = 0.8
        Vec3<double> betaVec{0.0, 0.0, -bVal};
        Vec3<double> nZamo{};
        double gCam = 0.0;
        applyObserverAberration(nObs, betaVec, nZamo, gCam);

        double cosObs = 0.8;
        double expectedCosEmit = (cosObs - bVal) / (1.0 - bVal * cosObs);
        double actualCosEmit = -nZamo.z;
        double gamma = 1.0 / std::sqrt(1.0 - bVal * bVal);
        double expectedG = 1.0 / (gamma * (1.0 - bVal * cosObs));

        if (std::abs(actualCosEmit - expectedCosEmit) > 1e-10 || std::abs(gCam - expectedG) > 1e-10) {
            std::cerr << "[FAIL] Aberration formula mismatch at beta=" << bVal << "\n";
            return false;
        }
    }
    std::cout << "[PASS] Moving Observer Aberration CPU analytical formula exact (< 1e-10) for beta={0, 0.5, 0.9}\n";

    // Render beta = {0.0, 0.5, 0.9} in Flat Minkowski skybox + celestial grid
    Camera abCam;
    abCam.reset();
    cfg.metricType = static_cast<int>(MetricType::Flat);
    cfg.showCalibrationSphere = false;
    cfg.aberrationEnabled = true;
    cfg.gridOpacity = 0.35f;
    cfg.skyboxMode = 1;
    cfg.debugView = 0;

    abCam.setBeta(abCam.basis().forward * 0.0f);
    pipeline.exportFramePng(outDir / "m3_aberration_beta00.png", abCam, 4);

    abCam.setBeta(abCam.basis().forward * 0.5f);
    pipeline.exportFramePng(outDir / "m3_aberration_beta05.png", abCam, 4);

    abCam.setBeta(abCam.basis().forward * 0.9f);
    pipeline.exportFramePng(outDir / "m3_aberration_beta09.png", abCam, 4);

    // ------------------------------------------------------------------------
    // Check 5: Dual Performance Telemetry on Kerr (a=0.99) + Disk + g^4 + Spectral LUT
    // ------------------------------------------------------------------------
    camera.reset();
    camera.setBeta(glm::vec3(0.0f));
    cfg.metricType = static_cast<int>(MetricType::Kerr);
    cfg.spinA = 0.99f;
    cfg.diskEnabled = true;
    cfg.diskInnerR = static_cast<float>(kerrProgradeIsco(1.0, 0.99));
    cfg.beamingEnabled = true;
    cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.debugView = 0;
    cfg.gridOpacity = 0.12f;

    glfwSetWindowSize(window, 1920, 1080);
    glfwPollEvents();
    glfwSwapInterval(0);

    auto benchKerrPreset = [&](RuntimePreset preset, const char* label) {
        pipeline.applyPreset(preset);
        for (int i = 0; i < 6; ++i) {
            int fw = 0, fh = 0;
            glfwGetFramebufferSize(window, &fw, &fh);
            pipeline.renderFrame(camera, fw, fh);
            glfwSwapBuffers(window);
        }
        const int kFrames = 24;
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
            if (ImGui::Begin("Kerr Benchmark")) {
                ImGui::Text("%s", label);
            }
            ImGui::End();
            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
            glfwSwapBuffers(window);
            kernelSum += pipeline.telemetry().computeKernelMs;
        }
        glFinish();
        auto t1 = std::chrono::steady_clock::now();
        double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double avgFrameMs = totalMs / kFrames;
        double actualFps = 1000.0 / avgFrameMs;
        const auto& tel = pipeline.telemetry();
        std::cout << "[BENCH] " << label << " (" << tel.renderWidth << "x" << tel.renderHeight
                  << "): avgSteps=" << tel.avgStepsPerRay << ", maxSteps=" << tel.maxStepsPerRay
                  << " | Kernel=" << (kernelSum / kFrames) << " ms | Full Viewport="
                  << avgFrameMs << " ms (" << actualFps << " FPS)\n";
    };

    benchKerrPreset(RuntimePreset::DevIGPU, "Kerr a=0.99 Dev-iGPU 0.5x");
    benchKerrPreset(RuntimePreset::Realtime1080p, "Kerr a=0.99 Realtime-1080p 1.0x");

    std::cout << "=== Milestone 3 Verification Complete (Outputs in " << outDir << ") ===\n\n";
    return true;
}

} // namespace rs
