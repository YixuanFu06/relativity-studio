#include "verification/VerifyM4.hpp"

#include "physics/SpectrumLUT.hpp"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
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

glm::vec3 acesFilmicCpu(const glm::vec3& x) {
    constexpr float a = 2.51f;
    constexpr float b = 0.03f;
    constexpr float c = 2.43f;
    constexpr float d = 0.59f;
    constexpr float e = 0.14f;
    return glm::clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

std::uint8_t floatToSrgb8(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    float s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
    return static_cast<std::uint8_t>(std::round(std::clamp(s, 0.0f, 1.0f) * 255.0f));
}

bool writeHdrBufferAsPng(const std::filesystem::path& path,
                         const std::vector<float>& rgba,
                         int w,
                         int h,
                         float exposure,
                         bool tonemap) {
    if (w <= 0 || h <= 0 || rgba.size() < static_cast<size_t>(w) * h * 4) return false;
    std::vector<std::uint8_t> img(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        int srcY = h - 1 - y;
        for (int x = 0; x < w; ++x) {
            size_t srcIdx = (static_cast<size_t>(srcY) * w + x) * 4;
            size_t dstIdx = (static_cast<size_t>(y) * w + x) * 3;
            glm::vec3 hdr(rgba[srcIdx + 0], rgba[srcIdx + 1], rgba[srcIdx + 2]);
            if (!tonemap) {
                glm::vec3 clamped = glm::clamp(hdr, 0.0f, 1.0f);
                img[dstIdx + 0] = static_cast<std::uint8_t>(std::round(clamped.r * 255.0f));
                img[dstIdx + 1] = static_cast<std::uint8_t>(std::round(clamped.g * 255.0f));
                img[dstIdx + 2] = static_cast<std::uint8_t>(std::round(clamped.b * 255.0f));
            } else {
                glm::vec3 mapped = acesFilmicCpu(hdr * exposure);
                img[dstIdx + 0] = floatToSrgb8(mapped.r);
                img[dstIdx + 1] = floatToSrgb8(mapped.g);
                img[dstIdx + 2] = floatToSrgb8(mapped.b);
            }
        }
    }
    return stbi_write_png(path.string().c_str(), w, h, 3, img.data(), w * 3) != 0;
}

bool writeDiffMap10xPng(const std::filesystem::path& path,
                        const std::vector<float>& refRgba,
                        const std::vector<float>& testRgba,
                        int w,
                        int h,
                        float exposure) {
    if (refRgba.size() != testRgba.size() || w <= 0 || h <= 0) return false;
    std::vector<std::uint8_t> img(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        int srcY = h - 1 - y;
        for (int x = 0; x < w; ++x) {
            size_t srcIdx = (static_cast<size_t>(srcY) * w + x) * 4;
            size_t dstIdx = (static_cast<size_t>(y) * w + x) * 3;
            glm::vec3 a = acesFilmicCpu(glm::vec3(refRgba[srcIdx], refRgba[srcIdx + 1], refRgba[srcIdx + 2]) * exposure);
            glm::vec3 b = acesFilmicCpu(glm::vec3(testRgba[srcIdx], testRgba[srcIdx + 1], testRgba[srcIdx + 2]) * exposure);
            glm::vec3 diff = glm::clamp(glm::abs(a - b) * 10.0f, 0.0f, 1.0f);
            img[dstIdx + 0] = static_cast<std::uint8_t>(std::round(diff.r * 255.0f));
            img[dstIdx + 1] = static_cast<std::uint8_t>(std::round(diff.g * 255.0f));
            img[dstIdx + 2] = static_cast<std::uint8_t>(std::round(diff.b * 255.0f));
        }
    }
    return stbi_write_png(path.string().c_str(), w, h, 3, img.data(), w * 3) != 0;
}

double computeMetricsTonemapped(const std::vector<float>& refRgba,
                                const std::vector<float>& testRgba,
                                float exposure,
                                double& outRmse,
                                double& outL1) {
    if (refRgba.size() != testRgba.size() || refRgba.empty()) {
        outRmse = -1.0;
        outL1 = -1.0;
        return 0.0;
    }
    auto tonemap = [exposure](float v) -> double {
        double x = std::max(0.0, static_cast<double>(v) * exposure);
        double m = (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14);
        return std::clamp(m, 0.0, 1.0);
    };
    double mse = 0.0;
    double l1 = 0.0;
    size_t nPix = refRgba.size() / 4;
    for (size_t i = 0; i < nPix; ++i) {
        for (int c = 0; c < 3; ++c) {
            double d = std::abs(tonemap(refRgba[i * 4 + c]) - tonemap(testRgba[i * 4 + c]));
            l1 += d;
            mse += d * d;
        }
    }
    double denom = static_cast<double>(nPix * 3);
    mse /= denom;
    l1 /= denom;
    outRmse = std::sqrt(mse);
    outL1 = l1;
    if (mse < 1e-12) return 120.0;
    return 10.0 * std::log10(1.0 / mse);
}

} // namespace

bool runMilestone4Verification(GLFWwindow* window, RenderPipeline& pipeline, Camera& camera) {
    using namespace rs::physics;

    std::filesystem::path outDir = std::filesystem::current_path() / "exports" / "verify_m4";
    std::filesystem::create_directories(outDir);

    std::cout << "\n=== Milestone 4 Quantitative & Visual Verification ===\n";

    glfwSetWindowSize(window, 1920, 1080);
    glfwPollEvents();
    glfwSwapInterval(0);

    auto& cfg = pipeline.config();
    camera.reset();
    camera.setBeta(glm::vec3(0.0f));

    // ------------------------------------------------------------------------
    // Check 1: Thin-Height Limit Convergence (H -> 0) & Kerr Volumetric Showcase
    // ------------------------------------------------------------------------
    cfg.renderScale = 0.5f;
    cfg.offlineAccum = false;
    cfg.bloomEnabled = false;
    cfg.debugView = 0;
    cfg.toneMapMode = 1;
    cfg.exposure = 1.0f;
    cfg.skyboxMode = 1;
    cfg.gridOpacity = 0.12f;
    cfg.starIntensity = 1.0f;
    cfg.metricType = static_cast<int>(MetricType::Schwarzschild);
    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.adaptiveTol = 1e-4f;
    cfg.maxSteps = 512;
    cfg.bhMass = 1.0f;
    cfg.spinA = 0.0f;
    cfg.diskEnabled = true;
    cfg.diskInnerR = 6.0f;
    cfg.diskOuterR = 16.0f;
    cfg.diskBaseTemp = 6500.0f;
    cfg.diskBrightness = 2.2f;
    cfg.beamingEnabled = true;
    cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    cfg.aberrationEnabled = true;
    cfg.earlyTermEnabled = true;
    cfg.leapfrogEnabled = true;
    cfg.occupancyGridEnabled = true;
    cfg.leapfrogRadius = 22.0f;

    // Planar reference baseline
    cfg.diskMode = static_cast<int>(DiskMode::PlanarThin);
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    std::vector<float> planarBuf;
    int cw = 0, ch = 0;
    pipeline.readBackHdrOutput(planarBuf, cw, ch);
    writeHdrBufferAsPng(outDir / "m4_planar_ref.png", planarBuf, cw, ch, cfg.exposure, true);

    cfg.diskMode = static_cast<int>(DiskMode::Volumetric3D);
    cfg.volOpticalDepth = 3.0f;
    cfg.volTurbulence = 0.0f;
    cfg.volStepSize = 0.28f;

    const float heights[4] = {1.20f, 0.45f, 0.15f, 0.05f};
    const char* heightFiles[4] = {"m4_vol_h120.png", "m4_vol_h045.png", "m4_vol_h015.png", "m4_vol_h005.png"};
    std::vector<std::vector<float>> heightBufs(4);

    for (int i = 0; i < 4; ++i) {
        cfg.diskHalfHeight = heights[i];
        pipeline.renderFrame(camera, 1920, 1080);
        glFinish();
        int hw = 0, hh = 0;
        pipeline.readBackHdrOutput(heightBufs[i], hw, hh);
        writeHdrBufferAsPng(outDir / heightFiles[i], heightBufs[i], hw, hh, cfg.exposure, true);
    }

    double rmse120 = 0.0, rmse045 = 0.0, rmse015 = 0.0, dummyL1 = 0.0;
    double psnr120 = computeMetricsTonemapped(heightBufs[3], heightBufs[0], cfg.exposure, rmse120, dummyL1);
    double psnr045 = computeMetricsTonemapped(heightBufs[3], heightBufs[1], cfg.exposure, rmse045, dummyL1);
    double psnr015 = computeMetricsTonemapped(heightBufs[3], heightBufs[2], cfg.exposure, rmse015, dummyL1);

    if (!(rmse120 > rmse045 && rmse045 > rmse015 && rmse015 < 0.08 && rmse015 < 0.30 * rmse120)) {
        std::cerr << "[FAIL] Volumetric H->0 convergence check failed: "
                  << "RMSE(1.20)=" << rmse120 << ", RMSE(0.45)=" << rmse045
                  << ", RMSE(0.15)=" << rmse015 << "\n";
        return false;
    }
    std::cout << std::setprecision(4)
              << "[PASS] Volumetric Thin-Height Convergence (rel. to H=0.05): "
              << "RMSE(1.20)=" << rmse120 << " (" << psnr120 << " dB) > "
              << "RMSE(0.45)=" << rmse045 << " (" << psnr045 << " dB) > "
              << "RMSE(0.15)=" << rmse015 << " (" << psnr015 << " dB)\n";

    // Kerr a=0.99 32-SPP Volumetric Beauty & g-Factor Map
    cfg.metricType = static_cast<int>(MetricType::Kerr);
    cfg.spinA = 0.99f;
    cfg.diskInnerR = static_cast<float>(kerrProgradeIsco(1.0, 0.99));
    cfg.diskOuterR = 16.0f;
    cfg.diskMode = static_cast<int>(DiskMode::Volumetric3D);
    cfg.diskHalfHeight = 0.70f;
    cfg.volOpticalDepth = 1.8f;
    cfg.volTurbulence = 0.75f;
    cfg.volStepSize = 0.24f;
    cfg.debugView = 0;
    pipeline.exportFramePng(outDir / "m4_kerr_vol_beauty.png", camera, 32);

    cfg.debugView = 3;
    pipeline.exportFramePng(outDir / "m4_kerr_vol_gfactor.png", camera, 1);

    // ------------------------------------------------------------------------
    // Check 2: Optically Thin vs Optically Thick Self-Occlusion
    // ------------------------------------------------------------------------
    cfg.debugView = 0;
    cfg.metricType = static_cast<int>(MetricType::Kerr);
    cfg.spinA = 0.90f;
    cfg.diskInnerR = static_cast<float>(kerrProgradeIsco(1.0, 0.90));
    cfg.diskOuterR = 16.0f;
    cfg.diskMode = static_cast<int>(DiskMode::Volumetric3D);
    cfg.diskHalfHeight = 0.80f;
    cfg.volTurbulence = 0.75f;
    cfg.volStepSize = 0.24f;
    cfg.maxSteps = 384;
    cfg.renderScale = 0.5f;

    auto measureTransmission = [&](float tau, const char* beautyName) -> double {
        cfg.volOpticalDepth = tau;
        cfg.starIntensity = 1.0f;
        pipeline.exportFramePng(outDir / beautyName, camera, 8);

        cfg.starIntensity = 0.0f;
        pipeline.renderFrame(camera, 1920, 1080);
        glFinish();
        std::vector<float> buf0;
        int w = 0, h = 0;
        pipeline.readBackHdrOutput(buf0, w, h);

        cfg.starIntensity = 3.0f;
        pipeline.renderFrame(camera, 1920, 1080);
        glFinish();
        std::vector<float> buf3;
        pipeline.readBackHdrOutput(buf3, w, h);

        double sumDiff = 0.0;
        size_t diskPixCount = 0;
        size_t nPix = static_cast<size_t>(w) * h;
        for (size_t i = 0; i < nPix; ++i) {
            double lum0 = 0.2126 * buf0[i * 4 + 0] + 0.7152 * buf0[i * 4 + 1] + 0.0722 * buf0[i * 4 + 2];
            if (lum0 > 0.03) {
                double dR = std::abs(buf3[i * 4 + 0] - buf0[i * 4 + 0]);
                double dG = std::abs(buf3[i * 4 + 1] - buf0[i * 4 + 1]);
                double dB = std::abs(buf3[i * 4 + 2] - buf0[i * 4 + 2]);
                sumDiff += (dR + dG + dB) / 3.0;
                ++diskPixCount;
            }
        }
        return (diskPixCount > 0) ? (sumDiff / static_cast<double>(diskPixCount)) : 0.0;
    };

    double transThin = measureTransmission(0.25f, "m4_vol_optically_thin.png");
    double transThick = measureTransmission(8.00f, "m4_vol_optically_thick.png");
    cfg.starIntensity = 1.0f;

    if (transThick <= 0.0 || transThin <= 3.0 * transThick) {
        std::cerr << "[FAIL] Optical depth self-occlusion check failed: thin="
                  << transThin << ", thick=" << transThick << "\n";
        return false;
    }
    std::cout << "[PASS] Optical Depth Self-Occlusion: background transmission thin(tau=0.25)="
              << transThin << " vs thick(tau=8.0)=" << transThick
              << " (ratio=" << (transThin / transThick) << "x)\n";

    // ------------------------------------------------------------------------
    // Check 3: 4-Stage Controlled Acceleration Ablation & Lossless Check
    // ------------------------------------------------------------------------
    Camera ablationCam;
    ablationCam.reset();
    ablationCam.setOrbitDistance(26.0f);
    ablationCam.processMouseDrag(0.0f, 4.0f / 0.15f); // pitch -> -12 deg

    cfg.metricType = static_cast<int>(MetricType::Schwarzschild);
    cfg.spinA = 0.0f;
    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.adaptiveTol = 2e-4f;
    cfg.maxSteps = 320;
    cfg.escapeRadius = 60.0f;
    cfg.diskEnabled = true;
    cfg.diskMode = static_cast<int>(DiskMode::Volumetric3D);
    cfg.diskInnerR = 6.0f;
    cfg.diskOuterR = 16.0f;
    cfg.diskBaseTemp = 6500.0f;
    cfg.diskBrightness = 2.2f;
    cfg.diskHalfHeight = 0.8f;
    cfg.volOpticalDepth = 1.8f;
    cfg.volTurbulence = 0.75f;
    cfg.volStepSize = 0.28f;
    cfg.beamingEnabled = true;
    cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    cfg.aberrationEnabled = true;
    cfg.leapfrogRadius = 22.0f;
    cfg.offlineAccum = false;
    cfg.debugView = 0;

    struct StageSpec {
        const char* name;
        bool earlyTerm;
        bool leapfrog;
        bool occGrid;
    };
    const StageSpec stages[4] = {
        {"Stage0_Baseline",        false, false, false},
        {"Stage1_EarlyTerm",       true,  false, false},
        {"Stage2_Early_Leapfrog",  true,  true,  false},
        {"Stage3_Early_Leap_Occ",  true,  true,  true}
    };

    std::ofstream ablCsv(outDir / "m4_ablation.csv");
    ablCsv << "Stage,Resolution,AvgSteps,MaxSteps,KernelMs,ViewportMs,ViewportFPS,SpeedupVsBaseline,PSNR_vs_Stage1,L1_vs_Stage1\n";

    bool losslessOk = true;
    bool monoStepsOk = true;
    double stage3SpeedupVs0_1080 = 0.0;
    double stage3SpeedupVs1_1080 = 0.0;

    auto runAblationAtScale = [&](float scale, const char* resLabel, int warmupFrames, int timedFrames, bool exportArtifacts) {
        cfg.renderScale = scale;
        double baselineKernelMs = 0.0;
        double stage1KernelMs = 0.0;
        double prevAvgSteps = 1e9;
        std::vector<float> stage1RefBuf;
        int rw = 0, rh = 0;

        struct RowData {
            const char* name;
            double avgSteps;
            std::uint32_t maxSteps;
            double kernelMs;
            double viewportMs;
            double fps;
            double psnr;
            double l1;
        };
        std::vector<RowData> rows(4);

        for (int s = 0; s < 4; ++s) {
            cfg.earlyTermEnabled = stages[s].earlyTerm;
            cfg.leapfrogEnabled = stages[s].leapfrog;
            cfg.occupancyGridEnabled = stages[s].occGrid;
            cfg.debugView = 0;

            for (int w = 0; w < warmupFrames; ++w) {
                pipeline.renderFrame(ablationCam, 1920, 1080);
                glfwSwapBuffers(window);
            }
            glFinish();

            double kernelSum = 0.0;
            auto t0 = std::chrono::steady_clock::now();
            for (int f = 0; f < timedFrames; ++f) {
                pipeline.renderFrame(ablationCam, 1920, 1080);
                glfwSwapBuffers(window);
                kernelSum += pipeline.telemetry().computeKernelMs;
            }
            glFinish();
            auto t1 = std::chrono::steady_clock::now();

            double viewportMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / timedFrames;
            double fps = 1000.0 / viewportMs;
            double kernelMs = kernelSum / timedFrames;
            const auto& tel = pipeline.telemetry();

            if (s == 0) baselineKernelMs = kernelMs;
            if (s == 1) stage1KernelMs = kernelMs;
            if (tel.avgStepsPerRay >= prevAvgSteps) {
                monoStepsOk = false;
            }
            prevAvgSteps = tel.avgStepsPerRay;

            std::vector<float> curBuf;
            pipeline.readBackHdrOutput(curBuf, rw, rh);
            if (s == 1) {
                stage1RefBuf = curBuf;
                if (exportArtifacts) {
                    writeHdrBufferAsPng(outDir / "m4_ablation_stage1_ref.png", curBuf, rw, rh, cfg.exposure, true);
                }
            }

            double rmse = 0.0, l1 = 0.0, psnr = 120.0;
            if (s >= 2) {
                psnr = computeMetricsTonemapped(stage1RefBuf, curBuf, cfg.exposure, rmse, l1);
                if (psnr < 40.0) {
                    losslessOk = false;
                }
                if (exportArtifacts && s == 3) {
                    writeHdrBufferAsPng(outDir / "m4_ablation_stage3_opt.png", curBuf, rw, rh, cfg.exposure, true);
                    writeDiffMap10xPng(outDir / "m4_ablation_diff_10x.png", stage1RefBuf, curBuf, rw, rh, cfg.exposure);
                }
            } else if (s == 0 && exportArtifacts) {
                // Stage 0 matches Stage 1 Reference; export Stage 1 heatmap below
            }

            if (exportArtifacts && (s == 1 || s == 3)) {
                cfg.debugView = 2; // Step-count heatmap
                pipeline.renderFrame(ablationCam, 1920, 1080);
                glFinish();
                std::vector<float> hmBuf;
                int hw = 0, hh = 0;
                pipeline.readBackHdrOutput(hmBuf, hw, hh);
                writeHdrBufferAsPng(
                    outDir / (s == 1 ? "m4_ablation_heatmap_stage1.png" : "m4_ablation_heatmap_stage3.png"),
                    hmBuf, hw, hh, 1.0f, false);
                cfg.debugView = 0;
            }

            rows[s] = {stages[s].name, tel.avgStepsPerRay, tel.maxStepsPerRay, kernelMs, viewportMs, fps, psnr, l1};
        }

        for (int s = 0; s < 4; ++s) {
            const auto& r = rows[s];
            double speedup = baselineKernelMs / std::max(r.kernelMs, 1e-6);
            ablCsv << r.name << "," << resLabel << "," << r.avgSteps << "," << r.maxSteps << ","
                   << r.kernelMs << "," << r.viewportMs << "," << r.fps << ","
                   << speedup << "," << r.psnr << "," << r.l1 << "\n";
            std::cout << "[ABLATION][" << resLabel << "] " << r.name
                      << " | avgSteps=" << std::setprecision(4) << r.avgSteps
                      << " (max=" << r.maxSteps << ")"
                      << " | Kernel=" << r.kernelMs << " ms (" << speedup << "x)"
                      << " | Viewport=" << r.fps << " FPS";
            if (s >= 2) {
                std::cout << " | PSNR_vs_S1=" << r.psnr << " dB";
            }
            std::cout << "\n";
        }

        if (!exportArtifacts) {
            stage3SpeedupVs0_1080 = baselineKernelMs / std::max(rows[3].kernelMs, 1e-6);
            stage3SpeedupVs1_1080 = stage1KernelMs / std::max(rows[3].kernelMs, 1e-6);
        }
    };

    runAblationAtScale(0.5f, "960x540", 3, 6, true);
    runAblationAtScale(1.0f, "1920x1080", 3, 4, false);

    if (!monoStepsOk) {
        std::cerr << "[FAIL] Average steps did not decrease monotonically across all 4 stages!\n";
        return false;
    }
    if (!losslessOk) {
        std::cerr << "[FAIL] Lossless check failed (PSNR < 40 dB vs Stage 1)!\n";
        return false;
    }
    if (stage3SpeedupVs0_1080 < 1.65 || stage3SpeedupVs1_1080 < 1.45) {
        std::cerr << "[FAIL] Stage 3 GPU 1080p kernel speedup below threshold: vs Stage0="
                  << stage3SpeedupVs0_1080 << "x (need >=1.65x), vs Stage1="
                  << stage3SpeedupVs1_1080 << "x (need >=1.45x)\n";
        return false;
    }

    std::cout << "[PASS] 4-Stage 1080p Ablation verified cleanly (Stage3 Kernel Speedup: "
              << stage3SpeedupVs0_1080 << "x vs Baseline, "
              << stage3SpeedupVs1_1080 << "x vs EarlyTerm, PSNR >= 40 dB).\n";

    // ------------------------------------------------------------------------
    // Check 4: Keplerian Disk Rotation, Long-Time Dual-Phase OccGrid Consistency & Mass Scale-Invariance
    // ------------------------------------------------------------------------
    cfg = RenderConfig{};
    cfg.metricType = static_cast<int>(MetricType::Kerr);
    cfg.spinA = 0.99f;
    cfg.diskEnabled = true;
    cfg.diskMode = static_cast<int>(DiskMode::Volumetric3D);
    cfg.diskInnerR = static_cast<float>(kerrProgradeIsco(1.0, 0.99));
    cfg.diskOuterR = 16.0f;
    cfg.diskHalfHeight = 0.70f;
    cfg.volOpticalDepth = 1.8f;
    cfg.volTurbulence = 0.75f;
    cfg.volStepSize = 0.24f;
    cfg.diskRotationEnabled = true;
    cfg.diskFlowCycle = 16.0f;
    cfg.earlyTermEnabled = true;
    cfg.leapfrogEnabled = true;
    cfg.bloomEnabled = false;
    cfg.renderScale = 0.5f;

    camera.reset();
    cfg.diskTime = 0.0f;
    cfg.occupancyGridEnabled = true;
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    std::vector<float> rotT0;
    int rw4 = 0, rh4 = 0;
    pipeline.readBackHdrOutput(rotT0, rw4, rh4);

    cfg.diskTime = 4.0f;
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    std::vector<float> rotT4;
    pipeline.readBackHdrOutput(rotT4, rw4, rh4);
    double rotRmse04 = 0.0, rotL1_04 = 0.0;
    computeMetricsTonemapped(rotT0, rotT4, cfg.exposure, rotRmse04, rotL1_04);
    if (rotRmse04 <= 1e-3) {
        std::cerr << "[FAIL] Disk rotation produced negligible visual delta at t=4.0: RMSE=" << rotRmse04 << "\n";
        return false;
    }

    // Long-time t=120.0M: verify rotation-invariant OccupancyGrid still matches OccGrid=OFF (>= 40 dB)
    cfg.diskTime = 120.0f;
    cfg.occupancyGridEnabled = false;
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    std::vector<float> rotRef120;
    pipeline.readBackHdrOutput(rotRef120, rw4, rh4);

    cfg.occupancyGridEnabled = true;
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    std::vector<float> rotOcc120;
    pipeline.readBackHdrOutput(rotOcc120, rw4, rh4);
    double rotOccRmse = 0.0, rotOccL1 = 0.0;
    double rotOccPsnr = computeMetricsTonemapped(rotRef120, rotOcc120, cfg.exposure, rotOccRmse, rotOccL1);
    if (rotOccPsnr < 40.0) {
        std::cerr << "[FAIL] Long-time rotated disk OccGrid consistency PSNR=" << rotOccPsnr << " dB < 40 dB\n";
        return false;
    }
    std::cout << "[PASS] Keplerian Rotating Disk: RMSE(t=4 vs 0)=" << rotRmse04
              << ", Long-time(t=120M) OccGrid PSNR=" << rotOccPsnr << " dB (>= 40 dB)\n";

    // Mass scale-invariance check: M=1 at r=18 vs M=5 at r=90 with fixed config escapeRadius=60, leapfrogRadius=22
    cfg = RenderConfig{};
    cfg.metricType = static_cast<int>(MetricType::Schwarzschild);
    cfg.diskEnabled = false;
    cfg.bloomEnabled = false;
    cfg.earlyTermEnabled = true;
    cfg.leapfrogEnabled = true;
    cfg.renderScale = 0.5f;
    cfg.adaptiveTol = 1e-4f;
    cfg.maxSteps = 320;
    cfg.escapeRadius = 60.0f;
    cfg.leapfrogRadius = 22.0f;

    camera.reset();
    cfg.bhMass = 1.0f;
    camera.setOrbitDistance(18.0f);
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    std::vector<float> scaleRefM1;
    pipeline.readBackHdrOutput(scaleRefM1, rw4, rh4);

    cfg.bhMass = 5.0f;
    camera.setOrbitDistance(90.0f);
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    std::vector<float> scaleM5;
    pipeline.readBackHdrOutput(scaleM5, rw4, rh4);

    double scaleRmse = 0.0, scaleL1 = 0.0;
    double scalePsnr = computeMetricsTonemapped(scaleRefM1, scaleM5, cfg.exposure, scaleRmse, scaleL1);
    if (scalePsnr < 45.0) {
        std::cerr << "[FAIL] Mass scale-invariance (M=5, r=90 vs M=1, r=18) PSNR=" << scalePsnr << " dB < 45 dB\n";
        return false;
    }
    std::cout << "[PASS] Approximation Distance Mass Scale-Invariance (M=5 vs M=1): PSNR="
              << scalePsnr << " dB (RMSE=" << scaleRmse << ")\n";

    std::cout << "=== Milestone 4 Verification Complete (Outputs in " << outDir << ") ===\n\n";
    return true;
}

} // namespace rs
