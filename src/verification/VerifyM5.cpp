#include "verification/VerifyM5.hpp"

#include "physics/SpectrumLUT.hpp"
#include "renderer/SequenceExporter.hpp"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <stb_image.h>
#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace rs {

namespace {

struct LoadedImage {
    int w = 0;
    int h = 0;
    std::vector<std::uint8_t> rgb;
};

bool loadRgbPng(const std::filesystem::path& path, LoadedImage& out) {
    int w = 0, h = 0, c = 0;
    stbi_set_flip_vertically_on_load(0);
    unsigned char* ptr = stbi_load(path.string().c_str(), &w, &h, &c, 3);
    if (!ptr || w <= 0 || h <= 0) {
        if (ptr) stbi_image_free(ptr);
        return false;
    }
    out.w = w;
    out.h = h;
    out.rgb.assign(ptr, ptr + static_cast<size_t>(w) * h * 3);
    stbi_image_free(ptr);
    return true;
}

double computeRmsPng(const LoadedImage& a, const LoadedImage& b) {
    if (a.w != b.w || a.h != b.h || a.rgb.empty()) return 0.0;
    double sumSq = 0.0;
    for (size_t i = 0; i < a.rgb.size(); ++i) {
        double d = (static_cast<double>(a.rgb[i]) - static_cast<double>(b.rgb[i])) / 255.0;
        sumSq += d * d;
    }
    return std::sqrt(sumSq / static_cast<double>(a.rgb.size()));
}

} // namespace

bool runMilestone5Verification(GLFWwindow* window, RenderPipeline& pipeline, Camera& camera) {
    using namespace rs::physics;

    std::filesystem::path outDir = std::filesystem::current_path() / "exports" / "verify_m5";
    std::filesystem::create_directories(outDir);

    std::cout << "\n=== Milestone 5 Quantitative & Visual Verification ===\n";

    glfwSetWindowSize(window, 1920, 1080);
    glfwPollEvents();
    glfwSwapInterval(0);

    auto& cfg = pipeline.config();
    camera.reset();
    camera.setBeta(glm::vec3(0.0f));

    // ------------------------------------------------------------------------
    // Check 1: Linear Clamped vs ACES vs ACES + Physical Bloom Triptych
    // ------------------------------------------------------------------------
    cfg.renderScale = 0.5f; // 960x540
    cfg.offlineAccum = false;
    cfg.debugView = 0;
    cfg.skyboxMode = 1;
    cfg.gridOpacity = 0.12f;
    cfg.starIntensity = 1.0f;
    cfg.exposure = 1.0f;
    cfg.metricType = static_cast<int>(MetricType::Kerr);
    cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    cfg.adaptiveTol = 1e-4f;
    cfg.maxSteps = 512;
    cfg.bhMass = 1.0f;
    cfg.spinA = 0.99f;
    cfg.diskEnabled = true;
    cfg.diskMode = static_cast<int>(DiskMode::PlanarThin);
    cfg.diskInnerR = static_cast<float>(kerrProgradeIsco(1.0, 0.99));
    cfg.diskOuterR = 16.0f;
    cfg.diskBaseTemp = 6500.0f;
    cfg.diskBrightness = 2.2f;
    cfg.beamingEnabled = true;
    cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    cfg.aberrationEnabled = true;
    cfg.earlyTermEnabled = true;
    cfg.leapfrogEnabled = true;
    cfg.occupancyGridEnabled = true;

    // Ensure 960x540 render target size
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();

    // 1. Linear Clamped
    cfg.toneMapMode = 0;
    cfg.bloomEnabled = false;
    pipeline.exportFramePng(outDir / "m5_linear_clamped.png", camera, 16);

    // 2. ACES without Bloom
    cfg.toneMapMode = 1;
    cfg.bloomEnabled = false;
    pipeline.exportFramePng(outDir / "m5_aces_no_bloom.png", camera, 16);

    // 3. ACES + Physical Bloom
    cfg.toneMapMode = 1;
    cfg.bloomEnabled = true;
    cfg.bloomStrength = 0.28f;
    cfg.bloomThreshold = 1.0f;
    cfg.bloomKnee = 0.5f;
    cfg.bloomRadius = 1.25f;
    pipeline.exportFramePng(outDir / "m5_aces_bloom.png", camera, 16);

    LoadedImage imgLin, imgAces, imgBloom;
    if (!loadRgbPng(outDir / "m5_linear_clamped.png", imgLin) ||
        !loadRgbPng(outDir / "m5_aces_no_bloom.png", imgAces) ||
        !loadRgbPng(outDir / "m5_aces_bloom.png", imgBloom)) {
        std::cerr << "[FAIL] Failed to load exported triptych PNGs.\n";
        return false;
    }

    auto measureImageStats = [](const LoadedImage& img, double& outClippedFrac, double& outMeanLum) {
        size_t clipped = 0;
        double sumLum = 0.0;
        size_t nPix = static_cast<size_t>(img.w) * img.h;
        for (size_t i = 0; i < nPix; ++i) {
            double r = img.rgb[i * 3 + 0] / 255.0;
            double g = img.rgb[i * 3 + 1] / 255.0;
            double b = img.rgb[i * 3 + 2] / 255.0;
            if (img.rgb[i * 3 + 0] >= 254) ++clipped;
            if (img.rgb[i * 3 + 1] >= 254) ++clipped;
            if (img.rgb[i * 3 + 2] >= 254) ++clipped;
            sumLum += 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }
        outClippedFrac = static_cast<double>(clipped) / static_cast<double>(nPix * 3);
        outMeanLum = sumLum / static_cast<double>(nPix);
    };

    double clipLin = 0.0, lumLin = 0.0;
    double clipAces = 0.0, lumAces = 0.0;
    double clipBloom = 0.0, lumBloom = 0.0;
    measureImageStats(imgLin, clipLin, lumLin);
    measureImageStats(imgAces, clipAces, lumAces);
    measureImageStats(imgBloom, clipBloom, lumBloom);

    // Check dark Kerr shadow interior stays crisp (< 0.10) even with Bloom halo around photon ring
    double shadowSum = 0.0;
    size_t shadowCnt = 0;
    int sx0 = static_cast<int>(imgBloom.w * 0.50);
    int sx1 = static_cast<int>(imgBloom.w * 0.56);
    int sy0 = static_cast<int>(imgBloom.h * 0.32);
    int sy1 = static_cast<int>(imgBloom.h * 0.40);
    for (int y = sy0; y < sy1; ++y) {
        for (int x = sx0; x < sx1; ++x) {
            size_t idx = (static_cast<size_t>(y) * imgBloom.w + x) * 3;
            double lum = (0.2126 * imgBloom.rgb[idx] + 0.7152 * imgBloom.rgb[idx + 1] + 0.0722 * imgBloom.rgb[idx + 2]) / 255.0;
            shadowSum += lum;
            ++shadowCnt;
        }
    }
    double centerShadowLum = shadowSum / static_cast<double>(shadowCnt);

    if (clipLin <= 3.0 * std::max(clipAces, 1e-6)) {
        std::cerr << "[FAIL] Linear vs ACES highlight preservation check failed: clipLin="
                  << clipLin << ", clipAces=" << clipAces << "\n";
        return false;
    }
    if (lumBloom <= lumAces * 1.01 || centerShadowLum >= 0.10) {
        std::cerr << "[FAIL] Physical Bloom check failed: lumBloom=" << lumBloom
                  << ", lumAces=" << lumAces << ", centerShadowLum=" << centerShadowLum << "\n";
        return false;
    }

    // Build 1440x540 3-panel centered triptych (Linear Clamped | ACES | ACES + Bloom)
    {
        const int pw = 480;
        const int ph = imgLin.h;
        const int W = pw * 3;
        const int xCrop = (imgLin.w - pw) / 2;
        std::vector<std::uint8_t> tri(static_cast<size_t>(W) * ph * 3, 0);
        const LoadedImage* panels[3] = {&imgLin, &imgAces, &imgBloom};
        for (int p = 0; p < 3; ++p) {
            for (int y = 0; y < ph; ++y) {
                for (int x = 0; x < pw; ++x) {
                    size_t dstIdx = (static_cast<size_t>(y) * W + (p * pw + x)) * 3;
                    if (p > 0 && x < 2) {
                        tri[dstIdx + 0] = 24;
                        tri[dstIdx + 1] = 24;
                        tri[dstIdx + 2] = 28;
                    } else {
                        size_t srcIdx = (static_cast<size_t>(y) * panels[p]->w + (xCrop + x)) * 3;
                        tri[dstIdx + 0] = panels[p]->rgb[srcIdx + 0];
                        tri[dstIdx + 1] = panels[p]->rgb[srcIdx + 1];
                        tri[dstIdx + 2] = panels[p]->rgb[srcIdx + 2];
                    }
                }
            }
        }
        stbi_write_png((outDir / "m5_bloom_triptych.png").string().c_str(), W, ph, 3, tri.data(), W * 3);
    }

    std::cout << std::setprecision(4)
              << "[PASS] Triptych Highlight & Bloom Check: clipped fraction Linear="
              << (clipLin * 100.0) << "% vs ACES=" << (clipAces * 100.0) << "% ("
              << (clipLin / std::max(clipAces, 1e-6)) << "x fewer clipped), "
              << "meanLum NO_BLOOM=" << lumAces << " -> BLOOM=" << lumBloom
              << " (+ " << ((lumBloom / lumAces - 1.0) * 100.0) << "%), centerShadow=" << centerShadowLum << "\n";

    // ------------------------------------------------------------------------
    // Check 2: Bloom GPU Compute Overhead Benchmark (960x540 & 1920x1080)
    // ------------------------------------------------------------------------
    cfg.maxSteps = 260;
    cfg.bloomStrength = 0.28f;
    cfg.offlineAccum = false;

    std::ofstream perfCsv(outDir / "m5_bloom_perf.csv");
    perfCsv << "Resolution,BloomEnabled,RaymarchMs,BloomMs,ViewportMs,ViewportFPS\n";

    double bloomMs1080 = 999.0;
    auto benchBloom = [&](float scale, const char* resLabel, bool bloomOn, int warmup, int timed) {
        cfg.renderScale = scale;
        cfg.bloomEnabled = bloomOn;

        for (int w = 0; w < warmup; ++w) {
            pipeline.renderFrame(camera, 1920, 1080);
            glfwSwapBuffers(window);
        }
        glFinish();

        double raySum = 0.0, bloomSum = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int f = 0; f < timed; ++f) {
            pipeline.renderFrame(camera, 1920, 1080);
            glfwSwapBuffers(window);
            raySum += pipeline.telemetry().computeKernelMs;
            bloomSum += pipeline.telemetry().bloomMs;
        }
        glFinish();
        auto t1 = std::chrono::steady_clock::now();

        double viewMs = std::chrono::duration<double, std::milli>(t1 - t0).count() / timed;
        double fps = 1000.0 / viewMs;
        double rayMs = raySum / timed;
        double bMs = bloomSum / timed;
        if (scale > 0.9f && bloomOn) {
            bloomMs1080 = bMs;
        }
        perfCsv << resLabel << "," << (bloomOn ? 1 : 0) << "," << rayMs << ","
                << bMs << "," << viewMs << "," << fps << "\n";
        std::cout << "[BENCH][" << resLabel << "] Bloom=" << (bloomOn ? "ON " : "OFF")
                  << " | Raymarch=" << rayMs << " ms | Bloom=" << bMs
                  << " ms | Full Viewport=" << viewMs << " ms (" << fps << " FPS)\n";
    };

    benchBloom(0.5f, "960x540", false, 3, 6);
    benchBloom(0.5f, "960x540", true,  3, 6);
    benchBloom(1.0f, "1920x1080", false, 3, 4);
    benchBloom(1.0f, "1920x1080", true,  3, 4);

    if (bloomMs1080 >= 15.0) {
        std::cerr << "[FAIL] 1080p Bloom GPU overhead too high: " << bloomMs1080 << " ms (need < 15 ms)\n";
        return false;
    }
    std::cout << "[PASS] 1080p Physical Bloom overhead: " << bloomMs1080 << " ms (< 15.0 ms)\n";

    // ------------------------------------------------------------------------
    // Check 3: Offline Keyframed Sequence Export & 2x4 Contact Sheet
    // ------------------------------------------------------------------------
    cfg.bloomEnabled = true;
    cfg.bloomStrength = 0.25f;

    auto verifySequence = [&](SequencePreset preset, const std::filesystem::path& seqDir, const char* label) -> bool {
        SequenceConfig sc;
        sc.outputDir = seqDir;
        sc.preset = preset;
        sc.frameCount = 8;
        sc.sppPerFrame = 8;
        sc.width = 960;
        sc.height = 540;

        std::string summary;
        if (!exportCameraSequence(pipeline, camera, sc, summary)) {
            std::cerr << "[FAIL] Sequence export failed (" << label << "): " << summary << "\n";
            return false;
        }

        for (int f = 0; f < sc.frameCount; ++f) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "frame_%04d.png", f);
            auto fp = seqDir / fname;
            if (!std::filesystem::exists(fp) || std::filesystem::file_size(fp) <= 20480) {
                std::cerr << "[FAIL] Missing or tiny sequence frame: " << fp << "\n";
                return false;
            }
        }

        LoadedImage f0, f7;
        if (!loadRgbPng(seqDir / "frame_0000.png", f0) ||
            !loadRgbPng(seqDir / "frame_0007.png", f7)) {
            std::cerr << "[FAIL] Failed reloading sequence endpoint frames for " << label << "\n";
            return false;
        }
        double rmsMotion = computeRmsPng(f0, f7);
        if (rmsMotion <= 0.02) {
            std::cerr << "[FAIL] Sequence motion too small for " << label << ": RMS=" << rmsMotion << "\n";
            return false;
        }
        std::cout << "[PASS] Offline Sequence [" << label << "]: 8 frames exported (960x540, 8 SPP), endpoint RMS delta="
                  << rmsMotion << " (> 0.02)\n";
        return true;
    };

    auto kerrSeqDir = outDir / "seq_kerr";
    auto whSeqDir = outDir / "seq_wormhole";
    if (!verifySequence(SequencePreset::KerrFlyby, kerrSeqDir, "Kerr a=0.99 Flyby")) return false;
    if (!verifySequence(SequencePreset::WormholeTraversal, whSeqDir, "Wormhole Throat Approach")) return false;

    // Build 2x4 contact sheet (1920x540, each tile 480x270)
    {
        const int tw = 480;
        const int th = 270;
        const int sheetW = tw * 4;
        const int sheetH = th * 2;
        std::vector<std::uint8_t> sheet(static_cast<size_t>(sheetW) * sheetH * 3, 0);

        const int picks[4] = {0, 2, 5, 7};
        const std::filesystem::path rowDirs[2] = {kerrSeqDir, whSeqDir};

        for (int row = 0; row < 2; ++row) {
            for (int col = 0; col < 4; ++col) {
                char fname[64];
                std::snprintf(fname, sizeof(fname), "frame_%04d.png", picks[col]);
                LoadedImage src;
                if (!loadRgbPng(rowDirs[row] / fname, src)) continue;

                for (int y = 0; y < th; ++y) {
                    int sy = std::min(y * 2, src.h - 2);
                    for (int x = 0; x < tw; ++x) {
                        int sx = std::min(x * 2, src.w - 2);
                        size_t dstIdx = (static_cast<size_t>(row * th + y) * sheetW + (col * tw + x)) * 3;
                        for (int c = 0; c < 3; ++c) {
                            int sum = src.rgb[(static_cast<size_t>(sy) * src.w + sx) * 3 + c]
                                    + src.rgb[(static_cast<size_t>(sy) * src.w + sx + 1) * 3 + c]
                                    + src.rgb[(static_cast<size_t>(sy + 1) * src.w + sx) * 3 + c]
                                    + src.rgb[(static_cast<size_t>(sy + 1) * src.w + sx + 1) * 3 + c];
                            sheet[dstIdx + c] = static_cast<std::uint8_t>((sum + 2) / 4);
                        }
                    }
                }
            }
        }
        stbi_write_png((outDir / "m5_sequence_contact_sheet.png").string().c_str(),
                       sheetW, sheetH, 3, sheet.data(), sheetW * 3);
    }

    std::cout << "=== Milestone 5 Verification Complete (Outputs in " << outDir << ") ===\n\n";
    return true;
}

} // namespace rs
