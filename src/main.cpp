#include "core/Camera.hpp"
#include "physics/SpectrumLUT.hpp"
#include "physics/geodesic_reference.hpp"
#include "renderer/RenderPipeline.hpp"
#include "renderer/SequenceExporter.hpp"
#include "verification/VerificationSuite.hpp"
#include "verification/VerifyM2.hpp"
#include "verification/VerifyM3.hpp"
#include "verification/VerifyM4.hpp"
#include "verification/VerifyM5.hpp"

#include <glad/gl.h>
#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::filesystem::path resolveResourceDir(const char* argv0, const std::string& folderName) {
#ifdef RS_SOURCE_DIR
    std::filesystem::path srcCandidate = std::filesystem::path(RS_SOURCE_DIR) / folderName;
    if (std::filesystem::exists(srcCandidate)) {
        return srcCandidate;
    }
#endif
    if (argv0) {
        std::filesystem::path exeCandidate = std::filesystem::path(argv0).parent_path() / folderName;
        if (std::filesystem::exists(exeCandidate)) {
            return exeCandidate;
        }
    }
    return std::filesystem::current_path() / folderName;
}

double computeRmsDiffRgb(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return -1.0;
    double sumSq = 0.0;
    size_t nPix = a.size() / 4;
    for (size_t i = 0; i < nPix; ++i) {
        for (int c = 0; c < 3; ++c) {
            double d = static_cast<double>(a[i * 4 + c]) - static_cast<double>(b[i * 4 + c]);
            sumSq += d * d;
        }
    }
    return std::sqrt(sumSq / static_cast<double>(nPix * 3));
}

constexpr float kBrightPerDensity = 3.10f;
constexpr float kTauPerDensity = 0.72f;

void applyShowcaseCamera(rs::Camera& cam) {
    cam.reset();
    cam.setOrbitDistance(11.5f);
    cam.setFovDegrees(90.0f);
    // Match Web showcase camera angle: yaw=0.22 rad, pitch=0.16 rad above equator
    cam.processMouseDrag(-12.605f / 0.15f, 1.167f / 0.15f);
}

void configureShowcaseScene(rs::RenderPipeline& pipeline,
                            rs::Camera& camera,
                            rs::RuntimePreset preset,
                            float diskDensity = 1.35f) {
    pipeline.applyPreset(preset);
    applyShowcaseCamera(camera);
    auto& cfgInit = pipeline.config();
    cfgInit.metricType = static_cast<int>(rs::MetricType::Kerr);
    cfgInit.integratorType = static_cast<int>(rs::IntegratorType::CashKarpAdaptive);
    cfgInit.bhMass = 1.0f;
    cfgInit.spinA = 0.94f;
    cfgInit.diskEnabled = true;
    cfgInit.diskMode = static_cast<int>(rs::DiskMode::Volumetric3D);
    // Exact relativistic prograde ISCO (2.024M at M=1, a=0.94)
    cfgInit.diskInnerR = static_cast<float>(rs::physics::kerrProgradeIsco(1.0, 0.94));
    cfgInit.diskOuterR = 11.5f;
    cfgInit.diskBaseTemp = 6800.0f;
    cfgInit.diskBrightness = diskDensity * kBrightPerDensity;
    cfgInit.diskHalfHeight = 0.28f;
    cfgInit.volOpticalDepth = diskDensity * kTauPerDensity;
    cfgInit.volTurbulence = 0.90f;
    cfgInit.volStepSize = 0.28f;
    cfgInit.beamingEnabled = true;
    cfgInit.spectralMode = static_cast<int>(rs::SpectralMode::SpectralLUT);
    cfgInit.diskRotationEnabled = true;
    cfgInit.diskTimeScale = 3.0f;
    cfgInit.skyboxMode = 0; // Crisp resolution-independent Procedural GLSL Skybox
    cfgInit.gridOpacity = 0.05f;
    cfgInit.exposure = 1.25f;
    cfgInit.bloomEnabled = true;
    cfgInit.bloomStrength = 0.12f;
    cfgInit.bloomThreshold = 1.80f;
    cfgInit.bloomKnee = 0.35f;
    cfgInit.bloomRadius = 0.60f;
}

std::filesystem::path loadPreferredShowcaseSkybox(rs::RenderPipeline& pipeline,
                                                  const std::filesystem::path& assetDir,
                                                  float starIntensity = 2.8f) {
    const std::filesystem::path customStarMap = assetDir / "universe_a.hdr";
    std::filesystem::path resolved = assetDir / "default_skybox.hdr";
    if (std::filesystem::exists(customStarMap)) {
        std::string skyErr;
        if (pipeline.loadSkyboxHdr(customStarMap.string(), skyErr)) {
            pipeline.config().starIntensity = starIntensity;
            resolved = customStarMap;
        } else {
            std::cerr << "[WARN] Failed loading custom skybox: " << skyErr << "\n";
        }
    }
    return resolved;
}

bool runSmokeTest(rs::RenderPipeline& pipeline, rs::Camera& camera) {
    using rs::physics::Vec3;
    auto ray = rs::physics::initPrimaryRay<double>(
        Vec3<double>{0.0, 0.0, 18.0},
        Vec3<double>{0.0, 0.0, -1.0},
        Vec3<double>{1.0, 0.0, 0.0},
        Vec3<double>{0.0, 1.0, 0.0},
        0.0, 0.0,
        std::tan(30.0 * 3.14159265358979 / 180.0),
        16.0 / 9.0
    );
    double lenErr = std::abs(rs::physics::length(ray.dir) - 1.0);
    if (lenErr > 1e-12) {
        std::cerr << "[FAIL] CPU reference ray normalization error: " << lenErr << "\n";
        return false;
    }

    pipeline.applyPreset(rs::RuntimePreset::Realtime1080p);
    // Warm up GPU clocks & D3D12/OpenGL shader JIT before timing
    for (int i = 0; i < 16; ++i) {
        pipeline.renderFrame(camera, 1920, 1080);
    }
    pipeline.drainGpuTimers();
    pipeline.setBenchmarkTimingMode(true);

    const int kSmokeTimedFrames = 12;
    double kernelSumMs = 0.0;
    for (int i = 0; i < kSmokeTimedFrames; ++i) {
        pipeline.renderFrame(camera, 1920, 1080);
        kernelSumMs += pipeline.telemetry().computeKernelMs;
    }
    glFinish();
    pipeline.setBenchmarkTimingMode(false);

    const double avgKernelMs = kernelSumMs / static_cast<double>(kSmokeTimedFrames);
    const auto& tel = pipeline.telemetry();
    std::cout << "[PASS] 1080p Interactive dispatch: "
              << tel.renderWidth << "x" << tel.renderHeight
              << ", kernel=" << avgKernelMs << " ms"
              << ", avgSteps=" << tel.avgStepsPerRay
              << ", maxSteps=" << tel.maxStepsPerRay << "\n";

    pipeline.applyPreset(rs::RuntimePreset::DevIGPU);
    pipeline.renderFrame(camera, 1920, 1080);

    std::filesystem::path exportDir = std::filesystem::current_path() / "exports";
    std::filesystem::path pngPath = exportDir / "smoke_test.png";
    std::filesystem::path hdrPath = exportDir / "smoke_test.hdr";

    if (!pipeline.exportFramePng(pngPath, camera, 4)) {
        std::cerr << "[FAIL] Failed to export PNG to " << pngPath << "\n";
        return false;
    }
    if (!pipeline.exportFrameHdr(hdrPath, camera, 4)) {
        std::cerr << "[FAIL] Failed to export HDR to " << hdrPath << "\n";
        return false;
    }
    std::cout << "[PASS] Offline 4-SPP exports written:\n"
              << "  PNG: " << pngPath << " (" << std::filesystem::file_size(pngPath) << " bytes)\n"
              << "  HDR: " << hdrPath << " (" << std::filesystem::file_size(hdrPath) << " bytes)\n";
    return true;
}

bool runMilestone1Verification(GLFWwindow* window, rs::RenderPipeline& pipeline, rs::Camera& camera) {
    std::filesystem::path outDir = std::filesystem::current_path() / "exports" / "verify_m1";
    std::filesystem::create_directories(outDir);

    std::cout << "\n=== Milestone 1 Acceptance Verification ===\n";

    // 1. Camera 6-DOF & Orbit Zoom Verification
    camera.reset();
    camera.setBeta(glm::vec3(0.0f));
    {
        auto& cfg = pipeline.config();
        cfg.metricType = static_cast<int>(rs::MetricType::Flat);
        cfg.diskEnabled = false;
        cfg.bloomEnabled = false;
        cfg.debugView = 0;
        cfg.toneMapMode = 1;
        cfg.exposure = 1.0f;
        cfg.starIntensity = 1.0f;
        cfg.gridOpacity = 0.25f;
        cfg.showCalibrationSphere = true;
        cfg.renderScale = 0.5f;
        cfg.offlineAccum = false;
    }
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();

    std::vector<float> bufBefore;
    int w0 = 0, h0 = 0;
    pipeline.readBackHdrOutput(bufBefore, w0, h0);
    float distBefore = camera.orbitDistance();

    // Simulate W key zoom-in + mouse scroll zoom-in in Orbit mode
    camera.processKeyboard(0.25f, true, false, false, false, false, false, false);
    camera.processScroll(3.0f);
    float distAfter = camera.orbitDistance();
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();

    std::vector<float> bufAfter;
    pipeline.readBackHdrOutput(bufAfter, w0, h0);
    double orbitZoomDiff = computeRmsDiffRgb(bufBefore, bufAfter);
    if (!(distAfter < distBefore && orbitZoomDiff > 1e-4)) {
        std::cerr << "[FAIL] Orbit W/Scroll zoom check failed (dist "
                  << distBefore << " -> " << distAfter << ", rmsDiff=" << orbitZoomDiff << ")\n";
        return false;
    }
    std::cout << "[PASS] Orbit Camera W/Scroll zoom: orbitDistance "
              << distBefore << " -> " << distAfter
              << ", image RMS delta=" << orbitZoomDiff << "\n";

    // Test Free-Flight 6-DOF translation & scroll FOV zoom
    camera.setMode(rs::CameraMode::FreeFlight);
    glm::vec3 posBefore = camera.basis().position;
    float fovBefore = camera.fovDegrees();
    camera.processKeyboard(0.25f, true, false, false, true, true, false, true);
    camera.processScroll(2.0f);
    glm::vec3 posAfter = camera.basis().position;
    float fovAfter = camera.fovDegrees();
    if (glm::length(posAfter - posBefore) < 0.1f || std::abs(fovAfter - fovBefore) < 0.5f) {
        std::cerr << "[FAIL] Free-Flight 6-DOF/FOV check failed.\n";
        return false;
    }
    std::cout << "[PASS] Free-Flight 6-DOF + FOV zoom: |dPos|="
              << glm::length(posAfter - posBefore)
              << ", FOV " << fovBefore << " -> " << fovAfter << " deg\n";

    // 2. HDR Equirectangular Skybox & ACES vs Linear Clamped Check
    camera.reset();
    pipeline.config().showCalibrationSphere = true;
    pipeline.config().skyboxMode = 1;
    pipeline.config().exposure = 1.5f;
    pipeline.config().toneMapMode = 0; // Linear Clamped
    pipeline.exportFramePng(outDir / "m1_linear_clamped.png", camera, 4);
    pipeline.config().toneMapMode = 1; // ACES Filmic
    pipeline.exportFramePng(outDir / "m1_aces_filmic.png", camera, 4);

    std::vector<float> hdrBuf;
    pipeline.readBackHdrOutput(hdrBuf, w0, h0);
    float maxRadiance = 0.0f;
    size_t hdrAbove1Count = 0;
    size_t totalPixels = hdrBuf.size() / 4;
    for (size_t i = 0; i < totalPixels; ++i) {
        float lum = std::max({hdrBuf[i * 4 + 0], hdrBuf[i * 4 + 1], hdrBuf[i * 4 + 2]});
        maxRadiance = std::max(maxRadiance, lum);
        if (lum * pipeline.config().exposure > 1.0f) {
            ++hdrAbove1Count;
        }
    }
    if (maxRadiance <= 1.0f || hdrAbove1Count == 0) {
        std::cerr << "[FAIL] HDR skybox dynamic range check failed (maxRadiance=" << maxRadiance << ")\n";
        return false;
    }
    std::cout << "[PASS] HDR Skybox & ACES: maxRadiance=" << maxRadiance
              << ", pixels > 1.0 after exposure=" << hdrAbove1Count
              << " / " << totalPixels << " (saved m1_linear_clamped.png & m1_aces_filmic.png)\n";

    // 3. Offline Multi-sample Accumulation Convergence (1 SPP vs 16 SPP vs 64 SPP)
    pipeline.config().exposure = 1.0f;
    pipeline.config().toneMapMode = 1;
    pipeline.exportFramePng(outDir / "m1_1spp.png", camera, 1);
    std::vector<float> buf1;
    pipeline.readBackHdrOutput(buf1, w0, h0);

    pipeline.exportFramePng(outDir / "m1_16spp.png", camera, 16);
    std::vector<float> buf16;
    pipeline.readBackHdrOutput(buf16, w0, h0);

    pipeline.exportFramePng(outDir / "m1_64spp.png", camera, 64);
    std::vector<float> buf64;
    pipeline.readBackHdrOutput(buf64, w0, h0);

    double diff1To16 = computeRmsDiffRgb(buf1, buf16);
    double diff16To64 = computeRmsDiffRgb(buf16, buf64);
    if (!(diff1To16 > 0.0 && diff16To64 < diff1To16)) {
        std::cerr << "[FAIL] Offline accumulation convergence check failed ("
                  << diff1To16 << " vs " << diff16To64 << ")\n";
        return false;
    }
    std::cout << "[PASS] Offline Accumulation Convergence: RMS(1->16 SPP)=" << diff1To16
              << " > RMS(16->64 SPP)=" << diff16To64 << "\n";

    // 4. Dual Performance Measurement: Kernel ms + End-to-End Full Viewport FPS (with ImGui + SwapBuffers)
    glfwSetWindowSize(window, 1920, 1080);
    glfwPollEvents();
    glfwSwapInterval(0);

    auto benchmarkPreset = [&](rs::RuntimePreset preset, const char* label) {
        pipeline.applyPreset(preset);
        for (int i = 0; i < 16; ++i) {
            pipeline.renderFrame(camera, 1920, 1080);
            glfwSwapBuffers(window);
        }
        pipeline.drainGpuTimers();
        pipeline.setBenchmarkTimingMode(true);

        const int kFrames = 60;
        double kernelSumMs = 0.0;
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kFrames; ++i) {
            glfwPollEvents();
            pipeline.renderFrame(camera, 1920, 1080);

            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();
            if (ImGui::Begin("Benchmark Overlay")) {
                ImGui::Text("Benchmarking %s", label);
            }
            ImGui::End();
            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

            glfwSwapBuffers(window);
            kernelSumMs += pipeline.telemetry().computeKernelMs;
        }
        glFinish();
        auto t1 = std::chrono::steady_clock::now();
        pipeline.setBenchmarkTimingMode(false);
        double totalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double avgFrameMs = totalMs / kFrames;
        double actualFps = 1000.0 / avgFrameMs;
        double avgKernelMs = kernelSumMs / kFrames;
        const auto& tel = pipeline.telemetry();
        std::cout << "[BENCH] " << label << " (" << tel.renderWidth << "x" << tel.renderHeight << "): "
                  << "Kernel=" << avgKernelMs << " ms | "
                  << "Full Viewport=" << avgFrameMs << " ms (" << actualFps << " FPS)\n";
    };

    benchmarkPreset(rs::RuntimePreset::DevIGPU, "Dev-iGPU 0.5x");
    benchmarkPreset(rs::RuntimePreset::Realtime1080p, "Realtime-1080p 1.0x");

    std::cout << "=== Milestone 1 Verification Complete (Outputs in " << outDir << ") ===\n\n";
    return true;
}

bool runExportSequencesCli(rs::RenderPipeline& pipeline,
                           rs::Camera& camera,
                           const std::filesystem::path& assetDir,
                           int frames,
                           int spp,
                           int width,
                           int height,
                           const std::string& presetArg) {
    configureShowcaseScene(pipeline, camera, rs::RuntimePreset::OfflineHQ);
    loadPreferredShowcaseSkybox(pipeline, assetDir);

    const std::filesystem::path exportsDir = std::filesystem::current_path() / "exports";
    std::filesystem::create_directories(exportsDir);

    // Export 1080p static showcase beauty still (PNG + HDR) framing the full disk before camera flyby
    {
        camera.setMode(rs::CameraMode::FreeFlight);
        const glm::vec3 showcasePos(0.0f, 3.8f, 18.0f);
        camera.setPosition(showcasePos);
        const glm::vec3 dir = glm::normalize(-showcasePos);
        camera.pitchDegMutable() = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
        camera.yawDegMutable() = glm::degrees(std::atan2(dir.z, dir.x));
        camera.setFovDegrees(54.0f);
        camera.processMouseDrag(1e-4f, 0.0f);
    }
    pipeline.renderFrame(camera, 1920, 1080);
    glFinish();
    const auto showcasePng = exportsDir / "showcase_kerr_1080p.png";
    const auto showcaseHdr = exportsDir / "showcase_kerr_1080p.hdr";
    const int stillSpp = std::max(16, spp);
    if (!pipeline.exportFramePng(showcasePng, camera, stillSpp) ||
        !pipeline.exportFrameHdr(showcaseHdr, camera, stillSpp)) {
        std::cerr << "[FAIL] Failed exporting 1080p showcase PNG/HDR stills.\n";
        return false;
    }
    std::cout << "[PASS] Exported 1080p showcase still (" << stillSpp << " SPP): "
              << showcasePng << " & " << showcaseHdr << "\n";

    auto exportOne = [&](rs::SequencePreset preset, const char* dirName, const char* label) -> bool {
        rs::SequenceConfig seqCfg;
        seqCfg.preset = preset;
        seqCfg.outputDir = exportsDir / dirName;
        seqCfg.frameCount = frames;
        seqCfg.sppPerFrame = spp;
        seqCfg.width = width;
        seqCfg.height = height;

        std::string summary;
        std::cout << "[INFO] Exporting offline sequence [" << label << "]: "
                  << frames << " frames @ " << width << "x" << height
                  << ", " << spp << " SPP -> " << seqCfg.outputDir << "\n" << std::flush;
        if (!rs::exportCameraSequence(pipeline, camera, seqCfg, summary)) {
            std::cerr << "[FAIL] Sequence export failed (" << label << "): " << summary << "\n";
            return false;
        }
        std::cout << "[PASS] " << summary << "\n";
        return true;
    };

    if (presetArg == "all" || presetArg == "kerr") {
        if (!exportOne(rs::SequencePreset::KerrFlyby, "seq_kerr", "Kerr a=0.99 Flyby")) {
            return false;
        }
    }
    if (presetArg == "all" || presetArg == "wormhole") {
        if (!exportOne(rs::SequencePreset::WormholeTraversal, "seq_wormhole", "Wormhole Throat Approach")) {
            return false;
        }
    }
    if (presetArg != "all" && presetArg != "kerr" && presetArg != "wormhole") {
        std::cerr << "[FAIL] Unknown --seq-preset value: " << presetArg << " (expected all|kerr|wormhole)\n";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    bool smokeTest = false;
    bool verifyM1 = false;
    bool verifyM2 = false;
    bool verifyM3 = false;
    bool verifyM4 = false;
    bool verifyM5 = false;
    bool verifyAll = false;
    bool exportSequences = false;
    int seqFramesCli = 90;
    int seqSppCli = 16;
    int seqWidthCli = 1280;
    int seqHeightCli = 720;
    std::string seqPresetCli = "all";

    auto parsePositiveInt = [&](int& idx, int minVal, const char* flag) -> int {
        if (idx + 1 >= argc) {
            std::cerr << "Missing integer value after " << flag << "\n";
            std::exit(2);
        }
        int val = std::atoi(argv[++idx]);
        if (val < minVal) {
            std::cerr << "Invalid value for " << flag << ": " << val << " (must be >= " << minVal << ")\n";
            std::exit(2);
        }
        return val;
    };

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::cout
                << "Relativity Studio CLI\n"
                << "  (no flags)           Launch interactive Desktop viewport\n"
                << "  --smoke-test         Run 1080p dispatch + 4-SPP PNG/HDR smoke test\n"
                << "  --verify             Run full Milestone 1-5 verification suite\n"
                << "  --verify-m1..m5      Run an individual milestone verification\n"
                << "  --export-sequences   Export 1080p showcase PNG/HDR + offline camera sequences\n"
                << "  --seq-preset <name>  all (default), kerr, or wormhole\n"
                << "  --seq-frames <N>     Frames per sequence (default 90, >= 2)\n"
                << "  --seq-spp <S>        Samples per pixel per frame (default 16, >= 1)\n"
                << "  --seq-width <W>      Sequence frame width (default 1280)\n"
                << "  --seq-height <H>     Sequence frame height (default 720)\n";
            return 0;
        }
        if (std::strcmp(argv[i], "--smoke-test") == 0) smokeTest = true;
        else if (std::strcmp(argv[i], "--verify-m1") == 0) verifyM1 = true;
        else if (std::strcmp(argv[i], "--verify-m2") == 0) verifyM2 = true;
        else if (std::strcmp(argv[i], "--verify-m3") == 0) verifyM3 = true;
        else if (std::strcmp(argv[i], "--verify-m4") == 0) verifyM4 = true;
        else if (std::strcmp(argv[i], "--verify-m5") == 0) verifyM5 = true;
        else if (std::strcmp(argv[i], "--verify") == 0) verifyAll = true;
        else if (std::strcmp(argv[i], "--export-sequences") == 0) exportSequences = true;
        else if (std::strcmp(argv[i], "--seq-frames") == 0) seqFramesCli = parsePositiveInt(i, 2, "--seq-frames");
        else if (std::strcmp(argv[i], "--seq-spp") == 0) seqSppCli = parsePositiveInt(i, 1, "--seq-spp");
        else if (std::strcmp(argv[i], "--seq-width") == 0) seqWidthCli = parsePositiveInt(i, 64, "--seq-width");
        else if (std::strcmp(argv[i], "--seq-height") == 0) seqHeightCli = parsePositiveInt(i, 64, "--seq-height");
        else if (std::strcmp(argv[i], "--seq-preset") == 0) {
            if (i + 1 >= argc) {
                std::cerr << "Missing value after --seq-preset\n";
                return 2;
            }
            seqPresetCli = argv[++i];
        } else {
            std::cerr << "Unknown argument: " << argv[i] << " (pass --help for usage)\n";
            return 2;
        }
    }

    glfwSetErrorCallback([](int error, const char* description) {
        std::cerr << "GLFW Error (" << error << "): " << (description ? description : "unknown") << "\n";
    });

    if (!glfwInit()) {
        std::cerr << "Failed to initialize GLFW.\n";
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    if (smokeTest || exportSequences) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    }

    // Query monitor DPI, native aspect ratio, and workarea so the initial window matches the screen aspect ratio
    float dpiScale = 1.0f;
    int initWinW = 1280;
    int initWinH = 720;
    if (GLFWmonitor* primary = glfwGetPrimaryMonitor()) {
        float xscale = 1.0f, yscale = 1.0f;
        glfwGetMonitorContentScale(primary, &xscale, &yscale);
        dpiScale = std::max(1.0f, std::max(xscale, yscale));

        int screenW = 1920, screenH = 1080;
        if (const GLFWvidmode* mode = glfwGetVideoMode(primary)) {
            if (mode->width > 0 && mode->height > 0) {
                screenW = mode->width;
                screenH = mode->height;
            }
        }

        int wx = 0, wy = 0, ww = 0, wh = 0;
        glfwGetMonitorWorkarea(primary, &wx, &wy, &ww, &wh);
        if (ww <= 0 || wh <= 0) {
            ww = screenW;
            wh = screenH;
        }

        const float aspect = static_cast<float>(screenW) / static_cast<float>(screenH);
        const float maxW = static_cast<float>(ww) * 0.88f;
        const float maxH = static_cast<float>(wh) * 0.88f;
        if (maxW / maxH > aspect) {
            initWinH = std::max(360, static_cast<int>(std::lround(maxH)));
            initWinW = std::max(640, static_cast<int>(std::lround(initWinH * aspect)));
        } else {
            initWinW = std::max(640, static_cast<int>(std::lround(maxW)));
            initWinH = std::max(360, static_cast<int>(std::lround(initWinW / aspect)));
        }
    }

    GLFWwindow* window = glfwCreateWindow(initWinW, initWinH, "Relativity Studio", nullptr, nullptr);
    if (!window) {
        std::cerr << "Failed to create OpenGL 4.6 window/context.\n";
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);

    if (!gladLoadGL(reinterpret_cast<GLADloadfunc>(glfwGetProcAddress))) {
        std::cerr << "Failed to initialize GLAD (OpenGL 4.6).\n";
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    const char* glVendor = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
    const char* glRenderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const char* glVersion = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    std::cout << "GPU: " << (glVendor ? glVendor : "?") << " | "
              << (glRenderer ? glRenderer : "?") << " | OpenGL "
              << (glVersion ? glVersion : "?") << " | DPI Scale: " << dpiScale << "x\n";

    std::filesystem::path shaderDir = resolveResourceDir(argc > 0 ? argv[0] : nullptr, "shaders");
    std::filesystem::path assetDir = resolveResourceDir(argc > 0 ? argv[0] : nullptr, "assets");

    int exitCode = 0;
    {
    rs::RenderPipeline pipeline(shaderDir, assetDir);
    if (!pipeline.init()) {
        std::cerr << "Pipeline initialization failed:\n" << pipeline.shaders().lastStatus() << "\n";
        exitCode = 1;
    } else {

    rs::Camera camera;

    if (smokeTest) {
        pipeline.setCollectStats(true);
        bool ok = runSmokeTest(pipeline, camera);
        exitCode = ok ? 0 : 1;
    } else if (exportSequences) {
        pipeline.setCollectStats(false);
        bool ok = runExportSequencesCli(pipeline, camera, assetDir, seqFramesCli, seqSppCli,
                                        seqWidthCli, seqHeightCli, seqPresetCli);
        exitCode = ok ? 0 : 1;
    } else {

    // Setup ImGui with DPI-aware crisp vector font
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
    ImGui::GetStyle().ScaleAllSizes(dpiScale);

    const float baseFontPx = 17.0f * dpiScale;
    const std::filesystem::path segoeFont("C:\\Windows\\Fonts\\segoeui.ttf");
    if (std::filesystem::exists(segoeFont)) {
        io.Fonts->AddFontFromFileTTF(segoeFont.string().c_str(), baseFontPx);
    } else {
        io.Fonts->AddFontDefault();
        io.FontGlobalScale = dpiScale * 1.25f;
    }

    // Register our scroll callback BEFORE ImGui_ImplGlfw_InitForOpenGL so ImGui chains it automatically
    // instead of being overwritten by a later glfwSetScrollCallback call.
    glfwSetWindowUserPointer(window, &camera);
    glfwSetScrollCallback(window, [](GLFWwindow* win, double /*xoff*/, double yoff) {
        if (ImGui::GetIO().WantCaptureMouse) return;
        auto* cam = static_cast<rs::Camera*>(glfwGetWindowUserPointer(win));
        if (cam) {
            cam->processScroll(static_cast<float>(yoff));
        }
    });

    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 460 core");

    if (verifyAll || verifyM1 || verifyM2 || verifyM3 || verifyM4 || verifyM5) {
        pipeline.setCollectStats(true);
        bool ok = verifyAll
            ? rs::runFullVerificationSuite(window, pipeline, camera, runMilestone1Verification)
            : (verifyM5
                ? rs::runMilestone5Verification(window, pipeline, camera)
                : (verifyM4
                    ? rs::runMilestone4Verification(window, pipeline, camera)
                    : (verifyM3
                        ? rs::runMilestone3Verification(window, pipeline, camera)
                        : (verifyM2
                            ? rs::runMilestone2Verification(window, pipeline, camera)
                            : runMilestone1Verification(window, pipeline, camera)))));
        exitCode = ok ? 0 : 1;
    } else {

    bool vsyncEnabled = false;
    glfwSwapInterval(0);

    float interactiveDiskDensity = 1.35f;
    configureShowcaseScene(pipeline, camera, rs::RuntimePreset::DevIGPU, interactiveDiskDensity);
    const std::filesystem::path initialHdrPath = loadPreferredShowcaseSkybox(pipeline, assetDir);

    bool showUi = true;
    bool prevF1 = false;
    bool prevR = false;
    bool diskTimePaused = false;
    bool dragging = false;
    double lastMouseX = 0.0;
    double lastMouseY = 0.0;
    float uiFontScale = 1.0f;
    float observerBetaFwd = 0.0f;
    int seqPresetIdx = 0;
    int seqFrames = 30;
    int seqSpp = 8;

    char hdrPathBuf[512] = "";
    char exportMsg[256] = "";
    std::snprintf(hdrPathBuf, sizeof(hdrPathBuf), "%s", initialHdrPath.string().c_str());

    double smoothFps = 0.0;
    double smoothFrameMs = 0.0;
    auto prevTime = std::chrono::steady_clock::now();

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        auto now = std::chrono::steady_clock::now();
        double dt = std::chrono::duration<double>(now - prevTime).count();
        prevTime = now;
        if (dt > 0.0 && dt < 1.0) {
            double instFps = 1.0 / dt;
            double instMs = dt * 1000.0;
            smoothFps = (smoothFps == 0.0) ? instFps : (smoothFps * 0.92 + instFps * 0.08);
            smoothFrameMs = (smoothFrameMs == 0.0) ? instMs : (smoothFrameMs * 0.92 + instMs * 0.08);
        }

        bool f1Down = (glfwGetKey(window, GLFW_KEY_F1) == GLFW_PRESS);
        if (f1Down && !prevF1) showUi = !showUi;
        prevF1 = f1Down;

        bool rDown = (glfwGetKey(window, GLFW_KEY_R) == GLFW_PRESS);
        if (rDown && !prevR && !io.WantTextInput) {
            pipeline.reloadShaders();
        }
        prevR = rDown;

        // Only suppress WASD/QE while actively typing into a text input box
        if (!io.WantTextInput) {
            bool w = glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS;
            bool s = glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS;
            bool a = glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS;
            bool d = glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS;
            bool e = glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_SPACE) == GLFW_PRESS;
            bool q = glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS || glfwGetKey(window, GLFW_KEY_LEFT_CONTROL) == GLFW_PRESS;
            bool shift = glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS;
            camera.processKeyboard(static_cast<float>(dt), w, s, a, d, e, q, shift);
        }

        bool dragBtn = (glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS) ||
                       (camera.mode() == rs::CameraMode::Orbit &&
                        glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS);
        if (dragBtn && !io.WantCaptureMouse) {
            double mx = 0.0, my = 0.0;
            glfwGetCursorPos(window, &mx, &my);
            if (!dragging) {
                dragging = true;
                lastMouseX = mx;
                lastMouseY = my;
            } else {
                camera.processMouseDrag(static_cast<float>(mx - lastMouseX),
                                        static_cast<float>(my - lastMouseY));
                lastMouseX = mx;
                lastMouseY = my;
            }
        } else {
            dragging = false;
        }

        int winW = 0, winH = 0;
        glfwGetFramebufferSize(window, &winW, &winH);

        {
            auto& cfg = pipeline.config();
            bool hasRotatingDisk = cfg.diskRotationEnabled && !diskTimePaused && !cfg.offlineAccum &&
                                   cfg.diskEnabled &&
                                   (cfg.metricType == static_cast<int>(rs::MetricType::Schwarzschild) ||
                                    cfg.metricType == static_cast<int>(rs::MetricType::Kerr));
            if (hasRotatingDisk && dt > 0.0 && dt < 1.0) {
                cfg.diskTime += static_cast<float>(dt) * cfg.diskTimeScale;
            }
        }

        camera.setBeta(camera.basis().forward * observerBetaFwd);
        pipeline.renderFrame(camera, winW, winH);

        if (showUi) {
            ImGui_ImplOpenGL3_NewFrame();
            ImGui_ImplGlfw_NewFrame();
            ImGui::NewFrame();

            ImGui::SetNextWindowPos(ImVec2(14.0f * dpiScale, 14.0f * dpiScale), ImGuiCond_FirstUseEver);
            ImGui::SetNextWindowSize(ImVec2(390.0f * dpiScale, 680.0f * dpiScale), ImGuiCond_FirstUseEver);
            if (ImGui::Begin("Relativity Studio (F1 Hide UI)")) {
                const auto& tel = pipeline.telemetry();
                auto& cfg = pipeline.config();
                auto basis = camera.basis();

                ImGui::Text("FPS: %.1f (%.1f ms) | Res: %dx%d",
                            smoothFps, smoothFrameMs, tel.renderWidth, tel.renderHeight);
                ImGui::Text("Dist: %.2fM | SPP: %d | GPU: %.2f ms",
                            camera.orbitDistance(), tel.accumulatedSamples,
                            tel.computeKernelMs + tel.bloomMs);
                if (ImGui::Button("Export PNG##quick")) {
                    auto out = std::filesystem::current_path() / "exports" / "render_m1.png";
                    bool ok = pipeline.exportFramePng(out, camera, cfg.offlineAccum ? cfg.targetOfflineSpp : 16);
                    std::snprintf(exportMsg, sizeof(exportMsg), "%s: %s",
                                  ok ? "Exported PNG" : "PNG export failed", out.string().c_str());
                }
                ImGui::SameLine();
                if (ImGui::Button("Hide UI (F1)")) {
                    showUi = false;
                }

                // ------------------------------------------------------------
                // Primary Tier (Web-UI-aligned everyday interactive controls)
                // ------------------------------------------------------------
                ImGui::SeparatorText("Performance & Preset");
                if (ImGui::Button("Fast (0.5x)")) {
                    pipeline.applyPreset(rs::RuntimePreset::DevIGPU);
                }
                ImGui::SameLine();
                if (ImGui::Button("Balanced (0.75x)")) {
                    pipeline.applyPreset(rs::RuntimePreset::Balanced);
                }
                ImGui::SameLine();
                if (ImGui::Button("Ultra (1.0x)")) {
                    pipeline.applyPreset(rs::RuntimePreset::Realtime1080p);
                }
                static const rs::RuntimePreset kComboPresets[4] = {
                    rs::RuntimePreset::DevIGPU,
                    rs::RuntimePreset::Balanced,
                    rs::RuntimePreset::Realtime1080p,
                    rs::RuntimePreset::OfflineHQ
                };
                int presetIdx = 0;
                for (int pi = 0; pi < 4; ++pi) {
                    if (cfg.preset == kComboPresets[pi]) {
                        presetIdx = pi;
                        break;
                    }
                }
                if (ImGui::Combo("Preset", &presetIdx,
                                 "Fast (0.50x)\0Balanced (0.75x)\0Ultra (1.00x)\0Offline-HQ (Accum)\0")) {
                    pipeline.applyPreset(kComboPresets[presetIdx]);
                }
                ImGui::SliderFloat("Render Scale", &cfg.renderScale, 0.25f, 1.0f, "%.2fx");

                ImGui::SeparatorText("Camera (Drag, Scroll, WASD+QE)");
                int camMode = static_cast<int>(camera.mode());
                if (ImGui::Combo("Camera Mode", &camMode, "Free-Flight (6-DOF)\0Orbit\0")) {
                    camera.setMode(static_cast<rs::CameraMode>(camMode));
                }
                if (camera.mode() == rs::CameraMode::Orbit) {
                    float dist = camera.orbitDistance();
                    if (ImGui::SliderFloat("Orbit Distance", &dist, 2.5f, 200.0f, "%.1f")) {
                        camera.setOrbitDistance(dist);
                    }
                }
                if (ImGui::SliderFloat("FOV (deg)", &camera.fovDegMutable(), 20.0f, 110.0f, "%.0f")) {
                    camera.markDirty();
                }
                ImGui::SliderFloat("Observer Beta", &observerBetaFwd, -0.95f, 0.95f, "%.2fc");
                if (ImGui::Button("Reset Cam")) {
                    observerBetaFwd = 0.0f;
                    applyShowcaseCamera(camera);
                }
                ImGui::SameLine();
                if (ImGui::Button("0.0c")) observerBetaFwd = 0.0f;
                ImGui::SameLine();
                if (ImGui::Button("0.5c")) observerBetaFwd = 0.5f;
                ImGui::SameLine();
                if (ImGui::Button("0.9c")) observerBetaFwd = 0.9f;

                ImGui::SeparatorText("Spacetime Metric & Solver");
                if (ImGui::Combo("Metric", &cfg.metricType,
                                 "Flat Minkowski (M=0)\0Schwarzschild Black Hole\0Morris-Thorne Wormhole\0Kerr Spinning Black Hole\0")) {
                    if (cfg.metricType == static_cast<int>(rs::MetricType::Schwarzschild)) {
                        cfg.diskInnerR = 6.0f * cfg.bhMass;
                        cfg.diskOuterR = std::max(cfg.diskOuterR, cfg.diskInnerR + 5.5f * cfg.bhMass);
                    } else if (cfg.metricType == static_cast<int>(rs::MetricType::Kerr)) {
                        cfg.diskInnerR = static_cast<float>(
                            rs::physics::kerrProgradeIsco(cfg.bhMass, cfg.spinA));
                    }
                }
                ImGui::Combo("Integrator", &cfg.integratorType,
                             "RK4 Fixed Step\0Cash-Karp 4(5) Adaptive\0");
                if (cfg.metricType == static_cast<int>(rs::MetricType::Schwarzschild) ||
                    cfg.metricType == static_cast<int>(rs::MetricType::Kerr)) {
                    ImGui::SliderFloat("Mass M", &cfg.bhMass, 0.2f, 10.0f, "%.2f");
                    if (cfg.metricType == static_cast<int>(rs::MetricType::Kerr)) {
                        float maxSpin = 0.995f * cfg.bhMass;
                        ImGui::SliderFloat("Kerr Spin a", &cfg.spinA, -maxSpin, maxSpin, "%.3f");
                        ImGui::SameLine();
                        if (ImGui::Button("ISCO")) {
                            cfg.diskInnerR = static_cast<float>(
                                rs::physics::kerrProgradeIsco(cfg.bhMass, cfg.spinA));
                        }
                    }
                } else if (cfg.metricType == static_cast<int>(rs::MetricType::Wormhole)) {
                    ImGui::SliderFloat("Throat Radius b0", &cfg.wormholeThroat, 0.5f, 6.0f, "%.2f");
                } else {
                    ImGui::Checkbox("Origin Calibration Sphere (R=2)", &cfg.showCalibrationSphere);
                }
                ImGui::SliderInt("Max Steps", &cfg.maxSteps, 32, 2048);

                if (cfg.metricType == static_cast<int>(rs::MetricType::Schwarzschild) ||
                    cfg.metricType == static_cast<int>(rs::MetricType::Kerr)) {
                    ImGui::SeparatorText("Accretion Disk & Radiation");
                    ImGui::Checkbox("Enable Accretion Disk", &cfg.diskEnabled);
                    if (cfg.diskEnabled) {
                        bool isVolumetric = (cfg.diskMode == static_cast<int>(rs::DiskMode::Volumetric3D));
                        if (ImGui::Checkbox("3D Volumetric Turbulence", &isVolumetric)) {
                            cfg.diskMode = isVolumetric
                                ? static_cast<int>(rs::DiskMode::Volumetric3D)
                                : static_cast<int>(rs::DiskMode::PlanarThin);
                        }
                        ImGui::Checkbox("Relativistic Beaming (g^4)", &cfg.beamingEnabled);
                        ImGui::Checkbox("Keplerian Disk Rotation", &cfg.diskRotationEnabled);
                        if (cfg.diskRotationEnabled) {
                            ImGui::SameLine();
                            if (ImGui::Button(diskTimePaused ? "Resume" : "Pause")) {
                                diskTimePaused = !diskTimePaused;
                            }
                            if (cfg.offlineAccum) {
                                ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.3f, 1.0f),
                                                   "Rotation paused during static offline accumulation.");
                            }
                        }
                        ImGui::SliderFloat("Peak Temp (K)", &cfg.diskBaseTemp, 2000.0f, 15000.0f, "%.0f");
                        if (ImGui::SliderFloat("Disk Density", &interactiveDiskDensity, 0.2f, 3.0f, "%.2f")) {
                            cfg.diskBrightness = interactiveDiskDensity * kBrightPerDensity;
                            cfg.volOpticalDepth = interactiveDiskDensity * kTauPerDensity;
                        }
                    }
                }

                ImGui::SeparatorText("Post-Processing & Diagnostics");
                ImGui::Combo("Diagnostic View", &cfg.debugView,
                             "Beauty (Full Physics)\0Ray Direction RGB\0Step-count Heatmap\0g-Factor Redshift Map\0");
                ImGui::Checkbox("Physical HDR Bloom", &cfg.bloomEnabled);
                ImGui::SliderFloat("Exposure", &cfg.exposure, 0.1f, 5.0f, "%.2f");
                if (cfg.bloomEnabled) {
                    ImGui::SliderFloat("Bloom Strength", &cfg.bloomStrength, 0.0f, 1.0f, "%.2f");
                }
                ImGui::SliderFloat("Celestial Grid", &cfg.gridOpacity, 0.0f, 1.0f, "%.2f");

                // ------------------------------------------------------------
                // Secondary Tier (Collapsed drawers for export, M1-M5, dev)
                // ------------------------------------------------------------
                ImGui::Separator();

                if (ImGui::CollapsingHeader("Export, Offline Accum & Verification")) {
                    if (ImGui::Checkbox("V-Sync", &vsyncEnabled)) {
                        glfwSwapInterval(vsyncEnabled ? 1 : 0);
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("1920x1080")) {
                        glfwSetWindowSize(window, 1920, 1080);
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("1280x720")) {
                        glfwSetWindowSize(window, 1280, 720);
                    }

                    ImGui::Checkbox("Offline Multi-sample Accumulation", &cfg.offlineAccum);
                    if (cfg.offlineAccum) {
                        ImGui::SliderInt("Target Offline SPP", &cfg.targetOfflineSpp, 4, 256);
                        float prog = static_cast<float>(tel.accumulatedSamples) /
                                     static_cast<float>(std::max(1, cfg.targetOfflineSpp));
                        ImGui::ProgressBar(std::min(1.0f, prog));
                    }

                    if (ImGui::Button("Export PNG")) {
                        auto out = std::filesystem::current_path() / "exports" / "render_m1.png";
                        bool ok = pipeline.exportFramePng(out, camera, cfg.offlineAccum ? cfg.targetOfflineSpp : 16);
                        std::snprintf(exportMsg, sizeof(exportMsg), "%s: %s",
                                      ok ? "Exported PNG" : "PNG export failed", out.string().c_str());
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Export HDR")) {
                        auto out = std::filesystem::current_path() / "exports" / "render_m1.hdr";
                        bool ok = pipeline.exportFrameHdr(out, camera, cfg.offlineAccum ? cfg.targetOfflineSpp : 16);
                        std::snprintf(exportMsg, sizeof(exportMsg), "%s: %s",
                                      ok ? "Exported HDR" : "HDR export failed", out.string().c_str());
                    }

                    ImGui::Combo("Offline Sequence", &seqPresetIdx, "Kerr a=0.99 Flyby\0Wormhole Throat Approach\0");
                    ImGui::SliderInt("Seq Frames", &seqFrames, 8, 240);
                    ImGui::SliderInt("Seq SPP", &seqSpp, 4, 64);
                    if (ImGui::Button("Export Sequence")) {
                        rs::SequenceConfig seqCfg;
                        seqCfg.preset = static_cast<rs::SequencePreset>(seqPresetIdx);
                        seqCfg.outputDir = std::filesystem::current_path() / "exports" /
                            (seqPresetIdx == 0 ? "seq_kerr" : "seq_wormhole");
                        seqCfg.frameCount = seqFrames;
                        seqCfg.sppPerFrame = seqSpp;
                        seqCfg.width = 1280;
                        seqCfg.height = 720;
                        std::string summary;
                        rs::exportCameraSequence(pipeline, camera, seqCfg, summary);
                        std::snprintf(exportMsg, sizeof(exportMsg), "%s", summary.c_str());
                    }
                    if (ImGui::Button("Run Full Verification (--verify)")) {
                        rs::VerificationSuiteResult suiteRes;
                        bool ok = rs::runFullVerificationSuite(window, pipeline, camera,
                                                               runMilestone1Verification, &suiteRes);
                        std::snprintf(exportMsg, sizeof(exportMsg), "%s (%.1fs): %s",
                                      ok ? "All M1-M5 checks PASSED" : "Some verification checks FAILED",
                                      suiteRes.totalSeconds, suiteRes.reportPath.string().c_str());
                    }
                }

                if (ImGui::CollapsingHeader("Advanced Disk, Spectral & Solver")) {
                    ImGui::Text("Cam Pos: (%.2f, %.2f, %.2f)", basis.position.x, basis.position.y, basis.position.z);
                    ImGui::SliderFloat("Move Speed", &camera.moveSpeedMutable(), 0.5f, 50.0f);
                    ImGui::Checkbox("Relativistic Aberration", &cfg.aberrationEnabled);

                    if (cfg.integratorType == static_cast<int>(rs::IntegratorType::RK4Fixed)) {
                        ImGui::SliderFloat("Fixed Step Size", &cfg.fixedStepSize, 0.02f, 0.6f, "%.3f");
                    } else {
                        ImGui::SliderFloat("Adaptive Tolerance", &cfg.adaptiveTol, 1e-6f, 1e-2f, "%.1e",
                                           ImGuiSliderFlags_Logarithmic);
                    }

                    if ((cfg.metricType == static_cast<int>(rs::MetricType::Schwarzschild) ||
                         cfg.metricType == static_cast<int>(rs::MetricType::Kerr)) && cfg.diskEnabled) {
                        ImGui::SliderFloat("Disk Inner R", &cfg.diskInnerR, 1.2f, 12.0f, "%.2f");
                        ImGui::SliderFloat("Disk Outer R", &cfg.diskOuterR, 8.0f, 30.0f, "%.2f");
                        ImGui::SliderFloat("Disk Brightness", &cfg.diskBrightness, 0.2f, 6.0f, "%.2f");
                        if (cfg.diskMode == static_cast<int>(rs::DiskMode::Volumetric3D)) {
                            ImGui::SliderFloat("Disk Half-Height H", &cfg.diskHalfHeight, 0.04f, 2.0f, "%.2f");
                            ImGui::SliderFloat("Optical Depth (tau)", &cfg.volOpticalDepth, 0.1f, 10.0f, "%.2f");
                            ImGui::SliderFloat("Turbulence", &cfg.volTurbulence, 0.0f, 1.0f, "%.2f");
                            ImGui::SliderFloat("Vol Step Size", &cfg.volStepSize, 0.05f, 0.50f, "%.2f");
                        }
                        ImGui::Combo("Spectral Pipeline", &cfg.spectralMode,
                                     "Naive RGB Approx\0Spectral CIE LUT (Real-time)\0Direct 380-780nm (Offline)\0");
                        if (cfg.diskRotationEnabled) {
                            ImGui::SliderFloat("Rotation Speed", &cfg.diskTimeScale, 0.0f, 8.0f, "%.2fx");
                            ImGui::SliderFloat("Shear Loop Cycle (M)", &cfg.diskFlowCycle, 4.0f, 32.0f, "%.1f");
                            if (ImGui::Button("Reset t=0")) {
                                cfg.diskTime = 0.0f;
                            }
                            ImGui::SameLine();
                            ImGui::Text("t = %.2f M", cfg.diskTime);
                        }
                    }
                }

                bool telemetryOpen = ImGui::CollapsingHeader("Acceleration & Telemetry (M4)");
                pipeline.setCollectStats(telemetryOpen);
                if (telemetryOpen) {
                    ImGui::Text("Raymarch: %.3f ms | Bloom: %.3f ms", tel.computeKernelMs, tel.bloomMs);
                    ImGui::Text("Avg/Max Steps: %.1f / %u | Trapped: %.1f%%",
                                tel.avgStepsPerRay, tel.maxStepsPerRay, tel.trappedFraction * 100.0);
                    ImGui::Checkbox("Early Ray Termination", &cfg.earlyTermEnabled);
                    ImGui::Checkbox("Weak-field Leapfrog", &cfg.leapfrogEnabled);
                    ImGui::Checkbox("3D Occupancy Grid Skipping", &cfg.occupancyGridEnabled);
                    if (cfg.leapfrogEnabled) {
                        ImGui::SliderFloat("Leapfrog Radius", &cfg.leapfrogRadius, 18.0f, 50.0f, "%.1f");
                    }
                    {
                        float scaleM = std::max(cfg.bhMass, 1.0f);
                        float effLeapR = std::max(cfg.leapfrogRadius,
                                                  std::max(cfg.diskOuterR + 2.0f * scaleM, 22.0f * cfg.bhMass));
                        float effEscapeR = std::max(std::max(cfg.escapeRadius * scaleM, effLeapR + 8.0f * scaleM),
                                                    glm::length(basis.position) + 5.0f * scaleM);
                        ImGui::Text("Effective LeapR: %.1f | EscapeR: %.1f", effLeapR, effEscapeR);
                    }
                    ImGui::Text("Occupied Voxels: %.1f%%", tel.occupancyFraction * 100.0f);
                }

                if (ImGui::CollapsingHeader("Skybox, Bloom Tuning & Shader Dev")) {
                    ImGui::TextWrapped("GPU: %s", glRenderer ? glRenderer : "Unknown");
                    if (ImGui::SliderFloat("UI Scale", &uiFontScale, 0.75f, 2.0f, "%.2fx")) {
                        io.FontGlobalScale = uiFontScale;
                    }
                    ImGui::Combo("Skybox Source", &cfg.skyboxMode, "Procedural GLSL Skybox\0Equirectangular HDR Texture\0");
                    ImGui::InputText("HDR Path", hdrPathBuf, sizeof(hdrPathBuf));
                    if (ImGui::Button("Load .hdr")) {
                        std::string err;
                        if (!pipeline.loadSkyboxHdr(hdrPathBuf, err)) {
                            std::snprintf(exportMsg, sizeof(exportMsg), "%s", err.c_str());
                        } else {
                            std::snprintf(exportMsg, sizeof(exportMsg), "Loaded HDR skybox.");
                        }
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("Use Built-in HDR")) {
                        pipeline.useBuiltinProceduralSkybox();
                        std::snprintf(exportMsg, sizeof(exportMsg), "Using built-in procedural HDR skybox.");
                    }
                    ImGui::TextWrapped("Active Skybox: %s", pipeline.skyboxLabel().c_str());

                    ImGui::SliderFloat("Star / Skybox Intensity", &cfg.starIntensity, 0.1f, 15.0f);
                    ImGui::Combo("Tone Mapping", &cfg.toneMapMode, "Linear Clamped\0ACES Filmic\0");
                    if (cfg.bloomEnabled) {
                        ImGui::SliderFloat("Bloom Threshold", &cfg.bloomThreshold, 0.2f, 4.0f, "%.2f");
                        ImGui::SliderFloat("Bloom Soft Knee", &cfg.bloomKnee, 0.05f, 1.0f, "%.2f");
                        ImGui::SliderFloat("Bloom Radius", &cfg.bloomRadius, 0.5f, 3.0f, "%.2f");
                    }

                    ImGui::Separator();
                    if (ImGui::Button("Reload Shaders (R)")) {
                        pipeline.reloadShaders();
                    }
                    ImGui::SameLine();
                    ImGui::TextColored(
                        pipeline.shaders().lastSucceeded() ? ImVec4(0.3f, 0.9f, 0.4f, 1.0f)
                                                           : ImVec4(1.0f, 0.35f, 0.35f, 1.0f),
                        "%s", pipeline.shaders().lastSucceeded() ? "OK" : "ERROR"
                    );
                    ImGui::TextWrapped("%s", pipeline.shaders().lastStatus().c_str());
                }

                if (exportMsg[0] != '\0') {
                    ImGui::Separator();
                    ImGui::TextWrapped("%s", exportMsg);
                }
            }
            ImGui::End();

            ImGui::Render();
            ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        }

        glfwSwapBuffers(window);
    }
    } // end interactive loop

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    } // end non-smokeTest
    } // end pipeline.init() ok
    } // destroy RenderPipeline while GL context is still alive

    glfwDestroyWindow(window);
    glfwTerminate();
    return exitCode;
}
