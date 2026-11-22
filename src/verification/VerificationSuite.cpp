#include "verification/VerificationSuite.hpp"

#include "verification/VerifyM2.hpp"
#include "verification/VerifyM3.hpp"
#include "verification/VerifyM4.hpp"
#include "verification/VerifyM5.hpp"

#include <glad/gl.h>
#include <GLFW/glfw3.h>

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace rs {

namespace {

std::string sanitizeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char ch : s) {
        if (ch == '\\') {
            out += '/';
        } else if (ch == '"') {
            out += "\\\"";
        } else {
            out += ch;
        }
    }
    return out;
}

} // namespace

bool runFullVerificationSuite(GLFWwindow* window,
                              RenderPipeline& pipeline,
                              Camera& camera,
                              bool (*m1Fn)(GLFWwindow*, RenderPipeline&, Camera&),
                              VerificationSuiteResult* outResult) {
    std::filesystem::path outDir = std::filesystem::current_path() / "exports" / "verify_all";
    std::filesystem::create_directories(outDir);

    const RenderConfig savedCfg = pipeline.config();
    const Camera savedCam = camera;

    std::cout << "\n==============================================================\n";
    std::cout << "  Relativity Studio — Unified Full Verification Suite (--verify)\n";
    std::cout << "==============================================================\n";

    auto suiteT0 = std::chrono::steady_clock::now();

    auto timedRun = [&](auto&& fn, double& outSec) -> bool {
        auto t0 = std::chrono::steady_clock::now();
        bool ok = fn();
        auto t1 = std::chrono::steady_clock::now();
        outSec = std::chrono::duration<double>(t1 - t0).count();
        return ok;
    };

    double sM1 = 0.0, sM2 = 0.0, sM3 = 0.0, sM4 = 0.0, sM5 = 0.0;
    bool okM1 = timedRun([&]() { return m1Fn ? m1Fn(window, pipeline, camera) : false; }, sM1);
    bool okM2 = timedRun([&]() { return runMilestone2Verification(window, pipeline, camera); }, sM2);
    bool okM3 = timedRun([&]() { return runMilestone3Verification(window, pipeline, camera); }, sM3);
    bool okM4 = timedRun([&]() { return runMilestone4Verification(window, pipeline, camera); }, sM4);
    bool okM5 = timedRun([&]() { return runMilestone5Verification(window, pipeline, camera); }, sM5);

    auto suiteT1 = std::chrono::steady_clock::now();
    double totalSec = std::chrono::duration<double>(suiteT1 - suiteT0).count();

    pipeline.config() = savedCfg;
    camera = savedCam;
    camera.markDirty();

    const char* glVendor = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
    const char* glRenderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
    const char* glVersion = reinterpret_cast<const char*>(glGetString(GL_VERSION));
    std::string vendorStr = glVendor ? glVendor : "Unknown";
    std::string rendererStr = glRenderer ? glRenderer : "Unknown";
    std::string versionStr = glVersion ? glVersion : "Unknown";

    std::filesystem::path jsonPath = outDir / "summary.json";
    {
        std::ofstream jf(jsonPath);
        jf << std::fixed << std::setprecision(3);
        jf << "{\n"
           << "  \"gpu_vendor\": \"" << sanitizeJson(vendorStr) << "\",\n"
           << "  \"gpu_renderer\": \"" << sanitizeJson(rendererStr) << "\",\n"
           << "  \"opengl_version\": \"" << sanitizeJson(versionStr) << "\",\n"
           << "  \"all_passed\": " << ((okM1 && okM2 && okM3 && okM4 && okM5) ? "true" : "false") << ",\n"
           << "  \"total_seconds\": " << totalSec << ",\n"
           << "  \"milestones\": {\n"
           << "    \"M1\": { \"passed\": " << (okM1 ? "true" : "false") << ", \"seconds\": " << sM1 << ", \"artifacts\": \"exports/verify_m1\" },\n"
           << "    \"M2\": { \"passed\": " << (okM2 ? "true" : "false") << ", \"seconds\": " << sM2 << ", \"artifacts\": \"exports/verify_m2/m2_solver_comparison.csv\" },\n"
           << "    \"M3\": { \"passed\": " << (okM3 ? "true" : "false") << ", \"seconds\": " << sM3 << ", \"artifacts\": \"exports/verify_m3/m3_kerr_invariants.csv\" },\n"
           << "    \"M4\": { \"passed\": " << (okM4 ? "true" : "false") << ", \"seconds\": " << sM4 << ", \"artifacts\": \"exports/verify_m4/m4_ablation.csv\" },\n"
           << "    \"M5\": { \"passed\": " << (okM5 ? "true" : "false") << ", \"seconds\": " << sM5 << ", \"artifacts\": \"exports/verify_m5/m5_bloom_perf.csv\" }\n"
           << "  }\n"
           << "}\n";
    }

    std::filesystem::path reportPath = outDir / "verification_report.md";
    {
        std::ofstream rf(reportPath);
        rf << std::fixed << std::setprecision(2);
        rf << "# Relativity Studio — Full Verification Report\n\n"
           << "- **GPU:** `" << rendererStr << "` (" << vendorStr << ")\n"
           << "- **OpenGL:** `" << versionStr << "`\n"
           << "- **Overall Status:** **" << ((okM1 && okM2 && okM3 && okM4 && okM5) ? "ALL PASSED" : "FAILED") << "**\n"
           << "- **Total Runtime:** `" << totalSec << " s`\n\n"
           << "| Milestone | Scope | Status | Duration (s) | Key Outputs |\n"
           << "| :--- | :--- | :---: | :---: | :--- |\n"
           << "| **M1** | Camera 6-DOF, HDR Skybox, ACES, Offline Accum | " << (okM1 ? "PASS" : "FAIL") << " | " << sM1 << " | `exports/verify_m1/` |\n"
           << "| **M2** | Schwarzschild RK4 vs. Cash-Karp, Wormhole, Planar Disk | " << (okM2 ? "PASS" : "FAIL") << " | " << sM2 << " | `exports/verify_m2/m2_solver_comparison.csv` |\n"
           << "| **M3** | Kerr $a=0.99$ $S^2$-Carter, $g^4$ Beaming, CIE LUT, Aberration | " << (okM3 ? "PASS" : "FAIL") << " | " << sM3 << " | `exports/verify_m3/m3_kerr_invariants.csv` |\n"
           << "| **M4** | 3D Volumetric Disk ($H \\to 0$), Leapfrog + 3D Occupancy Grid | " << (okM4 ? "PASS" : "FAIL") << " | " << sM4 << " | `exports/verify_m4/m4_ablation.csv` |\n"
           << "| **M5** | Physical HDR Bloom Mip Chain & Offline Sequences | " << (okM5 ? "PASS" : "FAIL") << " | " << sM5 << " | `exports/verify_m5/m5_bloom_perf.csv` |\n\n"
           << "## Generated Quantitative & Visual Artifacts\n"
           << "- `exports/verify_m1/`: Linear vs. ACES comparison, 1/16/64 SPP accumulation convergence.\n"
           << "- `exports/verify_m2/`: `m2_solver_comparison.csv`, `m2_schwarzschild_beauty.png`, `m2_schwarzschild_heatmap_rkf45.png`, `m2_wormhole_beauty.png`.\n"
           << "- `exports/verify_m3/`: `m3_kerr_invariants.csv`, `m3_kerr_a099_beauty.png`, `m3_kerr_a099_gfactor.png`, `m3_spectral_swatch.png`, `m3_aberration_beta*.png`.\n"
           << "- `exports/verify_m4/`: `m4_ablation.csv`, `m4_vol_h*.png`, `m4_vol_optically_thin/thick.png`, `m4_ablation_heatmap_stage1/3.png`, `m4_ablation_diff_10x.png`.\n"
           << "- `exports/verify_m5/`: `m5_bloom_perf.csv`, `m5_bloom_triptych.png`, `m5_aces_bloom.png`, `m5_sequence_contact_sheet.png`, `seq_kerr/`, `seq_wormhole/`.\n\n"
           << "To generate report charts and showcases, run:\n\n"
           << "```bash\n"
           << "python scripts/generate_report_figures.py\n"
           << "```\n";
    }

    std::cout << "\n==============================================================\n"
              << std::fixed << std::setprecision(2)
              << "  Suite Summary: M1=" << (okM1 ? "PASS" : "FAIL") << " (" << sM1 << "s)"
              << " | M2=" << (okM2 ? "PASS" : "FAIL") << " (" << sM2 << "s)"
              << " | M3=" << (okM3 ? "PASS" : "FAIL") << " (" << sM3 << "s)"
              << " | M4=" << (okM4 ? "PASS" : "FAIL") << " (" << sM4 << "s)"
              << " | M5=" << (okM5 ? "PASS" : "FAIL") << " (" << sM5 << "s)\n"
              << "  Total: " << totalSec << "s | Report: " << reportPath << "\n"
              << "==============================================================\n\n";

    if (outResult) {
        outResult->m1Ok = okM1;
        outResult->m2Ok = okM2;
        outResult->m3Ok = okM3;
        outResult->m4Ok = okM4;
        outResult->m5Ok = okM5;
        outResult->totalSeconds = totalSec;
        outResult->reportPath = reportPath;
    }

    return okM1 && okM2 && okM3 && okM4 && okM5;
}

} // namespace rs
