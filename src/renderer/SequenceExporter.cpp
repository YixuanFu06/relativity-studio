#include "renderer/SequenceExporter.hpp"

#include "physics/SpectrumLUT.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace rs {

namespace {

glm::vec3 sphericalOrbitPos(float r, float azimuthDeg, float elevationDeg) {
    float az = glm::radians(azimuthDeg);
    float el = glm::radians(elevationDeg);
    return glm::vec3(
        -r * std::cos(el) * std::cos(az),
         r * std::sin(el),
        -r * std::cos(el) * std::sin(az)
    );
}

glm::vec3 catmullRomVec3(const glm::vec3& p0,
                        const glm::vec3& p1,
                        const glm::vec3& p2,
                        const glm::vec3& p3,
                        float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * ((2.0f * p1)
                 + (-p0 + p2) * t
                 + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2
                 + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
}

CameraKeyframe evalSplineKeyframe(const std::vector<CameraKeyframe>& kfs, float u) {
    if (kfs.empty()) return {};
    if (kfs.size() == 1) return kfs[0];

    float uc = std::clamp(u, 0.0f, 1.0f);
    // Smoothstep ease in/out for cinema camera feel
    float uSmooth = uc * uc * (3.0f - 2.0f * uc);

    int n = static_cast<int>(kfs.size());
    float scaled = uSmooth * static_cast<float>(n - 1);
    int idx = std::min(static_cast<int>(std::floor(scaled)), n - 2);
    float localT = scaled - static_cast<float>(idx);

    const auto& k0 = kfs[std::max(0, idx - 1)];
    const auto& k1 = kfs[idx];
    const auto& k2 = kfs[idx + 1];
    const auto& k3 = kfs[std::min(n - 1, idx + 2)];

    CameraKeyframe out;
    out.t = uc;
    out.position = catmullRomVec3(k0.position, k1.position, k2.position, k3.position, localT);
    out.lookAt = glm::mix(k1.lookAt, k2.lookAt, localT);
    out.fovDeg = glm::mix(k1.fovDeg, k2.fovDeg, localT);
    out.spinA = glm::mix(k1.spinA, k2.spinA, localT);
    out.betaFwd = glm::mix(k1.betaFwd, k2.betaFwd, localT);
    return out;
}

} // namespace

std::vector<CameraKeyframe> buildPresetKeyframes(SequencePreset preset) {
    if (preset == SequencePreset::KerrFlyby) {
        return {
            {0.00f, sphericalOrbitPos(24.0f, -115.0f,  16.0f), glm::vec3(0.0f), 60.0f, 0.99f, 0.0f},
            {0.25f, sphericalOrbitPos(18.0f, -102.0f,  11.0f), glm::vec3(0.0f), 56.0f, 0.99f, 0.0f},
            {0.50f, sphericalOrbitPos(14.0f,  -90.0f,   6.0f), glm::vec3(0.0f), 52.0f, 0.99f, 0.0f},
            {0.75f, sphericalOrbitPos(15.5f,  -78.0f,  -2.0f), glm::vec3(0.0f), 55.0f, 0.99f, 0.0f},
            {1.00f, sphericalOrbitPos(18.0f,  -65.0f, -10.0f), glm::vec3(0.0f), 60.0f, 0.99f, 0.0f},
        };
    }

    // WormholeTraversal: cleanly outside throat boundary (length >= 2.6 > b0=2.2)
    return {
        {0.00f, glm::vec3(0.0f, 1.5f, 16.0f), glm::vec3(0.0f), 60.0f, 0.0f, 0.0f},
        {0.25f, glm::vec3(1.2f, 1.1f, 10.5f), glm::vec3(0.0f), 58.0f, 0.0f, 0.0f},
        {0.50f, glm::vec3(1.6f, 0.7f,  6.0f), glm::vec3(0.0f), 62.0f, 0.0f, 0.0f},
        {0.75f, glm::vec3(1.0f, 0.4f,  3.6f), glm::vec3(0.0f), 66.0f, 0.0f, 0.0f},
        {1.00f, glm::vec3(0.6f, 0.2f,  2.6f), glm::vec3(0.0f), 72.0f, 0.0f, 0.0f},
    };
}

bool exportCameraSequence(RenderPipeline& pipeline,
                          Camera& camera,
                          const SequenceConfig& seqCfg,
                          std::string& outSummary) {
    if (seqCfg.frameCount < 2 || seqCfg.width <= 0 || seqCfg.height <= 0) {
        outSummary = "Invalid sequence parameters.";
        return false;
    }

    std::filesystem::create_directories(seqCfg.outputDir);
    auto keyframes = buildPresetKeyframes(seqCfg.preset);

    const RenderConfig savedCfg = pipeline.config();
    auto& cfg = pipeline.config();
    cfg.renderScale = 1.0f;
    cfg.debugView = 0;
    cfg.toneMapMode = 1;
    cfg.bloomEnabled = true;

    if (seqCfg.preset == SequencePreset::KerrFlyby) {
        cfg.metricType = static_cast<int>(MetricType::Kerr);
        cfg.bhMass = 1.0f;
        cfg.spinA = 0.99f;
        cfg.diskEnabled = true;
        cfg.diskInnerR = static_cast<float>(physics::kerrProgradeIsco(1.0, 0.99));
        cfg.diskOuterR = 16.0f;
        cfg.beamingEnabled = true;
        cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    } else {
        cfg.metricType = static_cast<int>(MetricType::Wormhole);
        cfg.wormholeThroat = 2.2f;
        cfg.diskEnabled = false;
    }

    camera.setMode(CameraMode::FreeFlight);

    for (int f = 0; f < seqCfg.frameCount; ++f) {
        float u = static_cast<float>(f) / static_cast<float>(seqCfg.frameCount - 1);
        CameraKeyframe kf = evalSplineKeyframe(keyframes, u);

        camera.setPosition(kf.position);
        glm::vec3 dir = glm::normalize(kf.lookAt - kf.position);
        camera.pitchDegMutable() = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
        camera.yawDegMutable() = glm::degrees(std::atan2(dir.z, dir.x));
        camera.setFovDegrees(kf.fovDeg);
        camera.processMouseDrag(1e-4f, 0.0f);
        camera.setBeta(camera.basis().forward * kf.betaFwd);

        if (seqCfg.preset == SequencePreset::KerrFlyby) {
            cfg.spinA = kf.spinA;
            if (cfg.diskRotationEnabled) {
                // Step disk dynamical time once per exported frame (frozen across SPP jitter samples)
                cfg.diskTime = savedCfg.diskTime + (static_cast<float>(f) / 30.0f) * cfg.diskTimeScale;
            }
        }

        // Allocate/resize targets to exact requested frame resolution & update aspect
        pipeline.renderFrame(camera, seqCfg.width, seqCfg.height);

        char fname[64];
        std::snprintf(fname, sizeof(fname), "frame_%04d.png", f);
        if (!pipeline.exportFramePng(seqCfg.outputDir / fname, camera, seqCfg.sppPerFrame)) {
            cfg = savedCfg;
            outSummary = std::string("Failed exporting ") + fname;
            return false;
        }
    }

    std::ofstream cmdFile(seqCfg.outputDir / "encode_mp4.txt");
    cmdFile << "ffmpeg -y -framerate 30 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 demo.mp4\n";
    cmdFile.close();

    cfg = savedCfg;

    std::ostringstream oss;
    oss << "Exported " << seqCfg.frameCount << " frames (" << seqCfg.width << "x" << seqCfg.height
        << ", " << seqCfg.sppPerFrame << " SPP) to " << seqCfg.outputDir.string();
    outSummary = oss.str();
    return true;
}

} // namespace rs
