#pragma once

#include "core/Camera.hpp"
#include "renderer/RenderPipeline.hpp"

#include <glm/glm.hpp>

#include <filesystem>
#include <string>
#include <vector>

namespace rs {

enum class SequencePreset : int {
    KerrFlyby = 0,
    WormholeTraversal = 1
};

struct CameraKeyframe {
    float t = 0.0f;
    glm::vec3 position{0.0f, 0.0f, 18.0f};
    glm::vec3 lookAt{0.0f, 0.0f, 0.0f};
    float fovDeg = 60.0f;
    float spinA = 0.99f;
    float betaFwd = 0.0f;
};

struct SequenceConfig {
    std::filesystem::path outputDir;
    SequencePreset preset = SequencePreset::KerrFlyby;
    int frameCount = 60;
    int sppPerFrame = 16;
    int width = 1280;
    int height = 720;
};

/// Builds preset 5-point camera trajectories for Kerr flyby or Wormhole throat approach.
std::vector<CameraKeyframe> buildPresetKeyframes(SequencePreset preset);

/// Renders an offline keyframed image sequence (frame_XXXX.png) and writes FFmpeg encode command.
bool exportCameraSequence(RenderPipeline& pipeline,
                          Camera& camera,
                          const SequenceConfig& seqCfg,
                          std::string& outSummary);

} // namespace rs
