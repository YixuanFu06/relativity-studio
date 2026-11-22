#pragma once

#include "core/Camera.hpp"
#include "renderer/RenderPipeline.hpp"

struct GLFWwindow;

namespace rs {

/// Runs Milestone 4 quantitative & visual verification suite (3D volumetric disk convergence,
/// optical depth self-occlusion, 4-stage acceleration ablation, and lossless PSNR check).
bool runMilestone4Verification(GLFWwindow* window, RenderPipeline& pipeline, Camera& camera);

} // namespace rs
