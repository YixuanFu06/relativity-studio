#pragma once

#include "core/Camera.hpp"
#include "renderer/RenderPipeline.hpp"

struct GLFWwindow;

namespace rs {

/// Runs Milestone 2 quantitative & visual verification suite (Schwarzschild, RKF45 vs RK4, Wormhole).
bool runMilestone2Verification(GLFWwindow* window, RenderPipeline& pipeline, Camera& camera);

} // namespace rs
