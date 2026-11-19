#pragma once

#include "core/Camera.hpp"
#include "renderer/RenderPipeline.hpp"

struct GLFWwindow;

namespace rs {

/// Runs Milestone 3 quantitative & visual verification suite (Kerr, g^4 beaming, spectral CIE pipeline, aberration).
bool runMilestone3Verification(GLFWwindow* window, RenderPipeline& pipeline, Camera& camera);

} // namespace rs
