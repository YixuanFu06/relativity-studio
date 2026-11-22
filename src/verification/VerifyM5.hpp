#pragma once

#include "core/Camera.hpp"
#include "renderer/RenderPipeline.hpp"

struct GLFWwindow;

namespace rs {

/// Runs Milestone 5 quantitative & visual verification suite (Linear vs ACES vs ACES+Bloom triptych,
/// Bloom compute performance overhead CSV, and offline keyframed Kerr & Wormhole sequence exports).
bool runMilestone5Verification(GLFWwindow* window, RenderPipeline& pipeline, Camera& camera);

} // namespace rs
