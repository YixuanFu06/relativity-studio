#pragma once

#include "core/Camera.hpp"
#include "renderer/RenderPipeline.hpp"

#include <filesystem>

struct GLFWwindow;

namespace rs {

struct VerificationSuiteResult {
    bool m1Ok = false;
    bool m2Ok = false;
    bool m3Ok = false;
    bool m4Ok = false;
    bool m5Ok = false;
    double totalSeconds = 0.0;
    std::filesystem::path reportPath;
};

/// Runs the unified Milestone 1–5 verification suite sequentially, saving summary JSON and Markdown reports.
bool runFullVerificationSuite(GLFWwindow* window,
                              RenderPipeline& pipeline,
                              Camera& camera,
                              bool (*m1Fn)(GLFWwindow*, RenderPipeline&, Camera&),
                              VerificationSuiteResult* outResult = nullptr);

} // namespace rs
