#include "renderer/RenderPipeline.hpp"
#include "physics/SpectrumLUT.hpp"
#include "physics/VolumeGenerator.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace rs {

namespace {

glm::vec3 acesFilmicCpu(const glm::vec3& x) {
    constexpr float a = 2.51f;
    constexpr float b = 0.03f;
    constexpr float c = 2.43f;
    constexpr float d = 0.59f;
    constexpr float e = 0.14f;
    glm::vec3 num = x * (a * x + b);
    glm::vec3 den = x * (c * x + d) + e;
    return glm::clamp(num / den, 0.0f, 1.0f);
}

float linearToSrgbChannel(float c) {
    c = std::clamp(c, 0.0f, 1.0f);
    return (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
}

bool configRequiresAccumReset(const RenderConfig& a, const RenderConfig& b) {
    return a.offlineAccum != b.offlineAccum ||
           a.skyboxMode != b.skyboxMode ||
           a.debugView != b.debugView ||
           a.showCalibrationSphere != b.showCalibrationSphere ||
           a.metricType != b.metricType ||
           a.integratorType != b.integratorType ||
           a.maxSteps != b.maxSteps ||
           a.diskEnabled != b.diskEnabled ||
           a.beamingEnabled != b.beamingEnabled ||
           a.spectralMode != b.spectralMode ||
           a.aberrationEnabled != b.aberrationEnabled ||
           a.diskMode != b.diskMode ||
           a.earlyTermEnabled != b.earlyTermEnabled ||
           a.leapfrogEnabled != b.leapfrogEnabled ||
           a.occupancyGridEnabled != b.occupancyGridEnabled ||
           a.diskRotationEnabled != b.diskRotationEnabled ||
           ((a.offlineAccum && b.offlineAccum) && std::abs(a.diskTime - b.diskTime) > 1e-5f) ||
           std::abs(a.diskFlowCycle - b.diskFlowCycle) > 1e-4f ||
           std::abs(a.gridOpacity - b.gridOpacity) > 1e-5f ||
           std::abs(a.starIntensity - b.starIntensity) > 1e-5f ||
           std::abs(a.renderScale - b.renderScale) > 1e-5f ||
           std::abs(a.bhMass - b.bhMass) > 1e-5f ||
           std::abs(a.wormholeThroat - b.wormholeThroat) > 1e-5f ||
           std::abs(a.escapeRadius - b.escapeRadius) > 1e-5f ||
           std::abs(a.spinA - b.spinA) > 1e-5f ||
           std::abs(a.fixedStepSize - b.fixedStepSize) > 1e-6f ||
           std::abs(a.adaptiveTol - b.adaptiveTol) > 1e-8f ||
           std::abs(a.minStepSize - b.minStepSize) > 1e-7f ||
           std::abs(a.maxStepSize - b.maxStepSize) > 1e-5f ||
           std::abs(a.diskInnerR - b.diskInnerR) > 1e-5f ||
           std::abs(a.diskOuterR - b.diskOuterR) > 1e-5f ||
           std::abs(a.diskBaseTemp - b.diskBaseTemp) > 1e-2f ||
           std::abs(a.diskBrightness - b.diskBrightness) > 1e-5f ||
           std::abs(a.diskHalfHeight - b.diskHalfHeight) > 1e-5f ||
           std::abs(a.volOpticalDepth - b.volOpticalDepth) > 1e-5f ||
           std::abs(a.volTurbulence - b.volTurbulence) > 1e-5f ||
           std::abs(a.volStepSize - b.volStepSize) > 1e-5f ||
           std::abs(a.leapfrogRadius - b.leapfrogRadius) > 1e-4f;
}

} // namespace

RenderPipeline::RenderPipeline(std::filesystem::path shaderDir, std::filesystem::path assetDir)
    : assetDir_(std::move(assetDir)),
      shaders_(std::move(shaderDir)) {}

RenderPipeline::~RenderPipeline() {
    if (emptyVao_ != 0) {
        glDeleteVertexArrays(1, &emptyVao_);
        emptyVao_ = 0;
    }
}

bool RenderPipeline::init() {
    glCreateVertexArrays(1, &emptyVao_);

    cameraUbo_.create(0);
    settingsUbo_.create(1);
    physicsUbo_.create(3);
    statsBuffer_.create(2);
    kernelTimer_.init();
    bloomTimer_.init();

    if (!shaders_.loadComputeProgram("raymarch", "raymarch.comp")) {
        return false;
    }
    if (!shaders_.loadComputeProgram("bloom", "bloom.comp")) {
        return false;
    }
    if (!shaders_.loadGraphicsProgram("present", "fullscreen.vert", "tonemap_present.frag")) {
        return false;
    }

    std::filesystem::path defaultHdr = assetDir_ / "default_skybox.hdr";
    std::string err;
    if (std::filesystem::exists(defaultHdr) &&
        skyboxTex_.loadHdrEquirectangular(defaultHdr.string(), err)) {
        config_.skyboxMode = 1;
    } else {
        skyboxTex_.createProceduralHdrSkybox(1024, 512);
        config_.skyboxMode = 1;
    }

    std::filesystem::path universeBHdr = assetDir_ / "universe_b.hdr";
    if (!std::filesystem::exists(universeBHdr) ||
        !skyboxBTex_.loadHdrEquirectangular(universeBHdr.string(), err)) {
        skyboxBTex_.createProceduralUniverseBSkybox(1024, 512);
    }

    auto lutPixels = physics::buildBlackbodyLutRgba32f(512, 800.0f, 40000.0f);
    blackbodyLutTex_.createFromRgba32fData(512, 1, lutPixels.data(), GL_LINEAR, GL_CLAMP_TO_EDGE);

    volumeDensityCpu_ = physics::generateTurbulentDiskVolume();
    volumeDensityTex_.createR16f(physics::kVolW, physics::kVolH, physics::kVolD,
                                 volumeDensityCpu_.data(), GL_LINEAR, GL_CLAMP_TO_EDGE);
    rebuildOccupancyGridIfNeeded();

    applyPreset(RuntimePreset::DevIGPU);
    prevConfig_ = config_;
    return true;
}

void RenderPipeline::rebuildOccupancyGridIfNeeded() {
    bool changed = (occupancyGridTex_.handle() == 0) ||
                   cachedOccRotInv_ != config_.diskRotationEnabled ||
                   std::abs(cachedOccInnerR_ - config_.diskInnerR) > 1e-4f ||
                   std::abs(cachedOccOuterR_ - config_.diskOuterR) > 1e-4f ||
                   std::abs(cachedOccHalfH_ - config_.diskHalfHeight) > 1e-4f ||
                   std::abs(cachedOccTurb_ - config_.volTurbulence) > 1e-4f;
    if (!changed) return;

    auto occ = physics::buildDiskOccupancyGrid(volumeDensityCpu_,
                                               config_.diskInnerR,
                                               config_.diskOuterR,
                                               config_.diskHalfHeight,
                                               config_.volTurbulence,
                                               config_.diskRotationEnabled);
    occBoxR_ = occ.occBoxR;
    occBoxH_ = occ.occBoxH;
    occMinCellSize_ = occ.minCellSize;
    telemetry_.occupancyFraction = occ.occupiedFraction;

    if (occupancyGridTex_.handle() == 0) {
        occupancyGridTex_.createR8(physics::kOccW, physics::kOccH, physics::kOccD,
                                   occ.distField.data(), GL_NEAREST, GL_CLAMP_TO_EDGE);
    } else {
        occupancyGridTex_.updateR8(occ.distField.data());
    }

    cachedOccInnerR_ = config_.diskInnerR;
    cachedOccOuterR_ = config_.diskOuterR;
    cachedOccHalfH_ = config_.diskHalfHeight;
    cachedOccTurb_ = config_.volTurbulence;
    cachedOccRotInv_ = config_.diskRotationEnabled;
}

void RenderPipeline::applyPreset(RuntimePreset preset) {
    config_.preset = preset;
    switch (preset) {
        case RuntimePreset::DevIGPU:
            config_.renderScale = 0.50f;
            config_.offlineAccum = false;
            config_.maxSteps = 240;
            config_.adaptiveTol = 2e-4f;
            config_.fixedStepSize = 0.14f;
            config_.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
            config_.volStepSize = 0.28f;
            break;
        case RuntimePreset::Balanced:
            config_.renderScale = 0.75f;
            config_.offlineAccum = false;
            config_.maxSteps = 220;
            config_.adaptiveTol = 2e-4f;
            config_.fixedStepSize = 0.13f;
            config_.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
            config_.volStepSize = 0.22f;
            break;
        case RuntimePreset::Realtime1080p:
            config_.renderScale = 1.0f;
            config_.offlineAccum = false;
            config_.maxSteps = 320;
            config_.adaptiveTol = 1e-4f;
            config_.fixedStepSize = 0.12f;
            config_.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
            config_.volStepSize = 0.18f;
            break;
        case RuntimePreset::OfflineHQ:
            config_.renderScale = 1.0f;
            config_.offlineAccum = true;
            config_.maxSteps = 1024;
            config_.adaptiveTol = 1e-6f;
            config_.fixedStepSize = 0.05f;
            config_.spectralMode = static_cast<int>(SpectralMode::DirectSpectral);
            config_.volStepSize = 0.10f;
            if (config_.targetOfflineSpp < 16) {
                config_.targetOfflineSpp = 64;
            }
            break;
    }
    config_.earlyTermEnabled = true;
    config_.leapfrogEnabled = true;
    config_.occupancyGridEnabled = true;
    resetAccumulation();
}

void RenderPipeline::resetAccumulation() {
    accumCount_ = 0;
    if (config_.offlineAccum) {
        accumTex_.clearZero();
    }
}

void RenderPipeline::setBenchmarkTimingMode(bool enabled) {
    kernelTimer_.setSynchronous(enabled);
    bloomTimer_.setSynchronous(enabled);
    if (enabled) {
        collectStats_ = true;
    }
}

void RenderPipeline::drainGpuTimers() {
    kernelTimer_.drain();
    bloomTimer_.drain();
    telemetry_.computeKernelMs = 0.0;
    telemetry_.bloomMs = 0.0;
}

bool RenderPipeline::reloadShaders() {
    bool ok = shaders_.reloadAll();
    if (ok) {
        resetAccumulation();
    }
    return ok;
}

bool RenderPipeline::loadSkyboxHdr(const std::string& path, std::string& outError) {
    if (!skyboxTex_.loadHdrEquirectangular(path, outError)) {
        return false;
    }
    config_.skyboxMode = 1;
    resetAccumulation();
    return true;
}

void RenderPipeline::useBuiltinProceduralSkybox() {
    skyboxTex_.createProceduralHdrSkybox(1024, 512);
    config_.skyboxMode = 1;
    resetAccumulation();
}

void RenderPipeline::ensureRenderTargetSize(int width, int height) {
    int rw = std::max(1, static_cast<int>(std::round(static_cast<float>(width) * config_.renderScale)));
    int rh = std::max(1, static_cast<int>(std::round(static_cast<float>(height) * config_.renderScale)));
    if (rw != accumTex_.width() || rh != accumTex_.height()) {
        accumTex_.createRgba32f(rw, rh, GL_LINEAR, GL_CLAMP_TO_EDGE);
        hdrOutTex_.createRgba16f(rw, rh, GL_LINEAR, GL_CLAMP_TO_EDGE);
        ensureBloomMipSizes(rw, rh);
        accumCount_ = 0;
    }
}

void RenderPipeline::ensureBloomMipSizes(int rw, int rh) {
    for (int m = 0; m < kBloomMips; ++m) {
        int mw = std::max(1, rw >> (m + 1));
        int mh = std::max(1, rh >> (m + 1));
        bloomMips_[m].createRgba16f(mw, mh, GL_LINEAR, GL_CLAMP_TO_EDGE);
    }
}

void RenderPipeline::runBloomPass() {
    GLuint prog = shaders_.getProgram("bloom");
    if (prog == 0 || hdrOutTex_.handle() == 0 || bloomMips_[0].handle() == 0) {
        telemetry_.bloomMs = 0.0;
        return;
    }

    GLint passLoc = glGetUniformLocation(prog, "uBloomPass");
    GLint paramLoc = glGetUniformLocation(prog, "uBloomParams");
    GLint sizeLoc = glGetUniformLocation(prog, "uDstSize");

    bloomTimer_.begin();
    glUseProgram(prog);

    // [RESTORED-D6] 5-level Jimenez 13-tap downsample (with Karis weighting) + 3x3 tent upsample
    for (int m = 0; m < kBloomMips; ++m) {
        GLuint srcTex = (m == 0) ? hdrOutTex_.handle() : bloomMips_[m - 1].handle();
        int mw = bloomMips_[m].width();
        int mh = bloomMips_[m].height();

        glUniform1i(passLoc, (m == 0) ? 0 : 1);
        glUniform4f(paramLoc, config_.bloomThreshold, config_.bloomKnee, config_.bloomRadius, 1.0f);
        glUniform2i(sizeLoc, mw, mh);

        glBindTextureUnit(0, srcTex);
        glBindImageTexture(0, bloomMips_[m].handle(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);

        GLuint gx = static_cast<GLuint>((mw + 15) / 16);
        GLuint gy = static_cast<GLuint>((mh + 15) / 16);
        glDispatchCompute(gx, gy, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    }

    for (int m = kBloomMips - 2; m >= 0; --m) {
        GLuint srcTex = bloomMips_[m + 1].handle();
        int mw = bloomMips_[m].width();
        int mh = bloomMips_[m].height();

        glUniform1i(passLoc, 2);
        glUniform4f(paramLoc, config_.bloomThreshold, config_.bloomKnee, config_.bloomRadius, 1.0f);
        glUniform2i(sizeLoc, mw, mh);

        glBindTextureUnit(0, srcTex);
        glBindImageTexture(0, bloomMips_[m].handle(), 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA16F);

        GLuint gx = static_cast<GLuint>((mw + 15) / 16);
        GLuint gy = static_cast<GLuint>((mh + 15) / 16);
        glDispatchCompute(gx, gy, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT);
    }

    bloomTimer_.end();
    telemetry_.bloomMs = bloomTimer_.lastElapsedMs();
}

void RenderPipeline::dispatchComputePass(const Camera& camera) {
    int rw = accumTex_.width();
    int rh = accumTex_.height();

    CameraBasis basis = camera.basis();
    CameraUBO camData{};
    camData.posTanHalfFov = glm::vec4(basis.position, basis.tanHalfFov);
    camData.forwardAspect = glm::vec4(basis.forward, basis.aspect);
    camData.rightPad = glm::vec4(basis.right, 0.0f);
    camData.upPad = glm::vec4(basis.up, 0.0f);
    camData.betaPad = glm::vec4(camera.beta(), 0.0f);
    cameraUbo_.update(camData);

    RenderSettingsUBO setData{};
    setData.resolutionAccum = glm::ivec4(rw, rh, frameIndex_, accumCount_);
    setData.modeFlags = glm::ivec4(config_.skyboxMode,
                                   config_.debugView,
                                   config_.toneMapMode,
                                   config_.offlineAccum ? 1 : 0);
    setData.postParams = glm::vec4(config_.exposure,
                                   config_.gridOpacity,
                                   config_.starIntensity,
                                   config_.showCalibrationSphere ? 1.0f : 0.0f);
    setData.bloomParams = glm::vec4((config_.bloomEnabled && config_.debugView == 0) ? config_.bloomStrength : 0.0f,
                                    config_.bloomThreshold,
                                    config_.bloomKnee,
                                    config_.bloomRadius);
    settingsUbo_.update(setData);

    rebuildOccupancyGridIfNeeded();

    PhysicsUBO physData{};
    physData.metricConfig = glm::ivec4(config_.metricType,
                                       config_.integratorType,
                                       config_.maxSteps,
                                       config_.diskEnabled ? 1 : 0);
    physData.metricParams = glm::vec4(config_.bhMass,
                                      config_.wormholeThroat,
                                      config_.escapeRadius,
                                      config_.spinA);
    physData.solverParams = glm::vec4(config_.fixedStepSize,
                                      config_.adaptiveTol,
                                      config_.minStepSize,
                                      config_.maxStepSize);
    physData.diskParams = glm::vec4(config_.diskInnerR,
                                    config_.diskOuterR,
                                    config_.diskBaseTemp,
                                    config_.diskBrightness);
    physData.relativityFlags = glm::ivec4(config_.beamingEnabled ? 1 : 0,
                                          config_.spectralMode,
                                          config_.aberrationEnabled ? 1 : 0,
                                          config_.diskMode);
    physData.volumeParams = glm::vec4(config_.diskHalfHeight,
                                      config_.volOpticalDepth,
                                      config_.volTurbulence,
                                      config_.volStepSize);
    physData.accelFlags = glm::ivec4(config_.earlyTermEnabled ? 1 : 0,
                                     config_.leapfrogEnabled ? 1 : 0,
                                     config_.occupancyGridEnabled ? 1 : 0,
                                     config_.diskRotationEnabled ? 1 : 0);
    physData.accelParams = glm::vec4(config_.leapfrogRadius,
                                     occBoxR_,
                                     occBoxH_,
                                     occMinCellSize_);
    // Convert dynamical black-hole time tau -> geometric coordinate time t = tau * M
    // so Keplerian angular rate preserves physical Omega_K(r) ratios while scaling with bhMass.
    float safeM = std::max(config_.bhMass, 1e-4f);
    physData.timeParams = glm::vec4(config_.diskTime * safeM,
                                    std::max(config_.diskFlowCycle, 1.0f) * safeM,
                                    collectStats_ ? 1.0f : 0.0f,
                                    0.0f);
    physicsUbo_.update(physData);

    if (collectStats_) {
        if (statsPending_) {
            RayStatsGPU prevStats = statsBuffer_.readBack();
            if (prevStats.rayCount > 0) {
                telemetry_.avgStepsPerRay =
                    static_cast<double>(prevStats.totalSteps) / static_cast<double>(prevStats.rayCount);
                telemetry_.maxStepsPerRay = prevStats.maxSteps;
                telemetry_.trappedFraction =
                    static_cast<double>(prevStats.trappedCount) / static_cast<double>(prevStats.rayCount);
            }
        }
        statsBuffer_.reset();
        statsPending_ = true;
    } else {
        statsPending_ = false;
    }

    GLuint prog = shaders_.getProgram("raymarch");
    if (prog == 0) return;

    glUseProgram(prog);
    glBindImageTexture(0, accumTex_.handle(), 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA32F);
    glBindImageTexture(1, hdrOutTex_.handle(), 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glBindTextureUnit(2, skyboxTex_.handle());
    glBindTextureUnit(3, skyboxBTex_.handle());
    glBindTextureUnit(4, blackbodyLutTex_.handle());
    glBindTextureUnit(5, volumeDensityTex_.handle());
    glBindTextureUnit(6, occupancyGridTex_.handle());

    GLuint groupsX = static_cast<GLuint>((rw + 15) / 16);
    GLuint groupsY = static_cast<GLuint>((rh + 15) / 16);

    kernelTimer_.begin();
    glDispatchCompute(groupsX, groupsY, 1);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_TEXTURE_FETCH_BARRIER_BIT |
                    (collectStats_ ? GL_SHADER_STORAGE_BARRIER_BIT : 0u));
    kernelTimer_.end();

    telemetry_.computeKernelMs = kernelTimer_.lastElapsedMs();
    telemetry_.renderWidth = rw;
    telemetry_.renderHeight = rh;

    if (config_.offlineAccum) {
        ++accumCount_;
    } else {
        accumCount_ = 1;
    }
    telemetry_.accumulatedSamples = accumCount_;
    ++frameIndex_;
}

void RenderPipeline::renderFrame(Camera& camera, int windowWidth, int windowHeight) {
    if (windowWidth <= 0 || windowHeight <= 0) return;

    camera.setAspect(static_cast<float>(windowWidth) / static_cast<float>(windowHeight));
    ensureRenderTargetSize(windowWidth, windowHeight);

    if (camera.isDirty() || configRequiresAccumReset(config_, prevConfig_)) {
        resetAccumulation();
        camera.clearDirty();
        prevConfig_ = config_;
    }

    bool shouldTrace = !config_.offlineAccum || (accumCount_ < config_.targetOfflineSpp);
    if (shouldTrace) {
        dispatchComputePass(camera);
    }

    if (config_.bloomEnabled && config_.debugView == 0) {
        runBloomPass();
    } else {
        telemetry_.bloomMs = 0.0;
    }

    glViewport(0, 0, windowWidth, windowHeight);

    GLuint presentProg = shaders_.getProgram("present");
    if (presentProg != 0) {
        RenderSettingsUBO setData{};
        setData.resolutionAccum = glm::ivec4(hdrOutTex_.width(), hdrOutTex_.height(), frameIndex_, accumCount_);
        setData.modeFlags = glm::ivec4(config_.skyboxMode,
                                       config_.debugView,
                                       config_.toneMapMode,
                                       config_.offlineAccum ? 1 : 0);
        setData.postParams = glm::vec4(config_.exposure,
                                       config_.gridOpacity,
                                       config_.starIntensity,
                                       config_.showCalibrationSphere ? 1.0f : 0.0f);
        setData.bloomParams = glm::vec4((config_.bloomEnabled && config_.debugView == 0) ? config_.bloomStrength : 0.0f,
                                        config_.bloomThreshold,
                                        config_.bloomKnee,
                                        config_.bloomRadius);
        settingsUbo_.update(setData);

        glUseProgram(presentProg);
        glBindTextureUnit(0, hdrOutTex_.handle());
        glBindTextureUnit(1, bloomMips_[0].handle());
        glBindVertexArray(emptyVao_);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
}

void RenderPipeline::renderMultiSampleBatch(Camera& camera, int targetSpp) {
    bool savedOffline = config_.offlineAccum;
    config_.offlineAccum = true;
    resetAccumulation();

    int count = std::max(1, targetSpp);
    for (int i = 0; i < count; ++i) {
        dispatchComputePass(camera);
    }
    glFinish();

    config_.offlineAccum = savedOffline;
    prevConfig_ = config_;
}

bool RenderPipeline::exportFrameHdr(const std::filesystem::path& outputPath, Camera& camera, int spp) {
    if (hdrOutTex_.width() <= 0 || hdrOutTex_.height() <= 0) return false;
    if (outputPath.has_parent_path()) {
        std::filesystem::create_directories(outputPath.parent_path());
    }

    if (!config_.offlineAccum || accumCount_ < spp) {
        renderMultiSampleBatch(camera, spp);
    } else {
        glFinish();
    }

    std::vector<float> rgba;
    if (!hdrOutTex_.readBackRgba32f(rgba)) return false;

    int w = hdrOutTex_.width();
    int h = hdrOutTex_.height();
    std::vector<float> rgbFlipped(static_cast<size_t>(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        int srcY = h - 1 - y;
        for (int x = 0; x < w; ++x) {
            size_t srcIdx = (static_cast<size_t>(srcY) * w + x) * 4;
            size_t dstIdx = (static_cast<size_t>(y) * w + x) * 3;
            rgbFlipped[dstIdx + 0] = rgba[srcIdx + 0];
            rgbFlipped[dstIdx + 1] = rgba[srcIdx + 1];
            rgbFlipped[dstIdx + 2] = rgba[srcIdx + 2];
        }
    }

    return stbi_write_hdr(outputPath.string().c_str(), w, h, 3, rgbFlipped.data()) != 0;
}

bool RenderPipeline::exportFramePng(const std::filesystem::path& outputPath, Camera& camera, int spp) {
    if (hdrOutTex_.width() <= 0 || hdrOutTex_.height() <= 0) return false;
    if (outputPath.has_parent_path()) {
        std::filesystem::create_directories(outputPath.parent_path());
    }

    if (!config_.offlineAccum || accumCount_ < spp) {
        renderMultiSampleBatch(camera, spp);
    } else {
        glFinish();
    }

    std::vector<float> rgba;
    if (!hdrOutTex_.readBackRgba32f(rgba)) return false;

    std::vector<float> bloomRgba;
    int bw = 0;
    int bh = 0;
    bool applyBloom = config_.bloomEnabled && config_.debugView == 0 && config_.bloomStrength > 0.0f;
    if (applyBloom) {
        runBloomPass();
        glFinish();
        bw = bloomMips_[0].width();
        bh = bloomMips_[0].height();
        if (!bloomMips_[0].readBackRgba32f(bloomRgba) || bw <= 0 || bh <= 0) {
            applyBloom = false;
        }
    }

    auto sampleBloomBilinear = [&](float u, float v) -> glm::vec3 {
        float fx = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(bw) - 0.5f;
        float fy = std::clamp(v, 0.0f, 1.0f) * static_cast<float>(bh) - 0.5f;
        int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, bw - 1);
        int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, bh - 1);
        int x1 = std::min(x0 + 1, bw - 1);
        int y1 = std::min(y0 + 1, bh - 1);
        float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
        float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);

        auto fetch = [&](int bx, int by) -> glm::vec3 {
            size_t bi = (static_cast<size_t>(by) * bw + bx) * 4;
            return glm::vec3(bloomRgba[bi], bloomRgba[bi + 1], bloomRgba[bi + 2]);
        };
        glm::vec3 c0 = glm::mix(fetch(x0, y0), fetch(x1, y0), tx);
        glm::vec3 c1 = glm::mix(fetch(x0, y1), fetch(x1, y1), tx);
        return glm::mix(c0, c1, ty);
    };

    int w = hdrOutTex_.width();
    int h = hdrOutTex_.height();
    std::vector<std::uint8_t> pngData(static_cast<size_t>(w) * h * 3);

    for (int y = 0; y < h; ++y) {
        int srcY = h - 1 - y;
        float v = (static_cast<float>(srcY) + 0.5f) / static_cast<float>(h);
        for (int x = 0; x < w; ++x) {
            size_t srcIdx = (static_cast<size_t>(srcY) * w + x) * 4;
            size_t dstIdx = (static_cast<size_t>(y) * w + x) * 3;

            glm::vec3 hdr(rgba[srcIdx + 0], rgba[srcIdx + 1], rgba[srcIdx + 2]);
            glm::vec3 outCol;
            if (config_.debugView != 0) {
                outCol = glm::clamp(hdr, 0.0f, 1.0f);
            } else {
                if (applyBloom) {
                    float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(w);
                    hdr += config_.bloomStrength * sampleBloomBilinear(u, v);
                }
                glm::vec3 exposed = hdr * config_.exposure;
                glm::vec3 mapped = (config_.toneMapMode == 1)
                    ? acesFilmicCpu(exposed)
                    : glm::clamp(exposed, 0.0f, 1.0f);
                outCol = glm::vec3(linearToSrgbChannel(mapped.r),
                                   linearToSrgbChannel(mapped.g),
                                   linearToSrgbChannel(mapped.b));
            }
            pngData[dstIdx + 0] = static_cast<std::uint8_t>(std::round(outCol.r * 255.0f));
            pngData[dstIdx + 1] = static_cast<std::uint8_t>(std::round(outCol.g * 255.0f));
            pngData[dstIdx + 2] = static_cast<std::uint8_t>(std::round(outCol.b * 255.0f));
        }
    }

    return stbi_write_png(outputPath.string().c_str(), w, h, 3, pngData.data(), w * 3) != 0;
}

bool RenderPipeline::readBackHdrOutput(std::vector<float>& outRgba, int& outW, int& outH) const {
    outW = hdrOutTex_.width();
    outH = hdrOutTex_.height();
    return hdrOutTex_.readBackRgba32f(outRgba);
}

} // namespace rs
