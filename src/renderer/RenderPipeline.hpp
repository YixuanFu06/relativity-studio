#pragma once

#include "core/Camera.hpp"
#include "core/GpuResources.hpp"
#include "core/ShaderManager.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace rs {

enum class RuntimePreset : int {
    DevIGPU = 0,
    Realtime1080p = 1,
    OfflineHQ = 2,
    Balanced = 3
};

enum class MetricType : int {
    Flat = 0,
    Schwarzschild = 1,
    Wormhole = 2,
    Kerr = 3
};

enum class SpectralMode : int {
    NaiveRGB = 0,
    SpectralLUT = 1,
    DirectSpectral = 2
};

enum class DiskMode : int {
    PlanarThin = 0,
    Volumetric3D = 1
};

enum class IntegratorType : int {
    RK4Fixed = 0,
    CashKarpAdaptive = 1
};

struct RenderConfig {
    RuntimePreset preset = RuntimePreset::DevIGPU;
    float renderScale = 0.5f;
    bool offlineAccum = false;
    int targetOfflineSpp = 64;

    int skyboxMode = 1;       // 0 = Procedural, 1 = Equirectangular HDR Texture
    int debugView = 0;        // 0 = Beauty, 1 = Ray Dir, 2 = Step Heatmap, 3 = g-Factor Redshift Map
    int toneMapMode = 1;      // 0 = Linear Clamped, 1 = ACES Filmic
    float exposure = 1.0f;
    float gridOpacity = 0.12f;
    float starIntensity = 1.0f;
    bool showCalibrationSphere = false;

    // Spacetime & Solver Configuration (Milestone 2+)
    int metricType = static_cast<int>(MetricType::Schwarzschild);
    int integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
    int maxSteps = 256;
    bool diskEnabled = true;

    float bhMass = 1.0f;
    float wormholeThroat = 2.2f;
    float escapeRadius = 60.0f;
    float spinA = 0.0f;

    float fixedStepSize = 0.12f;
    float adaptiveTol = 2e-4f;
    float minStepSize = 1e-5f;
    float maxStepSize = 1.6f;

    float diskInnerR = 6.0f;
    float diskOuterR = 16.0f;
    float diskBaseTemp = 6500.0f;
    float diskBrightness = 2.2f;
    bool diskRotationEnabled = true;
    float diskTime = 0.0f;       // Dynamical time tau (units of M/c^3)
    float diskTimeScale = 1.0f;  // Interactive playback rate (tau per second)
    float diskFlowCycle = 16.0f; // Dual-phase shear loop cycle (units of M/c^3)

    // Relativistic Radiative Transfer, Spectral & Kinematics (Milestone 3)
    bool beamingEnabled = true;
    int spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    bool aberrationEnabled = true;

    // Heterogeneous 3D Volumetric Disk & Acceleration Structures (Milestone 4)
    int diskMode = static_cast<int>(DiskMode::PlanarThin);
    float diskHalfHeight = 0.8f;
    float volOpticalDepth = 1.6f;
    float volTurbulence = 0.75f;
    float volStepSize = 0.28f;
    bool earlyTermEnabled = true;
    bool leapfrogEnabled = true;
    bool occupancyGridEnabled = true;
    float leapfrogRadius = 22.0f;

    // Physically Motivated Post-Processing (Milestone 5)
    bool bloomEnabled = true;
    float bloomStrength = 0.22f;
    float bloomThreshold = 1.0f;
    float bloomKnee = 0.5f;
    float bloomRadius = 1.25f;
};

struct RenderTelemetry {
    double computeKernelMs = 0.0;
    double bloomMs = 0.0;
    int renderWidth = 0;
    int renderHeight = 0;
    int accumulatedSamples = 0;
    double avgStepsPerRay = 0.0;
    std::uint32_t maxStepsPerRay = 0;
    double trappedFraction = 0.0;
    float occupancyFraction = 0.0f;
};

class RenderPipeline {
public:
    RenderPipeline(std::filesystem::path shaderDir, std::filesystem::path assetDir);
    ~RenderPipeline();

    RenderPipeline(const RenderPipeline&) = delete;
    RenderPipeline& operator=(const RenderPipeline&) = delete;

    bool init();
    void applyPreset(RuntimePreset preset);

    void renderFrame(Camera& camera, int windowWidth, int windowHeight);
    bool reloadShaders();

    bool loadSkyboxHdr(const std::string& path, std::string& outError);
    void useBuiltinProceduralSkybox();

    bool exportFramePng(const std::filesystem::path& outputPath, Camera& camera, int spp);
    bool exportFrameHdr(const std::filesystem::path& outputPath, Camera& camera, int spp);
    bool readBackHdrOutput(std::vector<float>& outRgba, int& outW, int& outH) const;

    RenderConfig& config() { return config_; }
    const RenderConfig& config() const { return config_; }
    const RenderTelemetry& telemetry() const { return telemetry_; }
    const ShaderManager& shaders() const { return shaders_; }
    const std::string& skyboxLabel() const { return skyboxTex_.loadedPath(); }

    void resetAccumulation();
    void setBenchmarkTimingMode(bool enabled);
    void setCollectStats(bool enabled) { collectStats_ = enabled; }
    void drainGpuTimers();

private:
    void ensureRenderTargetSize(int width, int height);
    void ensureBloomMipSizes(int rw, int rh);
    void runBloomPass();
    void dispatchComputePass(const Camera& camera);
    void renderMultiSampleBatch(Camera& camera, int targetSpp);
    void rebuildOccupancyGridIfNeeded();

    std::filesystem::path assetDir_;
    ShaderManager shaders_;
    RenderConfig config_;
    RenderTelemetry telemetry_;

    UniformBuffer<CameraUBO> cameraUbo_;
    UniformBuffer<RenderSettingsUBO> settingsUbo_;
    UniformBuffer<PhysicsUBO> physicsUbo_;
    StatsBuffer statsBuffer_;
    GpuTimer kernelTimer_;
    GpuTimer bloomTimer_;

    Texture2D accumTex_;
    Texture2D hdrOutTex_;
    static constexpr int kBloomMips = 5;
    std::array<Texture2D, kBloomMips> bloomMips_;
    Texture2D skyboxTex_;
    Texture2D skyboxBTex_;
    Texture2D blackbodyLutTex_;
    Texture3D volumeDensityTex_;
    Texture3D occupancyGridTex_;
    std::vector<float> volumeDensityCpu_;
    float occBoxR_ = 16.5f;
    float occBoxH_ = 2.8f;
    float occMinCellSize_ = 0.35f;
    float cachedOccInnerR_ = -1.0f;
    float cachedOccOuterR_ = -1.0f;
    float cachedOccHalfH_ = -1.0f;
    float cachedOccTurb_ = -1.0f;
    bool cachedOccRotInv_ = false;

    GLuint emptyVao_ = 0;
    int frameIndex_ = 0;
    int accumCount_ = 0;
    bool collectStats_ = false;
    bool statsPending_ = false;
    RenderConfig prevConfig_{};
};

} // namespace rs
