#pragma once

#include <glad/gl.h>
#include <glm/glm.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace rs {

struct alignas(16) CameraUBO {
    glm::vec4 posTanHalfFov{0.0f};   // xyz = pos, w = tan(fov/2)
    glm::vec4 forwardAspect{0.0f};   // xyz = forward, w = aspect
    glm::vec4 rightPad{0.0f};        // xyz = right
    glm::vec4 upPad{0.0f};           // xyz = up
    glm::vec4 betaPad{0.0f};         // xyz = beta (v/c)
};
static_assert(sizeof(CameraUBO) == 80 && sizeof(CameraUBO) % 16 == 0);

struct alignas(16) RenderSettingsUBO {
    glm::ivec4 resolutionAccum{1280, 720, 0, 0}; // x=W, y=H, z=frameIdx, w=accumCount
    glm::ivec4 modeFlags{0, 0, 1, 0};            // x=skyboxMode, y=debugView, z=toneMap, w=offlineAccum
    glm::vec4 postParams{1.0f, 0.25f, 1.0f, 0.0f}; // x=exposure, y=gridOpacity, z=starIntensity, w=calibSphere
    glm::vec4 bloomParams{0.0f, 1.0f, 0.5f, 1.25f}; // x=effectiveStrength, y=threshold, z=knee, w=filterRadius
};
static_assert(sizeof(RenderSettingsUBO) == 64 && sizeof(RenderSettingsUBO) % 16 == 0);

struct alignas(16) PhysicsUBO {
    glm::ivec4 metricConfig{1, 1, 256, 1};           // x=metric(0=Flat,1=Schwarzschild,2=Wormhole,3=Kerr), y=integrator(0=RK4,1=CashKarp), z=maxSteps, w=diskEnabled
    glm::vec4 metricParams{1.0f, 2.2f, 60.0f, 0.0f}; // x=M, y=wormhole b0, z=escapeRadius, w=spinA
    glm::vec4 solverParams{0.12f, 1e-3f, 5e-4f, 2.5f}; // x=fixedStep, y=adaptiveTol, z=minStep, w=maxStep
    glm::vec4 diskParams{6.0f, 18.0f, 6500.0f, 2.2f}; // x=innerR, y=outerR, z=baseTemp, w=brightness
    glm::ivec4 relativityFlags{1, 1, 1, 0};          // x=beamingEnabled, y=spectralMode(0=Naive,1=LUT,2=Direct), z=aberrationEnabled, w=diskMode(0=Planar,1=Volumetric)
    glm::vec4 volumeParams{0.8f, 1.6f, 0.75f, 0.28f}; // x=diskHalfHeight, y=volOpticalDepth, z=volTurbulence, w=volStepSize
    glm::ivec4 accelFlags{1, 1, 1, 1};               // x=earlyTermEnabled, y=leapfrogEnabled, z=occupancyGridEnabled, w=diskRotationEnabled
    glm::vec4 accelParams{22.0f, 16.5f, 2.8f, 0.35f}; // x=leapfrogRadius, y=occBoxR, z=occBoxH, w=occMinCellSize
    glm::vec4 timeParams{0.0f, 16.0f, 0.0f, 0.0f};   // x=diskTimeGeom, y=flowCycleGeom, z/w=pad
};
static_assert(sizeof(PhysicsUBO) == 144 && sizeof(PhysicsUBO) % 16 == 0);

struct alignas(16) RayStatsGPU {
    std::uint32_t totalSteps = 0;
    std::uint32_t maxSteps = 0;
    std::uint32_t rayCount = 0;
    std::uint32_t trappedCount = 0;
};
static_assert(sizeof(RayStatsGPU) == 16);

template <typename T>
class UniformBuffer {
public:
    UniformBuffer() = default;
    ~UniformBuffer() { destroy(); }

    UniformBuffer(const UniformBuffer&) = delete;
    UniformBuffer& operator=(const UniformBuffer&) = delete;

    void create(GLuint bindingPoint) {
        destroy();
        binding_ = bindingPoint;
        glCreateBuffers(1, &handle_);
        glNamedBufferStorage(handle_, sizeof(T), nullptr, GL_DYNAMIC_STORAGE_BIT);
        glBindBufferBase(GL_UNIFORM_BUFFER, binding_, handle_);
    }

    void update(const T& data) const {
        if (handle_ != 0) {
            glNamedBufferSubData(handle_, 0, sizeof(T), &data);
            glBindBufferBase(GL_UNIFORM_BUFFER, binding_, handle_);
        }
    }

    void destroy() {
        if (handle_ != 0) {
            glDeleteBuffers(1, &handle_);
            handle_ = 0;
        }
    }

private:
    GLuint handle_ = 0;
    GLuint binding_ = 0;
};

/// Ring-buffered GL_TIME_ELAPSED GPU timer with optional synchronous benchmark mode.
class GpuTimer {
public:
    GpuTimer() = default;
    ~GpuTimer() { destroy(); }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void init();
    void destroy();

    void setSynchronous(bool sync);
    void drain();

    void begin();
    void end();

    double lastElapsedMs() const { return lastMs_; }

private:
    static constexpr int kRingSize = 3;
    std::array<GLuint, kRingSize> queries_{};
    std::array<bool, kRingSize> active_{};
    int writeIndex_ = 0;
    double lastMs_ = 0.0;
    bool synchronous_ = false;
};

class Texture2D {
public:
    Texture2D() = default;
    ~Texture2D() { destroy(); }

    Texture2D(const Texture2D&) = delete;
    Texture2D& operator=(const Texture2D&) = delete;

    void createRgba32f(int width, int height, GLenum filter = GL_LINEAR, GLenum wrap = GL_CLAMP_TO_EDGE);
    void createRgba16f(int width, int height, GLenum filter = GL_LINEAR, GLenum wrap = GL_CLAMP_TO_EDGE);
    void createFromRgba32fData(int width, int height, const float* data, GLenum filter = GL_LINEAR, GLenum wrap = GL_CLAMP_TO_EDGE);
    void clearZero() const;
    bool loadHdrEquirectangular(const std::string& path, std::string& outError);
    void createProceduralHdrSkybox(int width = 1024, int height = 512);
    void createProceduralUniverseBSkybox(int width = 1024, int height = 512);

    bool readBackRgba32f(std::vector<float>& outPixels) const;

    void destroy();

    GLuint handle() const { return handle_; }
    int width() const { return width_; }
    int height() const { return height_; }
    const std::string& loadedPath() const { return loadedPath_; }

private:
    GLuint handle_ = 0;
    int width_ = 0;
    int height_ = 0;
    std::string loadedPath_;
};

class Texture3D {
public:
    Texture3D() = default;
    ~Texture3D() { destroy(); }

    Texture3D(const Texture3D&) = delete;
    Texture3D& operator=(const Texture3D&) = delete;

    void createR16f(int w, int h, int d, const float* data,
                    GLenum filter = GL_LINEAR, GLenum wrap = GL_CLAMP_TO_EDGE);
    void createR8(int w, int h, int d, const std::uint8_t* data,
                  GLenum filter = GL_NEAREST, GLenum wrap = GL_CLAMP_TO_EDGE);
    void updateR8(const std::uint8_t* data) const;
    void destroy();

    GLuint handle() const { return handle_; }
    int width() const { return width_; }
    int height() const { return height_; }
    int depth() const { return depth_; }

private:
    GLuint handle_ = 0;
    int width_ = 0;
    int height_ = 0;
    int depth_ = 0;
};

class StatsBuffer {
public:
    StatsBuffer() = default;
    ~StatsBuffer() { destroy(); }

    StatsBuffer(const StatsBuffer&) = delete;
    StatsBuffer& operator=(const StatsBuffer&) = delete;

    void create(GLuint bindingPoint);
    void reset() const;
    RayStatsGPU readBack() const;
    void destroy();

private:
    GLuint handle_ = 0;
    GLuint binding_ = 0;
};

} // namespace rs
