#include "core/GpuResources.hpp"

#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace rs {

void GpuTimer::init() {
    destroy();
    glCreateQueries(GL_TIME_ELAPSED, kRingSize, queries_.data());
    active_.fill(false);
    writeIndex_ = 0;
    lastMs_ = 0.0;
}

void GpuTimer::destroy() {
    if (queries_[0] != 0) {
        glDeleteQueries(kRingSize, queries_.data());
        queries_.fill(0);
    }
    active_.fill(false);
}

void GpuTimer::setSynchronous(bool sync) {
    if (synchronous_ != sync) {
        drain();
        synchronous_ = sync;
    }
}

void GpuTimer::drain() {
    if (queries_[0] != 0) {
        glFinish();
    }
    active_.fill(false);
    writeIndex_ = 0;
    lastMs_ = 0.0;
}

void GpuTimer::begin() {
    if (queries_[0] == 0) return;
    if (synchronous_) {
        glBeginQuery(GL_TIME_ELAPSED, queries_[0]);
        return;
    }
    int readIdx = (writeIndex_ + 1) % kRingSize;
    if (active_[readIdx]) {
        GLuint available = 0;
        glGetQueryObjectuiv(queries_[readIdx], GL_QUERY_RESULT_AVAILABLE, &available);
        if (available) {
            GLuint64 ns = 0;
            glGetQueryObjectui64v(queries_[readIdx], GL_QUERY_RESULT, &ns);
            lastMs_ = static_cast<double>(ns) * 1e-6;
            active_[readIdx] = false;
        }
    }
    glBeginQuery(GL_TIME_ELAPSED, queries_[writeIndex_]);
}

void GpuTimer::end() {
    if (queries_[0] == 0) return;
    glEndQuery(GL_TIME_ELAPSED);
    if (synchronous_) {
        GLuint64 ns = 0;
        glGetQueryObjectui64v(queries_[0], GL_QUERY_RESULT, &ns);
        lastMs_ = static_cast<double>(ns) * 1e-6;
        return;
    }
    active_[writeIndex_] = true;
    writeIndex_ = (writeIndex_ + 1) % kRingSize;
}

void Texture2D::createRgba32f(int width, int height, GLenum filter, GLenum wrap) {
    if (handle_ != 0 && width_ == width && height_ == height) {
        return;
    }
    destroy();
    width_ = std::max(1, width);
    height_ = std::max(1, height);

    glCreateTextures(GL_TEXTURE_2D, 1, &handle_);
    glTextureStorage2D(handle_, 1, GL_RGBA32F, width_, height_);
    glTextureParameteri(handle_, GL_TEXTURE_MIN_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_MAG_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_S, static_cast<GLint>(wrap));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_T, static_cast<GLint>(wrap));
    clearZero();
}

void Texture2D::createRgba16f(int width, int height, GLenum filter, GLenum wrap) {
    if (handle_ != 0 && width_ == width && height_ == height) {
        return;
    }
    destroy();
    width_ = std::max(1, width);
    height_ = std::max(1, height);

    glCreateTextures(GL_TEXTURE_2D, 1, &handle_);
    glTextureStorage2D(handle_, 1, GL_RGBA16F, width_, height_);
    glTextureParameteri(handle_, GL_TEXTURE_MIN_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_MAG_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_S, static_cast<GLint>(wrap));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_T, static_cast<GLint>(wrap));
    clearZero();
}

void Texture2D::createFromRgba32fData(int width, int height, const float* data, GLenum filter, GLenum wrap) {
    destroy();
    width_ = std::max(1, width);
    height_ = std::max(1, height);
    loadedPath_ = "<memory RGBA32F texture>";

    glCreateTextures(GL_TEXTURE_2D, 1, &handle_);
    glTextureStorage2D(handle_, 1, GL_RGBA32F, width_, height_);
    if (data) {
        glTextureSubImage2D(handle_, 0, 0, 0, width_, height_, GL_RGBA, GL_FLOAT, data);
    }
    glTextureParameteri(handle_, GL_TEXTURE_MIN_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_MAG_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_S, static_cast<GLint>(wrap));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_T, static_cast<GLint>(wrap));
}

void Texture2D::clearZero() const {
    if (handle_ == 0) return;
    const float zero[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    glClearTexImage(handle_, 0, GL_RGBA, GL_FLOAT, zero);
}

bool Texture2D::loadHdrEquirectangular(const std::string& path, std::string& outError) {
    stbi_set_flip_vertically_on_load(0);
    int w = 0, h = 0, c = 0;
    float* data = stbi_loadf(path.c_str(), &w, &h, &c, 4);
    if (!data) {
        outError = std::string("stbi_loadf failed for '") + path + "': " +
                   (stbi_failure_reason() ? stbi_failure_reason() : "unknown error");
        return false;
    }

    destroy();
    width_ = w;
    height_ = h;
    loadedPath_ = path;

    glCreateTextures(GL_TEXTURE_2D, 1, &handle_);
    glTextureStorage2D(handle_, 1, GL_RGBA32F, width_, height_);
    glTextureSubImage2D(handle_, 0, 0, 0, width_, height_, GL_RGBA, GL_FLOAT, data);
    glTextureParameteri(handle_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(handle_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

    stbi_image_free(data);
    return true;
}

void Texture2D::createProceduralHdrSkybox(int width, int height) {
    destroy();
    width_ = width;
    height_ = height;
    loadedPath_ = "<builtin procedural HDR skybox>";

    std::vector<float> pixels(static_cast<size_t>(width_) * height_ * 4, 0.0f);

    auto hash21 = [](int x, int y) -> float {
        std::uint32_t n = static_cast<std::uint32_t>(x) * 374761393u +
                          static_cast<std::uint32_t>(y) * 668265263u;
        n = (n ^ (n >> 13)) * 1274126177u;
        return static_cast<float>(n & 0x00FFFFFFu) / 16777216.0f;
    };

    const float pi = 3.14159265358979f;
    for (int y = 0; y < height_; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_);
        float theta = v * pi;
        float sinTheta = std::sin(theta);
        float cosTheta = std::cos(theta);

        for (int x = 0; x < width_; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width_);
            float phi = u * 2.0f * pi;

            float dx = sinTheta * std::cos(phi);
            float dy = cosTheta;
            float dz = sinTheta * std::sin(phi);

            // Tilted galactic plane normal
            float planeDist = std::abs(0.32f * dx + 0.88f * dy - 0.35f * dz);
            float band = std::exp(-planeDist * planeDist * 18.0f);
            float core = std::exp(-((dx - 0.5f) * (dx - 0.5f) + dy * dy + (dz - 0.4f) * (dz - 0.4f)) * 4.5f);

            float r = 0.008f + 0.14f * band + 0.65f * core;
            float g = 0.011f + 0.11f * band + 0.42f * core;
            float b = 0.022f + 0.19f * band + 0.30f * core;

            // Subtle dust filament modulation
            float dust = 0.65f + 0.35f * std::sin(phi * 7.0f + dy * 9.0f) * std::cos(phi * 3.0f - dx * 5.0f);
            r *= dust;
            g *= dust;
            b *= dust;

            // High-dynamic-range stars
            float h0 = hash21(x, y);
            if (h0 > 0.9965f) {
                float s = (h0 - 0.9965f) / 0.0035f;
                float intensity = 2.0f + 22.0f * s * s * s;
                float temp = hash21(x + 17, y + 53);
                r += intensity * (0.75f + 0.50f * temp);
                g += intensity * (0.85f + 0.15f * temp);
                b += intensity * (1.15f - 0.45f * temp);
            }

            size_t idx = (static_cast<size_t>(y) * width_ + x) * 4;
            pixels[idx + 0] = r;
            pixels[idx + 1] = g;
            pixels[idx + 2] = b;
            pixels[idx + 3] = 1.0f;
        }
    }

    glCreateTextures(GL_TEXTURE_2D, 1, &handle_);
    glTextureStorage2D(handle_, 1, GL_RGBA32F, width_, height_);
    glTextureSubImage2D(handle_, 0, 0, 0, width_, height_, GL_RGBA, GL_FLOAT, pixels.data());
    glTextureParameteri(handle_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(handle_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

void Texture2D::createProceduralUniverseBSkybox(int width, int height) {
    destroy();
    width_ = width;
    height_ = height;
    loadedPath_ = "<builtin Universe B HDR skybox>";

    std::vector<float> pixels(static_cast<size_t>(width_) * height_ * 4, 0.0f);

    auto hash21 = [](int x, int y) -> float {
        std::uint32_t n = static_cast<std::uint32_t>(x) * 918273645u +
                          static_cast<std::uint32_t>(y) * 19349663u;
        n = (n ^ (n >> 13)) * 1274126177u;
        return static_cast<float>(n & 0x00FFFFFFu) / 16777216.0f;
    };

    const float pi = 3.14159265358979f;
    for (int y = 0; y < height_; ++y) {
        float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height_);
        float theta = v * pi;
        float sinTheta = std::sin(theta);
        float cosTheta = std::cos(theta);

        for (int x = 0; x < width_; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width_);
            float phi = u * 2.0f * pi;

            float dx = sinTheta * std::cos(phi);
            float dy = cosTheta;
            float dz = sinTheta * std::sin(phi);

            // Distinct cool teal/emerald nebula band tilted differently from Universe A
            float planeDist = std::abs(-0.45f * dx + 0.65f * dy + 0.61f * dz);
            float band = std::exp(-planeDist * planeDist * 14.0f);
            float core = std::exp(-((dx + 0.6f) * (dx + 0.6f) + (dy - 0.2f) * (dy - 0.2f) + dz * dz) * 4.0f);

            float r = 0.005f + 0.05f * band + 0.16f * core;
            float g = 0.018f + 0.22f * band + 0.68f * core;
            float b = 0.025f + 0.28f * band + 0.85f * core;

            float dust = 0.70f + 0.30f * std::sin(phi * 5.0f - dy * 8.0f) * std::cos(phi * 4.0f + dz * 6.0f);
            r *= dust;
            g *= dust;
            b *= dust;

            float h0 = hash21(x, y);
            if (h0 > 0.9960f) {
                float s = (h0 - 0.9960f) / 0.0040f;
                float intensity = 2.0f + 24.0f * s * s * s;
                float temp = hash21(x + 31, y + 71);
                r += intensity * (0.65f + 0.60f * temp);
                g += intensity * (0.95f + 0.15f * temp);
                b += intensity * (1.25f - 0.45f * temp);
            }

            size_t idx = (static_cast<size_t>(y) * width_ + x) * 4;
            pixels[idx + 0] = r;
            pixels[idx + 1] = g;
            pixels[idx + 2] = b;
            pixels[idx + 3] = 1.0f;
        }
    }

    glCreateTextures(GL_TEXTURE_2D, 1, &handle_);
    glTextureStorage2D(handle_, 1, GL_RGBA32F, width_, height_);
    glTextureSubImage2D(handle_, 0, 0, 0, width_, height_, GL_RGBA, GL_FLOAT, pixels.data());
    glTextureParameteri(handle_, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(handle_, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

bool Texture2D::readBackRgba32f(std::vector<float>& outPixels) const {
    if (handle_ == 0 || width_ <= 0 || height_ <= 0) return false;
    outPixels.resize(static_cast<size_t>(width_) * height_ * 4);
    glGetTextureImage(handle_, 0, GL_RGBA, GL_FLOAT,
                      static_cast<GLsizei>(outPixels.size() * sizeof(float)),
                      outPixels.data());
    return true;
}

void Texture2D::destroy() {
    if (handle_ != 0) {
        glDeleteTextures(1, &handle_);
        handle_ = 0;
    }
    width_ = 0;
    height_ = 0;
}

void Texture3D::createR16f(int w, int h, int d, const float* data, GLenum filter, GLenum wrap) {
    destroy();
    width_ = std::max(1, w);
    height_ = std::max(1, h);
    depth_ = std::max(1, d);

    glCreateTextures(GL_TEXTURE_3D, 1, &handle_);
    glTextureStorage3D(handle_, 1, GL_R16F, width_, height_, depth_);
    if (data) {
        glTextureSubImage3D(handle_, 0, 0, 0, 0, width_, height_, depth_, GL_RED, GL_FLOAT, data);
    }
    glTextureParameteri(handle_, GL_TEXTURE_MIN_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_MAG_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_S, static_cast<GLint>(wrap));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_T, static_cast<GLint>(wrap));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_R, static_cast<GLint>(wrap));
}

void Texture3D::createR8(int w, int h, int d, const std::uint8_t* data, GLenum filter, GLenum wrap) {
    destroy();
    width_ = std::max(1, w);
    height_ = std::max(1, h);
    depth_ = std::max(1, d);

    glCreateTextures(GL_TEXTURE_3D, 1, &handle_);
    glTextureStorage3D(handle_, 1, GL_R8, width_, height_, depth_);
    if (data) {
        updateR8(data);
    }
    glTextureParameteri(handle_, GL_TEXTURE_MIN_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_MAG_FILTER, static_cast<GLint>(filter));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_S, static_cast<GLint>(wrap));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_T, static_cast<GLint>(wrap));
    glTextureParameteri(handle_, GL_TEXTURE_WRAP_R, static_cast<GLint>(wrap));
}

void Texture3D::updateR8(const std::uint8_t* data) const {
    if (handle_ == 0 || !data) return;
    GLint prevAlign = 4;
    glGetIntegerv(GL_UNPACK_ALIGNMENT, &prevAlign);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTextureSubImage3D(handle_, 0, 0, 0, 0, width_, height_, depth_, GL_RED, GL_UNSIGNED_BYTE, data);
    glPixelStorei(GL_UNPACK_ALIGNMENT, prevAlign);
}

void Texture3D::destroy() {
    if (handle_ != 0) {
        glDeleteTextures(1, &handle_);
        handle_ = 0;
    }
    width_ = 0;
    height_ = 0;
    depth_ = 0;
}

void StatsBuffer::create(GLuint bindingPoint) {
    destroy();
    binding_ = bindingPoint;
    glCreateBuffers(1, &handle_);
    RayStatsGPU initStats{};
    glNamedBufferStorage(handle_, sizeof(RayStatsGPU), &initStats, GL_DYNAMIC_STORAGE_BIT);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding_, handle_);
}

void StatsBuffer::reset() const {
    if (handle_ == 0) return;
    RayStatsGPU zero{};
    glNamedBufferSubData(handle_, 0, sizeof(RayStatsGPU), &zero);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding_, handle_);
}

RayStatsGPU StatsBuffer::readBack() const {
    RayStatsGPU stats{};
    if (handle_ != 0) {
        glGetNamedBufferSubData(handle_, 0, sizeof(RayStatsGPU), &stats);
    }
    return stats;
}

void StatsBuffer::destroy() {
    if (handle_ != 0) {
        glDeleteBuffers(1, &handle_);
        handle_ = 0;
    }
}

} // namespace rs
