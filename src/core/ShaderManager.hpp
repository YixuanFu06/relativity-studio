#pragma once

#include <glad/gl.h>

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace rs {

/// Manages GLSL compute and graphics shader compilation, #include expansion, and hot-reload.
class ShaderManager {
public:
    explicit ShaderManager(std::filesystem::path shaderDir);
    ~ShaderManager();

    ShaderManager(const ShaderManager&) = delete;
    ShaderManager& operator=(const ShaderManager&) = delete;

    bool loadComputeProgram(const std::string& name, const std::string& compFilename);
    bool loadGraphicsProgram(const std::string& name,
                             const std::string& vertFilename,
                             const std::string& fragFilename);

    bool reloadAll();

    GLuint getProgram(const std::string& name) const;
    const std::string& lastStatus() const { return lastStatus_; }
    bool lastSucceeded() const { return lastSucceeded_; }
    const std::filesystem::path& shaderDir() const { return shaderDir_; }

private:
    struct ProgramEntry {
        bool isCompute = false;
        std::string compFile;
        std::string vertFile;
        std::string fragFile;
        GLuint handle = 0;
    };

    bool preprocessFile(const std::filesystem::path& filePath,
                        int depth,
                        std::string& outSource,
                        std::string& outError) const;
    bool compileShader(GLenum type,
                       const std::string& source,
                       const std::string& label,
                       GLuint& outShader,
                       std::string& outError) const;
    bool buildCompute(const std::string& compFile, GLuint& outProgram, std::string& outError) const;
    bool buildGraphics(const std::string& vertFile,
                       const std::string& fragFile,
                       GLuint& outProgram,
                       std::string& outError) const;

    std::filesystem::path shaderDir_;
    std::unordered_map<std::string, ProgramEntry> programs_;
    std::string lastStatus_ = "Shaders not loaded yet.";
    bool lastSucceeded_ = false;
};

} // namespace rs
