#include "core/ShaderManager.hpp"

#include <fstream>
#include <sstream>
#include <utility>

namespace rs {

namespace {

bool readTextFile(const std::filesystem::path& path, std::string& outText) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return false;
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    outText = oss.str();
    return true;
}

} // namespace

ShaderManager::ShaderManager(std::filesystem::path shaderDir)
    : shaderDir_(std::move(shaderDir)) {}

ShaderManager::~ShaderManager() {
    for (auto& [_, entry] : programs_) {
        if (entry.handle != 0) {
            glDeleteProgram(entry.handle);
        }
    }
}

bool ShaderManager::preprocessFile(const std::filesystem::path& filePath,
                                   int depth,
                                   std::string& outSource,
                                   std::string& outError) const {
    if (depth > 16) {
        outError = "Shader #include depth exceeded 16 at: " + filePath.string();
        return false;
    }

    std::string raw;
    if (!readTextFile(filePath, raw)) {
        outError = "Failed to open shader file: " + filePath.string();
        return false;
    }

    std::istringstream iss(raw);
    std::ostringstream oss;
    std::string line;
    int lineNum = 0;

    while (std::getline(iss, line)) {
        ++lineNum;
        // Strip trailing CR if present
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        // Trim leading whitespace to check for #include
        size_t firstNonWs = line.find_first_not_of(" \t");
        if (firstNonWs != std::string::npos &&
            line.compare(firstNonWs, 8, "#include") == 0) {
            size_t q1 = line.find('"', firstNonWs + 8);
            size_t q2 = (q1 != std::string::npos) ? line.find('"', q1 + 1) : std::string::npos;
            if (q1 == std::string::npos || q2 == std::string::npos) {
                outError = "Malformed #include in " + filePath.string() + ":" + std::to_string(lineNum);
                return false;
            }
            std::string incName = line.substr(q1 + 1, q2 - q1 - 1);
            std::filesystem::path incPath = filePath.parent_path() / incName;
            if (!std::filesystem::exists(incPath)) {
                incPath = shaderDir_ / incName;
            }

            std::string incSource;
            if (!preprocessFile(incPath, depth + 1, incSource, outError)) {
                return false;
            }
            oss << "// --- begin include: " << incName << " ---\n"
                << incSource
                << "\n// --- end include: " << incName << " ---\n";
        } else {
            oss << line << '\n';
        }
    }

    outSource = oss.str();
    return true;
}

bool ShaderManager::compileShader(GLenum type,
                                  const std::string& source,
                                  const std::string& label,
                                  GLuint& outShader,
                                  std::string& outError) const {
    GLuint shader = glCreateShader(type);
    const char* srcPtr = source.c_str();
    glShaderSource(shader, 1, &srcPtr, nullptr);
    glCompileShader(shader);

    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (ok == GL_FALSE) {
        GLint logLen = 0;
        glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &logLen);
        std::string log(static_cast<size_t>(std::max(1, logLen)), '\0');
        glGetShaderInfoLog(shader, logLen, nullptr, log.data());
        glDeleteShader(shader);
        outError = "Compile error in " + label + ":\n" + log;
        return false;
    }

    outShader = shader;
    return true;
}

bool ShaderManager::buildCompute(const std::string& compFile,
                                 GLuint& outProgram,
                                 std::string& outError) const {
    std::string src;
    if (!preprocessFile(shaderDir_ / compFile, 0, src, outError)) {
        return false;
    }

    GLuint comp = 0;
    if (!compileShader(GL_COMPUTE_SHADER, src, compFile, comp, outError)) {
        return false;
    }

    GLuint prog = glCreateProgram();
    glAttachShader(prog, comp);
    glLinkProgram(prog);
    glDeleteShader(comp);

    GLint linked = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (linked == GL_FALSE) {
        GLint logLen = 0;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &logLen);
        std::string log(static_cast<size_t>(std::max(1, logLen)), '\0');
        glGetProgramInfoLog(prog, logLen, nullptr, log.data());
        glDeleteProgram(prog);
        outError = "Link error in " + compFile + ":\n" + log;
        return false;
    }

    outProgram = prog;
    return true;
}

bool ShaderManager::buildGraphics(const std::string& vertFile,
                                  const std::string& fragFile,
                                  GLuint& outProgram,
                                  std::string& outError) const {
    std::string vSrc;
    std::string fSrc;
    if (!preprocessFile(shaderDir_ / vertFile, 0, vSrc, outError)) return false;
    if (!preprocessFile(shaderDir_ / fragFile, 0, fSrc, outError)) return false;

    GLuint vert = 0;
    GLuint frag = 0;
    if (!compileShader(GL_VERTEX_SHADER, vSrc, vertFile, vert, outError)) return false;
    if (!compileShader(GL_FRAGMENT_SHADER, fSrc, fragFile, frag, outError)) {
        glDeleteShader(vert);
        return false;
    }

    GLuint prog = glCreateProgram();
    glAttachShader(prog, vert);
    glAttachShader(prog, frag);
    glLinkProgram(prog);
    glDeleteShader(vert);
    glDeleteShader(frag);

    GLint linked = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    if (linked == GL_FALSE) {
        GLint logLen = 0;
        glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &logLen);
        std::string log(static_cast<size_t>(std::max(1, logLen)), '\0');
        glGetProgramInfoLog(prog, logLen, nullptr, log.data());
        glDeleteProgram(prog);
        outError = "Link error in " + vertFile + " + " + fragFile + ":\n" + log;
        return false;
    }

    outProgram = prog;
    return true;
}

bool ShaderManager::loadComputeProgram(const std::string& name, const std::string& compFilename) {
    GLuint prog = 0;
    std::string err;
    if (!buildCompute(compFilename, prog, err)) {
        lastStatus_ = err;
        lastSucceeded_ = false;
        return false;
    }

    auto& entry = programs_[name];
    if (entry.handle != 0) {
        glDeleteProgram(entry.handle);
    }
    entry.isCompute = true;
    entry.compFile = compFilename;
    entry.handle = prog;
    lastStatus_ = "Loaded compute shader: " + compFilename;
    lastSucceeded_ = true;
    return true;
}

bool ShaderManager::loadGraphicsProgram(const std::string& name,
                                        const std::string& vertFilename,
                                        const std::string& fragFilename) {
    GLuint prog = 0;
    std::string err;
    if (!buildGraphics(vertFilename, fragFilename, prog, err)) {
        lastStatus_ = err;
        lastSucceeded_ = false;
        return false;
    }

    auto& entry = programs_[name];
    if (entry.handle != 0) {
        glDeleteProgram(entry.handle);
    }
    entry.isCompute = false;
    entry.vertFile = vertFilename;
    entry.fragFile = fragFilename;
    entry.handle = prog;
    lastStatus_ = "Loaded graphics shader: " + vertFilename + " + " + fragFilename;
    lastSucceeded_ = true;
    return true;
}

bool ShaderManager::reloadAll() {
    bool allOk = true;
    std::string combinedErrors;

    for (auto& [name, entry] : programs_) {
        GLuint newHandle = 0;
        std::string err;
        bool ok = entry.isCompute
            ? buildCompute(entry.compFile, newHandle, err)
            : buildGraphics(entry.vertFile, entry.fragFile, newHandle, err);

        if (ok) {
            if (entry.handle != 0) {
                glDeleteProgram(entry.handle);
            }
            entry.handle = newHandle;
        } else {
            allOk = false;
            combinedErrors += "[" + name + "] " + err + "\n";
        }
    }

    if (allOk) {
        lastStatus_ = "All shaders reloaded successfully.";
        lastSucceeded_ = true;
    } else {
        lastStatus_ = combinedErrors;
        lastSucceeded_ = false;
    }
    return allOk;
}

GLuint ShaderManager::getProgram(const std::string& name) const {
    auto it = programs_.find(name);
    return (it != programs_.end()) ? it->second.handle : 0;
}

} // namespace rs
