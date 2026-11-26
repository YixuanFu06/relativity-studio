cmake_minimum_required(VERSION 3.24)
project(RelativityStudio LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

# GLFW
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
if(UNIX AND NOT APPLE)
    find_program(_WAYLAND_SCANNER wayland-scanner)
    if(NOT _WAYLAND_SCANNER)
        message(STATUS "wayland-scanner not found; disabling GLFW_BUILD_WAYLAND (falling back to X11)")
        set(GLFW_BUILD_WAYLAND OFF CACHE BOOL "" FORCE)
    endif()
endif()
FetchContent_Declare(
    glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
    GIT_SHALLOW    TRUE
)

# GLM
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG        1.0.1
    GIT_SHALLOW    TRUE
)

# GLAD 2 (OpenGL 4.6 Core)
FetchContent_Declare(
    glad
    GIT_REPOSITORY https://github.com/Dav1dde/glad.git
    GIT_TAG        v2.0.8
    GIT_SHALLOW    TRUE
)

# Dear ImGui
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        v1.91.5
    GIT_SHALLOW    TRUE
)

# stb (header-only image load/write)
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG        master
    GIT_SHALLOW    TRUE
)

FetchContent_MakeAvailable(glfw glm glad imgui stb)

# Build GLAD 4.6 Core
add_subdirectory("${glad_SOURCE_DIR}/cmake" glad_cmake)
glad_add_library(glad STATIC REPRODUCIBLE API gl:core=4.6)

# Build ImGui static library
add_library(imgui STATIC
    "${imgui_SOURCE_DIR}/imgui.cpp"
    "${imgui_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp"
    "${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp"
)
target_include_directories(imgui PUBLIC
    "${imgui_SOURCE_DIR}"
    "${imgui_SOURCE_DIR}/backends"
)
target_link_libraries(imgui PUBLIC glfw glad)

# Header-only stb target
add_library(stb INTERFACE)
target_include_directories(stb INTERFACE "${stb_SOURCE_DIR}")

# Main executable
add_executable(relativity_studio
    src/main.cpp
    src/core/Camera.cpp
    src/core/ShaderManager.cpp
    src/core/GpuResources.cpp
    src/physics/SpectrumLUT.cpp
    src/physics/VolumeGenerator.cpp
    src/renderer/RenderPipeline.cpp
    src/renderer/SequenceExporter.cpp
    src/verification/VerificationSuite.cpp
    src/verification/VerifyM2.cpp
    src/verification/VerifyM3.cpp
    src/verification/VerifyM4.cpp
    src/verification/VerifyM5.cpp
)

target_include_directories(relativity_studio PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_link_libraries(relativity_studio PRIVATE
    glad
    glfw
    glm::glm
    imgui
    stb
)

if(MSVC)
    target_compile_options(relativity_studio PRIVATE /W4 /utf-8)
    target_compile_definitions(relativity_studio PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
    target_compile_options(relativity_studio PRIVATE -Wall -Wextra -Wpedantic)
endif()

target_compile_definitions(relativity_studio PRIVATE
    RS_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
)

# Copy shaders and assets alongside the binary for portable execution
add_custom_command(TARGET relativity_studio POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        "$<TARGET_FILE_DIR:relativity_studio>/shaders"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_CURRENT_SOURCE_DIR}/assets"
        "$<TARGET_FILE_DIR:relativity_studio>/assets"
)
