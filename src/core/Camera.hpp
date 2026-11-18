#pragma once

#include <glm/glm.hpp>

namespace rs {

enum class CameraMode : int {
    FreeFlight = 0,
    Orbit = 1
};

struct CameraBasis {
    glm::vec3 position{0.0f, 0.0f, 15.0f};
    glm::vec3 forward{0.0f, 0.0f, -1.0f};
    glm::vec3 right{1.0f, 0.0f, 0.0f};
    glm::vec3 up{0.0f, 1.0f, 0.0f};
    float tanHalfFov = 0.57735027f; // tan(60 deg / 2)
    float aspect = 16.0f / 9.0f;
};

/// 6-DOF Free-Flight and Orbit camera with dirty tracking for accumulation reset.
class Camera {
public:
    Camera();

    void reset();
    void setMode(CameraMode mode);
    CameraMode mode() const { return mode_; }

    void setAspect(float aspect);
    void setFovDegrees(float fovDeg);
    float fovDegrees() const { return fovDeg_; }

    void setMoveSpeed(float speed) { moveSpeed_ = speed; }
    float moveSpeed() const { return moveSpeed_; }

    void setPosition(const glm::vec3& pos);
    void setOrbitTarget(const glm::vec3& target);
    const glm::vec3& orbitTarget() const { return orbitTarget_; }
    float orbitDistance() const { return orbitDistance_; }
    void setOrbitDistance(float dist);

    // Relativistic velocity beta = v / c (used starting Milestone 3)
    void setBeta(const glm::vec3& beta);
    const glm::vec3& beta() const { return beta_; }

    void processKeyboard(float dt, bool forward, bool backward,
                         bool left, bool right, bool up, bool down, bool boost);
    void processMouseDrag(float dx, float dy);
    void processScroll(float yOffset);

    CameraBasis basis() const;

    bool isDirty() const { return dirty_; }
    void markDirty() { dirty_ = true; }
    void clearDirty() { dirty_ = false; }

    float& yawDegMutable() { return yawDeg_; }
    float& pitchDegMutable() { return pitchDeg_; }
    float& fovDegMutable() { return fovDeg_; }
    float& moveSpeedMutable() { return moveSpeed_; }
    float& orbitDistanceMutable() { return orbitDistance_; }

private:
    void updateOrbitPosition();
    void updateBasisVectors();

    CameraMode mode_ = CameraMode::Orbit;

    glm::vec3 position_{0.0f, 1.5f, 18.0f};
    glm::vec3 orbitTarget_{0.0f, 0.0f, 0.0f};
    float orbitDistance_ = 18.0f;

    float yawDeg_ = -90.0f;
    float pitchDeg_ = -5.0f;
    float fovDeg_ = 60.0f;
    float aspect_ = 16.0f / 9.0f;
    float moveSpeed_ = 8.0f;
    float mouseSensitivity_ = 0.15f;

    glm::vec3 forward_{0.0f, 0.0f, -1.0f};
    glm::vec3 right_{1.0f, 0.0f, 0.0f};
    glm::vec3 up_{0.0f, 1.0f, 0.0f};
    glm::vec3 beta_{0.0f, 0.0f, 0.0f};

    bool dirty_ = true;
};

} // namespace rs
