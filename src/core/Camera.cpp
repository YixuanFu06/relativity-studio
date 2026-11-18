#include "core/Camera.hpp"

#include <algorithm>
#include <cmath>
#include <glm/gtc/constants.hpp>

namespace rs {

Camera::Camera() {
    reset();
}

void Camera::reset() {
    mode_ = CameraMode::Orbit;
    orbitTarget_ = glm::vec3(0.0f, 0.0f, 0.0f);
    orbitDistance_ = 18.0f;
    yawDeg_ = -90.0f;
    pitchDeg_ = -8.0f;
    fovDeg_ = 60.0f;
    moveSpeed_ = 8.0f;
    beta_ = glm::vec3(0.0f);
    updateBasisVectors();
    updateOrbitPosition();
    dirty_ = true;
}

void Camera::setMode(CameraMode mode) {
    if (mode_ == mode) return;
    if (mode == CameraMode::Orbit) {
        orbitDistance_ = std::max(2.0f, glm::length(position_ - orbitTarget_));
        glm::vec3 dir = glm::normalize(orbitTarget_ - position_);
        pitchDeg_ = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
        yawDeg_ = glm::degrees(std::atan2(dir.z, dir.x));
        updateBasisVectors();
        updateOrbitPosition();
    }
    mode_ = mode;
    dirty_ = true;
}

void Camera::setAspect(float aspect) {
    if (aspect > 0.0f && std::abs(aspect_ - aspect) > 1e-6f) {
        aspect_ = aspect;
        dirty_ = true;
    }
}

void Camera::setFovDegrees(float fovDeg) {
    float clamped = std::clamp(fovDeg, 15.0f, 120.0f);
    if (std::abs(fovDeg_ - clamped) > 1e-4f) {
        fovDeg_ = clamped;
        dirty_ = true;
    }
}

void Camera::setPosition(const glm::vec3& pos) {
    position_ = pos;
    dirty_ = true;
}

void Camera::setOrbitTarget(const glm::vec3& target) {
    orbitTarget_ = target;
    if (mode_ == CameraMode::Orbit) {
        updateOrbitPosition();
    }
    dirty_ = true;
}

void Camera::setOrbitDistance(float dist) {
    orbitDistance_ = std::clamp(dist, 2.2f, 200.0f);
    if (mode_ == CameraMode::Orbit) {
        updateOrbitPosition();
    }
    dirty_ = true;
}

void Camera::setBeta(const glm::vec3& beta) {
    float mag = glm::length(beta);
    glm::vec3 clamped = (mag > 0.98f) ? (beta / mag) * 0.98f : beta;
    if (glm::length(clamped - beta_) > 1e-5f) {
        beta_ = clamped;
        dirty_ = true;
    }
}

void Camera::processKeyboard(float dt, bool forward, bool backward,
                             bool left, bool right, bool up, bool down, bool boost) {
    if (dt <= 0.0f) return;
    float speed = moveSpeed_ * (boost ? 3.0f : 1.0f) * dt;

    if (mode_ == CameraMode::FreeFlight) {
        glm::vec3 delta(0.0f);
        if (forward) delta += forward_;
        if (backward) delta -= forward_;
        if (right) delta += right_;
        if (left) delta -= right_;
        if (up) delta += glm::vec3(0.0f, 1.0f, 0.0f);
        if (down) delta -= glm::vec3(0.0f, 1.0f, 0.0f);

        if (glm::dot(delta, delta) > 1e-8f) {
            position_ += glm::normalize(delta) * speed;
            dirty_ = true;
        }
    } else {
        bool moved = false;
        if (forward) {
            orbitDistance_ = std::max(2.2f, orbitDistance_ - speed);
            moved = true;
        }
        if (backward) {
            orbitDistance_ = std::min(200.0f, orbitDistance_ + speed);
            moved = true;
        }
        if (left) {
            yawDeg_ -= 45.0f * dt * (boost ? 2.0f : 1.0f);
            moved = true;
        }
        if (right) {
            yawDeg_ += 45.0f * dt * (boost ? 2.0f : 1.0f);
            moved = true;
        }
        if (up) {
            pitchDeg_ = std::clamp(pitchDeg_ + 45.0f * dt, -89.0f, 89.0f);
            moved = true;
        }
        if (down) {
            pitchDeg_ = std::clamp(pitchDeg_ - 45.0f * dt, -89.0f, 89.0f);
            moved = true;
        }
        if (moved) {
            updateBasisVectors();
            updateOrbitPosition();
            dirty_ = true;
        }
    }
}

void Camera::processMouseDrag(float dx, float dy) {
    if (std::abs(dx) < 1e-6f && std::abs(dy) < 1e-6f) return;

    yawDeg_ += dx * mouseSensitivity_;
    pitchDeg_ = std::clamp(pitchDeg_ - dy * mouseSensitivity_, -89.0f, 89.0f);
    updateBasisVectors();
    if (mode_ == CameraMode::Orbit) {
        updateOrbitPosition();
    }
    dirty_ = true;
}

void Camera::processScroll(float yOffset) {
    if (std::abs(yOffset) < 1e-6f) return;
    if (mode_ == CameraMode::Orbit) {
        float scale = std::pow(0.9f, yOffset);
        orbitDistance_ = std::clamp(orbitDistance_ * scale, 2.2f, 200.0f);
        updateOrbitPosition();
        dirty_ = true;
    } else {
        setFovDegrees(fovDeg_ - yOffset * 2.0f);
    }
}

CameraBasis Camera::basis() const {
    CameraBasis b;
    b.position = position_;
    b.forward = forward_;
    b.right = right_;
    b.up = up_;
    b.tanHalfFov = std::tan(glm::radians(fovDeg_) * 0.5f);
    b.aspect = aspect_;
    return b;
}

void Camera::updateBasisVectors() {
    float yawRad = glm::radians(yawDeg_);
    float pitchRad = glm::radians(pitchDeg_);
    glm::vec3 fwd;
    fwd.x = std::cos(yawRad) * std::cos(pitchRad);
    fwd.y = std::sin(pitchRad);
    fwd.z = std::sin(yawRad) * std::cos(pitchRad);
    forward_ = glm::normalize(fwd);

    const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
    right_ = glm::normalize(glm::cross(forward_, worldUp));
    up_ = glm::normalize(glm::cross(right_, forward_));
}

void Camera::updateOrbitPosition() {
    position_ = orbitTarget_ - forward_ * orbitDistance_;
}

} // namespace rs
