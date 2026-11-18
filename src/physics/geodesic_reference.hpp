#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define RS_HD __host__ __device__
#else
#define RS_HD
#endif

namespace rs::physics {

template <typename T>
struct Vec3 {
    T x{}, y{}, z{};

    RS_HD Vec3() = default;
    RS_HD constexpr Vec3(T x_, T y_, T z_) : x(x_), y(y_), z(z_) {}

    RS_HD Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    RS_HD Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    RS_HD Vec3 operator-() const { return {-x, -y, -z}; }
    RS_HD Vec3 operator*(T s) const { return {x * s, y * s, z * s}; }
    RS_HD Vec3 operator/(T s) const { return {x / s, y / s, z / s}; }
};

template <typename T>
RS_HD inline T dot(const Vec3<T>& a, const Vec3<T>& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename T>
RS_HD inline Vec3<T> cross(const Vec3<T>& a, const Vec3<T>& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

template <typename T>
RS_HD inline T length(const Vec3<T>& v) {
    return std::sqrt(dot(v, v));
}

template <typename T>
RS_HD inline Vec3<T> normalize(const Vec3<T>& v) {
    T len = length(v);
    return (len > T(0)) ? (v / len) : Vec3<T>{T(0), T(0), T(0)};
}

template <typename T>
struct RayState {
    Vec3<T> pos{};
    Vec3<T> dir{};
};

template <typename T>
RS_HD inline RayState<T> initPrimaryRay(const Vec3<T>& camPos,
                                        const Vec3<T>& forward,
                                        const Vec3<T>& right,
                                        const Vec3<T>& up,
                                        T ndcX,
                                        T ndcY,
                                        T tanHalfFov,
                                        T aspect) {
    Vec3<T> dir = normalize(forward + right * (ndcX * aspect * tanHalfFov) + up * (ndcY * tanHalfFov));
    return {camPos, dir};
}

// ============================================================================
// Schwarzschild Metric Geodesic Reference (3D singularity-free formulation)
// ODE: dx/dl = v,  dv/dl = -3 * M * |x x v|^2 / r^5 * x
// ============================================================================

template <typename T>
struct SchwarzschildState {
    Vec3<T> pos{};
    Vec3<T> vel{};

    RS_HD SchwarzschildState operator+(const SchwarzschildState& o) const {
        return {pos + o.pos, vel + o.vel};
    }
    RS_HD SchwarzschildState operator*(T s) const {
        return {pos * s, vel * s};
    }
};

template <typename T>
RS_HD inline SchwarzschildState<T> initSchwarzschildState(const Vec3<T>& camPos,
                                                          const Vec3<T>& localSkyDir,
                                                          T M) {
    T r0 = length(camPos);
    Vec3<T> er = camPos / r0;
    T nParallel = dot(localSkyDir, er);
    Vec3<T> vParallel = er * nParallel;
    Vec3<T> vPerp = localSkyDir - vParallel;
    T factor = (r0 > T(2) * M) ? std::sqrt(T(1) - T(2) * M / r0) : T(0);
    return {camPos, vParallel * factor + vPerp};
}

template <typename T>
RS_HD inline T schwarzschildEnergySq(const SchwarzschildState<T>& s, T M) {
    T r = length(s.pos);
    Vec3<T> h = cross(s.pos, s.vel);
    T h2 = dot(h, h);
    return dot(s.vel, s.vel) - (T(2) * M * h2) / (r * r * r);
}

template <typename T>
RS_HD inline SchwarzschildState<T> schwarzschildRhs(const SchwarzschildState<T>& s, T M) {
    T r2 = dot(s.pos, s.pos);
    T r = std::sqrt(r2);
    Vec3<T> h = cross(s.pos, s.vel);
    T h2 = dot(h, h);
    T coeff = -T(3) * M * h2 / (r2 * r2 * r);
    return {s.vel, s.pos * coeff};
}

template <typename T>
RS_HD inline SchwarzschildState<T> stepSchwarzschildRK4(const SchwarzschildState<T>& s, T M, T h) {
    auto k1 = schwarzschildRhs(s, M);
    auto k2 = schwarzschildRhs(s + k1 * (h * T(0.5)), M);
    auto k3 = schwarzschildRhs(s + k2 * (h * T(0.5)), M);
    auto k4 = schwarzschildRhs(s + k3 * h, M);
    return s + (k1 + k2 * T(2) + k3 * T(2) + k4) * (h / T(6));
}

template <typename T>
RS_HD inline void stepSchwarzschildCashKarp(const SchwarzschildState<T>& s,
                                            T M,
                                            T h,
                                            SchwarzschildState<T>& out5,
                                            T& outRelErr) {
    // Cash-Karp embedded 4(5) coefficients
    auto k1 = schwarzschildRhs(s, M);
    auto k2 = schwarzschildRhs(s + k1 * (h * T(0.2)), M);
    auto k3 = schwarzschildRhs(s + k1 * (h * T(3.0 / 40.0)) + k2 * (h * T(9.0 / 40.0)), M);
    auto k4 = schwarzschildRhs(s + k1 * (h * T(0.3)) + k2 * (h * T(-0.9)) + k3 * (h * T(1.2)), M);
    auto k5 = schwarzschildRhs(
        s + k1 * (h * T(-11.0 / 54.0)) + k2 * (h * T(2.5)) + k3 * (h * T(-70.0 / 27.0)) + k4 * (h * T(35.0 / 27.0)),
        M);
    auto k6 = schwarzschildRhs(
        s + k1 * (h * T(1631.0 / 55296.0)) + k2 * (h * T(175.0 / 512.0)) + k3 * (h * T(575.0 / 13824.0))
          + k4 * (h * T(44275.0 / 110592.0)) + k5 * (h * T(253.0 / 4096.0)),
        M);

    out5 = s + (k1 * T(37.0 / 378.0) + k3 * T(250.0 / 621.0) + k4 * T(125.0 / 594.0) + k6 * T(512.0 / 1771.0)) * h;
    auto y4 = s + (k1 * T(2825.0 / 27648.0) + k3 * T(18575.0 / 48384.0) + k4 * T(13525.0 / 55296.0)
                 + k5 * T(277.0 / 14336.0) + k6 * T(0.25)) * h;

    Vec3<T> dp = out5.pos - y4.pos;
    Vec3<T> dv = out5.vel - y4.vel;
    T posScale = std::max(T(1), length(out5.pos));
    T velScale = std::max(T(1), length(out5.vel));
    outRelErr = std::max(length(dp) / posScale, length(dv) / velScale);
}

enum class GeodesicOutcome : int {
    EscapedA = 0,
    Trapped = 1,
    EscapedB = 2,
    MaxSteps = 3
};

template <typename T>
struct GeodesicTraceResult {
    GeodesicOutcome outcome = GeodesicOutcome::MaxSteps;
    Vec3<T> finalDir{};
    std::uint32_t steps = 0;
    T maxConstraintDrift = T(0);
};

template <typename T>
inline GeodesicTraceResult<T> traceSchwarzschildCpu(const Vec3<T>& camPos,
                                                    const Vec3<T>& localSkyDir,
                                                    T M,
                                                    bool adaptive,
                                                    T stepOrTol,
                                                    T minStep,
                                                    T maxStep,
                                                    T escapeRadius,
                                                    std::uint32_t maxSteps) {
    GeodesicTraceResult<T> res;
    T r0 = length(camPos);
    T rs = T(2) * M;
    if (r0 <= rs * T(1.0005)) {
        res.outcome = GeodesicOutcome::Trapped;
        return res;
    }

    SchwarzschildState<T> s = initSchwarzschildState(camPos, localSkyDir, M);
    T e0 = schwarzschildEnergySq(s, M);
    T h = adaptive ? std::clamp(T(0.15) * (r0 / std::max(T(1), M)), minStep, maxStep) : stepOrTol;

    for (std::uint32_t i = 0; i < maxSteps; ++i) {
        T r = length(s.pos);
        if (r <= rs * T(1.0005)) {
            res.outcome = GeodesicOutcome::Trapped;
            res.steps = i;
            return res;
        }
        if (r >= escapeRadius && dot(s.pos, s.vel) > T(0)) {
            res.outcome = GeodesicOutcome::EscapedA;
            res.finalDir = normalize(s.vel);
            res.steps = i;
            return res;
        }

        if (!adaptive) {
            T localH = std::min(h, std::max(minStep, T(0.12) * (r - rs)));
            s = stepSchwarzschildRK4(s, M, localH);
        } else {
            SchwarzschildState<T> nextS;
            T err = T(0);
            T tol = stepOrTol;
            for (int attempt = 0; attempt < 6; ++attempt) {
                stepSchwarzschildCashKarp(s, M, h, nextS, err);
                T ratio = err / std::max(tol, T(1e-12));
                if (ratio <= T(1) || h <= minStep) {
                    s = nextS;
                    T factor = (ratio > T(1e-12)) ? (T(0.9) * std::pow(ratio, T(-0.2))) : T(2.0);
                    h = std::clamp(h * std::clamp(factor, T(0.25), T(2.2)), minStep, maxStep);
                    break;
                }
                T shrink = std::max(T(0.2), T(0.9) * std::pow(ratio, T(-0.25)));
                h = std::max(minStep, h * shrink);
            }
        }

        T rAfter = length(s.pos);
        if (rAfter > rs * T(1.01)) {
            T drift = std::abs(schwarzschildEnergySq(s, M) - e0) / std::max(T(1e-8), e0);
            if (drift > res.maxConstraintDrift) {
                res.maxConstraintDrift = drift;
            }
        }
        res.steps = i + 1;
    }

    res.outcome = GeodesicOutcome::MaxSteps;
    res.finalDir = normalize(s.vel);
    return res;
}

// ============================================================================
// Morris-Thorne / Ellis Traversable Wormhole Reference
// Metric: ds^2 = -dt^2 + dl^2 + (b0^2 + l^2) dOmega^2
// State: (l, vl, phi) with conserved impact parameter b
// ============================================================================

template <typename T>
struct WormholeState {
    T l{};
    T vl{};
    T phi{};

    RS_HD WormholeState operator+(const WormholeState& o) const {
        return {l + o.l, vl + o.vl, phi + o.phi};
    }
    RS_HD WormholeState operator*(T s) const {
        return {l * s, vl * s, phi * s};
    }
};

template <typename T>
RS_HD inline T wormholeNullInvariant(const WormholeState<T>& s, T b, T b0) {
    T r2 = b0 * b0 + s.l * s.l;
    return s.vl * s.vl + (b * b) / r2 - T(1);
}

template <typename T>
RS_HD inline WormholeState<T> wormholeRhs(const WormholeState<T>& s, T b, T b0) {
    T r2 = b0 * b0 + s.l * s.l;
    T b2 = b * b;
    return {
        s.vl,
        (b2 * s.l) / (r2 * r2),
        b / r2
    };
}

template <typename T>
RS_HD inline WormholeState<T> stepWormholeRK4(const WormholeState<T>& s, T b, T b0, T h) {
    auto k1 = wormholeRhs(s, b, b0);
    auto k2 = wormholeRhs(s + k1 * (h * T(0.5)), b, b0);
    auto k3 = wormholeRhs(s + k2 * (h * T(0.5)), b, b0);
    auto k4 = wormholeRhs(s + k3 * h, b, b0);
    return s + (k1 + k2 * T(2) + k3 * T(2) + k4) * (h / T(6));
}

template <typename T>
RS_HD inline void stepWormholeCashKarp(const WormholeState<T>& s,
                                       T b,
                                       T b0,
                                       T h,
                                       WormholeState<T>& out5,
                                       T& outRelErr) {
    auto k1 = wormholeRhs(s, b, b0);
    auto k2 = wormholeRhs(s + k1 * (h * T(0.2)), b, b0);
    auto k3 = wormholeRhs(s + k1 * (h * T(3.0 / 40.0)) + k2 * (h * T(9.0 / 40.0)), b, b0);
    auto k4 = wormholeRhs(s + k1 * (h * T(0.3)) + k2 * (h * T(-0.9)) + k3 * (h * T(1.2)), b, b0);
    auto k5 = wormholeRhs(
        s + k1 * (h * T(-11.0 / 54.0)) + k2 * (h * T(2.5)) + k3 * (h * T(-70.0 / 27.0)) + k4 * (h * T(35.0 / 27.0)),
        b, b0);
    auto k6 = wormholeRhs(
        s + k1 * (h * T(1631.0 / 55296.0)) + k2 * (h * T(175.0 / 512.0)) + k3 * (h * T(575.0 / 13824.0))
          + k4 * (h * T(44275.0 / 110592.0)) + k5 * (h * T(253.0 / 4096.0)),
        b, b0);

    out5 = s + (k1 * T(37.0 / 378.0) + k3 * T(250.0 / 621.0) + k4 * T(125.0 / 594.0) + k6 * T(512.0 / 1771.0)) * h;
    auto y4 = s + (k1 * T(2825.0 / 27648.0) + k3 * T(18575.0 / 48384.0) + k4 * T(13525.0 / 55296.0)
                 + k5 * T(277.0 / 14336.0) + k6 * T(0.25)) * h;

    T dl = std::abs(out5.l - y4.l) / std::max(T(1), std::abs(out5.l));
    T dvl = std::abs(out5.vl - y4.vl);
    T dphi = std::abs(out5.phi - y4.phi);
    outRelErr = std::max(dl, std::max(dvl, dphi));
}

template <typename T>
inline GeodesicTraceResult<T> traceWormholeCpu(const Vec3<T>& camPos,
                                               const Vec3<T>& localSkyDir,
                                               T b0,
                                               bool adaptive,
                                               T stepOrTol,
                                               T minStep,
                                               T maxStep,
                                               T escapeRadius,
                                               std::uint32_t maxSteps) {
    GeodesicTraceResult<T> res;
    T l0 = length(camPos);
    Vec3<T> e1 = camPos / l0;
    T nr = dot(localSkyDir, e1);
    Vec3<T> nPerpVec = localSkyDir - e1 * nr;
    T nt = length(nPerpVec);
    Vec3<T> e2 = (nt > T(1e-12)) ? (nPerpVec / nt) : Vec3<T>{T(0), T(1), T(0)};

    T b = std::sqrt(b0 * b0 + l0 * l0) * nt;
    WormholeState<T> s{l0, nr, T(0)};
    T h = adaptive ? std::clamp(T(0.25), minStep, maxStep) : stepOrTol;

    for (std::uint32_t i = 0; i < maxSteps; ++i) {
        if (std::abs(s.l) >= escapeRadius && s.l * s.vl > T(0)) {
            T tailPhi = b / std::abs(s.l);
            T finalPhi = s.phi + tailPhi;
            Vec3<T> u = e1 * std::cos(finalPhi) + e2 * std::sin(finalPhi);
            res.outcome = (s.l >= T(0)) ? GeodesicOutcome::EscapedA : GeodesicOutcome::EscapedB;
            res.finalDir = (s.l >= T(0)) ? u : -u;
            res.steps = i;
            return res;
        }

        if (!adaptive) {
            s = stepWormholeRK4(s, b, b0, h);
        } else {
            WormholeState<T> nextS;
            T err = T(0);
            T tol = stepOrTol;
            for (int attempt = 0; attempt < 6; ++attempt) {
                stepWormholeCashKarp(s, b, b0, h, nextS, err);
                T ratio = err / std::max(tol, T(1e-12));
                if (ratio <= T(1) || h <= minStep) {
                    s = nextS;
                    T factor = (ratio > T(1e-12)) ? (T(0.9) * std::pow(ratio, T(-0.2))) : T(2.0);
                    h = std::clamp(h * std::clamp(factor, T(0.25), T(2.2)), minStep, maxStep);
                    break;
                }
                T shrink = std::max(T(0.2), T(0.9) * std::pow(ratio, T(-0.25)));
                h = std::max(minStep, h * shrink);
            }
        }

        T drift = std::abs(wormholeNullInvariant(s, b, b0));
        if (drift > res.maxConstraintDrift) {
            res.maxConstraintDrift = drift;
        }
        res.steps = i + 1;
    }

    Vec3<T> u = e1 * std::cos(s.phi) + e2 * std::sin(s.phi);
    res.outcome = (s.l >= T(0)) ? GeodesicOutcome::EscapedA : GeodesicOutcome::EscapedB;
    res.finalDir = (s.l >= T(0)) ? u : -u;
    return res;
}

} // namespace rs::physics
