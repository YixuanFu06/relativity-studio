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

// ============================================================================
// Relativistic Aberration & Observer Doppler Factor (Special Relativity)
// ============================================================================

template <typename T>
RS_HD inline void applyObserverAberration(const Vec3<T>& nObs,
                                          const Vec3<T>& beta,
                                          Vec3<T>& outNZamo,
                                          T& outGCam) {
    T beta2 = dot(beta, beta);
    if (beta2 < T(1e-14)) {
        outNZamo = nObs;
        outGCam = T(1);
        return;
    }
    T bMag = std::sqrt(beta2);
    if (bMag > T(0.9999)) {
        bMag = T(0.9999);
        beta2 = bMag * bMag;
    }
    Vec3<T> bHat = beta / std::sqrt(dot(beta, beta));
    T gamma = T(1) / std::sqrt(T(1) - beta2);
    T cObs = dot(bHat, nObs);
    Vec3<T> nPerp = nObs - bHat * cObs;
    T denom = std::max(T(1e-6), T(1) - bMag * cObs);

    // Transform backward-traced ray direction from moving observer frame to local static/ZAMO frame
    outNZamo = normalize(bHat * ((cObs - bMag) / denom) + nPerp / (gamma * denom));
    // Relative frequency ratio g_cam = nu_obs / nu_ZAMO = 1 / (gamma * (1 - beta * cos(theta_obs)))
    outGCam = T(1) / (gamma * denom);
}

// ============================================================================
// Kerr Metric Boyer-Lindquist Polynomial-Carter Geodesic Reference
// Spin axis: +Y. Right-handed oblate spheroidal <-> Cartesian map.
// ============================================================================

template <typename T>
struct KerrConstants {
    T M{};
    T a{};
    T E{};
    T Lz{};
    T Q{};
    T K{};
};

template <typename T>
struct KerrState {
    T r{};
    T vr{};
    Vec3<T> u{};  // Unit vector on S^2 (u.y == mu = cos(theta))
    Vec3<T> w{};  // du / dsigma (non-dragged angular velocity on S^2)
    T phiDrag{};  // Frame-dragging azimuthal rotation around +Y

    RS_HD KerrState operator+(const KerrState& o) const {
        return {r + o.r, vr + o.vr, u + o.u, w + o.w, phiDrag + o.phiDrag};
    }
    RS_HD KerrState operator*(T s) const {
        return {r * s, vr * s, u * s, w * s, phiDrag * s};
    }
};

template <typename T>
RS_HD inline Vec3<T> rotateAroundY(const Vec3<T>& v, T phiDrag) {
    T c = std::cos(phiDrag);
    T s = std::sin(phiDrag);
    return {v.x * c + v.z * s, v.y, -v.x * s + v.z * c};
}

template <typename T>
RS_HD inline Vec3<T> kerrStateToCartesian(T r, const Vec3<T>& u, T phiDrag, T a) {
    Vec3<T> ur = rotateAroundY(u, phiDrag);
    T rho = std::sqrt(r * r + a * a);
    return {rho * ur.x, r * ur.y, rho * ur.z};
}

template <typename T>
RS_HD inline Vec3<T> kerrCartesianDir(const KerrState<T>& s, const KerrState<T>& d, T a) {
    T rho = std::sqrt(s.r * s.r + a * a);
    T dRho = (s.r / rho) * d.r;
    Vec3<T> ur = rotateAroundY(s.u, s.phiDrag);
    Vec3<T> wr = rotateAroundY(d.u, s.phiDrag);
    Vec3<T> duTrue{wr.x + d.phiDrag * ur.z, wr.y, wr.z - d.phiDrag * ur.x};

    return normalize(Vec3<T>{
        dRho * ur.x + rho * duTrue.x,
        d.r * ur.y + s.r * duTrue.y,
        dRho * ur.z + rho * duTrue.z
    });
}

template <typename T>
RS_HD inline void cartesianToKerr(const Vec3<T>& pos, T a, T& outR, T& outMu, T& outPhi) {
    T r2Euclid = dot(pos, pos);
    T a2 = a * a;
    T s = r2Euclid - a2;
    T disc = std::sqrt(std::max(s * s + T(4) * a2 * pos.y * pos.y, T(0)));
    outR = std::sqrt(std::max((s + disc) * T(0.5), T(1e-12)));
    outMu = std::clamp(pos.y / outR, T(-1), T(1));
    outPhi = std::atan2(-pos.z, pos.x);
}

template <typename T>
RS_HD inline void initKerrRay(const Vec3<T>& camPos,
                              const Vec3<T>& localZamoDir,
                              T M,
                              T a,
                              KerrState<T>& outState,
                              KerrConstants<T>& outConst) {
    T r0{}, mu0{}, phi0{};
    cartesianToKerr(camPos, a, r0, mu0, phi0);
    T sinTheta = std::sqrt(std::max(T(1) - mu0 * mu0, T(0)));
    T cosPhi = std::cos(phi0);
    T sinPhi = std::sin(phi0);

    Vec3<T> er{sinTheta * cosPhi, mu0, -sinTheta * sinPhi};
    Vec3<T> etheta{mu0 * cosPhi, -sinTheta, -mu0 * sinPhi};
    Vec3<T> ephi{-sinPhi, T(0), -cosPhi};

    T nr = dot(localZamoDir, er);
    T ntheta = dot(localZamoDir, etheta);
    T nphi = dot(localZamoDir, ephi);

    T r2 = r0 * r0;
    T a2 = a * a;
    T sin2 = std::max(T(1) - mu0 * mu0, T(0));
    T Sigma = r2 + a2 * mu0 * mu0;
    T Delta = std::max(r2 - T(2) * M * r0 + a2, T(1e-8));
    T r2a2 = r2 + a2;
    T A = r2a2 * r2a2 - a2 * Delta * sin2;

    T alpha = std::sqrt((Sigma * Delta) / A);
    T omega = (T(2) * M * a * r0) / A;
    T ePsi = std::sqrt(A / Sigma) * sinTheta;

    T Lz = -ePsi * nphi;
    T E = alpha + omega * Lz;
    T vr0 = std::sqrt(Sigma * Delta) * nr;
    T pTheta0 = -std::sqrt(Sigma) * ntheta;

    // Singularity-free Q without dividing by sin^2(theta)
    T Q = pTheta0 * pTheta0 + mu0 * mu0 * ((A / Sigma) * nphi * nphi - a2 * E * E);
    T K = Q + (Lz - a * E) * (Lz - a * E);

    Vec3<T> w0 = etheta * (std::sqrt(Sigma) * ntheta) + ephi * (std::sqrt(A / Sigma) * nphi);

    outState = {r0, vr0, er, w0, T(0)};
    outConst = {M, a, E, Lz, Q, K};
}

template <typename T>
RS_HD inline KerrState<T> kerrRhs(const KerrState<T>& s, const KerrConstants<T>& c) {
    T r2 = s.r * s.r;
    T a2 = c.a * c.a;
    T uy = s.u.y;
    T Sigma = std::max(r2 + a2 * uy * uy, T(1e-8));
    T Delta = r2 - T(2) * c.M * s.r + a2;
    T deltaSafe = (Delta >= T(0)) ? std::max(Delta, T(1e-7)) : std::min(Delta, T(-1e-7));
    T P = (r2 + a2) * c.E - c.a * c.Lz;

    T dvr = (T(2) * s.r * c.E * P - (s.r - c.M) * c.K) / Sigma;

    T w2 = dot(s.w, s.w);
    T ae2 = a2 * c.E * c.E;
    T coeff = -(w2 + ae2 * uy * uy);
    Vec3<T> dw{
        (coeff * s.u.x) / Sigma,
        (coeff * uy + ae2 * uy) / Sigma,
        (coeff * s.u.z) / Sigma
    };

    // Cancellation-free frame-dragging rate: -(a*P/Delta - a*E) / Sigma == -(2*M*a*r*E - a^2*Lz) / (Delta*Sigma)
    T dPhiDrag = -(T(2) * c.M * c.a * s.r * c.E - a2 * c.Lz) / (deltaSafe * Sigma);
    return {s.vr / Sigma, dvr, s.w / Sigma, dw, dPhiDrag};
}

template <typename T>
RS_HD inline T kerrMaxNullResidual(const KerrState<T>& s, const KerrConstants<T>& c) {
    T r2 = s.r * s.r;
    T a2 = c.a * c.a;
    T Delta = r2 - T(2) * c.M * s.r + a2;
    T P = (r2 + a2) * c.E - c.a * c.Lz;
    T rTarget = P * P - Delta * c.K;
    T rRes = std::abs(s.vr * s.vr - rTarget) / std::max(P * P, T(1));

    T wTarget = c.Q + c.Lz * c.Lz + a2 * c.E * c.E * s.u.y * s.u.y;
    T thetaRes = std::abs(dot(s.w, s.w) - wTarget) / std::max(std::abs(c.Q) + c.Lz * c.Lz, T(1));
    return std::max(rRes, thetaRes);
}

template <typename T>
RS_HD inline void reprojectKerrSphere(KerrState<T>& s) {
    s.u = normalize(s.u);
    s.w = s.w - s.u * dot(s.u, s.w);
}

template <typename T>
RS_HD inline KerrState<T> stepKerrRK4(const KerrState<T>& s, const KerrConstants<T>& c, T h) {
    auto k1 = kerrRhs(s, c);
    auto k2 = kerrRhs(s + k1 * (h * T(0.5)), c);
    auto k3 = kerrRhs(s + k2 * (h * T(0.5)), c);
    auto k4 = kerrRhs(s + k3 * h, c);
    auto out = s + (k1 + k2 * T(2) + k3 * T(2) + k4) * (h / T(6));
    reprojectKerrSphere(out);
    return out;
}

template <typename T>
RS_HD inline void stepKerrCashKarp(const KerrState<T>& s,
                                   const KerrConstants<T>& c,
                                   T h,
                                   KerrState<T>& out5,
                                   T& outRelErr) {
    auto k1 = kerrRhs(s, c);
    auto k2 = kerrRhs(s + k1 * (h * T(0.2)), c);
    auto k3 = kerrRhs(s + k1 * (h * T(3.0 / 40.0)) + k2 * (h * T(9.0 / 40.0)), c);
    auto k4 = kerrRhs(s + k1 * (h * T(0.3)) + k2 * (h * T(-0.9)) + k3 * (h * T(1.2)), c);
    auto k5 = kerrRhs(
        s + k1 * (h * T(-11.0 / 54.0)) + k2 * (h * T(2.5)) + k3 * (h * T(-70.0 / 27.0)) + k4 * (h * T(35.0 / 27.0)),
        c);
    auto k6 = kerrRhs(
        s + k1 * (h * T(1631.0 / 55296.0)) + k2 * (h * T(175.0 / 512.0)) + k3 * (h * T(575.0 / 13824.0))
          + k4 * (h * T(44275.0 / 110592.0)) + k5 * (h * T(253.0 / 4096.0)),
        c);

    out5 = s + (k1 * T(37.0 / 378.0) + k3 * T(250.0 / 621.0) + k4 * T(125.0 / 594.0) + k6 * T(512.0 / 1771.0)) * h;
    auto y4 = s + (k1 * T(2825.0 / 27648.0) + k3 * T(18575.0 / 48384.0) + k4 * T(13525.0 / 55296.0)
                 + k5 * T(277.0 / 14336.0) + k6 * T(0.25)) * h;

    T dr = std::abs(out5.r - y4.r) / std::max(T(1), std::abs(out5.r));
    T dvr = std::abs(out5.vr - y4.vr) / std::max(T(1), std::abs(out5.vr));
    T du = length(out5.u - y4.u);
    T dw = length(out5.w - y4.w) / std::max(T(1), length(out5.w));
    T dphi = std::abs(out5.phiDrag - y4.phiDrag);
    outRelErr = std::max({dr, dvr, du, dw, dphi});
    reprojectKerrSphere(out5);
}

template <typename T>
inline GeodesicTraceResult<T> traceKerrCpu(const Vec3<T>& camPos,
                                           const Vec3<T>& localZamoDir,
                                           T M,
                                           T a,
                                           bool adaptive,
                                           T stepOrTol,
                                           T minStep,
                                           T maxStep,
                                           T escapeRadius,
                                           std::uint32_t maxSteps) {
    GeodesicTraceResult<T> res;
    T aClamped = std::clamp(a, -T(0.998) * M, T(0.998) * M);
    T rPlus = M + std::sqrt(std::max(M * M - aClamped * aClamped, T(0)));
    T rTrap = rPlus * (T(1.0005) + T(0.004) * std::abs(aClamped) / M);

    KerrState<T> s{};
    KerrConstants<T> c{};
    initKerrRay(camPos, localZamoDir, M, aClamped, s, c);

    if (s.r <= rTrap) {
        res.outcome = GeodesicOutcome::Trapped;
        return res;
    }

    T h = adaptive ? std::clamp(T(0.10) * (s.r / std::max(T(1), M)), minStep, maxStep) : stepOrTol;

    for (std::uint32_t i = 0; i < maxSteps; ++i) {
        if (s.r <= rTrap) {
            res.outcome = GeodesicOutcome::Trapped;
            res.steps = i;
            return res;
        }
        if (s.r >= escapeRadius && s.vr > T(0)) {
            KerrState<T> d = kerrRhs(s, c);
            res.outcome = GeodesicOutcome::EscapedA;
            res.finalDir = kerrCartesianDir(s, d, aClamped);
            res.steps = i;
            return res;
        }

        if (!adaptive) {
            s = stepKerrRK4(s, c, h);
        } else {
            KerrState<T> nextS{};
            T err = T(0);
            T tol = stepOrTol;
            for (int attempt = 0; attempt < 8; ++attempt) {
                stepKerrCashKarp(s, c, h, nextS, err);
                T ratio = err / std::max(tol, T(1e-12));
                if (ratio <= T(1) || h <= minStep || attempt == 7) {
                    s = nextS;
                    T factor = (ratio > T(1e-12)) ? (T(0.9) * std::pow(ratio, T(-0.2))) : T(2.0);
                    h = std::clamp(h * std::clamp(factor, T(0.25), T(2.2)), minStep, maxStep);
                    break;
                }
                T shrink = std::max(T(0.2), T(0.9) * std::pow(ratio, T(-0.25)));
                h = std::max(minStep, h * shrink);
            }
        }

        if (s.r > rPlus * T(1.01)) {
            T drift = kerrMaxNullResidual(s, c);
            if (drift > res.maxConstraintDrift) {
                res.maxConstraintDrift = drift;
            }
        }
        res.steps = i + 1;
    }

    res.outcome = (s.r <= rPlus * T(1.25)) ? GeodesicOutcome::Trapped : GeodesicOutcome::MaxSteps;
    KerrState<T> d = kerrRhs(s, c);
    res.finalDir = kerrCartesianDir(s, d, aClamped);
    return res;
}

} // namespace rs::physics
