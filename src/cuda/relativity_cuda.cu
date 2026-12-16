#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace {

constexpr float PI = 3.14159265359f;

struct Vec3 {
    float x, y, z;
};

__device__ __forceinline__ Vec3 v3(float x, float y, float z) { return {x, y, z}; }
__device__ __forceinline__ Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ Vec3 operator*(float s, Vec3 a) { return {a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
__device__ __forceinline__ float dot3(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ Vec3 cross3(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ float len3(Vec3 a) { return sqrtf(dot3(a, a)); }
__device__ __forceinline__ Vec3 norm3(Vec3 a) {
    float l = len3(a);
    return l > 1e-8f ? a * (1.0f / l) : v3(0.0f, 0.0f, 1.0f);
}
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
__device__ __forceinline__ float fractf(float x) { return x - floorf(x); }
__device__ __forceinline__ float mixf(float a, float b, float t) { return a + (b - a) * t; }
__device__ __forceinline__ Vec3 mix3(Vec3 a, Vec3 b, float t) {
    return {mixf(a.x, b.x, t), mixf(a.y, b.y, t), mixf(a.z, b.z, t)};
}
__device__ __forceinline__ float smoothstepf(float e0, float e1, float x) {
    float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ float hash31(Vec3 p) {
    p = v3(fractf(p.x * 0.1031f), fractf(p.y * 0.1031f), fractf(p.z * 0.1031f));
    float d = dot3(p, v3(p.y + 33.33f, p.z + 33.33f, p.x + 33.33f));
    p = v3(p.x + d, p.y + d, p.z + d);
    return fractf((p.x + p.y) * p.z);
}

__device__ float noise3(Vec3 p) {
    Vec3 i = v3(floorf(p.x), floorf(p.y), floorf(p.z));
    Vec3 f = v3(p.x - i.x, p.y - i.y, p.z - i.z);
    f = v3(f.x * f.x * (3.0f - 2.0f * f.x),
           f.y * f.y * (3.0f - 2.0f * f.y),
           f.z * f.z * (3.0f - 2.0f * f.z));
    float n000 = hash31(i);
    float n100 = hash31(i + v3(1.0f, 0.0f, 0.0f));
    float n010 = hash31(i + v3(0.0f, 1.0f, 0.0f));
    float n110 = hash31(i + v3(1.0f, 1.0f, 0.0f));
    float n001 = hash31(i + v3(0.0f, 0.0f, 1.0f));
    float n101 = hash31(i + v3(1.0f, 0.0f, 1.0f));
    float n011 = hash31(i + v3(0.0f, 1.0f, 1.0f));
    float n111 = hash31(i + v3(1.0f, 1.0f, 1.0f));
    float nx00 = mixf(n000, n100, f.x);
    float nx10 = mixf(n010, n110, f.x);
    float nx01 = mixf(n001, n101, f.x);
    float nx11 = mixf(n011, n111, f.x);
    return mixf(mixf(nx00, nx10, f.y), mixf(nx01, nx11, f.y), f.z);
}

__device__ float fbm(Vec3 p) {
    float v = 0.0f;
    float a = 0.5f;
    for (int i = 0; i < 4; ++i) {
        v += a * noise3(p);
        p = p * 2.07f + v3(13.1f, 7.7f, 5.3f);
        a *= 0.5f;
    }
    return v;
}

__device__ Vec3 blackbodyRGB(float tempK) {
    float t = clampf(tempK, 1000.0f, 40000.0f) / 100.0f;
    float r, g, b;
    if (t <= 66.0f) {
        r = 1.0f;
        g = clampf((99.4708025861f * logf(t) - 161.1195681661f) / 255.0f, 0.0f, 1.0f);
        b = (t <= 19.0f) ? 0.0f : clampf((138.5177312231f * logf(t - 10.0f) - 305.0447927307f) / 255.0f, 0.0f, 1.0f);
    } else {
        r = clampf((329.698727446f * powf(t - 60.0f, -0.1332047592f)) / 255.0f, 0.0f, 1.0f);
        g = clampf((288.1221695283f * powf(t - 60.0f, -0.0755148492f)) / 255.0f, 0.0f, 1.0f);
        b = 1.0f;
    }
    return v3(powf(r, 2.2f), powf(g, 2.2f), powf(b, 2.2f));
}

__device__ Vec3 sampleSkybox(Vec3 dir, float universeSign, float gridOpacity) {
    Vec3 d = norm3(dir);
    float theta = acosf(clampf(d.y, -1.0f, 1.0f));
    float phi = atan2f(d.z, d.x);

    float band = expf(-powf((d.y * 0.85f + d.x * 0.35f - 0.1f) * 4.5f, 2.0f));
    float neb = fbm(d * 3.5f + v3(universeSign * 7.0f, 0.0f, 0.0f));
    Vec3 skyCol = universeSign > 0.0f
        ? mix3(v3(0.008f, 0.014f, 0.032f), v3(0.09f, 0.16f, 0.34f), band * neb)
        : mix3(v3(0.025f, 0.010f, 0.016f), v3(0.32f, 0.14f, 0.09f), band * neb);

    Vec3 cell = v3(floorf(d.x * 210.0f), floorf(d.y * 210.0f), floorf(d.z * 210.0f));
    float rnd = hash31(cell + v3(universeSign * 19.0f, universeSign * 19.0f, universeSign * 19.0f));
    if (rnd > 0.992f) {
        Vec3 center = norm3(cell + v3(0.5f, 0.5f, 0.5f));
        float dist = len3(d - center) * 210.0f;
        float star = smoothstepf(0.45f, 0.04f, dist) * ((rnd - 0.992f) / 0.008f);
        Vec3 sCol = blackbodyRGB(mixf(3200.0f, 12500.0f, fractf(rnd * 97.3f)));
        skyCol = skyCol + sCol * (star * 5.5f);
    }

    if (gridOpacity > 0.001f) {
        float latLine = smoothstepf(0.022f, 0.0f, fabsf(fractf(theta * 6.0f / PI + 0.5f) - 0.5f));
        float lonLine = smoothstepf(0.022f, 0.0f, fabsf(fractf(phi * 6.0f / PI + 0.5f) - 0.5f)) * sinf(theta);
        float grid = fmaxf(latLine, lonLine);
        Vec3 gCol = universeSign > 0.0f ? v3(0.18f, 0.55f, 0.95f) : v3(0.95f, 0.45f, 0.25f);
        skyCol = skyCol + gCol * (grid * gridOpacity * 0.45f);
    }
    return skyCol;
}

__device__ Vec3 geodesicAccel(Vec3 x, Vec3 v, float M, float a, int metricType) {
    float r2 = dot3(x, x);
    float r = sqrtf(fmaxf(r2, 1e-6f));

    if (metricType == 2) {
        float b0 = M * 2.2f;
        float denom = fmaxf(r2 + b0 * b0, 1e-4f);
        Vec3 h = cross3(x, v);
        float h2 = dot3(h, h);
        return x * (-1.5f * b0 * b0 * h2 / (denom * denom * r));
    }

    Vec3 h = cross3(x, v);
    float h2 = dot3(h, h);
    float r5 = r2 * r2 * r;
    Vec3 acc = x * (-3.0f * M * h2 / fmaxf(r5, 1e-6f));

    if (metricType == 1 && fabsf(a) > 1e-4f) {
        Vec3 J = v3(0.0f, M * a, 0.0f);
        float r3 = r2 * r;
        Vec3 vxJ = cross3(v, J);
        Vec3 gravMag = (vxJ * r2 - x * (3.0f * dot3(x, vxJ))) * (2.0f * M / fmaxf(r3 * r2, 1e-6f));
        acc = acc + gravMag * 1.45f;
    }
    return acc;
}

__device__ void rk4Step(Vec3& x, Vec3& v, float dt, float M, float a, int metricType) {
    Vec3 k1x = v;
    Vec3 k1v = geodesicAccel(x, v, M, a, metricType);

    Vec3 k2x = v + k1v * (0.5f * dt);
    Vec3 k2v = geodesicAccel(x + k1x * (0.5f * dt), k2x, M, a, metricType);

    Vec3 k3x = v + k2v * (0.5f * dt);
    Vec3 k3v = geodesicAccel(x + k2x * (0.5f * dt), k3x, M, a, metricType);

    Vec3 k4x = v + k3v * dt;
    Vec3 k4v = geodesicAccel(x + k3x * dt, k4x, M, a, metricType);

    x = x + (k1x + k2x * 2.0f + k3x * 2.0f + k4x) * (dt / 6.0f);
    v = norm3(v + (k1v + k2v * 2.0f + k3v * 2.0f + k4v) * (dt / 6.0f));
}

__device__ bool cashKarpStep(Vec3& x, Vec3& v, float& h, float M, float a, int metricType, float minH, float maxH) {
    Vec3 k1x = v;
    Vec3 k1v = geodesicAccel(x, v, M, a, metricType);

    Vec3 x2 = x + k1x * (0.2f * h);
    Vec3 k2x = v + k1v * (0.2f * h);
    Vec3 k2v = geodesicAccel(x2, k2x, M, a, metricType);

    Vec3 x3 = x + (k1x * (3.0f / 40.0f) + k2x * (9.0f / 40.0f)) * h;
    Vec3 k3x = v + (k1v * (3.0f / 40.0f) + k2v * (9.0f / 40.0f)) * h;
    Vec3 k3v = geodesicAccel(x3, k3x, M, a, metricType);

    Vec3 x4 = x + (k1x * 0.3f - k2x * 0.9f + k3x * 1.2f) * h;
    Vec3 k4x = v + (k1v * 0.3f - k2v * 0.9f + k3v * 1.2f) * h;
    Vec3 k4v = geodesicAccel(x4, k4x, M, a, metricType);

    Vec3 x5 = x + (k1x * (-11.0f / 54.0f) + k2x * 2.5f - k3x * (70.0f / 27.0f) + k4x * (35.0f / 27.0f)) * h;
    Vec3 k5x = v + (k1v * (-11.0f / 54.0f) + k2v * 2.5f - k3v * (70.0f / 27.0f) + k4v * (35.0f / 27.0f)) * h;
    Vec3 k5v = geodesicAccel(x5, k5x, M, a, metricType);

    Vec3 x6 = x + (k1x * (1631.0f / 55296.0f) + k2x * (175.0f / 512.0f) + k3x * (575.0f / 13824.0f)
                   + k4x * (44275.0f / 110592.0f) + k5x * (253.0f / 4096.0f)) * h;
    Vec3 k6x = v + (k1v * (1631.0f / 55296.0f) + k2v * (175.0f / 512.0f) + k3v * (575.0f / 13824.0f)
                   + k4v * (44275.0f / 110592.0f) + k5v * (253.0f / 4096.0f)) * h;
    Vec3 k6v = geodesicAccel(x6, k6x, M, a, metricType);

    Vec3 outX5 = x + (k1x * (37.0f / 378.0f) + k3x * (250.0f / 621.0f) + k4x * (125.0f / 594.0f) + k6x * (512.0f / 1771.0f)) * h;
    Vec3 outV5 = v + (k1v * (37.0f / 378.0f) + k3v * (250.0f / 621.0f) + k4v * (125.0f / 594.0f) + k6v * (512.0f / 1771.0f)) * h;

    Vec3 outX4 = x + (k1x * (2825.0f / 27648.0f) + k3x * (18575.0f / 48384.0f) + k4x * (13525.0f / 55296.0f)
                      + k5x * (277.0f / 14336.0f) + k6x * 0.25f) * h;
    Vec3 outV4 = v + (k1v * (2825.0f / 27648.0f) + k3v * (18575.0f / 48384.0f) + k4v * (13525.0f / 55296.0f)
                      + k5v * (277.0f / 14336.0f) + k6v * 0.25f) * h;

    float posScale = fmaxf(1.0f, len3(outX5));
    float velScale = fmaxf(1.0f, len3(outV5));
    float err = fmaxf(len3(outX5 - outX4) / posScale, len3(outV5 - outV4) / velScale);
    const float tol = 2e-4f;
    float ratio = err / tol;
    if (ratio <= 1.0f || h <= minH) {
        x = outX5;
        v = norm3(outV5);
        float factor = (ratio > 1e-10f) ? (0.9f * powf(ratio, -0.2f)) : 2.0f;
        h = clampf(h * clampf(factor, 0.25f, 2.2f), minH, maxH);
        return true;
    }
    h = fmaxf(minH, h * fmaxf(0.2f, 0.9f * powf(ratio, -0.25f)));
    return false;
}

__device__ Vec3 acesFilmic(Vec3 x) {
    auto f = [](float v) {
        return clampf((v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f), 0.0f, 1.0f);
    };
    return v3(f(x.x), f(x.y), f(x.z));
}

struct RenderParams {
    float time;
    float camPos[3];
    float camForward[3];
    float camRight[3];
    float camUp[3];
    float tanHalfFov;
    float observerBeta;
    int metricType;
    int integratorType;
    int maxSteps;
    float mass;
    float spin;
    int diskEnabled;
    int volumetricDisk;
    int beamingEnabled;
    float diskTemp;
    float diskDensity;
    float gridOpacity;
    int debugView;
    float exposure;
};

__global__ void raymarchKernel(int width, int height, RenderParams p, uchar4* outRgba) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) return;

    float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(width);
    // Flip Y for top-down canvas image coordinates
    float vCoord = 1.0f - (static_cast<float>(py) + 0.5f) / static_cast<float>(height);
    float ndcX = u * 2.0f - 1.0f;
    float ndcY = vCoord * 2.0f - 1.0f;
    float aspect = static_cast<float>(width) / fmaxf(static_cast<float>(height), 1.0f);

    Vec3 camPos = v3(p.camPos[0], p.camPos[1], p.camPos[2]);
    Vec3 camFwd = v3(p.camForward[0], p.camForward[1], p.camForward[2]);
    Vec3 camRight = v3(p.camRight[0], p.camRight[1], p.camRight[2]);
    Vec3 camUp = v3(p.camUp[0], p.camUp[1], p.camUp[2]);

    Vec3 rayDir = norm3(camFwd + camRight * (ndcX * aspect * p.tanHalfFov) + camUp * (ndcY * p.tanHalfFov));

    float beta = clampf(p.observerBeta, -0.95f, 0.95f);
    float aberrationBoost = 1.0f;
    if (fabsf(beta) > 1e-4f) {
        float gamma = rsqrtf(1.0f - beta * beta);
        float cosTheta = dot3(rayDir, camFwd);
        float denom = 1.0f - beta * cosTheta;
        Vec3 perp = rayDir - camFwd * cosTheta;
        rayDir = norm3((camFwd * (cosTheta - beta) + perp * (1.0f / gamma)) * (1.0f / fmaxf(denom, 1e-4f)));
        float dopplerObs = 1.0f / (gamma * fmaxf(denom, 1e-4f));
        aberrationBoost = powf(clampf(dopplerObs, 0.2f, 4.5f), 2.5f);
    }

    int outIdx = py * width + px;

    float M = p.mass;
    float a = clampf(p.spin, -0.99f, 0.99f) * M;
    float rHorizon = (p.metricType == 0)
        ? (2.0f * M)
        : (p.metricType == 1 ? (M + sqrtf(fmaxf(M * M - a * a, 0.02f * M * M))) : 0.0f);
    float rTrap = rHorizon * 1.03f;

    float rInner = (p.metricType == 1) ? mixf(6.0f * M, 1.45f * M, fmaxf(0.0f, p.spin)) : 6.0f * M;
    rInner = fmaxf(rInner, rHorizon * 1.18f);
    float rOuter = 11.5f * M;

    Vec3 x = camPos;
    Vec3 v = rayDir;
    float scaleM = fmaxf(M, 1.0f);
    float fixedDt = 0.14f * scaleM;
    float minH = 0.015f * scaleM;
    float maxH = 1.6f * scaleM;
    float h = clampf(0.10f * (len3(camPos) / fmaxf(M, 1e-4f)), minH, maxH);
    float escapeR = fmaxf(fmaxf(len3(camPos) + 18.0f * scaleM, 60.0f * M), 38.0f);

    Vec3 accumColor = v3(0.0f, 0.0f, 0.0f);
    float transmittance = 1.0f;
    float gDiagnostic = 1.0f;
    bool trapped = false;
    int stepsTaken = 0;

    for (int i = 0; i < 1024; ++i) {
        if (i >= p.maxSteps) break;
        stepsTaken = i + 1;

        Vec3 xPrev = x;
        float r = len3(x);

        if (p.metricType != 2 && r <= rTrap) {
            trapped = true;
            break;
        }
        if (r > escapeR && dot3(x, v) > 0.0f) {
            break;
        }

        if (p.integratorType == 0) {
            float stepDt = fixedDt * clampf(r / (3.2f * M), 0.35f, 3.2f);
            rk4Step(x, v, stepDt, M, a, p.metricType);
        } else {
            if (p.diskEnabled == 1 && p.metricType != 2 && fabsf(x.y) < 1.5f * scaleM && r < rOuter * 1.15f) {
                h = fminf(h, 0.45f * scaleM);
            }
            for (int attempt = 0; attempt < 4; ++attempt) {
                if (cashKarpStep(x, v, h, M, a, p.metricType, minH, maxH)) break;
            }
        }

        if (p.diskEnabled == 1 && p.metricType != 2) {
            if ((xPrev.y > 0.0f && x.y <= 0.0f) || (xPrev.y < 0.0f && x.y >= 0.0f)) {
                float frac = fabsf(xPrev.y) / fmaxf(fabsf(xPrev.y - x.y), 1e-6f);
                Vec3 hit = mix3(xPrev, x, frac);
                float rho = sqrtf(hit.x * hit.x + hit.z * hit.z);
                if (rho >= rInner && rho <= rOuter) {
                    float tNorm = (rho - rInner) / fmaxf(rOuter - rInner, 1e-4f);
                    float radialProfile = powf(fmaxf(1.0f - tNorm, 0.0f), 1.45f) * smoothstepf(rInner, rInner + 0.55f * M, rho);

                    float angle = atan2f(hit.z, hit.x);
                    float omega = sqrtf(M) / fmaxf(powf(rho, 1.5f) + a * sqrtf(M), 1e-4f);
                    float cycle = 16.0f * M;
                    float tGeom = p.time * M;
                    float phase = tGeom / fmaxf(cycle, 1e-3f);
                    float u0 = fractf(phase);
                    float u1 = fractf(phase + 0.5f);
                    float tri1 = 1.0f - fabsf(2.0f * u1 - 1.0f);
                    float w1 = tri1 * tri1 * (3.0f - 2.0f * tri1);
                    float w0 = 1.0f - w1;
                    float delta0 = omega * (u0 - 0.5f) * cycle;
                    float delta1 = omega * (u1 - 0.5f) * cycle;
                    float turb = 1.0f;
                    if (p.volumetricDisk == 1) {
                        float a1 = angle - delta1 + 4.5f / fmaxf(rho, 0.5f);
                        float t1 = fbm(v3(rho * cosf(a1), 0.0f, rho * sinf(a1)) * 1.15f);
                        float tBlend = t1;
                        if (w1 < 0.9999f) {
                            float a0 = angle - delta0 + 1.941611f + 4.5f / fmaxf(rho, 0.5f);
                            float t0 = fbm(v3(rho * cosf(a0), 0.0f, rho * sinf(a0)) * 1.15f);
                            float normGain = rsqrtf(fmaxf(w0 * w0 + w1 * w1, 0.25f));
                            tBlend = clampf(0.5f + (mixf(t0, t1, w1) - 0.5f) * normGain, 0.0f, 1.0f);
                        }
                        turb = 0.45f + 0.95f * tBlend;
                    }

                    Vec3 tangentVel = norm3(v3(-hit.z, 0.0f, hit.x));
                    float vOrb = clampf(sqrtf(M / fmaxf(rho - 2.0f * M * (1.0f - 0.5f * p.spin), 0.35f * M)), 0.0f, 0.72f);
                    float gammaOrb = rsqrtf(1.0f - vOrb * vOrb);
                    float gravRedshift = sqrtf(fmaxf(1.0f - (2.0f * M) / fmaxf(rho, 2.05f * M), 0.06f));
                    float doppler = 1.0f / (gammaOrb * (1.0f - vOrb * dot3(tangentVel, v * -1.0f)));
                    float gFactor = clampf(gravRedshift * doppler, 0.18f, 2.4f);
                    gDiagnostic = gFactor;

                    float beaming = (p.beamingEnabled == 1) ? powf(gFactor, 3.6f) : 1.0f;
                    float tempK = p.diskTemp * powf(rInner / fmaxf(rho, rInner), 0.65f) * mixf(1.0f, gFactor, 0.45f);
                    Vec3 emitCol = blackbodyRGB(tempK) * (radialProfile * turb * beaming * p.diskDensity * 2.35f);

                    float alpha = clampf(radialProfile * turb * p.diskDensity * 0.58f, 0.0f, 0.94f);
                    accumColor = accumColor + emitCol * (transmittance * alpha);
                    transmittance *= (1.0f - alpha);
                    if (transmittance < 0.02f) break;
                }
            }

            if (p.volumetricDisk == 1) {
                float rho = sqrtf(x.x * x.x + x.z * x.z);
                float diskH = 0.24f * M + 0.06f * rho;
                if (rho >= rInner * 0.92f && rho <= rOuter * 1.05f && fabsf(x.y) < diskH * 2.2f) {
                    float hMask = expf(-(x.y * x.y) / fmaxf(2.0f * diskH * diskH * 0.4f, 1e-4f));
                    float rMask = smoothstepf(rInner * 0.92f, rInner + 0.6f * M, rho) *
                                  (1.0f - smoothstepf(rOuter * 0.65f, rOuter * 1.05f, rho));
                    float ds = len3(x - xPrev);

                    float angle = atan2f(x.z, x.x);
                    float omega = sqrtf(M) / fmaxf(powf(rho, 1.5f) + a * sqrtf(M), 1e-4f);
                    float cycle = 16.0f * M;
                    float tGeom = p.time * M;
                    float phase = tGeom / fmaxf(cycle, 1e-3f);
                    float u0 = fractf(phase);
                    float u1 = fractf(phase + 0.5f);
                    float tri1 = 1.0f - fabsf(2.0f * u1 - 1.0f);
                    float w1 = tri1 * tri1 * (3.0f - 2.0f * tri1);
                    float w0 = 1.0f - w1;
                    float a1 = angle - omega * (u1 - 0.5f) * cycle + 3.0f / fmaxf(rho, 0.5f);
                    float n1 = fbm(v3(rho * 1.1f * cosf(a1), x.y * 3.5f, rho * 1.1f * sinf(a1)));
                    float volNoise = n1;
                    if (w1 < 0.9999f) {
                        float a0 = angle - omega * (u0 - 0.5f) * cycle + 1.941611f + 3.0f / fmaxf(rho, 0.5f);
                        float n0 = fbm(v3(rho * 1.1f * cosf(a0), x.y * 3.5f, rho * 1.1f * sinf(a0)));
                        float normGain = rsqrtf(fmaxf(w0 * w0 + w1 * w1, 0.25f));
                        volNoise = clampf(0.5f + (mixf(n0, n1, w1) - 0.5f) * normGain, 0.0f, 1.0f);
                    }
                    float dens = hMask * rMask * powf(volNoise, 1.4f) * p.diskDensity * 0.9f;

                    if (dens > 0.004f) {
                        Vec3 tangentVel = norm3(v3(-x.z, 0.0f, x.x));
                        float vOrb = clampf(sqrtf(M / fmaxf(rho, 1.6f * M)), 0.0f, 0.68f);
                        float gFactor = clampf(sqrtf(fmaxf(1.0f - 2.0f * M / fmaxf(rho, 2.05f * M), 0.08f)) /
                                               (1.0f - vOrb * dot3(tangentVel, v * -1.0f)), 0.2f, 2.2f);
                        float beaming = (p.beamingEnabled == 1) ? powf(gFactor, 3.2f) : 1.0f;
                        float tempK = p.diskTemp * 0.92f * powf(rInner / fmaxf(rho, rInner), 0.6f);
                        Vec3 volEmit = blackbodyRGB(tempK) * (dens * beaming * 1.45f);
                        float stepTrans = expf(-dens * ds * 0.7f);
                        accumColor = accumColor + volEmit * (transmittance * (1.0f - stepTrans));
                        transmittance *= stepTrans;
                        if (transmittance < 0.02f) break;
                    }
                }
            }
        }
    }

    Vec3 outCol;
    if (p.debugView == 1) {
        Vec3 fv = norm3(v);
        outCol = v3(fv.x * 0.5f + 0.5f, fv.y * 0.5f + 0.5f, fv.z * 0.5f + 0.5f);
    } else if (p.debugView == 2) {
        float t = clampf(static_cast<float>(stepsTaken) / static_cast<float>(p.maxSteps > 0 ? p.maxSteps : 1), 0.0f, 1.0f);
        outCol = mix3(v3(0.05f, 0.15f, 0.55f), v3(0.10f, 0.85f, 0.45f), smoothstepf(0.0f, 0.45f, t));
        outCol = mix3(outCol, v3(1.0f, 0.85f, 0.15f), smoothstepf(0.4f, 0.75f, t));
        outCol = mix3(outCol, v3(1.0f, 0.15f, 0.10f), smoothstepf(0.7f, 1.0f, t));
    } else if (p.debugView == 3) {
        if (trapped) {
            outCol = v3(0.0f, 0.0f, 0.0f);
        } else {
            float gn = clampf((gDiagnostic - 0.35f) / 1.4f, 0.0f, 1.0f);
            outCol = mix3(v3(0.85f, 0.15f, 0.10f), v3(0.95f, 0.95f, 0.95f), smoothstepf(0.0f, 0.5f, gn));
            outCol = mix3(outCol, v3(0.15f, 0.55f, 1.0f), smoothstepf(0.5f, 1.0f, gn));
        }
    } else {
        Vec3 bg = v3(0.0f, 0.0f, 0.0f);
        if (!trapped) {
            float universeSign = (p.metricType == 2 && dot3(x, camPos) < 0.0f) ? -1.0f : 1.0f;
            bg = sampleSkybox(v, universeSign, p.gridOpacity);
        }
        float obsBoost = (p.beamingEnabled == 1) ? aberrationBoost : 1.0f;
        Vec3 hdr = (accumColor + bg * transmittance) * obsBoost;
        Vec3 mapped = acesFilmic(hdr * p.exposure);
        outCol = v3(powf(mapped.x, 1.0f / 2.2f), powf(mapped.y, 1.0f / 2.2f), powf(mapped.z, 1.0f / 2.2f));
    }

    outRgba[outIdx] = make_uchar4(
        static_cast<unsigned char>(clampf(outCol.x, 0.0f, 1.0f) * 255.0f),
        static_cast<unsigned char>(clampf(outCol.y, 0.0f, 1.0f) * 255.0f),
        static_cast<unsigned char>(clampf(outCol.z, 0.0f, 1.0f) * 255.0f),
        255
    );
}

uchar4* g_devRgba = nullptr;
size_t g_devCapacity = 0;

} // namespace

extern "C" {

int rs_cuda_available(char* name_buf, int name_len) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return 0;
    }
    if (name_buf && name_len > 0) {
        std::snprintf(name_buf, static_cast<size_t>(name_len), "%s", prop.name);
    }
    return 1;
}

int rs_cuda_render(int width, int height, const float* fparams, unsigned char* out_rgba) {
    if (width <= 0 || height <= 0 || !fparams || !out_rgba) return -1;

    size_t numPixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (numPixels > g_devCapacity) {
        if (g_devRgba) cudaFree(g_devRgba);
        if (cudaMalloc(&g_devRgba, numPixels * sizeof(uchar4)) != cudaSuccess) {
            g_devRgba = nullptr;
            g_devCapacity = 0;
            return -2;
        }
        g_devCapacity = numPixels;
    }

    RenderParams p{};
    p.time = fparams[0];
    p.camPos[0] = fparams[1]; p.camPos[1] = fparams[2]; p.camPos[2] = fparams[3];
    p.camForward[0] = fparams[4]; p.camForward[1] = fparams[5]; p.camForward[2] = fparams[6];
    p.camRight[0] = fparams[7]; p.camRight[1] = fparams[8]; p.camRight[2] = fparams[9];
    p.camUp[0] = fparams[10]; p.camUp[1] = fparams[11]; p.camUp[2] = fparams[12];
    p.tanHalfFov = fparams[13];
    p.observerBeta = fparams[14];
    p.metricType = static_cast<int>(fparams[15]);
    p.integratorType = static_cast<int>(fparams[16]);
    p.maxSteps = static_cast<int>(fparams[17]);
    p.mass = fparams[18];
    p.spin = fparams[19];
    p.diskEnabled = static_cast<int>(fparams[20]);
    p.volumetricDisk = static_cast<int>(fparams[21]);
    p.beamingEnabled = static_cast<int>(fparams[22]);
    p.diskTemp = fparams[23];
    p.diskDensity = fparams[24];
    p.gridOpacity = fparams[25];
    p.debugView = static_cast<int>(fparams[26]);
    p.exposure = fparams[27];

    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    raymarchKernel<<<grid, block>>>(width, height, p, g_devRgba);
    if (cudaGetLastError() != cudaSuccess) return -3;
    if (cudaMemcpy(out_rgba, g_devRgba, numPixels * sizeof(uchar4), cudaMemcpyDeviceToHost) != cudaSuccess) return -4;
    return 0;
}

void rs_cuda_cleanup() {
    if (g_devRgba) {
        cudaFree(g_devRgba);
        g_devRgba = nullptr;
        g_devCapacity = 0;
    }
}

} // extern "C"
