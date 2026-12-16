#include "physics/VolumeGenerator.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <tuple>

namespace rs::physics {

namespace {

float hash31(int x, int y, int z) {
    std::uint32_t h = static_cast<std::uint32_t>(x) * 374761393u +
                      static_cast<std::uint32_t>(y) * 668265263u +
                      static_cast<std::uint32_t>(z) * 1274126177u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return static_cast<float>(h & 0x00FFFFFFu) / 16777216.0f;
}

float smoothstep01(float t) {
    return t * t * (3.0f - 2.0f * t);
}

float valueNoise3D(float x, float y, float z) {
    int ix = static_cast<int>(std::floor(x));
    int iy = static_cast<int>(std::floor(y));
    int iz = static_cast<int>(std::floor(z));

    float fx = smoothstep01(x - static_cast<float>(ix));
    float fy = smoothstep01(y - static_cast<float>(iy));
    float fz = smoothstep01(z - static_cast<float>(iz));

    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };

    float c000 = hash31(ix,     iy,     iz);
    float c100 = hash31(ix + 1, iy,     iz);
    float c010 = hash31(ix,     iy + 1, iz);
    float c110 = hash31(ix + 1, iy + 1, iz);
    float c001 = hash31(ix,     iy,     iz + 1);
    float c101 = hash31(ix + 1, iy,     iz + 1);
    float c011 = hash31(ix,     iy + 1, iz + 1);
    float c111 = hash31(ix + 1, iy + 1, iz + 1);

    float x00 = lerp(c000, c100, fx);
    float x10 = lerp(c010, c110, fx);
    float x01 = lerp(c001, c101, fx);
    float x11 = lerp(c011, c111, fx);

    float xy0 = lerp(x00, x10, fy);
    float xy1 = lerp(x01, x11, fy);
    return lerp(xy0, xy1, fz);
}

float fbm4(float x, float y, float z) {
    float sum = 0.0f;
    float amp = 0.5f;
    float freq = 1.0f;
    for (int o = 0; o < 4; ++o) {
        sum += amp * valueNoise3D(x * freq + 17.3f * o, y * freq + 31.7f * o, z * freq + 53.1f * o);
        freq *= 2.03f;
        amp *= 0.5f;
    }
    return sum / 0.9375f;
}

float sampleTrilinearVolume(const std::vector<float>& volField, float u, float v, float w) {
    float uc = std::clamp(u, 0.0f, 1.0f);
    float vc = std::clamp(v, 0.0f, 1.0f);
    float wc = std::clamp(w, 0.0f, 1.0f);

    float fx = uc * static_cast<float>(kVolW) - 0.5f;
    float fy = vc * static_cast<float>(kVolH) - 0.5f;
    float fz = wc * static_cast<float>(kVolD) - 0.5f;

    int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, kVolW - 1);
    int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, kVolH - 1);
    int z0 = std::clamp(static_cast<int>(std::floor(fz)), 0, kVolD - 1);
    int x1 = std::min(x0 + 1, kVolW - 1);
    int y1 = std::min(y0 + 1, kVolH - 1);
    int z1 = std::min(z0 + 1, kVolD - 1);

    float tx = std::clamp(fx - static_cast<float>(x0), 0.0f, 1.0f);
    float ty = std::clamp(fy - static_cast<float>(y0), 0.0f, 1.0f);
    float tz = std::clamp(fz - static_cast<float>(z0), 0.0f, 1.0f);

    auto at = [&](int x, int y, int z) -> float {
        return volField[static_cast<size_t>((z * kVolH + y) * kVolW + x)];
    };
    auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };

    float c00 = lerp(at(x0, y0, z0), at(x1, y0, z0), tx);
    float c10 = lerp(at(x0, y1, z0), at(x1, y1, z0), tx);
    float c01 = lerp(at(x0, y0, z1), at(x1, y0, z1), tx);
    float c11 = lerp(at(x0, y1, z1), at(x1, y1, z1), tx);

    float cy0 = lerp(c00, c10, ty);
    float cy1 = lerp(c01, c11, ty);
    return lerp(cy0, cy1, tz);
}

} // namespace

std::vector<float> generateTurbulentDiskVolume() {
    std::vector<float> vol(static_cast<size_t>(kVolW) * kVolH * kVolD, 0.0f);

    for (int iz = 0; iz < kVolD; ++iz) {
        float w = (static_cast<float>(iz) + 0.5f) / static_cast<float>(kVolD);
        float nz = w * 2.0f - 1.0f;
        for (int iy = 0; iy < kVolH; ++iy) {
            float v = (static_cast<float>(iy) + 0.5f) / static_cast<float>(kVolH);
            float ny = v * 2.0f - 1.0f;
            for (int ix = 0; ix < kVolW; ++ix) {
                float u = (static_cast<float>(ix) + 0.5f) / static_cast<float>(kVolW);
                float nx = u * 2.0f - 1.0f;

                float rCyl = std::sqrt(nx * nx + nz * nz);
                float phi = std::atan2(nz, nx);
                float phiShear = phi + 2.8f * std::log(std::max(rCyl, 0.08f));

                // Keplerian-sheared coordinates mapped smoothly onto periodic circle to avoid seam at atan2 cut
                float sx = rCyl * std::cos(phiShear);
                float sz = rCyl * std::sin(phiShear);

                float coarse = fbm4(sx * 4.2f + 1.5f, ny * 2.4f, sz * 4.2f - 1.2f);
                float fine = fbm4(sx * 11.5f - 2.3f, ny * 5.6f + 1.1f, sz * 11.5f + 0.7f);
                float wispy = fbm4(sx * 22.0f + 0.4f, ny * 8.0f - 0.9f, sz * 22.0f + 2.1f);
                float spiralFilament = 0.5f + 0.5f * std::sin(rCyl * 24.0f + 3.0f * phiShear + 3.2f * coarse);

                float val = 0.36f * coarse + 0.28f * fine + 0.16f * wispy + 0.20f * spiralFilament;
                // Carve dark transparent gaps between luminous smoky filaments
                val = std::clamp((val - 0.24f) / 0.58f, 0.0f, 1.0f);
                val = std::pow(val, 1.55f);
                vol[static_cast<size_t>((iz * kVolH + iy) * kVolW + ix)] = val;
            }
        }
    }
    return vol;
}

OccupancyGridResult buildDiskOccupancyGrid(const std::vector<float>& volField,
                                           float diskInnerR,
                                           float diskOuterR,
                                           float diskHalfHeight,
                                           float volTurbulence,
                                           bool rotationInvariant) {
    OccupancyGridResult res;
    res.occBoxR = std::max(diskOuterR + 0.5f, 2.0f);
    float safeH = std::max(diskHalfHeight, 0.02f);
    res.occBoxH = std::max(3.2f * safeH, 0.35f);

    float cellX = (2.0f * res.occBoxR) / static_cast<float>(kOccW);
    float cellY = (2.0f * res.occBoxH) / static_cast<float>(kOccH);
    float cellZ = (2.0f * res.occBoxR) / static_cast<float>(kOccD);
    res.minCellSize = std::min({cellX, cellY, cellZ});

    const size_t totalVoxels = static_cast<size_t>(kOccW) * kOccH * kOccD;
    res.distField.assign(totalVoxels, 255);

    std::queue<std::tuple<int, int, int>> q;
    size_t occupiedCount = 0;

    auto voxelIdx = [](int x, int y, int z) -> size_t {
        return static_cast<size_t>((z * kOccH + y) * kOccW + x);
    };

    for (int iz = 0; iz < kOccD; ++iz) {
        float z0 = -res.occBoxR + static_cast<float>(iz) * cellZ;
        for (int iy = 0; iy < kOccH; ++iy) {
            float y0 = -res.occBoxH + static_cast<float>(iy) * cellY;
            for (int ix = 0; ix < kOccW; ++ix) {
                float x0 = -res.occBoxR + static_cast<float>(ix) * cellX;

                float maxDens = 0.0f;
                for (int sz = 0; sz < 4; ++sz) {
                    float pz = z0 + (static_cast<float>(sz) + 0.5f) * (cellZ * 0.25f);
                    for (int sx = 0; sx < 4; ++sx) {
                        float px = x0 + (static_cast<float>(sx) + 0.5f) * (cellX * 0.25f);
                        float rCyl = std::sqrt(px * px + pz * pz);
                        if (rCyl < diskInnerR || rCyl > diskOuterR) continue;

                        float innerEdge = smoothstep01(std::clamp((rCyl - diskInnerR) / 0.45f, 0.0f, 1.0f));
                        float outerEdge = 1.0f - smoothstep01(std::clamp((rCyl - (diskOuterR - 3.0f)) / 3.0f, 0.0f, 1.0f));
                        float rNorm = std::max(rCyl / std::max(diskInnerR, 1e-4f), 1.0001f);
                        float tNorm = std::clamp((rCyl - diskInnerR) / std::max(diskOuterR - diskInnerR, 1e-4f), 0.0f, 1.0f);
                        float rPow = std::pow(std::max(1.0f - tNorm, 0.0f), 1.15f);
                        float rPower = std::pow(rNorm, -0.75f);
                        float radialDensity = innerEdge * outerEdge * (rPow + 0.35f * (rPower - rPow));
                        if (radialDensity <= 1e-4f) continue;

                        float vu = (px / res.occBoxR) * 0.5f + 0.5f;
                        float vw = (pz / res.occBoxR) * 0.5f + 0.5f;

                        for (int sy = 0; sy < 4; ++sy) {
                            float py = y0 + (static_cast<float>(sy) + 0.5f) * (cellY * 0.25f);
                            float yNorm = std::abs(py) / safeH;
                            if (yNorm > 3.1f) continue;

                            float vertCutoff = 1.0f - smoothstep01(std::clamp((yNorm - 2.6f) / 0.5f, 0.0f, 1.0f));
                            float vertProfile = (0.39894228f / safeH) * std::exp(-0.5f * yNorm * yNorm) * vertCutoff;

                            float vv = (py / res.occBoxH) * 0.5f + 0.5f;
                            float turbSample = rotationInvariant
                                ? 1.0f
                                : (volField.empty() ? 0.5f : sampleTrilinearVolume(volField, vu, vv, vw));
                            float turbMod = 1.0f + volTurbulence * ((0.32f + 1.38f * turbSample) - 1.0f);

                            float dens = radialDensity * vertProfile * turbMod;
                            if (dens > maxDens) maxDens = dens;
                        }
                    }
                }

                if (maxDens > 1e-3f) {
                    res.distField[voxelIdx(ix, iy, iz)] = 0;
                    q.emplace(ix, iy, iz);
                    ++occupiedCount;
                }
            }
        }
    }

    res.occupiedFraction = static_cast<float>(occupiedCount) / static_cast<float>(totalVoxels);

    // 26-connected multi-source BFS for exact conservative 3D Chebyshev distance
    while (!q.empty()) {
        auto [cx, cy, cz] = q.front();
        q.pop();
        std::uint8_t curDist = res.distField[voxelIdx(cx, cy, cz)];
        if (curDist >= 254) continue;
        std::uint8_t nextDist = static_cast<std::uint8_t>(curDist + 1);

        for (int dz = -1; dz <= 1; ++dz) {
            int nz = cz + dz;
            if (nz < 0 || nz >= kOccD) continue;
            for (int dy = -1; dy <= 1; ++dy) {
                int ny = cy + dy;
                if (ny < 0 || ny >= kOccH) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int nx = cx + dx;
                    if (nx < 0 || nx >= kOccW) continue;
                    size_t nIdx = voxelIdx(nx, ny, nz);
                    if (nextDist < res.distField[nIdx]) {
                        res.distField[nIdx] = nextDist;
                        q.emplace(nx, ny, nz);
                    }
                }
            }
        }
    }

    return res;
}

} // namespace rs::physics
