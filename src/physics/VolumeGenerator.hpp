#pragma once

#include <cstdint>
#include <vector>

namespace rs::physics {

inline constexpr int kVolW = 64;
inline constexpr int kVolH = 16;
inline constexpr int kVolD = 64;

inline constexpr int kOccW = 32;
inline constexpr int kOccH = 16;
inline constexpr int kOccD = 32;

struct OccupancyGridResult {
    std::vector<std::uint8_t> distField;
    float occBoxR = 16.5f;
    float occBoxH = 2.56f;
    float minCellSize = 0.32f;
    float occupiedFraction = 0.0f;
};

/// Generates a 128x32x128 3D turbulent Keplerian-sheared density modulation field in [0, 1].
std::vector<float> generateTurbulentDiskVolume();

/// Builds a 32x16x32 conservative 3D Chebyshev distance / occupancy grid for empty-space skipping.
OccupancyGridResult buildDiskOccupancyGrid(const std::vector<float>& volField,
                                           float diskInnerR,
                                           float diskOuterR,
                                           float diskHalfHeight,
                                           float volTurbulence,
                                           bool rotationInvariant = true);

} // namespace rs::physics
