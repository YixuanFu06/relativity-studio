#pragma once

#include <glm/glm.hpp>
#include <vector>

namespace rs::physics {

/// Analytic CIE 1931 2-degree color matching functions (Wyman-Sloan-Shirley 2013 fit) for lambda in nm.
glm::dvec3 cie1931Xyz(double lambdaNm);

/// Integrates Planck blackbody radiance over 380-780 nm into normalized linear sRGB chromaticity.
glm::vec3 blackbodyToLinearSrgb(double tempK, int numBins = 64);

/// Builds a 1D log-spaced RGBA32F blackbody LUT texture across [minTempK, maxTempK].
std::vector<float> buildBlackbodyLutRgba32f(int width = 512,
                                           float minTempK = 800.0f,
                                           float maxTempK = 40000.0f);

/// Exact Bardeen-Press-Teukolsky prograde (a >= 0) / retrograde (a < 0) ISCO radius in Kerr spacetime.
double kerrProgradeIsco(double M, double a);

} // namespace rs::physics
