#include "physics/SpectrumLUT.hpp"

#include <algorithm>
#include <cmath>

namespace rs::physics {

glm::dvec3 cie1931Xyz(double lambdaNm) {
    // Wyman, Sloan, Shirley (2013) piecewise-Gaussian analytic fit to CIE 1931 2-deg CMFs
    double tx1 = (lambdaNm - 442.0) * ((lambdaNm < 442.0) ? 0.0624 : 0.0374);
    double tx2 = (lambdaNm - 599.8) * ((lambdaNm < 599.8) ? 0.0264 : 0.0323);
    double tx3 = (lambdaNm - 501.1) * ((lambdaNm < 501.1) ? 0.0490 : 0.0382);
    double x = 0.362 * std::exp(-0.5 * tx1 * tx1)
             + 1.056 * std::exp(-0.5 * tx2 * tx2)
             - 0.065 * std::exp(-0.5 * tx3 * tx3);

    double ty1 = (lambdaNm - 568.8) * ((lambdaNm < 568.8) ? 0.0213 : 0.0247);
    double ty2 = (lambdaNm - 530.9) * ((lambdaNm < 530.9) ? 0.0613 : 0.0322);
    double y = 0.821 * std::exp(-0.5 * ty1 * ty1)
             + 0.286 * std::exp(-0.5 * ty2 * ty2);

    double tz1 = (lambdaNm - 437.0) * ((lambdaNm < 437.0) ? 0.0845 : 0.0278);
    double tz2 = (lambdaNm - 459.0) * ((lambdaNm < 459.0) ? 0.0385 : 0.0725);
    double z = 1.217 * std::exp(-0.5 * tz1 * tz1)
             + 0.681 * std::exp(-0.5 * tz2 * tz2);

    return glm::dvec3(x, y, z);
}

glm::vec3 blackbodyToLinearSrgb(double tempK, int numBins) {
    const double T = std::clamp(tempK, 500.0, 100000.0);
    constexpr double c2 = 1.438776877e7; // hc / k_B in nm * K
    constexpr double lambdaMin = 380.0;
    constexpr double lambdaMax = 780.0;
    const int bins = std::max(8, numBins);
    const double dLambda = (lambdaMax - lambdaMin) / static_cast<double>(bins);

    glm::dvec3 xyz(0.0);
    for (int i = 0; i < bins; ++i) {
        double lambda = lambdaMin + (static_cast<double>(i) + 0.5) * dLambda;
        double lambdaUm = lambda * 1e-3;
        double lambdaUm5 = lambdaUm * lambdaUm * lambdaUm * lambdaUm * lambdaUm;
        double expo = std::min(c2 / (lambda * T), 120.0);
        double planck = 1.0 / (lambdaUm5 * (std::exp(expo) - 1.0));
        xyz += cie1931Xyz(lambda) * (planck * dLambda);
    }

    // Standard IEC 61966-2-1 XYZ -> linear sRGB matrix (D65)
    double r =  3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z;
    double g = -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z;
    double b =  0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z;

    r = std::max(0.0, r);
    g = std::max(0.0, g);
    b = std::max(0.0, b);

    double peak = std::max({r, g, b, 1e-18});
    return glm::vec3(static_cast<float>(r / peak),
                     static_cast<float>(g / peak),
                     static_cast<float>(b / peak));
}

std::vector<float> buildBlackbodyLutRgba32f(int width, float minTempK, float maxTempK) {
    const int w = std::max(2, width);
    std::vector<float> lut(static_cast<size_t>(w) * 4, 1.0f);
    const double logMin = std::log(static_cast<double>(minTempK));
    const double logMax = std::log(static_cast<double>(maxTempK));

    for (int i = 0; i < w; ++i) {
        double u = static_cast<double>(i) / static_cast<double>(w - 1);
        double T = std::exp(logMin + u * (logMax - logMin));
        glm::vec3 rgb = blackbodyToLinearSrgb(T, 64);
        lut[static_cast<size_t>(i) * 4 + 0] = rgb.r;
        lut[static_cast<size_t>(i) * 4 + 1] = rgb.g;
        lut[static_cast<size_t>(i) * 4 + 2] = rgb.b;
        lut[static_cast<size_t>(i) * 4 + 3] = 1.0f;
    }
    return lut;
}

double kerrProgradeIsco(double M, double a) {
    if (M <= 0.0) return 6.0;
    double chi = std::clamp(a / M, -0.9999, 0.9999);
    double oneMinusChi2 = std::max(1.0 - chi * chi, 0.0);
    double z1 = 1.0 + std::cbrt(oneMinusChi2) * (std::cbrt(1.0 + chi) + std::cbrt(1.0 - chi));
    double z2 = std::sqrt(3.0 * chi * chi + z1 * z1);
    double sign = (chi >= 0.0) ? 1.0 : -1.0;
    return M * (3.0 + z2 - sign * std::sqrt(std::max((3.0 - z1) * (3.0 + z1 + 2.0 * z2), 0.0)));
}

} // namespace rs::physics
