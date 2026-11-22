// Shared UBOs, sampling, tonemapping, and diagnostic helpers

layout(std140, binding = 0) uniform CameraUBO {
    vec4 uCamPosTanHalfFov; // xyz = position, w = tan(fov/2)
    vec4 uCamForwardAspect; // xyz = forward,  w = aspect
    vec4 uCamRightPad;      // xyz = right
    vec4 uCamUpPad;         // xyz = up
    vec4 uCamBetaPad;       // xyz = beta = v/c
};

layout(std140, binding = 1) uniform RenderSettingsUBO {
    ivec4 uResolutionAccum; // x = width, y = height, z = frameIndex, w = accumCount
    ivec4 uModeFlags;       // x = skyboxMode (0=proc, 1=HDR tex), y = debugView, z = toneMapMode, w = offlineMode
    vec4  uPostParams;      // x = exposure, y = gridOpacity, z = starIntensity, w = calibrationSphere (0/1)
    vec4  uBloomParams;     // x = effectiveStrength, y = threshold, z = knee, w = filterRadius
};

layout(std140, binding = 3) uniform PhysicsUBO {
    ivec4 uMetricConfig;     // x = metric (0=Flat, 1=Schwarzschild, 2=Wormhole, 3=Kerr), y = integrator (0=RK4, 1=CashKarp), z = maxSteps, w = diskEnabled
    vec4  uMetricParams;     // x = bhMass (M), y = wormholeThroat (b0), z = escapeRadius, w = spinA
    vec4  uSolverParams;     // x = fixedStep, y = adaptiveTol, z = minStep, w = maxStep
    vec4  uDiskParams;       // x = innerR, y = outerR, z = baseTemp, w = brightness
    ivec4 uRelativityFlags;  // x = beamingEnabled, y = spectralMode (0=NaiveRGB, 1=SpectralLUT, 2=DirectSpectral), z = aberrationEnabled, w = diskMode (0=Planar, 1=Volumetric)
    vec4  uVolumeParams;     // x = diskHalfHeight (H), y = volOpticalDepth (tau), z = volTurbulence, w = volStepSize
    ivec4 uAccelFlags;       // x = earlyTermEnabled, y = leapfrogEnabled, z = occupancyGridEnabled, w = pad
    vec4  uAccelParams;      // x = leapfrogRadius, y = occBoxR, z = occBoxH, w = occMinCellSize
};

const float PI = 3.14159265358979323846;
const float TWO_PI = 6.28318530717958647692;

float halton(int index, int base) {
    float f = 1.0;
    float r = 0.0;
    int i = index;
    while (i > 0) {
        f /= float(base);
        r += f * float(i % base);
        i /= base;
    }
    return r;
}

vec2 equirectangularUv(vec3 dir) {
    vec3 d = normalize(dir);
    float phi = atan(d.z, d.x);                  // [-pi, pi]
    float theta = acos(clamp(d.y, -1.0, 1.0));   // [0, pi]
    float u = phi / TWO_PI + 0.5;
    float v = theta / PI;
    return vec2(u, v);
}

float hash13(vec3 p3) {
    p3 = fract(p3 * 0.1031);
    p3 += dot(p3, p3.zyx + 31.32);
    return fract((p3.x + p3.y) * p3.z);
}

vec3 proceduralHdrSkybox(vec3 dir, float starIntensity) {
    vec3 d = normalize(dir);

    // Galactic band tilted relative to world equator
    float planeDist = abs(dot(d, normalize(vec3(0.32, 0.88, -0.35))));
    float band = exp(-planeDist * planeDist * 18.0);
    float core = exp(-dot(d - normalize(vec3(0.5, 0.0, 0.4)), d - normalize(vec3(0.5, 0.0, 0.4))) * 4.0);

    vec3 col = vec3(0.008, 0.011, 0.022)
             + band * vec3(0.14, 0.11, 0.19)
             + core * vec3(0.65, 0.42, 0.30);

    // Subtle multi-frequency nebula modulation
    float modVal = 0.72 + 0.28 * sin(d.x * 7.0 + d.y * 5.0) * cos(d.z * 6.0 - d.x * 3.0);
    col *= modVal;

    // Procedural multi-scale HDR starfield
    vec3 cell = floor(d * 260.0);
    vec3 local = fract(d * 260.0) - 0.5;
    float h = hash13(cell);
    if (h > 0.965) {
        float dist2 = dot(local, local);
        float starMask = exp(-dist2 * 45.0);
        float s = (h - 0.965) / 0.035;
        float lum = (1.5 + 24.0 * s * s * s) * starIntensity;
        float temp = hash13(cell + 19.3);
        vec3 starColor = mix(vec3(0.70, 0.82, 1.25), vec3(1.25, 0.92, 0.65), temp);
        col += starMask * lum * starColor;
    }

    return col;
}

vec3 overlayCelestialGrid(vec3 baseCol, vec3 dir, float opacity) {
    if (opacity <= 0.001) return baseCol;
    vec2 uv = equirectangularUv(dir);
    float lonLines = abs(fract(uv.x * 24.0) - 0.5); // every 15 deg
    float latLines = abs(fract(uv.y * 12.0) - 0.5); // every 15 deg

    float lonMask = 1.0 - smoothstep(0.012, 0.028, lonLines);
    float latMask = 1.0 - smoothstep(0.012, 0.028, latLines);
    float equator = 1.0 - smoothstep(0.004, 0.012, abs(uv.y - 0.5));

    float grid = max(lonMask, latMask);
    vec3 gridColor = mix(vec3(0.25, 0.65, 1.0), vec3(1.0, 0.45, 0.20), equator);
    return mix(baseCol, baseCol + gridColor * 0.85, max(grid, equator) * opacity);
}

// Perceptually uniform diagnostic colormap (dark blue -> cyan -> yellow -> red)
vec3 diagnosticHeatmap(float t) {
    t = clamp(t, 0.0, 1.0);
    const vec3 c0 = vec3(0.05, 0.08, 0.28);
    const vec3 c1 = vec3(0.10, 0.55, 0.78);
    const vec3 c2 = vec3(0.95, 0.85, 0.20);
    const vec3 c3 = vec3(0.92, 0.15, 0.10);
    if (t < 0.33) return mix(c0, c1, t / 0.33);
    if (t < 0.66) return mix(c1, c2, (t - 0.33) / 0.33);
    return mix(c2, c3, (t - 0.66) / 0.34);
}

// Diverging diagnostic colormap for redshift factor g (red < 1, off-white == 1, blue > 1)
vec3 diagnosticRedshiftColor(float g) {
    if (g <= 0.0) return vec3(0.0);
    const vec3 deepRed = vec3(0.85, 0.08, 0.05);
    const vec3 orange  = vec3(0.95, 0.50, 0.12);
    const vec3 neutral = vec3(0.92, 0.92, 0.92);
    const vec3 cyan    = vec3(0.20, 0.80, 0.98);
    const vec3 blue    = vec3(0.12, 0.35, 1.00);
    if (g < 1.0) {
        float t = clamp((g - 0.3) / 0.7, 0.0, 1.0);
        return (t < 0.5) ? mix(deepRed, orange, t * 2.0) : mix(orange, neutral, (t - 0.5) * 2.0);
    } else {
        float t = clamp((g - 1.0) / 0.8, 0.0, 1.0);
        return (t < 0.5) ? mix(neutral, cyan, t * 2.0) : mix(cyan, blue, (t - 0.5) * 2.0);
    }
}

void applyObserverAberration(vec3 nObs, vec3 beta, out vec3 outNZamo, out float outGCam) {
    float beta2 = dot(beta, beta);
    if (beta2 < 1e-10) {
        outNZamo = nObs;
        outGCam = 1.0;
        return;
    }
    float bMag = min(sqrt(beta2), 0.9999);
    beta2 = bMag * bMag;
    vec3 bHat = beta / sqrt(dot(beta, beta));
    float gamma = inversesqrt(1.0 - beta2);
    float cObs = dot(bHat, nObs);
    vec3 nPerp = nObs - bHat * cObs;
    float denom = max(1e-5, 1.0 - bMag * cObs);

    outNZamo = normalize(bHat * ((cObs - bMag) / denom) + nPerp / (gamma * denom));
    outGCam = 1.0 / (gamma * denom);
}

vec3 acesFilmic(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 linearToSrgb(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 low = c * 12.92;
    vec3 high = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(low, high, greaterThan(c, vec3(0.0031308)));
}
