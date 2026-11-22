// Environment skybox sampling, spectral CIE blackbody pipeline, and accretion disk shading

vec3 sampleBlackbodyLut(float tempK) {
    const float minT = 800.0;
    const float maxT = 40000.0;
    float tClamped = clamp(tempK, minT, maxT);
    float u = log(tClamped / minT) / log(maxT / minT);
    return texture(uBlackbodyLutTex, vec2(u, 0.5)).rgb;
}

vec3 cie1931XyzFit(float lambdaNm) {
    float tx1 = (lambdaNm - 442.0) * ((lambdaNm < 442.0) ? 0.0624 : 0.0374);
    float tx2 = (lambdaNm - 599.8) * ((lambdaNm < 599.8) ? 0.0264 : 0.0323);
    float tx3 = (lambdaNm - 501.1) * ((lambdaNm < 501.1) ? 0.0490 : 0.0382);
    float x = 0.362 * exp(-0.5 * tx1 * tx1)
            + 1.056 * exp(-0.5 * tx2 * tx2)
            - 0.065 * exp(-0.5 * tx3 * tx3);

    float ty1 = (lambdaNm - 568.8) * ((lambdaNm < 568.8) ? 0.0213 : 0.0247);
    float ty2 = (lambdaNm - 530.9) * ((lambdaNm < 530.9) ? 0.0613 : 0.0322);
    float y = 0.821 * exp(-0.5 * ty1 * ty1)
            + 0.286 * exp(-0.5 * ty2 * ty2);

    float tz1 = (lambdaNm - 437.0) * ((lambdaNm < 437.0) ? 0.0845 : 0.0278);
    float tz2 = (lambdaNm - 459.0) * ((lambdaNm < 459.0) ? 0.0385 : 0.0725);
    float z = 1.217 * exp(-0.5 * tz1 * tz1)
            + 0.681 * exp(-0.5 * tz2 * tz2);

    return vec3(x, y, z);
}

vec3 integrateBlackbodyDirect(float tempK) {
    float T = clamp(tempK, 500.0, 100000.0);
    const float c2 = 1.438776877e7;
    const int kBins = 32;
    const float dLambda = 400.0 / float(kBins);

    vec3 xyz = vec3(0.0);
    for (int i = 0; i < kBins; ++i) {
        float lambda = 380.0 + (float(i) + 0.5) * dLambda;
        float lambdaUm = lambda * 1e-3;
        float lambdaUm5 = lambdaUm * lambdaUm * lambdaUm * lambdaUm * lambdaUm;
        float expo = min(c2 / (lambda * T), 80.0);
        float planck = 1.0 / (lambdaUm5 * (exp(expo) - 1.0));
        xyz += cie1931XyzFit(lambda) * (planck * dLambda);
    }

    vec3 rgb = vec3(
         3.2404542 * xyz.x - 1.5371385 * xyz.y - 0.4985314 * xyz.z,
        -0.9692660 * xyz.x + 1.8760108 * xyz.y + 0.0415560 * xyz.z,
         0.0556434 * xyz.x - 0.2040259 * xyz.y + 1.0572252 * xyz.z
    );
    rgb = max(rgb, vec3(0.0));
    float peak = max(max(rgb.r, rgb.g), max(rgb.b, 1e-12));
    return rgb / peak;
}

vec3 approxBlackbodyTint(float tempK) {
    float t = clamp((tempK - 1800.0) / 8500.0, 0.0, 1.0);
    vec3 cool = vec3(1.15, 0.36, 0.08);
    vec3 mid  = vec3(1.10, 0.78, 0.48);
    vec3 hot  = vec3(0.75, 0.88, 1.20);
    return (t < 0.5) ? mix(cool, mid, t * 2.0) : mix(mid, hot, (t - 0.5) * 2.0);
}

vec3 sampleUniverseSkybox(vec3 dir, bool universeB, float gCam) {
    vec3 radiance = vec3(0.0);
    if (universeB) {
        vec2 skyUv = equirectangularUv(dir);
        radiance = texture(uSkyboxBTex, skyUv).rgb * uPostParams.z;
    } else if (uModeFlags.x == 1) {
        vec2 skyUv = equirectangularUv(dir);
        radiance = texture(uSkyboxTex, skyUv).rgb * uPostParams.z;
    } else {
        radiance = proceduralHdrSkybox(dir, uPostParams.z);
    }
    radiance = overlayCelestialGrid(radiance, dir, uPostParams.y);

    if (uRelativityFlags.z != 0 && dot(uCamBetaPad.xyz, uCamBetaPad.xyz) > 1e-8) {
        vec3 baseWhite = max(sampleBlackbodyLut(6500.0), vec3(1e-4));
        vec3 shiftedTint = sampleBlackbodyLut(6500.0 * gCam) / baseWhite;
        float g4 = clamp(gCam * gCam * gCam * gCam, 0.02, 40.0);
        radiance *= shiftedTint * g4;
    }
    return radiance;
}

vec4 shadePlanarDisk(vec3 hitPos, float rDisk, float innerR, float outerR, float baseTemp, float brightness, float gFactor) {
    float r = rDisk;
    if (r < innerR || r > outerR) return vec4(0.0);

    float innerEdge = smoothstep(innerR, innerR + 0.45, r);
    float outerEdge = 1.0 - smoothstep(outerR - 3.0, outerR, r);

    float rNorm = max(r / innerR, 1.0001);
    float tempProfile = pow(rNorm, -0.75) * pow(max(1.0 - sqrt(1.0 / rNorm), 0.0), 0.25);
    float localTemp = baseTemp * clamp(tempProfile * 2.1, 0.15, 1.5);

    float angle = atan(hitPos.z, hitPos.x);
    float spiral1 = 0.5 + 0.5 * sin(r * 2.8 - angle * 3.0);
    float spiral2 = 0.5 + 0.5 * cos(r * 5.4 + angle * 2.0);
    float ringMod = 0.68 + 0.32 * mix(spiral1, spiral2, 0.45);

    float radialFalloff = pow(rNorm, -1.65);
    float alpha = clamp(innerEdge * outerEdge * (0.78 + 0.22 * ringMod), 0.0, 0.98);

    bool beamingOn = (uRelativityFlags.x != 0);
    int spectralMode = uRelativityFlags.y;
    float gEff = beamingOn ? clamp(gFactor, 0.15, 3.0) : 1.0;
    float g4 = gEff * gEff * gEff * gEff;

    vec3 color;
    if (spectralMode == 0) {
        color = approxBlackbodyTint(localTemp);
    } else if (spectralMode == 1) {
        color = sampleBlackbodyLut(localTemp * gEff);
    } else {
        color = integrateBlackbodyDirect(localTemp * gEff);
    }

    vec3 emission = color * (brightness * radialFalloff * ringMod * alpha * g4);
    return vec4(emission, alpha);
}

float queryOccupancySafeDist(vec3 pos) {
    vec3 boxExt = vec3(uAccelParams.y, uAccelParams.z, uAccelParams.y);
    vec3 dOut = max(abs(pos) - boxExt, vec3(0.0));
    if (dOut.x > 0.0 || dOut.y > 0.0 || dOut.z > 0.0) {
        return length(dOut);
    }
    vec3 gridUv = (pos / boxExt) * 0.5 + 0.5;
    float dCells = texture(uOccupancyGridTex, gridUv).r * 255.0;
    if (dCells < 0.5) {
        return 0.0;
    }
    return max(0.0, (dCells - 1.0) * uAccelParams.w);
}

bool isPointOccupied(vec3 pos) {
    vec3 boxExt = vec3(uAccelParams.y, uAccelParams.z, uAccelParams.y);
    if (abs(pos.x) > boxExt.x || abs(pos.y) > boxExt.y || abs(pos.z) > boxExt.z) {
        return false;
    }
    vec3 gridUv = (pos / boxExt) * 0.5 + 0.5;
    return (texture(uOccupancyGridTex, gridUv).r * 255.0) < 0.5;
}

float volumetricStepSize() {
    return clamp(min(uVolumeParams.w, max(0.35 * uVolumeParams.x, 0.03)), 0.03, 0.50);
}

void integrateVolumetricSegment(vec3 p0,
                                vec3 p1,
                                float M,
                                float a,
                                float E_phys,
                                float Lz_phys,
                                float gCam,
                                inout vec3 accumDisk,
                                inout float transmittance,
                                inout float gWeightSum,
                                inout float gWeightedAccum) {
    float segLen = length(p1 - p0);
    if (segLen <= 1e-6 || transmittance <= 0.005) return;

    float H = max(uVolumeParams.x, 0.02);
    float maxVert = 3.1 * H;
    if (min(p0.y, p1.y) > maxVert || max(p0.y, p1.y) < -maxVert) return;

    float volStep = volumetricStepSize();
    int nSub = clamp(int(ceil(segLen / volStep)), 1, 8);
    float subDs = segLen / float(nSub);

    float innerR = uDiskParams.x;
    float outerR = uDiskParams.y;
    float baseTemp = uDiskParams.z;
    float brightness = uDiskParams.w;
    bool beamingOn = (uRelativityFlags.x != 0);
    int spectralMode = uRelativityFlags.y;
    vec3 volBoxExt = vec3(uAccelParams.y, uAccelParams.z, uAccelParams.y);

    for (int s = 0; s < nSub; ++s) {
        if (transmittance <= 0.005) break;
        float t = (float(s) + 0.5) / float(nSub);
        vec3 p = mix(p0, p1, t);

        float absY = abs(p.y);
        if (absY > maxVert) continue;

        float rCyl = length(p.xz);
        if (rCyl < innerR || rCyl > outerR) continue;

        float innerEdge = smoothstep(innerR, innerR + 0.45, rCyl);
        float outerEdge = 1.0 - smoothstep(outerR - 3.0, outerR, rCyl);
        float rNorm = max(rCyl / max(innerR, 1e-4), 1.0001);
        float radialDensity = innerEdge * outerEdge * pow(rNorm, -1.15);
        if (radialDensity <= 1e-5) continue;

        float yNorm = absY / H;
        float vertCutoff = 1.0 - smoothstep(2.6, 3.1, yNorm);
        float vertProfile = (0.39894228 / H) * exp(-0.5 * yNorm * yNorm) * vertCutoff;

        vec3 volUv = clamp((p / volBoxExt) * 0.5 + 0.5, vec3(0.0), vec3(1.0));
        float turbSample = texture(uVolumeDensityTex, volUv).r;
        float turbMod = mix(1.0, 0.15 + 1.45 * turbSample, uVolumeParams.z);

        float rho = radialDensity * vertProfile * turbMod;
        if (rho <= 1e-5) continue;

        float gDisk = computeKeplerianRedshift(max(rCyl, innerR * 0.5), M, a, E_phys, Lz_phys, gCam);
        float gEff = beamingOn ? clamp(gDisk, 0.15, 3.0) : 1.0;
        float g4 = gEff * gEff * gEff * gEff;

        float tempProfile = pow(rNorm, -0.75) * pow(max(1.0 - sqrt(1.0 / rNorm), 0.0), 0.25);
        float localTemp = baseTemp * clamp(tempProfile * 2.1, 0.15, 1.5);

        vec3 color;
        if (spectralMode == 0) {
            color = approxBlackbodyTint(localTemp);
        } else if (spectralMode == 1) {
            color = sampleBlackbodyLut(localTemp * gEff);
        } else {
            color = integrateBlackbodyDirect(localTemp * gEff);
        }

        float dTau = uVolumeParams.y * rho * (subDs / max(gEff, 0.2));
        float stepTrans = exp(-dTau);
        float stepAlpha = 1.0 - stepTrans;
        vec3 sourceObs = color * (brightness * pow(rNorm, -1.45) * g4);

        accumDisk += transmittance * stepAlpha * sourceObs;
        float wG = transmittance * stepAlpha;
        gWeightSum += wG;
        gWeightedAccum += wG * gDisk;
        transmittance *= stepTrans;
    }
}
