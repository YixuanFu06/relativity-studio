// Environment skybox sampling and analytical equatorial accretion disk shading

vec3 sampleUniverseSkybox(vec3 dir, bool universeB) {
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
    return radiance;
}

// Approximate Planck blackbody RGB tint for M2 analytical disk (full 380-780nm CIE pipeline added in M3)
vec3 approxBlackbodyTint(float tempK) {
    float t = clamp((tempK - 1800.0) / 8500.0, 0.0, 1.0);
    vec3 cool = vec3(1.15, 0.36, 0.08);
    vec3 mid  = vec3(1.10, 0.78, 0.48);
    vec3 hot  = vec3(0.75, 0.88, 1.20);
    return (t < 0.5) ? mix(cool, mid, t * 2.0) : mix(mid, hot, (t - 0.5) * 2.0);
}

vec4 shadePlanarDisk(vec3 hitPos, float innerR, float outerR, float baseTemp, float brightness) {
    float r = length(hitPos.xz);
    if (r < innerR || r > outerR) return vec4(0.0);

    // Smooth inner ISCO boundary and outer falloff
    float innerEdge = smoothstep(innerR, innerR + 0.45, r);
    float outerEdge = 1.0 - smoothstep(outerR - 3.0, outerR, r);

    // Radial temperature falloff (Novikov-Thorne inspired profile)
    float rNorm = max(r / innerR, 1.0001);
    float tempProfile = pow(rNorm, -0.75) * pow(max(1.0 - sqrt(1.0 / rNorm), 0.0), 0.25);
    float localTemp = baseTemp * clamp(tempProfile * 2.1, 0.15, 1.5);

    // Subtle azimuthal spiral plasma filaments to reveal gravitational lensing warp clearly
    float angle = atan(hitPos.z, hitPos.x);
    float spiral1 = 0.5 + 0.5 * sin(r * 2.8 - angle * 3.0);
    float spiral2 = 0.5 + 0.5 * cos(r * 5.4 + angle * 2.0);
    float ringMod = 0.68 + 0.32 * mix(spiral1, spiral2, 0.45);

    float radialFalloff = pow(rNorm, -1.65);
    float alpha = clamp(innerEdge * outerEdge * (0.78 + 0.22 * ringMod), 0.0, 0.98);
    vec3 emission = approxBlackbodyTint(localTemp) * (brightness * radialFalloff * ringMod * alpha);
    return vec4(emission, alpha);
}
