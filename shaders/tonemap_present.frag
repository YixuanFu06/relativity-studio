#version 460 core

#include "common.glsl"

in vec2 vUv;
out vec4 FragColor;

layout(binding = 0) uniform sampler2D uHdrTex;
layout(binding = 1) uniform sampler2D uBloomTex;

void main() {
    vec3 hdr = texture(uHdrTex, vUv).rgb;

    if (uModeFlags.y != 0) {
        // Diagnostic views bypass exposure/ACES to preserve calibrated color mapping
        FragColor = vec4(clamp(hdr, 0.0, 1.0), 1.0);
        return;
    }

    vec3 bloom = texture(uBloomTex, vUv).rgb;
    vec3 hdrTotal = hdr + uBloomParams.x * bloom;
    vec3 exposed = hdrTotal * uPostParams.x;
    vec3 mapped = (uModeFlags.z == 1) ? acesFilmic(exposed) : clamp(exposed, 0.0, 1.0);
    // [RESTORED-D7] Desktop exact IEC linearToSrgb
    vec3 srgb = linearToSrgb(mapped);
    FragColor = vec4(srgb, 1.0);
}
