// Spacetime metric geodesic equations (Schwarzschild & Morris-Thorne Wormhole)

// Schwarzschild null geodesic acceleration:
// dx/dl = v,  dv/dl = -3 * M * |x x v|^2 / r^5 * x
vec3 schwarzschildAccel(vec3 pos, vec3 vel, float M) {
    float r2 = dot(pos, pos);
    float r = sqrt(r2);
    vec3 h = cross(pos, vel);
    float h2 = dot(h, h);
    float r5 = max(r2 * r2 * r, 1e-12);
    return pos * (-3.0 * M * h2 / r5);
}

// Morris-Thorne / Ellis traversable wormhole derivatives:
// state = vec3(l, vl, phi)
// ds^2 = -dt^2 + dl^2 + (b0^2 + l^2) dOmega^2
vec3 wormholeDeriv(vec3 state, float b, float b0) {
    float l = state.x;
    float vl = state.y;
    float r2 = max(b0 * b0 + l * l, 1e-8);
    float b2 = b * b;
    return vec3(
        vl,
        (b2 * l) / (r2 * r2),
        b / r2
    );
}
