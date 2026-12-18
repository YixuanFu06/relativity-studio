// Spacetime metric geodesic equations (Schwarzschild, Morris-Thorne Wormhole, Kerr)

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

// ============================================================================
// Kerr Metric Boyer-Lindquist Singularity-Free S^2-Carter Formulation
// Spin axis: +Y. Integrates (r, vr, u in S^2, w = du/dsigma, phiDrag).
// ============================================================================

struct KerrConstants {
    float M;
    float a;
    float E;
    float Lz;
    float Q;
    float K;
};

struct KerrState {
    float r;
    float vr;
    vec3  u;
    vec3  w;
    float phiDrag;
};

vec3 rotateAroundY(vec3 v, float phiDrag) {
    float c = cos(phiDrag);
    float s = sin(phiDrag);
    return vec3(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

vec3 kerrStateToCartesian(float r, vec3 u, float phiDrag, float a) {
    vec3 ur = rotateAroundY(u, phiDrag);
    float rho = sqrt(r * r + a * a);
    return vec3(rho * ur.x, r * ur.y, rho * ur.z);
}

vec3 kerrCartesianDir(KerrState s, KerrState d, float a) {
    float rho = sqrt(s.r * s.r + a * a);
    float dRho = (s.r / rho) * d.r;
    vec3 ur = rotateAroundY(s.u, s.phiDrag);
    vec3 wr = rotateAroundY(d.u, s.phiDrag);
    vec3 duTrue = vec3(wr.x + d.phiDrag * ur.z, wr.y, wr.z - d.phiDrag * ur.x);

    return normalize(vec3(
        dRho * ur.x + rho * duTrue.x,
        d.r * ur.y + s.r * duTrue.y,
        dRho * ur.z + rho * duTrue.z
    ));
}

void cartesianToKerr(vec3 pos, float a, out float outR, out float outMu, out float outPhi) {
    float r2Euclid = dot(pos, pos);
    float a2 = a * a;
    float s = r2Euclid - a2;
    float disc = sqrt(max(s * s + 4.0 * a2 * pos.y * pos.y, 0.0));
    outR = sqrt(max((s + disc) * 0.5, 1e-8));
    outMu = clamp(pos.y / outR, -1.0, 1.0);
    outPhi = atan(-pos.z, pos.x);
}

void initKerrRay(vec3 camPos, vec3 localZamoDir, float M, float a,
                 out KerrState outState, out KerrConstants outConst) {
    float r0, mu0, phi0;
    cartesianToKerr(camPos, a, r0, mu0, phi0);
    float sinTheta = sqrt(max(1.0 - mu0 * mu0, 0.0));
    // Compute azimuthal basis algebraically instead of cos/sin(atan(-z, x)) to avoid GPU atan2 octant discontinuities on per-pixel leapfrog entry positions
    float rhoXZ = length(camPos.xz);
    float cosPhi = (rhoXZ > 1e-7) ? (camPos.x / rhoXZ) : 1.0;
    float sinPhi = (rhoXZ > 1e-7) ? (-camPos.z / rhoXZ) : 0.0;

    vec3 er     = vec3(sinTheta * cosPhi, mu0, -sinTheta * sinPhi);
    vec3 etheta = vec3(mu0 * cosPhi, -sinTheta, -mu0 * sinPhi);
    vec3 ephi   = vec3(-sinPhi, 0.0, -cosPhi);

    float nr     = dot(localZamoDir, er);
    float ntheta = dot(localZamoDir, etheta);
    float nphi   = dot(localZamoDir, ephi);

    float r2 = r0 * r0;
    float a2 = a * a;
    float sin2 = max(1.0 - mu0 * mu0, 0.0);
    float Sigma = r2 + a2 * mu0 * mu0;
    float Delta = max(r2 - 2.0 * M * r0 + a2, 1e-6);
    float r2a2 = r2 + a2;
    float A = r2a2 * r2a2 - a2 * Delta * sin2;

    float alpha = sqrt((Sigma * Delta) / A);
    float omega = (2.0 * M * a * r0) / A;
    float ePsi  = sqrt(A / Sigma) * sinTheta;

    float Lz = -ePsi * nphi;
    float E  = alpha + omega * Lz;
    float vr0 = sqrt(Sigma * Delta) * nr;
    float pTheta0 = -sqrt(Sigma) * ntheta;

    // Singularity-free Q without dividing by sin^2(theta)
    float Q = pTheta0 * pTheta0 + mu0 * mu0 * ((A / Sigma) * nphi * nphi - a2 * E * E);
    float K = Q + (Lz - a * E) * (Lz - a * E);

    vec3 w0 = etheta * (sqrt(Sigma) * ntheta) + ephi * (sqrt(A / Sigma) * nphi);

    outState = KerrState(r0, vr0, er, w0, 0.0);
    outConst = KerrConstants(M, a, E, Lz, Q, K);
}

KerrState kerrRhs(KerrState s, KerrConstants c) {
    float r2 = s.r * s.r;
    float a2 = c.a * c.a;
    float uy = s.u.y;
    float Sigma = max(r2 + a2 * uy * uy, 1e-6);
    float Delta = r2 - 2.0 * c.M * s.r + a2;
    float deltaSafe = (Delta >= 0.0) ? max(Delta, 1e-4) : min(Delta, -1e-4);
    float P = (r2 + a2) * c.E - c.a * c.Lz;

    float dvr = (2.0 * s.r * c.E * P - (s.r - c.M) * c.K) / Sigma;

    float w2 = dot(s.w, s.w);
    float ae2 = a2 * c.E * c.E;
    float coeff = -(w2 + ae2 * uy * uy);
    vec3 dw = vec3(
        (coeff * s.u.x) / Sigma,
        (coeff * uy + ae2 * uy) / Sigma,
        (coeff * s.u.z) / Sigma
    );

    // Cancellation-free frame-dragging rate: -(a*P/Delta - a*E) / Sigma == -(2*M*a*r*E - a^2*Lz) / (Delta*Sigma)
    float dPhiDrag = -(2.0 * c.M * c.a * s.r * c.E - a2 * c.Lz) / (deltaSafe * Sigma);
    return KerrState(s.vr / Sigma, dvr, s.w / Sigma, dw, dPhiDrag);
}

float computeKeplerianOmega(float r, float M, float a) {
    float sqrtM = sqrt(max(M, 1e-6));
    float r32 = pow(max(r, 1e-4), 1.5);
    return sqrtM / max(r32 + a * sqrtM, 1e-5);
}

float computeKeplerianRedshift(float r, float M, float a, float E_phys, float Lz_phys, float gCam) {
    float sqrtM = sqrt(max(M, 1e-6));
    float r32 = pow(max(r, 1e-4), 1.5);
    float omegaK = computeKeplerianOmega(r, M, a);
    float sqrtMOverR3 = sqrtM / max(r32, 1e-5);
    float denomUt = sqrt(max(1.0 - 3.0 * M / r + 2.0 * a * sqrtMOverR3, 0.05));
    float ut = (1.0 + a * sqrtMOverR3) / denomUt;
    return gCam / (ut * max(E_phys - omegaK * Lz_phys, 0.05));
}
