// Geodesic numerical integrators: RK4 Fixed & Cash-Karp 4(5) Adaptive + Early Termination

struct TraceResult {
    int outcome;     // 0 = Escaped Universe A, 1 = Trapped (Horizon), 2 = Escaped Universe B
    vec3 finalDir;
    vec3 accumDisk;
    float transmittance;
    float primaryG;
    uint steps;
};

void rk4SchwarzschildStep(inout vec3 pos, inout vec3 vel, float M, float h) {
    vec3 k1x = vel;
    vec3 k1v = schwarzschildAccel(pos, vel, M);

    vec3 p2 = pos + k1x * (0.5 * h);
    vec3 v2 = vel + k1v * (0.5 * h);
    vec3 k2x = v2;
    vec3 k2v = schwarzschildAccel(p2, v2, M);

    vec3 p3 = pos + k2x * (0.5 * h);
    vec3 v3 = vel + k2v * (0.5 * h);
    vec3 k3x = v3;
    vec3 k3v = schwarzschildAccel(p3, v3, M);

    vec3 p4 = pos + k3x * h;
    vec3 v4 = vel + k3v * h;
    vec3 k4x = v4;
    vec3 k4v = schwarzschildAccel(p4, v4, M);

    pos += (k1x + 2.0 * k2x + 2.0 * k3x + k4x) * (h / 6.0);
    vel += (k1v + 2.0 * k2v + 2.0 * k3v + k4v) * (h / 6.0);
}

void cashKarpSchwarzschildStep(vec3 pos, vec3 vel, float M, float h,
                               out vec3 outPos5, out vec3 outVel5, out float outRelErr) {
    vec3 k1x = vel;
    vec3 k1v = schwarzschildAccel(pos, vel, M);

    vec3 p2 = pos + h * (0.2 * k1x);
    vec3 v2 = vel + h * (0.2 * k1v);
    vec3 k2x = v2;
    vec3 k2v = schwarzschildAccel(p2, v2, M);

    vec3 p3 = pos + h * ((3.0 / 40.0) * k1x + (9.0 / 40.0) * k2x);
    vec3 v3 = vel + h * ((3.0 / 40.0) * k1v + (9.0 / 40.0) * k2v);
    vec3 k3x = v3;
    vec3 k3v = schwarzschildAccel(p3, v3, M);

    vec3 p4 = pos + h * (0.3 * k1x - 0.9 * k2x + 1.2 * k3x);
    vec3 v4 = vel + h * (0.3 * k1v - 0.9 * k2v + 1.2 * k3v);
    vec3 k4x = v4;
    vec3 k4v = schwarzschildAccel(p4, v4, M);

    vec3 p5 = pos + h * ((-11.0 / 54.0) * k1x + 2.5 * k2x - (70.0 / 27.0) * k3x + (35.0 / 27.0) * k4x);
    vec3 v5 = vel + h * ((-11.0 / 54.0) * k1v + 2.5 * k2v - (70.0 / 27.0) * k3v + (35.0 / 27.0) * k4v);
    vec3 k5x = v5;
    vec3 k5v = schwarzschildAccel(p5, v5, M);

    vec3 p6 = pos + h * ((1631.0 / 55296.0) * k1x + (175.0 / 512.0) * k2x + (575.0 / 13824.0) * k3x
                       + (44275.0 / 110592.0) * k4x + (253.0 / 4096.0) * k5x);
    vec3 v6 = vel + h * ((1631.0 / 55296.0) * k1v + (175.0 / 512.0) * k2v + (575.0 / 13824.0) * k3v
                       + (44275.0 / 110592.0) * k4v + (253.0 / 4096.0) * k5v);
    vec3 k6x = v6;
    vec3 k6v = schwarzschildAccel(p6, v6, M);

    outPos5 = pos + h * ((37.0 / 378.0) * k1x + (250.0 / 621.0) * k3x + (125.0 / 594.0) * k4x + (512.0 / 1771.0) * k6x);
    outVel5 = vel + h * ((37.0 / 378.0) * k1v + (250.0 / 621.0) * k3v + (125.0 / 594.0) * k4v + (512.0 / 1771.0) * k6v);

    vec3 pos4 = pos + h * ((2825.0 / 27648.0) * k1x + (18575.0 / 48384.0) * k3x + (13525.0 / 55296.0) * k4x
                         + (277.0 / 14336.0) * k5x + 0.25 * k6x);
    vec3 vel4 = vel + h * ((2825.0 / 27648.0) * k1v + (18575.0 / 48384.0) * k3v + (13525.0 / 55296.0) * k4v
                         + (277.0 / 14336.0) * k5v + 0.25 * k6v);

    float posScale = max(1.0, length(outPos5));
    float velScale = max(1.0, length(outVel5));
    outRelErr = max(length(outPos5 - pos4) / posScale, length(outVel5 - vel4) / velScale);
}

TraceResult traceSchwarzschild(vec3 camPos, vec3 localSkyDir, float gCam) {
    TraceResult res;
    res.outcome = 0;
    res.finalDir = localSkyDir;
    res.accumDisk = vec3(0.0);
    res.transmittance = 1.0;
    res.primaryG = gCam;
    res.steps = 0u;

    float M = max(uMetricParams.x, 1e-4);
    float rs = 2.0 * M;
    float escapeR = max(uMetricParams.z, length(camPos) + 5.0);
    int maxSteps = max(uMetricConfig.z, 1);
    bool adaptive = (uMetricConfig.y == 1);
    bool diskEnabled = (uMetricConfig.w != 0);

    float r0 = length(camPos);
    if (r0 <= rs * 1.0005) {
        res.outcome = 1;
        res.primaryG = 0.0;
        return res;
    }

    vec3 er = camPos / r0;
    float nPar = dot(localSkyDir, er);
    vec3 vPar = er * nPar;
    vec3 vPerp = localSkyDir - vPar;
    float ePhys = sqrt(max(1.0 - rs / r0, 0.0));
    vec3 pos = camPos;
    vec3 vel = vPar * ePhys + vPerp;

    float fixedH = max(uSolverParams.x, 1e-4);
    float tol = max(uSolverParams.y, 1e-7);
    float minH = max(uSolverParams.z, 1e-5);
    float maxH = max(uSolverParams.w, minH);
    float h = adaptive ? clamp(0.10 * (r0 / M), minH, maxH) : fixedH;
    bool recordedDiskG = false;

    for (int i = 0; i < maxSteps; ++i) {
        float r = length(pos);
        if (r <= rs * 1.0005) {
            res.outcome = 1;
            if (!recordedDiskG) res.primaryG = 0.0;
            res.steps = uint(i);
            return res;
        }
        if (r >= escapeR && dot(pos, vel) > 0.0) {
            res.outcome = 0;
            res.finalDir = normalize(vel);
            res.steps = uint(i);
            return res;
        }

        vec3 prevPos = pos;

        if (!adaptive) {
            rk4SchwarzschildStep(pos, vel, M, fixedH);
        } else {
            vec3 nextP = pos;
            vec3 nextV = vel;
            float err = 0.0;
            float stepCap = (diskEnabled && abs(pos.y) < 2.0 && r < uDiskParams.y + 2.0) ? min(maxH, 0.45) : maxH;
            h = min(h, stepCap);
            for (int attempt = 0; attempt < 5; ++attempt) {
                cashKarpSchwarzschildStep(pos, vel, M, h, nextP, nextV, err);
                float ratio = err / tol;
                if (ratio <= 1.0 || h <= minH) {
                    pos = nextP;
                    vel = nextV;
                    float factor = (ratio > 1e-10) ? (0.9 * pow(ratio, -0.2)) : 2.0;
                    h = clamp(h * clamp(factor, 0.25, 2.2), minH, maxH);
                    break;
                }
                float shrink = max(0.2, 0.9 * pow(ratio, -0.25));
                h = max(minH, h * shrink);
            }
        }

        res.steps = uint(i + 1);

        if (diskEnabled && ((prevPos.y > 0.0 && pos.y <= 0.0) || (prevPos.y < 0.0 && pos.y >= 0.0))) {
            float denom = abs(prevPos.y - pos.y);
            float t = (denom > 1e-8) ? (abs(prevPos.y) / denom) : 0.5;
            vec3 crossPos = mix(prevPos, pos, clamp(t, 0.0, 1.0));
            float rDisk = length(crossPos.xz);
            float lzPhys = crossPos.x * vel.z - crossPos.z * vel.x;
            float gDisk = computeKeplerianRedshift(rDisk, M, 0.0, ePhys, lzPhys, gCam);
            vec4 diskSample = shadePlanarDisk(crossPos, rDisk, uDiskParams.x, uDiskParams.y, uDiskParams.z, uDiskParams.w, gDisk);
            if (diskSample.a > 0.0) {
                if (!recordedDiskG) {
                    res.primaryG = gDisk;
                    recordedDiskG = true;
                }
                res.accumDisk += res.transmittance * diskSample.rgb;
                res.transmittance *= (1.0 - diskSample.a);
                if (res.transmittance < 0.01) {
                    res.outcome = 1;
                    return res;
                }
            }
        }
    }

    res.outcome = (length(pos) <= rs * 1.25) ? 1 : 0;
    if (res.outcome == 1 && !recordedDiskG) res.primaryG = 0.0;
    res.finalDir = normalize(vel);
    return res;
}

vec3 rk4WormholeStep(vec3 s, float b, float b0, float h) {
    vec3 k1 = wormholeDeriv(s, b, b0);
    vec3 k2 = wormholeDeriv(s + 0.5 * h * k1, b, b0);
    vec3 k3 = wormholeDeriv(s + 0.5 * h * k2, b, b0);
    vec3 k4 = wormholeDeriv(s + h * k3, b, b0);
    return s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
}

void cashKarpWormholeStep(vec3 s, float b, float b0, float h, out vec3 out5, out float outRelErr) {
    vec3 k1 = wormholeDeriv(s, b, b0);
    vec3 k2 = wormholeDeriv(s + h * (0.2 * k1), b, b0);
    vec3 k3 = wormholeDeriv(s + h * ((3.0 / 40.0) * k1 + (9.0 / 40.0) * k2), b, b0);
    vec3 k4 = wormholeDeriv(s + h * (0.3 * k1 - 0.9 * k2 + 1.2 * k3), b, b0);
    vec3 k5 = wormholeDeriv(s + h * ((-11.0 / 54.0) * k1 + 2.5 * k2 - (70.0 / 27.0) * k3 + (35.0 / 27.0) * k4), b, b0);
    vec3 k6 = wormholeDeriv(s + h * ((1631.0 / 55296.0) * k1 + (175.0 / 512.0) * k2 + (575.0 / 13824.0) * k3
                                   + (44275.0 / 110592.0) * k4 + (253.0 / 4096.0) * k5), b, b0);

    out5 = s + h * ((37.0 / 378.0) * k1 + (250.0 / 621.0) * k3 + (125.0 / 594.0) * k4 + (512.0 / 1771.0) * k6);
    vec3 y4 = s + h * ((2825.0 / 27648.0) * k1 + (18575.0 / 48384.0) * k3 + (13525.0 / 55296.0) * k4
                     + (277.0 / 14336.0) * k5 + 0.25 * k6);

    float dl = abs(out5.x - y4.x) / max(1.0, abs(out5.x));
    float dvl = abs(out5.y - y4.y);
    float dphi = abs(out5.z - y4.z);
    outRelErr = max(dl, max(dvl, dphi));
}

TraceResult traceWormhole(vec3 camPos, vec3 localSkyDir, float gCam) {
    TraceResult res;
    res.outcome = 0;
    res.finalDir = localSkyDir;
    res.accumDisk = vec3(0.0);
    res.transmittance = 1.0;
    res.primaryG = gCam;
    res.steps = 0u;

    float b0 = max(uMetricParams.y, 1e-3);
    float escapeR = max(uMetricParams.z, length(camPos) + 5.0);
    int maxSteps = max(uMetricConfig.z, 1);
    bool adaptive = (uMetricConfig.y == 1);

    float l0 = max(length(camPos), 1e-3);
    vec3 e1 = camPos / l0;
    float nr = dot(localSkyDir, e1);
    vec3 nPerp = localSkyDir - e1 * nr;
    float nt = length(nPerp);
    vec3 e2 = (nt > 1e-7) ? (nPerp / nt) : normalize(cross(e1, abs(e1.y) < 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0)));

    float b = sqrt(b0 * b0 + l0 * l0) * nt;
    vec3 s = vec3(l0, nr, 0.0);

    float fixedH = max(uSolverParams.x, 1e-4);
    float tol = max(uSolverParams.y, 1e-7);
    float minH = max(uSolverParams.z, 1e-5);
    float maxH = max(uSolverParams.w, minH);
    float h = adaptive ? clamp(0.25, minH, maxH) : fixedH;

    for (int i = 0; i < maxSteps; ++i) {
        if (abs(s.x) >= escapeR && s.x * s.y > 0.0) {
            float tailPhi = b / abs(s.x);
            float finalPhi = s.z + tailPhi;
            vec3 u = e1 * cos(finalPhi) + e2 * sin(finalPhi);
            res.outcome = (s.x >= 0.0) ? 0 : 2;
            res.finalDir = normalize((s.x >= 0.0) ? u : -u);
            res.steps = uint(i);
            return res;
        }

        if (!adaptive) {
            s = rk4WormholeStep(s, b, b0, fixedH);
        } else {
            vec3 nextS = s;
            float err = 0.0;
            for (int attempt = 0; attempt < 5; ++attempt) {
                cashKarpWormholeStep(s, b, b0, h, nextS, err);
                float ratio = err / tol;
                if (ratio <= 1.0 || h <= minH) {
                    s = nextS;
                    float factor = (ratio > 1e-10) ? (0.9 * pow(ratio, -0.2)) : 2.0;
                    h = clamp(h * clamp(factor, 0.25, 2.2), minH, maxH);
                    break;
                }
                float shrink = max(0.2, 0.9 * pow(ratio, -0.25));
                h = max(minH, h * shrink);
            }
        }
        res.steps = uint(i + 1);
    }

    vec3 u = e1 * cos(s.z) + e2 * sin(s.z);
    res.outcome = (s.x >= 0.0) ? 0 : 2;
    res.finalDir = normalize((s.x >= 0.0) ? u : -u);
    return res;
}

// ============================================================================
// Kerr Integrators (Singularity-Free S^2-Carter RK4 & Cash-Karp Adaptive)
// ============================================================================

KerrState addKerrScaled(KerrState a, KerrState b, float s) {
    return KerrState(a.r + b.r * s, a.vr + b.vr * s, a.u + b.u * s, a.w + b.w * s, a.phiDrag + b.phiDrag * s);
}

void reprojectKerrSphere(inout KerrState s) {
    s.u = normalize(s.u);
    s.w = s.w - s.u * dot(s.u, s.w);
}

void rk4KerrStep(inout KerrState s, KerrConstants c, float h) {
    KerrState k1 = kerrRhs(s, c);
    KerrState k2 = kerrRhs(addKerrScaled(s, k1, 0.5 * h), c);
    KerrState k3 = kerrRhs(addKerrScaled(s, k2, 0.5 * h), c);
    KerrState k4 = kerrRhs(addKerrScaled(s, k3, h), c);
    float w = h / 6.0;
    s.r       += w * (k1.r       + 2.0 * k2.r       + 2.0 * k3.r       + k4.r);
    s.vr      += w * (k1.vr      + 2.0 * k2.vr      + 2.0 * k3.vr      + k4.vr);
    s.u       += w * (k1.u       + 2.0 * k2.u       + 2.0 * k3.u       + k4.u);
    s.w       += w * (k1.w       + 2.0 * k2.w       + 2.0 * k3.w       + k4.w);
    s.phiDrag += w * (k1.phiDrag + 2.0 * k2.phiDrag + 2.0 * k3.phiDrag + k4.phiDrag);
    reprojectKerrSphere(s);
}

void cashKarpKerrStep(KerrState s, KerrConstants c, float h, out KerrState out5, out float outRelErr) {
    KerrState k1 = kerrRhs(s, c);

    KerrState s2 = addKerrScaled(s, k1, 0.2 * h);
    KerrState k2 = kerrRhs(s2, c);

    KerrState s3 = KerrState(
        s.r       + h * ((3.0 / 40.0) * k1.r       + (9.0 / 40.0) * k2.r),
        s.vr      + h * ((3.0 / 40.0) * k1.vr      + (9.0 / 40.0) * k2.vr),
        s.u       + h * ((3.0 / 40.0) * k1.u       + (9.0 / 40.0) * k2.u),
        s.w       + h * ((3.0 / 40.0) * k1.w       + (9.0 / 40.0) * k2.w),
        s.phiDrag + h * ((3.0 / 40.0) * k1.phiDrag + (9.0 / 40.0) * k2.phiDrag)
    );
    KerrState k3 = kerrRhs(s3, c);

    KerrState s4 = KerrState(
        s.r       + h * (0.3 * k1.r       - 0.9 * k2.r       + 1.2 * k3.r),
        s.vr      + h * (0.3 * k1.vr      - 0.9 * k2.vr      + 1.2 * k3.vr),
        s.u       + h * (0.3 * k1.u       - 0.9 * k2.u       + 1.2 * k3.u),
        s.w       + h * (0.3 * k1.w       - 0.9 * k2.w       + 1.2 * k3.w),
        s.phiDrag + h * (0.3 * k1.phiDrag - 0.9 * k2.phiDrag + 1.2 * k3.phiDrag)
    );
    KerrState k4 = kerrRhs(s4, c);

    KerrState s5 = KerrState(
        s.r       + h * ((-11.0 / 54.0) * k1.r       + 2.5 * k2.r       - (70.0 / 27.0) * k3.r       + (35.0 / 27.0) * k4.r),
        s.vr      + h * ((-11.0 / 54.0) * k1.vr      + 2.5 * k2.vr      - (70.0 / 27.0) * k3.vr      + (35.0 / 27.0) * k4.vr),
        s.u       + h * ((-11.0 / 54.0) * k1.u       + 2.5 * k2.u       - (70.0 / 27.0) * k3.u       + (35.0 / 27.0) * k4.u),
        s.w       + h * ((-11.0 / 54.0) * k1.w       + 2.5 * k2.w       - (70.0 / 27.0) * k3.w       + (35.0 / 27.0) * k4.w),
        s.phiDrag + h * ((-11.0 / 54.0) * k1.phiDrag + 2.5 * k2.phiDrag - (70.0 / 27.0) * k3.phiDrag + (35.0 / 27.0) * k4.phiDrag)
    );
    KerrState k5 = kerrRhs(s5, c);

    KerrState s6 = KerrState(
        s.r       + h * ((1631.0 / 55296.0) * k1.r       + (175.0 / 512.0) * k2.r       + (575.0 / 13824.0) * k3.r       + (44275.0 / 110592.0) * k4.r       + (253.0 / 4096.0) * k5.r),
        s.vr      + h * ((1631.0 / 55296.0) * k1.vr      + (175.0 / 512.0) * k2.vr      + (575.0 / 13824.0) * k3.vr      + (44275.0 / 110592.0) * k4.vr      + (253.0 / 4096.0) * k5.vr),
        s.u       + h * ((1631.0 / 55296.0) * k1.u       + (175.0 / 512.0) * k2.u       + (575.0 / 13824.0) * k3.u       + (44275.0 / 110592.0) * k4.u       + (253.0 / 4096.0) * k5.u),
        s.w       + h * ((1631.0 / 55296.0) * k1.w       + (175.0 / 512.0) * k2.w       + (575.0 / 13824.0) * k3.w       + (44275.0 / 110592.0) * k4.w       + (253.0 / 4096.0) * k5.w),
        s.phiDrag + h * ((1631.0 / 55296.0) * k1.phiDrag + (175.0 / 512.0) * k2.phiDrag + (575.0 / 13824.0) * k3.phiDrag + (44275.0 / 110592.0) * k4.phiDrag + (253.0 / 4096.0) * k5.phiDrag)
    );
    KerrState k6 = kerrRhs(s6, c);

    out5 = KerrState(
        s.r       + h * ((37.0 / 378.0) * k1.r       + (250.0 / 621.0) * k3.r       + (125.0 / 594.0) * k4.r       + (512.0 / 1771.0) * k6.r),
        s.vr      + h * ((37.0 / 378.0) * k1.vr      + (250.0 / 621.0) * k3.vr      + (125.0 / 594.0) * k4.vr      + (512.0 / 1771.0) * k6.vr),
        s.u       + h * ((37.0 / 378.0) * k1.u       + (250.0 / 621.0) * k3.u       + (125.0 / 594.0) * k4.u       + (512.0 / 1771.0) * k6.u),
        s.w       + h * ((37.0 / 378.0) * k1.w       + (250.0 / 621.0) * k3.w       + (125.0 / 594.0) * k4.w       + (512.0 / 1771.0) * k6.w),
        s.phiDrag + h * ((37.0 / 378.0) * k1.phiDrag + (250.0 / 621.0) * k3.phiDrag + (125.0 / 594.0) * k4.phiDrag + (512.0 / 1771.0) * k6.phiDrag)
    );

    KerrState y4 = KerrState(
        s.r       + h * ((2825.0 / 27648.0) * k1.r       + (18575.0 / 48384.0) * k3.r       + (13525.0 / 55296.0) * k4.r       + (277.0 / 14336.0) * k5.r       + 0.25 * k6.r),
        s.vr      + h * ((2825.0 / 27648.0) * k1.vr      + (18575.0 / 48384.0) * k3.vr      + (13525.0 / 55296.0) * k4.vr      + (277.0 / 14336.0) * k5.vr      + 0.25 * k6.vr),
        s.u       + h * ((2825.0 / 27648.0) * k1.u       + (18575.0 / 48384.0) * k3.u       + (13525.0 / 55296.0) * k4.u       + (277.0 / 14336.0) * k5.u       + 0.25 * k6.u),
        s.w       + h * ((2825.0 / 27648.0) * k1.w       + (18575.0 / 48384.0) * k3.w       + (13525.0 / 55296.0) * k4.w       + (277.0 / 14336.0) * k5.w       + 0.25 * k6.w),
        s.phiDrag + h * ((2825.0 / 27648.0) * k1.phiDrag + (18575.0 / 48384.0) * k3.phiDrag + (13525.0 / 55296.0) * k4.phiDrag + (277.0 / 14336.0) * k5.phiDrag + 0.25 * k6.phiDrag)
    );

    float dr = abs(out5.r - y4.r) / max(1.0, abs(out5.r));
    float dvr = abs(out5.vr - y4.vr) / max(1.0, abs(out5.vr));
    float du = length(out5.u - y4.u);
    float dw = length(out5.w - y4.w) / max(1.0, length(out5.w));
    float dphi = abs(out5.phiDrag - y4.phiDrag);
    outRelErr = max(max(dr, dvr), max(du, max(dw, dphi)));
    reprojectKerrSphere(out5);
}

TraceResult traceKerr(vec3 camPos, vec3 localZamoDir, float gCam) {
    TraceResult res;
    res.outcome = 0;
    res.finalDir = localZamoDir;
    res.accumDisk = vec3(0.0);
    res.transmittance = 1.0;
    res.primaryG = gCam;
    res.steps = 0u;

    float M = max(uMetricParams.x, 1e-4);
    float a = clamp(uMetricParams.w, -0.998 * M, 0.998 * M);
    float rPlus = M + sqrt(max(M * M - a * a, 0.0));
    float rTrap = rPlus * (1.0005 + 0.004 * abs(a) / M);
    float escapeR = max(uMetricParams.z, length(camPos) + 5.0);
    int maxSteps = max(uMetricConfig.z, 1);
    bool adaptive = (uMetricConfig.y == 1);
    bool diskEnabled = (uMetricConfig.w != 0);

    KerrState s;
    KerrConstants c;
    initKerrRay(camPos, localZamoDir, M, a, s, c);

    if (s.r <= rTrap) {
        res.outcome = 1;
        res.primaryG = 0.0;
        return res;
    }

    float fixedH = max(uSolverParams.x, 1e-4);
    float tol = max(uSolverParams.y, 1e-7);
    float minH = max(uSolverParams.z, 1e-5);
    float maxH = max(uSolverParams.w, minH);
    float h = adaptive ? clamp(0.10 * (s.r / M), minH, maxH) : fixedH;
    bool recordedDiskG = false;

    for (int i = 0; i < maxSteps; ++i) {
        if (s.r <= rTrap) {
            res.outcome = 1;
            if (!recordedDiskG) res.primaryG = 0.0;
            res.steps = uint(i);
            return res;
        }
        if (s.r >= escapeR && s.vr > 0.0) {
            KerrState d = kerrRhs(s, c);
            res.outcome = 0;
            res.finalDir = kerrCartesianDir(s, d, a);
            res.steps = uint(i);
            return res;
        }

        float prevR = s.r;
        vec3 prevU = s.u;
        float prevPhiDrag = s.phiDrag;

        if (!adaptive) {
            rk4KerrStep(s, c, fixedH);
        } else {
            KerrState nextS = s;
            float err = 0.0;
            float stepCap = (diskEnabled && abs(s.u.y) < 0.25 && s.r < uDiskParams.y + 2.0) ? min(maxH, 0.45) : maxH;
            h = min(h, stepCap);
            for (int attempt = 0; attempt < 8; ++attempt) {
                cashKarpKerrStep(s, c, h, nextS, err);
                float ratio = err / tol;
                if (ratio <= 1.0 || h <= minH || attempt == 7) {
                    s = nextS;
                    float factor = (ratio > 1e-10) ? (0.9 * pow(ratio, -0.2)) : 2.0;
                    h = clamp(h * clamp(factor, 0.25, 2.2), minH, maxH);
                    break;
                }
                float shrink = max(0.2, 0.9 * pow(ratio, -0.25));
                h = max(minH, h * shrink);
            }
        }

        res.steps = uint(i + 1);

        // Equatorial disk crossing check (u.y = cos(theta) = 0 plane)
        if (diskEnabled && ((prevU.y > 0.0 && s.u.y <= 0.0) || (prevU.y < 0.0 && s.u.y >= 0.0))) {
            float denom = abs(prevU.y - s.u.y);
            float t = (denom > 1e-8) ? (abs(prevU.y) / denom) : 0.5;
            t = clamp(t, 0.0, 1.0);
            float rHit = mix(prevR, s.r, t);
            vec3 uHit = normalize(mix(prevU, s.u, t));
            uHit.y = 0.0;
            uHit = normalize(uHit);
            float phiHit = mix(prevPhiDrag, s.phiDrag, t);
            vec3 crossPos = kerrStateToCartesian(rHit, uHit, phiHit, a);
            float gDisk = computeKeplerianRedshift(rHit, M, a, c.E, c.Lz, gCam);
            vec4 diskSample = shadePlanarDisk(crossPos, rHit, uDiskParams.x, uDiskParams.y, uDiskParams.z, uDiskParams.w, gDisk);
            if (diskSample.a > 0.0) {
                if (!recordedDiskG) {
                    res.primaryG = gDisk;
                    recordedDiskG = true;
                }
                res.accumDisk += res.transmittance * diskSample.rgb;
                res.transmittance *= (1.0 - diskSample.a);
                if (res.transmittance < 0.01) {
                    res.outcome = 1;
                    return res;
                }
            }
        }
    }

    res.outcome = (s.r <= rPlus * 1.25) ? 1 : 0;
    if (res.outcome == 1 && !recordedDiskG) res.primaryG = 0.0;
    KerrState d = kerrRhs(s, c);
    res.finalDir = kerrCartesianDir(s, d, a);
    return res;
}
