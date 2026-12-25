// The local shading frame every BSDF works in: z is the shading normal, x and y the tangent and bitangent, and every
// direction points away from the surface. Following the plan's "Guarding the math", sin²θ comes from x² + y², never
// 1 − cos²θ, so it stays accurate next to the normal, where GGX at the roughness floor concentrates.

float cosTheta(float3 w) {
    return w.z;
}

float sin2Theta(float3 w) {
    return w.x * w.x + w.y * w.y;
}

bool sameHemisphere(float3 a, float3 b) {
    return a.z * b.z > 0.0;
}

// The mirror reflection of w about the unit vector m.
float3 reflectAbout(float3 w, float3 m) {
    return 2.0 * dot(w, m) * m - w;
}

// v normalized, or `fallback` when v is too short (or not finite) to normalize.
float3 normalizeOr(float3 v, float3 fallback) {
    const float lengthSquared = dot(v, v);
    return lengthSquared > 1e-30 && isfinite(lengthSquared) ? v * rsqrt(lengthSquared) : fallback;
}

// A cosine-distributed direction on the upper hemisphere (density cos θ / π): a uniform point on the unit disk by the
// concentric mapping, lifted to the hemisphere (Malley's method).
// Source: Shirley and Chiu, "A Low Distortion Map Between Disk and Square", JGT 2(3), 1997; pbrt-v4,
// SampleUniformDiskConcentric and SampleCosineHemisphere.
float3 sampleCosineHemisphere(float2 u) {
    const float2 offset = 2.0 * u - 1.0;
    float2 disk = float2(0.0);
    if (offset.x != 0.0 || offset.y != 0.0) {
        const float quarterPi = 0.78539816339744830962;
        if (abs(offset.x) > abs(offset.y)) {
            const float theta = quarterPi * (offset.y / offset.x);
            disk = offset.x * float2(cos(theta), sin(theta));
        } else {
            const float theta = 2.0 * quarterPi - quarterPi * (offset.x / offset.y);
            disk = offset.y * float2(cos(theta), sin(theta));
        }
    }
    return float3(disk, sqrt(max(1.0 - dot(disk, disk), 0.0)));
}
