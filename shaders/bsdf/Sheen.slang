// Sheen (M10 step 5, the design notes; decision 0192): a layer of fibers over the surface, whose
// multiple-scattered reflection is a linearly transformed cosine (LTC) per view angle and roughness. The table holds,
// for each (α, cos θo), the LTC's inverse matrix M⁻¹ = [[a, 0, b], [0, a, 0], [0, 0, 1]] and the layer's albedo R, in
// the frame whose x axis is wo's tangent direction. The lobe's density is the transformed clamped cosine
//     D(wi) = (1/π) max(z, 0) (a / ℓ²)², ℓ² = (a x + b z)² + (a y)² + z²,
// which integrates to 1 over the hemisphere (M maps the upper hemisphere into itself for a > 0), and f cos θi = R D.
// Sampling lifts a cosine-distributed direction through M, so it draws exactly D: a sample's weight is R.
// Sources: Zeltner, Burley and Chiang, "Practical Multiple-Scattering Sheen Using Linearly Transformed Cosines",
// SIGGRAPH 2022 Talks (the model and its fitted table, github.com/tizian/ltc-sheen, Apache-2.0); Blender Cycles,
// intern/cycles/kernel/closure/bsdf_sheen.h (the evaluation and sampling as written here, Apache-2.0); Heitz et al.,
// "Real-Time Polygonal-Light Shading with Linearly Transformed Cosines", SIGGRAPH 2016 (LTCs).

import bsdf.Frame;
import bsdf.Tables;
import core.Constants;

// The lobe at one view: the LTC's coefficients and albedo, and wo's tangent direction in the shading frame's xy plane.
struct SheenLobe {
    float a;
    float b;
    float albedo; // R(μo)
    float2 axis;
    bool valid;
};

float sheenSquare(float x) {
    return x * x;
}

// The largest channel: glTF's sheen scales the layers below by 1 − max(sheen color) E (KHR_materials_sheen).
float sheenMaxChannel(float3 c) {
    return max(c.x, max(c.y, c.z));
}

// Cycles' threshold: where the table's a or R falls under it (low α at most view angles), the layer reflects nothing.
static const float kSheenMinimum = 1e-5;

SheenLobe sheenLobe(GpuBsdfTables tables, float3 wo, float alpha) {
    const float3 ltc = tableSheen(tables, saturate(wo.z), clamp(alpha, 1e-3, 1.0));
    return sheenLobeFrom(wo, ltc.x, ltc.y, ltc.z,
                         wo.z > 0.0 && abs(ltc.x) >= kSheenMinimum && ltc.z >= kSheenMinimum);
}

// The lobe from its terms (as outgoing() keeps them): wo's tangent direction is the frame's x axis.
SheenLobe sheenLobeFrom(float3 wo, float a, float b, float albedo, bool valid) {
    SheenLobe lobe;
    lobe.a = a;
    lobe.b = b;
    lobe.albedo = albedo;
    const float tangent = length(wo.xy);
    lobe.axis = tangent > 1e-6 ? wo.xy / tangent : float2(1.0, 0.0);
    lobe.valid = valid;
    return lobe;
}

// wi in the lobe's frame (x along wo's tangent direction).
float3 sheenLocal(SheenLobe lobe, float3 wi) {
    return float3(dot(wi.xy, lobe.axis), lobe.axis.x * wi.y - lobe.axis.y * wi.x, wi.z);
}

// D(wi) / cos θi = (1/π) (a / ℓ²)² above the horizon: f is R times this.
float sheenValue(SheenLobe lobe, float3 wi) {
    if (!lobe.valid || wi.z <= 0.0) {
        return 0.0;
    }
    const float3 w = sheenLocal(lobe, wi);
    const float lengthSquared = sheenSquare(lobe.a * w.x + lobe.b * w.z) + sheenSquare(lobe.a * w.y) + sheenSquare(w.z);
    return kInvPi * sheenSquare(lobe.a / lengthSquared);
}

// The solid-angle density of sheenSample: D(wi).
float sheenPdf(SheenLobe lobe, float3 wi) {
    return sheenValue(lobe, wi) * max(wi.z, 0.0);
}

// A direction drawn from D: a cosine-distributed one, lifted through M = [[1, 0, −b], [0, 1, 0], [0, 0, a]] / a.
float3 sheenSample(SheenLobe lobe, float2 u) {
    const float3 c = sampleCosineHemisphere(u);
    const float3 w = normalize(float3(c.x - c.z * lobe.b, c.y, c.z * lobe.a));
    return float3(lobe.axis.x * w.x - lobe.axis.y * w.y, lobe.axis.y * w.x + lobe.axis.x * w.y, w.z);
}
