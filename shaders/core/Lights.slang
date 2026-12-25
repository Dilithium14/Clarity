// Emitters as the reference mode samples them (plan: Emissive triangle lighting; the design notes, "Light sampling"): selection by the power alias table, and the way back from a hit to its emitter, which
// MIS needs when a BSDF ray finds a light.

import core.Emission;
import core.LightBvh;

#include "shared/Scene.h"

// The power heuristic with β = 2, for one sample of each strategy (the reference and the real-time indirect path).
// Source: Veach and Guibas, "Optimally Combining Sampling Techniques for Monte Carlo Rendering", SIGGRAPH 1995;
// pbrt-v4, PowerHeuristic.
float powerHeuristic(float pdf, float otherPdf) {
    if (isinf(pdf)) {
        return 1.0;
    }
    const float a = pdf * pdf;
    const float b = otherPdf * otherPdf;
    return a + b > 0.0 ? a / (a + b) : 0.0;
}

struct EmitterChoice {
    uint emitter;
    float pmf; // its selection probability
};

// The emitter for u in [0, 1): u · count picks a bin, and the remainder keeps it below q or takes its alias.
// Source: Vose, "A Linear Algorithm for Generating Random Numbers with a Given Distribution", IEEE TSE 17(9), 1991;
// pbrt-v4, AliasTable::Sample.
EmitterChoice selectEmitter(GpuAliasBin* bins, uint count, float u) {
    const float scaled = u * float(count);
    const uint bin = min(uint(scaled), count - 1);
    const float remainder = scaled - float(bin);
    EmitterChoice choice;
    choice.emitter = remainder < bins[bin].q ? bin : bins[bin].alias;
    choice.pmf = bins[choice.emitter].pmf;
    return choice;
}

// The probability selectEmitter picks `emitter`: what MIS weighs a BSDF-found light with.
float emitterPmf(GpuAliasBin* bins, uint emitter) {
    return bins[emitter].pmf;
}

// Light selection by either structure (VCPT_LIGHT_SELECTION_*), so light sampling and the MIS weight of a BSDF-found
// emitter always ask the same one. The alias table ignores the point; the light BVH weighs emitters by their bounds
// as seen from it, with `normal` the receiver's geometric normal (zero: no surface).
struct LightSelection {
    uint mode;
    uint emitterCount;
    GpuAliasBin* aliasTable;
    GpuLightNode* nodes;
    uint2* trails;
};

// An emitter for this point, or a choice with pmf 0 when the light BVH finds none that can reach it.
EmitterChoice chooseEmitter(LightSelection selection, float3 point, float3 normal, float u) {
    if (selection.mode == VCPT_LIGHT_SELECTION_BVH) {
        const LightBvhChoice found = sampleLightBvh(selection.nodes, point, normal, u);
        EmitterChoice choice;
        choice.emitter = found.emitter;
        choice.pmf = found.pmf;
        return choice;
    }
    return selectEmitter(selection.aliasTable, selection.emitterCount, u);
}

// The probability chooseEmitter picks `emitter` at this point.
float chosenEmitterPmf(LightSelection selection, float3 point, float3 normal, uint emitter) {
    if (selection.mode == VCPT_LIGHT_SELECTION_BVH) {
        return lightBvhPmf(selection.nodes, selection.trails, point, normal, emitter);
    }
    return emitterPmf(selection.aliasTable, emitter);
}

// --- Emitter pieces (the design notes, "Emitter pieces") ---
// A geometry's emissive triangles may be divided n times along each edge, into the n² triangles of a regular grid in
// barycentric space: cell (i, j), i + j < n, holds the upright piece (i, j), (i + 1, j), (i, j + 1) (in units of 1/n
// of (b1, b2)), and where i + j < n − 1 also the inverted piece (i + 1, j), (i + 1, j + 1), (i, j + 1). Both wind
// as the triangle does. Each piece is its own emitter, so light selection can tell the parts of a large light apart;
// the surface, its emission and the integral are unchanged. A triangle's pieces are numbered upright first, row by
// row in j, then inverted, row by row; ScenePackage builds the emitter list in this order (scene::emitterPieceIndex).

// The geometry's divisions per edge: 1 for triangles kept whole.
uint emitterDivisions(GpuGeometry geometry) {
    return ((geometry.flags >> VCPT_GEOMETRY_EMITTER_DIVISIONS_SHIFT) & VCPT_GEOMETRY_EMITTER_DIVISIONS_MASK) + 1;
}

// A piece's number within its triangle.
uint emitterPieceIndex(uint n, uint i, uint j, bool inverted) {
    const uint before = j * (j - 1) / 2; // rows before j shrink by one cell each
    return inverted ? n * (n + 1) / 2 + j * (n - 1) - before + i : j * n - before + i;
}

// The piece holding the triangle's point (b1, b2), and the point's barycentrics within that piece.
struct EmitterPiece {
    uint index;
    float2 barycentrics;
};

EmitterPiece emitterPieceAt(uint n, float2 barycentrics) {
    EmitterPiece piece;
    if (n == 1) {
        piece.index = 0;
        piece.barycentrics = barycentrics;
        return piece;
    }
    const float2 scaled = barycentrics * float(n);
    const uint i = min(uint(max(scaled.x, 0.0)), n - 1);
    const uint j = min(uint(max(scaled.y, 0.0)), n - 1 - i);
    const float2 f = scaled - float2(float(i), float(j));
    const bool inverted = f.x + f.y > 1.0 && i + j + 1 < n;
    piece.index = emitterPieceIndex(n, i, j, inverted);
    // Inverted, the point is (i + 1 − c2, j + c1 + c2) / n for its piece's barycentrics (c1, c2).
    piece.barycentrics = inverted ? float2(f.x + f.y - 1.0, 1.0 - f.x) : f;
    piece.barycentrics = saturate(piece.barycentrics);
    const float excess = piece.barycentrics.x + piece.barycentrics.y - 1.0;
    if (excess > 0.0) {
        piece.barycentrics -= 0.5 * excess;
    }
    return piece;
}

// The emitter of a hit triangle at barycentrics (b1, b2), or VCPT_NO_EMITTER: the instance's first emitter, plus the
// geometry's offset among its instance's emitters, plus the triangle's pieces before it, plus the piece the point is
// in.
uint emitterOfHit(GpuInstance instance, GpuGeometry geometry, uint primitive, float2 barycentrics) {
    if (instance.firstEmitter == VCPT_NO_EMITTER || geometry.emitterOffset == VCPT_NO_EMITTER) {
        return VCPT_NO_EMITTER;
    }
    const uint n = emitterDivisions(geometry);
    return instance.firstEmitter + geometry.emitterOffset + primitive * n * n +
           emitterPieceAt(n, barycentrics).index;
}

// A hit's barycentrics within its emitter piece: what a light sample on that emitter stores (ReSTIR's BSDF candidate).
float2 emitterBarycentricsOfHit(GpuGeometry geometry, float2 barycentrics) {
    return emitterPieceAt(emitterDivisions(geometry), barycentrics).barycentrics;
}

// An emitter piece's corners as barycentrics of its triangle, from its flags (VCPT_EMITTER_CELL_*, _INVERTED).
void emitterPieceCorners(uint n, uint flags, out float2 b0, out float2 b1, out float2 b2) {
    const float i = float((flags >> VCPT_EMITTER_CELL_I_SHIFT) & VCPT_EMITTER_CELL_MASK);
    const float j = float((flags >> VCPT_EMITTER_CELL_J_SHIFT) & VCPT_EMITTER_CELL_MASK);
    const bool inverted = (flags & VCPT_EMITTER_INVERTED) != 0;
    b0 = (inverted ? float2(i + 1.0, j) : float2(i, j)) / float(n);
    b1 = (inverted ? float2(i + 1.0, j + 1.0) : float2(i + 1.0, j)) / float(n);
    b2 = float2(i, j + 1.0) / float(n);
}

// An emitter's corners from its triangle's, for a triangle divided n times: a piece's are the triangle's corners
// interpolated at the piece's barycentrics, as a hit there is; a whole triangle's stay as they are. Every rebuild of an
// emitter's geometry, this frame's (loadEmitter, ReSTIR's restirEmitter) or last frame's (ReSTIR's previousEmitter),
// goes through these. `flags` holds the cell bits (GpuEmitter::flags or a cell code).
void emitterPiecePositions(uint n, uint flags, inout float3 p0, inout float3 p1, inout float3 p2) {
    if (n == 1) {
        return;
    }
    float2 b0;
    float2 b1;
    float2 b2;
    emitterPieceCorners(n, flags, b0, b1, b2);
    const float3 q0 = p0;
    const float3 q1 = p1;
    const float3 q2 = p2;
    p0 = (1.0 - b0.x - b0.y) * q0 + b0.x * q1 + b0.y * q2;
    p1 = (1.0 - b1.x - b1.y) * q0 + b1.x * q1 + b1.y * q2;
    p2 = (1.0 - b2.x - b2.y) * q0 + b2.x * q1 + b2.y * q2;
}

void emitterPieceUvs(uint n, uint flags, inout float2 uv0, inout float2 uv1, inout float2 uv2) {
    if (n == 1) {
        return;
    }
    float2 b0;
    float2 b1;
    float2 b2;
    emitterPieceCorners(n, flags, b0, b1, b2);
    const float2 t0 = uv0;
    const float2 t1 = uv1;
    const float2 t2 = uv2;
    uv0 = (1.0 - b0.x - b0.y) * t0 + b0.x * t1 + b0.y * t2;
    uv1 = (1.0 - b1.x - b1.y) * t0 + b1.x * t1 + b1.y * t2;
    uv2 = (1.0 - b2.x - b2.y) * t0 + b2.x * t1 + b2.y * t2;
}

// An emitter's triangle in world space, rebuilt from the scene tables exactly as a hit is: what light sampling and the
// MIS weight of a BSDF-found emitter both evaluate.
struct EmitterTriangle {
    float3 p0;
    float3 p1;
    float3 p2;
    float2 uv0;
    float2 uv1;
    float2 uv2;
    float3 normal; // unit, from the winding: the face that emits when one-sided
    float area;
    bool twoSided;
    // Its material's emission (core.Emission's emittedRadiance), not the whole material: a triangle is carried through
    // every light candidate, so it stays small.
    float3 emission; // emissive factor times strength (nits), before the texture
    uint emissionTexture;
    float emissionCosInner; // the emission profile (plan: Emission profiles)
    float emissionCosOuter;
    float3 groupMultiplier; // its instance's light group (invariant 8)
    // No ray can hit it (decision 0100), so a BSDF strategy never finds it: its light samples take MIS weight 1.
    bool lightOnly;
};

// Takes the emission fields from the triangle's material.
void setEmitterMaterial(inout EmitterTriangle triangle, GpuMaterial material) {
    triangle.lightOnly = (material.flags & VCPT_MATERIAL_LIGHT_ONLY) != 0;
    triangle.emission = material.emissiveFactor * material.emissiveStrength;
    triangle.emissionTexture = material.emissionTexture;
    triangle.emissionCosInner = material.emissionCosInner;
    triangle.emissionCosOuter = material.emissionCosOuter;
}

// A whole triangle turned into its piece (cell bits in `flags`) for n divisions: corners and UVs interpolated, the same
// normal, and 1/n² of its area.
void emitterPieceOfTriangle(uint n, uint flags, inout EmitterTriangle triangle) {
    if (n == 1) {
        return;
    }
    emitterPiecePositions(n, flags, triangle.p0, triangle.p1, triangle.p2);
    emitterPieceUvs(n, flags, triangle.uv0, triangle.uv1, triangle.uv2);
    triangle.area = 0.5 * length(cross(triangle.p1 - triangle.p0, triangle.p2 - triangle.p0));
}

// An emitter's whole triangle, ignoring its piece: what ReSTIR's emitter table holds at each triangle's first piece.
EmitterTriangle loadEmitterTriangle(GpuEmitter emitter, GpuInstance* instances, GpuGeometry* geometries,
                                    GpuMaterial* materials, GpuLightGroup* lightGroups) {
    const GpuInstance instance = instances[emitter.instance];
    const GpuGeometry geometry = geometries[emitter.geometry];
    const uint base = emitter.primitive * 3;
    const uint3 corners = uint3(geometry.indices[base], geometry.indices[base + 1], geometry.indices[base + 2]);
    EmitterTriangle triangle;
    triangle.p0 = transformPoint(instance.objectToWorld, geometry.positions[corners.x]);
    triangle.p1 = transformPoint(instance.objectToWorld, geometry.positions[corners.y]);
    triangle.p2 = transformPoint(instance.objectToWorld, geometry.positions[corners.z]);
    triangle.uv0 = geometry.attributes[corners.x].uv;
    triangle.uv1 = geometry.attributes[corners.y].uv;
    triangle.uv2 = geometry.attributes[corners.z].uv;
    const float3 edgeCross = cross(triangle.p1 - triangle.p0, triangle.p2 - triangle.p0);
    triangle.area = 0.5 * length(edgeCross);
    triangle.normal = safeNormalize(edgeCross, float3(0.0, 0.0, 1.0));
    triangle.twoSided = (emitter.flags & VCPT_EMITTER_TWO_SIDED) != 0;
    setEmitterMaterial(triangle, materials[geometry.material]);
    triangle.groupMultiplier = lightGroups[instance.lightGroup].multiplier;
    return triangle;
}

// An emitter's triangle: its piece of its triangle, if the triangle is divided.
EmitterTriangle loadEmitter(GpuEmitter emitter, GpuInstance* instances, GpuGeometry* geometries,
                            GpuMaterial* materials, GpuLightGroup* lightGroups) {
    EmitterTriangle triangle = loadEmitterTriangle(emitter, instances, geometries, materials, lightGroups);
    emitterPieceOfTriangle(emitterDivisions(geometries[emitter.geometry]), emitter.flags, triangle);
    return triangle;
}

// A uniformly distributed point on a triangle, as barycentrics: Heitz's low-distortion map.
// Source: Heitz, "A Low-Distortion Map Between Triangle and Square", 2019; pbrt-v4, SampleUniformTriangle.
float3 uniformTriangleBarycentrics(float2 u) {
    float b0;
    float b1;
    if (u.x < u.y) {
        b0 = u.x / 2.0;
        b1 = u.y - b0;
    } else {
        b1 = u.y / 2.0;
        b0 = u.x - b1;
    }
    return float3(b0, b1, 1.0 - b0 - b1);
}

// --- Choosing a point: by area, or by solid angle (plan: Choosing a point on the triangle; design note, step 4) ---

// Solid-angle sampling is used only between these solid angles, as pbrt-v4's Triangle does (plan: Choosing a point on
// the triangle): below, area sampling is as good; above, the triangle covers nearly a hemisphere.
// Sampling and the PDF query both decide with useSolidAngleSampling, from the same origin and corners.
static const float kMinSphericalSolidAngle = 3e-4;
static const float kMaxSphericalSolidAngle = 6.22;

// a·b − c·d with one rounding error, by Kahan's FMA trick.
// Source: pbrt-v4, DifferenceOfProducts.
float differenceOfProducts(float a, float b, float c, float d) {
    const float cd = c * d;
    const float difference = fma(a, b, -cd);
    const float error = fma(-c, d, cd);
    return difference + error;
}

// A triangle as seen from a point: the unit directions to its corners, and the terms of van Oosterom and Strackee's
// formula, which both its solid angle and Peters' sampler use.
struct SphericalTriangle {
    float3 v0;
    float3 v1;
    float3 v2;
    float g0; // |det(v0, v1, v2)|
    float g1; // v0·v2 + v1·v2
    float g2; // 1 + v0·v1
    float solidAngle;
};

// |det(v0, v1, v2)|, computed after a Householder reflection that maps v1 onto ±x, so only a 2 × 2 determinant
// remains: the 3 × 3 Laplace expansion cancels badly for small triangles.
// Source: Peters, "BRDF Importance Sampling for Polygonal Lights", ACM TOG 40(4), 2021, supplement C.
float tripleProductMagnitude(float3 v0, float3 v1, float3 v2) {
    const float sigma = v1.x > 0.0 ? -1.0 : 1.0;
    const float3 h = (v1 - float3(sigma, 0.0, 0.0)) * rsqrt(2.0 * (abs(v1.x) + 1.0));
    const float3 r0 = v0 - 2.0 * dot(h, v0) * h;
    const float3 r2 = v2 - 2.0 * dot(h, v2) * h;
    return abs(differenceOfProducts(r0.y, r2.z, r0.z, r2.y));
}

// The triangle seen from `origin`, with the solid angle it subtends: 2 atan2(G0, G1 + G2). NaN when the origin is a
// corner.
// Source: van Oosterom and Strackee, "The Solid Angle of a Plane Triangle", IEEE TBME 30(2), 1983; Peters 2021,
// equation 13 and supplement C.
SphericalTriangle sphericalTriangle(float3 p0, float3 p1, float3 p2, float3 origin) {
    SphericalTriangle t;
    t.v0 = normalize(p0 - origin);
    t.v1 = normalize(p1 - origin);
    t.v2 = normalize(p2 - origin);
    t.g0 = tripleProductMagnitude(t.v0, t.v1, t.v2);
    t.g1 = dot(t.v0, t.v2) + dot(t.v1, t.v2);
    t.g2 = 1.0 + dot(t.v0, t.v1);
    t.solidAngle = 2.0 * atan2(t.g0, t.g2 + t.g1);
    return t;
}

float triangleSolidAngle(float3 p0, float3 p1, float3 p2, float3 origin) {
    return sphericalTriangle(p0, p1, p2, origin).solidAngle;
}

// Whether this triangle, seen from where its solid angle was measured, is sampled by solid angle. False for a NaN.
bool useSolidAngleSampling(uint triangleSampling, float solidAngle) {
    return triangleSampling == VCPT_TRIANGLE_SAMPLING_SOLID_ANGLE && solidAngle >= kMinSphericalSolidAngle &&
           solidAngle <= kMaxSphericalSolidAngle;
}

struct SphericalTriangleSample {
    float3 barycentrics;
    bool valid; // false where the triangle is degenerate seen from the point
};

// A point on the triangle uniformly distributed in the solid angle it subtends: u.x picks the sub-triangle
// (v0, v1, v2') of solid angle u.x · Ω, with v2' on the arc from v0 to v2 found in closed form, and u.y a direction
// on the arc from v1 to v2'. The same mapping as Arvo's, but from van Oosterom and Strackee's terms instead of the
// spherical angles, whose sum minus π cancels catastrophically in float32 for small or sliver triangles (decision
// 0026). The density is 1 / Ω; the caller takes it from triangleSolidAngle, as the PDF query does.
// Source: Peters, "BRDF Importance Sampling for Polygonal Lights", ACM TOG 40(4), 2021, section 5 and supplement C,
// algorithm 5; after Arvo, "Stratified Sampling of Spherical Triangles", SIGGRAPH 1995. Barycentrics from the
// direction's intersection with the planar triangle, as pbrt-v4's SampleSphericalTriangle.
SphericalTriangleSample sampleSphericalTriangle(float3 p0, float3 p1, float3 p2, float3 origin, float2 u) {
    return sampleSphericalTriangle(sphericalTriangle(p0, p1, p2, origin), p0, p1, p2, origin, u);
}

// The same, from the spherical triangle the caller already built from these corners and origin.
SphericalTriangleSample sampleSphericalTriangle(SphericalTriangle t, float3 p0, float3 p1, float3 p2, float3 origin,
                                                float2 u) {
    SphericalTriangleSample result;
    result.barycentrics = float3(1.0 / 3.0);
    result.valid = false;
    const float halfArea = 0.5 * u.x * t.solidAngle;
    const float cosHalf = cos(halfArea);
    const float sinHalf = sin(halfArea);
    const float3 r = (t.g0 * cosHalf - t.g1 * sinHalf) * t.v0 + (t.g2 * sinHalf) * t.v2;
    const float rr = dot(r, r);
    if (!(rr > 0.0)) {
        return result;
    }
    const float3 v2p = -t.v0 + (2.0 * dot(t.v0, r) / rr) * r;
    const float s2 = dot(t.v1, v2p);
    const float s = (1.0 - u.y) + u.y * s2;
    const float tangent = sqrt(max(0.0, (1.0 - s * s) / max(1.0 - s2 * s2, 1e-30)));
    const float3 w = (s - tangent * s2) * t.v1 + tangent * v2p;

    // Where that direction meets the planar triangle, as barycentrics clamped onto it.
    const float3 e1 = p1 - p0;
    const float3 e2 = p2 - p0;
    const float3 s1 = cross(w, e2);
    const float divisor = dot(s1, e1);
    if (!(abs(divisor) > 0.0)) {
        return result;
    }
    const float3 fromCorner = origin - p0;
    float b1 = dot(fromCorner, s1) / divisor;
    float b2 = dot(w, cross(fromCorner, e1)) / divisor;
    b1 = clamp(b1, 0.0, 1.0);
    b2 = clamp(b2, 0.0, 1.0);
    if (b1 + b2 > 1.0) {
        const float total = b1 + b2;
        b1 /= total;
        b2 /= total;
    }
    result.barycentrics = float3(1.0 - b1 - b2, b1, b2);
    result.valid = all(isfinite(result.barycentrics));
    return result;
}

// The solid-angle density of reaching `point` on the triangle from `origin` by light sampling: the selection
// probability, times either 1 / Ω where the triangle is sampled by solid angle, or the uniform area density 1 / A
// converted to solid angle by ‖x − y‖² / |cos θ_y| (plan: Choosing a point on the triangle). Zero from behind a
// one-sided emitter. Light sampling and the MIS weight of a BSDF ray that hits the emitter both call this, so they
// can't disagree.
float emitterPdf(EmitterTriangle triangle, float selectionPmf, float3 origin, float3 point, uint triangleSampling) {
    // Sampling by area never asks for the solid angle (useSolidAngleSampling is false whatever it is).
    const float solidAngle = triangleSampling == VCPT_TRIANGLE_SAMPLING_SOLID_ANGLE
                                 ? triangleSolidAngle(triangle.p0, triangle.p1, triangle.p2, origin)
                                 : 0.0;
    return emitterPdf(triangle, selectionPmf, origin, point, triangleSampling, solidAngle);
}

// The same, given the solid angle the triangle subtends from `origin` (triangleSolidAngle), which a caller that has
// already measured it passes in instead of measuring it again.
float emitterPdf(EmitterTriangle triangle, float selectionPmf, float3 origin, float3 point, uint triangleSampling,
                 float solidAngle) {
    const float3 toPoint = point - origin;
    const float distanceSquared = dot(toPoint, toPoint);
    if (!(distanceSquared > 0.0) || !(triangle.area > 0.0)) {
        return 0.0;
    }
    const float cosine = -dot(triangle.normal, toPoint) * rsqrt(distanceSquared);
    if (!triangle.twoSided && cosine <= 0.0) {
        return 0.0;
    }
    if (useSolidAngleSampling(triangleSampling, solidAngle)) {
        return selectionPmf / solidAngle;
    }
    return selectionPmf * distanceSquared / (triangle.area * max(abs(cosine), 1e-8));
}

// Radiance the triangle sends toward `origin` from `point` (with barycentrics `weights`), in stored units, at mip 0
// (invariant 5), through its emission profile: zero from the back of a one-sided emitter.
float3 emitterRadiance(EmitterTriangle triangle, float3 weights, float3 origin, float3 point) {
    const float3 toOrigin = origin - point;
    const float facing = dot(triangle.normal, toOrigin);
    if (!triangle.twoSided && facing <= 0.0) {
        return float3(0.0);
    }
    const float distanceSquared = dot(toOrigin, toOrigin);
    const float cosTheta = distanceSquared > 0.0 ? abs(facing) * rsqrt(distanceSquared) : 1.0;
    const float2 uv = weights.x * triangle.uv0 + weights.y * triangle.uv1 + weights.z * triangle.uv2;
    return emittedRadiance(triangle.emission, triangle.emissionTexture, uv, 0.0, triangle.groupMultiplier,
                           triangle.emissionCosInner, triangle.emissionCosOuter, cosTheta);
}

struct LightSample {
    float3 direction; // unit, from the origin toward the light
    float distance;
    float solidAngle; // the triangle's, seen from the origin: emitterPdf's last argument for this origin
    float3 point;
    float3 weights;  // the point's barycentrics (b0, b1, b2) on the triangle's corners p0, p1, p2
    float3 radiance; // stored units
    float pdf;       // solid angle, including the selection probability
    bool valid;
};

// A point on the triangle seen from `origin`: uniform in the solid angle it subtends where useSolidAngleSampling
// says so, else uniform in area. Without its radiance (`radiance` is zero): for callers that evaluate the emission
// themselves, as ReSTIR does at the point it stores.
LightSample sampleEmitterPoint(EmitterTriangle triangle, float selectionPmf, float3 origin, float2 u,
                               uint triangleSampling) {
    float3 weights = uniformTriangleBarycentrics(u);
    bool mapped = true;
    // Built once when sampling by solid angle: its solid angle decides the mapping, feeds the density, and the
    // spherical sampler starts from it. Sampling by area never needs it.
    float solidAngle = 0.0;
    if (triangleSampling == VCPT_TRIANGLE_SAMPLING_SOLID_ANGLE) {
        const SphericalTriangle spherical = sphericalTriangle(triangle.p0, triangle.p1, triangle.p2, origin);
        solidAngle = spherical.solidAngle;
        if (useSolidAngleSampling(triangleSampling, solidAngle)) {
            const SphericalTriangleSample mappedSample =
                sampleSphericalTriangle(spherical, triangle.p0, triangle.p1, triangle.p2, origin, u);
            weights = mappedSample.barycentrics;
            mapped = mappedSample.valid;
        }
    }
    LightSample sample;
    sample.weights = weights;
    sample.point = weights.x * triangle.p0 + weights.y * triangle.p1 + weights.z * triangle.p2;
    const float3 toPoint = sample.point - origin;
    sample.distance = length(toPoint);
    sample.direction = sample.distance > 0.0 ? toPoint / sample.distance : float3(0.0, 0.0, 1.0);
    sample.solidAngle = solidAngle;
    sample.pdf = emitterPdf(triangle, selectionPmf, origin, sample.point, triangleSampling, solidAngle);
    sample.radiance = float3(0.0);
    sample.valid = mapped && sample.pdf > 0.0 && isfinite(sample.pdf);
    return sample;
}

// The same with the radiance the point sends toward `origin`.
LightSample sampleEmitter(EmitterTriangle triangle, float selectionPmf, float3 origin, float2 u, uint triangleSampling) {
    LightSample sample = sampleEmitterPoint(triangle, selectionPmf, origin, u, triangleSampling);
    sample.radiance = emitterRadiance(triangle, sample.weights, origin, sample.point);
    sample.valid = sample.valid && all(isfinite(sample.radiance));
    return sample;
}
