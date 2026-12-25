// Manifold next event estimation's geometry (M10 step 2, caustics; decisions 0174 and 0175): the seed through one
// smooth glass object, Newton's walk onto the path that refracts at both of its faces, the generalized geometry term,
// and the converged path's visibility and transmission. Shared by the real-time frame's caustic samples
// (passes.Caustics) and the reference's samples of light-only emitters through glass (passes.Reference), so both walk
// the same way. A light point y is given; the caller draws it and evaluates the surface's BSDF and the emission.
//
// Two faces, one object, always: a closed body is crossed in and out, and a fixed pair keeps the walk's state in
// registers. With up to four faces in arrays indexed at run time, the state went to local memory and each step's copy
// of it cost more than everything else (ReSTIR shade 2.0 to 12.1 ms at glass_room's 1440p camera with 5% of the pixels
// walking, against 8.5 with arrays of two). A path through two objects is the BSDF paths' alone.
//
// Source: Hanika, Droske and Fascione, "Manifold Next Event Estimation", Computer Graphics Forum 34(4), 2015 (the seed
// path, the Newton walk outside Markov chains, the measurement in half-vector space, eq. 6 and 8: f · Π T · L_e ·
// |dω_x / dA_y| / p(y) for smooth interfaces, and algorithm 2, the density of a path found another way); Jakob and
// Marschner, "Manifold Exploration", SIGGRAPH 2012 (the constraint, the generalized half vector in each vertex's
// tangent frame, and its block-tridiagonal derivative matrix); Blender Cycles' intern/cycles/kernel/integrator/mnee.h
// (Apache 2.0; read for structure only: the seed traced through casters alone, the step that starts at 0.1 and doubles
// or halves, projection by a ray from the previous vertex, the consistent tangent frame per vertex, visibility checked
// after convergence, the transfer matrix's determinant from the same LU factorization).

import bsdf.Fresnel;
import bsdf.Ggx;
import core.Bindless;
import core.RayOffset;
import core.Scene;
import core.Trace;

#include "shared/Scene.h"

// The glass faces a caustic path crosses: in and out of one closed object. passes.Indirect's chain counts to it.
static const uint kCausticVertices = 2;
// Newton steps before the walk gives up; the threshold on each vertex's constraint (the half vector's tangential part,
// about the angle off Snell's law in radians); the smallest step fraction; the least a step must move a vertex.
static const uint kCausticIterations = 20;
static const float kCausticThreshold = 1e-3;
static const float kCausticMinStep = 1e-4;
static const float kCausticMinProgress = 1e-6;
// A 2 x 2 block's smallest determinant before the solve calls it singular (Cycles' MNEE_MIN_DETERMINANT).
static const float kCausticMinDeterminant = 1e-4;

// The closest triangle of an instance masked VCPT_TRACE_MASK_GLASS along the ray between `tMin` and `tMax`. Glass is
// opaque to its own rays, so no candidate needs an alpha decision; a glass instance's other primitives are skipped by
// the callers.
PathHit traceGlass(SceneTables scene, float3 origin, float3 direction, float tMin, float tMax) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = tMin;
    ray.TMax = tMax;
    RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
    query.TraceRayInline(RaytracingAccelerationStructure(scene.tlas), RAY_FLAG_FORCE_OPAQUE, VCPT_TRACE_MASK_GLASS, ray);
    query.Proceed();
    PathHit hit;
    hit.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    hit.instance = hit.hit ? query.CommittedInstanceIndex() : 0;
    hit.geometry = hit.hit ? query.CommittedInstanceID() + query.CommittedGeometryIndex() : 0;
    hit.primitive = hit.hit ? query.CommittedPrimitiveIndex() : 0;
    hit.barycentrics = hit.hit ? query.CommittedTriangleBarycentrics() : float2(0.0);
    hit.distance = hit.hit ? query.CommittedRayT() : tMax;
    return hit;
}

// One glass face of the path, with the local differential geometry the walk needs: an orthonormal frame (dpdu, dpdv)
// in the triangle's plane, the same for every point of a triangle (perpendicularUnit of its normal), and the
// interpolated vertex normal with its derivatives along that frame.
struct ManifoldVertex {
    float3 p;
    float3 dpdu;
    float3 dpdv;
    float3 n;
    float3 dndu;
    float3 dndv;
    float3 ng; // the winding's, out of the glass (its front face is the outside, decision 0170)
    uint instance;
    float ior;
    uint material; // its GpuMaterial, from the seed's hit: the tint and absorption the transport carries (M10 step 7)
};

// The vertex at a glass hit. The normal is renormalized from the corners' blend, n = m / |m|, so its derivative along
// a barycentric direction is (n_k − n_0) / |m| less its part along n; the barycentric edges are orthonormalized and the
// normal's derivatives follow the same linear map, then rotate into the triangle's fixed frame.
// Source: Cycles' mnee_setup_manifold_vertex (structure only).
ManifoldVertex manifoldVertex(SceneTables scene, PathHit hit, float ior, uint material) {
    const SurfaceHit surface = reconstructSurface(scene.geometries[hit.geometry],
                                                  scene.instances[hit.instance].objectToWorld, hit.primitive,
                                                  hit.barycentrics);
    ManifoldVertex v;
    v.p = surface.position;
    v.ng = surface.geometricNormal;
    v.instance = hit.instance;
    v.ior = ior;
    v.material = material;
    const float3 blend = surface.weights.x * surface.cornerNormals[0] + surface.weights.y * surface.cornerNormals[1] +
                         surface.weights.z * surface.cornerNormals[2];
    const float blendLength = max(length(blend), 1e-6);
    v.n = blend / blendLength;
    float3 e1 = surface.corners[1] - surface.corners[0];
    float3 e2 = surface.corners[2] - surface.corners[0];
    float3 dn1 = (surface.cornerNormals[1] - surface.cornerNormals[0]) / blendLength;
    float3 dn2 = (surface.cornerNormals[2] - surface.cornerNormals[0]) / blendLength;
    dn1 -= v.n * dot(v.n, dn1);
    dn2 -= v.n * dot(v.n, dn2);
    const float inverse1 = rsqrt(max(dot(e1, e1), 1e-30));
    e1 *= inverse1;
    dn1 *= inverse1;
    const float along = dot(e1, e2);
    e2 -= along * e1;
    dn2 -= along * dn1;
    const float inverse2 = rsqrt(max(dot(e2, e2), 1e-30));
    e2 *= inverse2;
    dn2 *= inverse2;
    v.dpdu = perpendicularUnit(v.ng);
    v.dpdv = cross(v.ng, v.dpdu);
    // (e1, e2, ng) and (dpdu, dpdv, ng) are both right-handed in one plane: a rotation by θ.
    const float cosine = dot(e1, v.dpdu);
    const float sine = -dot(e2, v.dpdu);
    v.dndu = cosine * dn1 - sine * dn2;
    v.dndv = sine * dn1 + cosine * dn2;
    return v;
}

// A vertex holding nothing, for paths not found.
ManifoldVertex noVertex() {
    ManifoldVertex v;
    v.p = float3(0.0);
    v.dpdu = float3(1.0, 0.0, 0.0);
    v.dpdv = float3(0.0, 1.0, 0.0);
    v.n = float3(0.0, 0.0, 1.0);
    v.dndu = float3(0.0);
    v.dndv = float3(0.0);
    v.ng = float3(0.0, 0.0, 1.0);
    v.instance = 0;
    v.ior = 1.0;
    v.material = 0;
    return v;
}

float2 mul22(float4 m, float2 v) {
    return float2(m.x * v.x + m.y * v.y, m.z * v.x + m.w * v.y);
}

float4 mul22(float4 m, float4 n) {
    return float4(m.x * n.x + m.y * n.z, m.x * n.y + m.y * n.w, m.z * n.x + m.w * n.z, m.z * n.y + m.w * n.w);
}

float determinant22(float4 m) {
    return m.x * m.w - m.y * m.z;
}

// The inverse; false where the block is singular.
bool inverse22(float4 m, out float4 inverse) {
    const float determinant = determinant22(m);
    inverse = float4(0.0);
    if (!(abs(determinant) >= kCausticMinDeterminant)) {
        return false;
    }
    inverse = float4(m.w, -m.y, -m.z, m.x) / determinant;
    return true;
}

// The shading frame (s, t) a vertex's constraint is measured in: dpdu made tangent to the shading normal.
void constraintFrame(ManifoldVertex v, out float3 s, out float3 t, out float sLength) {
    const float along = dot(v.dpdu, v.n);
    s = v.dpdu - along * v.n;
    sLength = max(length(s), 1e-6);
    s /= sLength;
    t = cross(v.n, s);
}

// A vertex's constraint, the generalized half vector h = −(ω_i + η ω_o) / |…| (ω_i toward the surface's side, ω_o
// toward the light's, η the light side's index over the surface side's) in its shading frame, and the 2 x 2 blocks of
// its derivatives (row-major) with respect to the previous vertex (a), itself (b) and the next (c).
struct VertexBlocks {
    float2 constraint;
    float4 a;
    float4 b;
    float4 c;
};

// The blocks of `v` between `previous` and `next`, whose frames are (previousDu, previousDv) and (nextDu, nextDv): zero
// for a point that doesn't move (the surface x, the light point y), which zeroes its block.
// Source: Jakob and Marschner 2012, the appendix's derivatives; Cycles' mnee_compute_constraint_derivatives
// (structure only).
VertexBlocks vertexBlocks(ManifoldVertex v, float3 previous, float3 previousDu, float3 previousDv, float3 next,
                          float3 nextDu, float3 nextDv) {
    float3 wi = previous - v.p;
    float inverseI = 1.0 / max(length(wi), 1e-12);
    float3 wo = next - v.p;
    float inverseO = 1.0 / max(length(wo), 1e-12);
    wi *= inverseI;
    wo *= inverseO;
    const float eta = dot(wi, v.ng) < 0.0 ? 1.0 / v.ior : v.ior;
    float3 h = -(wi + eta * wo);
    const float inverseH = 1.0 / max(length(h), 1e-12);
    h *= inverseH;
    inverseO *= eta * inverseH;
    inverseI *= inverseH;
    float3 s;
    float3 t;
    float sLength;
    constraintFrame(v, s, t, sLength);
    VertexBlocks blocks;
    {
        float3 du = (previousDu - wi * dot(wi, previousDu)) * inverseI;
        float3 dv = (previousDv - wi * dot(wi, previousDv)) * inverseI;
        du = h * dot(du, h) - du;
        dv = h * dot(dv, h) - dv;
        blocks.a = float4(dot(du, s), dot(dv, s), dot(du, t), dot(dv, t));
    }
    {
        float3 du = -v.dpdu * (inverseI + inverseO) + wi * (dot(wi, v.dpdu) * inverseI) +
                    wo * (dot(wo, v.dpdu) * inverseO);
        float3 dv = -v.dpdv * (inverseI + inverseO) + wi * (dot(wi, v.dpdv) * inverseI) +
                    wo * (dot(wo, v.dpdv) * inverseO);
        du = h * dot(du, h) - du;
        dv = h * dot(dv, h) - dv;
        const float along = dot(v.dpdu, v.n);
        float3 dsdu = -(dot(v.dpdu, v.dndu) * v.n + along * v.dndu) / sLength;
        float3 dsdv = -(dot(v.dpdu, v.dndv) * v.n + along * v.dndv) / sLength;
        dsdu -= s * dot(s, dsdu);
        dsdv -= s * dot(s, dsdv);
        const float3 dtdu = cross(v.dndu, s) + cross(v.n, dsdu);
        const float3 dtdv = cross(v.dndv, s) + cross(v.n, dsdv);
        blocks.b = float4(dot(du, s) + dot(h, dsdu), dot(dv, s) + dot(h, dsdv), dot(du, t) + dot(h, dtdu),
                          dot(dv, t) + dot(h, dtdv));
    }
    {
        float3 du = (nextDu - wo * dot(wo, nextDu)) * inverseO;
        float3 dv = (nextDv - wo * dot(wo, nextDv)) * inverseO;
        du = h * dot(du, h) - du;
        dv = h * dot(dv, h) - dv;
        blocks.c = float4(dot(du, s), dot(dv, s), dot(du, t), dot(dv, t));
    }
    blocks.constraint = float2(dot(s, h), dot(t, h));
    return blocks;
}

// The path from the surface point x through the entering face v0 and the leaving face v1 to the light point y.
struct ManifoldPath {
    ManifoldVertex v0;
    ManifoldVertex v1;
};

// Both vertices' blocks along the path.
void pathBlocks(ManifoldPath path, float3 x, float3 y, out VertexBlocks k0, out VertexBlocks k1) {
    k0 = vertexBlocks(path.v0, x, float3(0.0), float3(0.0), path.v1.p, path.v1.dpdu, path.v1.dpdv);
    k1 = vertexBlocks(path.v1, path.v0.p, path.v0.dpdu, path.v0.dpdv, y, float3(0.0), float3(0.0));
}

// The step in each vertex's (dpdu, dpdv) that zeroes the linearized constraints, [[b0, c0], [a1, b1]] dx = C, by its
// block LU factorization. False where a block is singular.
// Source: Kaplanyan, Hanika and Dachsbacher, "The Natural-Constraint Representation of the Path Space", SIGGRAPH 2014,
// figure 2 (solve_matrix_h_to_x); Cycles' mnee_solve_matrix_h_to_x (structure only).
bool solveStep(VertexBlocks k0, VertexBlocks k1, out float2 dx0, out float2 dx1) {
    dx0 = float2(0.0);
    dx1 = float2(0.0);
    float4 inverse0;
    float4 inverse1;
    if (!inverse22(k0.b, inverse0)) {
        return false;
    }
    const float4 factor = mul22(k1.a, inverse0);
    if (!inverse22(k1.b - mul22(factor, k0.c), inverse1)) {
        return false;
    }
    dx1 = mul22(inverse1, k1.constraint - mul22(factor, k0.constraint));
    dx0 = mul22(inverse0, k0.constraint - mul22(k0.c, dx1));
    return true;
}

// Moves a vertex's tentative point back onto its glass: a ray from `origin` (offset to the side the ray leaves by when
// `originNormal` is nonzero) through it, up to twice as far, under the glass mask, to the first hit on `instance`.
bool projectVertex(SceneTables scene, float3 origin, float3 originNormal, float3 tentative, uint instance,
                   out PathHit projected) {
    projected.hit = false;
    float3 direction = tentative - origin;
    const float distance = length(direction);
    if (!(distance > 1e-6)) {
        return false;
    }
    direction /= distance;
    const float3 start = any(originNormal != 0.0)
                             ? offsetRayOrigin(origin, dot(direction, originNormal) > 0.0 ? originNormal : -originNormal)
                             : origin;
    float tMin = 0.0;
    for (uint attempt = 0; attempt < 4; ++attempt) {
        const PathHit hit = traceGlass(scene, start, direction, tMin, 2.0 * distance);
        if (!hit.hit) {
            return false;
        }
        if (hit.instance == instance) {
            projected = hit;
            return true;
        }
        tMin = hit.distance * (1.0 + 1e-5) + 1e-6;
        if (!(tMin < 2.0 * distance)) {
            break; // a ray query's TMin must not exceed its TMax (VUID-RuntimeSpirv-OpRayQueryInitializeKHR-06350)
        }
    }
    return false;
}

// Whether a vertex refracts: its neighbors on opposite sides of its shading normal.
bool refracts(ManifoldVertex v, float3 previous, float3 next) {
    return dot(v.n, previous - v.p) * dot(v.n, next - v.p) < 0.0;
}

// Newton's walk from the seed: each step solves the linearized constraints, moves both vertices by β of the step in
// their tangent planes and projects them back; a step that can't be projected, or after which a vertex no longer
// refracts, is retried at half the size; an accepted one doubles β up to 1. β starts at 0.1: far from the solution the
// linearization overshoots.
// Source: Hanika et al. 2015, §3.4; Cycles' mnee_newton_solver (structure only).
bool walkManifold(SceneTables scene, inout ManifoldPath path, float3 x, float3 xOrigin, float3 xNormal, float3 y) {
    float beta = 0.1;
    bool resolve = true;
    float2 dx0 = float2(0.0);
    float2 dx1 = float2(0.0);
    for (uint iteration = 0; iteration < kCausticIterations; ++iteration) {
        if (resolve) {
            VertexBlocks k0;
            VertexBlocks k1;
            pathBlocks(path, x, y, k0, k1);
            if (max(length(k0.constraint), length(k1.constraint)) < kCausticThreshold) {
                return true;
            }
            if (!solveStep(k0, k1, dx0, dx1)) {
                return false;
            }
        }
        bool shrink = false;
        float3 point0 = path.v0.p - beta * (dx0.x * path.v0.dpdu + dx0.y * path.v0.dpdv);
        // A first step that lands behind the surface goes the other way (Cycles' guard).
        if (dot(point0 - x, xNormal) <= 0.0) {
            point0 = path.v0.p + beta * (dx0.x * path.v0.dpdu + dx0.y * path.v0.dpdv);
        }
        const float3 point1 = path.v1.p - beta * (dx1.x * path.v1.dpdu + dx1.y * path.v1.dpdv);
        PathHit projected0;
        PathHit projected1;
        ManifoldPath tentative = path;
        if (projectVertex(scene, xOrigin, float3(0.0), point0, path.v0.instance, projected0)) {
            tentative.v0 = manifoldVertex(scene, projected0, path.v0.ior, path.v0.material);
            if (projectVertex(scene, tentative.v0.p, tentative.v0.ng, point1, path.v1.instance, projected1)) {
                tentative.v1 = manifoldVertex(scene, projected1, path.v1.ior, path.v1.material);
                if (length(tentative.v0.p - path.v0.p) < kCausticMinProgress &&
                    length(tentative.v1.p - path.v1.p) < kCausticMinProgress) {
                    return false; // stuck, as at the mesh's edge
                }
                shrink = !refracts(tentative.v0, x, tentative.v1.p) || !refracts(tentative.v1, tentative.v0.p, y);
            } else {
                shrink = true;
            }
        } else {
            shrink = true;
        }
        if (shrink) {
            beta *= 0.5;
            resolve = false;
            if (beta < kCausticMinStep) {
                return false;
            }
            continue;
        }
        path = tentative;
        resolve = true;
        beta = min(1.0, 2.0 * beta);
    }
    return false;
}

// |dω_x / dA_y|, the solid angle at the surface point x per area on the light at y through the converged path: the
// first segment's |cos θ_1| / ‖x − x_1‖² times |det ∂x_1/∂y|, the transfer matrix carried back from the light through
// the same LU factorization (Hanika et al.'s eq. 6, |dω_b / dx_c| = G(x_b, x_{b+1}) |T_{b+1}|). The light's own cosine
// is inside the determinant, through the constraint's derivative along the light's plane. 0 where a block is singular.
// Source: Hanika et al. 2015, §3.3; Cycles' mnee_compute_transfer_matrix (structure only).
float generalizedGeometry(ManifoldPath path, float3 x, float3 y, float3 lightNormal) {
    VertexBlocks k0;
    VertexBlocks k1;
    pathBlocks(path, x, y, k0, k1);
    // The last vertex's constraint along the light's plane: its blocks with the light point moving in that plane.
    const float3 lightU = perpendicularUnit(lightNormal);
    const VertexBlocks alongLight =
        vertexBlocks(path.v1, path.v0.p, float3(0.0), float3(0.0), y, lightU, cross(lightNormal, lightU));
    float4 inverse0;
    float4 inverse1;
    if (!inverse22(k0.b, inverse0)) {
        return 0.0;
    }
    const float4 upper = mul22(inverse0, k0.c);
    if (!inverse22(k1.b - mul22(k1.a, upper), inverse1)) {
        return 0.0;
    }
    const float4 transfer = mul22(upper, mul22(inverse1, alongLight.c)); // −U (−L⁻¹ ∂C/∂y)
    const float3 toFirst = path.v0.p - x;
    const float distanceSquared = max(dot(toFirst, toFirst), 1e-30);
    const float cosine = abs(dot(toFirst, path.v0.ng)) * rsqrt(distanceSquared);
    return cosine / distanceSquared * abs(determinant22(transfer));
}

// Whether nothing on the scene's mask meets the segment from `origin` to the glass point `target` before it: the
// closest hit is the target's own glass, at its distance.
bool glassSegmentClear(SceneTables scene, float3 origin, float3 target, uint targetInstance, uint seed) {
    const float3 toTarget = target - origin;
    const float distance = length(toTarget);
    const PathHit hit = traceClosest(scene, origin, toTarget / distance, kMipZero, seed);
    return hit.hit && hit.instance == targetInstance && abs(hit.distance - distance) <= 1e-3 * (1.0 + distance);
}

// The seed: the glass faces along the straight segment from `xOrigin` to the light point y. False unless the segment
// crosses exactly two smooth glass faces of one object: the strategy has no path for y then. manifoldPathTo walks it
// onto the path that refracts at both (walkManifold), false where the walk doesn't converge. Both the sample and the density a BSDF-found
// path takes for MIS run it, so a path takes this strategy's density only where the walk from y's seed comes back to
// it (Hanika et al.'s algorithm 2). Dispersive glass refracts at `wavelength`'s IOR (0: the d line's, M10 step 7).
bool manifoldSeed(SceneTables scene, float3 xOrigin, float3 y, out ManifoldPath path, float wavelength = 0.0) {
    path.v0 = noVertex();
    path.v1 = noVertex();
    const float3 toLight = y - xOrigin;
    const float distance = length(toLight);
    const float3 direction = toLight / max(distance, 1e-12);
    PathHit hits[kCausticVertices];
    float iors[kCausticVertices];
    uint materials[kCausticVertices];
    uint count = 0;
    float tMin = 0.0;
    for (uint step = 0; step < 6; ++step) {
        const PathHit hit = traceGlass(scene, xOrigin, direction, tMin, distance);
        if (!hit.hit) {
            break;
        }
        tMin = hit.distance * (1.0 + 1e-5) + 1e-6;
        if (!(tMin < distance)) {
            break; // a hit at the light's point; a ray query's TMin must not exceed its TMax (VUID-...-06350)
        }
        const GpuGeometry geometry = scene.geometries[hit.geometry];
        const GpuMaterial material = scene.materials[geometry.material];
        if ((material.flags & VCPT_MATERIAL_GLASS) == 0) {
            continue; // another primitive of a glass instance
        }
        const SurfaceHit glassHit =
            reconstructSurface(geometry, scene.instances[hit.instance].objectToWorld, hit.primitive, hit.barycentrics);
        if (!smoothFromRoughness(metallicRoughness(material, glassHit, kMipZero, direction).y) ||
            count == kCausticVertices) {
            return false; // rough glass, or more than one object: the paths' light
        }
        if (count == 0) {
            hits[0] = hit;
            iors[0] = glassIor(material, wavelength);
            materials[0] = geometry.material;
        } else {
            hits[1] = hit;
            iors[1] = glassIor(material, wavelength);
            materials[1] = geometry.material;
        }
        count += 1;
    }
    if (count != kCausticVertices || hits[0].instance != hits[1].instance) {
        return false;
    }
    path.v0 = manifoldVertex(scene, hits[0], iors[0], materials[0]);
    path.v1 = manifoldVertex(scene, hits[1], iors[1], materials[1]);
    return true;
}

bool manifoldPathTo(SceneTables scene, float3 x, float3 xOrigin, float3 xNormal, float3 y, out ManifoldPath path,
                    float wavelength = 0.0) {
    return manifoldSeed(scene, xOrigin, y, path, wavelength) && walkManifold(scene, path, x, xOrigin, xNormal, y);
}

// Fresnel transmission at a face for light arriving from `next`'s side toward `previous`'s (reciprocal either way), and
// the radiance factor (η_x / η_y)² across it.
float faceTransmission(ManifoldVertex v, float3 previous, float3 next, out float radianceScale) {
    const float eta = dot(previous - v.p, v.ng) > 0.0 ? v.ior : 1.0 / v.ior;
    radianceScale = 1.0 / (eta * eta);
    return 1.0 - fresnelDielectric(abs(dot(normalize(next - v.p), v.n)), 1.0 / eta);
}

// Both faces' chance of refraction, Π (1 − F_i): the smooth glass's sampling chooses refraction with 1 − F
// (bsdf.Dielectric), so this is the BSDF strategy's share of its density for the chain, and with the radiance factors
// the light that crosses.
float refractionChance(ManifoldPath path, float3 x, float3 y, out float radianceScale) {
    float scale0;
    float scale1;
    const float chance = faceTransmission(path.v0, x, path.v1.p, scale0) * faceTransmission(path.v1, path.v0.p, y, scale1);
    radianceScale = scale0 * scale1;
    return chance;
}

// A converged path's transport from the light point y to the surface point x, without the surface's BSDF or the
// emission: the direction it arrives from, |dω_x / dA_y|, Π (1 − F_i) and Π (η_x / η_y)², and the emitter's normal on
// the side it's seen from. Valid where the walk converged, the first segment leaves above the geometric surface
// (`xNormal`), and nothing blocks its three segments (to the entering face, across the glass, to the light), each
// traced with its seed's alpha decisions (invariant 4).
struct ManifoldTransport {
    ManifoldPath path;
    float3 direction;
    float geometry;
    float chance;
    float radianceScale;
    // What the glass does to the light's color (M10 step 7): each face's crossing tint and Beer-Lambert's absorption
    // over the segment between them; white for clear glass. It's no part of either strategy's density.
    float3 transmittance;
    float3 lightNormal;
    bool valid;
};

ManifoldTransport manifoldTransport(SceneTables scene, float3 x, float3 xOrigin, float3 xNormal, float3 y,
                                    float3 emitterNormal, uint3 seeds, float wavelength = 0.0) {
    ManifoldTransport result;
    result.valid = false;
    result.direction = xNormal;
    result.geometry = 0.0;
    result.chance = 0.0;
    result.radianceScale = 1.0;
    result.transmittance = float3(1.0);
    result.lightNormal = emitterNormal;
    if (!manifoldPathTo(scene, x, xOrigin, xNormal, y, result.path, wavelength)) {
        return result;
    }
    const ManifoldPath path = result.path;
    result.direction = normalize(path.v0.p - x);
    if (dot(result.direction, xNormal) <= 0.0) {
        return result;
    }
    result.lightNormal = dot(emitterNormal, path.v1.p - y) > 0.0 ? emitterNormal : -emitterNormal;
    result.geometry = generalizedGeometry(path, x, y, result.lightNormal);
    if (!(result.geometry > 0.0 && isfinite(result.geometry))) {
        return result;
    }
    const float3 entering = dot(path.v1.p - path.v0.p, path.v0.ng) > 0.0 ? path.v0.ng : -path.v0.ng;
    const float3 leaving = dot(y - path.v1.p, path.v1.ng) > 0.0 ? path.v1.ng : -path.v1.ng;
    if (!glassSegmentClear(scene, xOrigin, path.v0.p, path.v0.instance, seeds.x) ||
        !glassSegmentClear(scene, offsetRayOrigin(path.v0.p, entering), path.v1.p, path.v1.instance, seeds.y) ||
        !segmentVisible(scene, offsetRayOrigin(path.v1.p, leaving), offsetRayOrigin(y, result.lightNormal), kMipZero,
                        seeds.z)) {
        return result;
    }
    result.chance = refractionChance(path, x, y, result.radianceScale);
    const GpuMaterial inner = scene.materials[path.v0.material];
    result.transmittance = glassCrossingTint(inner) * glassCrossingTint(scene.materials[path.v1.material]) *
                           glassAbsorption(inner, length(path.v1.p - path.v0.p));
    result.valid = result.chance > 0.0;
    return result;
}
