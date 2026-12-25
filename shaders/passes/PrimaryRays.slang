// The primary ray pass: one ray per pixel (through its center unless jittered), alpha-tested inside the ray query's
// candidate loop, written as the 16-byte hit record (decision 0011), with each pixel's analytic motion vector. Plan:
// Real-time frame pipeline, pass 5 (the jitter, Halton (2, 3) or uniform in tests, comes from the host), and Motion
// vectors.
//
// Primary surface replacement (M8 step 9; core.Replacement): with `replaceMirrors` above 0, a ray that meets a mirror
// (a smooth metal, raw GGX α below `replaceMaxAlpha`: a delta lobe, decision 0096; seen from its front) continues along its mirror direction, up to
// `replaceMirrors` mirrors, and the first surface that isn't one fills the hit record, marked replaced, with the whole
// path's length as its distance and its view (virtual eye, the mirrors' product, throughput) in the replacement record.
// A continued ray that misses leaves the last mirror as the hit, unreplaced from there. The motion vector is the
// replaced point's, unfolded into the camera's space: the point and last frame's position of the same surface point
// both through this frame's mirrors (a moving mirror isn't followed, as in RTX Remix). Through a curved mirror the
// virtual point sits at the mirror's image distance instead of the path's length (virtualImageDistance; the metal plan's
// stage 4), unless VCPT_REPLACE_FLAT_MOTION. The motion image's third channel holds how far that moves the motion
// vector from the flat unfolding, in pixels (the curved correction; 0 for flat chains and unreplaced pixels): the
// approximation's error grows with it, and the final resolve trusts the history less (decision 0133). Its fourth is 1
// where a replaced pixel's mirrors include a curved one (its bend at least kFlatMirrorBend; with neither cones nor
// curved motion tracked every mirror reads flat), for the final resolve's curved-mirror measures (decision 0137).
// Source: NVIDIA RTX Remix, geometry_resolver.slangh (MIT; read 2026-10-28): the PSR loop and its virtual motion.
//
// Past near-mirrors (raw GGX α from the delta cutoff, kSmoothAlpha, to replaceMaxAlpha: the metal plan's stage 2,
// the design notes, decision 0130) the replacement drops the lobe's blur and its light
// sampling, so the pass records what passes.LobeFilter puts back: with VCPT_REPLACE_GLOW the light-only emitters along
// each segment after a near-mirror (invisible to every ray, decision 0100; through a replaced near-mirror the replaced
// image owns their light), with VCPT_REPLACE_LOBE the lobe's footprint on the screen, and with VCPT_REPLACE_FOOTPRINT
// specular antialiasing: the glow over the pixel's reflected footprint and the footprint's scale for texture LOD.
//
// Through smooth solid glass (VCPT_REPLACE_GLASS; M10 step 2, stage 3 part 3, the design notes):
// where the camera's first hit is smooth glass, the ray refracts through its body (total internal reflection
// reflects) to the first surface past it, which fills the record with the transmittance as its throughput
// (core.Replacement's refractView). All or nothing: a miss, a rough face, the budget running out inside the body or
// anything else inside it leaves the glass as the hit, unreplaced. A second glass object ends the chain as its record.

import bsdf.Dielectric;
import bsdf.Fresnel;
import bsdf.Ggx;
import core.Bindless;
import core.Camera;
import core.Emission;
import core.Hash;
import core.Packing;
import core.RayOffset;
import core.Replacement;
import core.Reprojection;
import core.Spectral;
import core.Trace;

#include "shared/ReprojectionConstants.h"
#include "shared/ScenePasses.h"

// The smallest metallic a mirror has: replacement throughput is the conductor's Fresnel alone. From
// VCPT_MIRROR_MIN_METALLIC (0.99) with VCPT_REPLACE_STORED_METAL (decision 0235): an 8-bit map stores a fully metallic
// texel as 254 or 255 after JPEG, and from 0.999 the 254s fell back to the unreplaced path in texel-sized patches. A
// texel from 0.99 loses at most 1% dielectric share.
float mirrorMinMetallic(uint replaceFlags) {
    return (replaceFlags & VCPT_REPLACE_STORED_METAL) != 0u ? VCPT_MIRROR_MIN_METALLIC : 0.999;
}

// The GGX α below which `material` is replaced as a mirror: its own cutoff (decision 0157), else the frame's. A
// material only partly a mirror is replaced past delta mirrors alone (decision 0235): the lobe filter blurs a replaced
// texel's image over its lobe, which erased a fabric's gold thread's relief next to unreplaced texels shaded with it.
float mirrorMaxAlpha(GpuMaterial material, bool ownCutoff, PrimaryRaysParams* params) {
    if (ownCutoff) {
        return material.mirrorMaxAlpha;
    }
    if ((material.flags & VCPT_MATERIAL_PARTLY_MIRROR) != 0u &&
        (params.replaceFlags & VCPT_REPLACE_PARTLY_MIRRORS) == 0u) {
        return min(params.replaceMaxAlpha, kSmoothAlpha);
    }
    return params.replaceMaxAlpha;
}

// The GGX α the mirror tests read of a material at a hit; 1, never replaced, under a coat or where anisotropy widens
// the lobe by a delta's α or more (decision 0243): the chain follows a delta or blurs by a round lobe, and a stretched
// near-mirror is neither.
float mirrorTestAlpha(GpuMaterial material, SurfaceHit surface, float coneWidth, float3 direction, float roughness) {
    const float alpha = saturate(roughness) * saturate(roughness);
    if (material.layers == nullptr) {
        return alpha;
    }
    if (material.layers->coatWeight > 0.0) {
        return 1.0; // a coat reflects on its own: never one mirror
    }
    const float along = stretchedAlpha(alpha, materialAnisotropy(material, surface, coneWidth, direction).z);
    return along - alpha < kSmoothAlpha ? along : 1.0;
}

// A segment's closest hit, alpha-tested at the cone's LOD for the path length so far plus the candidate's distance.
struct SegmentHit {
    bool hit;
    uint instance;
    uint geometry;      // the BLAS geometry's index in the scene's table
    uint localGeometry; // within its instance
    uint primitive;
    float2 barycentrics;
    float distance;
    // Whether a candidate of stochastic opacity lay on the segment up to its hit (decided either way): the pixel then
    // sees one layer or another from frame to frame, so it joins the reactive mask (M10 step 4, decision 0191).
    bool stochastic;
};

SegmentHit traceSegment(PrimaryRaysParams* params, float3 origin, float3 direction, float traveled, uint raySeed) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = 1e30;
    const RaytracingAccelerationStructure scene = RaytracingAccelerationStructure(params.tlas);
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(scene, RAY_FLAG_NONE, VCPT_TRACE_MASK_SCENE, ray);
    float nearestStochastic = 1e30; // the nearest candidate of stochastic opacity, hit or passed
    while (query.Proceed()) {
        if (query.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) {
            continue;
        }
        // Alpha-tested geometry is non-opaque (its BLAS geometry lacks OPAQUE): decide here, at the cone's LOD for
        // the candidate's distance.
        const uint instanceIndex = query.CandidateInstanceIndex();
        const uint geometryIndex = query.CandidateInstanceID() + query.CandidateGeometryIndex();
        const uint primitive = query.CandidatePrimitiveIndex();
        const GpuGeometry geometry = params.geometries[geometryIndex];
        const GpuMaterial material = params.materials[geometry.material];
        const SurfaceHit surface = reconstructSurface(geometry, params.instances[instanceIndex].objectToWorld,
                                                      primitive, query.CandidateTriangleBarycentrics());
        const float coneWidth = params.pixelSpread * (traveled + query.CandidateTriangleRayT());
        if (alphaMode(material) == VCPT_ALPHA_STOCHASTIC) {
            nearestStochastic = min(nearestStochastic, query.CandidateTriangleRayT());
        }
        if (candidateIsOpaque(material, surface, coneWidth, direction, raySeed, instanceIndex, geometryIndex,
                              primitive)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    SegmentHit result;
    result.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    result.stochastic = nearestStochastic <= (result.hit ? query.CommittedRayT() : 1e30);
    if (result.hit) {
        result.instance = query.CommittedInstanceIndex();
        result.geometry = query.CommittedInstanceID() + query.CommittedGeometryIndex();
        result.localGeometry = query.CommittedGeometryIndex();
        result.primitive = query.CommittedPrimitiveIndex();
        result.barycentrics = query.CommittedTriangleBarycentrics();
        result.distance = query.CommittedRayT();
    }
    return result;
}

// The light-only emitters' radiance along a segment from `origin` up to `maxDistance` (decision 0100's instances, under
// VCPT_TRACE_MASK_LIGHT_ONLY alone; decision 0126's segment trace), one-sided as every emission lookup, at mip 0 with
// the group multiplier (invariants 5 and 8). Emitters one behind another along the segment are rare (a fixture's quad
// is alone below its lens): a few steps bound the loop, as passes.RestirCommon's pathLightOnlyEmission.
float3 lightOnlyGlow(PrimaryRaysParams* params, float3 origin, float3 direction, float maxDistance) {
    const RaytracingAccelerationStructure scene = RaytracingAccelerationStructure(params.tlas);
    float3 light = float3(0.0);
    float tMin = 0.0;
    for (uint step = 0; step < 4; ++step) {
        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = direction;
        ray.TMin = tMin;
        ray.TMax = maxDistance;
        RayQuery<RAY_FLAG_FORCE_OPAQUE> query;
        query.TraceRayInline(scene, RAY_FLAG_FORCE_OPAQUE, VCPT_TRACE_MASK_LIGHT_ONLY, ray);
        query.Proceed();
        if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT) {
            break;
        }
        const GpuInstance instance = params.instances[query.CommittedInstanceIndex()];
        const GpuGeometry geometry = params.geometries[query.CommittedInstanceID() + query.CommittedGeometryIndex()];
        const GpuMaterial material = params.materials[geometry.material];
        const SurfaceHit surface = reconstructSurface(geometry, instance.objectToWorld, query.CommittedPrimitiveIndex(),
                                                      query.CommittedTriangleBarycentrics());
        const float facing = -dot(direction, surface.geometricNormal);
        if (facing > 0.0 || isDoubleSided(material)) {
            light += emittedRadiance(material, surface.uv, 0.0, params.lightGroups[instance.lightGroup].multiplier,
                                     abs(facing));
        }
        tMin = query.CommittedRayT() * (1.0 + 1e-5) + 1e-6;
        if (!(tMin < maxDistance)) {
            break; // a ray query's TMin must not exceed its TMax (VUID-RuntimeSpirv-OpRayQueryInitializeKHR-06350)
        }
    }
    return light;
}

// The glow over a pixel's reflected footprint: side x side rays over the ray cone's cross-section, a stratified box
// (the pixel's own filter) with a per-pixel, per-frame offset, so the resolve's history averages it. One ray along the
// cone's center finds a reflected troffer smaller than the footprint in some frames and misses it in others: the
// highlight flickers (as four did where a second curved mirror spreads the footprint: decision 0249). `width` and `spread` along and across the last mirror's plane of incidence (`along`, `across`).
// Each ray ends at the center ray's hit, which errs only within a pixel of a silhouette. Source: Amanatides 1984 (cone
// tracing); Akenine-Möller et al. 2019, "Texture Level of Detail Strategies for Real-Time Ray Tracing" (ray cones).
float3 coneGlow(PrimaryRaysParams* params, float3 origin, float3 direction, float maxDistance, float2 width,
                float2 spread, float3 along, float3 across, uint seed, uint side) {
    const float2 offset = float2(float(pcgHash(seed) & 0xFFFFu), float(pcgHash(seed ^ 0x9E3779B9u) & 0xFFFFu)) / 65536.0;
    const float step = 1.0 / float(side);
    float3 light = float3(0.0);
    for (uint i = 0; i < side * side; ++i) {
        const float2 s = (float2(float(i % side), float(i / side)) + offset) * step - 0.5;
        const float3 rayOrigin = origin + s.x * width.x * along + s.y * width.y * across;
        const float3 rayDirection = normalize(direction + s.x * spread.x * along + s.y * spread.y * across);
        light += lightOnlyGlow(params, rayOrigin, rayDirection, maxDistance);
    }
    return step * step * light;
}

// A ray cone's covariance (width², width·spread, spread²) after a straight run of `distance`.
float3 coneTravel(float3 cone, float distance) {
    return float3(cone.x + 2.0 * distance * cone.y + distance * distance * cone.z, cone.y + distance * cone.z, cone.z);
}

// And after a mirror that adds `bend` times the cone's width to its spread.
float3 coneBend(float3 cone, float bend) {
    return float3(cone.x, cone.y + bend * cone.x, cone.z + 2.0 * bend * cone.y + bend * bend * cone.x);
}

// Where a curved mirror chain shows a point: its virtual image's distance from the camera along the camera ray, in the
// paraxial approximation, tracked as a 2 x 2 ray transfer matrix (A, B, C, D) per axis (along and across the plane of
// incidence, as the cones). Read backward from the replaced point, each straight run adds its length to the image's
// distance u, and each mirror of power P (mirrorCurvatures: twice its curvature, with Coddington's oblique factors)
// images u to u / (1 + P u), the mirror equation 1/u + 1/v = 2/R; composed forward from the camera, the chain's map is
// M = T(d0) F(P1) T(d1) ... T(dn), and the distance is M applied to 0, B / D. Flat mirrors keep B / D the path's length.
// A curved mirror's virtual image is the same for every nearby eye, so this frame's and last frame's cameras see the
// still point there and the motion vector follows it: a convex mirror shows the scene shrunk and close behind it, and
// projecting the point at the path's length (the flat unfolding) gave too little parallax, so a moving camera's history
// read slid along the reflected surface (ghosting and flicker inside the metal's reflections, 2026-11-19).
// Source: the ABCD ray transfer matrix (Siegman 1986, "Lasers", chapter 15) and the mirror equation with Coddington's
// equations for oblique incidence (Kingslake and Johnson 2010, "Lens Design Fundamentals", chapter 4).
float4 imageTravel(float4 m, float distance) {
    return float4(m.x, m.x * distance + m.y, m.z, m.z * distance + m.w); // M T(d)
}

float4 imageBend(float4 m, float power) {
    return float4(m.x + m.y * power, m.y, m.z + m.w * power, m.w); // M F(P)
}

// And after a refraction (M10 step 2, stage 3 part 3), in reduced coordinates (height, n times angle; a run inside a
// medium of index n travels d / n, so the image distance comes out in the camera's air): the map [[a, 0], [b, 1 / a]],
// which takes a reduced distance u on the far side to a^2 u / (a b u + 1) on the camera's. Along the plane of incidence
// a = cos θi / cos θt and b = -(n_t cos θt - n_i cos θi) κ / (cos θi cos θt); across it a = 1 and
// b = -(n_t cos θt - n_i cos θi) κ, with κ the face's curvature, convex toward the arriving ray positive (i the
// camera's side, t the far one). A mirror is the case n_t = -n_i, θt = θi: imageBend's 2κ / cos θ and 2κ cos θ. Flat
// faces keep a: through a slab the scene shows closer by its apparent depth.
// Source: Coddington's equations for refraction at oblique incidence (Kingslake and Johnson 2010, "Lens Design
// Fundamentals", chapter 4), as Möbius maps of the reduced distance (Siegman 1986, "Lasers", chapter 15).
float4 imageRefract(float4 m, float a, float b) {
    return float4(m.x * a + m.y * b, m.y / a, m.z * a + m.w * b, m.w / a); // M [[a, 0], [b, 1 / a]]
}

// One axis's image distance from its map, or `traveled` where a concave mirror focuses the chain near or before the
// camera (D near or below 0), where the image is ill-defined.
// Through glass (`inverted`) a ball lens forms a real, inverted image of what's behind it: D below 0 with the image in
// front of the camera (B / D above 0), a fixed point in space all the same, so its distance holds.
float virtualImageDistance(float4 m, float traveled, bool inverted) {
    const float distance = m.y / m.w;
    const bool upright = m.w > 0.1;
    return (upright || (inverted && m.w < -1e-3)) && distance > 0.0 ? distance : traveled;
}

// A mirror's plane of incidence on the screen: its normal, unfolded into the camera's space by `view` (the mirrors
// before it), less its part along the camera ray. At normal incidence it vanishes: any axis (the lobe and the image
// are round there).
float2 planeOfIncidenceOnScreen(Replacement view, float3 normal, float3 cameraDirection, float3 cameraRight,
                                float3 cameraUp) {
    const float3 normalSeen = directionToCamera(view, normal);
    const float3 inPlane = normalSeen - cameraDirection * dot(cameraDirection, normalSeen);
    const float2 onScreen = float2(dot(inPlane, cameraRight), -dot(inPlane, cameraUp));
    return dot(onScreen, onScreen) > 1e-12 ? normalize(onScreen) : float2(1.0, 0.0);
}

// Below this bend (mirrorCurvatures, in either direction) a mirror counts as flat: its radius exceeds 40 m.
static const float kFlatMirrorBend = 0.05;

// How much a mirror bends a ray cone's spread per unit of the cone's width, along the plane of incidence and across it:
// twice the surface's normal curvature in each direction, the first over cos θ (the footprint stretches along the
// surface by 1 / cos θ, and a tilt in the plane turns the reflection by twice the tilt), the second times cos θ (a tilt
// across the plane turns it by 2 cos θ times the tilt). Positive where the mirror is convex seen from its front. The
// curvature is the geometry's per-vertex tensors blended at the hit (vertexCurvatureForm, decision 0158), or with
// `vertexCurvature` off or no tensors, the triangle's own second fundamental form, fitted by least squares to how its
// vertex normals turn along its three edges (Rusinkiewicz 2004, "Estimating Curvatures and Their Derivatives on
// Triangle Meshes", section 3). The per-triangle fit has three equations for three unknowns, so it is constant over the
// triangle and noisy from one to the next, and the lobe filter's blur stepped at every edge of a subdivided mesh
// (triangle-shaped shards in Suzanne's reflections); the per-vertex tensors average each vertex's whole ring and
// interpolate. A flat-shaded triangle reads 0 either way. Normal maps are not curvature: their per-pixel turn is
// already in the pixel's mirror direction.
float2 mirrorCurvatures(SurfaceHit surface, float3 normal, float3 wo, float cosine, GpuGeometry geometry,
                        float3x4 objectToWorld, uint primitive, bool vertexCurvature) {
    const float2 curvature =
        surfaceCurvatures(surface, normal, wo, geometry, objectToWorld, primitive, vertexCurvature);
    return float2(2.0 * curvature.x / max(cosine, 0.1), 2.0 * curvature.y * cosine);
}

// The surface's normal curvature along the plane of incidence of wo about `normal` and across it, convex toward the
// geometric normal's side positive (mirrorCurvatures' blend of tensors or per-triangle fit).
float2 surfaceCurvatures(SurfaceHit surface, float3 normal, float3 wo, GpuGeometry geometry, float3x4 objectToWorld,
                         uint primitive, bool vertexCurvature) {
    const float3 u = perpendicularUnit(surface.geometricNormal);
    const float3 v = cross(surface.geometricNormal, u);
    float3 form;
    if (!vertexCurvature || !vertexCurvatureForm(geometry, objectToWorld, primitive, surface.weights,
                                                 surface.vertexNormal, u, v, form)) {
        form = triangleCurvatureForm(surface, u, v);
    }
    // The plane of incidence's direction on the face; at normal incidence any direction (the lobe is round there).
    const float3 inPlane = wo - normal * dot(normal, wo);
    float2 t = float2(dot(inPlane, u), dot(inPlane, v));
    t = dot(t, t) > 1e-12 ? normalize(t) : float2(1.0, 0.0);
    const float alongCurvature = form.x * t.x * t.x + 2.0 * form.y * t.x * t.y + form.z * t.y * t.y;
    const float acrossCurvature = form.x * t.y * t.y - 2.0 * form.y * t.x * t.y + form.z * t.x * t.x;
    return float2(alongCurvature, acrossCurvature);
}

// One face of smooth glass on the primary ray's chain (M10 step 2, stage 3 part 3): the branch the replacement follows.
struct GlassCrossing {
    bool valid;
    bool refracted;      // or reflected: total internal reflection
    bool inside;         // the next segment runs inside the glass
    float eta;           // the glass's IOR, clamped as bsdf.Glass clamps it
    float3 direction;    // the next segment's
    float3 origin;       // offset to the side the next segment leaves
    float3 normal;       // the face's frame normal, out of the glass
    float3 transmittance; // the refraction's weight, (1 - F) / η'² times the crossing's tint; 1 for a total internal
                          // reflection
    float2 along;        // the image's map along the plane of incidence: a and b (imageRefract), or b alone (imageBend)
    float across;        // and across it, b
};

GlassCrossing failedCrossing() {
    GlassCrossing crossing;
    crossing.valid = false;
    crossing.refracted = false;
    crossing.inside = false;
    crossing.eta = 1.0;
    crossing.direction = float3(0.0, 0.0, 1.0);
    crossing.origin = float3(0.0);
    crossing.normal = float3(0.0, 0.0, 1.0);
    crossing.transmittance = 0.0;
    crossing.along = float2(1.0, 0.0);
    crossing.across = 0.0;
    return crossing;
}

// The smooth glass sample's transmission branch at a face, deterministically (total internal reflection reflects), in
// the reference's frame: z out of the glass along the vertex normal, or the geometric normal where the two disagree
// about the ray's side; the next ray offset to the side it leaves; the IOR clamped into the BSDF tables' range. Its
// weight is the smooth sample's for the refraction times the probability of choosing it, so the other branch (the
// reflection, weight F) is exactly what the replacement leaves out. With `curvature`, the face's bend of the virtual
// image (imageRefract and imageBend), from its curvature as the mirrors read it.
// Source: the reference's glass vertex (passes.Reference, decision 0170); bsdf.Dielectric's smooth sample (pbrt-v4,
// DielectricBxDF::Sample_f).
GlassCrossing crossGlass(PrimaryRaysParams* params, GpuMaterial material, float ior, SurfaceHit surface,
                         GpuGeometry geometry, float3x4 objectToWorld, uint primitive, float3 direction, bool curvature,
                         bool vertexCurvature) {
    GlassCrossing crossing = failedCrossing();
    const float eta = ior <= 1.0 + kIndexMatched ? 1.0 : clamp(ior, params.glassEtaMin, params.glassEtaMax);
    const float3 wo = -direction;
    const bool front = dot(wo, surface.geometricNormal) > 0.0;
    const float3 normal =
        (dot(wo, surface.vertexNormal) > 0.0) == front ? surface.vertexNormal : surface.geometricNormal;
    const float cosOut = dot(wo, normal);
    if (cosOut == 0.0) {
        return crossing;
    }
    float3 next;
    float etaRatio;
    crossing.refracted = refractThrough(wo, normal, eta, next, etaRatio);
    if (crossing.refracted) {
        crossing.transmittance =
            glassCrossingTint(material) * ((1.0 - fresnelDielectric(cosOut, eta)) / (etaRatio * etaRatio));
    } else {
        next = 2.0 * cosOut * normal - wo;
        crossing.transmittance = 1.0;
    }
    const float3 outward = surface.geometricNormal;
    const bool leavesOutside = dot(next, outward) > 0.0;
    crossing.valid = true;
    crossing.inside = !leavesOutside;
    crossing.eta = eta;
    crossing.direction = next;
    crossing.origin = offsetRayOrigin(surface.position, leavesOutside ? outward : -outward);
    crossing.normal = normal;
    if (curvature) {
        // Convex toward the arriving ray positive: from inside, the face's other side.
        const float2 kappa = (front ? 1.0 : -1.0) * surfaceCurvatures(surface, normal, wo, geometry, objectToWorld,
                                                                      primitive, vertexCurvature);
        const float cosIn = abs(cosOut);
        const float cosNext = abs(dot(next, normal));
        if (crossing.refracted) {
            const float indexIn = front ? 1.0 : eta;
            const float indexNext = front ? eta : 1.0;
            const float power = indexNext * cosNext - indexIn * cosIn;
            crossing.along = float2(cosIn / max(cosNext, 0.05), -power * kappa.x / max(cosIn * cosNext, 0.01));
            crossing.across = -power * kappa.y;
        } else {
            crossing.along = float2(1.0, 2.0 * kappa.x / max(cosIn, 0.1));
            crossing.across = 2.0 * kappa.y * cosIn;
        }
    } else if (crossing.refracted) {
        crossing.along.x = abs(cosOut) / max(abs(dot(next, normal)), 0.05);
    }
    return crossing;
}

// The interfaces a chain through glass alone may cross (decision 0178): a sphere seen through a cube takes five or more
// where the ray reflects inside the sphere, and cut short at four (decision 0159's mirrors, which stay there: more
// raised the metal room's lattice on Suzanne from 2.6 to 6.5) the chain shaded the sphere's face at one sample, black
// and white speckles 18% dark where the reference is smooth. A brilliant-cut gem (decision 0180) reflects inside
// itself past eight: at 8, 3.7% of the gem's pixels changed by more than 32 levels from one seed to another in motion,
// at 16 2.1%, at 32 0.8%; only chains that need them pay for the extra crossings. A long slab seen at its end is a
// light guide (decision 0207): the chain reflects inside along it, past 32 at a Backrooms slab's narrow end, which fell
// back to the face, grainy and colored; at 64 it matches 256 there (0.0014% of pixels apart by more than 16 levels).
static const uint kGlassInterfaces = 64;

// Dispersion's band chains (decision 0200): a word with no landing; a landing on another surface than the record's,
// or seen through other faces, which shows the pixel's light less its emission; the key's bits in the fourth word,
// the rest flagging the bands whose word is the emission they see (RGB9E5).
static const uint kNoBand = 0xFFFFFFFFu;
static const uint kBandElsewhere = 0xFFFFFFFEu;
static const uint kBandKeyMask = 0x0FFFFFFFu;
static const uint kBandEmissionShift = 28;

// Where a band's chain lands: the point, whether it is on the record's own instance, and the emission it sees there
// through the chain's transmittance (0 on a surface that doesn't emit).
struct BandLanding {
    bool landed;
    bool onRecord;
    float3 position;
    float3 emission;
};

// The primary chain again at one wavelength, for dispersion (decision 0200): through panes straight on and glass by
// the wavelength's IOR (core.Spectral, by core.Scene's glassIor), on the main loop's rules for entering glass (seen
// first or after glass alone, two objects at most, smooth only, its interface budget), ending on the first surface
// that is neither, which must be the record's instance `wanted`. A mirror ends it: a chain that leaves glass for a
// mirror gets no landing, and its pixel doesn't disperse that band.
BandLanding bandLanding(PrimaryRaysParams* params, float3 origin, float3 direction, float wavelength, uint raySeed,
                        uint wanted) {
    BandLanding landing;
    landing.landed = false;
    landing.onRecord = false;
    landing.position = float3(0.0);
    landing.emission = float3(0.0);
    float traveled = 0.0;
    float3 throughput = float3(1.0);
    uint glassMaterial = 0;
    bool insideGlass = false;
    bool glassOnly = true;
    uint glassObjects = 0;
    for (uint mirrors = 0;; ++mirrors) {
        const SegmentHit hit =
            traceSegment(params, origin, direction, traveled, mirrors == 0 ? raySeed : pcgHash(raySeed + mirrors));
        if (!hit.hit) {
            return landing;
        }
        traveled += hit.distance;
        if (insideGlass) {
            throughput *= glassAbsorption(params.materials[glassMaterial], hit.distance);
        }
        const GpuInstance instance = params.instances[hit.instance];
        const GpuGeometry geometry = params.geometries[hit.geometry];
        // Through the record's quantization, as the main loop's surface.
        const PrimaryHit decoded = decodePrimaryHit(
            encodePrimaryHit(hit.instance, hit.localGeometry, hit.primitive, hit.barycentrics, traveled));
        const SurfaceHit surface =
            reconstructSurface(geometry, instance.objectToWorld, decoded.primitive, decoded.barycentrics);
        const GpuMaterial material = params.materials[geometry.material];
        const bool glassHit = (material.flags & VCPT_MATERIAL_GLASS) != 0;
        const bool paneHit = (material.flags & VCPT_MATERIAL_THIN_GLASS) != 0;
        if (!glassHit && !paneHit && !insideGlass && hit.instance != wanted && params.replaceMirrors > 0u) {
            // A mirror the main loop reflects off (its test without the shading normal's): the chain left glass for a
            // mirror, so no landing. Taken as landing elsewhere, the band lost the record's emission (passes.Dispersion),
            // and a lamp seen through dispersive glass in a mirror went dark.
            const float coneWidth = params.pixelSpread * traveled;
            const float2 metalRough = metallicRoughness(material, surface, coneWidth, direction);
            const bool ownCutoff = (params.replaceFlags & VCPT_REPLACE_MATERIALS) != 0 &&
                                   material.mirrorMaxAlpha > params.replaceMaxAlpha;
            const float alpha = mirrorTestAlpha(material, surface, coneWidth, direction, metalRough.y);
            const bool facing = isDoubleSided(material) || dot(direction, surface.geometricNormal) < 0.0;
            if ((ownCutoff || metalRough.x >= mirrorMinMetallic(params.replaceFlags)) &&
                alpha < mirrorMaxAlpha(material, ownCutoff, params) && facing) {
                return landing;
            }
        }
        if ((!glassHit && !paneHit) || (insideGlass && !glassHit)) { // as the main loop's ends
            landing.landed = true;
            landing.onRecord = hit.instance == wanted;
            landing.position = surface.position;
            // One-sided as the reference, at mip 0; the camera sees it (display-only emitters too).
            if (dot(direction, surface.geometricNormal) < 0.0 || isDoubleSided(material)) {
                landing.emission =
                    throughput * emittedRadiance(material, surface.uv, 0.0,
                                                 params.lightGroups[instance.lightGroup].multiplier,
                                                 abs(dot(direction, surface.geometricNormal)));
            }
            return landing;
        }
        // The main loop's cap with glass replaced, which the bands always are: glassOnly, which a second pane clears,
        // cut them at replaceMirrors where the main chain went on, and the pixel lost its dispersion.
        if (mirrors >= max(params.replaceMirrors, kGlassInterfaces)) {
            return landing;
        }
        const float coneWidth = params.pixelSpread * traveled;
        const float roughness = saturate(metallicRoughness(material, surface, coneWidth, direction).y);
        if (paneHit && !insideGlass) {
            if (!smoothFromRoughness(roughness)) {
                return landing;
            }
            const PaneCrossing pane = paneCrossing(material, surface, direction, coneWidth);
            throughput *= pane.slab.transmittance * pane.tint;
            glassOnly = glassOnly && mirrors == 0;
            origin = offsetRayOrigin(surface.position, -pane.geometricNormal);
            continue;
        }
        if (!glassHit || !(insideGlass || (glassOnly && glassObjects < 2u)) || !smoothFromRoughness(roughness)) {
            return landing;
        }
        const GlassCrossing crossing = crossGlass(params, material, glassIor(material, wavelength), surface, geometry,
                                                  instance.objectToWorld, decoded.primitive, direction, false, false);
        if (!crossing.valid) {
            return landing;
        }
        if (!insideGlass) {
            ++glassObjects;
        }
        throughput *= crossing.transmittance;
        insideGlass = crossing.inside;
        glassMaterial = geometry.material;
        origin = crossing.origin;
        direction = crossing.direction;
    }
    return landing;
}

// Each band's landing against the record's surface (PrimaryRaysParams::dispersion), where the record is a surface
// reached through glass; kNoBand otherwise. A band that lands on an emitter keeps the emission it sees instead, which
// needs no neighbor: a gem's fire is mostly the lights seen through it, each band through its own facets. The fourth
// word keys the chain by the glass faces it crossed: each object, and each flat face's triangle (a smooth-shaded face
// bends the image smoothly from one triangle to the next, a flat one doesn't), so passes.Dispersion maps the screen to
// the surface only between pixels seen through the same facets.
// Each band's wavelength steps across the band by the golden ratio's fraction a frame. Shared by every pixel, that is
// a drift of 0.382 band widths a frame one way and a jump back as it wraps, which every fringe followed at once: still,
// the final resolve averages it, but in motion its neighborhood clip cuts the history to this frame's wavelengths, and
// the fire slid and skipped. With VCPT_REPLACE_DISPERSION_PIXEL_JITTER each pixel adds its own offset, the R2
// sequence's over the screen, so a neighborhood holds wavelengths across each band: the clip's box spans the band's
// colors and keeps the history (decision 0208).
// Source: Roberts, "The Unreasonable Effectiveness of Quasirandom Sequences" (2018): the R2 sequence's plastic-number
// constants as a spatial dither.
float bandJitter(PrimaryRaysParams* params, uint2 pixel) {
    if ((params.replaceFlags & VCPT_REPLACE_DISPERSION_PIXEL_JITTER) == 0) {
        return params.dispersionJitter;
    }
    return frac(params.dispersionJitter + 0.7548776662 * float(pixel.x) + 0.5698402910 * float(pixel.y));
}

// `dark`: the n_d chain ended at no throughput, its record a glass face (decisions 0211 and 0240). The pixel has no
// color of its own for a band to take, and no surface to find it on, but a band may still see a light.
uint4 bandLandings(PrimaryRaysParams* params, float3 origin, float3 direction, uint raySeed, uint4 record,
                   uint chainKey, float jitter, bool dark) {
    uint4 bands = uint4(kNoBand, kNoBand, kNoBand, chainKey & kBandKeyMask);
    const PrimaryHit ended = decodePrimaryHit(record);
    if (!ended.hit || !ended.replaced) {
        return bands;
    }
    const GpuInstance instance = params.instances[ended.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + ended.localGeometry];
    if (!dark && (params.materials[geometry.material].flags & (VCPT_MATERIAL_GLASS | VCPT_MATERIAL_THIN_GLASS)) != 0) {
        return bands; // a glass face the chain fell back to
    }
    const SurfaceHit surface =
        reconstructSurface(geometry, instance.objectToWorld, ended.primitive, ended.barycentrics);
    const float3 tangent = perpendicularUnit(surface.geometricNormal);
    const float3 bitangent = cross(surface.geometricNormal, tangent);
    for (uint band = 0; band < kDispersionBands; ++band) {
        const BandLanding landing = bandLanding(params, origin, direction,
                                                bandWavelength(band, jitter), raySeed, dark ? ~0u : ended.instance);
        if (any(landing.emission > 0.0)) {
            bands[band] = packRgb9e5(landing.emission);
            bands.w |= 1u << (kBandEmissionShift + band);
        } else if (dark) {
            continue;
        } else if (landing.onRecord) {
            const float3 d = landing.position - surface.position;
            bands[band] = packTwoHalves(float2(dot(d, tangent), dot(d, bitangent)));
        } else if (landing.landed) {
            bands[band] = kBandElsewhere;
        }
    }
    return bands;
}

// The pass, with `glassChains` the chain through glass (VCPT_REPLACE_GLASS): its code raised the pass from 0.76 to 0.97 ms
// in the Backrooms, which has no glass (2026-12-02), so the frame picks the entry point `withGlass` only where a
// material is glass (SceneBindings::glass), as the cache's training does. Both are built at startup.
void primaryRays<let glassChains : bool>(uint3 threadId, PrimaryRaysParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const uint pixelIndex = threadId.y * params.size.x + threadId.x;
    const float2 pixelPoint = float2(threadId.xy) + params.jitter;
    const CameraRay camera = cameraRay(params.viewToWorld, params.tanHalfFovY, params.size, pixelPoint);
    const uint raySeed = pcgHash(pixelIndex ^ pcgHash(params.frameIndex));

    uint4 record = encodePrimaryMiss();
    PreviousSurface previous = previousMiss();
    float3 position = float3(0.0);
    Replacement seen = noReplacement(camera.origin); // the view the record's surface is seen through
    Replacement view = seen;                          // the view the next segment is traced in
    bool curvedChain = false; // whether the next segment's view crossed a curved mirror
    bool seenCurved = false;  // and `seen`'s
    float3 origin = camera.origin;
    float3 direction = camera.direction;
    float traveled = 0.0;
    // The glow and the lobe past near-mirrors. The lobe: a near-mirror with GGX α turns a microfacet slope s into a
    // reflected direction 2s off the mirror direction in the plane of incidence and 2s cos θ across it. Its size on the
    // screen is the lobe's width at the replaced point over the pixel's width there, both carried as ray cones along
    // the path, one along the plane of incidence and one across it (index 0 and 1): the pixel's cone starts at the
    // camera with the pixel's angle, each lobe's cone at its mirror with width 0 and spread 2α. A curved mirror widens
    // both spreads by twice its curvature times their width (mirrorCurvatures), so a convex mirror's reflection packs
    // more of the scene into a pixel and the lobe covers fewer pixels; on a flat mirror this is (T - D) / T times
    // 2α / pixelAngle. Independent lobes add in quadrature, so the lobe's cone is a covariance (width², width·spread,
    // spread²) propagated linearly (Akenine-Möller et al. 2019 and 2021, ray cones; Igehy 1999, ray differentials).
    const bool recordGlow = (params.replaceFlags & VCPT_REPLACE_GLOW) != 0;
    const bool recordLobe = (params.replaceFlags & VCPT_REPLACE_LOBE) != 0;
    const bool footprintAA = (params.replaceFlags & VCPT_REPLACE_FOOTPRINT) != 0;
    const bool trackCones = recordLobe || footprintAA;
    const float pixelAngle = 2.0 * params.tanHalfFovY / float(params.size.y);
    const float3 cameraRight = float3(params.viewToWorld[0][0], params.viewToWorld[1][0], params.viewToWorld[2][0]);
    const float3 cameraUp = float3(params.viewToWorld[0][1], params.viewToWorld[1][1], params.viewToWorld[2][1]);
    float3 glow = float3(0.0);
    float2 pixelWidth = float2(0.0);
    float2 pixelSpread = float2(pixelAngle);
    float3 lobeAlong = float3(0.0);  // covariance of the lobes' cone along the plane of incidence
    float3 lobeAcross = float3(0.0); // and across it
    bool anyNearMirror = false;
    float2 axis = float2(0.0);
    bool afterNearMirror = false; // the segment being traced leaves a near-mirror (not a delta)
    bool passedNearMirror = false; // any segment did
    float3 lastNormal = float3(0.0); // the last mirror's normal: its plane of incidence orients the cones
    const bool curvedMotion = (params.replaceFlags & VCPT_REPLACE_FLAT_MOTION) == 0;
    const bool vertexCurvature = (params.replaceFlags & VCPT_REPLACE_VERTEX_CURVATURE) != 0;
    float4 imageAlong = float4(1.0, 0.0, 0.0, 1.0); // the virtual image's ray transfer maps (virtualImageDistance)
    float4 imageAcross = imageAlong;
    float2 imageDistance = float2(0.0); // the recorded surface's, along and across the plane of incidence
    // The plane of incidence on the screen at the first face that bends the image. Any unit axis is right where none
    // does (a pane, crossed straight on); none at all projected the motion seen through a pane to 0.
    float2 imageAxis = float2(1.0, 0.0);
    bool imageAxisFound = false;
    float4 firstFacet = float4(0.0);    // the first mirror's face normal, and 1 if its triangle is flat (facets)
    // Through glass: the camera's first hit (where the glass's leftover light starts, passes.Indirect); the glass object
    // the chain is crossing, as its entry face left the record, where a chain that can't finish it falls back to; whether
    // the segment being traced is inside the glass, at what IOR; whether the record is a glass face the chain went on
    // through; whether every interface so far was glass, so a second glass object may be crossed too (its leftover
    // light then follows the first's); and how many objects it entered: passes.Indirect's leftover light follows two, so
    // a third ends the chain as its record (decision 0178).
    const bool replaceGlass = glassChains && (params.replaceFlags & VCPT_REPLACE_GLASS) != 0;
    uint4 firstRecord = record;
    uint4 fallbackRecord = record;
    PreviousSurface fallbackPrevious = previous;
    float3 fallbackPosition = position;
    Replacement fallbackSeen = seen;
    bool fallbackCurved = false;
    float2 fallbackImage = float2(0.0);
    bool insideGlass = false;
    float glassEta = 1.0;
    uint glassMaterial = 0; // the glass the chain is inside: its absorption along the segment (M10 step 7)
    bool throughGlass = false;
    // The last interface is the pane the camera sees first, crossed straight on: the only pane whose reflection
    // glassReflections finds, so the only one the chain may leave dark.
    bool throughPane = false;
    bool glassOnly = true;
    uint glassObjects = 0;
    bool dispersive = false; // the chain crossed dispersive glass (decision 0200)
    // A glass object seen through mirrors (VCPT_REPLACE_GLASS_IN_MIRRORS, decision 0203): its entry face, and the
    // direction and the mirrors' throughput the chain arrived with, where its leftover light starts.
    const bool glassInMirrors = replaceGlass && (params.replaceFlags & VCPT_REPLACE_GLASS_IN_MIRRORS) != 0;
    bool mirroredGlass = false;
    // Whether the chain reflected off a mirror: glassOnly also clears at a pane past the first (the loop counts every
    // interface), and two panes before solid glass are no mirror (the first pane's reflection stays the leftover light).
    bool crossedMirror = false;
    // The mirrors reflected off so far (at most replaceMirrors; glass interfaces count toward kGlassInterfaces alone),
    // the glass objects entered since the last of them, and whether the camera's first hit is glass (solid or a pane):
    // glass the camera sees through before a mirror keeps its own leftover light beside the mirrored glass's.
    uint reflections = 0;
    uint objectsSinceMirror = 0;
    bool firstGlass = false;
    uint4 mirroredGlassFace = record;
    float3 mirroredIncident = float3(0.0);
    float3 mirroredThroughput = float3(1.0);
    uint chainKey = 0;       // and which glass faces: the objects, and the flat faces' triangles (bandLandings)
    bool reactive = false; // any segment met a surface of stochastic opacity
    for (uint mirrors = 0;; ++mirrors) {
        // Each segment its own hashed alpha decisions (invariant 4).
        const SegmentHit hit = traceSegment(params, origin, direction, traveled, mirrors == 0 ? raySeed
                                                                                             : pcgHash(raySeed + mirrors));
        reactive = reactive || hit.stochastic;
        if (!hit.hit) {
            if (throughPane || (throughGlass && !insideGlass && seen.replaced)) {
                // Out of the glass into nothing (a room's open side): nothing is seen through it, so the last face is
                // the record at no throughput, as where the chain ends inside (below), and what the glass reflects is
                // the leftover light, glassReflections' as anywhere. Falling back to the first face shaded it at one
                // path sample a pixel, whose few paths back into the room read as bright grain on black, over a third
                // of a brilliant-cut diamond in an open room.
                record = markReplaced(record);
                seen = throughPane ? view : seen;
                seen.throughput = float3(0.0);
            } else if (throughGlass) {
                record = fallbackRecord; // the glass object's entry face, as the chain found it
                previous = fallbackPrevious;
                position = fallbackPosition;
                seen = fallbackSeen;
                seenCurved = fallbackCurved;
                imageDistance = fallbackImage;
            }
            break; // a miss past a mirror leaves the mirror as the hit
        }
        throughGlass = false;
        throughPane = false;
        if (afterNearMirror && recordGlow) {
            if (footprintAA) {
                float3 across = cross(direction, lastNormal);
                across = dot(across, across) > 1e-12 ? normalize(across) : perpendicularUnit(direction);
                // Two rays a side on a flat mirror, more as curved ones spread the footprint past a flat chain's.
                const float spread = sqrt(abs(pixelWidth.x * pixelWidth.y)) / (pixelAngle * max(traveled, 1e-6));
                // The 0.01: a flat chain's spread is 1 only to rounding, which must not add a ray a side.
                const uint side = clamp(uint(ceil(min(2.0 * spread, 32.0) - 0.01)), 2u, max(params.glowMaxSide, 2u));
                glow += view.throughput * coneGlow(params, origin, direction, hit.distance, pixelWidth, pixelSpread,
                                                   cross(across, direction), across, pcgHash(raySeed ^ (mirrors + 1u)),
                                                   side);
            } else {
                glow += view.throughput * lightOnlyGlow(params, origin, direction, hit.distance);
            }
        }
        traveled += hit.distance;
        if (insideGlass) {
            view.throughput *= glassAbsorption(params.materials[glassMaterial], hit.distance);
        }
        const float reducedDistance = insideGlass ? hit.distance / glassEta : hit.distance;
        imageAlong = imageTravel(imageAlong, reducedDistance);
        imageAcross = imageTravel(imageAcross, reducedDistance);
        if (trackCones) {
            pixelWidth += pixelSpread * hit.distance;
            lobeAlong = coneTravel(lobeAlong, hit.distance);
            lobeAcross = coneTravel(lobeAcross, hit.distance);
        }
        record = encodePrimaryHit(hit.instance, hit.localGeometry, hit.primitive, hit.barycentrics, traveled);
        // From the record as stored (quantized barycentrics), so the validity function, which reads records, rebuilds
        // exactly this point.
        const GpuInstance instance = params.instances[hit.instance];
        const GpuGeometry geometry = params.geometries[hit.geometry];
        const PrimaryHit decoded = decodePrimaryHit(record);
        previous = previousSurface(instance, geometry, decoded);
        const SurfaceHit surface =
            reconstructSurface(geometry, instance.objectToWorld, decoded.primitive, decoded.barycentrics);
        position = surface.position;
        seen = view;
        seenCurved = curvedChain;
        imageDistance = float2(virtualImageDistance(imageAlong, traveled, seen.glass),
                               virtualImageDistance(imageAcross, traveled, seen.glass));
        if (mirrors > 0) {
            record = markReplaced(record);
        } else {
            firstRecord = record;
        }
        if (mirrors >= (replaceGlass ? max(params.replaceMirrors, kGlassInterfaces) : params.replaceMirrors)) {
            // Still inside glass past kGlassInterfaces faces (a thin slab seen through its end, a light pipe: total
            // internal reflection every few centimeters along it): the reference's paths end there too, at its 64
            // scattering vertices (the plan's cap, Mitsuba's max_depth 65), so the chain carries no light past this
            // point. Its throughput is zero; the faces' reflections, the leftover light, are glassReflections' as
            // anywhere. Falling back to the glass object's entry face instead shaded it at one path sample a pixel,
            // whose rare paths out of the slab read as sparse speckles on black in motion (decision 0211). A surface
            // inside the glass that isn't its glass ends the chain lit, as below (decision 0202), at this hit too.
            if (insideGlass && (params.materials[geometry.material].flags & VCPT_MATERIAL_GLASS) != 0) {
                seen.throughput = float3(0.0);
            }
            break;
        }

        // A mirror: a smooth metal, whose lobe is a delta (decision 0096), seen from its front. Its throughput is the
        // delta's reflectance, the conductor's F82 at the mirror angle, so the replacement is exact.
        const GpuMaterial material = params.materials[geometry.material];
        const float coneWidth = params.pixelSpread * traveled;
        const float2 metalRough = metallicRoughness(material, surface, coneWidth, direction);
        const float3 wo = -direction;
        const float roughness = saturate(metalRough.y);
        // A material with its own mirror cutoff (decision 0157) is a mirror up to it whatever its metallic: a metalness
        // map's few darker texels, and its mips near them, would otherwise fall back to the unreplaced path in patches.
        // Its throughput stays the conductor's Fresnel below, so those texels reflect as full metal.
        const bool ownCutoff = (params.replaceFlags & VCPT_REPLACE_MATERIALS) != 0 &&
                               material.mirrorMaxAlpha > params.replaceMaxAlpha;
        const bool glassHit = (material.flags & VCPT_MATERIAL_GLASS) != 0;
        if (mirrors == 0) {
            firstGlass = glassHit || (material.flags & VCPT_MATERIAL_THIN_GLASS) != 0;
        }
        // Thin glass (M10 step 3, stage 3 part 3): a smooth pane passes the chain straight on, neither bent nor
        // displaced, its throughput t' times the tint; what it reflects, r', is leftover light (glassReflections,
        // where the pane is the camera's first hit). Deterministic: the camera never chooses between the two. Not
        // inside solid glass. A pane the camera sees first keeps the chain through glass alone, so solid glass behind
        // it is entered as if seen directly (glassReflections follows its leftover light through the pane, M10 step 7:
        // stopped there, such a glass object was shaded at one path sample a pixel, 3 to 5 times noisier at the
        // camera in the Backrooms' glass room). Past any other pane no solid glass object is entered: its face is then
        // the record.
        if ((material.flags & VCPT_MATERIAL_THIN_GLASS) != 0 && !insideGlass) {
            if (!replaceGlass || !smoothFromRoughness(roughness)) {
                break;
            }
            const PaneCrossing pane = paneCrossing(material, surface, direction, coneWidth);
            view = refractView(view, position, direction, direction, 1.0);
            view.throughput *= pane.slab.transmittance * pane.tint;
            if (mirrors == 0) {
                firstFacet = float4(surface.geometricNormal, 0.0);
            }
            glassOnly = glassOnly && mirrors == 0;
            throughPane = mirrors == 0;
            origin = offsetRayOrigin(surface.position, -pane.geometricNormal);
            continue;
        }
        // A surface inside a glass object that isn't its glass (a slab standing on the floor: the floor under it) ends
        // the chain, seen through the glass as the reference sees it, the record already this hit (decision 0202).
        // Falling back to the glass face left such a seam shaded at one path sample a pixel, a noisy line along the
        // Backrooms' window slab's foot. The leftover light's reflections inside end there with nothing, as before.
        if (insideGlass && !glassHit && replaceGlass) {
            break;
        }
        if (glassHit || insideGlass) {
            // Smooth glass the camera sees first, or after glass alone, and its faces from inside (glass is never a
            // mirror here).
            const bool goesOn = replaceGlass && glassHit &&
                                (insideGlass || (glassOnly && glassObjects < 2u) ||
                                 (glassInMirrors && crossedMirror && objectsSinceMirror == 0u && !mirroredGlass)) &&
                                smoothFromRoughness(roughness);
            const GlassCrossing crossing =
                goesOn ? crossGlass(params, material, material.ior, surface, geometry, instance.objectToWorld,
                                    decoded.primitive, direction, trackCones || curvedMotion, vertexCurvature)
                       : failedCrossing();
            if (!crossing.valid) {
                if (insideGlass) {
                    record = fallbackRecord; // the glass object's entry face, as the chain found it
                    previous = fallbackPrevious;
                    position = fallbackPosition;
                    seen = fallbackSeen;
                    seenCurved = fallbackCurved;
                    imageDistance = fallbackImage;
                }
                break;
            }
            if (!insideGlass) {
                // Into a glass object: where the chain falls back to if it can't cross it.
                ++glassObjects;
                ++objectsSinceMirror;
                if (crossedMirror && !mirroredGlass) {
                    mirroredGlass = true;
                    mirroredGlassFace = record;
                    mirroredIncident = direction;
                    mirroredThroughput = view.throughput;
                }
                fallbackRecord = record;
                fallbackPrevious = previous;
                fallbackPosition = position;
                fallbackSeen = seen;
                fallbackCurved = seenCurved;
                fallbackImage = imageDistance;
            }
            if (crossing.refracted) {
                imageAlong = imageRefract(imageAlong, crossing.along.x, crossing.along.y);
                imageAcross = imageRefract(imageAcross, 1.0, crossing.across);
                view = refractView(view, position, direction, crossing.direction, crossing.transmittance);
            } else {
                imageAlong = imageBend(imageAlong, crossing.along.y);
                imageAcross = imageBend(imageAcross, crossing.across);
                view = reflectView(view, position, crossing.normal, float3(1.0));
            }
            if (!imageAxisFound) {
                imageAxis = planeOfIncidenceOnScreen(noReplacement(camera.origin), crossing.normal, camera.direction,
                                                     cameraRight, cameraUp);
                imageAxisFound = true;
            }
            if (mirrors == 0) {
                firstFacet = float4(surface.geometricNormal, 0.0);
            }
            curvedChain = curvedChain || abs(crossing.along.y) >= kFlatMirrorBend || abs(crossing.across) >= kFlatMirrorBend;
            afterNearMirror = false;
            lastNormal = crossing.normal;
            insideGlass = crossing.inside;
            glassEta = crossing.eta;
            glassMaterial = geometry.material;
            // The bands retrace the chain from the camera through glass alone: glass seen in a mirror refracts at n_d.
            dispersive = dispersive || (glassDispersion(material) > 0.0 && glassOnly);
            // A flat face by its corners' normals, not the hit's interpolated one: on a smooth-shaded sphere that one
            // meets the facet's normal near every triangle's center, and keying those spots by their triangle cut
            // the bands' view into a disc around each (the lead crystal ball's circles, 2026-12-08).
            const bool flatFace = dot(surface.cornerNormals[0], surface.geometricNormal) > 0.9999 &&
                                  dot(surface.cornerNormals[1], surface.geometricNormal) > 0.9999 &&
                                  dot(surface.cornerNormals[2], surface.geometricNormal) > 0.9999;
            chainKey = pcgHash(chainKey ^ pcgHash(hit.instance * 0x9E3779B9u + (flatFace ? decoded.primitive : ~0u)));
            throughGlass = true;
            origin = crossing.origin;
            direction = crossing.direction;
            continue;
        }
        const float maxAlpha = mirrorMaxAlpha(material, ownCutoff, params);
        if (reflections >= params.replaceMirrors) {
            break; // the mirror past the last one followed is the record, shaded as itself
        }
        // A double-sided mirror seen from behind is a mirror on that side too, as the shading takes it (its normals
        // turned toward the viewer, as core.Scene's surfaces of double-sided materials are): replaced from either side.
        SurfaceHit mirrorSurface = surface;
        float side = 1.0;
        if (isDoubleSided(material) && dot(wo, surface.geometricNormal) < 0.0) {
            side = -1.0;
            mirrorSurface.geometricNormal = -surface.geometricNormal;
            mirrorSurface.vertexNormal = -surface.vertexNormal;
        }
        const float alpha = mirrorTestAlpha(material, surface, coneWidth, direction, roughness);
        if ((!ownCutoff && metalRough.x < mirrorMinMetallic(params.replaceFlags)) || !(alpha < maxAlpha) ||
            !(dot(wo, mirrorSurface.geometricNormal) > 0.0)) {
            break;
        }
        // The shading normal turned whole, as the reference and the shading turn it (side * shadingNormal): turning the
        // vertex normal alone would flip the normal map's bitangent and not its tangent.
        const float3 normal = adaptShadingNormal(side * shadingNormal(material, surface, coneWidth, direction),
                                                 mirrorSurface.geometricNormal, wo);
        const float cosine = dot(wo, normal);
        const float3 reflected = 2.0 * cosine * normal - wo;
        if (!(cosine > 0.0) || !(dot(reflected, mirrorSurface.geometricNormal) > 0.0)) {
            break;
        }
        afterNearMirror = !(alpha < kSmoothAlpha);
        passedNearMirror = passedNearMirror || afterNearMirror;
        // Every mirror bends the cones and the virtual image by its curvature, deltas included; near-mirrors also start
        // a lobe. The curvature's sign comes from the stored normals (a quadratic form in the face's frame, unchanged
        // by turning the frame), convex toward the front: from behind, `side` turns it, a convex face being concave there.
        const float2 bend = trackCones || curvedMotion
                                ? side * mirrorCurvatures(mirrorSurface, normal, wo, cosine, geometry,
                                                          instance.objectToWorld, decoded.primitive, vertexCurvature)
                                : float2(0.0);
        imageAlong = imageBend(imageAlong, bend.x);
        imageAcross = imageBend(imageAcross, bend.y);
        if (!imageAxisFound) {
            imageAxis = planeOfIncidenceOnScreen(view, normal, camera.direction, cameraRight, cameraUp);
            imageAxisFound = true;
        }
        if (mirrors == 0) {
            // Flat-shaded: its vertex normals don't turn (mirrorCurvatures reads 0), as on a cube's faces, so its
            // edges are creases the lobe filter must not blur across (decision 0134).
            const bool flat = all(abs(bend) < kFlatMirrorBend);
            firstFacet = float4(mirrorSurface.geometricNormal, flat ? 1.0 : 0.0);
        }
        curvedChain = curvedChain || any(abs(bend) >= kFlatMirrorBend);
        if (trackCones) {
            pixelSpread += bend * pixelWidth;
            lobeAlong = coneBend(lobeAlong, bend.x);
            lobeAcross = coneBend(lobeAcross, bend.y);
        }
        if (afterNearMirror && recordLobe) {
            anyNearMirror = true;
            lobeAlong.z += 4.0 * alpha * alpha;
            lobeAcross.z += 4.0 * alpha * alpha * cosine * cosine;
            // Geometric specular antialiasing: where the normal turns within the pixel, the reflected direction spans
            // bend * pixelWidth across it (the pixel cone's added spread above), which one ray a frame samples at a
            // point; the lobe takes pixelLobe times that range as more spread, so the lobe filter averages the
            // reflection over about the pixel's footprint. Source: Kaplanyan, Hill, Patney and Lefohn, "Filtering
            // Distributions of Normals for Shading Antialiasing", HPG 2016; Tokuyoshi and Kaplanyan, "Improved
            // Geometric Specular Antialiasing", I3D 2019 (there from the normal's screen derivatives, here from the
            // ray cones' curvature).
            const float2 turn = params.pixelLobe * bend * pixelWidth;
            lobeAlong.z += turn.x * turn.x;
            lobeAcross.z += turn.y * turn.y;
            if (all(axis == float2(0.0))) {
                axis = planeOfIncidenceOnScreen(view, normal, camera.direction, cameraRight, cameraUp);
            }
        }
        lastNormal = normal;
        const float3 tint = baseColor(material, surface, coneWidth, direction).rgb;
        view = reflectView(view, position, normal, fresnelF82(saturate(tint), saturate(material.f82Tint), cosine));
        glassOnly = false;
        crossedMirror = true;
        ++reflections;
        objectsSinceMirror = 0;
        origin = offsetRayOrigin(position, mirrorSurface.geometricNormal);
        direction = reflected;
    }
    if (glassChains && params.dispersion != nullptr) {
        params.dispersion[pixelIndex] =
            dispersive ? bandLandings(params, camera.origin, camera.direction, raySeed, record, chainKey,
                                      bandJitter(params, threadId.xy), all(seen.throughput == float3(0.0)))
                       : uint4(kNoBand);
        // The tile's stamp (PrimaryRaysParams::dispersion): every dispersive pixel would store the same value;
        // reading first leaves the stores to the first few.
        if (dispersive) {
            const uint tile = params.size.x * params.size.y + lobeTileIndex(threadId.xy, params.size);
            if (params.dispersion[tile].x != params.frameIndex + 1u) {
                params.dispersion[tile].x = params.frameIndex + 1u;
            }
        }
    }
    params.hits[pixelIndex] = record;
    // The lobe filter runs only on frames where some pixel is replaced past a near-mirror (passes.LobeFilter's
    // arguments), and within them only on the 8 x 8 tiles holding a replaced pixel (its tile words, after the first).
    // Every such pixel would write the same 1; reading first leaves the stores to the first few.
    if (params.nearMirrors != nullptr && seen.replaced) {
        if (passedNearMirror && params.nearMirrors[0] == 0u) {
            params.nearMirrors[0] = 1u;
        }
        const uint tile = 1u + lobeTileIndex(threadId.xy, params.size);
        if (params.nearMirrors[tile] == 0u) {
            params.nearMirrors[tile] = 1u;
        }
    }
    if (recordLobe) {
        float4 lobe = float4(0.0);
        if (seen.replaced && anyNearMirror) {
            // A concave mirror can focus the pixel's cone to a point; past a twentieth of a flat mirror's footprint
            // the lobe's size is held (the filter's levels cap it anyway).
            const float2 footprint = max(abs(pixelWidth), 0.05 * pixelAngle * traveled);
            lobe = float4(sqrt(max(lobeAlong.x, 0.0)) / footprint.x, sqrt(max(lobeAcross.x, 0.0)) / footprint.y, axis);
        }
        // Any pixel seen in a mirror, smooth ones too, is what the lobe filter's mask lets a blur take; one replaced
        // through glass alone isn't (kLobeMirrorMark).
        if (seen.replaced && crossedMirror) {
            lobe.x = max(lobe.x, kLobeMirrorMark);
        }
        gStorageImages[params.lobe][threadId.xy] = lobe;
    }
    if ((params.replaceFlags & VCPT_REPLACE_FACETS) != 0) {
        gStorageImages[params.facets][threadId.xy] = seen.replaced ? firstFacet : float4(0.0);
    }
    if (seen.replaced) {
        seen.glow = glow;
        if (footprintAA && traveled > 0.0) {
            // The footprint's area against a flat chain's (pixelAngle T on a side), as one scale for both axes.
            seen.footprintScale = sqrt(abs(pixelWidth.x * pixelWidth.y)) / (pixelAngle * traveled);
        }
        uint4 first;
        uint4 second;
        encodeReplacement(seen, first, second);
        params.replacements[2 * pixelIndex] = first;
        params.replacements[2 * pixelIndex + 1] = second;
        if (glassChains && seen.glass && params.glassHits != nullptr) {
            // Where the glass's leftover light starts (passes.Indirect), and through mirrors the view there.
            // Two sources a pixel: the glass the camera sees first, then glass seen in a mirror past it, each a face
            // and its view (zeros: the camera's own). Without glass first, the mirrored glass is the only source.
            const uint4 mirroredView = uint4(asuint(mirroredIncident), packRgb9e5(mirroredThroughput));
            const bool both = mirroredGlass && firstGlass;
            params.glassHits[4 * pixelIndex] = mirroredGlass && !firstGlass ? mirroredGlassFace : firstRecord;
            params.glassHits[4 * pixelIndex + 1] = mirroredGlass && !firstGlass ? mirroredView : uint4(0u);
            params.glassHits[4 * pixelIndex + 2] = both ? mirroredGlassFace : uint4(0u);
            params.glassHits[4 * pixelIndex + 3] = both ? mirroredView : uint4(0u);
            uint slot;
            InterlockedAdd(params.glassList[3], 1u, slot);
            params.glassPixels[slot] = threadId.x | (threadId.y << 16);
        }
    }

    // Through the mirrors: the point and last frame's position of the same surface point, both unfolded by this
    // frame's mirrors (the identity without any). Through curved mirrors the point is the virtual image, on the camera
    // ray at the image distance. An oblique curved mirror's image is astigmatic, two distances, one per axis, so each
    // gives the motion along its own axis on the screen. The surface's own motion is carried over unscaled (the
    // mirror's magnification is left out: moving objects seen in curved mirrors are rare).
    float2 motion;
    float curvedCorrection = 0.0;
    if (seen.replaced && previous.hit && curvedMotion) {
        const float3 shift = directionToCamera(seen, previous.position - position);
        PreviousSurface unfolded = previous;
        const float3 alongPoint = camera.origin + camera.direction * imageDistance.x;
        unfolded.position = alongPoint + shift;
        const float2 alongMotion = differentialMotionVector(unfolded, alongPoint, camera.direction,
                                                            params.previousViewProjection, params.viewProjection,
                                                            params.size);
        const float3 acrossPoint = camera.origin + camera.direction * imageDistance.y;
        unfolded.position = acrossPoint + shift;
        const float2 acrossMotion = differentialMotionVector(unfolded, acrossPoint, camera.direction,
                                                             params.previousViewProjection, params.viewProjection,
                                                             params.size);
        const float2 across = float2(-imageAxis.y, imageAxis.x);
        motion = imageAxis * dot(alongMotion, imageAxis) + across * dot(acrossMotion, across);
        // The curved correction: this motion against the flat unfolding's (the else branch's). The paraxial image is
        // a first-order model of the mirror around the pixel's hit, so its error grows with how much it changes the
        // motion: zero in a pure rotation (every depth moves alike) and on flat chains, several pixels where a
        // translating camera sees Suzanne's creases (decision 0133).
        const float3 flatPoint = toCameraSpace(seen, camera.origin, position);
        unfolded.position = flatPoint + shift;
        const float2 flatMotion = differentialMotionVector(unfolded, flatPoint, camera.direction,
                                                           params.previousViewProjection, params.viewProjection,
                                                           params.size);
        curvedCorrection = length(motion - flatMotion);
    } else {
        PreviousSurface unfolded = previous;
        if (seen.replaced && previous.hit) {
            unfolded.position = toCameraSpace(seen, camera.origin, position) +
                                directionToCamera(seen, previous.position - position);
            position = toCameraSpace(seen, camera.origin, position);
        }
        motion = differentialMotionVector(unfolded, position, camera.direction, params.previousViewProjection,
                                          params.viewProjection, params.size);
    }
    const uint motionFlags = (seen.replaced && seenCurved ? VCPT_MOTION_CURVED : 0u) |
                             (reactive ? VCPT_MOTION_REACTIVE : 0u);
    gStorageImages[params.motion][threadId.xy] = float4(motion, curvedCorrection, float(motionFlags));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform PrimaryRaysParams* params) {
    primaryRays<false>(threadId, params);
}

// Scenes with a glass material.
[shader("compute")]
[numthreads(8, 8, 1)]
void withGlass(uint3 threadId: SV_DispatchThreadID, uniform PrimaryRaysParams* params) {
    primaryRays<true>(threadId, params);
}
