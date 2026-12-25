// Next event estimation through flat mirrors (the design notes): the light a flat mirror reflects from an
// emitter onto the camera's surface, which otherwise only the indirect path's rare bounce into the mirror finds. For a
// flat mirror the path x -> m -> y is the straight segment x' -> y, x' the surface's point reflected across the
// mirror's plane (the image method), so the light point is drawn as next event estimation draws it from x' and the
// path needs no walk. The light shares with the indirect path's first bounce ray that hits the same mirror and then
// the light, by the power heuristic over the light's area (invariant 1); the mirror's delta is common to both.
// Sources: Allen and Berkley, "Image method for efficiently simulating small-room acoustics", JASA 65(4), 1979 (image
// sources for planar reflectors); Hanika, Droske and Fascione, "Manifold Next Event Estimation", CGF 34(4), 2015 (a
// specular chain's light sample within MIS, its densities over the light's area); Veach and Guibas 1995 (the power
// heuristic).

import bsdf.Fresnel;
import bsdf.StandardBsdf;
import core.Bindless;
import core.Lights;
import core.RayOffset;
import core.Reservoir;
import core.Scene;
import core.Trace;
import passes.RestirCommon;

#include "shared/Scene.h"

// The sample's decisions: its Sobol group, and its two rays' hashed alpha decisions.
static const uint kMirrorGroup = 340;
static const uint kMirrorSegment = 208;

// A mirror the camera's surface reaches within this many times its rectangle's half diagonal of the rectangle's center.
static const float kMirrorReach = 5.0;

// No mirror: IndirectPath::mirrorPlane before its first bounce's mirror is known, or when it has none.
static const uint kNoMirror = 0xFFFFFFFFu;
// The camera's surface took a mirror sample, and its first bounce hasn't been shaded yet.
static const uint kMirrorPending = 0xFFFFFFFEu;

// One flat mirror under this frame's transforms (scene::SceneBindings::mirrorPlanes).
struct MirrorPlane {
    float3 normal; // toward its front
    float offset;  // n . p for its points
    float3 center;
    float halfU;
    float3 axisU;
    float halfV;
    float3 axisV;
    uint geometry; // in the frame's geometry table, shared by every placed copy of its mesh
    uint instance; // so a mirror is the pair
};

MirrorPlane loadMirror(RestirParams* params, uint index) {
    const float4 plane = params.mirrorPlanes[4 * index];
    const float4 center = params.mirrorPlanes[4 * index + 1];
    const float4 u = params.mirrorPlanes[4 * index + 2];
    const float4 v = params.mirrorPlanes[4 * index + 3];
    MirrorPlane mirror;
    mirror.normal = plane.xyz;
    mirror.offset = dot(plane.xyz, center.xyz);
    mirror.instance = asuint(plane.w);
    mirror.center = center.xyz;
    mirror.halfU = center.w;
    mirror.axisU = u.xyz;
    mirror.halfV = u.w;
    mirror.axisV = v.xyz;
    mirror.geometry = asuint(v.w);
    return mirror;
}

// Whether the point x, on the mirror's front, is within its reach.
bool mirrorInReach(MirrorPlane mirror, float3 x) {
    const float side = dot(mirror.normal, x) - mirror.offset;
    const float reach = kMirrorReach * length(float2(mirror.halfU, mirror.halfV));
    const float3 offset = x - mirror.center;
    return side > 1e-4 && dot(offset, offset) <= reach * reach;
}

// How many mirrors reach x, and the `pick`th of them (kNoMirror past the count): the sample takes one uniformly.
uint mirrorsInReach(RestirParams* params, float3 x, uint pick, out uint chosen) {
    chosen = kNoMirror;
    uint count = 0;
    for (uint i = 0; i < params.mirrorPlaneCount; ++i) {
        if (mirrorInReach(loadMirror(params, i), x)) {
            if (count == pick) {
                chosen = i;
            }
            ++count;
        }
    }
    return count;
}

// A point or direction reflected across the mirror's plane.
float3 mirrorPoint(MirrorPlane mirror, float3 p) {
    return p - 2.0 * (dot(mirror.normal, p) - mirror.offset) * mirror.normal;
}

float3 mirrorDirection(MirrorPlane mirror, float3 d) {
    return d - 2.0 * dot(mirror.normal, d) * mirror.normal;
}

// Where the segment from x' (behind the mirror) to y (in front) crosses the plane, if it does inside the rectangle.
bool mirrorCrossing(MirrorPlane mirror, float3 image, float3 y, out float3 m) {
    m = float3(0.0);
    const float3 segment = y - image;
    const float along = dot(mirror.normal, segment);
    if (!(along > 0.0)) {
        return false;
    }
    const float t = (mirror.offset - dot(mirror.normal, image)) / along;
    if (!(t > 0.0 && t < 1.0)) {
        return false;
    }
    m = image + t * segment;
    const float3 offset = m - mirror.center;
    return abs(dot(offset, mirror.axisU)) <= mirror.halfU && abs(dot(offset, mirror.axisV)) <= mirror.halfV;
}

// The light strategy's density for the light point y through the mirror, in area measure (invariant 2): the choice of
// the mirror among those in reach, then next event estimation from the image point x' with the image horizon normal.
float mirrorLightPdf(RestirParams* params, MirrorPlane mirror, uint mirrors, float3 x, float3 horizonNormal,
                     uint emitter, EmitterTriangle triangle, float3 y) {
    const float3 image = mirrorPoint(mirror, x);
    const float pmf = chosenEmitterPmf(lightSelection(params), image, mirrorDirection(mirror, horizonNormal), emitter);
    return solidAngleToAreaPdf(emitterPdf(triangle, pmf, image, y, kPathTriangleSampling), image, y, triangle.normal) /
           float(max(mirrors, 1u));
}

// The light one mirror sample brings the camera's surface, by lobe, and the direction it arrives from.
struct MirrorLight {
    float3 diffuse;
    float3 specular;
    float3 direction;
    bool valid;
};

MirrorLight noMirrorLight() {
    MirrorLight light;
    light.diffuse = float3(0.0);
    light.specular = float3(0.0);
    light.direction = float3(0.0, 0.0, 1.0);
    light.valid = false;
    return light;
}

// One mirror sample at the camera's surface: f(x, ω_m) cos θ_x · F(cos θ_m) · L_e(y) · cos θ_y / |x' − y|² / p_A(y),
// MIS-weighted against the BSDF ray's density over the light's area, p_ω(ω_m) cos θ_y / |x' − y|² (the unfolded
// distance is the path's). Light-only emitters stay out: no ray finds them, and the reference takes none through a
// mirror.
MirrorLight mirrorLight(RestirParams* params, RestirSurface surface, uint2 pixel, uint pixelSeed) {
    MirrorLight result = noMirrorLight();
    if (params.mirrorNee == 0 || params.mirrorPlaneCount == 0 || params.emitterCount == 0 || !surface.reflects ||
        surface.glass) {
        return result;
    }
    const float3 u = restirNoise3(params, pixelSeed, pixel, kMirrorGroup, params.frameIndex);
    const float4 v = restirSample(pixelSeed, kMirrorGroup + 1, params.frameIndex);
    uint chosen;
    const uint mirrors = mirrorsInReach(params, surface.position, 0, chosen);
    if (mirrors == 0) {
        return result;
    }
    mirrorsInReach(params, surface.position, min(uint(v.x * float(mirrors)), mirrors - 1u), chosen);
    const MirrorPlane mirror = loadMirror(params, chosen);
    const float3 image = mirrorPoint(mirror, surface.position);
    const EmitterChoice choice =
        chooseEmitter(lightSelection(params), image, mirrorDirection(mirror, surface.horizonNormal), u.x);
    if (!(choice.pmf > 0.0)) {
        return result;
    }
    const EmitterTriangle triangle = restirEmitter(params, choice.emitter);
    if (triangle.lightOnly) {
        return result;
    }
    const LightSample sample = sampleEmitterPoint(triangle, choice.pmf, image, u.yz, kPathTriangleSampling);
    if (!sample.valid) {
        return result;
    }
    const float3 y = sample.point;
    float3 m;
    if (dot(mirror.normal, y) - mirror.offset <= 0.0 || !mirrorCrossing(mirror, image, y, m)) {
        return result;
    }
    const float3 toMirror = m - surface.position;
    const float mirrorDistance = length(toMirror);
    const float3 direction = toMirror / max(mirrorDistance, 1e-8);
    if (dot(direction, surface.horizonNormal) <= 0.0 || dot(direction, surface.geometricNormal) <= 0.0) {
        return result;
    }
    const float3 wiLocal = surface.frame.toLocal(direction);
    const BsdfLobes lobes = surface.bsdf.evalLobes(wiLocal, surface.view);
    if (!any(lobes.diffuse + lobes.specular > 0.0)) {
        return result;
    }
    const float3 radiance = emitterRadiance(triangle, sample.weights, image, y);
    if (!any(radiance > 0.0)) {
        return result;
    }
    // Visibility: the ray to the mirror must meet this mirror's own geometry first, and the light must be in view of m.
    // Thin glass on either leg passes the light dimmed by its transmittance and tint, as every shadow ray (invariant 3)
    // and as the indirect path's bounce walks through it: a pane before the mirror rejected the sample while the
    // bounce's weight (mirrorPathWeight) still left it the light strategy's share, and one after it passed untinted.
    // Both strategies weigh by the BSDF's density without the panes' pass chance (IndirectPath::firstPdf), so their
    // weights still sum to one.
    const SceneTables scene = sceneTables(params);
    const PaneWalk walk = tracePath(scene, surface.rayOrigin, direction, kMipZero,
                                        restirRaySeed(pixelSeed, params.frameIndex, kMirrorSegment), false);
    if (!walk.hit.hit || walk.blocked || walk.hit.instance != mirror.instance ||
        walk.hit.geometry != mirror.geometry || walk.hit.distance < 0.99 * mirrorDistance - 1e-3) {
        return result;
    }
    const float3 lightNormal = dot(triangle.normal, m - y) > 0.0 ? triangle.normal : -triangle.normal;
    const SegmentTransmittance fromMirror =
        segmentLight(scene, offsetRayOrigin(m, mirror.normal), offsetRayOrigin(y, lightNormal), kMipZero,
                     restirRaySeed(pixelSeed, params.frameIndex, kMirrorSegment + 1));
    const float3 panes = walk.tint * walk.chance * fromMirror.value;
    if (!any(panes > 0.0)) {
        return result;
    }
    const float3 unfolded = y - image;
    const float distanceSquared = dot(unfolded, unfolded);
    const float cosineY = abs(dot(triangle.normal, unfolded)) * rsqrt(distanceSquared);
    const float lightPdf = solidAngleToAreaPdf(emitterPdf(triangle, choice.pmf, image, y, kPathTriangleSampling),
                                               image, y, triangle.normal) /
                           float(mirrors);
    const float bsdfPdf = surface.bsdf.pdf(wiLocal, surface.view) * cosineY / distanceSquared;
    const float weight = powerHeuristic(lightPdf, bsdfPdf);
    const GpuMaterial material = params.materials[params.geometries[mirror.geometry].material];
    const float3 reflectance = fresnelF82(saturate(material.baseColorFactor.rgb), saturate(material.f82Tint),
                                          abs(dot(direction, mirror.normal)));
    const float3 scale = radiance * reflectance * panes * (wiLocal.z * cosineY / distanceSquared * weight / lightPdf);
    result.diffuse = lobes.diffuse * scale;
    result.specular = lobes.specular * scale;
    result.direction = direction;
    result.valid = all(isfinite(result.diffuse)) && all(isfinite(result.specular));
    return result.valid ? result : noMirrorLight();
}

// The MIS weight of emission the camera's indirect path found at y through its first bounce's flat mirror `index`,
// `bsdfPdf` the bounce direction's density at x: the other half of mirrorLight's weight.
float mirrorPathWeight(RestirParams* params, uint index, float3 x, float3 horizonNormal, float bsdfPdf, uint emitter,
                       float3 y) {
    if (params.mirrorNee == 0 || index >= params.mirrorPlaneCount || emitter == VCPT_NO_EMITTER) {
        return 1.0;
    }
    const MirrorPlane mirror = loadMirror(params, index);
    uint chosen;
    const uint mirrors = mirrorsInReach(params, x, 0, chosen);
    if (mirrors == 0 || !mirrorInReach(mirror, x)) {
        return 1.0; // the light strategy never takes this mirror from x
    }
    const EmitterTriangle triangle = restirEmitter(params, emitter);
    if (triangle.lightOnly) {
        return 1.0;
    }
    const float3 image = mirrorPoint(mirror, x);
    float3 m;
    if (!mirrorCrossing(mirror, image, y, m)) {
        return 1.0; // the rectangle test the light strategy makes
    }
    if (dot(m - x, horizonNormal) <= 0.0) {
        return 1.0; // below the horizon (a shading normal's terminator offset): the light strategy rejects it
    }
    const float lightPdf = mirrorLightPdf(params, mirror, mirrors, x, horizonNormal, emitter, triangle, y);
    const float3 unfolded = y - image;
    const float distanceSquared = dot(unfolded, unfolded);
    const float cosineY = abs(dot(triangle.normal, unfolded)) * rsqrt(distanceSquared);
    const float pathPdf = bsdfPdf * cosineY / distanceSquared;
    return lightPdf > 0.0 && isfinite(lightPdf) ? powerHeuristic(pathPdf, lightPdf) : 1.0;
}

// The flat mirror the hit is on, by its instance and geometry, or kNoMirror.
uint mirrorOfGeometry(RestirParams* params, uint instance, uint geometry) {
    for (uint i = 0; i < params.mirrorPlaneCount; ++i) {
        if (asuint(params.mirrorPlanes[4 * i].w) == instance && asuint(params.mirrorPlanes[4 * i + 3].w) == geometry) {
            return i;
        }
    }
    return kNoMirror;
}
