// Tracing against the scene with ray queries: the closest accepted hit, and the visibility of a segment, with
// alpha-tested and stochastic candidates decided inside the candidate loop by a hash of the ray's seed (invariant 4).
// Shared by the reference pass and the frame's passes, so every pass traces exactly the same way.

import bsdf.ThinGlass;
import core.Bindless;
import core.Hash;
import core.RayOffset;
import core.Scene;

#include "shared/Scene.h"

// The scene tables a trace needs: what SceneBindings hands every pass.
public struct SceneTables {
    public uint64_t tlas;
    public GpuGeometry* geometries;
    public GpuInstance* instances;
    public GpuMaterial* materials;
    // 1: some material is thin glass (scene::SceneBindings::thinGlass): segmentLight walks through panes
    public uint thinGlass;
};

public struct PathHit {
    public bool hit;
    public uint instance;
    public uint geometry; // the global geometry index
    public uint primitive;
    public float2 barycentrics;
    public float distance;
};

// Whether a non-opaque candidate counts as a hit: the material's alpha at the LOD for `coneWidth` against the ray's
// hashed decision.
public bool acceptCandidate(SceneTables scene, uint instance, uint geometryIndex, uint primitive, float2 barycentrics,
                            float3 direction, float coneWidth, uint seed) {
    const GpuGeometry geometry = scene.geometries[geometryIndex];
    const SurfaceHit surface =
        reconstructSurface(geometry, scene.instances[instance].objectToWorld, primitive, barycentrics);
    return candidateIsOpaque(scene.materials[geometry.material], surface, coneWidth, direction, seed, instance,
                             geometryIndex, primitive);
}

// The closest accepted hit along a ray from `origin`. `coneWidth` picks the alpha textures' LOD (kMipZero for mip 0).
public PathHit traceClosest(SceneTables scene, float3 origin, float3 direction, float coneWidth, uint seed) {
    return traceClosestWithin(scene, origin, direction, 1e30, coneWidth, seed);
}

// Whether a geometry's material is thin glass.
public bool isPane(SceneTables scene, uint geometryIndex) {
    return (scene.materials[scene.geometries[geometryIndex].material].flags & VCPT_MATERIAL_THIN_GLASS) != 0;
}

// And within `maxDistance` of it.
public PathHit traceClosestWithin(SceneTables scene, float3 origin, float3 direction, float maxDistance,
                                  float coneWidth, uint seed) {
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = direction;
    ray.TMin = 0.0;
    ray.TMax = maxDistance;
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(RaytracingAccelerationStructure(scene.tlas), RAY_FLAG_NONE, VCPT_TRACE_MASK_SCENE, ray);
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            acceptCandidate(scene, query.CandidateInstanceIndex(),
                            query.CandidateInstanceID() + query.CandidateGeometryIndex(),
                            query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), direction,
                            coneWidth, seed)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    PathHit hit;
    hit.hit = query.CommittedStatus() == COMMITTED_TRIANGLE_HIT;
    hit.instance = hit.hit ? query.CommittedInstanceIndex() : 0;
    hit.geometry = hit.hit ? query.CommittedInstanceID() + query.CommittedGeometryIndex() : 0;
    hit.primitive = hit.hit ? query.CommittedPrimitiveIndex() : 0;
    hit.barycentrics = hit.hit ? query.CommittedTriangleBarycentrics() : float2(0.0);
    hit.distance = hit.hit ? query.CommittedRayT() : 1e30;
    return hit;
}

// Whether nothing but thin glass blocks the segment between two (offset) points: any accepted hit ends the search.
// A pane (built non-opaque, scene::ScenePackage) is always passed over, whatever the order or repeats of the
// candidates, so the answer is what the segment holds; how much light the panes let through is segmentLight's.
public bool segmentVisible(SceneTables scene, float3 origin, float3 target, float coneWidth, uint seed) {
    const float3 toTarget = target - origin;
    const float distance = length(toTarget);
    if (!(distance > 0.0)) {
        return true;
    }
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = toTarget / distance;
    ray.TMin = 0.0;
    ray.TMax = distance;
    RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> query;
    query.TraceRayInline(RaytracingAccelerationStructure(scene.tlas), RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, VCPT_TRACE_MASK_SCENE,
                         ray);
    while (query.Proceed()) {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE &&
            !isPane(scene, query.CandidateInstanceID() + query.CandidateGeometryIndex()) &&
            acceptCandidate(scene, query.CandidateInstanceIndex(),
                            query.CandidateInstanceID() + query.CandidateGeometryIndex(),
                            query.CandidatePrimitiveIndex(), query.CandidateTriangleBarycentrics(), ray.Direction,
                            coneWidth, seed)) {
            query.CommitNonOpaqueTriangleHit();
        }
    }
    return query.CommittedStatus() == COMMITTED_NOTHING;
}

// Thin glass (M10 step 3): at most this many panes cross one segment, in both renderers; past it the segment is blocked.
public static const uint kThinGlassCrossings = 16;

// A ray meeting a pane (VCPT_MATERIAL_THIN_GLASS): the slab's reflectance and transmittance at the ray's angle to the
// shading normal, the interpolated vertex normal or the geometric one where they disagree about the side the ray
// arrives from (as solid glass, decision 0170), and the tint of what passes (the base color, glTF's rule for
// KHR_materials_transmission).
public struct PaneCrossing {
    public ThinGlassSlab slab;
    public float3 tint;
    public float3 normal;          // the shading normal, on the side the ray arrives from
    public float3 geometricNormal; // and the geometric one
};

public PaneCrossing paneCrossing(GpuMaterial material, SurfaceHit surface, float3 direction, float coneWidth) {
    PaneCrossing pane;
    pane.geometricNormal = dot(direction, surface.geometricNormal) < 0.0 ? surface.geometricNormal
                                                                         : -surface.geometricNormal;
    const float3 vertexNormal = dot(surface.vertexNormal, pane.geometricNormal) >= 0.0 ? surface.vertexNormal
                                                                                     : -surface.vertexNormal;
    pane.normal = dot(vertexNormal, direction) < 0.0 ? vertexNormal : pane.geometricNormal;
    pane.slab = thinGlassSlab(dot(direction, pane.normal), material.ior);
    pane.tint = saturate(baseColor(material, surface, coneWidth, direction).rgb);
    return pane;
}

// The light reaching `target` from `origin` along the segment: 0 where anything but thin glass blocks it, else the
// product of each pane's transmittance and tint (`value`), and of the transmittances alone (`chance`): the probability
// a path ray along the segment passes every pane, which multiple importance sampling multiplies into the BSDF
// strategy's density for the light at `target` (the design notes, step 3). Each pane is found by closest hit and crossed by a new
// segment from just past it (invariant 3); the panes' order along the segment is the segment's own, so repeated or
// reordered candidates can't change it. Scenes without thin glass use segmentVisible, which stops at any hit.
// Source: the plan's transparency section (shadow rays multiply by the slab's transmittance and tint at each crossing).
public struct SegmentTransmittance {
    public float3 value;
    public float chance;
};

public SegmentTransmittance segmentTransmittance(SceneTables scene, float3 origin, float3 target, float coneWidth,
                                                 uint seed) {
    SegmentTransmittance transmittance;
    transmittance.value = float3(1.0);
    transmittance.chance = 1.0;
    SegmentTransmittance blocked;
    blocked.value = float3(0.0);
    blocked.chance = 0.0;
    float3 start = origin;
    [loop]
    for (uint crossing = 0; crossing <= kThinGlassCrossings; ++crossing) {
        const float3 toTarget = target - start;
        const float distance = length(toTarget);
        if (!(distance > 0.0)) {
            return transmittance;
        }
        const float3 direction = toTarget / distance;
        const PathHit hit = traceClosestWithin(scene, start, direction, distance, coneWidth, seed);
        if (!hit.hit) {
            return transmittance;
        }
        const GpuGeometry geometry = scene.geometries[hit.geometry];
        const GpuMaterial material = scene.materials[geometry.material];
        if ((material.flags & VCPT_MATERIAL_THIN_GLASS) == 0 || crossing == kThinGlassCrossings) {
            return blocked;
        }
        const SurfaceHit surface =
            reconstructSurface(geometry, scene.instances[hit.instance].objectToWorld, hit.primitive, hit.barycentrics);
        const PaneCrossing pane = paneCrossing(material, surface, direction, coneWidth);
        transmittance.value *= pane.slab.transmittance * pane.tint;
        transmittance.chance *= pane.slab.transmittance;
        start = offsetRayOrigin(surface.position, -pane.geometricNormal);
    }
    return blocked;
}

// A light sample's shadow ray in any pass: segmentTransmittance where the scene has thin glass, else segmentVisible's
// 0 or 1 with chance 1. Scenes without panes trace exactly as segmentVisible.
public SegmentTransmittance segmentLight(SceneTables scene, float3 origin, float3 target, float coneWidth, uint seed) {
    if (scene.thinGlass != 0) {
        return segmentTransmittance(scene, origin, target, coneWidth, seed);
    }
    SegmentTransmittance light;
    light.value = segmentVisible(scene, origin, target, coneWidth, seed) ? float3(1.0) : float3(0.0);
    light.chance = 1.0;
    return light;
}

// A path ray's walk through thin glass (M10 step 3): from `first`, the closest hit along `direction`, each pane either
// passes the ray straight on, its tint into `tint` and its t' into `chance` (the probability the walk passed it, which
// joins the density that sampled the ray for multiple importance sampling), or reflects it: `hit` is then the pane,
// which the caller makes a delta vertex. `choose` draws that choice, with probability r', from a hash of `seed` and the
// crossing, as the reference does (passes.Reference's paneChoice); without it every pane passes the ray, for a ray
// that only looks for what lies beyond (ReSTIR DI's BSDF candidate, whose light the final shading dims by
// segmentLight). `hit.distance` is the whole walk's. Past kThinGlassCrossings panes the ray is `blocked`.
public struct PaneWalk {
    public PathHit hit;
    public float3 tint;
    public float chance;
    public bool blocked;
};

public PaneWalk walkPanes(SceneTables scene, PathHit first, float3 direction, float coneWidth, uint seed,
                          bool choose) {
    PaneWalk walk;
    walk.hit = first;
    walk.tint = float3(1.0);
    walk.chance = 1.0;
    walk.blocked = false;
    float traveled = 0.0;
    [loop]
    for (uint crossing = 0; walk.hit.hit; ++crossing) {
        const GpuGeometry geometry = scene.geometries[walk.hit.geometry];
        const GpuMaterial material = scene.materials[geometry.material];
        if ((material.flags & VCPT_MATERIAL_THIN_GLASS) == 0) {
            break;
        }
        if (crossing == kThinGlassCrossings) {
            walk.blocked = true;
            break;
        }
        const SurfaceHit surface = reconstructSurface(geometry, scene.instances[walk.hit.instance].objectToWorld,
                                                      walk.hit.primitive, walk.hit.barycentrics);
        const PaneCrossing pane = paneCrossing(material, surface, direction, coneWidth);
        if (choose && hashToUnitFloat(pcgHash(seed ^ pcgHash(0x9e3779b9u + crossing))) < pane.slab.reflectance) {
            break;
        }
        walk.tint *= pane.tint;
        walk.chance *= pane.slab.transmittance;
        traveled += walk.hit.distance;
        const float3 start = offsetRayOrigin(surface.position, -pane.geometricNormal);
        traveled += length(start - surface.position);
        walk.hit = traceClosest(scene, start, direction, coneWidth, seed);
    }
    walk.hit.distance += traveled;
    return walk;
}

// A path ray's hit with no pane on its way.
PaneWalk noPanes(PathHit first) {
    PaneWalk walk;
    walk.hit = first;
    walk.tint = float3(1.0);
    walk.chance = 1.0;
    walk.blocked = false;
    return walk;
}

// The closest hit along a path ray and its walk through panes: traceClosest alone where the scene has none.
public PaneWalk tracePath(SceneTables scene, float3 origin, float3 direction, float coneWidth, uint seed, bool choose) {
    const PathHit first = traceClosest(scene, origin, direction, coneWidth, seed);
    if (scene.thinGlass == 0) {
        return noPanes(first);
    }
    return walkPanes(scene, first, direction, coneWidth, seed, choose);
}

// tracePath where whether the scene may hold panes is known when the pass compiles: without them the walk isn't in the
// pass at all. Its registers alone took cache training from 168 to 255 in scenes with no pane (decision 0195), so the
// passes that have a variant for scenes with glass compile the walk only there.
public PaneWalk tracePathIf<let panes : bool>(SceneTables scene, float3 origin, float3 direction, float coneWidth,
                                              uint seed, bool choose) {
    if (panes) {
        return tracePath(scene, origin, direction, coneWidth, seed, choose);
    }
    return noPanes(traceClosest(scene, origin, direction, coneWidth, seed));
}
