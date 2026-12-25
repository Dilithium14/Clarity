// Shared by the timing prototype's passes (shared/Prototype.h): the primary hit rebuilt from its record, dummy BSDF
// directions, and one light ray, all traced with core.Trace exactly as the real passes will trace. Only the shading is
// a stand-in: a cosine lobe about the vertex normal, and visibility counts in place of radiance.

import bsdf.Frame;
import core.Hash;
import core.Lights;
import core.RayOffset;
import core.Scene;
import core.Trace;

#include "shared/Scene.h"

// The emitter list, its alias table and the light group multipliers, for light rays.
public struct LightTables {
    public GpuEmitter* emitters;
    public GpuAliasBin* aliasTable;
    public GpuLightGroup* lightGroups;
    public uint count;
};

// A surface vertex: where it is, which way it faces the ray that found it, and the offset origin for rays leaving it.
public struct PrototypeVertex {
    public bool valid;
    public float3 position;
    public float3 normal;     // the vertex normal, on the side the ray came from
    public float3 rayOrigin;  // offset off the geometric surface, on that side
};

PrototypeVertex vertexFrom(SurfaceHit surface, float3 incoming) {
    PrototypeVertex vertex;
    const float side = dot(incoming, surface.geometricNormal) < 0.0 ? 1.0 : -1.0;
    vertex.valid = true;
    vertex.position = surface.position;
    vertex.normal = side * surface.vertexNormal;
    vertex.rayOrigin = offsetRayOrigin(surface.position, side * surface.geometricNormal);
    return vertex;
}

// The pixel's primary hit, rebuilt from its record as every later pass of the real frame will.
public PrototypeVertex primaryVertex(SceneTables scene, uint4 record, float3 viewDirection) {
    const PrimaryHit hit = decodePrimaryHit(record);
    PrototypeVertex vertex;
    vertex.valid = false;
    if (!hit.hit) {
        return vertex;
    }
    const GpuInstance instance = scene.instances[hit.instance];
    const GpuGeometry geometry = scene.geometries[instance.firstGeometry + hit.localGeometry];
    const SurfaceHit surface = reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics);
    return vertexFrom(surface, viewDirection);
}

// A path vertex found by a traced ray.
public PrototypeVertex hitVertex(SceneTables scene, PathHit hit, float3 direction) {
    PrototypeVertex vertex;
    vertex.valid = false;
    if (!hit.hit) {
        return vertex;
    }
    const SurfaceHit surface = reconstructSurface(scene.geometries[hit.geometry],
                                                  scene.instances[hit.instance].objectToWorld, hit.primitive,
                                                  hit.barycentrics);
    return vertexFrom(surface, direction);
}

// Three hashed uniforms for one decision of one pixel in one frame.
public float3 prototypeRandom(uint pixelSeed, uint decision) {
    const uint a = pcgHash(pixelSeed ^ pcgHash(decision));
    const uint b = pcgHash(a);
    const uint c = pcgHash(b);
    return float3(hashToUnitFloat(a), hashToUnitFloat(b), hashToUnitFloat(c));
}

// The dummy BSDF's direction: a cosine lobe about the vertex normal.
public float3 prototypeDirection(PrototypeVertex vertex, float2 u) {
    const float3 local = sampleCosineHemisphere(u);
    const float3 tangent = perpendicularUnit(vertex.normal);
    const float3 bitangent = cross(vertex.normal, tangent);
    return normalize(tangent * local.x + bitangent * local.y + vertex.normal * local.z);
}

// One light-sampling ray from a vertex, as ReSTIR's shadow rays and the indirect path's light rays: an emitter chosen
// from the alias table, a point on it, and the shadow ray to it. Returns the radiance seen if visible, else 0. Lights
// facing away or behind the surface trace nothing, as the real passes won't either.
public float3 prototypeLightRay(SceneTables scene, LightTables lights, PrototypeVertex vertex, float3 u, uint seed) {
    if (lights.count == 0) {
        return float3(0.0);
    }
    const EmitterChoice choice = selectEmitter(lights.aliasTable, lights.count, u.x);
    const EmitterTriangle triangle =
        loadEmitter(lights.emitters[choice.emitter], scene.instances, scene.geometries, scene.materials,
                    lights.lightGroups);
    const LightSample sample =
        sampleEmitter(triangle, choice.pmf, vertex.position, u.yz, VCPT_TRIANGLE_SAMPLING_AREA);
    if (!sample.valid || dot(sample.direction, vertex.normal) <= 0.0) {
        return float3(0.0);
    }
    const float3 lightNormal =
        dot(triangle.normal, vertex.position - sample.point) > 0.0 ? triangle.normal : -triangle.normal;
    if (!segmentVisible(scene, vertex.rayOrigin, offsetRayOrigin(sample.point, lightNormal), kMipZero, seed)) {
        return float3(0.0);
    }
    return sample.radiance * dot(sample.direction, vertex.normal) / sample.pdf;
}
