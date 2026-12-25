#ifndef VCPT_SHARED_SCENE_PROBE_H
#define VCPT_SHARED_SCENE_PROBE_H

// tests.SceneProbe: traces rays against a GpuScene and reconstructs each hit through the scene tables, the way the
// primary ray pass will (M2 step 8). The shader includes this header rather than importing core.Scene, so the scene
// structs are declared once in its module.

#include "shared/Prelude.h"
#include "shared/Scene.h"

VCPT_SHARED_BEGIN

struct SceneProbeHit {
    uint32_t committed;
    uint32_t instanceIndex; // CommittedInstanceIndex
    uint32_t geometryIndex; // the instance's first geometry plus CommittedGeometryIndex
    uint32_t material;
    float3 worldPosition; // interpolated from the vertices, through the instance transform
    float distance;
    float2 uv;
    float normalCosine; // the least cosine between the triangle's plane normal and its vertices' (object space)
    uint32_t pad1;
    float4 baseColor; // factor times texture (point-sampled at mip 0), linear
};

struct SceneProbeParams {
    uint64_t tlas;
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuMaterial) materials;
    VCPT_PTR(float4) rays; // (origin, tMin), (direction, tMax) per ray
    VCPT_PTR(SceneProbeHit) hits;
    uint32_t rayCount;
    uint32_t pad0;
};

// tests.RayOffset: each ray's first hit is reflected off the surface from an offset origin (core.RayOffset), or from
// the raw hit point when applyOffset is 0. results[i]: 0 when the second ray leaves cleanly, 1 when it hits the same
// triangle again (self-intersection), 2 when the first ray missed.
struct RayOffsetTestParams {
    uint64_t tlas;
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(float4) rays; // (origin, tMin), (direction, tMax) per ray
    VCPT_PTR(uint32_t) results;
    uint32_t rayCount;
    uint32_t applyOffset;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(SceneProbeHit) == 64);
static_assert(sizeof(SceneProbeParams) == 56);
static_assert(sizeof(RayOffsetTestParams) == 48);

inline constexpr std::array kSceneProbeHitFields = {
    VCPT_FIELD(SceneProbeHit, committed),
    VCPT_FIELD(SceneProbeHit, instanceIndex),
    VCPT_FIELD(SceneProbeHit, geometryIndex),
    VCPT_FIELD(SceneProbeHit, material),
    VCPT_FIELD(SceneProbeHit, worldPosition),
    VCPT_FIELD(SceneProbeHit, distance),
    VCPT_FIELD(SceneProbeHit, uv),
    VCPT_FIELD(SceneProbeHit, normalCosine),
    VCPT_FIELD(SceneProbeHit, pad1),
    VCPT_FIELD(SceneProbeHit, baseColor),
};
inline constexpr StructLayout kSceneProbeHitLayout{
    .name = "SceneProbeHit",
    .module = "tests.SceneProbe",
    .size = sizeof(SceneProbeHit),
    .fields = kSceneProbeHitFields,
};

inline constexpr std::array kSceneProbeParamsFields = {
    VCPT_FIELD(SceneProbeParams, tlas),      VCPT_FIELD(SceneProbeParams, geometries),
    VCPT_FIELD(SceneProbeParams, instances), VCPT_FIELD(SceneProbeParams, materials),
    VCPT_FIELD(SceneProbeParams, rays),      VCPT_FIELD(SceneProbeParams, hits),
    VCPT_FIELD(SceneProbeParams, rayCount),  VCPT_FIELD(SceneProbeParams, pad0),
};
inline constexpr StructLayout kSceneProbeParamsLayout{
    .name = "SceneProbeParams",
    .module = "tests.SceneProbe",
    .size = sizeof(SceneProbeParams),
    .fields = kSceneProbeParamsFields,
};

inline constexpr std::array kRayOffsetTestParamsFields = {
    VCPT_FIELD(RayOffsetTestParams, tlas),        VCPT_FIELD(RayOffsetTestParams, geometries),
    VCPT_FIELD(RayOffsetTestParams, instances),   VCPT_FIELD(RayOffsetTestParams, rays),
    VCPT_FIELD(RayOffsetTestParams, results),     VCPT_FIELD(RayOffsetTestParams, rayCount),
    VCPT_FIELD(RayOffsetTestParams, applyOffset),
};
inline constexpr StructLayout kRayOffsetTestParamsLayout{
    .name = "RayOffsetTestParams",
    .module = "tests.RayOffset",
    .size = sizeof(RayOffsetTestParams),
    .fields = kRayOffsetTestParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
