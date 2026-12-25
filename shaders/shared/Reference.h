#ifndef VCPT_SHARED_REFERENCE_H
#define VCPT_SHARED_REFERENCE_H

// Parameter structs of the reference mode's passes: passes.Reference and passes.ReferenceDisplay
// (the design notes, "The reference mode").

#include "shared/BsdfTables.h"
#include "shared/BsdfValidation.h"
#include "shared/Prelude.h"
#include "shared/Scene.h"

// ReferenceParams::strategy. MIS is the reference; the other two exist to validate it: each alone must converge to the
// same image (validation only, never a quality setting).
#define VCPT_STRATEGY_MIS 0U
#define VCPT_STRATEGY_LIGHT_ONLY 1U
#define VCPT_STRATEGY_BSDF_ONLY 2U

// ReferenceDisplayParams::component (renderer::ReferenceComponent mirrors these).
#define VCPT_COMPONENT_TOTAL 0U
#define VCPT_COMPONENT_EMISSION 1U
#define VCPT_COMPONENT_DIRECT 2U
#define VCPT_COMPONENT_INDIRECT 3U
#define VCPT_COMPONENT_COUNT 4U

VCPT_SHARED_BEGIN

// passes.Reference: one path per pixel, folded into three running means (RGBA32F storage images) by light path
// ownership: emission the camera sees, direct light at the primary hit, and the rest.
struct ReferenceParams {
    uint64_t tlas;
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuMaterial) materials;
    VCPT_PTR(GpuEmitter) emitters;
    VCPT_PTR(GpuAliasBin) aliasTable;
    VCPT_PTR(GpuLightNode) lightNodes;
    VCPT_PTR(uint2) lightTrails;
    VCPT_PTR(GpuLightGroup) lightGroups; // the frame's light group multipliers, by GpuInstance::lightGroup
    GpuBsdfTables tables;
    float3x4 viewToWorld;
    uint2 size;
    float tanHalfFovY;
    uint32_t emitterCount;
    float3 environment;   // the debug environment's radiance in stored units; zero is off
    uint32_t sampleIndex; // samples already in the means: this frame's Sobol index, and 0 resets
    uint32_t seed;        // mixed into every pixel's sample seeds: 0 in the app, one per replicate in tests
    uint32_t strategy;    // VCPT_STRATEGY_*
    uint32_t maxBounces;  // surface vertices that scatter: paths have at most maxBounces + 1 segments
    uint32_t emission;    // storage image slots
    uint32_t direct;
    uint32_t indirect;
    uint32_t validationBsdf;   // VCPT_BSDF_VALIDATION_* bits: zero except in cross-validation renders
    uint32_t lightSelection;   // VCPT_LIGHT_SELECTION_*
    uint32_t triangleSampling; // VCPT_TRIANGLE_SAMPLING_*
    // 1: light-only emitters' light through smooth glass, by manifold next event estimation at the first rough vertex
    // the camera sees through delta bounces (decision 0175, ReferenceSettings::causticLightOnly)
    uint32_t causticLightOnly;
    // 1: some material is thin glass (M10 step 3): path rays pass through panes, shadow rays carry their transmittance
    uint32_t thinGlass;
    uint32_t pad0;
};

// passes.ReferenceDisplay: one component of the means, or their sum, in stored radiance for the post pass.
struct ReferenceDisplayParams {
    uint2 size;
    uint32_t emission; // storage image slots
    uint32_t direct;
    uint32_t indirect;
    uint32_t output;
    uint32_t component; // VCPT_COMPONENT_*
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(ReferenceParams) == 232);
static_assert(sizeof(ReferenceDisplayParams) == 28);

inline constexpr std::array kReferenceParamsFields = {
    VCPT_FIELD(ReferenceParams, tlas),
    VCPT_FIELD(ReferenceParams, geometries),
    VCPT_FIELD(ReferenceParams, instances),
    VCPT_FIELD(ReferenceParams, materials),
    VCPT_FIELD(ReferenceParams, emitters),
    VCPT_FIELD(ReferenceParams, aliasTable),
    VCPT_FIELD(ReferenceParams, lightNodes),
    VCPT_FIELD(ReferenceParams, lightTrails),
    VCPT_FIELD(ReferenceParams, lightGroups),
    VCPT_FIELD(ReferenceParams, tables),
    VCPT_FIELD(ReferenceParams, viewToWorld),
    VCPT_FIELD(ReferenceParams, size),
    VCPT_FIELD(ReferenceParams, tanHalfFovY),
    VCPT_FIELD(ReferenceParams, emitterCount),
    VCPT_FIELD(ReferenceParams, environment),
    VCPT_FIELD(ReferenceParams, sampleIndex),
    VCPT_FIELD(ReferenceParams, seed),
    VCPT_FIELD(ReferenceParams, strategy),
    VCPT_FIELD(ReferenceParams, maxBounces),
    VCPT_FIELD(ReferenceParams, emission),
    VCPT_FIELD(ReferenceParams, direct),
    VCPT_FIELD(ReferenceParams, indirect),
    VCPT_FIELD(ReferenceParams, validationBsdf),
    VCPT_FIELD(ReferenceParams, lightSelection),
    VCPT_FIELD(ReferenceParams, triangleSampling),
    VCPT_FIELD(ReferenceParams, causticLightOnly),
    VCPT_FIELD(ReferenceParams, thinGlass),
    VCPT_FIELD(ReferenceParams, pad0),
};
inline constexpr StructLayout kReferenceParamsLayout{
    .name = "ReferenceParams",
    .module = "passes.Reference",
    .size = sizeof(ReferenceParams),
    .fields = kReferenceParamsFields,
};

inline constexpr std::array kReferenceDisplayParamsFields = {
    VCPT_FIELD(ReferenceDisplayParams, size),   VCPT_FIELD(ReferenceDisplayParams, emission),
    VCPT_FIELD(ReferenceDisplayParams, direct), VCPT_FIELD(ReferenceDisplayParams, indirect),
    VCPT_FIELD(ReferenceDisplayParams, output), VCPT_FIELD(ReferenceDisplayParams, component),
};
inline constexpr StructLayout kReferenceDisplayParamsLayout{
    .name = "ReferenceDisplayParams",
    .module = "passes.ReferenceDisplay",
    .size = sizeof(ReferenceDisplayParams),
    .fields = kReferenceDisplayParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
