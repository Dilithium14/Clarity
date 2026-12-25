#ifndef VCPT_SHARED_PROTOTYPE_H
#define VCPT_SHARED_PROTOTYPE_H

// The timing prototype's passes (the design notes, "Timing prototype"; plan: Performance › What
// the RTX 4060 Ti changes): the real frame's rays with dummy shading. After the real primary ray pass,
// passes.PrototypeDirect traces ReSTIR DI's rays (a BSDF candidate and two shadow rays) and passes.PrototypeIndirect
// the indirect path's (a continuation and a light ray per bounce, two bounces): eight rays per pixel in all.
// Indirect runs at half resolution by default on this card (decision 0021): one path per 2 x 2 pixels, from the
// block's top-left primary hit, which passes.PrototypeResolve upsamples into the display.

#include "shared/Prelude.h"
#include "shared/Scene.h"

VCPT_SHARED_BEGIN

struct PrototypeParams {
    uint64_t tlas;
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuMaterial) materials;
    VCPT_PTR(GpuEmitter) emitters;
    VCPT_PTR(GpuAliasBin) aliasTable;
    VCPT_PTR(GpuLightGroup) lightGroups; // the frame's light group multipliers, by GpuInstance::lightGroup
    VCPT_PTR(uint4) hits;                // the primary hit records, size.x * size.y
    float3x4 viewToWorld;
    uint2 size;
    float tanHalfFovY;
    uint32_t emitterCount;
    uint32_t frameIndex;    // seeds the random directions and hashed decisions
    uint32_t direct;        // storage image slot, RGBA16F, full resolution: the direct pass's result
    uint32_t output;        // storage image slot, RGBA8: the resolve pass's dummy output
    uint32_t indirect;      // storage image slot, RGBA16F, size / indirectScale: the indirect pass's result
    uint32_t indirectScale; // 1 for full resolution, 2 for half
    uint32_t pad0;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(PrototypeParams) == 152);

inline constexpr std::array kPrototypeParamsFields = {
    VCPT_FIELD(PrototypeParams, tlas),          VCPT_FIELD(PrototypeParams, geometries),
    VCPT_FIELD(PrototypeParams, instances),     VCPT_FIELD(PrototypeParams, materials),
    VCPT_FIELD(PrototypeParams, emitters),      VCPT_FIELD(PrototypeParams, aliasTable),
    VCPT_FIELD(PrototypeParams, lightGroups),   VCPT_FIELD(PrototypeParams, hits),
    VCPT_FIELD(PrototypeParams, viewToWorld),   VCPT_FIELD(PrototypeParams, size),
    VCPT_FIELD(PrototypeParams, tanHalfFovY),   VCPT_FIELD(PrototypeParams, emitterCount),
    VCPT_FIELD(PrototypeParams, frameIndex),    VCPT_FIELD(PrototypeParams, direct),
    VCPT_FIELD(PrototypeParams, output),        VCPT_FIELD(PrototypeParams, indirect),
    VCPT_FIELD(PrototypeParams, indirectScale), VCPT_FIELD(PrototypeParams, pad0),
};
inline constexpr StructLayout kPrototypeParamsLayout{
    .name = "PrototypeParams",
    .module = "passes.PrototypeDirect",
    .size = sizeof(PrototypeParams),
    .fields = kPrototypeParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
