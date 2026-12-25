#ifndef VCPT_SHARED_LIGHT_BVH_REFIT_H
#define VCPT_SHARED_LIGHT_BVH_REFIT_H

// Parameter struct of passes.LightBvhRefit: the light BVH's boxes and cones refit to moving emitters (plan: Moving
// lights; the design notes, step 8).

#include "shared/Prelude.h"
#include "shared/Scene.h"

VCPT_SHARED_BEGIN

// One thread per node of order[first, first + count): with `leaves`, each a leaf rebuilt from its emitter's current
// triangle; else each an interior node made the union of its two children, which an earlier dispatch refit.
struct LightBvhRefitParams {
    VCPT_PTR(GpuLightNode) nodes; // in and out
    VCPT_PTR(uint32_t) order;     // node indices: the leaves, then the interior nodes by depth, deepest first
    VCPT_PTR(GpuEmitter) emitters;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuMaterial) materials;
    VCPT_PTR(GpuLightGroup) lightGroups;
    uint32_t first;
    uint32_t count;
    uint32_t leaves;
    uint32_t pad0;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(LightBvhRefitParams) == 72);

inline constexpr std::array kLightBvhRefitParamsFields = {
    VCPT_FIELD(LightBvhRefitParams, nodes),       VCPT_FIELD(LightBvhRefitParams, order),
    VCPT_FIELD(LightBvhRefitParams, emitters),    VCPT_FIELD(LightBvhRefitParams, instances),
    VCPT_FIELD(LightBvhRefitParams, geometries),  VCPT_FIELD(LightBvhRefitParams, materials),
    VCPT_FIELD(LightBvhRefitParams, lightGroups), VCPT_FIELD(LightBvhRefitParams, first),
    VCPT_FIELD(LightBvhRefitParams, count),       VCPT_FIELD(LightBvhRefitParams, leaves),
    VCPT_FIELD(LightBvhRefitParams, pad0),
};
inline constexpr StructLayout kLightBvhRefitParamsLayout{
    .name = "LightBvhRefitParams",
    .module = "passes.LightBvhRefit",
    .size = sizeof(LightBvhRefitParams),
    .fields = kLightBvhRefitParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
