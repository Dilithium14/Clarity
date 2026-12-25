#ifndef VCPT_SHARED_SKINNING_H
#define VCPT_SHARED_SKINNING_H

// Parameter struct of passes.Skinning: linear blend skinning of one skinned instance's vertices into world space.

#include "shared/Prelude.h"
#include "shared/Scene.h"

// passes.CalabiYau: the largest fourth coordinate a vertex's weights hold.
#define VCPT_CALABI_YAU_FOURTH 2.0
// ... and the size of z1 or z2 under which it counts as 0 (the weights' unorm16 step is 6e-5 of it).
#define VCPT_CALABI_YAU_TIP 1e-3

VCPT_SHARED_BEGIN

// One thread per vertex. Influences are the package's SkinInfluences, 16 bytes per vertex read as a uint4: joints
// 0-1 and 2-3 as uint16 pairs in x and y, weights 0-1 and 2-3 as unorm16 pairs in z and w (summing to 65535).
struct SkinningParams {
    VCPT_PTR(float3) bindPositions; // the mesh's first vertex, bind pose
    VCPT_PTR(GpuVertexAttributes) bindAttributes;
    VCPT_PTR(uint4) influences;
    VCPT_PTR(float3x4) palette;               // world(joint) * inverseBind(joint), one per joint of the skin
    VCPT_PTR(float3) positions;               // out: world space
    VCPT_PTR(GpuVertexAttributes) attributes; // out: normals and tangents in world space, UVs copied
    uint32_t vertexCount;
    uint32_t jointCount; // palette entries; joint indices at or past it count as joint 0
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(SkinningParams) == 56);

inline constexpr std::array kSkinningParamsFields = {
    VCPT_FIELD(SkinningParams, bindPositions), VCPT_FIELD(SkinningParams, bindAttributes),
    VCPT_FIELD(SkinningParams, influences),    VCPT_FIELD(SkinningParams, palette),
    VCPT_FIELD(SkinningParams, positions),     VCPT_FIELD(SkinningParams, attributes),
    VCPT_FIELD(SkinningParams, vertexCount),   VCPT_FIELD(SkinningParams, jointCount),
};
inline constexpr StructLayout kSkinningParamsLayout{
    .name = "SkinningParams",
    .module = "passes.Skinning",
    .size = sizeof(SkinningParams),
    .fields = kSkinningParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
