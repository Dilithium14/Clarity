#ifndef VCPT_SHARED_LOBE_FILTER_H
#define VCPT_SHARED_LOBE_FILTER_H

// The lobe filter's parameters (passes.LobeFilter; the metal plan's stage 2, the design notes;
// decision 0130).

#include "shared/Prelude.h"

// The pyramid's levels past the full-resolution one: level k is 2^k pixels a texel, so 9 reach a lobe tail of about
// 400 pixels at 1440p.
#define VCPT_LOBE_MAX_LEVELS 10U

// LobeFilterParams::flags.
#define VCPT_LOBE_GLOW 1U   // add each replaced pixel's glow (core.Replacement's Replacement::glow) to the lit view
#define VCPT_LOBE_FILTER 2U // blur the replaced pixels by their lobes (else the glow alone)
// A replaced pixel on a flat-shaded mirror takes from each level only its own face's colors, by three pyramids of the
// colors weighted by each axis of the mirrors' face normals (PrimaryRaysParams::facets; decision 0134)
#define VCPT_LOBE_FACETS 4U
// Each replaced pixel's lobe is held to the blur a fold of the curved mirror's image allows, from its neighbors' lobes
// (passes.LobeFilter's foldBound; decision 0158)
#define VCPT_LOBE_FOLD_BOUND 8U

// The lobe filter's indirect dispatches (LobeFilterParams::arguments): prepare, a downsample per level, the filter.
#define VCPT_LOBE_ARGUMENTS (VCPT_LOBE_MAX_LEVELS + 2U)
// The near-mirror words (PrimaryRaysParams::nearMirrors): one for the frame, then one per VCPT_LOBE_TILE square tile,
// set where the tile holds a replaced pixel, so the lobe filter's full-resolution passes skip the rest.
#define VCPT_LOBE_TILE 8U

VCPT_SHARED_BEGIN

struct LobeFilterParams {
    VCPT_PTR(uint4) hits;         // this frame's primary hit records (replaced or not)
    VCPT_PTR(uint4) replacements; // the replaced pixels' views, for the glow
    uint2 size;                   // the frame's
    uint32_t lit;                 // storage image slot: the lit view (stored units), read by prepare, written by filter
    uint32_t lobe;                // storage image slot: passes.PrimaryRays' lobe footprints (RGBA16F)
    uint32_t base;    // storage image slot: the pyramid's full-resolution level (RGBA16F, premultiplied by the mask)
    uint32_t target;  // downsample: the storage slot of the level written
    uint2 targetSize; // downsample: that level's size
    uint32_t source;  // downsample: the sampled slot of the level read
    uint32_t flags;   // VCPT_LOBE_*
    uint32_t levels;  // the pyramid's levels past the full-resolution one, at most VCPT_LOBE_MAX_LEVELS
    float maxStretch; // the lobe's elongation (along over across the plane of incidence) is capped at this
    // The sampled slots of levels 1 to `levels`: 1 to 4, 5 to 8, then 9 and 10 (z and w unused).
    uint4 pyramidLow;
    uint4 pyramidMid;
    uint4 pyramidHigh;
    float minWeight; // a level whose share of the lobe is below this is skipped
    // With VCPT_LOBE_FACETS: the replaced pixels' first mirrors' face normals and flatness (PrimaryRaysParams::facets),
    // and the three moment pyramids (RGBA16F), axis k holding (color, 1) times the mask times the normal's k-th
    // component, downsampled alongside the colors.
    uint32_t facets;   // storage image slot: PrimaryRaysParams::facets, full resolution
    uint32_t pad0;
    uint32_t pad1;
    uint4 momentBase;   // prepare: the storage slots of the three pyramids' full-resolution levels (x, y, z)
    uint4 momentSource; // downsample: the sampled slots of the levels read
    uint4 momentTarget; // downsample: the storage slots of the levels written
    // The sampled slots of axis k's levels 1 to `levels`, at k * VCPT_LOBE_MAX_LEVELS + level - 1.
    uint4 moments[8]; // NOLINT(modernize-avoid-c-arrays): the same declaration in Slang
    // arguments: PrimaryRaysParams::nearMirrors, read, and the passes' VkDispatchIndirectCommands written: prepare, the
    // downsample of each level 1 to `levels`, then the filter (VCPT_LOBE_ARGUMENTS entries at most).
    VCPT_PTR(uint32_t) nearMirrors;
    VCPT_PTR(uint32_t) arguments;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(LobeFilterParams) == 320);

inline constexpr std::array kLobeFilterParamsFields = {
    VCPT_FIELD(LobeFilterParams, hits),        VCPT_FIELD(LobeFilterParams, replacements),
    VCPT_FIELD(LobeFilterParams, size),        VCPT_FIELD(LobeFilterParams, lit),
    VCPT_FIELD(LobeFilterParams, lobe),        VCPT_FIELD(LobeFilterParams, base),
    VCPT_FIELD(LobeFilterParams, target),      VCPT_FIELD(LobeFilterParams, targetSize),
    VCPT_FIELD(LobeFilterParams, source),      VCPT_FIELD(LobeFilterParams, flags),
    VCPT_FIELD(LobeFilterParams, levels),      VCPT_FIELD(LobeFilterParams, maxStretch),
    VCPT_FIELD(LobeFilterParams, pyramidLow),  VCPT_FIELD(LobeFilterParams, pyramidMid),
    VCPT_FIELD(LobeFilterParams, pyramidHigh), VCPT_FIELD(LobeFilterParams, minWeight),
    VCPT_FIELD(LobeFilterParams, facets),       VCPT_FIELD(LobeFilterParams, pad0),
    VCPT_FIELD(LobeFilterParams, pad1),         VCPT_FIELD(LobeFilterParams, momentBase),
    VCPT_FIELD(LobeFilterParams, momentSource), VCPT_FIELD(LobeFilterParams, momentTarget),
    VCPT_FIELD(LobeFilterParams, moments),
    VCPT_FIELD(LobeFilterParams, nearMirrors),  VCPT_FIELD(LobeFilterParams, arguments),
};
inline constexpr StructLayout kLobeFilterParamsLayout{
    .name = "LobeFilterParams",
    .module = "passes.LobeFilter",
    .size = sizeof(LobeFilterParams),
    .fields = kLobeFilterParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
