#ifndef VCPT_SHARED_BSDF_TABLES_GENERATOR_H
#define VCPT_SHARED_BSDF_TABLES_GENERATOR_H

// Parameters of the BSDF table generator's kernels (shaders/tools/BsdfTables.slang, tools/lutgen; decision 0014).

#include "shared/Prelude.h"

VCPT_SHARED_BEGIN

// tools.BsdfTables, entry point "singleScattering": per (entry, replicate, row), the sum over one row of a
// strata × strata jittered grid of the single-scattering albedo estimate F(wo·m, η) G2 / G1(wo), with m sampled from
// the visible normals and wi its reflection (0 below the horizon). Entries are (μ, α, η, unused); η = 0 means F = 1.
// Thread ((entry · replicates) + replicate) · strata + row writes sums[that index]. Entry point "glassScattering" takes
// the same parameters with entries (μ, α, η, side): the rough dielectric's energy albedo seen from outside (side 0) or
// inside (side 1). Entry point "anisotropicScattering" takes entries (μ, α_x, α_y, φ): the single-scattering albedo with
// F = 1 of a lobe stretched along x, seen from azimuth φ.
struct BsdfTablesParams {
    VCPT_PTR(float4) entries;
    VCPT_PTR(float) sums;
    uint32_t entryCount;
    uint32_t replicates;
    uint32_t strata;
    uint32_t seed;
};

// tools.BsdfTables, entry point "fresnelAverage": thread k writes 2∫F_dielectric(μ, η_k) μ dμ by composite Simpson
// with `intervals` (even) intervals.
struct BsdfFresnelAverageParams {
    VCPT_PTR(float) etas;
    VCPT_PTR(float) averages;
    uint32_t count;
    uint32_t intervals;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(BsdfTablesParams) == 32);
static_assert(sizeof(BsdfFresnelAverageParams) == 24);

inline constexpr std::array kBsdfTablesParamsFields = {
    VCPT_FIELD(BsdfTablesParams, entries),    VCPT_FIELD(BsdfTablesParams, sums),
    VCPT_FIELD(BsdfTablesParams, entryCount), VCPT_FIELD(BsdfTablesParams, replicates),
    VCPT_FIELD(BsdfTablesParams, strata),     VCPT_FIELD(BsdfTablesParams, seed),
};
inline constexpr StructLayout kBsdfTablesParamsLayout{
    .name = "BsdfTablesParams",
    .module = "tools.BsdfTables",
    .size = sizeof(BsdfTablesParams),
    .fields = kBsdfTablesParamsFields,
};

inline constexpr std::array kBsdfFresnelAverageParamsFields = {
    VCPT_FIELD(BsdfFresnelAverageParams, etas),
    VCPT_FIELD(BsdfFresnelAverageParams, averages),
    VCPT_FIELD(BsdfFresnelAverageParams, count),
    VCPT_FIELD(BsdfFresnelAverageParams, intervals),
};
inline constexpr StructLayout kBsdfFresnelAverageParamsLayout{
    .name = "BsdfFresnelAverageParams",
    .module = "tools.BsdfTables",
    .size = sizeof(BsdfFresnelAverageParams),
    .fields = kBsdfFresnelAverageParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
