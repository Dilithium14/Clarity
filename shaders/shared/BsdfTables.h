#ifndef VCPT_SHARED_BSDF_TABLES_H
#define VCPT_SHARED_BSDF_TABLES_H

// The BSDF lookup tables as shaders read them (decision 0014; the design notes, "The tables"). One
// float buffer holds, in order:
// - E[r][μ]: directional albedo of single-scattering GGX with F = 1 (roughnessCount × muCount values)
// - E_avg[r]: 2∫E μ dμ of the interpolated E (roughnessCount)
// - F_avg[η]: 2∫F_dielectric(μ, η) μ dμ (etaCount)
// - E_spec[η][r][μ]: albedo of the compensated dielectric specular lobe (etaCount × roughnessCount × muCount)
// - E_spec,avg[η][r]: 2∫E_spec μ dμ of the interpolated E_spec (etaCount × roughnessCount)
// - E_glass[side][η][r][μ]: energy albedo of the single-scattering rough dielectric (bsdf.Dielectric: reflection and
//   transmission, weights times (η_i / η_o)²) at |cos θo| = μ, from outside (side 0, relative IOR η) and from inside
//   (side 1, 1/η) (2 × etaCount × roughnessCount × muCount; M10 step 2)
// - E_glass,avg[side][η][r]: 2∫E_glass μ dμ of the interpolated E_glass (2 × etaCount × roughnessCount)
// - E_aniso[r_x][r_y][φ][x]: E for an anisotropic lobe (M10 step 6), α_x = r_x² along the frame's x and α_y = r_y²
//   across it, seen from azimuth φ; r on VCPT_ANISOTROPY_ROUGHNESS nodes from √kMinAlpha to 1, t = √|cos φ| on
//   VCPT_ANISOTROPY_PHI nodes from 0 to 1 (the lobe is symmetric about both axes; a stretched lobe's E changes fastest
//   across it, near φ = π/2, where t spends its nodes), x = √μ on VCPT_ANISOTROPY_MU nodes from 0 to 1. Accurate
//   where α_x >= α_y, the only half a lobe reads (StandardBsdf::stretch). No isotropic α stands in for the pair: the geometric mean lost up to 46% of a white metal's light
// - E_aniso,avg[r_x][r_y]: its cosine-weighted average over the hemisphere, exact for the interpolated E_aniso
// - The sheen LTC [α][μ][3] (M10 step 5, decision 0192): ltc-sheen's fitted (a, b, R) per sheen roughness α and cos θo,
//   VCPT_SHEEN_LTC_RESOLUTION nodes on each axis from 0 to 1, appended when the tables are uploaded (BsdfTables::
//   gpuValues), not stored in the tables' file: it is fixed data, not generated
// Axes: r_j = r_min + j (1 − r_min) / (roughnessCount − 1) with r_min = √kMinAlpha and α_j = r_j², so the floor is row
// 0 exactly; η_k = etaMin + k (etaMax − etaMin) /
// (etaCount − 1); and a μ axis warped per row, x_i = i / (muCount − 1) at μ = x c_j / (1 + c_j − x), the inverse of
// x = μ(1 + c_j) / (μ + c_j), with c_j = max(α_j, muWarpMin). The warp spends nodes where μ is near c_j: the shadowing
// transition sits at μ ≈ α, which a uniform μ axis can't resolve at low roughness, and the floor keeps enough nodes
// for the Fresnel curve across the rest of the row. Lookups warp μ with each row's own c_j, interpolate linearly,
// and clamp at the ends; the averages are exact integrals of those row interpolants.

#include "shared/Prelude.h"

#define VCPT_SHEEN_LTC_RESOLUTION 32U
#define VCPT_ANISOTROPY_ROUGHNESS 16U
#define VCPT_ANISOTROPY_PHI 12U
#define VCPT_ANISOTROPY_MU 16U

// In Slang the struct lives in one module, bsdf.Tables, which defines VCPT_BSDF_TABLES_MODULE before including this
// file; every other includer imports that module, so the type is declared once (as shared/Scene.h does).
#if defined(__SLANG__) && !defined(VCPT_BSDF_TABLES_MODULE)
import bsdf.Tables;
#else

VCPT_SHARED_BEGIN

struct GpuBsdfTables {
    VCPT_PTR(float) data;
    uint32_t muCount;
    uint32_t roughnessCount;
    uint32_t etaCount;
    float etaMin;
    float etaMax;
    float muWarpMin; // c_min: row j's μ axis warps with c_j = max(α_j, c_min)
};

VCPT_SHARED_END

#endif

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(GpuBsdfTables) == 32);

inline constexpr std::array kGpuBsdfTablesFields = {
    VCPT_FIELD(GpuBsdfTables, data),      VCPT_FIELD(GpuBsdfTables, muCount), VCPT_FIELD(GpuBsdfTables, roughnessCount),
    VCPT_FIELD(GpuBsdfTables, etaCount),  VCPT_FIELD(GpuBsdfTables, etaMin),  VCPT_FIELD(GpuBsdfTables, etaMax),
    VCPT_FIELD(GpuBsdfTables, muWarpMin),
};
inline constexpr StructLayout kGpuBsdfTablesLayout{
    .name = "GpuBsdfTables",
    .module = "bsdf.Tables",
    .size = sizeof(GpuBsdfTables),
    .fields = kGpuBsdfTablesFields,
};

} // namespace vcpt::shared

#endif

#endif
