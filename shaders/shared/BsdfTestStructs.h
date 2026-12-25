#ifndef VCPT_SHARED_BSDF_TEST_STRUCTS_H
#define VCPT_SHARED_BSDF_TEST_STRUCTS_H

// Parameters of the BSDF test kernels (shaders/tests/Bsdf*.slang, tests/gpu/BsdfTests.cpp, decision 0013): the GPU runs
// the library, the CPU judges the results.

#include "shared/BsdfTables.h"
#include "shared/BsdfValidation.h"
#include "shared/Prelude.h"

VCPT_SHARED_BEGIN

// tests.BsdfProbe: one evaluation of every building block per input.
struct BsdfProbeInput {
    float3 wo; // unit, local frame
    float alpha;
    float3 wi; // unit
    float eta;
    float3 m; // unit microfacet normal
    float cosine;
    float3 f0;
    float pad0;
    float3 tint;
    float pad1;
};

struct BsdfProbeOutput {
    float d;             // ggxD(m)
    float lambda;        // ggxLambda(wo)
    float g1;            // ggxG1(wo)
    float g2;            // ggxG2(wo, wi)
    float visiblePdf;    // ggxVisibleNormalPdf(wo, m)
    float reflectionPdf; // ggxReflectionPdf(wo, wi)
    float fresnel;       // fresnelDielectric(cosine, eta)
    float pad0;
    float3 f82; // fresnelF82(f0, tint, cosine)
    float pad1;
    float3 f82Average; // fresnelF82Average(f0, tint)
    float pad2;
};

struct BsdfProbeParams {
    VCPT_PTR(BsdfProbeInput) inputs;
    VCPT_PTR(BsdfProbeOutput) outputs;
    uint32_t count;
    uint32_t pad0;
};

// tests.BsdfSampleVndf: `count` reflections of wo about visible normals, one per thread, from independent hashed
// random numbers; `bounded` selects bounded VNDF sampling (Eto and Tokuyoshi 2023) over the spherical cap.
struct BsdfSampleParams {
    VCPT_PTR(float3) directions;
    float3 wo;
    float alpha;
    uint32_t count;
    uint32_t seed;
    uint32_t bounded;
    uint32_t pad0;
};

// tests.BsdfPdfGrid: the probability of each cell of an equal-area (φ, cos θ) grid over the sphere under
// ggxReflectionPdf (or ggxBoundedReflectionPdf when `bounded`), by composite Simpson integration with `subdivisions`
// (even) intervals per axis. Cell (i, j) covers φ in [-π + i·2π/phiCells, ...) and cos θ in [-1 + j·2/cosCells, ...);
// one thread per cell, row j·phiCells + i.
struct BsdfPdfGridParams {
    VCPT_PTR(float) probabilities;
    float3 wo;
    float alpha;
    uint32_t phiCells;
    uint32_t cosCells;
    uint32_t subdivisions;
    uint32_t bounded;
};

// tests.BsdfWeakFurnace: per (case, replicate, chunk), the sum of `samplesPerChunk` estimates of the weak furnace
// integral (1 / cos θo) ∫ D G1(wo) max(0, wo·m) dm with m drawn from D cos θm, so each sum's mean is 1. Thread
// ((case · replicates) + replicate) · chunks + chunk writes sums[that index]. Cases are (wo, α).
struct BsdfWeakFurnaceParams {
    VCPT_PTR(float4) cases;
    VCPT_PTR(float) sums;
    uint32_t caseCount;
    uint32_t replicates;
    uint32_t chunks;
    uint32_t samplesPerChunk;
    uint32_t seed;
    uint32_t pad0;
};

// tests.BsdfTableLookup: every bsdf.Tables lookup at queries[i] = (μ, α, η, unused), for comparison with the host's
// interpolation (renderer::BsdfTables) in double.
struct BsdfTableLookupResult {
    float energy;
    float energyAverage;
    float fresnelAverage;
    float specular;
    float specularAverage;
    float pad0;
    float pad1;
    float pad2;
};

struct BsdfTableLookupParams {
    GpuBsdfTables tables;
    VCPT_PTR(float4) queries;
    VCPT_PTR(BsdfTableLookupResult) results;
    uint32_t count;
    uint32_t pad0;
};

// tests.BsdfStandard: StandardBsdf::create's parameters.
struct BsdfMaterialParams {
    float3 baseColor;
    float metallic;
    float roughness;
    float ior;
    float specularWeight;
    uint32_t validation; // VCPT_BSDF_VALIDATION_* bits
    float3 f82Tint;
    float normalSpread; // spreadNormals(s) after create; 0 leaves the BSDF unchanged
    float3 sheenColor;  // addSheen(color, roughness) after create; black leaves the BSDF unchanged
    float sheenRoughness;
    float anisotropy; // stretch(strength) after create; 0 leaves the BSDF unchanged
    float coatWeight; // addCoat(weight, roughness, normal) after create; 0 leaves the BSDF unchanged
    float coatRoughness;
    uint32_t pad0;
    float3 coatNormal; // unit, in the local frame
    uint32_t pad1;
};

// BsdfStandardTestParams::mode:
// - EVAL: outputs[i] = (eval(wi, wo).rgb, pdf(wi, wo)) with wi = inputs[2i], wo = inputs[2i + 1]
// - SAMPLE: outputs[i] = (sample(wo, u_i).wi, valid ? 1 : 0)
// - ALBEDO: outputs[i] = (the sum of samplesPerThread sample weights from wo = inputs[i].xyz, the valid count)
// - PDF_GRID: outputs[cell · (subdivisions + 1) + a].x = Simpson row a of pdf's integral over a (φ, cos θ) cell
#define VCPT_BSDF_TEST_EVAL 0U
#define VCPT_BSDF_TEST_SAMPLE 1U
#define VCPT_BSDF_TEST_ALBEDO 2U
#define VCPT_BSDF_TEST_PDF_GRID 3U

// tests.BsdfStandard: one StandardBsdf, exercised `count` times in one of the modes above. Random numbers are hashed
// from the thread, the sample index and `seed`.
struct BsdfStandardTestParams {
    GpuBsdfTables tables;
    BsdfMaterialParams material;
    VCPT_PTR(float4) inputs;
    VCPT_PTR(float4) outputs;
    float3 wo;
    uint32_t mode;
    uint32_t count;
    uint32_t seed;
    uint32_t samplesPerThread;
    uint32_t phiCells;
    uint32_t cosCells;
    uint32_t subdivisions;
    uint32_t pad0;
    uint32_t pad1;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(BsdfProbeInput) == 80);
static_assert(sizeof(BsdfProbeOutput) == 64);
static_assert(sizeof(BsdfProbeParams) == 24);
static_assert(sizeof(BsdfSampleParams) == 40);
static_assert(sizeof(BsdfPdfGridParams) == 40);
static_assert(sizeof(BsdfWeakFurnaceParams) == 40);
static_assert(sizeof(BsdfTableLookupResult) == 32);
static_assert(sizeof(BsdfTableLookupParams) == 56);
static_assert(sizeof(BsdfMaterialParams) == 96);
static_assert(sizeof(BsdfStandardTestParams) == 192);

inline constexpr std::array kBsdfProbeInputFields = {
    VCPT_FIELD(BsdfProbeInput, wo),   VCPT_FIELD(BsdfProbeInput, alpha), VCPT_FIELD(BsdfProbeInput, wi),
    VCPT_FIELD(BsdfProbeInput, eta),  VCPT_FIELD(BsdfProbeInput, m),     VCPT_FIELD(BsdfProbeInput, cosine),
    VCPT_FIELD(BsdfProbeInput, f0),   VCPT_FIELD(BsdfProbeInput, pad0),  VCPT_FIELD(BsdfProbeInput, tint),
    VCPT_FIELD(BsdfProbeInput, pad1),
};
inline constexpr StructLayout kBsdfProbeInputLayout{
    .name = "BsdfProbeInput",
    .module = "tests.BsdfProbe",
    .size = sizeof(BsdfProbeInput),
    .fields = kBsdfProbeInputFields,
};

inline constexpr std::array kBsdfProbeOutputFields = {
    VCPT_FIELD(BsdfProbeOutput, d),          VCPT_FIELD(BsdfProbeOutput, lambda),
    VCPT_FIELD(BsdfProbeOutput, g1),         VCPT_FIELD(BsdfProbeOutput, g2),
    VCPT_FIELD(BsdfProbeOutput, visiblePdf), VCPT_FIELD(BsdfProbeOutput, reflectionPdf),
    VCPT_FIELD(BsdfProbeOutput, fresnel),    VCPT_FIELD(BsdfProbeOutput, pad0),
    VCPT_FIELD(BsdfProbeOutput, f82),        VCPT_FIELD(BsdfProbeOutput, pad1),
    VCPT_FIELD(BsdfProbeOutput, f82Average), VCPT_FIELD(BsdfProbeOutput, pad2),
};
inline constexpr StructLayout kBsdfProbeOutputLayout{
    .name = "BsdfProbeOutput",
    .module = "tests.BsdfProbe",
    .size = sizeof(BsdfProbeOutput),
    .fields = kBsdfProbeOutputFields,
};

inline constexpr std::array kBsdfProbeParamsFields = {
    VCPT_FIELD(BsdfProbeParams, inputs),
    VCPT_FIELD(BsdfProbeParams, outputs),
    VCPT_FIELD(BsdfProbeParams, count),
    VCPT_FIELD(BsdfProbeParams, pad0),
};
inline constexpr StructLayout kBsdfProbeParamsLayout{
    .name = "BsdfProbeParams",
    .module = "tests.BsdfProbe",
    .size = sizeof(BsdfProbeParams),
    .fields = kBsdfProbeParamsFields,
};

inline constexpr std::array kBsdfSampleParamsFields = {
    VCPT_FIELD(BsdfSampleParams, directions), VCPT_FIELD(BsdfSampleParams, wo),   VCPT_FIELD(BsdfSampleParams, alpha),
    VCPT_FIELD(BsdfSampleParams, count),      VCPT_FIELD(BsdfSampleParams, seed), VCPT_FIELD(BsdfSampleParams, bounded),
    VCPT_FIELD(BsdfSampleParams, pad0),
};
inline constexpr StructLayout kBsdfSampleParamsLayout{
    .name = "BsdfSampleParams",
    .module = "tests.BsdfSampleVndf",
    .size = sizeof(BsdfSampleParams),
    .fields = kBsdfSampleParamsFields,
};

inline constexpr std::array kBsdfPdfGridParamsFields = {
    VCPT_FIELD(BsdfPdfGridParams, probabilities), VCPT_FIELD(BsdfPdfGridParams, wo),
    VCPT_FIELD(BsdfPdfGridParams, alpha),         VCPT_FIELD(BsdfPdfGridParams, phiCells),
    VCPT_FIELD(BsdfPdfGridParams, cosCells),      VCPT_FIELD(BsdfPdfGridParams, subdivisions),
    VCPT_FIELD(BsdfPdfGridParams, bounded),
};
inline constexpr StructLayout kBsdfPdfGridParamsLayout{
    .name = "BsdfPdfGridParams",
    .module = "tests.BsdfPdfGrid",
    .size = sizeof(BsdfPdfGridParams),
    .fields = kBsdfPdfGridParamsFields,
};

inline constexpr std::array kBsdfWeakFurnaceParamsFields = {
    VCPT_FIELD(BsdfWeakFurnaceParams, cases),     VCPT_FIELD(BsdfWeakFurnaceParams, sums),
    VCPT_FIELD(BsdfWeakFurnaceParams, caseCount), VCPT_FIELD(BsdfWeakFurnaceParams, replicates),
    VCPT_FIELD(BsdfWeakFurnaceParams, chunks),    VCPT_FIELD(BsdfWeakFurnaceParams, samplesPerChunk),
    VCPT_FIELD(BsdfWeakFurnaceParams, seed),      VCPT_FIELD(BsdfWeakFurnaceParams, pad0),
};
inline constexpr StructLayout kBsdfWeakFurnaceParamsLayout{
    .name = "BsdfWeakFurnaceParams",
    .module = "tests.BsdfWeakFurnace",
    .size = sizeof(BsdfWeakFurnaceParams),
    .fields = kBsdfWeakFurnaceParamsFields,
};

inline constexpr std::array kBsdfTableLookupResultFields = {
    VCPT_FIELD(BsdfTableLookupResult, energy),
    VCPT_FIELD(BsdfTableLookupResult, energyAverage),
    VCPT_FIELD(BsdfTableLookupResult, fresnelAverage),
    VCPT_FIELD(BsdfTableLookupResult, specular),
    VCPT_FIELD(BsdfTableLookupResult, specularAverage),
    VCPT_FIELD(BsdfTableLookupResult, pad0),
    VCPT_FIELD(BsdfTableLookupResult, pad1),
    VCPT_FIELD(BsdfTableLookupResult, pad2),
};
inline constexpr StructLayout kBsdfTableLookupResultLayout{
    .name = "BsdfTableLookupResult",
    .module = "tests.BsdfTableLookup",
    .size = sizeof(BsdfTableLookupResult),
    .fields = kBsdfTableLookupResultFields,
};

inline constexpr std::array kBsdfTableLookupParamsFields = {
    VCPT_FIELD(BsdfTableLookupParams, tables),  VCPT_FIELD(BsdfTableLookupParams, queries),
    VCPT_FIELD(BsdfTableLookupParams, results), VCPT_FIELD(BsdfTableLookupParams, count),
    VCPT_FIELD(BsdfTableLookupParams, pad0),
};
inline constexpr StructLayout kBsdfTableLookupParamsLayout{
    .name = "BsdfTableLookupParams",
    .module = "tests.BsdfTableLookup",
    .size = sizeof(BsdfTableLookupParams),
    .fields = kBsdfTableLookupParamsFields,
};

inline constexpr std::array kBsdfMaterialParamsFields = {
    VCPT_FIELD(BsdfMaterialParams, baseColor),      VCPT_FIELD(BsdfMaterialParams, metallic),
    VCPT_FIELD(BsdfMaterialParams, roughness),      VCPT_FIELD(BsdfMaterialParams, ior),
    VCPT_FIELD(BsdfMaterialParams, specularWeight), VCPT_FIELD(BsdfMaterialParams, validation),
    VCPT_FIELD(BsdfMaterialParams, f82Tint),        VCPT_FIELD(BsdfMaterialParams, normalSpread),
    VCPT_FIELD(BsdfMaterialParams, sheenColor),     VCPT_FIELD(BsdfMaterialParams, sheenRoughness),
    VCPT_FIELD(BsdfMaterialParams, anisotropy),     VCPT_FIELD(BsdfMaterialParams, coatWeight),
    VCPT_FIELD(BsdfMaterialParams, coatRoughness),  VCPT_FIELD(BsdfMaterialParams, pad0),
    VCPT_FIELD(BsdfMaterialParams, coatNormal),     VCPT_FIELD(BsdfMaterialParams, pad1),
};
inline constexpr StructLayout kBsdfMaterialParamsLayout{
    .name = "BsdfMaterialParams",
    .module = "tests.BsdfStandard",
    .size = sizeof(BsdfMaterialParams),
    .fields = kBsdfMaterialParamsFields,
};

inline constexpr std::array kBsdfStandardTestParamsFields = {
    VCPT_FIELD(BsdfStandardTestParams, tables),
    VCPT_FIELD(BsdfStandardTestParams, material),
    VCPT_FIELD(BsdfStandardTestParams, inputs),
    VCPT_FIELD(BsdfStandardTestParams, outputs),
    VCPT_FIELD(BsdfStandardTestParams, wo),
    VCPT_FIELD(BsdfStandardTestParams, mode),
    VCPT_FIELD(BsdfStandardTestParams, count),
    VCPT_FIELD(BsdfStandardTestParams, seed),
    VCPT_FIELD(BsdfStandardTestParams, samplesPerThread),
    VCPT_FIELD(BsdfStandardTestParams, phiCells),
    VCPT_FIELD(BsdfStandardTestParams, cosCells),
    VCPT_FIELD(BsdfStandardTestParams, subdivisions),
    VCPT_FIELD(BsdfStandardTestParams, pad0),
    VCPT_FIELD(BsdfStandardTestParams, pad1),
};
inline constexpr StructLayout kBsdfStandardTestParamsLayout{
    .name = "BsdfStandardTestParams",
    .module = "tests.BsdfStandard",
    .size = sizeof(BsdfStandardTestParams),
    .fields = kBsdfStandardTestParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
