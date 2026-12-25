#ifndef VCPT_SHARED_SAMPLING_TEST_STRUCTS_H
#define VCPT_SHARED_SAMPLING_TEST_STRUCTS_H

// Parameters of the reference mode's sampling test kernels (shaders/tests/, tests/gpu/SamplingTests.cpp).

#include "shared/Prelude.h"
#include "shared/Scene.h"

VCPT_SHARED_BEGIN

// tests.Sobol: thread i writes core.Sobol's point `firstIndex + i` for `seed`: its raw bits and its floats.
struct SobolTestParams {
    VCPT_PTR(uint4) bits;
    VCPT_PTR(float4) values;
    uint32_t firstIndex;
    uint32_t count;
    uint32_t seed;
    uint32_t pad0;
};

// tests.EmitterSelection: thread i selects an emitter from `bins` with u = inputs[i], writing the emitter and its pmf.
struct EmitterSelectionParams {
    VCPT_PTR(GpuAliasBin) bins;
    VCPT_PTR(float) inputs;
    VCPT_PTR(float2) outputs; // (emitter as a float's bits, pmf)
    uint32_t binCount;
    uint32_t count;
};

// tests.EmissionProfile: thread i writes core.Emission's emissionProfile at cos θ = inputs[i] for a material with
// these cosines.
struct EmissionProfileParams {
    VCPT_PTR(float) inputs;
    VCPT_PTR(float) outputs;
    float cosInner;
    float cosOuter;
    uint32_t count;
    uint32_t pad0;
};

// tests.Spectral (M10 step 7): thread i draws a wavelength with u = (i + 0.5) / count and writes, as two float4s,
// (its weight's R, G, B, the wavelength) and (its density, then the IOR of a glass of `iorD` and `dispersion` at the
// F, d and C lines).
struct SpectralTestParams {
    VCPT_PTR(float4) outputs;
    float iorD;
    float dispersion;
    uint32_t count;
    uint32_t pad0;
};

// tests.EmitterLookup: thread i reads emitter i's record and maps its (instance, geometry, primitive) back through
// the scene tables with emitterOfHit, writing the result (it must be i).
struct EmitterLookupParams {
    VCPT_PTR(GpuEmitter) emitters;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(uint32_t) results;
    uint32_t count;
    uint32_t pad0;
};

// tests.LightIrradiance: irradiance at `origin` (normal `normal`) from one triangle of constant radiance, by light
// sampling with core.Lights. Thread r sums `samples` estimates of L cos θx / pdf from Sobol points with seed + r.
struct LightIrradianceParams {
    VCPT_PTR(float) sums;
    float3 p0;
    float radiance;
    float3 p1;
    uint32_t twoSided;
    float3 p2;
    uint32_t samples;
    float3 origin;
    uint32_t replicates;
    float3 normal;
    uint32_t seed;
    uint32_t triangleSampling; // VCPT_TRIANGLE_SAMPLING_*
    uint32_t pad0;
};

// tests.EmitterGeometry: emitter i loaded from the scene tables: (normal, area) and (radiance toward a point 1 m in
// front of its centroid, two-sided ? 1 : 0).
// Also tests.EmitterPieceHits, with one result per emitter.
struct EmitterGeometryParams {
    VCPT_PTR(GpuEmitter) emitters;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuMaterial) materials;
    VCPT_PTR(GpuLightGroup) lightGroups; // the frame's light group multipliers, by GpuInstance::lightGroup
    VCPT_PTR(float4) results;            // two per emitter
    uint32_t count;
    uint32_t pad0;
};

// tests.TriangleSampling: thread i samples a point on one triangle from `origin` with u = inputs[i] by core.Lights'
// sampleEmitter, writing (the point, its pdf), or a zero pdf when the sample is invalid.
struct TriangleSamplingParams {
    VCPT_PTR(float2) inputs;
    VCPT_PTR(float4) outputs;
    float3 p0;
    uint32_t count;
    float3 p1;
    uint32_t triangleSampling; // VCPT_TRIANGLE_SAMPLING_*
    float3 p2;
    uint32_t pad0;
    float3 origin;
    uint32_t pad1;
};

// tests.LightBvhSelection: thread i, at point i / samplesPerPoint, samples the light BVH with u = inputs[i] and
// writes (the chosen emitter as a float's bits, its pmf from sampling, the PMF query for it, the PMF query for
// emitter i % emitterCount). Points are two float4s each: (position, 0), (normal, 0).
struct LightBvhSelectionParams {
    VCPT_PTR(GpuLightNode) nodes;
    VCPT_PTR(uint2) trails;
    VCPT_PTR(float4) points;
    VCPT_PTR(float) inputs;
    VCPT_PTR(float4) outputs;
    uint32_t emitterCount;
    uint32_t samplesPerPoint;
    uint32_t count;
    uint32_t pad0;
};

// tests.Reservoir: thread i < count streams `candidateCount` candidates through core.Reservoir (candidate k is emitter
// firstEmitter + k, with candidates[k] = (b1, b2, p̂, resampling weight)) using u = inputs[i * (candidateCount + 2) +
// k]: once into one reservoir, and once split at `split` into two reservoirs that are finalized, packed, unpacked and
// combined with the last two inputs. Both are finalized with normalization M and written packed to outputs[2i] and
// outputs[2i + 1]. Thread i < conversionCount converts conversions[3i, 3i + 2] = (origin, solid-angle pdf),
// (point, 0), (light normal, 0) to area measure into areaPdfs[i]; thread i < barycentricCount packs barycentrics[i]
// into packedBarycentrics[i].
struct ReservoirTestParams {
    VCPT_PTR(float4) candidates;
    VCPT_PTR(float) inputs;
    VCPT_PTR(uint4) outputs;
    VCPT_PTR(float4) conversions;
    VCPT_PTR(float) areaPdfs;
    VCPT_PTR(float2) barycentrics;
    VCPT_PTR(uint32_t) packedBarycentrics;
    uint32_t firstEmitter;
    uint32_t candidateCount;
    uint32_t split;
    uint32_t count;
    uint32_t conversionCount;
    uint32_t barycentricCount;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(SobolTestParams) == 32);
static_assert(sizeof(EmitterSelectionParams) == 32);
static_assert(sizeof(EmissionProfileParams) == 32);
static_assert(sizeof(SpectralTestParams) == 24);
static_assert(sizeof(EmitterLookupParams) == 40);
static_assert(sizeof(LightIrradianceParams) == 96);
static_assert(sizeof(EmitterGeometryParams) == 56);
static_assert(sizeof(LightBvhSelectionParams) == 56);
static_assert(sizeof(TriangleSamplingParams) == 80);
static_assert(sizeof(ReservoirTestParams) == 80);

inline constexpr std::array kSobolTestParamsFields = {
    VCPT_FIELD(SobolTestParams, bits),  VCPT_FIELD(SobolTestParams, values), VCPT_FIELD(SobolTestParams, firstIndex),
    VCPT_FIELD(SobolTestParams, count), VCPT_FIELD(SobolTestParams, seed),   VCPT_FIELD(SobolTestParams, pad0),
};
inline constexpr StructLayout kSobolTestParamsLayout{
    .name = "SobolTestParams",
    .module = "tests.Sobol",
    .size = sizeof(SobolTestParams),
    .fields = kSobolTestParamsFields,
};

inline constexpr std::array kEmitterSelectionParamsFields = {
    VCPT_FIELD(EmitterSelectionParams, bins),    VCPT_FIELD(EmitterSelectionParams, inputs),
    VCPT_FIELD(EmitterSelectionParams, outputs), VCPT_FIELD(EmitterSelectionParams, binCount),
    VCPT_FIELD(EmitterSelectionParams, count),
};
inline constexpr StructLayout kEmitterSelectionParamsLayout{
    .name = "EmitterSelectionParams",
    .module = "tests.EmitterSelection",
    .size = sizeof(EmitterSelectionParams),
    .fields = kEmitterSelectionParamsFields,
};

inline constexpr std::array kEmissionProfileParamsFields = {
    VCPT_FIELD(EmissionProfileParams, inputs),   VCPT_FIELD(EmissionProfileParams, outputs),
    VCPT_FIELD(EmissionProfileParams, cosInner), VCPT_FIELD(EmissionProfileParams, cosOuter),
    VCPT_FIELD(EmissionProfileParams, count),    VCPT_FIELD(EmissionProfileParams, pad0),
};
inline constexpr StructLayout kEmissionProfileParamsLayout{
    .name = "EmissionProfileParams",
    .module = "tests.EmissionProfile",
    .size = sizeof(EmissionProfileParams),
    .fields = kEmissionProfileParamsFields,
};

inline constexpr std::array kSpectralTestParamsFields = {
    VCPT_FIELD(SpectralTestParams, outputs),    VCPT_FIELD(SpectralTestParams, iorD),
    VCPT_FIELD(SpectralTestParams, dispersion), VCPT_FIELD(SpectralTestParams, count),
    VCPT_FIELD(SpectralTestParams, pad0),
};
inline constexpr StructLayout kSpectralTestParamsLayout{
    .name = "SpectralTestParams",
    .module = "tests.Spectral",
    .size = sizeof(SpectralTestParams),
    .fields = kSpectralTestParamsFields,
};

inline constexpr std::array kEmitterLookupParamsFields = {
    VCPT_FIELD(EmitterLookupParams, emitters),   VCPT_FIELD(EmitterLookupParams, instances),
    VCPT_FIELD(EmitterLookupParams, geometries), VCPT_FIELD(EmitterLookupParams, results),
    VCPT_FIELD(EmitterLookupParams, count),      VCPT_FIELD(EmitterLookupParams, pad0),
};
inline constexpr StructLayout kEmitterLookupParamsLayout{
    .name = "EmitterLookupParams",
    .module = "tests.EmitterLookup",
    .size = sizeof(EmitterLookupParams),
    .fields = kEmitterLookupParamsFields,
};

inline constexpr std::array kLightIrradianceParamsFields = {
    VCPT_FIELD(LightIrradianceParams, sums),       VCPT_FIELD(LightIrradianceParams, p0),
    VCPT_FIELD(LightIrradianceParams, radiance),   VCPT_FIELD(LightIrradianceParams, p1),
    VCPT_FIELD(LightIrradianceParams, twoSided),   VCPT_FIELD(LightIrradianceParams, p2),
    VCPT_FIELD(LightIrradianceParams, samples),    VCPT_FIELD(LightIrradianceParams, origin),
    VCPT_FIELD(LightIrradianceParams, replicates), VCPT_FIELD(LightIrradianceParams, normal),
    VCPT_FIELD(LightIrradianceParams, seed),       VCPT_FIELD(LightIrradianceParams, triangleSampling),
    VCPT_FIELD(LightIrradianceParams, pad0),
};
inline constexpr StructLayout kLightIrradianceParamsLayout{
    .name = "LightIrradianceParams",
    .module = "tests.LightIrradiance",
    .size = sizeof(LightIrradianceParams),
    .fields = kLightIrradianceParamsFields,
};

inline constexpr std::array kEmitterGeometryParamsFields = {
    VCPT_FIELD(EmitterGeometryParams, emitters),    VCPT_FIELD(EmitterGeometryParams, instances),
    VCPT_FIELD(EmitterGeometryParams, geometries),  VCPT_FIELD(EmitterGeometryParams, materials),
    VCPT_FIELD(EmitterGeometryParams, lightGroups), VCPT_FIELD(EmitterGeometryParams, results),
    VCPT_FIELD(EmitterGeometryParams, count),       VCPT_FIELD(EmitterGeometryParams, pad0),
};
inline constexpr StructLayout kEmitterGeometryParamsLayout{
    .name = "EmitterGeometryParams",
    .module = "tests.EmitterGeometry",
    .size = sizeof(EmitterGeometryParams),
    .fields = kEmitterGeometryParamsFields,
};

inline constexpr std::array kTriangleSamplingParamsFields = {
    VCPT_FIELD(TriangleSamplingParams, inputs), VCPT_FIELD(TriangleSamplingParams, outputs),
    VCPT_FIELD(TriangleSamplingParams, p0),     VCPT_FIELD(TriangleSamplingParams, count),
    VCPT_FIELD(TriangleSamplingParams, p1),     VCPT_FIELD(TriangleSamplingParams, triangleSampling),
    VCPT_FIELD(TriangleSamplingParams, p2),     VCPT_FIELD(TriangleSamplingParams, pad0),
    VCPT_FIELD(TriangleSamplingParams, origin), VCPT_FIELD(TriangleSamplingParams, pad1),
};
inline constexpr StructLayout kTriangleSamplingParamsLayout{
    .name = "TriangleSamplingParams",
    .module = "tests.TriangleSampling",
    .size = sizeof(TriangleSamplingParams),
    .fields = kTriangleSamplingParamsFields,
};

inline constexpr std::array kLightBvhSelectionParamsFields = {
    VCPT_FIELD(LightBvhSelectionParams, nodes),
    VCPT_FIELD(LightBvhSelectionParams, trails),
    VCPT_FIELD(LightBvhSelectionParams, points),
    VCPT_FIELD(LightBvhSelectionParams, inputs),
    VCPT_FIELD(LightBvhSelectionParams, outputs),
    VCPT_FIELD(LightBvhSelectionParams, emitterCount),
    VCPT_FIELD(LightBvhSelectionParams, samplesPerPoint),
    VCPT_FIELD(LightBvhSelectionParams, count),
    VCPT_FIELD(LightBvhSelectionParams, pad0),
};
inline constexpr StructLayout kLightBvhSelectionParamsLayout{
    .name = "LightBvhSelectionParams",
    .module = "tests.LightBvhSelection",
    .size = sizeof(LightBvhSelectionParams),
    .fields = kLightBvhSelectionParamsFields,
};

inline constexpr std::array kReservoirTestParamsFields = {
    VCPT_FIELD(ReservoirTestParams, candidates),
    VCPT_FIELD(ReservoirTestParams, inputs),
    VCPT_FIELD(ReservoirTestParams, outputs),
    VCPT_FIELD(ReservoirTestParams, conversions),
    VCPT_FIELD(ReservoirTestParams, areaPdfs),
    VCPT_FIELD(ReservoirTestParams, barycentrics),
    VCPT_FIELD(ReservoirTestParams, packedBarycentrics),
    VCPT_FIELD(ReservoirTestParams, firstEmitter),
    VCPT_FIELD(ReservoirTestParams, candidateCount),
    VCPT_FIELD(ReservoirTestParams, split),
    VCPT_FIELD(ReservoirTestParams, count),
    VCPT_FIELD(ReservoirTestParams, conversionCount),
    VCPT_FIELD(ReservoirTestParams, barycentricCount),
};
inline constexpr StructLayout kReservoirTestParamsLayout{
    .name = "ReservoirTestParams",
    .module = "tests.Reservoir",
    .size = sizeof(ReservoirTestParams),
    .fields = kReservoirTestParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
