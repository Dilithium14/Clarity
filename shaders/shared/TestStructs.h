#ifndef VCPT_SHARED_TEST_STRUCTS_H
#define VCPT_SHARED_TEST_STRUCTS_H

// Parameter structs of the test shaders in shaders/tests/.

#include "shared/Prelude.h"

VCPT_SHARED_BEGIN

// tests.WriteValues: thread i writes value + i to output[i].
struct WriteValuesParams {
    VCPT_PTR(uint32_t) output;
    uint32_t value;
    uint32_t count;
};

// tests.WriteImage: writes color * (x, y, 1, 1) to every pixel of a bindless storage image.
struct WriteImageParams {
    uint32_t image; // storage image slot
    uint2 size;
    float4 color;
};

// tests.LayoutProbe: every kind of field a shared struct may hold, at offsets where scalar layout and std430
// disagree, plus the matrices whose storage order the shader reads back.
struct LayoutProbeParams {
    float first;
    float3 vector3; // offset 4 in scalar layout, 16 in std430
    float afterVector3;
    uint32_t pad0;
    VCPT_PTR(float) output;
    float4x4 transform;
    float3x4 affine;
    float4 column;
    uint2 pair;
    int32_t signedValue;
    uint32_t pad1;
};

// tests.RayQuery: what one ray found.
struct RayQueryTestHit {
    uint32_t committed;           // 1 when the ray committed a triangle hit
    uint32_t instanceCustomIndex; // CommittedInstanceID
    uint32_t geometryIndex;
    uint32_t primitiveIndex;
    float2 barycentrics;
    float distance;      // CommittedRayT
    uint32_t candidates; // non-opaque candidates the loop saw (each one committed)
};

// tests.RayQuery: thread i traces ray i against the TLAS at `tlas` and writes hits[i]. Each ray is two float4s:
// (origin, tMin) and (direction, tMax).
struct RayQueryTestParams {
    uint64_t tlas;
    VCPT_PTR(float4) rays;
    VCPT_PTR(RayQueryTestHit) hits;
    uint32_t rayCount;
    uint32_t pad0;
};

// tests.ReadTexture: thread (x, y) loads texel (x, y) of one mip level of a bindless sampled image, unfiltered, and
// writes it to output[y * size.x + x].
struct ReadTextureParams {
    VCPT_PTR(float4) output;
    uint32_t texture; // sampled image slot
    uint32_t mipLevel;
    uint2 size; // the level's size
};

// tests.FiniteInject: writes 1 to every pixel of a storage image except `bad`, which gets `badValue` (a NaN or an
// Inf made on the host).
struct FiniteInjectParams {
    uint32_t image; // storage image slot
    uint2 size;
    uint2 bad;
    uint32_t pad0;
    float4 badValue;
};

// tests.AccumulateImage: folds a storage image into a running mean held in a buffer, as the reference accumulates
// (sample n weighs 1 / (n + 1), and n = 0 overwrites), so a test averages many frames without reading each back. The
// mean's alpha is the mean squared luminance.
struct AccumulateImageParams {
    VCPT_PTR(float4) mean; // size.x * size.y, row by row
    uint2 size;
    uint32_t image; // storage image slot
    uint32_t sampleIndex;
};

// tests.TerminatorOffset: case i evaluates core.Scene's terminatorOffsetAmount on inputs[3i] (the shading normal, and
// the cutoff in w), inputs[3i + 1] (the geometric normal) and inputs[3i + 2] (the direction), into amounts[i].
struct TerminatorOffsetTestParams {
    VCPT_PTR(float4) inputs;
    VCPT_PTR(float) amounts;
    uint32_t count;
    uint32_t pad0;
};

// tests.HashGrid: case i's key from points[i] (the position, and in w the distance to the camera) and normals[i]: its
// level and packed level and octant in keys[2i].xy, its slot hash and fingerprint in keys[2i].zw, and its cell in
// keys[2i + 1].xyz; then, with `insert`, every case inserted into `fingerprints` (capacityMask + 1 slots, cleared),
// the slot it got into slots[i].
struct HashGridTestParams {
    VCPT_PTR(float4) points;
    VCPT_PTR(float4) normals;
    VCPT_PTR(uint4) keys;
    VCPT_PTR(uint32_t) fingerprints;
    VCPT_PTR(uint32_t) slots;
    uint32_t count;
    uint32_t capacityMask;
    uint32_t insert; // 1: insert the keys too
    float cellsPerDistance;
};

// tests.TextureFootprint: setPixelFootprint's UV gradients for each case (7 float4 of inputs, one output).
struct TextureFootprintTestParams {
    VCPT_PTR(float4) inputs;
    VCPT_PTR(float4) outputs;
    uint32_t count;
    uint32_t pad0;
};

// tests.ImageFromBuffer: image[x, y] = values[y * size.x + x].
struct ImageFromBufferParams {
    VCPT_PTR(float4) values;
    uint2 size;
    uint32_t image; // storage image slot
    uint32_t pad0;
};

// ToneMappingTestParams::function: what tests.ToneMapping applies to each input.
#define VCPT_TONE_TEST_GT7_SDR 0U          // core.ToneMapping's gt7Sdr().apply, linear Rec.2020 in
#define VCPT_TONE_TEST_GT7_HDR 1U          // gt7Hdr(peakLuminance).apply
#define VCPT_TONE_TEST_REC709_ROUNDTRIP 2U // rec2020ToRec709(rec709ToRec2020(x))
#define VCPT_TONE_TEST_AGX 3U
#define VCPT_TONE_TEST_PBR_NEUTRAL 4U
#define VCPT_TONE_TEST_YCOCG 5U           // core.Color's rgbToYCoCg (for the final resolve)
#define VCPT_TONE_TEST_YCOCG_ROUNDTRIP 6U // yCoCgToRgb(rgbToYCoCg(x))

// tests.ToneMapping: outputs[i].xyz = function(inputs[i].xyz).
struct ToneMappingTestParams {
    VCPT_PTR(float4) inputs;
    VCPT_PTR(float4) outputs;
    uint32_t count;
    uint32_t function;   // VCPT_TONE_TEST_*
    float peakLuminance; // cd/m², for VCPT_TONE_TEST_GT7_HDR
    uint32_t pad0;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(WriteValuesParams) == 16);
static_assert(sizeof(WriteImageParams) == 28);
static_assert(sizeof(LayoutProbeParams) == 176);
static_assert(sizeof(RayQueryTestHit) == 32);
static_assert(sizeof(RayQueryTestParams) == 32);
static_assert(sizeof(ReadTextureParams) == 24);
static_assert(sizeof(TerminatorOffsetTestParams) == 24);
static_assert(sizeof(HashGridTestParams) == 56);
static_assert(sizeof(ToneMappingTestParams) == 32);
static_assert(sizeof(ImageFromBufferParams) == 24);
static_assert(sizeof(TextureFootprintTestParams) == 24);
static_assert(offsetof(LayoutProbeParams, vector3) == 4);
static_assert(offsetof(LayoutProbeParams, output) == 24);

inline constexpr std::array kWriteValuesParamsFields = {
    VCPT_FIELD(WriteValuesParams, output),
    VCPT_FIELD(WriteValuesParams, value),
    VCPT_FIELD(WriteValuesParams, count),
};
inline constexpr StructLayout kWriteValuesParamsLayout{
    .name = "WriteValuesParams",
    .module = "tests.WriteValues",
    .size = sizeof(WriteValuesParams),
    .fields = kWriteValuesParamsFields,
};

inline constexpr std::array kTerminatorOffsetTestParamsFields = {
    VCPT_FIELD(TerminatorOffsetTestParams, inputs),
    VCPT_FIELD(TerminatorOffsetTestParams, amounts),
    VCPT_FIELD(TerminatorOffsetTestParams, count),
    VCPT_FIELD(TerminatorOffsetTestParams, pad0),
};
inline constexpr StructLayout kTerminatorOffsetTestParamsLayout{
    .name = "TerminatorOffsetTestParams",
    .module = "tests.TerminatorOffset",
    .size = sizeof(TerminatorOffsetTestParams),
    .fields = kTerminatorOffsetTestParamsFields,
};

inline constexpr std::array kHashGridTestParamsFields = {
    VCPT_FIELD(HashGridTestParams, points),
    VCPT_FIELD(HashGridTestParams, normals),
    VCPT_FIELD(HashGridTestParams, keys),
    VCPT_FIELD(HashGridTestParams, fingerprints),
    VCPT_FIELD(HashGridTestParams, slots),
    VCPT_FIELD(HashGridTestParams, count),
    VCPT_FIELD(HashGridTestParams, capacityMask),
    VCPT_FIELD(HashGridTestParams, insert),
    VCPT_FIELD(HashGridTestParams, cellsPerDistance),
};
inline constexpr StructLayout kHashGridTestParamsLayout{
    .name = "HashGridTestParams",
    .module = "tests.HashGrid",
    .size = sizeof(HashGridTestParams),
    .fields = kHashGridTestParamsFields,
};

inline constexpr std::array kTextureFootprintTestParamsFields = {
    VCPT_FIELD(TextureFootprintTestParams, inputs),
    VCPT_FIELD(TextureFootprintTestParams, outputs),
    VCPT_FIELD(TextureFootprintTestParams, count),
    VCPT_FIELD(TextureFootprintTestParams, pad0),
};
inline constexpr StructLayout kTextureFootprintTestParamsLayout{
    .name = "TextureFootprintTestParams",
    .module = "tests.TextureFootprint",
    .size = sizeof(TextureFootprintTestParams),
    .fields = kTextureFootprintTestParamsFields,
};

inline constexpr std::array kImageFromBufferParamsFields = {
    VCPT_FIELD(ImageFromBufferParams, values),
    VCPT_FIELD(ImageFromBufferParams, size),
    VCPT_FIELD(ImageFromBufferParams, image),
    VCPT_FIELD(ImageFromBufferParams, pad0),
};
inline constexpr StructLayout kImageFromBufferParamsLayout{
    .name = "ImageFromBufferParams",
    .module = "tests.ImageFromBuffer",
    .size = sizeof(ImageFromBufferParams),
    .fields = kImageFromBufferParamsFields,
};

inline constexpr std::array kToneMappingTestParamsFields = {
    VCPT_FIELD(ToneMappingTestParams, inputs),        VCPT_FIELD(ToneMappingTestParams, outputs),
    VCPT_FIELD(ToneMappingTestParams, count),         VCPT_FIELD(ToneMappingTestParams, function),
    VCPT_FIELD(ToneMappingTestParams, peakLuminance), VCPT_FIELD(ToneMappingTestParams, pad0),
};
inline constexpr StructLayout kToneMappingTestParamsLayout{
    .name = "ToneMappingTestParams",
    .module = "tests.ToneMapping",
    .size = sizeof(ToneMappingTestParams),
    .fields = kToneMappingTestParamsFields,
};

inline constexpr std::array kWriteImageParamsFields = {
    VCPT_FIELD(WriteImageParams, image),
    VCPT_FIELD(WriteImageParams, size),
    VCPT_FIELD(WriteImageParams, color),
};
inline constexpr StructLayout kWriteImageParamsLayout{
    .name = "WriteImageParams",
    .module = "tests.WriteImage",
    .size = sizeof(WriteImageParams),
    .fields = kWriteImageParamsFields,
};

inline constexpr std::array kLayoutProbeParamsFields = {
    VCPT_FIELD(LayoutProbeParams, first),        VCPT_FIELD(LayoutProbeParams, vector3),
    VCPT_FIELD(LayoutProbeParams, afterVector3), VCPT_FIELD(LayoutProbeParams, pad0),
    VCPT_FIELD(LayoutProbeParams, output),       VCPT_FIELD(LayoutProbeParams, transform),
    VCPT_FIELD(LayoutProbeParams, affine),       VCPT_FIELD(LayoutProbeParams, column),
    VCPT_FIELD(LayoutProbeParams, pair),         VCPT_FIELD(LayoutProbeParams, signedValue),
    VCPT_FIELD(LayoutProbeParams, pad1),
};
inline constexpr StructLayout kLayoutProbeParamsLayout{
    .name = "LayoutProbeParams",
    .module = "tests.LayoutProbe",
    .size = sizeof(LayoutProbeParams),
    .fields = kLayoutProbeParamsFields,
};

inline constexpr std::array kRayQueryTestHitFields = {
    VCPT_FIELD(RayQueryTestHit, committed),     VCPT_FIELD(RayQueryTestHit, instanceCustomIndex),
    VCPT_FIELD(RayQueryTestHit, geometryIndex), VCPT_FIELD(RayQueryTestHit, primitiveIndex),
    VCPT_FIELD(RayQueryTestHit, barycentrics),  VCPT_FIELD(RayQueryTestHit, distance),
    VCPT_FIELD(RayQueryTestHit, candidates),
};
inline constexpr StructLayout kRayQueryTestHitLayout{
    .name = "RayQueryTestHit",
    .module = "tests.RayQuery",
    .size = sizeof(RayQueryTestHit),
    .fields = kRayQueryTestHitFields,
};

inline constexpr std::array kRayQueryTestParamsFields = {
    VCPT_FIELD(RayQueryTestParams, tlas), VCPT_FIELD(RayQueryTestParams, rays),
    VCPT_FIELD(RayQueryTestParams, hits), VCPT_FIELD(RayQueryTestParams, rayCount),
    VCPT_FIELD(RayQueryTestParams, pad0),
};
inline constexpr StructLayout kRayQueryTestParamsLayout{
    .name = "RayQueryTestParams",
    .module = "tests.RayQuery",
    .size = sizeof(RayQueryTestParams),
    .fields = kRayQueryTestParamsFields,
};

inline constexpr std::array kReadTextureParamsFields = {
    VCPT_FIELD(ReadTextureParams, output),
    VCPT_FIELD(ReadTextureParams, texture),
    VCPT_FIELD(ReadTextureParams, mipLevel),
    VCPT_FIELD(ReadTextureParams, size),
};
inline constexpr StructLayout kReadTextureParamsLayout{
    .name = "ReadTextureParams",
    .module = "tests.ReadTexture",
    .size = sizeof(ReadTextureParams),
    .fields = kReadTextureParamsFields,
};

static_assert(sizeof(FiniteInjectParams) == 40);

inline constexpr std::array kFiniteInjectParamsFields = {
    VCPT_FIELD(FiniteInjectParams, image),    VCPT_FIELD(FiniteInjectParams, size),
    VCPT_FIELD(FiniteInjectParams, bad),      VCPT_FIELD(FiniteInjectParams, pad0),
    VCPT_FIELD(FiniteInjectParams, badValue),
};
inline constexpr StructLayout kFiniteInjectParamsLayout{
    .name = "FiniteInjectParams",
    .module = "tests.FiniteInject",
    .size = sizeof(FiniteInjectParams),
    .fields = kFiniteInjectParamsFields,
};

static_assert(sizeof(AccumulateImageParams) == 24);

inline constexpr std::array kAccumulateImageParamsFields = {
    VCPT_FIELD(AccumulateImageParams, mean),
    VCPT_FIELD(AccumulateImageParams, size),
    VCPT_FIELD(AccumulateImageParams, image),
    VCPT_FIELD(AccumulateImageParams, sampleIndex),
};
inline constexpr StructLayout kAccumulateImageParamsLayout{
    .name = "AccumulateImageParams",
    .module = "tests.AccumulateImage",
    .size = sizeof(AccumulateImageParams),
    .fields = kAccumulateImageParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
