#pragma once

// ReSTIR DI's reservoir on the host: a copy of shaders/core/Reservoir.slang, function for function, for tests and for
// host code that needs the same packing. The GPU tests check that the two agree; see the shader module for the
// weights' conventions and the sources.

#include "core/Math.h"

#include <cstdint>

namespace vcpt {

constexpr uint32_t kReservoirValidBit = 0x80000000U;
constexpr uint32_t kReservoirEmitterMask = 0x7FFFFFFFU;
constexpr uint32_t kReservoirMaxCount = 0xFFFFU; // M and age in their packed 16 bits

struct Reservoir {
    uint32_t emitter = 0;            // the selected sample's emitter; meaningful only when valid
    float2 barycentrics{0.0F, 0.0F}; // (b1, b2), as quantizeBarycentrics gives
    float targetPdf = 0.0F;          // p̂ of the selected sample at this reservoir's surface; 0 after unpacking
    float weightSum = 0.0F;          // w_sum; 0 after unpacking
    float contributionWeight = 0.0F; // W, after finalizeReservoir
    uint32_t count = 0;              // M, kept when the sample is dropped
    uint32_t age = 0;                // frames the sample has lived through temporal reuse
    bool valid = false;              // holds a sample
};

// Barycentrics (b1, b2) as two unorm16 codes, b1 in the low half, the codes summing to at most 65535.
uint32_t packBarycentrics(float2 barycentrics);
float2 unpackBarycentrics(uint32_t packed);
float2 quantizeBarycentrics(float2 barycentrics);

// p_A = p_ω |cos θ_y| / ‖x − y‖² (plan: ReSTIR sample measure); zero for a zero distance or a non-finite result.
float solidAngleToAreaPdf(float solidAnglePdf, const float3& origin, const float3& point, const float3& lightNormal);

// Weighted reservoir sampling's update, without counting M. Returns whether the sample was selected.
// Source: Bitterli et al., "Spatiotemporal Reservoir Resampling for Real-time Ray Tracing with Dynamic Direct
// Lighting", SIGGRAPH 2020, algorithm 2 (after Chao 1982).
bool streamSample(Reservoir& reservoir, uint32_t emitter, float2 barycentrics, float targetPdf, float weight, float u);

// A fresh candidate: M plus one, then streamSample. Source: Bitterli et al. 2020, algorithm 3.
bool streamCandidate(Reservoir& reservoir, uint32_t emitter, float2 barycentrics, float targetPdf, float weight,
                     float u);

// Another finalized reservoir streamed in with weight p̂_here(y) · W · M, its M added. Source: Bitterli et al. 2020,
// algorithm 4.
bool combineReservoir(Reservoir& reservoir, const Reservoir& other, float targetPdfHere, float u);

// Drops the sample, keeping M (visibility reuse of an occluded sample).
void dropSample(Reservoir& reservoir);

// W = w_sum / (normalization · p̂(y)), or the sample dropped when that isn't finite and positive. Source: Bitterli et
// al. 2020, equation 6.
void finalizeReservoir(Reservoir& reservoir, float normalization);

// The 16-byte form (decision 0030): emitter with the valid bit 31, barycentrics, W's bits, M and age (16 bits each).
uint4 packReservoir(const Reservoir& reservoir);
Reservoir unpackReservoir(const uint4& packed);

} // namespace vcpt
