#include "core/Reservoir.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace vcpt {

namespace {

constexpr float kBarycentricScale = 65535.0F;

uint32_t unorm16(float value) {
    return static_cast<uint32_t>(std::floor((std::clamp(value, 0.0F, 1.0F) * kBarycentricScale) + 0.5F));
}

// Slang's isfinite: false for NaN and both infinities.
bool positiveFinite(float value) {
    return value > 0.0F && std::isfinite(value);
}

} // namespace

uint32_t packBarycentrics(float2 barycentrics) {
    const uint32_t first = unorm16(barycentrics.x);
    const uint32_t second = std::min(unorm16(barycentrics.y), 0xFFFFU - first);
    return first | (second << 16U);
}

float2 unpackBarycentrics(uint32_t packed) {
    return {static_cast<float>(packed & 0xFFFFU) / kBarycentricScale,
            static_cast<float>(packed >> 16U) / kBarycentricScale};
}

float2 quantizeBarycentrics(float2 barycentrics) {
    return unpackBarycentrics(packBarycentrics(barycentrics));
}

float solidAngleToAreaPdf(float solidAnglePdf, const float3& origin, const float3& point, const float3& lightNormal) {
    const float3 toOrigin = origin - point;
    const float distanceSquared = dot(toOrigin, toOrigin);
    if (!(distanceSquared > 0.0F)) {
        return 0.0F;
    }
    const float cosine = std::abs(dot(lightNormal, toOrigin)) / std::sqrt(distanceSquared);
    const float areaPdf = solidAnglePdf * cosine / distanceSquared;
    return positiveFinite(areaPdf) ? areaPdf : 0.0F;
}

bool streamSample(Reservoir& reservoir, uint32_t emitter, float2 barycentrics, float targetPdf, float weight, float u) {
    if (!positiveFinite(weight)) {
        return false;
    }
    reservoir.weightSum += weight;
    if (!(u * reservoir.weightSum < weight)) {
        return false;
    }
    reservoir.emitter = emitter;
    reservoir.barycentrics = barycentrics;
    reservoir.targetPdf = targetPdf;
    reservoir.valid = true;
    return true;
}

bool streamCandidate(Reservoir& reservoir, uint32_t emitter, float2 barycentrics, float targetPdf, float weight,
                     float u) {
    reservoir.count += 1;
    return streamSample(reservoir, emitter, barycentrics, targetPdf, weight, u);
}

bool combineReservoir(Reservoir& reservoir, const Reservoir& other, float targetPdfHere, float u) {
    reservoir.count += other.count;
    if (!other.valid) {
        return false;
    }
    const float weight = targetPdfHere * other.contributionWeight * static_cast<float>(other.count);
    return streamSample(reservoir, other.emitter, other.barycentrics, targetPdfHere, weight, u);
}

void dropSample(Reservoir& reservoir) {
    reservoir.valid = false;
    reservoir.contributionWeight = 0.0F;
}

void finalizeReservoir(Reservoir& reservoir, float normalization) {
    const float denominator = normalization * reservoir.targetPdf;
    const float weight = reservoir.weightSum / denominator;
    if (!reservoir.valid || !(denominator > 0.0F) || !positiveFinite(weight)) {
        dropSample(reservoir);
        return;
    }
    reservoir.contributionWeight = weight;
}

uint4 packReservoir(const Reservoir& reservoir) {
    const uint32_t countAndAge =
        std::min(reservoir.count, kReservoirMaxCount) | (std::min(reservoir.age, kReservoirMaxCount) << 16U);
    if (!reservoir.valid) {
        return {0U, 0U, 0U, countAndAge};
    }
    return {(reservoir.emitter & kReservoirEmitterMask) | kReservoirValidBit, packBarycentrics(reservoir.barycentrics),
            std::bit_cast<uint32_t>(reservoir.contributionWeight), countAndAge};
}

Reservoir unpackReservoir(const uint4& packed) {
    Reservoir reservoir;
    reservoir.valid = (packed.x & kReservoirValidBit) != 0;
    reservoir.count = packed.w & 0xFFFFU;
    reservoir.age = packed.w >> 16U;
    if (reservoir.valid) {
        reservoir.emitter = packed.x & kReservoirEmitterMask;
        reservoir.barycentrics = unpackBarycentrics(packed.y);
        reservoir.contributionWeight = std::bit_cast<float>(packed.z);
    }
    return reservoir;
}

} // namespace vcpt
