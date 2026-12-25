// ReSTIR GI's boiling filter (RealtimeSettings::restirGiBoilingFilter; a bias, off by default: decision 0073), between
// temporal reuse (passes.RestirGiTemporal) and spatial reuse: a temporal reservoir whose luminance times W exceeds its
// 16 x 16 group's mean over the nonzero ones by (10 / strength - 9) times is emptied (M kept), so one rare bright
// sample doesn't spread through reuse over everything that sees its point. The mean is a fixed-order reduction in
// groupshared memory, so identical runs stay identical.
// Under lit Sponza's roof, where nearly all the indirect light arrives as rare bright samples, it removes the light
// itself (strength 0.2: the raw indirect light −48% to −63%); it stays a switch for scenes where boiling is the
// exception.
// Sources: NVIDIA RTXDI's RTXDI_BoilingFilterInternal and RTXDI_GIBoilingFilter (the threshold's form, the group mean
// over nonzero weights, luminance times W as the weight; read for structure only, decision 0030).

import bsdf.StandardBsdf;
import passes.RestirCommon;

// The group's side: RealtimeFrame.cpp's kGiBoilingGroupSize (RTXDI suggests 16).
static const uint kGroupSide = 16;
static const uint kGroupThreads = kGroupSide * kGroupSide;
groupshared float gWeights[kGroupThreads];
groupshared uint gCounts[kGroupThreads];

[shader("compute")]
[numthreads(kGroupSide, kGroupSide, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex, uniform RestirParams* params) {
    uint2 pixel;
    const bool traced = indirectThreadPixel(params, threadId.xy, pixel);
    const uint index = traced ? giTracedIndex(params, params.indirectResolution == kIndirectFull ? pixel : threadId.xy)
                              : 0u;
    GiReservoir reservoir = emptyGiReservoir();
    if (traced) {
        reservoir = loadGiReservoir(params.giTemporalReservoirs, index);
    }
    // Every thread of the group takes part in the reduction, with 0 where it holds no sample.
    const float weight = reservoir.valid ? luminance(reservoir.radiance) * reservoir.contributionWeight : 0.0;
    gWeights[groupIndex] = weight;
    gCounts[groupIndex] = weight > 0.0 ? 1u : 0u;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = kGroupThreads / 2; stride > 0; stride /= 2) {
        if (groupIndex < stride) {
            gWeights[groupIndex] += gWeights[groupIndex + stride];
            gCounts[groupIndex] += gCounts[groupIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    const float mean = gCounts[0] > 0 ? gWeights[0] / float(gCounts[0]) : 0.0;
    const float multiplier = 10.0 / clamp(params.giBoilingFilter, 1e-6, 1.0) - 9.0;
    if (traced && weight > mean * multiplier) {
        reservoir.valid = false;
        reservoir.contributionWeight = 0.0;
        storeGiReservoir(params.giTemporalReservoirs, index, reservoir);
    }
}
