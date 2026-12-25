// ReSTIR GI's temporal reuse (the design notes, "Passes"): each traced pixel's fresh GI sample (8c)
// combined with last frame's GI reservoir at the pixel the shared reprojection matched (invariant 7), as ReSTIR DI's
// temporal reuse (passes.RestirTemporal) combines its candidates with last frame's reservoir, and written to the
// frame's temporal GI reservoirs, which spatial reuse (passes.RestirGiSpatial) reads, or with spatial reuse off the
// frame's GI reservoirs, which the shading reads and the next frame reuses.
//
// - Samples are in area measure on the sample point x_s (passes.RestirCommon's GiReservoir), so the two sources'
//   densities and targets are over the same points and need no Jacobian.
// - A sample moves to another receiver (from last frame's surface to this one, or the other way) only if x_s is rough
//   (decision 0070): reuse reconnects the receiver to x_s with the light x_s sent toward its own receiver, which holds
//   for a surface that scatters evenly. The rule depends on x_s alone and holds both ways, so a glossy sample's shift
//   fails symmetrically: its target is 0 at the other surface, the MIS weights still sum to 1, and it lives one frame.
//   The same holds for a shift whose reconnection Jacobian is outside [1 / giJacobianLimit, giJacobianLimit].
// - The generalized balance heuristic inside the resampling weights, m_s(y) = M_s p̂_s(y) / (M_c p̂_c(y) + M_h p̂_h(y)),
//   finalized with normalization 1 (decision 0035's form). With ray-traced bias correction p̂_h includes the sample's
//   visibility from last frame's surface, traced against last frame's TLAS for both samples with one seed (as 7b).
// - The history's M is capped at giHistoryLimit times the fresh sample's (decision 0040's light change caps included;
//   and once the fresh sample's for giLightChangeFrames frames after a group change reaching this surface, while the
//   history's samples carry their points' old light and the cache they read refills: decision 0077; and
//   giOccluderHistory times it within an occluder record, decision 0097),
//   and a sample taken from the history is traced from this surface, dropped (M kept) if occluded, so the shading needs
//   no ray (visibility reuse).
// - At half resolution each block's reservoir is received by its traced pixel, which moves within the block from frame
//   to frame (decision 0047): the history is the reservoir of the block last frame's traced pixel was in, received
//   there (passes.RestirCommon's giHalfResolutionHistory, after RTXDI's checkerboard ReSTIR GI). Off
//   (giHalfResolutionReuse 0), or with temporal reuse off, the fresh sample passes through.
// Sources: Ouyang, Liu, Kettunen, Pharr and Pantaleoni, "ReSTIR GI: Path Resampling for Real-Time Path Tracing", HPG
// 2021, §4.2 to 4.3 (temporal resampling of GI samples, the M cap, bias from reuse); Bitterli 2022, §9.1.2 (MIS weights
// inside the selection weights, the generalized balance heuristic); NVIDIA RTXDI's RTXDI_GITemporalResampling (read for
// structure only, decision 0030).

import core.Replacement;
import core.Reprojection;
import core.Scene;
import core.Trace;
import passes.RestirCommon;

// Macros don't travel through an import.
#include "shared/Scene.h"

// The reservoir decisions' hashes, apart from ReSTIR DI's (0 to 88) and GI spatial reuse's (98 on).
static const uint kGiFreshDecision = 96;
static const uint kGiHistoryDecision = 97;
static const uint kGiTemporalVisibilitySegment = 24; // the visibility ray from last frame's surface
static const uint kGiShadowSegment = 25;             // a history sample's ray from this surface

// A sample's target at last frame's surface, times its visibility there with ray-traced bias correction; `here` is
// this frame's surface's point and `hereAlpha` its α, the receiver a fresh sample would move from.
float beforeGiTarget(RestirParams* params, RestirSurface before, GiReservoir sample, bool own, float3 here,
                     float hereAlpha, uint seed) {
    float target = 0.0;
    if (own) {
        const GiContribution contribution = evaluateGiSample(before, sample, false);
        target = contribution.valid ? contribution.targetPdf : 0.0;
    } else {
        target = movedGiTarget(params, before, sample, here, hereAlpha);
    }
    if (target > 0.0 && params.biasCorrection == kBiasCorrectionRayTraced &&
        !lightVisible(previousSceneTables(params), before, sample.position, giFacingNormal(sample, before.position),
                      seed)) {
        target = 0.0;
    }
    return target;
}

// One thread's temporal reuse. False, with nothing written, where a surface's layers need the layered pipeline
// (RestirSurface::needsLayers).
bool giTemporalThread(RestirParams* params, uint2 thread) {
    uint2 pixel;
    if (!indirectThreadPixel(params, thread, pixel)) {
        return true;
    }
    const uint2 target = params.indirectResolution == kIndirectFull ? pixel : thread;
    const uint index = giTracedIndex(params, target);
    GiReservoir fresh = loadGiReservoir(params.giSamples, index);
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const Reprojection reprojection = unpackReprojection(params.reprojection[pixelIndex]);
    const bool full = params.indirectResolution == kIndirectFull;
    uint2 previousPixel = uint2(0);
    uint2 previousBlock = uint2(0);
    if (params.giTemporalReuse == 0 || (!full && params.giHalfResolutionReuse == 0) || !reprojection.valid ||
        fresh.count == 0 ||
        (full ? !historyPixel(params, pixel, reprojection, previousPixel)
              : !giHalfResolutionHistory(params, pixel, reprojection, previousBlock, previousPixel))) {
        storeGiReservoir(params.giTemporalReservoirs, index, fresh);
        return true;
    }
    const RestirSurface surface =
        loadReuseSurface(params, params.surfaces, pixelIndex, pixelView(params, pixelIndex).eye);
    const uint previousIndex = previousPixel.y * params.size.x + previousPixel.x;
    const RestirSurface before = loadReuseSurface(params, params.previousSurfaces, previousIndex,
                                                  previousEye(params, pixelView(params, pixelIndex)));
    if (surface.needsLayers() || before.needsLayers()) {
        return false;
    }
    GiReservoir history =
        loadGiReservoir(params.previousGiReservoirs, full ? previousIndex : giTracedIndex(params, previousBlock));
    uint limit = historyLimitAt(params, surface.position, params.giHistoryLimit);
    if (params.giLightChangeFrames > 0 &&
        (lightChangesAt(params, surface.position, params.giLightChangeFrames - 1) & VCPT_LIGHT_CHANGE_GROUP) != 0) {
        limit = min(limit, 1u);
    }
    if (occluderAt(params, surface.position)) {
        limit = min(limit, params.giOccluderHistory);
    }
    history.count = min(history.count, limit * fresh.count);
    // The shared reprojection's footprint quality, as ReSTIR DI's temporal reuse.
    history.count = uint(historyLengthWithQuality(float(history.count), reprojection.quality) + 0.5);

    const uint pixelSeed = restirPixelSeed(params, pixel);
    const uint visibilitySeed = restirRaySeed(pixelSeed, params.frameIndex, kGiTemporalVisibilitySegment);
    const float freshCount = float(fresh.count);
    const float historyCount = float(history.count);
    GiReservoir combined = emptyGiReservoir();
    float weightSum = 0.0;
    float selectedTarget = 0.0;
    bool fromHistory = false;
    if (fresh.valid) {
        const GiContribution here = evaluateGiSample(surface, fresh, false);
        const float targetHere = here.valid ? here.targetPdf : 0.0;
        const float targetBefore =
            targetHere > 0.0 ? beforeGiTarget(params, before, fresh, false, surface.position, surface.bsdf.narrowAlpha(), visibilitySeed) : 0.0;
        const float weight = balanceWeight(freshCount * targetHere, historyCount * targetBefore);
        streamGiSample(combined, weightSum, selectedTarget, fresh, targetHere,
                       weight * targetHere * fresh.contributionWeight,
                       candidateDecision(pixelSeed, params.frameIndex, kGiFreshDecision));
    }
    if (history.valid) {
        const float targetHere = movedGiTarget(params, surface, history, before.position, before.bsdf.narrowAlpha());
        const float targetBefore =
            targetHere > 0.0 ? beforeGiTarget(params, before, history, true, surface.position, surface.bsdf.narrowAlpha(), visibilitySeed) : 0.0;
        const float weight = balanceWeight(historyCount * targetBefore, freshCount * targetHere);
        fromHistory = streamGiSample(combined, weightSum, selectedTarget, history, targetHere,
                                     weight * targetHere * history.contributionWeight,
                                     candidateDecision(pixelSeed, params.frameIndex, kGiHistoryDecision));
    }
    combined.count = fresh.count + history.count;
    finalizeGiReservoir(combined, weightSum, selectedTarget);
    // The fresh sample is visible from here by construction (the closest hit of this surface's ray); a history sample
    // only from last frame's surface: traced, and dropped if occluded.
    if (fromHistory && combined.valid &&
        !lightVisible(sceneTables(params), surface, combined.position, giFacingNormal(combined, surface.position),
                      restirRaySeed(pixelSeed, params.frameIndex, kGiShadowSegment))) {
        combined.valid = false;
        combined.contributionWeight = 0.0;
    }
    combined.age = fromHistory ? history.age + 1 : 0;
    storeGiReservoir(params.giTemporalReservoirs, index, combined);
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 thread = threadId.xy;
    if (!giTemporalThread(params, thread)) {
        listContinuation(params, kContinuationGiTemporal, thread);
    }
}

// The threads that met a material with layers, whole, in the pipeline with their code (decision 0250). A fixed dispatch,
// as passes.Indirect's continuePaths.
[shader("compute")]
[numthreads(64, 1, 1)]
void listed(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint count = params.continuationCounts[kContinuationGiTemporal];
    for (uint i = threadId.x; i < count; i += params.continuationStride) {
        giTemporalThread(params, listedThread(params, i));
    }
}
