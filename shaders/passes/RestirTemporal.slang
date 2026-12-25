// ReSTIR DI's temporal reuse (plan: Real-time frame pipeline, pass 7, "Temporal reuse"; the design notes,
// "Temporal reuse"): each pixel's reservoir from pass 7a combined with last frame's reservoir at the pixel the shared
// reprojection matched (invariant 7: no test of its own here), written for spatial reuse (7c) when it's on, else as the
// frame's reservoirs. Last frame's reservoir comes with its emitter remapped to this frame's indices (decision 0033)
// and its M capped at historyLimit times the candidates' M. A light group's change needs nothing here (decision 0039):
// the history's target at last frame's surface uses last frame's multipliers, so the MIS weights stay exact, and a
// sample of a light switched off just contributes nothing.
//
// The two reservoirs come from different surfaces, so each candidate streams with its MIS weight inside its resampling
// weight (decision 0035): the generalized balance heuristic over the two sources,
//     m_s(y) = M_s p̂_s(y) / (M_c p̂_c(y) + M_h p̂_h(y)),
// streamed as m_s(y_s) · p̂(y_s) · W_s and finalized with normalization 1, where p̂_c is the target at this surface and
// p̂_h at last frame's surface, with last frame's emitter pose and light group. For every y the two weights sum to 1,
// so the combination is unbiased as long as p̂_s is zero wherever source s can't produce a sample. The history drops
// occluded samples (visibility reuse), so with VCPT_BIAS_CORRECTION_RAY_TRACED p̂_h includes visibility at last frame's
// surface, traced toward both samples against last frame's TLAS (applyBeforeVisibility).
// VCPT_BIAS_CORRECTION_UNSHADOWED leaves visibility out (darkening where it changed between the two surfaces),
// VCPT_BIAS_CORRECTION_NONE combines with 1/M weights (Bitterli et al. 2020's biased form, algorithm 4). Both
// surfaces' targets are in this frame's area measure: last frame's emitter area may differ (a deforming or scaling
// emitter), so the history's W and its target at last frame's surface convert by the ratio of the two triangles' areas.
// Weighing inside the resampling weights, rather than normalizing the selected sample afterwards (Bitterli et al.
// 2020's algorithm 6, step 6's first form), keeps a sample its own source covers poorly from being selected for its
// weight alone: with the camera moving, one frame's error in lit Sponza fell 5.3 times in the courtyard (decision 0035).
// Source: Bitterli, Wyman, Pharr, Shirley, Lefohn and Jarosz, "Spatiotemporal Reservoir Resampling for Real-time Ray
// Tracing with Dynamic Direct Lighting", SIGGRAPH 2020, §3.2 (temporal reuse, algorithm 5), §4.3 (targets with
// visibility where visibility reuse is used) and §5 (the previous M clamped to 20 times the current one); Bitterli,
// "Correlations and Reuse for Fast and Accurate Physically Based Light Transport", PhD dissertation, Dartmouth College,
// 2022, §9.1.2 (equation 9.8: MIS weights inside the selection weights) with the generalized balance heuristic over
// confidence-weighted targets (§8.5); NVIDIA RTXDI's RTXDI_DITemporalResampling (the M cap, the light index
// translation, and its "ray traced" bias correction with last frame's light data; read for structure only, decision
// 0030).

import core.Constants;
import core.Lights;
import core.Packing;
import core.Replacement;
import core.Reprojection;
import core.Reservoir;
import core.Scene;
import core.Trace;
import passes.RestirCommon;

// VCPT_REMOVED_INDEX: macros don't travel through an import (RestirParams comes with passes.RestirCommon).
#include "shared/Scene.h"

// The reservoir decisions' hashes, apart from the candidates' (0 to 31).
static const uint kCandidatesDecision = 64;
static const uint kHistoryDecision = 65;

// A sample's target at this surface and at last frame's, both in this frame's area measure.
struct SampleTargets {
    float here;
    float before;
    float3 beforePoint;  // the sample's point in last frame's pose
    float3 beforeNormal; // its emitter's normal there, on the side facing last frame's surface
};

SampleTargets sampleTargets(RestirParams* params, RestirSurface surface, RestirSurface before, uint emitter,
                            float2 barycentrics) {
    SampleTargets targets;
    targets.here = 0.0;
    targets.before = 0.0;
    targets.beforePoint = float3(0.0);
    targets.beforeNormal = float3(0.0, 0.0, 1.0);
    const EmitterTriangle now = restirEmitter(params, emitter);
    const LightContribution here = evaluateLightSample(surface, now, barycentrics, false);
    targets.here = here.valid ? here.targetPdf : 0.0;
    if (before.reflects) {
        const EmitterTriangle then = previousEmitter(params, emitter);
        const LightContribution there = evaluateLightSample(before, then, barycentrics, false);
        if (there.valid) {
            targets.before = there.targetPdf / max(areaRatio(now, then), 1e-30);
            targets.beforePoint = there.point;
            targets.beforeNormal = there.lightNormal;
        }
    }
    return targets;
}

// With VCPT_BIAS_CORRECTION_RAY_TRACED, a sample's target at last frame's surface times its visibility there, traced
// against last frame's TLAS (previousSceneTables) for both samples, with one seed, so their two MIS weights are one
// pair of functions of the sample and sum to 1 for every sample (decision 0039). The history's own sample was visible
// there when last frame's shading kept it, but only in last frame's geometry: skinned BLASes are refit in place, so
// last frame's TLAS sees this frame's skinned shapes, and later stochastic opacity hashes per frame. Assuming it
// visible (one ray less, the first design) left the weights summing past 1 wherever the two disagreed, and the excess
// fed back through the history: moving_lights, whose emitters include a skinned bar, grew 69% too bright in 48
// frames. Tested this way, a disagreement can only darken, a little. A sample with no target here contributes nothing
// whatever its weight, so it needs no ray.
void applyBeforeVisibility(RestirParams* params, RestirSurface before, inout SampleTargets targets, uint seed) {
    if (params.biasCorrection == kBiasCorrectionRayTraced && targets.here > 0.0 && targets.before > 0.0 &&
        !lightVisible(previousSceneTables(params), before, targets.beforePoint, targets.beforeNormal, seed)) {
        targets.before = 0.0;
    }
}

// One thread's temporal reuse. False, with nothing written, where a surface's layers need the layered pipeline
// (RestirSurface::needsLayers).
bool temporalThread(RestirParams* params, uint2 thread) {
    uint2 pixel;
    if (!restirThreadPixel(params, thread, pixel)) {
        return true;
    }
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const Reservoir candidates = unpackReservoir(params.candidates[pixelIndex]);
    const Reprojection reprojection = unpackReprojection(params.reprojection[pixelIndex]);
    // A pixel without a reflecting surface has no candidates (M = 0); one without history keeps its own.
    uint2 previousPixel;
    if (params.temporalReuse == 0 || !reprojection.valid || candidates.count == 0 ||
        !historyPixel(params, pixel, reprojection, previousPixel)) {
        params.temporalReservoirs[pixelIndex] = packReservoir(candidates);
        return true;
    }
    const RestirSurface surface =
        loadReuseSurface(params, params.surfaces, pixelIndex, pixelView(params, pixelIndex).eye);
    if (surface.needsLayers()) {
        return false;
    }
    const uint previousIndex = previousPixel.y * params.size.x + previousPixel.x;
    // With RestirParams::nearMirrorTemporalReuse off, near-mirrors keep this frame's candidates, as spatial reuse leaves
    // them out (decision 0035): the primary ray's jitter moves the surface point within the pixel each frame, and on a
    // normal-mapped near-mirror that moves the reflection, so last frame's sample is often worth nothing here. Off, the
    // brightest leaf highlights in lit Sponza flicker less, but the rest of the leaves lose the history they need (the
    // plant view's black lit pixels 1.9% to 5.9%), so it's on by default (decision 0049). Either surface being a
    // near-mirror counts; it depends on materials alone, so it biases nothing.
    const float previousAlpha = unpackTwoHalves(params.previousSurfaces[kReuseSurfaceWords * previousIndex + 2].y).x;
    if (params.nearMirrorTemporalReuse == 0 &&
        (surface.bsdf.alpha < kNearMirrorAlpha || previousAlpha < kNearMirrorAlpha)) {
        params.temporalReservoirs[pixelIndex] = packReservoir(candidates);
        return true;
    }
    Reservoir history = translateHistory(params, unpackReservoir(params.previousReservoirs[previousIndex]));
    history.count = min(history.count, historyLimitAt(params, surface.position) * candidates.count);
    // Where the surface now spreads over more pixels than last frame, one pixel's history is copied over several: the
    // shared reprojection's footprint quality shortens it (unbiased: it depends on geometry, never on the sample).
    history.count = uint(historyLengthWithQuality(float(history.count), reprojection.quality) + 0.5);
    if (history.valid) {
        history.contributionWeight *=
            areaRatio(restirEmitter(params, history.emitter), previousEmitter(params, history.emitter));
    }

    const uint pixelSeed = restirPixelSeed(params, pixel);
    const float candidatesDecision = candidateDecision(pixelSeed, params.frameIndex, kCandidatesDecision);
    const float historyDecision = candidateDecision(pixelSeed, params.frameIndex, kHistoryDecision);
    Reservoir combined = emptyReservoir();
    bool fromHistory = false;
    if (params.biasCorrection == kBiasCorrectionNone) {
        float candidatesTarget = 0.0;
        if (candidates.valid) {
            candidatesTarget =
                evaluateLightSample(surface, restirEmitter(params, candidates.emitter), candidates.barycentrics, false)
                    .targetPdf;
        }
        float historyTarget = 0.0;
        if (history.valid) {
            const LightContribution contribution =
                evaluateLightSample(surface, restirEmitter(params, history.emitter), history.barycentrics, false);
            historyTarget = contribution.valid ? contribution.targetPdf : 0.0;
        }
        combineReservoir(combined, candidates, candidatesTarget, candidatesDecision);
        fromHistory = combineReservoir(combined, history, historyTarget, historyDecision);
        finalizeReservoir(combined, float(combined.count));
    } else {
        // Last frame's surface: last frame's reuse surface at the matched pixel, seen from last frame's camera, as
        // last frame resampled there.
        const RestirSurface before = loadReuseSurface(params, params.previousSurfaces, previousIndex,
                                                      previousEye(params, pixelView(params, pixelIndex)));
        if (before.needsLayers()) {
            return false;
        }
        const float candidatesCount = float(candidates.count);
        const float historyCount = float(history.count);
        const uint visibilitySeed = restirRaySeed(pixelSeed, params.frameIndex, kTemporalVisibilitySegment);
        if (candidates.valid) {
            SampleTargets targets =
                sampleTargets(params, surface, before, candidates.emitter, candidates.barycentrics);
            applyBeforeVisibility(params, before, targets, visibilitySeed);
            const float weight = balanceWeight(candidatesCount * targets.here, historyCount * targets.before);
            streamSample(combined, candidates.emitter, candidates.barycentrics, targets.here,
                         weight * targets.here * candidates.contributionWeight, candidatesDecision);
        }
        if (history.valid) {
            SampleTargets targets = sampleTargets(params, surface, before, history.emitter, history.barycentrics);
            applyBeforeVisibility(params, before, targets, visibilitySeed);
            const float weight = balanceWeight(historyCount * targets.before, candidatesCount * targets.here);
            fromHistory = streamSample(combined, history.emitter, history.barycentrics, targets.here,
                                       weight * targets.here * history.contributionWeight, historyDecision);
        }
        combined.count = candidates.count + history.count;
        finalizeReservoir(combined, 1.0);
    }
    // Spatial reuse's unbiased mode weighs each neighbor by its target times its visibility, at its own surface, and so
    // needs every sample it reuses visible where it was resampled: the candidates' sample was traced from this surface,
    // but last frame's sample only from last frame's point (passes.RestirSpatial).
    if (params.visibilityReuse != 0 && params.spatialReuse != 0 &&
        params.spatialBiasCorrection == kBiasCorrectionRayTraced && fromHistory && combined.valid &&
        !lightVisible(sceneTables(params), surface, restirEmitter(params, combined.emitter), combined.barycentrics,
                      restirRaySeed(pixelSeed, params.frameIndex, kShadowSegment))) {
        dropSample(combined);
    }
    combined.age = fromHistory ? history.age + 1 : 0;
    params.temporalReservoirs[pixelIndex] = packReservoir(combined);
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 thread = threadId.xy;
    if (!temporalThread(params, thread)) {
        listContinuation(params, kContinuationTemporal, thread);
    }
}

// The threads that met a material with layers, whole, in the pipeline with their code (decision 0250). A fixed dispatch,
// as passes.Indirect's continuePaths.
[shader("compute")]
[numthreads(64, 1, 1)]
void listed(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint count = params.continuationCounts[kContinuationTemporal];
    for (uint i = threadId.x; i < count; i += params.continuationStride) {
        temporalThread(params, listedThread(params, i));
    }
}
