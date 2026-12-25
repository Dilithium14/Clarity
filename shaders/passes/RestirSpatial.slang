// ReSTIR DI's spatial reuse (plan: Real-time frame pipeline, pass 7, "Spatial reuse" and "Bias correction";
// the design notes, "Spatial reuse"): each pixel's reservoir after temporal reuse (7b), the canonical one,
// combined with up to `spatialNeighbors` neighbors' reservoirs from the same pass, by pairwise MIS. Its output is the
// frame's reservoirs: 7d shades them, drops the samples it finds occluded, and next frame's temporal reuse reads them
// (Bitterli et al. 2020, algorithm 5: spatial reuse's output is the history).
//
// Neighbors: random points in a disk around the pixel, its radius starting at `spatialRadius` and halved, down to 3
// pixels, after each neighbor rejected (ReSTIR GI's search; Bitterli et al. 2020 sample 30 pixels around and take 3 in
// their unbiased mode). A neighbor is rejected outside the image, without a reservoir's candidates (a miss or a back
// face), or off the pixel's plane by the shared validity function's tests (core.Reprojection's samePlane). Unlike the
// temporal test, no identity test: coplanar surfaces of different instances share light as well. The choice depends on
// geometry and hashes only, never on the samples, so it biases nothing: the MIS weights below are what keeps the
// combination unbiased, and the similarity test only keeps neighbors whose samples are likely to help.
//
// Pairwise MIS (Bitterli's dissertation, eq. 9.10 with the confidence weights after it; algorithm 8): each of the k
// neighbors is weighed only against the canonical technique c, by the balance heuristic over the pair with confidence
// M_i for the neighbor and M_c / k for the canonical one (it takes part in k pairs):
//     m_i(y_i) = M_i p_i(y_i) / (M_i p_i(y_i) + M_c/k p_c(y_i)),
//     m_c(y_c) = 1 + Σ_i (1 − M_i p_i(y_c) / (M_i p_i(y_c) + M_c/k p_c(y_c))),
// streamed with weights m · p̂_c(y) · W (identity shift in area measure: no Jacobian), and finalized with
// normalization 1 + k: for any y the k + 1 weights sum to 1 + k. p_i is the target at neighbor i's own surface, p_c the
// pixel's own, all four recomputed here with evaluateLightSample(..., exact = false) (RTXDI's PairwiseStreaming warns
// that stored target values bias it). The combination is unbiased when each p_i is zero wherever neighbor i can't
// produce a sample: with visibility reuse that means p_i includes visibility at neighbor i, so
// VCPT_BIAS_CORRECTION_RAY_TRACED traces one ray from each neighbor's surface toward the canonical sample (the
// neighbor's own sample is visible there: 7a traced its candidates' sample, and 7b, in this mode, last frame's), and
// VCPT_BIAS_CORRECTION_UNSHADOWED skips it, darkening where the two surfaces' visibility differs. The same mode also
// puts visibility from this pixel into the target p̂_c of each neighbor's sample (one more ray per neighbor): a
// neighbor's sample that this pixel doesn't see then can't displace the canonical one, which with the unshadowed
// target it did, for nothing (lit Sponza, still: one frame's error 1.8 to 2 times lower, decision 0035). p̂_c may
// include visibility since the pixel's own contribution is zero wherever it doesn't see the light; the canonical
// samples are visible here already (traced by 7a and 7b), so its own target is unchanged.
// VCPT_BIAS_CORRECTION_NONE combines with 1/M weights (Bitterli et al. 2020, algorithm 4).
//
// Adaptive neighbor counts (step 10): a pixel whose temporal reuse kept at least `spatialLongHistory` frames of
// history (its M at least that plus one times its candidates') tries `spatialNeighborsLongHistory` neighbors instead,
// or `spatialNeighborsSettled` if the shared reprojection also found it on the same pixel last frame; 0 keeps its own
// reservoir. In a still view neighbors on long-history pixels raised one frame's error 3.4 times over temporal reuse
// alone in lit Sponza's courtyard, while moving they lowered it (step 10's measurements). The count depends on the
// pixel's own M and its reprojection, never on its sample, so it biases nothing.
// Sources: NVIDIA RTXDI's spatial resampling (its disocclusion boost: more neighbors below a target history length);
// the plan's Disocclusion section (history length is the signal).
// Source: Bitterli, "Correlations and Reuse for Fast and Accurate Physically Based Light Transport", PhD dissertation,
// Dartmouth College, 2022, §9.1.2 to 9.1.3 (equations 9.8 to 9.10, algorithm 8); Bitterli, Wyman, Pharr, Shirley,
// Lefohn and Jarosz, "Spatiotemporal Reservoir Resampling for Real-time Ray Tracing with Dynamic Direct Lighting",
// SIGGRAPH 2020, §3.3 and §6 ("Neighbor selection"); Ouyang, Liu, Kettunen, Pharr and Pantaleoni, "ReSTIR GI: Path
// Resampling for Real-Time Path Tracing", HPG 2021, §5 (the search radius halved after a rejected neighbor, down to 3
// pixels); NVIDIA RTXDI's PairwiseStreaming.hlsli (structure only, decision 0030).

import core.Constants;
import core.Lights;
import core.Packing;
import core.Replacement;
import core.Reprojection;
import core.Reservoir;
import core.Scene;
import core.Trace;
import passes.RestirCommon;

// The most neighbors a pixel tries (renderer::kMaxSpatialNeighbors).
static const uint kMaxSpatialNeighbors = 8;
// The search disk's smallest radius, in pixels (ReSTIR GI's).
static const float kMinSpatialRadius = 3.0;
// A near-mirror (passes.RestirCommon's kNearMirrorAlpha) takes no part in spatial reuse, as the pixel or as a neighbor:
// its reservoir's samples follow the BSDF candidate's near-delta density, not its target, so pairwise MIS, which takes
// targets for densities, trades rare, large weights between it and its neighbors (unbiased, but heavy-tailed: in
// mirror_corridor's dark mirror blocks the 16-run test failed by 14 standard errors that 2048 runs showed to be noise),
// while a lobe that narrow gains nothing from its neighbors' light (decision 0035).
// The reservoir decisions' hashes, apart from the candidates' (0 to 31) and temporal reuse's (64 and 65): the canonical
// reservoir's, then neighbor i's at 81 + i.
static const uint kCanonicalDecision = 80;
// The Sobol groups of the neighbors' disk points, apart from the candidates' (0 and 1): 2 + i.
static const uint kNeighborGroup = 2;

// Pairwise MIS's balance heuristic over a neighbor and the canonical technique: the neighbor's share, given each
// side's confidence times target. Zero where neither can produce the sample.
float pairwiseShare(float neighbor, float canonical) {
    const float total = neighbor + canonical;
    return total > 0.0 ? neighbor / total : 0.0;
}

// One thread's spatial reuse. False, with nothing written, where a surface's layers need the layered pipeline
// (RestirSurface::needsLayers).
bool spatialThread(RestirParams* params, uint2 thread) {
    uint2 center;
    if (!restirThreadPixel(params, thread, center)) {
        return true;
    }
    const uint pixelIndex = center.y * params.size.x + center.x;
    const Reservoir canonical = unpackReservoir(params.temporalReservoirs[pixelIndex]);
    // The pixel's eye: the camera, or through mirrors its virtual eye, whose distance is the path's (core.Replacement).
    const float3 eye = pixelView(params, pixelIndex).eye;
    const RestirSurface surface = loadReuseSurface(params, params.surfaces, pixelIndex, eye);
    if (surface.needsLayers()) {
        return false;
    }
    // A pixel without a reflecting surface has no candidates (M = 0), and nothing to reuse into; a near-mirror keeps
    // its own reservoir.
    if (!surface.reflects || canonical.count == 0 || surface.bsdf.alpha < kNearMirrorAlpha) {
        params.reservoirs[pixelIndex] = packReservoir(canonical);
        return true;
    }
    const uint pixelSeed = restirPixelSeed(params, center);
    const float viewDistance = length(surface.position - eye);

    // The neighbors, chosen from geometry alone; pairwise MIS needs their count k before it weighs any of them.
    uint neighbors[kMaxSpatialNeighbors] = {};
    uint k = 0;
    float radius = max(params.spatialRadius, kMinSpatialRadius);
    const uint candidatesCount = unpackReservoir(params.candidates[pixelIndex]).count;
    const bool longHistory = canonical.count >= (params.spatialLongHistory + 1) * candidatesCount;
    const Reprojection reprojection = unpackReprojection(params.reprojection[pixelIndex]);
    // Settled: the camera exactly where it was (a moving camera changes every pixel's view, and neighbors still help
    // there) and the pixel's surface on the same pixel (no object moving through it).
    const bool cameraStill = all(params.viewToWorld[0] == params.previousViewToWorld[0]) &&
                             all(params.viewToWorld[1] == params.previousViewToWorld[1]) &&
                             all(params.viewToWorld[2] == params.previousViewToWorld[2]);
    const bool settled =
        longHistory && cameraStill && reprojection.valid && all(reprojection.previousPixel == center);
    const uint attempts = min(settled       ? params.spatialNeighborsSettled
                              : longHistory ? params.spatialNeighborsLongHistory
                                            : params.spatialNeighbors,
                              kMaxSpatialNeighbors);
    for (uint i = 0; i < attempts; ++i) {
        const float2 u = restirNoise3(params, pixelSeed, center, kNeighborGroup + i, params.frameIndex).xy;
        const float r = radius * sqrt(u.x);
        const float angle = 2.0 * kPi * u.y;
        int2 offset = int2(floor(float2(r * cos(angle), r * sin(angle)) + 0.5));
        // With the checkerboard, a neighbor in the inactive field moves one pixel along x onto the active one, away
        // from the pixel itself, so every neighbor has this frame's reservoir and reuse surface (RTXDI's activation).
        if (params.checkerboard != 0 && ((offset.x + offset.y) & 1) != 0) {
            const int shift = offset.x > 0 || (offset.x == 0 && offset.y > 0) ? 1 : -1;
            offset.x += offset.x + shift == 0 && offset.y == 0 ? -shift : shift;
        }
        const int2 pixel = int2(center) + offset;
        bool accepted = false;
        if (any(offset != 0) && all(pixel >= 0) && all(pixel < int2(params.size))) {
            const uint index = uint(pixel.y) * params.size.x + uint(pixel.x);
            // A pixel with candidates (M > 0) has a reflecting surface: its reuse surface's first word holds its point
            // and geometric normal, facing the camera.
            if ((params.temporalReservoirs[index].w & 0xFFFFu) != 0) {
                const uint4 point = params.surfaces[index * kReuseSurfaceWords];
                accepted = samePlane(surface.position, surface.geometricNormal, viewDistance, asfloat(point.xyz),
                                     unpackNormal(point.w));
            }
            if (accepted) {
                neighbors[k] = index;
                ++k;
            }
        }
        if (!accepted) {
            radius = max(0.5 * radius, kMinSpatialRadius);
        }
    }
    if (k == 0) {
        params.reservoirs[pixelIndex] = packReservoir(canonical);
        return true;
    }

    const SceneTables scene = sceneTables(params);
    // The canonical sample's triangle is reloaded where it's used (128 bytes, cached) rather than held through the
    // neighbor loop, where it would stay live across every ray query (step 10: registers).
    float canonicalTarget = 0.0;
    if (canonical.valid) {
        const LightContribution contribution =
            evaluateLightSample(surface, restirEmitter(params, canonical.emitter), canonical.barycentrics, false);
        canonicalTarget = contribution.valid ? contribution.targetPdf : 0.0;
    }
    const bool pairwise = params.spatialBiasCorrection != kBiasCorrectionNone;
    const float canonicalConfidence = float(canonical.count) / float(k);
    Reservoir result = emptyReservoir();
    float canonicalWeight = 1.0; // m_c, summed over the pairs
    uint selectedAge = canonical.age;
    uint count = canonical.count;
    for (uint i = 0; i < k; ++i) {
        const uint index = neighbors[i];
        const Reservoir neighbor = unpackReservoir(params.temporalReservoirs[index]);
        const float u = candidateDecision(pixelSeed, params.frameIndex, kCanonicalDecision + 1 + i);
        if (!pairwise) { // 1/M, a biased switch: the neighbor's surface isn't loaded, so near-mirrors aren't left out
            float target = 0.0;
            if (neighbor.valid) {
                const LightContribution here =
                    evaluateLightSample(surface, restirEmitter(params, neighbor.emitter), neighbor.barycentrics, false);
                target = here.valid ? here.targetPdf : 0.0;
            }
            if (combineReservoir(result, neighbor, target, u)) {
                selectedAge = neighbor.age;
            }
            continue;
        }
        const RestirSurface other = loadNeighborSurface(params, index);
        if (other.needsLayers()) {
            return false;
        }
        // A neighbor left out after k was counted is a technique without candidates (M_i = 0): its pair gives the
        // canonical sample its whole weight, so the weights still sum to 1 + k.
        if (!other.reflects || other.bsdf.alpha < kNearMirrorAlpha) {
            canonicalWeight += 1.0;
            continue;
        }
        const float confidence = float(neighbor.count);
        count += neighbor.count;
        // The canonical sample seen from the neighbor: how likely the neighbor was to produce it.
        if (canonical.valid) {
            const LightContribution there =
                evaluateLightSample(other, restirEmitter(params, canonical.emitter), canonical.barycentrics, false);
            float otherTarget = 0.0;
            if (there.valid) {
                otherTarget = there.targetPdf;
                if (params.spatialBiasCorrection == kBiasCorrectionRayTraced &&
                    !lightVisible(scene, other, there.point, there.lightNormal,
                                  restirRaySeed(pixelSeed, params.frameIndex, kSpatialVisibilitySegment + i))) {
                    otherTarget = 0.0;
                }
            }
            canonicalWeight += 1.0 - pairwiseShare(confidence * otherTarget, canonicalConfidence * canonicalTarget);
        }
        // The neighbor's sample, here and at its own surface. In the unbiased mode its target here includes
        // visibility from this surface, traced with the shading's seed so 7d's ray decides alike (invariant 4).
        if (neighbor.valid) {
            const EmitterTriangle triangle = restirEmitter(params, neighbor.emitter);
            const LightContribution here = evaluateLightSample(surface, triangle, neighbor.barycentrics, false);
            const LightContribution there = evaluateLightSample(other, triangle, neighbor.barycentrics, false);
            const bool visible =
                params.spatialBiasCorrection != kBiasCorrectionRayTraced ||
                (here.valid && lightVisible(scene, surface, here.point, here.lightNormal,
                                            restirRaySeed(pixelSeed, params.frameIndex, kShadowSegment)));
            if (here.valid && visible) {
                const float otherTarget = there.valid ? there.targetPdf : 0.0;
                const float weight = pairwiseShare(confidence * otherTarget, canonicalConfidence * here.targetPdf);
                if (streamSample(result, neighbor.emitter, neighbor.barycentrics, here.targetPdf,
                                 weight * here.targetPdf * neighbor.contributionWeight, u)) {
                    selectedAge = neighbor.age;
                }
            }
        }
    }

    const float canonicalDecision = candidateDecision(pixelSeed, params.frameIndex, kCanonicalDecision);
    if (pairwise) {
        if (canonical.valid &&
            streamSample(result, canonical.emitter, canonical.barycentrics, canonicalTarget,
                         canonicalWeight * canonicalTarget * canonical.contributionWeight, canonicalDecision)) {
            selectedAge = canonical.age;
        }
        result.count = count;
        finalizeReservoir(result, float(1 + k));
    } else {
        if (combineReservoir(result, canonical, canonicalTarget, canonicalDecision)) {
            selectedAge = canonical.age;
        }
        finalizeReservoir(result, float(result.count));
    }
    result.age = selectedAge;
    params.reservoirs[pixelIndex] = packReservoir(result);
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 thread = restirTiledThread(params, threadId.xy, kSpatialTileWidth);
    if (!spatialThread(params, thread)) {
        listContinuation(params, kContinuationSpatial, thread);
    }
}

// The threads that met a material with layers, whole, in the pipeline with their code (decision 0250). A fixed dispatch,
// as passes.Indirect's continuePaths.
[shader("compute")]
[numthreads(64, 1, 1)]
void listed(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint count = params.continuationCounts[kContinuationSpatial];
    for (uint i = threadId.x; i < count; i += params.continuationStride) {
        spatialThread(params, listedThread(params, i));
    }
}
