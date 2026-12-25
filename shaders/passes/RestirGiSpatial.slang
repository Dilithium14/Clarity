// ReSTIR GI's spatial reuse (the design notes, "Passes"): each traced pixel's GI reservoir after temporal
// reuse (passes.RestirGiTemporal), the canonical one, combined with up to `giSpatialNeighbors` neighbors' reservoirs
// from the same pass by pairwise MIS, as ReSTIR DI's spatial reuse (passes.RestirSpatial) combines its own. Its output
// is the frame's GI reservoirs: passes.RestirGiShade shades them and next frame's temporal reuse reads them (Bitterli
// et al. 2020, algorithm 5: spatial reuse's output is the history).
//
// - Neighbors as 7c's: random points in a disk of `spatialRadius` pixels, halved after each rejected neighbor down to
//   3 pixels (ReSTIR GI's search), rejected outside the image, without a sample (M = 0), or off the pixel's plane by
//   the shared validity function's tests (core.Reprojection's samePlane). Near-mirrors take no part, as the pixel or as
//   a neighbor (the shading keeps 8c's own light there). The choice depends on geometry and hashes only.
// - At half resolution (giHalfResolutionReuse; the design notes, step 2) a point in the disk stands
//   for its block: the block's reservoir, received by the block's traced pixel, whose surface the tests and the MIS
//   weights use (RTXDI's checkerboard ReSTIR GI moves a neighbor to its active pixel the same way). The pixel's own
//   block is no neighbor. Off, the fresh sample passes through there.
// - A sample moves to another receiver only if its point x_s is rough (decision 0070; passes.RestirCommon's
//   movedGiTarget), both ways, so a glossy sample's shift fails symmetrically: its target is 0 at the other surface.
//   So does a shift whose reconnection Jacobian is outside [1 / giJacobianLimit, giJacobianLimit] (a sample point at a
//   crease, near this receiver and far from the neighbor's, or the reverse).
// - Pairwise MIS (Bitterli's dissertation, eq. 9.10, algorithm 8), as 7c's: neighbor i weighed against the canonical
//   technique alone with confidences M_i and M_c / k, streamed with m · p̂_c(y) · W (samples in area measure on x_s:
//   identity shift, no Jacobian), finalized with normalization 1 + k. With ray-traced bias correction (the default,
//   decision 0070) p_i includes visibility from neighbor i's surface to the canonical sample (one ray), and p̂_c of a
//   neighbor's sample includes visibility from this surface (one more), so the selected sample is visible here and the
//   shading traces nothing (visibility reuse). Otherwise neither ray is traced (unshadowed: darkens where the two
//   surfaces' visibility differs).
// Sources: Ouyang, Liu, Kettunen, Pharr and Pantaleoni, "ReSTIR GI: Path Resampling for Real-Time Path Tracing", HPG
// 2021, §4.3 and §5 (spatial resampling of GI samples, the search radius halved after a rejected neighbor); Bitterli,
// "Correlations and Reuse for Fast and Accurate Physically Based Light Transport", PhD dissertation, Dartmouth College,
// 2022, §9.1.2 to 9.1.3 (pairwise MIS); NVIDIA RTXDI's RTXDI_GISpatialResampling (read for structure only, decision
// 0030).

import core.Constants;
import core.Packing;
import core.Replacement;
import core.Reprojection;
import core.Scene;
import core.Trace;
import passes.RestirCommon;

// The most neighbors a pixel tries (renderer::kMaxGiSpatialNeighbors).
static const uint kMaxGiSpatialNeighbors = 8;
// The search disk's smallest radius, in pixels (ReSTIR GI's).
static const float kMinGiSpatialRadius = 3.0;
// The reservoir decisions' hashes, apart from ReSTIR DI's (0 to 88) and GI temporal reuse's (96 and 97): the canonical
// reservoir's, then neighbor i's at 99 + i.
static const uint kGiCanonicalDecision = 98;
// The noise groups of the neighbors' disk points, apart from 7a's, 7c's and 8c's: 64 + i.
static const uint kGiNeighborGroup = 64;
// The ray segments (invariant 4): from neighbor i's surface to the canonical sample at 128 + i, and from this surface
// to neighbor i's sample at 136 + i (8c's are 32 on).
static const uint kGiNeighborVisibilitySegment = 128;
static const uint kGiHereVisibilitySegment = 136;

// Pairwise MIS's balance heuristic over a neighbor and the canonical technique: the neighbor's share, given each
// side's confidence times target. Zero where neither can produce the sample.
float giPairwiseShare(float neighbor, float canonical) {
    const float total = neighbor + canonical;
    return total > 0.0 ? neighbor / total : 0.0;
}

// One thread's spatial reuse. False, with nothing written, where a surface's layers need the layered pipeline
// (RestirSurface::needsLayers).
bool giSpatialThread(RestirParams* params, uint2 thread) {
    uint2 center;
    if (!indirectThreadPixel(params, thread, center)) {
        return true;
    }
    const uint2 target = params.indirectResolution == kIndirectFull ? center : thread;
    const uint index = giTracedIndex(params, target);
    const GiReservoir canonical = loadGiReservoir(params.giTemporalReservoirs, index);
    // A pixel without a sample has nothing to reuse into.
    const bool full = params.indirectResolution == kIndirectFull;
    if (params.giSpatialNeighbors == 0 || (!full && params.giHalfResolutionReuse == 0) || canonical.count == 0) {
        storeGiReservoir(params.giReservoirs, index, canonical);
        return true;
    }
    const uint pixelIndex = center.y * params.size.x + center.x;
    // The pixel's eye: the camera, or through mirrors its virtual eye, whose distance is the path's (core.Replacement).
    const float3 eye = pixelView(params, pixelIndex).eye;
    const RestirSurface surface = loadReuseSurface(params, params.surfaces, pixelIndex, eye);
    if (surface.needsLayers()) {
        return false;
    }
    // Glass takes no part (M10 step 2): it keeps the indirect path's light (passes.RestirGiShade).
    if (!surface.reflects || surface.bsdf.mirrorAlpha() < kNearMirrorAlpha || surface.glass) {
        storeGiReservoir(params.giReservoirs, index, canonical);
        return true;
    }
    const uint pixelSeed = restirPixelSeed(params, center);
    const float viewDistance = length(surface.position - eye);

    // The neighbors, chosen from geometry alone; pairwise MIS needs their count k before it weighs any of them. Each
    // is a receiving pixel's index and its reservoir's (the same at full resolution).
    uint neighbors[kMaxGiSpatialNeighbors] = {};
    uint neighborReservoirs[kMaxGiSpatialNeighbors] = {};
    uint k = 0;
    float radius = max(params.spatialRadius, kMinGiSpatialRadius);
    const uint attempts = min(params.giSpatialNeighbors, kMaxGiSpatialNeighbors);
    for (uint i = 0; i < attempts; ++i) {
        const float2 u = restirNoise3(params, pixelSeed, center, kGiNeighborGroup + i, params.frameIndex).xy;
        const float r = radius * sqrt(u.x);
        const float angle = 2.0 * kPi * u.y;
        const int2 offset = int2(floor(float2(r * cos(angle), r * sin(angle)) + 0.5));
        int2 pixel = int2(center) + offset;
        bool accepted = false;
        uint reservoir = 0;
        if (any(offset != 0) && all(pixel >= 0) && all(pixel < int2(params.size))) {
            reservoir = uint(pixel.y) * params.size.x + uint(pixel.x);
            if (!full) {
                // The block's traced pixel receives its reservoir.
                const uint2 block = uint2(pixel) / 2u;
                uint2 traced = uint2(0);
                accepted = any(block != thread) && indirectThreadPixel(params, block, traced);
                pixel = int2(traced);
                reservoir = giTracedIndex(params, block);
            } else {
                accepted = true;
            }
        }
        if (accepted) {
            accepted = false;
            const uint other = uint(pixel.y) * params.size.x + uint(pixel.x);
            // A pixel with a sample (M > 0) has a reflecting surface: its reuse surface's first word holds its point
            // and geometric normal, facing the camera.
            if ((params.giTemporalReservoirs[reservoir * kGiReservoirWords + 1].w & 0xFFFFu) != 0) {
                const uint4 point = params.surfaces[other * kReuseSurfaceWords];
                accepted = samePlane(surface.position, surface.geometricNormal, viewDistance, asfloat(point.xyz),
                                     unpackNormal(point.w));
            }
            if (accepted) {
                neighbors[k] = other;
                neighborReservoirs[k] = reservoir;
                ++k;
            }
        }
        if (!accepted) {
            radius = max(0.5 * radius, kMinGiSpatialRadius);
        }
    }
    if (k == 0) {
        storeGiReservoir(params.giReservoirs, index, canonical);
        return true;
    }

    const SceneTables scene = sceneTables(params);
    const bool rayTraced = params.spatialBiasCorrection == kBiasCorrectionRayTraced;
    // The canonical sample is visible here already: the fresh one is this surface's own bounce hit, a history one was
    // traced by temporal reuse.
    float canonicalTarget = 0.0;
    if (canonical.valid) {
        const GiContribution contribution = evaluateGiSample(surface, canonical, false);
        canonicalTarget = contribution.valid ? contribution.targetPdf : 0.0;
    }
    const float canonicalConfidence = float(canonical.count) / float(k);
    GiReservoir result = emptyGiReservoir();
    float weightSum = 0.0;
    float selectedTarget = 0.0;
    float canonicalWeight = 1.0; // m_c, summed over the pairs
    uint selectedAge = canonical.age;
    uint count = canonical.count;
    for (uint i = 0; i < k; ++i) {
        const GiReservoir neighbor = loadGiReservoir(params.giTemporalReservoirs, neighborReservoirs[i]);
        const RestirSurface other = loadNeighborSurface(params, neighbors[i]);
        if (other.needsLayers()) {
            return false;
        }
        // A neighbor left out after k was counted is a technique without samples (M_i = 0): its pair gives the
        // canonical sample its whole weight, so the weights still sum to 1 + k.
        if (!other.reflects || other.bsdf.mirrorAlpha() < kNearMirrorAlpha || other.glass) {
            canonicalWeight += 1.0;
            continue;
        }
        const float confidence = float(neighbor.count);
        count += neighbor.count;
        // The canonical sample seen from the neighbor: how likely the neighbor was to produce it.
        if (canonical.valid) {
            float otherTarget = movedGiTarget(params, other, canonical, surface.position, surface.bsdf.narrowAlpha());
            if (otherTarget > 0.0 && rayTraced &&
                !lightVisible(scene, other, canonical.position, giFacingNormal(canonical, other.position),
                              restirRaySeed(pixelSeed, params.frameIndex, kGiNeighborVisibilitySegment + i))) {
                otherTarget = 0.0;
            }
            canonicalWeight += 1.0 - giPairwiseShare(confidence * otherTarget, canonicalConfidence * canonicalTarget);
        }
        // The neighbor's sample, here (with visibility from this surface when ray traced) and at its own surface,
        // where it is visible already.
        if (neighbor.valid) {
            const float hereTarget = movedGiTarget(params, surface, neighbor, other.position, other.bsdf.narrowAlpha());
            if (hereTarget > 0.0 &&
                (!rayTraced ||
                 lightVisible(scene, surface, neighbor.position, giFacingNormal(neighbor, surface.position),
                              restirRaySeed(pixelSeed, params.frameIndex, kGiHereVisibilitySegment + i)))) {
                const GiContribution there = evaluateGiSample(other, neighbor, false);
                const float otherTarget = there.valid ? there.targetPdf : 0.0;
                const float weight = giPairwiseShare(confidence * otherTarget, canonicalConfidence * hereTarget);
                if (streamGiSample(result, weightSum, selectedTarget, neighbor, hereTarget,
                                   weight * hereTarget * neighbor.contributionWeight,
                                   candidateDecision(pixelSeed, params.frameIndex, kGiCanonicalDecision + 1 + i))) {
                    selectedAge = neighbor.age;
                }
            }
        }
    }
    if (canonical.valid &&
        streamGiSample(result, weightSum, selectedTarget, canonical, canonicalTarget,
                       canonicalWeight * canonicalTarget * canonical.contributionWeight,
                       candidateDecision(pixelSeed, params.frameIndex, kGiCanonicalDecision))) {
        selectedAge = canonical.age;
    }
    result.count = count;
    finalizeGiReservoir(result, weightSum / float(1 + k), selectedTarget);
    result.age = selectedAge;
    storeGiReservoir(params.giReservoirs, index, result);
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 thread = indirectTiledThread(params, threadId.xy, kSpatialTileWidth);
    if (!giSpatialThread(params, thread)) {
        listContinuation(params, kContinuationGiSpatial, thread);
    }
}

// The threads that met a material with layers, whole, in the pipeline with their code (decision 0250). A fixed dispatch,
// as passes.Indirect's continuePaths.
[shader("compute")]
[numthreads(64, 1, 1)]
void listed(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint count = params.continuationCounts[kContinuationGiSpatial];
    for (uint i = threadId.x; i < count; i += params.continuationStride) {
        giSpatialThread(params, listedThread(params, i));
    }
}
