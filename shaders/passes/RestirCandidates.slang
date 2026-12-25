// ReSTIR DI's initial candidates (plan: Real-time frame pipeline, pass 7; the design notes, "Initial
// candidates"): per pixel, light candidates drawn from the pixel's light grid cell (passes.LightGridBuild; the light
// BVH at the surface outside the grid) and one BSDF candidate along the shared BSDF ray, resampled into one reservoir
// by the unshadowed contribution, then the selected sample's visibility. Its BSDF ray's hit is stored for M7's indirect
// path, which continues from it (light path ownership: the emission this ray finds is ReSTIR's alone).
//
// The two strategies are combined by the balance heuristic inside RIS: a candidate x streams with weight
// p̂(x) / (N_L p_L(x) + N_B p_B(x)), every density in area measure on the light (invariant 2), and the reservoir is
// finalized with normalization 1, since the MIS weights over the N_L + N_B candidates sum to 1 wherever the integrand
// isn't zero (the BSDF strategy's density ignores occlusion, which only matters where the integrand is zero).
// Source: Talbot, Cline and Egbert, "Importance Resampling for Global Illumination", EGSR 2005 (MIS among the candidate
// strategies, the mixture density as the source density), as Bitterli et al. 2020, §2 ("Combining RIS with MIS"), use
// it; Lin et al., "Generalized Resampled Importance Sampling", SIGGRAPH 2022 (MIS weights in the resampling weights,
// normalization 1); Wyman, Kettunen, Lin, Bitterli, Yuksel, Jarosz and Kozlowski, "A Gentle Introduction to ReSTIR:
// Path Reuse in Real-time", SIGGRAPH 2023 course notes, §3.3 (this exact form, equation 3.9, both densities in area
// measure); Bitterli et al. 2020, algorithm 5 (visibility before reuse: an occluded sample is dropped and its M kept).
//
// With the light guide's target on, every candidate's target is p̂ times the guide's visibility estimate for its
// emitter in the pixel's cell (core.LightGuide's lightGuideTargetVisibility), so resampling favors the lights the cell
// sees; the reservoir's W is finalized against that same target, and reuse resamples W with its own unshadowed p̂.

import bsdf.StandardBsdf;
import core.LightBvh;
import core.LightGrid;
import core.LightGuide;
import core.LightOnlyTrace;
import core.Lights;
import core.Reservoir;
import core.Scene;
import core.Trace;
import passes.RestirCommon;

// VCPT_NO_EMITTER: macros don't travel through an import (RestirParams comes with passes.RestirCommon).
#include "shared/Scene.h"

// The extra BSDF candidates' decisions, apart from the first's (its ray is the shared BSDF ray): candidate k > 0 takes
// sampling group kExtraBsdfGroup + k (spatial reuse's neighbors take 2 to 9, the indirect path 10 and up), reservoir
// decision kExtraBsdfDecision + k (the light candidates take 0 to 31), and ray segment kExtraBsdfSegment + k (spatial
// reuse's visibility takes 3 to 11).
static const uint kExtraBsdfGroup = 256;
static const uint kExtraBsdfDecision = 40;
static const uint kExtraBsdfSegment = 12;
// Whether this variant can find light-only emitters with the BSDF candidates (RestirParams::lightOnlyCandidateAlpha,
// decision 0232): the renderer picks the variant with it only while the switch is on. The ray query it adds took the
// pass's shared memory from 7,424 to 8,960 bytes a group, about 1 ms at lit Sponza's still frames even with the switch
// off, so the variant without it compiles the code from before.
extern static const bool kLightOnlyCandidates = false;
// The light-only emitters BSDF candidate k's ray crosses take reservoir decisions kLightOnlyDecision + 4 k + step
// (temporal and spatial reuse and ReSTIR GI take 64 to about 110).
static const uint kLightOnlyDecision = 256;
// How many light-only emitters one candidate's ray may cross (a fixture's quad is alone below its lens).
static const uint kLightOnlySteps = 4;
// A candidate's ray that hits nothing looks for light-only emitters this far (meters).
static const float kLightOnlyFar = 1e6;

// ν(e) in the candidates' target is the guide's visibility estimate in the pixel's cell (stored with each slot for the
// light candidates, probed for the BSDF candidate), or 1 for every candidate without the guide's target or outside the
// grid's filled cells.

// Coherent slot picks (M9 Phase D, stage 1c): the pixels of each 8 x 4 tile, one warp of 7a's 8 x 8 groups at full
// resolution, take neighboring slots of their cells from one random base. The base is the tile's first pixel's own
// draw for the candidate, so the pixel at lane position l (x + 8 y within the tile) takes slot (base + l) mod `slots`.
// Each pixel's slot is still uniform over the cell's, since the base is, so the light strategy's density (the slot's
// stored probability) is exact and the estimate unbiased; and each pixel's picks over its candidates stay stratified,
// since the base's draws are and a fixed shift keeps that. The stratified build puts one emitter in runs of
// neighboring slots, so a warp's lanes read a few emitter records where each read its own: the per-candidate cost is
// in those divergent reads (`restir candidates` 8.89 to 9.23 ms becomes 7.70 to 7.74 in the Backrooms at 1440p,
// Sponza unchanged).
// Neighbors' candidates become correlated (they come from neighboring strata), which spatial reuse shares.
// The tile is taken from the pixel, not from wave intrinsics: WaveReadLaneFirst inside 7a's divergent loop depends on
// how the lanes reconverge, which Vulkan leaves open, and made the image differ from run to run.
// Source: Wyman and Panteleev, "Rearchitecting Spatiotemporal Resampling for Production", HPG 2021 (light
// presampling: a thread group draws its candidates from one presampled tile, for coherent memory access); here the
// cell's slots are the tile and the density stays each slot's own.
struct SlotPicks {
    float3 tileRotation; // the tile's first pixel's rotation of the light candidates' uniforms
    uint lane;           // this pixel's position in its tile
    bool coherent;
};

SlotPicks slotPicks(RestirParams* params, uint2 pixel, float3 rotation) {
    SlotPicks picks;
    picks.coherent = params.grid.coherentPicks != 0;
    picks.lane = (pixel.x & 7u) + 8u * (pixel.y & 3u);
    picks.tileRotation = rotation;
    if (picks.coherent && picks.lane != 0) {
        const uint2 origin = pixel & ~uint2(7u, 3u);
        picks.tileRotation =
            restirNoise3(params, restirPixelSeed(params, origin), origin, 0, params.frameIndex);
    }
    return picks;
}

// Light candidate k's slot in its cell, `u` its own selection uniform.
uint slotPick(SlotPicks picks, uint candidate, uint slots, float u) {
    if (!picks.coherent) {
        return min(uint(u * float(slots)), slots - 1);
    }
    const float base = lightCandidateSample(picks.tileRotation, candidate).x;
    return (min(uint(base * float(slots)), slots - 1) + picks.lane) % slots;
}

// An emitter point a BSDF candidate's ray found, weighed against the light candidates' density for it and streamed:
// the scene's hit, or a light-only emitter along the ray (the design notes). Both
// strategies' densities in area measure (invariant 2), the balance heuristic over N_L light and N_B BSDF candidates.
// Source: Talbot, Cline and Egbert, "Importance Resampling for Global Illumination", EGSR 2005 (resampled importance
// sampling with MIS-weighted candidates); Bitterli et al., "Spatiotemporal Reservoir Resampling", SIGGRAPH 2020.
void streamBsdfEmitter(RestirParams* params, RestirSurface surface, LightSelection selection, uint cell, uint block,
                       float lightCount, float bsdfCount, bool findsLightOnly, uint emitter, GpuGeometry geometry,
                       float2 hitBarycentrics, float decision, inout Reservoir reservoir) {
    const EmitterTriangle triangle = restirEmitter(params, emitter);
    // The sample is stored on its emitter: within the hit's piece when the triangle is divided.
    const float2 barycentrics = quantizeBarycentrics(emitterBarycentricsOfHit(geometry, hitBarycentrics));
    const LightContribution contribution = evaluateLightSample(surface, triangle, barycentrics, false);
    // Zero where the terminator offset would move this direction's origin: the ray is still M7's shared BSDF ray, but
    // not a candidate (bsdfAreaPdf).
    const float bsdfPdf = contribution.valid ? bsdfAreaPdf(surface, contribution, findsLightOnly) : 0.0;
    if (!(bsdfPdf > 0.0)) {
        return;
    }
    float selectionPmf = 0.0;
    float visibility = 1.0;
    const bool probed = cell != kNoLightGridCell && (params.grid.guideShare > 0.0 || params.grid.guideTarget != 0);
    const LightGuideProbe probe =
        probed ? probeLightGuide(params.grid.guideEntries, block, emitter) : emptyLightGuideProbe();
    if (params.grid.guideTarget != 0 && cell != kNoLightGridCell) {
        visibility = probe.visibility;
    }
    if (lightCount > 0.0 && cell != kNoLightGridCell) {
        // The cell's slots' density: the BVH's at the cell, mixed with the guide's (core.LightGuide).
        const float bvhPmf =
            lightBvhPmf(params.lightNodes, params.lightTrails,
                        lightGridCellCenter(params.grid.camera, params.grid.cellSize, params.grid.dims, cell),
                        float3(0.0), emitter,
                        lightGridCellRadius(params.grid.cellSize, params.grid.dims, cell, params.grid.jitter));
        selectionPmf = params.grid.guideShare > 0.0
                           ? lightGuideMixturePmf(probe, params.grid.slotsPerCell, params.grid.guideShare, bvhPmf)
                           : bvhPmf;
    } else if (lightCount > 0.0) {
        selectionPmf = chosenEmitterPmf(selection, surface.position, surface.horizonNormal, emitter);
    }
    const float lightPdf =
        selectionPmf > 0.0 ? lightAreaPdf(surface, triangle, selectionPmf, contribution.point, params.triangleSampling)
                           : 0.0;
    const float target = contribution.targetPdf * visibility;
    const float weight = target / (lightCount * lightPdf + bsdfCount * bsdfPdf);
    streamSample(reservoir, emitter, barycentrics, target, weight, decision);
}

// One pixel's candidates. A BSDF ray that finds an emitter is rare (0 to 2% of pixels, though it's in 12 to 35% of Sponza's
// warps, and none of the Backrooms', whose emitters take no rays), and weighing it takes the light BVH and the guide: with
// `stopAtEmitters` the pixel stops there, writes neither output, and returns true for continuePixels to redo it whole from
// the same decisions (decision 0109). So does a surface whose layers this pipeline has no code for (decision 0250).
bool candidatePixel<let stopAtEmitters : bool>(RestirParams* params, uint2 pixel) {
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const SceneTables scene = sceneTables(params);
    const RestirSurface surface = loadSurface(params, pixelIndex);
    if (stopAtEmitters && surface.hasLayers) {
        // For the next frame's choice between lists and whole layered pipelines (passes.LayerLists): one pixel in 16
        // stands for the rest, in pairs side by side, so a checkerboard frame counts one of each.
        if ((((pixel.x >> 1) | pixel.y) & 3u) == 0u) {
            InterlockedAdd(params.continuationCounts[kContinuationLayerPixels], 16u);
        }
        if (surface.needsLayers()) {
            return true;
        }
    }
    storeReuseSurface(params.surfaces, pixelIndex, surface, pixelReplaced(params, pixelIndex));
    Reservoir reservoir = emptyReservoir();
    uint4 bounce = encodePrimaryMiss();
    if (surface.reflects) {
        const uint pixelSeed = restirPixelSeed(params, pixel);
        const LightSelection selection = lightSelection(params);
        // Without emitters there's no light strategy at all, so it takes no part in the MIS weights either.
        const uint lightCandidates = params.emitterCount > 0 ? params.lightCandidates : 0;
        const float lightCount = float(lightCandidates);
        // On near-mirrors, more BSDF candidates (decision 0049): there only BSDF sampling finds a lamp's reflection,
        // and one candidate a frame missed it in about 28% of the highlight pixels of lit Sponza's leaves. The count
        // depends on the material alone, so the MIS weights below, which take it as N_B, stay exact.
        // A smooth surface takes one (decision 0096): its specular lobe is a delta, which no candidate holds. Glass takes
        // none (M10 step 2, stage 3 part 2): the light candidates cover its reflection side, all of DI's there, and the
        // BSDF strategy's density would be the glass's.
        const uint bsdfCandidates = params.bsdfCandidates == 0 || surface.glass ? 0
                                    : surface.bsdf.alpha < kNearMirrorAlpha && !surface.bsdf.smooth
                                        ? clamp(params.nearMirrorBsdfCandidates, 1u, kMaxBsdfCandidates)
                                        : 1u;
        const float bsdfCount = float(bsdfCandidates);
        // At a glossy primary hit the BSDF candidates find light-only emitters too, along a segment traced against them
        // alone, and the light candidates on them take MIS against the BSDF (RestirParams::lightOnlyCandidateAlpha;
        // decision 0126's rule of the surface alone, so both strategies' weights agree). Not on a smooth surface, whose
        // delta lobe no candidate holds.
        const bool findsLightOnly = kLightOnlyCandidates && bsdfCandidates > 0 && !surface.bsdf.smooth &&
                                    findsLightOnlyBelow(surface, params.lightOnlyCandidateAlpha);
        // The pixel's cell, if the build filled it: its slots replace a BVH walk per candidate. A slot's emitter comes
        // with its exact probability at the cell (the BVH's, or with the light guide its mixture with the guide's),
        // which is the light strategy's selection density here.
        uint cell = kNoLightGridCell;
        uint block = 0;
        if (params.grid.slotsPerCell != 0) {
            cell = lightGridCell(params.grid.camera, params.grid.cellSize, params.grid.dims, params.grid.cascades,
                                 surface.position,
                                 lightGridJitter(pixelIndex, params.frameIndex, params.seed, params.grid.jitter));
            const uint mark = cell != kNoLightGridCell ? params.grid.marks[cell] : 0;
            if (mark >= 1 && mark <= params.grid.maxCells) {
                block = mark - 1;
            } else {
                cell = kNoLightGridCell;
            }
        }

        const float3 rotation = restirNoise3(params, pixelSeed, pixel, 0, params.frameIndex);
        const SlotPicks picks = slotPicks(params, pixel, rotation);
        for (uint k = 0; k < lightCandidates; ++k) {
            const float3 u = lightCandidateSample(rotation, k);
            EmitterChoice choice;
            float visibility = 1.0;
            if (cell != kNoLightGridCell) {
                const uint slots = params.grid.slotsPerCell;
                const uint index = block * slots + slotPick(picks, k, slots, u.x);
                const uint2 slot = params.grid.slots[index];
                choice.emitter = slot.x;
                choice.pmf = asfloat(slot.y);
                visibility = params.grid.guideTarget != 0 ? params.grid.slotVisibility[index] : 1.0;
            } else {
                choice = chooseEmitter(selection, surface.position, surface.horizonNormal, u.x);
            }
            if (!(choice.pmf > 0.0)) {
                reservoir.count += 1; // a candidate drawn, with nothing to offer
                continue;
            }
            const EmitterTriangle triangle = restirEmitter(params, choice.emitter);
            const LightSample sample =
                sampleEmitterPoint(triangle, choice.pmf, surface.position, u.yz, params.triangleSampling);
            // The barycentrics a reservoir stores: p̂ and both densities at the stored point.
            const float2 barycentrics = quantizeBarycentrics(sample.weights.yz);
            const LightContribution contribution = evaluateLightSample(surface, triangle, barycentrics, false);
            float weight = 0.0;
            float target = 0.0;
            if (sample.valid && contribution.valid) {
                const float lightPdf = lightAreaPdf(surface, triangle, choice.pmf, contribution.point,
                                                    params.triangleSampling, sample.solidAngle);
                const float bsdfPdf = bsdfCount > 0.0 ? bsdfAreaPdf(surface, contribution, findsLightOnly) : 0.0;
                target = contribution.targetPdf * visibility;
                weight = target / (lightCount * lightPdf + bsdfCount * bsdfPdf);
            }
            streamCandidate(reservoir, choice.emitter, barycentrics, target, weight,
                            candidateDecision(pixelSeed, params.frameIndex, k));
        }

        // The BSDF candidates. The first one's ray is also the shared BSDF ray the indirect path (pass 8c) continues,
        // resampling the same direction from the same decisions, so it's traced even with the BSDF candidate off.
        for (uint k = 0; k < max(bsdfCandidates, params.indirectBounces != 0 ? 1u : 0u); ++k) {
            const bool candidate = k < bsdfCandidates;
            if (candidate) {
                reservoir.count += 1;
            }
            const uint group = k == 0 ? 1 : kExtraBsdfGroup + k;
            const float decision = k == 0 ? restirSample(pixelSeed, 1, params.frameIndex).w
                                          : candidateDecision(pixelSeed, params.frameIndex, kExtraBsdfDecision + k);
            const float3 bsdfU = restirNoise3(params, pixelSeed, pixel, group, params.frameIndex);
            BsdfSample sample;
            float3 direction;
            float3 origin = surface.rayOrigin;
            if (surface.glass) {
                // At glass only the shared ray, drawn by the glass on either side and leaving from the side it goes
                // (glassDirection), as the indirect path draws it again.
                const GlassStep step = glassDirection(params, surface, bsdfU);
                sample.wi = float3(0.0, 0.0, 1.0);
                sample.weight = float3(step.weight);
                sample.pdf = step.pdf;
                sample.valid = step.valid;
                sample.delta = step.delta;
                direction = step.direction;
                origin = step.rayOrigin;
            } else {
                sample = surface.bsdf.sample(surface.woLocal, bsdfU);
                direction = surface.frame.toWorld(sample.wi);
                // Below the geometric surface the ray isn't traced (plan: Normal mapping), as the reference ends the path.
                sample.valid = sample.valid && dot(direction, surface.geometricNormal) > 0.0;
            }
            if (!sample.valid) {
                continue;
            }
            const uint raySeed =
                restirRaySeed(pixelSeed, params.frameIndex, k == 0 ? kBsdfCandidateSegment : kExtraBsdfSegment + k);
            const PathHit first = traceClosest(scene, origin, direction, kMipZero, raySeed);
            if (k == 0 && first.hit) {
                // The indirect path starts here, a pane included: it makes the panes' choices (passes.Indirect).
                bounce = encodePrimaryHit(first.instance, first.geometry - params.instances[first.instance].firstGeometry,
                                          first.primitive, first.barycentrics, first.distance);
            }
            // The candidate is the emitter past any thin glass (M10 step 3): every pane passes the ray, so its density
            // is the BSDF's alone, as every MIS weight here takes it; the final shading dims it by the panes
            // (passes.RestirShade). The light a pane reflects is the indirect path's (a delta lobe, invariant 1).
            PathHit hit = first;
            bool blocked = false;
            if (first.hit && params.thinGlass != 0) {
                const PaneWalk walk = walkPanes(scene, first, direction, kMipZero, raySeed, false);
                hit = walk.hit;
                blocked = walk.blocked;
            }
            // A delta sample (a smooth surface's mirror direction, decision 0096) is no candidate: it has no density in
            // area measure (invariant 2), so the BSDF strategy is its non-delta part, whose density the MIS weights
            // use; the emission it finds is the indirect path's (invariant 1).
            if (!candidate || sample.delta) {
                continue;
            }
            // The light-only emitters the ray crosses before what it hits (through panes, as the light candidates'
            // shadow rays pass them), or to the far distance where it hits nothing.
            if (findsLightOnly) {
                const float reach = first.hit ? hit.distance : kLightOnlyFar;
                float tMin = 0.0;
                for (uint step = 0; step < kLightOnlySteps; ++step) {
                    const PathHit light = traceLightOnly(scene, origin, direction, tMin, reach);
                    if (!light.hit) {
                        break;
                    }
                    const GpuGeometry lightGeometry = params.geometries[light.geometry];
                    const uint lightEmitter = emitterOfHit(params.instances[light.instance], lightGeometry,
                                                           light.primitive, light.barycentrics);
                    if (lightEmitter != VCPT_NO_EMITTER) {
                        if (stopAtEmitters) {
                            return true;
                        }
                        streamBsdfEmitter(params, surface, selection, cell, block, lightCount, bsdfCount, true,
                                          lightEmitter, lightGeometry, light.barycentrics,
                                          candidateDecision(pixelSeed, params.frameIndex,
                                                            kLightOnlyDecision + (kLightOnlySteps * k) + step),
                                          reservoir);
                    }
                    tMin = light.distance * (1.0 + 1e-5) + 1e-6;
                    // A ray query's TMin must not exceed its TMax (VUID-RuntimeSpirv-OpRayQueryInitializeKHR-06350).
                    if (!(tMin < reach)) {
                        break;
                    }
                }
            }
            if (!hit.hit || blocked) {
                continue;
            }
            const GpuInstance instance = params.instances[hit.instance];
            const GpuGeometry geometry = params.geometries[hit.geometry];
            const uint emitter = emitterOfHit(instance, geometry, hit.primitive, hit.barycentrics);
            if (emitter == VCPT_NO_EMITTER) {
                continue;
            }
            if (stopAtEmitters) {
                return true;
            }
            streamBsdfEmitter(params, surface, selection, cell, block, lightCount, bsdfCount, findsLightOnly, emitter,
                              geometry, hit.barycentrics, decision, reservoir);
        }

        finalizeReservoir(reservoir, 1.0);
        // The selected point, rebuilt from the reservoir rather than carried through the loop (registers). The light
        // guide learns from the ray (recordShadowRay).
        if (params.visibilityReuse != 0 && reservoir.valid) {
            const bool visible =
                lightVisible(scene, surface, restirEmitter(params, reservoir.emitter), reservoir.barycentrics,
                             restirRaySeed(pixelSeed, params.frameIndex, kShadowSegment));
            recordShadowRay(params, pixelIndex, surface.position, reservoir.emitter, visible);
            if (!visible) {
                dropSample(reservoir);
            }
        }
    }
    params.candidates[pixelIndex] = packReservoir(reservoir);
    params.bounceHits[pixelIndex] = bounce;
    return false;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    uint2 pixel;
    if (restirThreadPixel(params, threadId.xy, pixel) && candidatePixel<true>(params, pixel)) {
        listContinuation(params, kContinuationCandidates, threadId.xy);
    }
}

// The pixels `main` listed, whole. A fixed dispatch, as passes.Indirect's continuePaths.
[shader("compute")]
[numthreads(64, 1, 1)]
void continuePixels(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint listed = params.continuationCounts[kContinuationCandidates];
    for (uint i = threadId.x; i < listed; i += params.continuationStride) {
        uint2 pixel;
        restirThreadPixel(params, listedThread(params, i), pixel);
        candidatePixel<false>(params, pixel);
    }
}
