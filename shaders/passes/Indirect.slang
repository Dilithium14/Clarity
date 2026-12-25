// The indirect path (plan: Real-time frame pipeline, pass 8; the design notes, "The
// indirect path"): per traced pixel, the path continues from the hit of ReSTIR's BSDF ray (7a), which this pass
// doesn't trace again, with light BVH next event estimation and MIS at each vertex, BSDF sampling and Russian roulette,
// as the reference does, up to the bounce limit, or until it ends in the radiance cache.
//
// Cache termination (decision 0054): the path ends at the first vertex where its footprint, Bekaert's spread
// √a = Σ √(‖x_{i-1} − x_i‖² / (p(ω_i) |cos θ_i|)) from the primary hit on, reaches the width of the vertex's cache cell:
// past that the path sees no more detail than the cell's average, so the cache's averaged light stands in for the rest
// of the path, with less noise and fewer rays. At that vertex the path adds the emission it found there (as at any
// vertex) and the cache's light, and samples no lights (invariant 1: the cache owns all the light leaving it but its
// emission). It ends early only at rough vertices (α >= cacheTerminationAlpha, VCPT_CACHE_TERMINATION_ALPHA by default:
// a cell holds one value, not one per direction), and not where the entry holds too few samples (a cell the camera has
// only just revealed: plan, Disocclusion); there it continues, glossier vertices not counting against the bounce limit
// (with cacheGlossyVerticesFree), up to VCPT_CACHE_GLOSSY_VERTICES vertices. At the limit the path reads the cache whatever its footprint, anywhere but at a
// near-mirror, where it would otherwise lose its deeper light. The cache off, or its termination off, gives the
// unbiased mode with the bounce limit at 63, every vertex counting.
//
// Nor does a path end by its footprint at a vertex the camera sees sharply: one reached from the primary hit through
// near-mirror reflections only (delta samples, or the GGX lobe below kNearMirrorAlpha). The camera sees that surface
// as an image in the mirror, as it sees a primary hit, where the cache is never read: ending there showed single cache
// cells, one per pixel, where a rough surface averages hundreds over its hemisphere, so each cell's error became a
// blotch in the reflection (decision 0115: the Backrooms' metal room, its light level right either way). The path goes
// on to the next vertex, whose footprint is the rough surface's. This follows Müller et al.'s rule more closely than
// the cell width alone: they end a path where its spread is large against the camera's own footprint, which a mirror's
// reflected image keeps at the pixel's. RestirParams::cacheSharpReflections turns it off, for its cost.
// Source: Bekaert, Sbert and Halton, "Accelerating Path Tracing by Re-Using Paths", EGWR 2002 (the path footprint);
// Müller, Rousselle, Novák and Keller, "Real-time Neural Radiance Caching for Path Tracing", SIGGRAPH 2021, §3.4
// (ending paths in a cache by that spread); SHaRC 1.8.3 (structure only, decision 0030: querying the cache at a
// path's end, and only past a cell's size).
//
// Light path ownership (invariant 1): the emission 7a's ray finds is ReSTIR's (its BSDF candidate), so the path counts
// only light arriving at the bounce hit and later vertices: their light samples and the emission later BSDF rays find,
// MIS-weighted against each other. With the bounce limit at the reference's (63 here against its 64: the reference
// counts the primary hit's bounce too) and Russian roulette, the sum over a pixel is the reference's indirect layer.
//
// Outputs: the light the path brings to the primary hit, split by the primary hit's lobes (each lobe's share of f
// for 7a's direction) and demodulated by each lobe's albedo, as 7d demodulates direct light, at the indirect resolution
// (half by default: one pixel per 2 x 2 block, decisions 0021 and 0047), with the specular hit distance (the bounce
// ray's length) in the specular image's alpha for M8's denoiser; and for tests their remodulated sum at full
// resolution, where at half resolution the block's other pixels take the traced pixel's value.
// Source: Veach and Guibas 1995 (MIS with the power heuristic); pbrt-v4's PathIntegrator::Li (the path loop: next
// event estimation, MIS on emission hits, Russian roulette on the throughput), as M4's reference follows it.
//
// Two passes (decision 0109). With the cache warm, 85 to 99% of paths end at the bounce hit, yet a pipeline takes the
// registers of its costliest path, and a warp the time of its longest: light sampling and tracing cost every pixel.
// `main` handles the bounce hit alone and lists the threads whose paths go on; `continuePaths` runs those through the
// whole loop from the start, which repeats the same decisions, so it needs nothing from `main` but the thread.
// Source: Laine, Karras and Aila, "Megakernels Considered Harmful: Wavefront Path Tracing on GPUs", HPG 2013 (a kernel
// for the rare paths, so the common ones don't carry it); Wald, "Active Thread Compaction for GPU Path Tracing", HPG
// 2011 (compacting the lanes still running).

import bsdf.Dielectric;
import bsdf.Frame;
import bsdf.Fresnel;
import bsdf.Ggx;
import bsdf.Glass;
import bsdf.StandardBsdf;
import core.Bindless;
import core.Camera;
import core.Hash;
import core.LightOnlyTrace;
import core.Lights;
import core.Manifold;
import core.Packing;
import core.RayOffset;
import core.Replacement;
import core.Reprojection;
import core.Reservoir;
import core.Scene;
import core.Spectral;
import core.ThreadTiling;
import core.Trace;
import passes.Caustics;
import passes.MirrorLight;
import passes.RestirCommon;

// Macros don't travel through an import (the structs come with passes.RestirCommon).
#include "shared/CacheConstants.h"

// The path's decisions at vertex d (the bounce hit is d = 1): a light selection, its point (u, v) and Russian roulette
// in one Sobol group, the BSDF's lobe and direction in the next. ReSTIR's groups are 0 and 1.
uint indirectLightGroup(uint depth) {
    return 8 + 2 * depth;
}

uint indirectBsdfGroup(uint depth) {
    return 9 + 2 * depth;
}

// The ray segments of vertex d, for their hashed alpha decisions (invariant 4): the ray leaving it, and its shadow ray.
// ReSTIR's segments are 0 to 11.
uint indirectRaySegment(uint depth) {
    return 32 + 2 * depth;
}

uint indirectShadowSegment(uint depth) {
    return 33 + 2 * depth;
}

// The deepest vertex a path reaches whatever else: the reference's bounce limit less the primary hit's
// (renderer::kMaxIndirectBounces).
static const uint kIndirectMaxDepth = 63;

// How a path ended, for the indirect ends view (RealtimeView::IndirectEnds).
static const uint kEndOther = 0;      // a miss, Russian roulette, a direction below the surface, an emitter's back
static const uint kEndLimit = 1;      // the bounce limit, without an entry to read there
static const uint kEndCacheFirst = 2; // in the cache at the bounce hit; kEndCacheFirst + n, n vertices later
static const uint kEndGlassStop = 0xFFFFu; // firstVertexOnly stopped it at a glass bounce hit (never shown)

// What indirectThread's first pass leaves to the continuation pass.
static const uint kGoesOnNot = 0;   // nothing: the path is done
static const uint kGoesOn = 1;      // its path, from the start
static const uint kGoesOnGlass = 2; // the same, its bounce hit glass: listed apart (decision 0183)

float3 indirectEndColor(uint end) {
    if (end == kEndOther) {
        return float3(0.1, 0.25, 1.0);
    }
    if (end == kEndLimit) {
        return float3(1.0, 0.1, 0.1);
    }
    return end == kEndCacheFirst ? float3(0.1, 0.9, 0.2)
                                 : (end == kEndCacheFirst + 1 ? float3(1.0, 0.9, 0.1) : float3(1.0, 0.5, 0.0));
}

// What the callers of traceIndirect read of the path's first vertex (its bounce hit) once the path is done: a few
// fields, not the whole RestirSurface, which stayed live across the path's loop and, with the camera's surface, held the
// continuation pass at the register file's limit.
struct PathFirstVertex {
    bool reflects;
    bool shareable;         // ReSTIR GI may move its sample to other pixels (initialGiSample's `rough`)
    float3 position;
    float3 geometricNormal;
    float3 emission;
};

// Whether `sample`, drawn with `u` from the surface's BSDF, is a near-mirror's reflection: a delta sample, or one from
// the single-scattering GGX lobe (StandardBsdf::sample takes it when u.x < singleProbability) below kNearMirrorAlpha.
// Not the diffuse base's or the multiple-scattering lobe's, which spread light like a rough surface.
bool sharpBounce(RestirSurface surface, BsdfSample sample, float3 u) {
    return sample.delta || surface.bsdf.samplesSharply(u.x, surface.bsdf.outgoing(surface.woLocal), kNearMirrorAlpha);
}

// A path traceIndirect follows, between its vertices: what it was given and what it carries (path regeneration below).
struct IndirectPath {
    float3 origin;
    float3 firstWeight;
    float firstPdf;
    float3 causticHorizon;
    float3 causticGeometric;
    uint pixelSeed;
    uint2 noisePixel;
    float3 radiance;
    float3 throughput;
    PrimaryHit hit;
    PathVertexMis previous;
    float spread; // √a, Bekaert's footprint
    float3 previousPosition;
    float previousPdf;
    bool previousDelta;
    // Each glass crossing's radiance factor undone, for Russian roulette (GlassStep::etaScale).
    float etaScale;
    // The primary hit is what the camera sees (directly or through primary surface replacement's mirrors), so the
    // chain holds while every bounce since has been a delta sample (decision 0100).
    bool cameraChain;
    // Every bounce since the primary hit a near-mirror's reflection: the camera sees this vertex sharply. `seen` always;
    // `sharp` only with RestirParams::cacheSharpReflections (decision 0115), for its cost.
    bool seen;
    bool sharp;
    // Every vertex since the primary hit a smooth glass refraction, at most kCausticVertices of them: the emission at
    // the end of such a chain is also manifold next event estimation's from the primary hit, so it takes the MIS weight
    // against it (passes.Caustics' causticPathWeight; invariant 1). `causticFirst`: the chain's first face.
    bool causticChain;
    uint causticCrossings;
    // The flat mirror the camera path's first bounce reflected off (passes.MirrorLight): the emission its delta
    // reflection then finds is also the mirror sample's, so it takes the MIS weight against it (mirrorPathWeight).
    // kMirrorPending until the first bounce is shaded where the camera's surface took a sample; kNoMirror otherwise.
    uint mirrorPlane;
    float3 causticFirst;
    // The wavelength the chain refracted at, for causticPathWeight's walk: a slab's exit resets `wavelength` (decision
    // 0202), but the chain's geometry was bent at this one.
    float causticWavelength;
    // The path's wavelength from its first dispersive glass on, 0 before (decision 0201). While the path is inside the
    // glass object that chose it, its weight waits in `pendingSpectral` (1 otherwise), committed to the throughput where
    // the path leaves, or dropped with the wavelength where it leaves along `glassEntry`, the direction it entered by
    // (RestirParams::dispersionFlags' VCPT_DISPERSION_SLABS, decision 0202). Without VCPT_DISPERSION_BROAD (decision
    // 0214) the committed weight stays out of the throughput: chainSpectral() applies it to the light found along the
    // glass chain alone, and the first rough vertex ends the wavelength.
    float wavelength;
    float3 pendingSpectral;
    float3 glassEntry;
    // The bounces the limit counts: every vertex, but with cache termination only those rough enough to end at.
    uint bounces;
    uint depth; // the vertex the next step shades: the bounce hit is 1
    float3 direction;
    // What traceIndirect hands back.
    uint end;
    PathFirstVertex first;
    bool goesOn;
    // Thin glass the first bounce ray passed (M10 step 3): the panes' tint, which the pixel's light takes and ReSTIR
    // GI's sample doesn't (its shading dims the reconnection by the panes' transmittance), and the chance the ray
    // passed them, which joins the density that sampled it.
    float3 firstTint;
    float firstChance;
    // The solid glass the path is inside (its material), or kOutsideGlass: a segment that ends on a surface inside the
    // glass (a slab's foot on the floor) takes the body's absorption here, as the reference's paths do; one that ends
    // on the glass from inside takes it in glassPathStep (glassArrival). A path from a surface the primary chain found
    // inside glass starts outside: the chain's record doesn't say.
    uint glassInside;
};

// Where a path ray goes on (M10 step 3): through thin glass by tracePath's hashed choices, the panes' tint on the
// throughput and their t' on the density the previous vertex sampled the ray with (its MIS weight's BSDF side), as the
// reference does. A pane that reflects the ray is the hit: stepIndirect makes it a delta vertex.
PrimaryHit nextPathHit(RestirParams* params, SceneTables scene, inout IndirectPath path, float3 origin, uint seed) {
    const PaneWalk walk = tracePath(scene, origin, path.direction, kMipZero, seed, true);
    path.throughput *= walk.tint;
    path.previousPdf *= walk.chance;
    path.previous.bsdfPdf *= walk.chance;
    PrimaryHit hit = pathHit(params, walk.hit);
    hit.hit = hit.hit && !walk.blocked;
    return hit;
}

// Whether a path's hit is a thin glass pane.
bool hitsPane(RestirParams* params, SceneTables scene, PrimaryHit hit) {
    return params.thinGlass != 0 && hit.hit &&
           isPane(scene, params.instances[hit.instance].firstGeometry + hit.localGeometry);
}

// The light arriving at the bounce hit's surface `bounce`, found along `direction` from the primary hit at `origin`,
// back along the ray: everything past the bounce hit's own emission. `firstWeight` is the primary hit's f cos / p for
// the direction, which Russian roulette weighs in with the rest of the path's throughput, and `firstPdf` its
// solid-angle density, which starts the path's footprint, and `firstSharp` whether that direction was a near-mirror's
// reflection (sharpBounce), so the camera sees the bounce hit sharply. Each vertex's light sample and BSDF direction take
// restirNoise3 at `noisePixel` (Sobol, or FAST blue noise with RestirParams::sampling: M7 step 8); Russian roulette
// keeps its own Sobol dimension. With `firstVertexOnly` it stops where the path would leave the bounce hit, with
// `goesOn` set and no light gathered. `firstEtaScale` is the primary hit's crossing factor where it is glass
// (GlassStep::etaScale), 1 elsewhere. `causticReceiver`: the primary hit took a manifold next event estimation sample
// (passes.Caustics), which shares the emission found from it through smooth glass refractions alone by MIS; its
// horizon and geometric normals are `causticHorizon` and `causticGeometric`.
// startIndirect sets the path up at the bounce hit, stepIndirect takes it one vertex on (true once it has ended), and
// indirectRadiance gives its light; traceIndirect runs the three in one call.
IndirectPath startIndirect<let caustics : bool>(RestirParams* params, PrimaryHit bounce, float3 origin, float3 direction,
                                                float3 firstWeight, float firstPdf, bool firstDelta, bool firstSharp,
                                                float firstEtaScale, bool causticReceiver, float3 causticHorizon,
                                                float3 causticGeometric, uint pixelSeed, uint2 noisePixel) {
    IndirectPath path;
    path.origin = origin;
    path.firstWeight = firstWeight;
    path.firstPdf = firstPdf;
    path.causticHorizon = causticHorizon;
    path.causticGeometric = causticGeometric;
    path.pixelSeed = pixelSeed;
    path.noisePixel = noisePixel;
    path.end = kEndOther;
    path.goesOn = false;
    path.first.reflects = false;
    path.first.shareable = false;
    path.first.position = float3(0.0);
    path.first.geometricNormal = float3(0.0, 0.0, 1.0);
    path.first.emission = float3(0.0);
    path.radiance = float3(0.0);
    path.throughput = float3(1.0);
    path.hit = bounce;
    path.previous = noPathVertex();
    path.spread = 0.0;
    path.previousPosition = origin;
    path.previousPdf = firstPdf;
    path.previousDelta = firstDelta;
    path.etaScale = firstEtaScale;
    path.cameraChain = firstDelta;
    path.seen = firstSharp;
    path.sharp = firstSharp && params.cacheSharpReflections != 0;
    path.causticChain = caustics && causticReceiver;
    path.mirrorPlane = kNoMirror;
    path.glassInside = kOutsideGlass;
    path.causticCrossings = 0;
    // Without RestirParams::dispersionFlags' VCPT_DISPERSION_PATHS a path refracts at n_d (below 0: never drawn).
    path.wavelength = (params.dispersionFlags & kDispersionPaths) != 0 ? 0.0 : -1.0;
    path.causticWavelength = 0.0;
    path.pendingSpectral = float3(1.0);
    path.glassEntry = float3(0.0);
    path.causticFirst = origin;
    path.bounces = 0;
    path.depth = 1;
    path.direction = direction;
    path.firstTint = float3(1.0);
    path.firstChance = 1.0;
    // A bounce hit on thin glass (the shared BSDF ray stops at panes): the first panes' choices, made here.
    if (params.thinGlass != 0 && bounce.hit) {
        const SceneTables scene = sceneTables(params);
        const GpuInstance instance = params.instances[bounce.instance];
        PathHit first;
        first.hit = true;
        first.instance = bounce.instance;
        first.geometry = instance.firstGeometry + bounce.localGeometry;
        first.primitive = bounce.primitive;
        first.barycentrics = bounce.barycentrics;
        first.distance = bounce.distance;
        const PaneWalk walk = walkPanes(scene, first, direction, kMipZero,
                                        restirRaySeed(pixelSeed, params.frameIndex, indirectRaySegment(0)), true);
        path.hit = pathHit(params, walk.hit);
        path.hit.hit = path.hit.hit && !walk.blocked;
        path.firstTint = walk.tint;
        path.firstChance = walk.chance;
        path.previousPdf *= walk.chance;
    }
    return path;
}

bool stepIndirect<let firstVertexOnly : bool, let caustics : bool>(RestirParams* params, inout IndirectPath path) {
    const SceneTables scene = sceneTables(params);
    const LightSelection selection = lightSelection(params);
    const bool caching = params.cacheOn != 0 && params.cacheTermination != 0;
    if (!path.hit.hit) {
        return true; // no environment in the real-time mode
    }
    // The vertex's metallic-roughness texture at the LOD of the path's footprint so far (Bekaert's spread with this
    // segment's), times RestirParams::pathTextureFootprint (0: mip 0, as the reference reads it; decision 0142): a
    // bounce ray's density spreads the paths through a pixel over that footprint, so a mip that averages a little of
    // it reads far fewer texels than mip 0's scattered ones. A delta or near-mirror chain keeps a footprint near
    // zero, and with it mip 0. Base color and normal map stay at mip 0, and emission (invariant 5).
    // Source: Akenine-Möller, Crassin, Boksansky, Belcour, Panteleev and Wright, "Improved Shader and Texture Level
    // of Detail Using Ray Cones", JCGT 10(1), 2021, §4 (a path vertex's cone widened by its BSDF's spread, and
    // underestimated inside a path tracer); NVIDIA RTXPT's ComputeRayConeSpreadAngleExpansionByScatterPDF (the spread
    // from the sampled direction's density, structure only, decision 0030).
    const float coneWidth =
        params.pathTextureFootprint *
        (path.spread + (path.previousDelta ? 0.0 : path.hit.distance * rsqrt(max(path.previousPdf, 1e-20))));
    const RestirSurface surface = buildPathSurface(params, path.hit, path.direction, firstVertexOnly, coneWidth);
    if (firstVertexOnly && surface.needsLayers()) {
        path.goesOn = true;
        return true;
    }
    if (path.glassInside != kOutsideGlass && !surface.glass) {
        path.throughput *= glassAbsorption(params.materials[path.glassInside],
                                           length(surface.position - path.previousPosition));
    }
    if (path.depth == 1) {
        if (path.mirrorPlane == kMirrorPending) {
            path.mirrorPlane = mirrorOfGeometry(params, path.hit.instance,
                                                params.instances[path.hit.instance].firstGeometry +
                                                    path.hit.localGeometry);
        }
        path.first.reflects = surface.reflects;
        // A receive-only point (decision 0127) has light only for a receiver that sees it sharply, so it's never
        // shared. Nor a glass point (M10 step 2): what it sends a receiver depends on the direction too sharply.
        const bool pane = hitsPane(params, scene, path.hit);
        path.first.reflects = surface.reflects && !pane;
        path.first.shareable = surface.reflects && !surface.receiveOnly && !surface.glass && !pane &&
                          surface.bsdf.narrowAlpha() >= params.giRoughAlpha;
        path.first.position = surface.position;
        path.first.geometricNormal = surface.geometricNormal;
        path.first.emission = path.throughput * surface.emission; // absorbed where the first ray ran inside glass
    }
    // Emission this ray finds, past the bounce hit's (ReSTIR's): MIS-weighted against light sampling from the
    // previous vertex, which can reach it only above that vertex's horizon.
    if (path.depth >= 2 && any(surface.emission > 0.0) && (params.indirectTerms & kIndirectTermEmission) != 0) {
        float weight = pathEmissionWeight(params, selection, path.previous, path.hit, surface.position, path.direction);
        if (path.depth == 2 && path.mirrorPlane < kMirrorPending) {
            const GpuInstance instance = params.instances[path.hit.instance];
            weight *= mirrorPathWeight(
                params, path.mirrorPlane, path.origin, path.causticHorizon, path.firstPdf,
                emitterOfHit(instance, params.geometries[instance.firstGeometry + path.hit.localGeometry],
                             path.hit.primitive, path.hit.barycentrics),
                surface.position);
        }
        if (caustics && path.causticChain) {
            const GpuInstance instance = params.instances[path.hit.instance];
            const uint emitter =
                emitterOfHit(instance, params.geometries[instance.firstGeometry + path.hit.localGeometry],
                             path.hit.primitive, path.hit.barycentrics);
            // With the radiance cache's caustic cells, theirs alone where the receiver's cell is readable
            // (decision 0176: causticReceiver says it is).
            weight *= params.causticMnee == kCausticsCache
                          ? 0.0
                          : causticPathWeight(params, path.origin, offsetRayOrigin(path.origin, path.causticGeometric),
                                              path.causticGeometric, path.causticHorizon, path.firstPdf, path.causticFirst, emitter,
                                              surface.position, path.causticWavelength);
        }
        path.radiance += path.throughput * chainSpectral(params, path) * surface.emission * weight;
    }
    // A pane that reflected the ray (nextPathHit's choice, M10 step 3): a delta vertex in the mirror direction about
    // its shading normal, weight 1 (r' over the choice's probability r'), as the reference's. It never ends in the
    // cache, and counts toward no bounce limit, as a near-mirror's doesn't.
    if (hitsPane(params, scene, path.hit)) {
        if (path.depth >= kIndirectMaxDepth) {
            path.end = kEndLimit;
            return true;
        }
        if (firstVertexOnly) {
            path.goesOn = true;
            path.end = kEndGlassStop;
            return true;
        }
        const GpuInstance instance = params.instances[path.hit.instance];
        const GpuGeometry geometry = params.geometries[instance.firstGeometry + path.hit.localGeometry];
        const SurfaceHit paneSurface =
            reconstructSurface(geometry, instance.objectToWorld, path.hit.primitive, path.hit.barycentrics);
        const PaneCrossing pane =
            paneCrossing(params.materials[geometry.material], paneSurface, path.direction, kMipZero);
        const float3 reflected = reflect(path.direction, pane.normal);
        if (dot(reflected, pane.geometricNormal) <= 0.0) {
            return true;
        }
        path.direction = reflected;
        path.previous = pathVertex(surface, reflected, 0.0, true);
        path.previous.cameraChain = path.cameraChain;
        path.previousPosition = paneSurface.position;
        path.previousPdf = 0.0;
        path.previousDelta = true;
        path.hit = nextPathHit(params, scene, path, offsetRayOrigin(paneSurface.position, pane.geometricNormal),
                               restirRaySeed(path.pixelSeed, params.frameIndex, indirectRaySegment(path.depth)));
        path.depth += 1;
        return false;
    }
    // A glass vertex (M10 step 2, stage 3 part 1): the reference's rules through glassPathStep. It never ends in the
    // cache (its light depends on the direction too sharply for a cell) and counts toward no bounce limit, as a
    // near-mirror's doesn't, so a path inside a sphere doesn't end dark; kIndirectMaxDepth bounds it.
    if (surface.glass) {
        if (path.depth >= kIndirectMaxDepth) {
            path.end = kEndLimit;
            return true;
        }
        if (firstVertexOnly) {
            path.goesOn = true;
            path.end = kEndGlassStop;
            return true;
        }
        const float3 segment = surface.position - path.previousPosition;
        path.spread += path.previousDelta ? 0.0
                                : sqrt(dot(segment, segment) /
                                       max(path.previousPdf * abs(dot(path.direction, surface.geometricNormal)), 1e-20));
        const float4 lightU = restirSample(path.pixelSeed, indirectLightGroup(path.depth), params.frameIndex);
        RestirSurface glassSurface = surface;
        const bool chooses = path.wavelength == 0.0;
        const float3 spectral = disperseAtGlass(
            params, glassSurface, path.wavelength,
            restirNoise3(params, path.pixelSeed, path.noisePixel, kWavelengthNoiseGroup, params.frameIndex).x);
        if (chooses && path.wavelength != 0.0) {
            if ((params.dispersionFlags & kDispersionSlabs) != 0 && surface.glassOutside) {
                path.pendingSpectral = spectral; // until the path leaves this object
                path.glassEntry = path.direction;
            } else if ((params.dispersionFlags & kDispersionBroad) != 0) {
                path.throughput *= spectral;
            }
        }
        const GlassStep step = glassPathStep(
            params, scene, selection, glassSurface, path.previousPosition,
            restirNoise3(params, path.pixelSeed, path.noisePixel, indirectLightGroup(path.depth), params.frameIndex),
            restirRaySeed(path.pixelSeed, params.frameIndex, indirectShadowSegment(path.depth)),
            restirNoise3(params, path.pixelSeed, path.noisePixel, indirectBsdfGroup(path.depth), params.frameIndex));
        if ((params.indirectTerms & (path.depth == 1 ? kIndirectTermFirstLight : kIndirectTermLaterLight)) != 0) {
            path.radiance += path.throughput * path.pendingSpectral * chainSpectral(params, path) * step.light;
        }
        if (!step.valid) {
            return true;
        }
        path.causticWavelength = path.wavelength;
        // Reflected at the face that chose the wavelength: the path never entered, so its weight joins the throughput
        // here (no exit would decide it, and a later object's would).
        if (chooses && any(path.pendingSpectral != float3(1.0)) && surface.glassOutside &&
            dot(step.direction, surface.geometricNormal) >= 0.0) {
            if ((params.dispersionFlags & kDispersionBroad) != 0) {
                path.throughput *= path.pendingSpectral;
            }
            path.pendingSpectral = float3(1.0);
        }
        // Leaving the glass: the wavelength's weight joins the throughput, or along the entering direction drops.
        if (any(path.pendingSpectral != float3(1.0)) && !surface.glassOutside &&
            dot(step.direction, surface.geometricNormal) < 0.0) {
            if (dot(step.direction, path.glassEntry) >= kSlabExitCosine) {
                path.wavelength = 0.0;
            } else if ((params.dispersionFlags & kDispersionBroad) != 0) {
                path.throughput *= path.pendingSpectral;
            }
            path.pendingSpectral = float3(1.0);
        }
        path.seen = path.seen && step.delta;
        path.sharp = path.sharp && path.seen;
        if (caustics) {
            path.causticCrossings += 1;
            path.causticFirst = path.causticCrossings == 1 ? surface.position : path.causticFirst;
            path.causticChain = path.causticChain && step.delta && dot(step.direction, surface.geometricNormal) < 0.0 &&
                           path.causticCrossings <= kCausticVertices;
        }
        path.direction = step.direction;
        path.glassInside = leavesInside(surface, step.direction) ? surface.glassMaterial : kOutsideGlass;
        path.throughput *= step.weight;
        path.etaScale *= step.etaScale;
        path.previous = step.vertex;
        path.cameraChain = path.cameraChain && step.delta;
        path.previous.cameraChain = path.cameraChain;
        path.previousPosition = surface.position;
        path.previousPdf = step.pdf;
        path.previousDelta = step.delta;
        const float3 pathThroughput = path.firstWeight * path.throughput * path.etaScale;
        const float largest = max(pathThroughput.x, max(pathThroughput.y, pathThroughput.z));
        if (largest < 1.0) {
            const float q = max(0.0, 1.0 - largest);
            if (lightU.w < q) {
                return true;
            }
            path.throughput /= 1.0 - q;
        }
        path.hit = nextPathHit(params, scene, path, step.rayOrigin,
                               restirRaySeed(path.pixelSeed, params.frameIndex, indirectRaySegment(path.depth)));
        path.depth += 1;
        return false;
    }
    path.causticChain = false;
    if (!surface.reflects) {
        return true;
    }
    // A receive-only surface (decision 0127: a light fixture's model, whose light-only quad lights the scene)
    // reflects light only toward the camera: unless the camera sees it here through sharp bounces, the path ends with
    // its emission alone. Its lens, a diffuse placeholder centimeters from the quad, otherwise lit the room a second
    // time through rare BSDF hits, the metal's reflections' fireflies (decision 0127's measurement).
    if (surface.receiveOnly && !path.seen) {
        return true;
    }
    // A delta sample adds nothing: its density is infinite (Bekaert et al.'s specular vertices).
    const float3 segment = surface.position - path.previousPosition;
    path.spread += path.previousDelta ? 0.0
                            : sqrt(dot(segment, segment) /
                                   max(path.previousPdf * abs(dot(path.direction, surface.geometricNormal)), 1e-20));
    const bool rough =
        caching ? cacheRoughEnough(params, surface) : surface.bsdf.narrowAlpha() >= params.cacheTerminationAlpha;
    path.bounces += !caching || rough || params.cacheGlossyVerticesFree == 0 ? 1u : 0u;
    // The vertex decision 0115 keeps the path alive at: a rough surface the camera sees sharply, as an image in
    // the metal. Its bounce isn't rouletted (below).
    const bool seenSharply = caching && path.sharp && rough;
    // A near-mirror can't read the cache (pathCacheLight), so at the glossy cap it passes the path on to the next
    // vertex instead of ending it dark, up to the reference's depth (kIndirectMaxDepth). Between a mirror and a
    // glossy wall the vertices alternate, and the cap's parity decided whether the path ended on the mirror and
    // lost the rest: mirror_corridor seen through primary surface replacement read 9% dark (decision 0096).
    const bool nearMirror = surface.bsdf.alpha < kNearMirrorAlpha;
    const bool limit = path.bounces > params.indirectBounces ||
                       (caching && path.depth > VCPT_CACHE_GLOSSY_VERTICES && !nearMirror) ||
                       path.depth >= kIndirectMaxDepth;
    float3 cached;
    if ((limit || (rough && !path.sharp && path.spread >= surfaceCacheCellSize(params, surface))) &&
        pathCacheLight(params, surface, path.spread, cached)) {
        if ((params.indirectTerms &
             (path.depth == 1 ? kIndirectTermFirstCache : kIndirectTermLaterCache)) != 0) {
            path.radiance += path.throughput * cached;
        }
        path.end = kEndCacheFirst + path.depth - 1;
        return true;
    }
    // A cell that can't be read yet (no entry, or too few samples) doesn't end the path: it goes on to the next vertex
    // and tries there, up to the reference's depth, as a near-mirror's does. Ending here lost all the light past this
    // vertex, so a view's light hung on its cells being warm: dark while they warm up, and darker the smaller they are.
    if (limit && (!caching || path.depth >= kIndirectMaxDepth)) {
        path.end = kEndLimit;
        return true;
    }
    if (firstVertexOnly) {
        path.goesOn = true;
        return true;
    }
    const float4 lightU = restirSample(path.pixelSeed, indirectLightGroup(path.depth), params.frameIndex);
    const float3 lightPoint = restirNoise3(params, path.pixelSeed, path.noisePixel, indirectLightGroup(path.depth), params.frameIndex);
    const float3 lightSample = pathLightSample(
        params, scene, selection, surface, lightPoint,
        restirRaySeed(path.pixelSeed, params.frameIndex, indirectShadowSegment(path.depth)));
    if ((params.indirectTerms & (path.depth == 1 ? kIndirectTermFirstLight : kIndirectTermLaterLight)) != 0) {
        path.radiance += path.throughput * lightSample;
    }
    if (path.seen && (params.indirectTerms & kIndirectTermEmission) != 0) {
        path.radiance += path.throughput * coatLightOnly(params, scene, surface, path.pixelSeed);
    }

    // The next direction, by the BSDF. Below the geometric surface the path ends (plan: Normal mapping).
    const float3 bsdfU = restirNoise3(params, path.pixelSeed, path.noisePixel, indirectBsdfGroup(path.depth), params.frameIndex);
    const BsdfSample next = surface.bsdf.sample(surface.woLocal, bsdfU);
    if (!next.valid) {
        return true;
    }
    path.seen = path.seen && sharpBounce(surface, next, bsdfU);
    path.sharp = path.sharp && path.seen;
    path.direction = surface.frame.toWorld(next.wi);
    if (dot(path.direction, surface.geometricNormal) <= 0.0) {
        return true;
    }
    path.throughput *= next.weight;
    // The first bounce past dispersive glass that isn't a delta (decision 0214): what the path finds from here is light
    // the glass refracted from a broad source, whose colors cancel over wavelengths, so the wavelength ends (n_d
    // onward) and with it chainSpectral's weight. One wavelength's saturated color there was a colored blotch where few
    // paths reached. Off a smooth mirror the direction still follows the wavelength, so its weight stays.
    if ((params.dispersionFlags & kDispersionBroad) == 0 && path.wavelength > 0.0 && !next.delta) {
        path.wavelength = -1.0;
    }
    path.previous = pathVertex(surface, path.direction, next.pdf, next.delta);
    path.cameraChain = path.cameraChain && next.delta;
    path.previous.cameraChain = path.cameraChain;
    path.previous.findsLightOnly = !next.delta && pathFindsLightOnly(params, surface);
    path.previousPosition = surface.position;
    path.previousPdf = next.pdf;
    path.previousDelta = next.delta;

    // Russian roulette on the whole path's throughput, from the primary hit on, as the reference's from its second
    // vertex: survive with its largest component.
    // Source: pbrt-v4, VolPathIntegrator::Li (rrBeta.MaxComponentValue() < 1 && depth > 1).
    // Not at a rough vertex the camera sees sharply (decision 0125): the path ends in the cache a vertex on, so
    // roulette saved one ray there and left most of the reflection's pixels black, the rest brighter by 1 / (1 − q)
    // (the Backrooms' metal cube: survival 0.46, the metal's reflectance times the ceiling's albedo, so the median
    // pixel of its reflection was black). The camera sees that vertex as it sees a primary hit, whose bounce isn't
    // rouletted either, and nothing between averages the pixels: the denoiser leaves near-mirrors sharp.
    const float3 pathThroughput = path.firstWeight * path.throughput * path.etaScale;
    const float largest = max(pathThroughput.x, max(pathThroughput.y, pathThroughput.z));
    if (largest < 1.0 && !seenSharply) {
        const float q = max(0.0, 1.0 - largest);
        if (lightU.w < q) {
            return true;
        }
        path.throughput /= 1.0 - q;
    }
    path.hit = nextPathHit(params, scene, path, surface.rayOrigin,
                           restirRaySeed(path.pixelSeed, params.frameIndex, indirectRaySegment(path.depth)));
    // The light-only emitters the ray passed through (decision 0126), emission as any the ray finds.
    if (path.previous.findsLightOnly && (params.indirectTerms & kIndirectTermEmission) != 0) {
        path.radiance += path.throughput *
                    pathLightOnlyEmission(params, scene, selection, path.previous, path.direction, path.hit.distance);
    }
    path.depth += 1;
    return false;
}

// The wavelength's weight on light the path finds now (decision 0214): without VCPT_DISPERSION_BROAD, a weight
// committed at the glass is recomputed here (responseWavelengthWeight) while the path's wavelength lasts, which is until
// its first bounce past the glass that isn't a delta; 1 otherwise (with it, the throughput holds the weight).
float3 chainSpectral(RestirParams* params, IndirectPath path) {
    if ((params.dispersionFlags & kDispersionBroad) != 0 || !(path.wavelength > 0.0) ||
        any(path.pendingSpectral != float3(1.0))) {
        return float3(1.0);
    }
    return responseWavelengthWeight(path.wavelength);
}

float3 indirectRadiance(IndirectPath path) {
    return all(isfinite(path.radiance)) ? path.radiance : float3(0.0);
}

float3 traceIndirect<let firstVertexOnly : bool, let caustics : bool>(RestirParams* params, PrimaryHit bounce, float3 origin,
                                                                     float3 direction, float3 firstWeight, float firstPdf,
                                                                     bool firstDelta, bool firstSharp, float firstEtaScale,
                                                                     bool causticReceiver, float3 causticHorizon,
                                                                     float3 causticGeometric, uint pixelSeed,
                                                                     uint2 noisePixel, out uint end,
                                                                     out PathFirstVertex first, out bool goesOn,
                                                                     bool undispersed = false,
                                                                     float leftoverWavelength = 0.0,
                                                                     uint startsInside = kOutsideGlass) {
    IndirectPath path = startIndirect<caustics>(params, bounce, origin, direction, firstWeight, firstPdf, firstDelta,
                                                firstSharp, firstEtaScale, causticReceiver, causticHorizon,
                                                causticGeometric, pixelSeed, noisePixel);
    path.glassInside = startsInside;
    if (undispersed) {
        // A wavelength below 0 refracts at n_d (core.Spectral's dispersedIor) and is never drawn again: the glass's
        // leftover light, added undenoised, stays uncolored (decision 0201's choice; decision 0205). With the leftover
        // light's own wavelength (decision 0225) it refracts there, and chainSpectral weighs what it finds, as a path's.
        path.wavelength = leftoverWavelength > 0.0 ? leftoverWavelength : -1.0;
    }
    [loop]
    while (!stepIndirect<firstVertexOnly, caustics>(params, path)) {
    }
    end = path.end;
    first = path.first;
    first.emission *= path.firstTint; // the panes before the first hit tint its own light as they do the rest
    goesOn = path.goesOn;
    return indirectRadiance(path) * path.firstTint;
}

// ReSTIR GI's initial sample (the design notes): the bounce hit `first`, found from the primary surface's
// point `origin` along a direction of solid-angle density `pdf`, and the light `incoming` the path brought back through
// it. Its contribution weight is 1 / p_A, the density converted to area measure on the hit (invariant 2's relation), so
// that shading f L G W gives back the path's f L cos θ / p exactly.
GiReservoir initialGiSample(float3 origin, PathFirstVertex first, float3 incoming, float pdf) {
    GiReservoir reservoir = emptyGiReservoir();
    if (!first.reflects && !any(incoming > 0.0)) {
        return reservoir;
    }
    reservoir.position = first.position;
    reservoir.normal = first.geometricNormal;
    reservoir.radiance = incoming;
    reservoir.rough = first.shareable;
    const float areaPdf = solidAngleToAreaPdf(pdf, origin, first.position, first.geometricNormal);
    reservoir.valid = areaPdf > 0.0 && any(incoming > 0.0);
    reservoir.contributionWeight = reservoir.valid ? 1.0 / areaPdf : 0.0;
    return reservoir;
}

// Whether the light the camera's hit `surface` receives through two smooth glass faces is shared with the indirect
// path's first bounce (traceIndirect's causticReceiver): by MIS with manifold samples on any rough surface, or with the
// radiance cache's caustic cells where the surface's cell is readable (decision 0176), whose light it is there.
bool causticReceiver(RestirParams* params, RestirSurface surface) {
    if (params.causticMnee == kCausticsCache) {
        return causticCacheOwns(params, surface);
    }
    return params.causticMnee != 0 && !surface.glass;
}

// One traced pixel's indirect work between its start and its outputs: indirectThread's halves, apart so that the
// continuation can step many pixels' paths a vertex at a time (continueListed).
struct IndirectThreadWork {
    uint2 thread;
    uint2 pixel;
    bool traced;          // a path runs: the surface reflects, 7a's ray hit, and its direction is valid
    bool needsLayers;     // the camera's surface's (RestirSurface::needsLayers)
    bool giCount;         // the pixel holds a GI sample (count 1): a reflecting surface, not glass
    bool giSample;        // the path's first vertex becomes it
    bool delta;           // 7a's direction is a delta lobe's
    float pdf;            // and its solid-angle density
    float hitDistance;    // the bounce ray's length
    float3 direction;     // 7a's direction
    float3 normal;        // the camera's surface's shading normal
    // Everything the outputs take from the camera's surface, computed before the path: only these few values stay live
    // across its loop, not the surface (the continuation pass sat at the register file's limit with it).
    float3 diffuseFactor;
    float3 specularFactor;
    float3 diffuseAlbedo;
    float3 specularAlbedo;
    IndirectPath path;
};

// A thin glass pane the camera sees first and the replacement didn't pass (M10 step 3: replacement off): a delta vertex,
// as the reference's. The slab's choice reflects the ray with probability r', weight 1, or passes it straight on with
// t', weight the tint. ReSTIR DI has nothing there (the pane's material has no diffuse part and a delta coat, and 7a's
// BSDF ray left by that coat), so this path carries all of the pane's light, the emission it finds included, as through
// any delta lobe (invariant 1). Its first ray is traced here, 7a's being the coat's.
IndirectThreadWork beginPaneThread<let caustics : bool>(RestirParams* params, IndirectThreadWork work, PrimaryHit cameraHit,
                                                         uint pixelIndex, uint pixelSeed, uint2 noisePixel) {
    const SceneTables scene = sceneTables(params);
    const GpuInstance instance = params.instances[cameraHit.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + cameraHit.localGeometry];
    const SurfaceHit paneSurface =
        reconstructSurface(geometry, instance.objectToWorld, cameraHit.primitive, cameraHit.barycentrics);
    const float3 incident = safeNormalize(paneSurface.position - pixelView(params, pixelIndex).eye, float3(0.0, 0.0, -1.0));
    const PaneCrossing pane = paneCrossing(params.materials[geometry.material], paneSurface, incident, kMipZero);
    const float u = restirNoise3(params, pixelSeed, work.pixel, 1, params.frameIndex).x;
    const bool reflects = u < pane.slab.reflectance;
    const float3 direction = reflects ? reflect(incident, pane.normal) : incident;
    const float3 side = reflects ? pane.geometricNormal : -pane.geometricNormal;
    if (reflects && dot(direction, pane.geometricNormal) <= 0.0) {
        return work;
    }
    const float3 weight = reflects ? float3(1.0) : pane.tint;
    const float chance = reflects ? pane.slab.reflectance : pane.slab.transmittance;
    const PrimaryHit bounce =
        pathHit(params, traceClosest(scene, offsetRayOrigin(paneSurface.position, side), direction, kMipZero,
                                     restirRaySeed(pixelSeed, params.frameIndex, kBsdfCandidateSegment)));
    work.traced = true;
    work.giCount = false;
    work.delta = true;
    work.pdf = chance;
    work.hitDistance = bounce.distance;
    work.direction = direction;
    work.normal = pane.normal;
    // All specular, its albedo 1, as clear glass's (buildSurface): the denoiser's demodulation leaves it as it is.
    work.specularFactor = weight;
    work.specularAlbedo = float3(1.0);
    work.path = startIndirect<caustics>(params, bounce, paneSurface.position, direction, weight, chance, true, true, 1.0,
                                        false, side, side, pixelSeed, noisePixel);
    return work;
}

// The pixel's camera surface and 7a's direction from the same decisions (passes.RestirCandidates' BSDF ray), with its
// lobes' shares, and its path set up at the bounce hit.
IndirectThreadWork beginIndirectThread<let caustics : bool>(RestirParams* params, uint2 thread, uint2 pixel) {
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const RestirSurface surface = loadSurface(params, pixelIndex);
    const PrimaryHit bounce = decodePrimaryHit(params.bounceHits[pixelIndex]);
    IndirectThreadWork work;
    work.thread = thread;
    work.pixel = pixel;
    work.traced = false;
    work.needsLayers = surface.needsLayers();
    work.giCount = surface.reflects && !surface.glass;
    work.giSample = false;
    work.delta = false;
    work.pdf = 0.0;
    work.hitDistance = 0.0;
    work.direction = float3(0.0, 0.0, 1.0);
    work.normal = float3(0.0, 0.0, 1.0);
    work.diffuseFactor = float3(0.0);
    work.specularFactor = float3(0.0);
    work.diffuseAlbedo = float3(0.0);
    work.specularAlbedo = float3(0.0);
    // Blue noise over the image the denoiser filters: the traced pixels, at half resolution the threads' grid.
    const uint2 noisePixel = params.indirectResolution == kIndirectFull ? pixel : thread;
    const uint pixelSeed = restirPixelSeed(params, pixel);
    work.path = startIndirect<caustics>(params, bounce, surface.position, work.direction, float3(0.0), 0.0, false,
                                        false, 1.0, false, float3(0.0), float3(0.0), pixelSeed, noisePixel);
    if (params.thinGlass != 0 && surface.reflects) {
        const PrimaryHit cameraHit = decodePrimaryHit(params.hits[pixelIndex]);
        if (isPane(sceneTables(params), params.instances[cameraHit.instance].firstGeometry + cameraHit.localGeometry)) {
            return beginPaneThread<caustics>(params, work, cameraHit, pixelIndex, pixelSeed, noisePixel);
        }
    }
    if (!surface.reflects || !bounce.hit) {
        return work;
    }
    const float3 u = restirNoise3(params, pixelSeed, pixel, 1, params.frameIndex);
    BsdfSample sample;
    float3 direction;
    float firstEtaScale = 1.0;
    bool firstSharp;
    if (surface.glass) {
        // The camera's hit on glass (M10 step 2, stage 3 part 2): the glass's direction on either side
        // (glassDirection), as 7a traced it; sharp only where it's a delta, as at path vertices.
        const GlassStep step = glassDirection(params, surface, u);
        sample.wi = float3(0.0, 0.0, 1.0);
        sample.weight = float3(step.weight);
        sample.pdf = step.pdf;
        sample.valid = step.valid;
        sample.delta = step.delta;
        direction = step.direction;
        firstEtaScale = step.etaScale;
        firstSharp = step.delta;
    } else {
        sample = surface.bsdf.sample(surface.woLocal, u);
        direction = surface.frame.toWorld(sample.wi);
        sample.valid = sample.valid && dot(direction, surface.geometricNormal) > 0.0;
        firstSharp = sharpBounce(surface, sample, u);
    }
    if (!sample.valid) {
        return work;
    }
    work.traced = true;
    // A delta lobe's light and the glass's are all specular (finishIndirectThread).
    work.specularFactor = sample.weight;
    if (!sample.delta && !surface.glass) {
        const BsdfLobes lobes = surface.bsdf.evalLobes(sample.wi, surface.view);
        work.diffuseFactor = lobes.diffuse * (sample.wi.z / sample.pdf);
        work.specularFactor = lobes.specular * (sample.wi.z / sample.pdf);
    }
    const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
    work.diffuseAlbedo = albedos.diffuse;
    work.specularAlbedo = albedos.specular;
    work.normal = surface.frame.normal;
    // A delta sample offers ReSTIR GI nothing to reconnect to (f has no delta part), so the GI sample stays empty and GI
    // resamples the non-delta part, unbiased with its density. Glass keeps this path's light (passes.RestirGiShade) and
    // offers none.
    work.giSample = params.giOn != 0 && !sample.delta && !surface.glass;
    work.delta = sample.delta;
    work.pdf = sample.pdf;
    work.hitDistance = bounce.distance;
    work.direction = direction;
    work.path = startIndirect<caustics>(params, bounce, surface.position, direction, sample.weight, sample.pdf,
                                        sample.delta, firstSharp, firstEtaScale,
                                        causticReceiver(params, surface) && !sample.delta, surface.horizonNormal,
                                        surface.geometricNormal, pixelSeed, noisePixel);
    if (surface.glass && leavesInside(surface, direction)) {
        work.path.glassInside = surface.glassMaterial; // the camera's hit on glass sent the path into its body
    }
    if (!surfaceDisperses(params, surface)) {
        work.path.wavelength = -1.0; // n_d from here on (decision 0212)
    }
    // Where the surface took a mirror sample (passes.MirrorLight's conditions), its bounce into a flat mirror shares it.
    if (params.mirrorNee != 0 && params.mirrorPlaneCount != 0 && surface.reflects && !surface.glass && !sample.delta) {
        work.path.mirrorPlane = kMirrorPending;
    }
    return work;
}

// The pixel's outputs from its finished path (none where it traced none).
void finishIndirectThread(RestirParams* params, IndirectThreadWork work) {
    const uint2 thread = work.thread;
    const uint2 pixel = work.pixel;
    float3 diffuse = float3(0.0);
    float3 specular = float3(0.0);
    float3 diffuseDemodulated = float3(0.0);
    float3 specularDemodulated = float3(0.0);
    float hitDistance = 0.0;
    float3 diffuseDirection = float3(0.0); // the diffuse light's irradiance vector (decision 0091)
    float3 endColor = float3(0.0);
    GiReservoir gi = emptyGiReservoir();
    if (work.traced) {
        const float3 incoming = indirectRadiance(work.path);
        const PathFirstVertex first = work.path.first;
        if (work.giSample) {
            gi = initialGiSample(work.path.origin, first, incoming, work.pdf * work.path.firstChance);
            gi.cacheEnd = work.path.end == kEndCacheFirst;
        }
        endColor = indirectEndColor(work.path.end);
        // Through a delta lobe (decision 0096) the bounce hit's emission is the indirect path's, whole: ReSTIR DI can't
        // hold a delta sample (invariant 1). The glass's light is all specular (its albedo 1: buildSurface).
        diffuse = work.diffuseFactor * incoming * work.path.firstTint;
        specular = work.specularFactor * (work.delta ? incoming + first.emission : incoming) * work.path.firstTint;
        diffuseDemodulated = demodulate(diffuse, work.diffuseAlbedo);
        specularDemodulated = demodulate(specular, work.specularAlbedo);
        hitDistance = work.hitDistance;
        if (params.denoise.normalDetail != 0) {
            diffuseDirection = irradianceVector(diffuseDemodulated, work.direction, work.normal);
        }
    }
    if (params.view == kRealtimeViewIndirectEnds) {
        if (params.indirectResolution == kIndirectFull) {
            gStorageImages[params.output][pixel] = float4(endColor, 1.0);
        } else {
            for (uint i = 0; i < 4; ++i) {
                const uint2 blockPixel = 2 * thread + uint2(i & 1u, i >> 1);
                if (all(blockPixel < params.size)) {
                    gStorageImages[params.output][blockPixel] = float4(endColor, 1.0);
                }
            }
        }
    }
    const uint2 target = params.indirectResolution == kIndirectFull ? pixel : thread;
    if (params.giOn != 0) {
        // A pixel without a reflecting surface has no sample (M = 0), as ReSTIR DI's candidates: its hit record names no
        // instance, so the temporal pass mustn't look for its history. Nor glass, which takes no part in GI's reuse.
        gi.count = work.giCount ? 1 : 0;
        storeGiReservoir(params.giSamples, giTracedIndex(params, target), gi);
    }
    gStorageImages[params.indirectDiffuse][target] = float4(diffuseDemodulated, 1.0);
    if (params.denoise.normalDetail != 0) {
        gStorageImages[params.denoise.indirectDirection][target] = float4(diffuseDirection, 0.0);
    }
    gStorageImages[params.indirectSpecular][target] = float4(specularDemodulated, hitDistance);
    if (params.indirect == 0) {
        return; // no composite wanted (RealtimeSettings::lightComposites)
    }
    const float4 sum = float4(diffuse + specular, 1.0);
    if (params.indirectResolution == kIndirectFull) {
        gStorageImages[params.indirect][pixel] = sum;
        return;
    }
    for (uint i = 0; i < 4; ++i) {
        const uint2 blockPixel = 2 * thread + uint2(i & 1u, i >> 1);
        if (all(blockPixel < params.size)) {
            gStorageImages[params.indirect][blockPixel] = sum;
        }
    }
}

// One traced pixel's path and its outputs. Not kGoesOnNot if `firstVertexOnly` stopped it short, at its first vertex or
// at a surface whose layers the pipeline has no code for (decision 0250): it wrote nothing,
// and continuePaths takes the thread from the start.
uint indirectThread<let firstVertexOnly : bool, let caustics : bool>(RestirParams* params, uint2 thread, uint2 pixel) {
    IndirectThreadWork work = beginIndirectThread<caustics>(params, thread, pixel);
    if (firstVertexOnly && work.needsLayers) {
        return kGoesOn;
    }
    if (work.traced) {
        [loop]
        while (!stepIndirect<firstVertexOnly, caustics>(params, work.path)) {
        }
        if (work.path.goesOn) {
            return work.path.end == kEndGlassStop ? kGoesOnGlass : kGoesOn;
        }
    }
    finishIndirectThread(params, work);
    return kGoesOnNot;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 thread = indirectTiledThread(params, threadId.xy, kIndirectTileWidth);
    uint2 pixel;
    if (!indirectThreadPixel(params, thread, pixel)) {
        return;
    }
    // Paths whose bounce hit is glass go on in a list of their own: in a continuation warp the lanes wait for the
    // longest path, and with glass's paths mixed in among the rest (17% of them in the Backrooms' glass room) every
    // warp ran as long as a path through glass.
    const uint goesOn = indirectThread<true, false>(params, thread, pixel);
    if (goesOn == kGoesOnGlass) {
        listContinuationFromTop(params, kContinuationIndirectGlass, thread);
    } else if (goesOn == kGoesOn) {
        listContinuation(params, kContinuationIndirect, thread);
    }
}

// A glass leftover path's light past what its delta bounce finds directly, at most RestirParams::glassReflectionLimit
// in exposed luminance (0: off), as the denoiser's fixed firefly clamp (passes.DenoiseInput) but for light that is
// added undenoised.
float3 clampGlassLight(RestirParams* params, float3 light) {
    const float exposed = signalLevel(light) * params.exposure;
    const float limit = params.glassReflectionLimit;
    return limit > 0.0 && exposed > limit ? light * (limit / exposed) : light;
}

// A path glassReflections traces from a glass face: its first ray's hit, and what traceIndirect takes with it. One
// call site traces both of the pass's paths: each inlined copy of traceIndirect made the pipeline seconds slower to
// create under the validation layers, in every GPU test case (2026-12-02).
struct GlassPathStart {
    bool valid;
    PrimaryHit bounce;
    float3 position;  // the glass face's
    float3 direction;
    float3 weight;    // the path's first weight, its branch's (a color past tinted glass)
    float etaScale;   // GlassStep::etaScale
    bool clamped;     // its light past the delta bounce at most RestirParams::glassReflectionLimit
    uint pixelSeed;
    float wavelength; // above 0: the leftover light's wavelength (decision 0225), which the path keeps and weighs
    uint glassInside; // the solid glass the first ray runs inside, or kOutsideGlass (IndirectPath::glassInside)
};

GlassPathStart noGlassPath() {
    GlassPathStart path;
    path.valid = false;
    path.bounce = decodePrimaryHit(encodePrimaryMiss());
    path.position = float3(0.0);
    path.direction = float3(0.0, 0.0, 1.0);
    path.weight = 0.0;
    path.etaScale = 1.0;
    path.clamped = false;
    path.pixelSeed = 0;
    path.wavelength = 0.0;
    path.glassInside = kOutsideGlass;
    return path;
}

// The path along `direction` from a glass face at `position` (its ray leaving from `origin`), its first ray traced.
GlassPathStart glassPathStart(RestirParams* params, SceneTables scene, float3 position, float3 origin, float3 direction,
                              float3 weight, float etaScale, bool clamped, uint pixelSeed) {
    GlassPathStart path = noGlassPath();
    const PathHit hit = traceClosest(scene, origin, direction, kMipZero,
                                     restirRaySeed(pixelSeed, params.frameIndex, kBsdfCandidateSegment));
    if (!hit.hit || !any(weight > 0.0)) {
        return path; // no environment in the real-time mode
    }
    const GpuInstance instance = params.instances[hit.instance];
    path.valid = true;
    path.bounce = decodePrimaryHit(encodePrimaryHit(hit.instance, hit.geometry - instance.firstGeometry, hit.primitive,
                                                    hit.barycentrics, hit.distance));
    path.position = position;
    path.direction = direction;
    path.weight = weight;
    path.etaScale = etaScale;
    path.clamped = clamped;
    path.pixelSeed = pixelSeed;
    return path;
}

// The light along a ray off smooth glass, weight `weight` (glassInnerBranch's branch, or the front face's reflection),
// deterministically: at every glass face both the reflection and the refraction are followed while their weight stays
// above kGlassTreeCutoff of the pixel's light, up to kGlassTreeRays rays, and each ray that leaves the glass brings
// back the first surface's emission (exact: the room's lights mirrored inside the glass) and its radiance cache light.
// A ray inside a ball meets its next face at the angle it met the last one, so near the critical angle both branches
// stay strong: one reflection more past the branch (enter, reflect twice, leave) showed the ceiling light as a bright
// arc along the sphere's top in glass_room, weight 0.016, which a single chain refracting out at each face lost. Near a
// ball's rim the light inside meets every face at the angle it entered at, just under the critical one, so it reflects
// many times (F about 0.9) and leaves a little at each face: each face's refraction is traced before the next
// reflection, and 24 rays follow twelve faces. Reflections first, a stack of six filled with them and dropped the light
// leaving later faces (a lobe of the ceiling light along the sphere's rim in glass_room, which the reference and the
// path both show).
static const uint kGlassTreeRays = 24;
static const uint kGlassTreeStack = 6;
static const float kGlassTreeCutoff = 1e-3;

// Whether glassFrontLight takes the light of a surface smooth glass mirrors: any but receive-only surfaces, whose light
// sample is glassTreeToCache's own, and a one-sided surface's back, which reflects nothing and has no BSDF.
bool glassFrontGathers(RestirSurface surface) {
    return surface.reflects && !surface.glass && !surface.receiveOnly;
}

// A path ray's hit as the surface builders take it.
PrimaryHit pathPrimaryHit(RestirParams* params, PathHit hit) {
    return decodePrimaryHit(encodePrimaryHit(hit.instance, hit.geometry - params.instances[hit.instance].firstGeometry,
                                             hit.primitive, hit.barycentrics, hit.distance));
}

// `firstDistance`: the first ray's hit distance (0 for a miss), the reflection's virtual depth past its face.
// A glass face's IOR at `wavelength` nm where its glass disperses (the leftover light's dispersion, decision 0225); 0
// leaves it at n_d.
void glassAtWavelength(RestirParams* params, inout RestirSurface surface, float wavelength) {
    if (wavelength > 0.0 && surface.glass) {
        const GpuMaterial material = params.materials[surface.glassMaterial];
        if (glassDispersion(material) > 0.0) {
            surface.glassIor = glassIor(material, wavelength);
        }
    }
}

// The glass layer's facet key (RestirParams::glassKeys, decision 0241): a hash of the planes the light crossed, face by
// face (passes.RestirCommon's glassPlaneOf). 0, for good, once a face is curved: a smooth-shaded surface bends the image
// from triangle to triangle without a seam.
static const uint kFirstFacetKey = 1;

uint facetKey(uint key, RestirSurface face) {
    return key == 0u || face.glassPlane == 0u ? 0u : max(pcgHash(key ^ face.glassPlane), 1u);
}

// `key`: the facet key so far, carried on through the faces the branch meets until it first leaves the glass (its
// brightest light, mostly); 0 keeps none.
// `startsInside`: the solid glass the first ray runs inside, or kOutsideGlass. Each ray keeps its own, so a segment that
// ends inside the body on a surface that isn't glass (the floor under a slab) is absorbed as one that ends on a face.
// `leaveFirst`: the light of the surface the first ray finds is left to glassFrontLight, but for its emission.
float3 glassTreeToCache(RestirParams* params, SceneTables scene, float3 origin, float3 direction, float3 weight,
                        uint pixelSeed, out float firstDistance, inout uint key, float wavelength = 0.0,
                        uint startsInside = kOutsideGlass, bool leaveFirst = false) {
    firstDistance = 0.0;
    bool keyed = false;
    float3 origins[kGlassTreeStack];
    float3 directions[kGlassTreeStack];
    float3 weights[kGlassTreeStack];
    uint inside[kGlassTreeStack];
    uint count = 1;
    origins[0] = origin;
    directions[0] = direction;
    weights[0] = weight;
    inside[0] = startsInside;
    const float cutoff = kGlassTreeCutoff;
    float3 light = float3(0.0);
    for (uint ray = 0; ray < kGlassTreeRays && count > 0; ++ray) {
        --count;
        const float3 o = origins[count];
        const float3 d = directions[count];
        float3 w = weights[count];
        const uint body = inside[count];
        // Through panes, dimmed by them (invariant 3); what they reflect is left out, for a tree without random draws.
        const PaneWalk walk = tracePath(
            scene, o, d, kMipZero, restirRaySeed(pixelSeed, params.frameIndex, kBsdfCandidateSegment + ray), false);
        const PathHit hit = walk.hit;
        if (!hit.hit || walk.blocked) {
            keyed = true;
            continue;
        }
        w *= walk.tint * walk.chance;
        if (ray == 0) {
            firstDistance = hit.distance;
        }
        const GpuInstance instance = params.instances[hit.instance];
        const PrimaryHit at = decodePrimaryHit(encodePrimaryHit(hit.instance, hit.geometry - instance.firstGeometry,
                                                                hit.primitive, hit.barycentrics, hit.distance));
        // Only what the cache read needs (buildSurface's endOnly); glass returns its own fields either way.
        RestirSurface surface = buildPathSurface(params, at, d, true, kMipZero);
        glassAtWavelength(params, surface, wavelength);
        keyed = keyed || !surface.glass;
        key = keyed ? key : facetKey(key, surface);
        if (!surface.glass) {
            if (body != kOutsideGlass) {
                w *= glassAbsorption(params.materials[body], hit.distance);
            }
            // The surface's own light, as the camera sees it through the glass.
            float3 cached = float3(0.0);
            if (surface.receiveOnly && params.glassTreeReceiveOnly != 0) {
                // A receive-only surface (decision 0127: a light fixture's model, lit by its light-only quad) reflects
                // toward the camera alone, and the camera sees it here through smooth glass: one light sample brings
                // its light, whole, since no ray leaves this vertex to share it (decision 0220). The cache holds none
                // of it (training paths end there), so the Backrooms' troffers mirrored in the glass came back dim or
                // black: the bay's sphere at 0.818 of the reference. Its light from other surfaces is left out: the
                // lens is centimeters from its quad, which outshines the room.
                const RestirSurface lens = buildPathSurface(params, at, d, false, kMipZero);
                const uint sampleSeed = pcgHash(pixelSeed ^ (0x3C6EF372u + ray));
                cached = pathLightResampled(params, scene, lightSelection(params), lens, sampleSeed, params.frameIndex,
                                            params.glassTreeReceiveOnly,
                                            restirRaySeed(sampleSeed, params.frameIndex, kShadowSegment + 10));
            } else if (leaveFirst && ray == 0 && glassFrontGathers(surface)) {
                cached = float3(0.0);
            } else if (!surface.reflects ||
                       !pathCacheLight(params, surface,
                                       surfaceCacheCellSize(params, surface) * float(1u << VCPT_CACHE_COARSE_LEVELS),
                                       cached)) {
                cached = float3(0.0);
            }
            light += w * (cached + surface.emission);
            continue;
        }
        if (!smoothFromRoughness(surface.glassRoughness)) {
            continue;
        }
        // From inside, the segment ran through the body: its absorption (M10 step 7).
        w *= glassArrival(params, surface, o);
        const RoughGlass glass = surfaceGlass(params, surface);
        const float eta = glass.lobe.eta;
        const float3 outward = surface.glassOutside ? surface.geometricNormal : -surface.geometricNormal;
        const float fresnel = fresnelDielectric(surface.woLocal.z, eta);
        // The reflection first onto the stack, so the refraction, which mostly leaves the glass and ends there, is
        // traced first: the stack holds two entries at a time, however long the chain of reflections inside grows.
        const float3 back = w * fresnel;
        if (max(back.x, max(back.y, back.z)) > cutoff && count < kGlassTreeStack) {
            const float3 next =
                surface.frame.toWorld(float3(-surface.woLocal.x, -surface.woLocal.y, surface.woLocal.z));
            origins[count] = offsetRayOrigin(surface.position, dot(next, outward) > 0.0 ? outward : -outward);
            directions[count] = next;
            weights[count] = back;
            inside[count] = dot(next, outward) < 0.0 ? surface.glassMaterial : kOutsideGlass;
            ++count;
        }
        float3 refractedLocal;
        float etaRatio;
        if (refractThrough(surface.woLocal, float3(0.0, 0.0, 1.0), eta, refractedLocal, etaRatio)) {
            const float3 through = w * glass.tint * ((1.0 - fresnel) / (etaRatio * etaRatio));
            if (max(through.x, max(through.y, through.z)) > cutoff && count < kGlassTreeStack) {
                const float3 next = surface.frame.toWorld(refractedLocal);
                origins[count] = offsetRayOrigin(surface.position, dot(next, outward) > 0.0 ? outward : -outward);
                directions[count] = next;
                weights[count] = through;
                inside[count] = dot(next, outward) < 0.0 ? surface.glassMaterial : kOutsideGlass;
                ++count;
            }
        }
    }
    return light;
}

// The glass faces passes.PrimaryRays' chain follows (its kGlassInterfaces), and so glassInnerBranch.
static const uint kGlassChainFaces = 64;

// The reflections inside smooth glass that primary surface replacement's refracted chain leaves (glassReflections):
// the chain retraced from the front face `surface` (refracted in, then through the body: each total internal
// reflection reflects, weight 1) to the face it leaves by, where the reflection back inside, weight the transmittance
// so far times F, is the branch. With the radiance cache the branch is followed through the glass deterministically
// (glassTreeToCache): a few rays and no noise. A full path there cost 4.7 ms at 1440p with glass on 7% of the screen
// (glass_room, 2026-12-02): a glass vertex never ends in the cache, and inside a cube total internal reflection kept
// the paths going. The cache's bias is its own (RealtimeSettings::radianceCache). Without the cache the branch
// continues as the indirect path (its glass vertices part 1's), unbiased: its start is handed back in `path`, which
// glassReflections traces with the front face's. A face that isn't glass, a rough face or a miss ends it with nothing,
// as do more faces than the replacement's chain follows (kGlassChainFaces), where that chain ends dark too (decision
// 0211). It followed four, from before decisions 0180 and 0207 raised the chain's: a gem's or a light guide's chain
// reflects inside past that, and lost its inner reflections and the objects behind it.
float3 glassInnerBranch<let tracePaths : bool>(RestirParams* params, RestirSurface surface, float eta, float3 chain,
                                               bool wantBranch,
                        uint pixelSeed, out GlassPathStart path, out float3 exitOrigin, out float3 exitDirection,
                        out float3 exitWeight, inout uint key, float wavelength = 0.0) {
    path = noGlassPath();
    exitOrigin = float3(0.0);
    exitDirection = float3(0.0, 0.0, 1.0);
    exitWeight = 0.0;
    float3 wiLocal;
    float etaRatio;
    if (!refractThrough(surface.woLocal, float3(0.0, 0.0, 1.0), eta, wiLocal, etaRatio)) {
        return float3(0.0);
    }
    float3 weight = chain * surfaceGlass(params, surface).tint *
                    ((1.0 - fresnelDielectric(surface.woLocal.z, eta)) / (etaRatio * etaRatio));
    float3 direction = surface.frame.toWorld(wiLocal);
    const float3 outward = surface.glassOutside ? surface.geometricNormal : -surface.geometricNormal;
    float3 origin = offsetRayOrigin(surface.position, dot(direction, outward) > 0.0 ? outward : -outward);
    const SceneTables scene = sceneTables(params);
    const uint faceSeed = pcgHash(pixelSeed ^ 0x68E31DA4u); // the walk's own, apart from the branch's tree
    for (uint face = 0; face < kGlassChainFaces; ++face) {
        const PathHit hit =
            traceClosest(scene, origin, direction, kMipZero, restirRaySeed(faceSeed, params.frameIndex, face));
        if (!hit.hit) {
            return float3(0.0);
        }
        const GpuInstance instance = params.instances[hit.instance];
        const PrimaryHit inner = decodePrimaryHit(encodePrimaryHit(hit.instance, hit.geometry - instance.firstGeometry,
                                                                   hit.primitive, hit.barycentrics, hit.distance));
        RestirSurface wall = buildPathSurface(params, inner, direction, false, kMipZero);
        glassAtWavelength(params, wall, wavelength);
        if (!wall.glass || !smoothFromRoughness(wall.glassRoughness)) {
            return float3(0.0);
        }
        weight *= glassArrival(params, wall, origin); // the body's absorption along the segment (M10 step 7)
        key = facetKey(key, wall);
        const RoughGlass wallGlass = surfaceGlass(params, wall);
        const float wallEta = wallGlass.lobe.eta;
        const float3 reflected = wall.frame.toWorld(float3(-wall.woLocal.x, -wall.woLocal.y, wall.woLocal.z));
        const float3 wallOutward = wall.glassOutside ? wall.geometricNormal : -wall.geometricNormal;
        const float3 reflectedOrigin =
            offsetRayOrigin(wall.position, dot(reflected, wallOutward) > 0.0 ? wallOutward : -wallOutward);
        float3 refractedLocal;
        if (refractThrough(wall.woLocal, float3(0.0, 0.0, 1.0), wallEta, refractedLocal, etaRatio)) {
            // The face the replacement's chain leaves by: where it goes on, and its reflection back inside, the branch.
            const float wallFresnel = fresnelDielectric(wall.woLocal.z, wallEta);
            exitDirection = wall.frame.toWorld(refractedLocal);
            exitOrigin = offsetRayOrigin(wall.position, dot(exitDirection, wallOutward) > 0.0 ? wallOutward : -wallOutward);
            exitWeight = weight * wallGlass.tint * ((1.0 - wallFresnel) / (etaRatio * etaRatio));
            const float3 branch = weight * wallFresnel;
            if (!wantBranch || !any(branch > 0.0)) {
                return float3(0.0);
            }
            if (!tracePaths || (params.cacheOn != 0 && params.cacheTermination != 0)) {
                float unused;
                return glassTreeToCache(params, scene, reflectedOrigin, reflected, branch, pixelSeed, unused, key,
                                        wavelength, wall.glassMaterial);
            }
            // Inside the glass: the entering crossing's (η_i / η_o)² for Russian roulette (GlassStep::etaScale).
            // Unclamped: the path is the unbiased fallback, and every vertex inside the glass is a delta, so the lights
            // it finds are as exact as the front face's.
            path = glassPathStart(params, scene, wall.position, reflectedOrigin, reflected, branch, wallEta * wallEta,
                                  false, pcgHash(pixelSeed ^ 0x9E3779B9u));
            path.glassInside = wall.glassMaterial;
            return float3(0.0);
        }
        // Total internal reflection: the replacement's chain itself reflects.
        direction = reflected;
        origin = reflectedOrigin;
    }
    return float3(0.0);
}

// A curved glass face's layer without a virtual depth for its history (decision 0224): negative, so the layer filter's
// curved steps take it (decision 0216), and too small to be a depth.
static const float kCurvedFaceNoDepth = -1e-6;

// The virtual depth of a curved glass face's front reflection, for the glass layer's history (decision 0224): the
// paraxial image of the reflected point, at distance h along the reflected ray, in a mirror that bends a ray's direction
// by b per unit of its offset across the face lies 1 / (1 / h + b) behind it. b is the mean of the bends along the plane
// of incidence (2κ / cos θ) and across it (2κ cos θ), the normal curvatures from the geometry's per-vertex tensors
// (core.Scene's vertexCurvatureForm, decision 0158), convex toward the viewer positive; a sphere's far reflections lie
// at R / 2. 0 where there is none: no tensors, a grazing view, or a concave face focusing the reflection near or
// within h (a real image, which moves against the camera).
// Source: the paraxial mirror equation (Hecht, "Optics", 5th ed., section 5.4), as decision 0131's virtual image for
// curved mirrors in passes.PrimaryRays.
float curvedReflectionDepth(RestirParams* params, PrimaryHit face, float3 camera, float h) {
    const GpuInstance instance = params.instances[face.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + face.localGeometry];
    const SurfaceHit surface = reconstructSurface(geometry, instance.objectToWorld, face.primitive, face.barycentrics);
    const float3 wo = normalize(camera - surface.position);
    const float side = dot(wo, surface.geometricNormal) >= 0.0 ? 1.0 : -1.0;
    const float3 normal = side * surface.vertexNormal;
    const float cosine = dot(wo, normal);
    if (!(cosine > 0.05) || !(h > 0.0)) {
        return 0.0;
    }
    const float3 u = perpendicularUnit(surface.geometricNormal);
    const float3 v = cross(surface.geometricNormal, u);
    float3 form;
    if (!vertexCurvatureForm(geometry, instance.objectToWorld, face.primitive, surface.weights, surface.vertexNormal, u,
                             v, form)) {
        return 0.0;
    }
    const float3 inPlane = wo - normal * cosine;
    float2 t = float2(dot(inPlane, u), dot(inPlane, v));
    t = dot(t, t) > 1e-12 ? normalize(t) : float2(1.0, 0.0);
    const float along = form.x * t.x * t.x + 2.0 * form.y * t.x * t.y + form.z * t.y * t.y;
    const float across = form.x * t.y * t.y - 2.0 * form.y * t.x * t.y + form.z * t.x * t.x;
    const float bend = side * (along / max(cosine, 0.1) + across * cosine);
    const float denominator = 1.0 + bend * h;
    return denominator > 0.25 ? h / denominator : 0.0;
}

// The glass layer's virtual depth (RestirParams::glassLayer) at the face `front`, whose point is `position` and whose
// reflection, seen from the camera, ended `reflectionDistance` past it (0: none to follow). Only a flat face's
// reflection is a plane mirror's image, which the virtual depth describes: a smooth-shaded face's (a ball's) bends, and
// its history, read at the wrong place, ghosted (the ghosting suite's glass row: pixels past FLIP 0.5 up from 0.0001 to
// 0.0018 of the frame). A curved face's depth is negative, for the filter's curved steps (decision 0216): with
// RestirParams::glassCurvedHistory, minus its reflection's paraxial virtual depth, which its history reads as a flat
// face's (decision 0224), else kCurvedFaceNoDepth. A flat face without a virtual depth is 0 and is left as found.
float glassLayerDepth(RestirParams* params, PrimaryHit front, float3 position, float reflectionDistance) {
    const GpuInstance instance = params.instances[front.instance];
    const SurfaceHit surface = reconstructSurface(params.geometries[instance.firstGeometry + front.localGeometry],
                                                  instance.objectToWorld, front.primitive, front.barycentrics);
    const float3 camera = cameraPositionOf(params.viewToWorld);
    const float faceDistance = length(position - camera);
    if (flatFace(surface)) {
        return reflectionDistance > 0.0 ? faceDistance + reflectionDistance : 0.0;
    }
    if (!(reflectionDistance > 0.0) || params.glassCurvedHistory == 0) {
        return kCurvedFaceNoDepth;
    }
    const float image = curvedReflectionDepth(params, front, camera, reflectionDistance);
    return image > 0.0 ? -(faceDistance + image) : kCurvedFaceNoDepth;
}

// The light smooth glass sends the camera that primary surface replacement's refracted chain leaves out (M10 step 2,
// stage 3 part 3, the design notes): at each glass-replaced pixel, the front face's reflection, the
// smooth glass's other branch at the camera's hit, weight F, traced from the glass face passes.PrimaryRays recorded and
// continued as the indirect path. Its delta first bounce counts the emission it finds whole and sees what it finds
// sharply, as at part 2's glass (indirectThread), so the room's lights mirrored in the glass come back exact every
// frame. Added to the finished lit view: undenoised, as the plan has it for glass's reflections, and seen directly by
// the camera (no mirror before the glass), so with no throughput. With RestirParams::glassInnerReflections a second
// path brings back the reflections inside: the chain is retraced through the body (glassInnerBranch), and at the face
// it leaves by the reflection back inside, weight the chain's transmittance so far times F, continues as the path.
// Source: the reference's glass vertex (passes.Reference, decision 0170): the same branches, each with the probability
// of its choices, here taken always at the product of their weights.
// One thread a listed glass pixel (RestirParams::glassList), dispatched indirectly (glassArguments). `tracePaths`:
// the variant that traces the front reflection and the inner branch as paths (the cache off, or
// RestirParams::glassFrontPath); without it every branch ends in the radiance cache (glassTreeToCache), and the paths'
// slots and traceIndirect are compiled out: they held the pass at 168 registers and 3 KB of local memory a thread, 28 ms
// at 1440p with the Backrooms' thin wall filling two thirds of the frame.
void glassReflectionsPixel<let tracePaths : bool>(uint3 threadId, RestirParams* params) {
    if (params.glassHits == nullptr || threadId.x >= params.glassList[3]) {
        return;
    }
    const uint packed = params.glassPixels[threadId.x];
    const uint2 pixel = uint2(packed & 0xFFFFu, packed >> 16);
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    if (params.glassLayer != nullptr) {
        // Every listed pixel's layer is this frame's, the early returns below included (no light, no virtual depth).
        params.glassLayer[pixelIndex] = float4(0.0);
        params.glassFaces[pixelIndex] = params.glassHits[4 * pixelIndex];
        if (params.glassKeys != nullptr) {
            params.glassKeys[pixelIndex] = 0u;
        }
    }
    // Up to two sources (passes.PrimaryRays): the glass the camera sees first, and glass seen in a mirror past it, each
    // a face and the view the chain arrived with. Their leftover light adds up.
    const bool second = any(asfloat(params.glassHits[4 * pixelIndex + 3].xyz) != float3(0.0));
    float3 total = float3(0.0);
    float3 glow = float3(0.0); // glowing glass's own light, kept out of the layer
    PrimaryHit firstFront = decodePrimaryHit(params.glassHits[4 * pixelIndex]);
    float3 firstPosition = float3(0.0);
    bool firstMirrored = false;
    float firstDistance = 0.0;
    bool firstValid = false;
    uint firstKey = 0;
    for (uint source = 0; source < (second ? 2u : 1u); ++source) {
        const PrimaryHit front = decodePrimaryHit(params.glassHits[4 * pixelIndex + 2 * source]);
        // Glass seen through mirrors (decision 0203): the face as the chain arrived at it, and the mirrors' throughput,
        // which every light found here goes through.
        const uint4 mirrorView = params.glassHits[4 * pixelIndex + 2 * source + 1];
        const float3 mirrorIncident = asfloat(mirrorView.xyz);
        const bool mirrored = any(mirrorIncident != float3(0.0));
        const float3 mirrorThroughput = mirrored ? unpackRgb9e5(mirrorView.w) : float3(1.0);
        // Where the replacement stopped: a glass object it couldn't cross is the record, shaded whole (part 2). Not
        // where the chain ended dark, at no throughput (decisions 0211 and 0240): the record is only the last face it
        // crossed, often the one it entered by, and nothing shades it.
        const PrimaryHit record = decodePrimaryHit(params.hits[pixelIndex]);
        const bool recordShaded = any(pixelView(params, pixelIndex).throughput > 0.0);
        // Glass seen in a mirror whose chain fell back to its face: that face is the record, shaded whole with its
        // reflection, so it leaves no light here. Listed as the second source, its reflection was counted twice.
        if (recordShaded && mirrored && front.instance == record.instance &&
            front.localGeometry == record.localGeometry && front.primitive == record.primitive) {
            continue;
        }
        const RestirSurface surface = buildSurface(params, front, mirrorIncident, !mirrored,
                                                   params.pixelSpread * front.distance,
                                                   noReplacement(cameraPositionOf(params.viewToWorld)));
        // Its own decisions, apart from the indirect path's at the replaced surface.
        const uint pixelSeed = pcgHash(restirPixelSeed(params, pixel) ^ (source == 0 ? 0x6C8E9CF5u : 0xB5297A4Du));
        const SceneTables scene = sceneTables(params);
        const bool cached = !tracePaths || (params.cacheOn != 0 && params.cacheTermination != 0);
        // The glass objects whose leftover light this pixel takes, from the first face on, and the chain's transmittance
        // into it.
        RestirSurface glassFace = surface;
        float3 chain = float3(1.0);
        uint objects = 2;
        // A thin glass pane the camera sees first (M10 step 3, part 3): its reflection, weight r' (the slab's, its
        // internal bounces included), the only light it leaves out; the chain went on through it, into solid glass behind
        // it too (passes.PrimaryRays), whose leftover light follows through the pane's transmittance (M10 step 7).
        bool pane = false;
        float3 paneLight = float3(0.0);
        // The camera's first reflection's hit distance past its face (the pane's, or the first object's front face's):
        // the layer's virtual depth (stage 1 of the design notes).
        float reflectionDistance = 0.0;
        GlassPathStart panePath = noGlassPath();
        // The planes the light through the glass crosses (RestirParams::glassKeys); a front reflection adds none.
        uint key = params.glassKeys != nullptr ? kFirstFacetKey : 0u;
        uint noKey = 0;
        if (!surface.glass && !mirrored) {
            const GpuInstance paneInstance = params.instances[front.instance];
            const GpuGeometry paneGeometry = params.geometries[paneInstance.firstGeometry + front.localGeometry];
            if (!isPane(scene, paneInstance.firstGeometry + front.localGeometry)) {
                continue;
            }
            const GpuMaterial paneMaterial = params.materials[paneGeometry.material];
            pane = true;
            const SurfaceHit paneSurface =
                reconstructSurface(paneGeometry, paneInstance.objectToWorld, front.primitive, front.barycentrics);
            const float3 incident = normalize(paneSurface.position - cameraPositionOf(params.viewToWorld));
            const PaneCrossing crossing = paneCrossing(paneMaterial, paneSurface, incident, kMipZero);
            const float3 reflected = reflect(incident, crossing.normal);
            if (!(dot(reflected, crossing.geometricNormal) > 0.0)) {
                continue;
            }
            const float3 paneOrigin = offsetRayOrigin(paneSurface.position, crossing.geometricNormal);
            if (!tracePaths || (params.glassFrontPath == 0 && cached)) {
                paneLight = glassTreeToCache(params, scene, paneOrigin, reflected, crossing.slab.reflectance, pixelSeed,
                                             reflectionDistance, noKey, 0.0, kOutsideGlass,
                                             params.glassGather != 0 && source == 0);
            } else {
                panePath = glassPathStart(params, scene, paneSurface.position, paneOrigin, reflected,
                                          crossing.slab.reflectance, 1.0, true, pixelSeed);
                reflectionDistance = panePath.valid && panePath.bounce.hit ? panePath.bounce.distance : 0.0;
            }
            // Straight on through the pane, as the replacement went: smooth solid glass entered from outside, unless it
            // is the record (the replacement couldn't cross it, so part 2 shades it whole).
            objects = 0;
            const PathHit behind =
                traceClosest(scene, offsetRayOrigin(paneSurface.position, -crossing.geometricNormal), incident, kMipZero,
                             restirRaySeed(pixelSeed, params.frameIndex, kShadowSegment + 9));
            if (behind.hit) {
                const GpuInstance behindInstance = params.instances[behind.instance];
                const PrimaryHit behindHit =
                    decodePrimaryHit(encodePrimaryHit(behind.instance, behind.geometry - behindInstance.firstGeometry,
                                                      behind.primitive, behind.barycentrics, behind.distance));
                const bool isRecord = recordShaded && behindHit.instance == record.instance &&
                                      behindHit.localGeometry == record.localGeometry &&
                                      behindHit.primitive == record.primitive;
                if (!isRecord) {
                    const RestirSurface behindFace = buildPathSurface(params, behindHit, incident, false, kMipZero);
                    if (behindFace.glass && behindFace.glassOutside && smoothFromRoughness(behindFace.glassRoughness)) {
                        glassFace = behindFace;
                        chain = crossing.slab.transmittance * crossing.tint;
                        objects = 2;
                    }
                }
            }
        }
        // Two paths an object (its front reflection, its inner reflections), and the pane's reflection last.
        GlassPathStart paths[5];
        for (uint i = 0; i < 5; ++i) {
            paths[i] = noGlassPath();
        }
        paths[4] = panePath;
        float3 light = paneLight;
        // Dispersive glass's reflections inside at one wavelength a pixel (decision 0225), drawn once for the pixel by
        // the summed response (the indirect paths' distribution, whose weight chainSpectral recomputes), over the screen
        // by the R2 sequence's dither and from frame to frame by the golden ratio's, so a pixel's neighborhood and
        // history hold the spectrum. Its weight, the response over the density, joins the light once: at the first
        // dispersive object's inner reflections and the chain on from it; a second object's then carry it already.
        float leftoverWavelength = 0.0;
        float3 leftoverSpectral = float3(1.0);
        bool leftoverWeighted = false;
        if (params.glassInnerReflections != 0 && (params.dispersionFlags & VCPT_DISPERSION_LEFTOVER) != 0) {
            const float u = frac(0.6180339887 * float(params.frameIndex % 4096u) + 0.7548776662 * float(pixel.x) +
                                 0.5698402910 * float(pixel.y));
            float pdf;
            leftoverWavelength = sampleResponseWavelength(u, pdf);
            leftoverSpectral = wavelengthWeight(leftoverWavelength, pdf);
        }
        // Up to two glass objects along the chain (the replacement enters no more: decision 0178), each one's leftover
        // light through the chain's transmittance into it.
        for (uint object = 0; object < objects; ++object) {
            const uint objectSeed = pcgHash(pixelSeed ^ (0x51ED27u * (object + 1u)));
            // The smooth sample's reflection (bsdf.Dielectric), from the side the chain arrives at, leaving from that side.
            const float eta = surfaceGlass(params, glassFace).lobe.eta;
            const float fresnel = fresnelDielectric(glassFace.woLocal.z, eta);
            key = facetKey(key, glassFace);
            // Glass that glows: its face's own emission, seen from outside as the reference sees it, which the chain
            // through it left out with the rest of what the face itself sends the camera. Kept apart from the light the
            // layer holds: it is exact every frame, and it lies on the face, not where the reflection's image is.
            glow += mirrorThroughput * chain * glassFace.emission;
            const float3 direction =
                glassFace.frame.toWorld(float3(-glassFace.woLocal.x, -glassFace.woLocal.y, glassFace.woLocal.z));
            const float3 outward = glassFace.glassOutside ? glassFace.geometricNormal : -glassFace.geometricNormal;
            const float3 origin = offsetRayOrigin(glassFace.position, dot(direction, outward) > 0.0 ? outward : -outward);
            if (!tracePaths || (params.glassFrontPath == 0 && cached)) {
                float objectDistance;
                light += glassTreeToCache(params, scene, origin, direction, chain * fresnel, objectSeed, objectDistance,
                                          noKey, 0.0, kOutsideGlass,
                                          params.glassGather != 0 && source == 0 && object == 0 && !pane &&
                                              glassFace.glassOutside);
                reflectionDistance = object == 0 && !pane ? objectDistance : reflectionDistance;
            } else {
                paths[2 * object] = glassPathStart(params, scene, glassFace.position, origin, direction, chain * fresnel,
                                                   1.0, true, objectSeed);
                if (object == 0 && !pane && paths[0].valid && paths[0].bounce.hit) {
                    reflectionDistance = paths[0].bounce.distance;
                }
            }
            float3 exitOrigin = float3(0.0);
            float3 exitDirection = float3(0.0, 0.0, 1.0);
            float3 exitWeight = float3(0.0);
            // The front reflection doesn't disperse. One call site for the walk: a second inlined copy took the pass
            // from 10.9 to 18.6 ms at the Backrooms' crystal ball, the feature on or off.
            RestirSurface innerFace = glassFace;
            float innerEta = eta;
            float wavelength = 0.0;
            float3 spectral = float3(1.0);
            if (leftoverWavelength > 0.0 && glassDispersion(params.materials[glassFace.glassMaterial]) > 0.0) {
                wavelength = leftoverWavelength;
                spectral = leftoverWeighted ? float3(1.0) : leftoverSpectral;
                glassAtWavelength(params, innerFace, wavelength);
                innerEta = surfaceGlass(params, innerFace).lobe.eta;
            }
            light += spectral * glassInnerBranch<tracePaths>(params, innerFace, innerEta, chain,
                                                             params.glassInnerReflections != 0,
                                                             pcgHash(objectSeed ^ 0x2545F491u), paths[2 * object + 1],
                                                             exitOrigin, exitDirection, exitWeight, key, wavelength);
            // The inner branch's path, without cache termination, keeps the wavelength and takes its weight from
            // chainSpectral, as an indirect path's. Behind an object that weighed the chain already it refracts at
            // n_d instead: the weight is in its start, and the path would weigh it again.
            paths[2 * object + 1].wavelength = leftoverWeighted ? 0.0 : wavelength;
            if (wavelength > 0.0 && !leftoverWeighted) {
                exitWeight *= spectral;
                leftoverWeighted = true;
            }
            if (object == 1 || !any(exitWeight > 0.0)) {
                break;
            }
            // The next surface along the chain: another glass object the replacement crossed whole, or the end.
            const PathHit next = traceClosest(scene, exitOrigin, exitDirection, kMipZero,
                                              restirRaySeed(objectSeed, params.frameIndex, kShadowSegment + 8));
            if (!next.hit) {
                break;
            }
            const GpuInstance nextInstance = params.instances[next.instance];
            const PrimaryHit nextHit = decodePrimaryHit(encodePrimaryHit(next.instance,
                                                                         next.geometry - nextInstance.firstGeometry,
                                                                         next.primitive, next.barycentrics, next.distance));
            if (recordShaded && nextHit.instance == record.instance && nextHit.localGeometry == record.localGeometry &&
                nextHit.primitive == record.primitive) {
                break;
            }
            glassFace = buildPathSurface(params, nextHit, exitDirection, false, kMipZero);
            if (!glassFace.glass || !glassFace.glassOutside || !smoothFromRoughness(glassFace.glassRoughness)) {
                break;
            }
            chain = exitWeight;
        }
        [loop]
        for (uint i = 0; i < (tracePaths ? 5u : 0u); ++i) {
            const GlassPathStart path = paths[i];
            if (!path.valid) {
                continue;
            }
            uint end;
            PathFirstVertex first;
            bool goesOn;
            const float3 incoming =
                traceIndirect<false, false>(params, path.bounce, path.position, path.direction, float3(path.weight), 0.0,
                                            true,
                                     true, path.etaScale, false, float3(0.0), float3(0.0), path.pixelSeed, pixel, end,
                                     first, goesOn, true, path.wavelength, path.glassInside);
            // A leftover wavelength's weight (decision 0225): chainSpectral's inside the path; with
            // VCPT_DISPERSION_BROAD the throughput would hold it, so it joins the start here instead.
            float3 weight = path.weight;
            float3 firstSpectral = float3(1.0);
            if (path.wavelength > 0.0) {
                const float3 spectral = responseWavelengthWeight(path.wavelength);
                if ((params.dispersionFlags & VCPT_DISPERSION_BROAD) != 0) {
                    weight *= spectral;
                } else {
                    firstSpectral = spectral;
                }
            }
            const float3 past = weight * incoming;
            light += (path.clamped ? clampGlassLight(params, past) : past) + weight * firstSpectral * first.emission;
        }
        light *= mirrorThroughput;
        total += light;
        if (source == 0) {
            firstFront = front;
            firstPosition = surface.position;
            firstMirrored = mirrored;
            firstDistance = reflectionDistance;
            firstValid = true;
            firstKey = key;
        }
    }
    if (params.glassLayer != nullptr) {
        // The layer's own history adds it (glassLayerHistory). A second source's reflection moves with its mirror's image,
        // not the first face's, and so does glass seen in mirrors: no history.
        const bool reflects = firstValid && !firstMirrored && !second && firstDistance > 0.0;
        const float depth = glassLayerDepth(params, firstFront, firstPosition, reflects ? firstDistance : 0.0);
        params.glassLayer[pixelIndex] = float4(all(isfinite(total)) ? total : float3(0.0), depth);
        params.glassFaces[pixelIndex] = params.glassHits[4 * pixelIndex];
        if (params.glassKeys != nullptr) {
            params.glassKeys[pixelIndex] = firstKey;
        }
        if (all(isfinite(glow)) && any(glow > 0.0)) {
            const float4 lit = gStorageImages[params.output][pixel];
            gStorageImages[params.output][pixel] = float4(lit.rgb + glow, lit.a);
            if (params.glassLeftover != nullptr) {
                params.glassLeftover[pixelIndex] = packRgb9e5(glow); // the layer's last pass adds its light
            }
        }
        return;
    }
    total += glow;
    if (all(isfinite(total)) && any(total > 0.0)) {
        const float4 lit = gStorageImages[params.output][pixel];
        gStorageImages[params.output][pixel] = float4(lit.rgb + total, lit.a);
        if (params.glassLeftover != nullptr) {
            params.glassLeftover[pixel.y * params.size.x + pixel.x] = packRgb9e5(total); // decision 0200
        }
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void glassReflections(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    glassReflectionsPixel<true>(uint3(rowedThread(threadId, 64u), 0u, 0u), params);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void glassReflectionsCached(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    glassReflectionsPixel<false>(uint3(rowedThread(threadId, 64u), 0u, 0u), params);
}

static const uint kGlassGatherGroup = 0x6A7Eu; // glassFrontLight's samples (restirSample's group), one a ray
static const uint kGlassGatherRays = 8;        // its bounce's segments, a face or a surface each

// Where gatheredLight's bounce ended at a surface that can't read the cache (a cold cell, a near-mirror): the segment
// that found it, to trace again, with the bounce's throughput before it. Its emission is counted.
struct OpenBounce {
    bool open;
    float3 from;
    float3 toward;
    float3 throughput;
    uint body;
    uint seed;
};

// The light `surface` sends back along the ray that found it, times `weight`, but for its emission, gathered at the
// point: the emitters' by a light sample resampled from `candidates`, the rest by one bounce that ends in the radiance
// cache, or is handed back in `rest`.
// Each emitter's light once: the light sample brings it whole, so the bounce counts emission only where that sample
// can't. That is past solid glass, which stops its ray, off a pane, and off a smooth coat or a smooth base, whose lobes
// are deltas. At a near-mirror the light sample brings the diffuse lobe's light alone and the bounce the specular
// lobe's, its share of what the ray finds, light-only emitters on the way included: few light samples land in so narrow
// a lobe, and those that do are bright dots.
// Source: final gathering (Jensen, "Global Illumination Using Photon Maps", EGWR 1996, section 5).
float3 gatheredLight(RestirParams* params, SceneTables scene, RestirSurface surface, float3 weight, uint pixelSeed,
                     uint candidates, out OpenBounce rest) {
    rest.open = false;
    rest.from = float3(0.0);
    rest.toward = float3(0.0);
    rest.throughput = float3(0.0);
    rest.body = kOutsideGlass;
    rest.seed = 0;
    const bool nearMirror = surface.bsdf.alpha < kNearMirrorAlpha;
    const float3 direct =
        nearMirror && surface.bsdf.metallic >= 1.0 && !surface.bsdf.hasSheen()
            ? float3(0.0)
            : pathLightResampled(params, scene, lightSelection(params), surface, pixelSeed, params.frameIndex,
                                 candidates, restirRaySeed(pixelSeed, params.frameIndex, kShadowSegment + 10),
                                 nearMirror);
    float3 bounced = float3(0.0);
    const BsdfSample next =
        surface.bsdf.sample(surface.woLocal, restirSample(pixelSeed, kGlassGatherGroup, params.frameIndex).xyz);
    float3 toward = surface.frame.toWorld(next.wi);
    float3 from = surface.rayOrigin;
    float3 throughput = next.weight;
    uint body = kOutsideGlass;
    float3 emissionShare = float3(next.delta ? 1.0 : 0.0);
    if (nearMirror && !next.delta) {
        const BsdfLobes lobes = surface.bsdf.evalLobes(next.wi, surface.view);
        emissionShare = lobes.specular / max(lobes.diffuse + lobes.specular, float3(1e-20));
    }
    const uint rays = next.valid && dot(toward, surface.geometricNormal) > 0.0 ? kGlassGatherRays : 0u;
    for (uint ray = 1; ray <= rays; ++ray) {
        const uint raySeed = restirRaySeed(pixelSeed, params.frameIndex, kBsdfCandidateSegment + ray);
        const float3 before = throughput;
        const PaneWalk walk = tracePath(scene, from, toward, kMipZero, raySeed, true);
        const PathHit hit = walk.hit;
        if (ray == 1 && nearMirror && !next.delta) {
            // The light-only emitters its specular lobe reflects, which the ray itself passes: whole, a density far over
            // the light sample's.
            PathVertexMis vertex = pathVertex(surface, toward, 1e15, false);
            vertex.findsLightOnly = true;
            bounced += throughput * emissionShare *
                       pathLightOnlyEmission(params, scene, lightSelection(params), vertex, toward,
                                             hit.hit ? hit.distance : 1e30);
        }
        if (!hit.hit || walk.blocked) {
            break;
        }
        throughput *= walk.tint;
        const RestirSurface end = buildPathSurface(params, pathPrimaryHit(params, hit), toward, true, kMipZero);
        if (isPane(scene, hit.geometry)) {
            // The walk chose the pane's reflection, by the chance that cancels its reflectance.
            toward = end.frame.toWorld(float3(-end.woLocal.x, -end.woLocal.y, end.woLocal.z));
            if (!(dot(toward, end.geometricNormal) > 0.0)) {
                break;
            }
            from = end.rayOrigin;
            emissionShare = float3(1.0);
            continue;
        }
        if (end.glass) {
            throughput *= glassArrival(params, end, from);
        } else if (body != kOutsideGlass) {
            throughput *= glassAbsorption(params.materials[body], hit.distance);
        }
        if (!displayOnlyGeometry(params, hit.geometry)) {
            bounced += throughput * emissionShare * end.emission;
        }
        if (!end.glass) {
            if (!end.reflects || end.receiveOnly) {
                break; // a one-sided surface's back, or one that reflects toward the camera alone (decision 0127)
            }
            float3 cached;
            if (pathCacheLight(params, end,
                               surfaceCacheCellSize(params, end) * float(1u << VCPT_CACHE_COARSE_LEVELS), cached)) {
                bounced += throughput * cached;
            } else {
                rest.open = true;
                rest.from = from;
                rest.toward = toward;
                rest.throughput = before;
                rest.body = body;
                rest.seed = raySeed;
            }
            break;
        }
        if (!smoothFromRoughness(end.glassRoughness)) {
            break;
        }
        // Solid glass by one branch, picked by the Fresnel term, whose chance cancels it.
        emissionShare = float3(1.0);
        const RoughGlass glass = surfaceGlass(params, end);
        const float fresnel = fresnelDielectric(end.woLocal.z, glass.lobe.eta);
        float3 local = float3(-end.woLocal.x, -end.woLocal.y, end.woLocal.z);
        if (!(restirSample(pixelSeed, kGlassGatherGroup + ray, params.frameIndex).x < fresnel)) {
            float etaRatio;
            if (!refractThrough(end.woLocal, float3(0.0, 0.0, 1.0), glass.lobe.eta, local, etaRatio)) {
                break;
            }
            throughput *= glass.tint / (etaRatio * etaRatio);
        }
        toward = end.frame.toWorld(local);
        const float3 outward = end.glassOutside ? end.geometricNormal : -end.geometricNormal;
        from = offsetRayOrigin(end.position, dot(toward, outward) > 0.0 ? outward : -outward);
        body = dot(toward, outward) < 0.0 ? end.glassMaterial : kOutsideGlass;
    }
    // The bounce alone is clamped, for its rare hits on an emitter past glass: clamped, the light sample lost the falloff
    // beside a mirrored lamp, where few candidates pick the lamp and those that do are bright.
    return weight * direct + clampGlassLight(params, weight * bounced);
}

// The light of the surface the camera's first glass mirrors (decision 0251), gathered at the point: the emitters' by a
// light sample, the rest by one bounce that ends in the radiance cache. Read from the surface's own cell, light that
// changes within a cell (a ceiling beside its lamps) showed as patches with straight edges, for the mirror image is as
// sharp as a camera's view. Its emission is glassReflectionsCached's, as everything else glass reflects. A pass of its
// own: in that one, whose ray tree already takes every register, the same light took twice the time.
// One thread a listed glass pixel, after glassReflectionsCached: retraces the front face's reflection, by the same seed.
// Source: final gathering (Jensen, "Global Illumination Using Photon Maps", EGWR 1996, section 5).
[shader("compute")]
[numthreads(64, 1, 1)]
void glassFrontLight(uint3 dispatchThread: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint thread = rowedThread(dispatchThread, 64u);
    if (params.glassHits == nullptr || thread >= params.glassList[3]) {
        return;
    }
    const uint packed = params.glassPixels[thread];
    const uint2 pixel = uint2(packed & 0xFFFFu, packed >> 16);
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    // The face and its reflection, as glassReflectionsPixel's first source and first object take them.
    const PrimaryHit front = decodePrimaryHit(params.glassHits[4 * pixelIndex]);
    const uint4 mirrorView = params.glassHits[4 * pixelIndex + 1];
    const float3 mirrorIncident = asfloat(mirrorView.xyz);
    const bool mirrored = any(mirrorIncident != float3(0.0));
    const PrimaryHit record = decodePrimaryHit(params.hits[pixelIndex]);
    if (any(pixelView(params, pixelIndex).throughput > 0.0) && mirrored && front.instance == record.instance &&
        front.localGeometry == record.localGeometry && front.primitive == record.primitive) {
        return; // the record, shaded whole
    }
    const RestirSurface face =
        buildSurface(params, front, mirrorIncident, !mirrored, params.pixelSpread * front.distance,
                     noReplacement(cameraPositionOf(params.viewToWorld)));
    const SceneTables scene = sceneTables(params);
    uint pixelSeed = pcgHash(restirPixelSeed(params, pixel) ^ 0x6C8E9CF5u);
    float3 origin;
    float3 direction;
    float3 weight;
    if (face.glass) {
        if (!face.glassOutside) {
            return; // what the inside of a face mirrors is inside too: no light sample reaches it (glassTreeToCache's)
        }
        weight = float3(fresnelDielectric(face.woLocal.z, surfaceGlass(params, face).lobe.eta));
        direction = face.frame.toWorld(float3(-face.woLocal.x, -face.woLocal.y, face.woLocal.z));
        const float3 outward = face.glassOutside ? face.geometricNormal : -face.geometricNormal;
        origin = offsetRayOrigin(face.position, dot(direction, outward) > 0.0 ? outward : -outward);
        pixelSeed = pcgHash(pixelSeed ^ 0x51ED27u);
    } else {
        const GpuInstance instance = params.instances[front.instance];
        const GpuGeometry geometry = params.geometries[instance.firstGeometry + front.localGeometry];
        if (mirrored || !isPane(scene, instance.firstGeometry + front.localGeometry)) {
            return;
        }
        const SurfaceHit pane =
            reconstructSurface(geometry, instance.objectToWorld, front.primitive, front.barycentrics);
        const float3 incident = normalize(pane.position - cameraPositionOf(params.viewToWorld));
        const PaneCrossing crossing = paneCrossing(params.materials[geometry.material], pane, incident, kMipZero);
        weight = crossing.slab.reflectance;
        direction = reflect(incident, crossing.normal);
        if (!(dot(direction, crossing.geometricNormal) > 0.0)) {
            return;
        }
        origin = offsetRayOrigin(pane.position, crossing.geometricNormal);
    }
    const PaneWalk mirroredRay = tracePath(scene, origin, direction, kMipZero,
                                      restirRaySeed(pixelSeed, params.frameIndex, kBsdfCandidateSegment), false);
    const PathHit seen = mirroredRay.hit;
    if (!seen.hit || mirroredRay.blocked) {
        return;
    }
    weight *= mirroredRay.tint * mirroredRay.chance;
    const RestirSurface surface = buildPathSurface(params, pathPrimaryHit(params, seen), direction, false, kMipZero);
    if (!glassFrontGathers(surface)) {
        return; // glassTreeToCache's
    }
    OpenBounce rest; // past an unreadable cell the light is left out: glass's image shows it for a few frames at most
    const float3 light = (gatheredLight(params, scene, surface, weight, pixelSeed, params.glassGather, rest) +
                          weight * coatLightOnly(params, scene, surface, pixelSeed)) *
                         (mirrored ? unpackRgb9e5(mirrorView.w) : float3(1.0));
    if (!all(isfinite(light)) || !any(light > 0.0)) {
        return;
    }
    if (params.glassLayer != nullptr) {
        params.glassLayer[pixelIndex].rgb += light;
        return;
    }
    const float4 lit = gStorageImages[params.output][pixel];
    gStorageImages[params.output][pixel] = float4(lit.rgb + light, lit.a);
    if (params.glassLeftover != nullptr) {
        params.glassLeftover[pixelIndex] = packRgb9e5(unpackRgb9e5(params.glassLeftover[pixelIndex]) + light);
    }
}

// The glass layer's 16-bit frame stamp for a frame index: 1 to 65,535, never 0, so the zeros the layer's images are
// cleared to never pass for a frame's.
uint glassFrameStamp(uint frameIndex) {
    return frameIndex % 0xFFFFu + 1u;
}

// The facet key as RestirParams::glassHistory holds it, 10 bits between the history's length (6 bits) and the stamp.
static const uint kGlassHistoryFrameBits = 6;

uint storedFacetKey(RestirParams* params, uint pixelIndex) {
    return params.glassKeys != nullptr ? params.glassKeys[pixelIndex] >> 22 : 0u;
}

uint glassHistoryKey(uint word) {
    return (word >> kGlassHistoryFrameBits) & 0x3FFu;
}

// The low word of a layer filter's pixel (RestirParams::glassFilterOut): the frame's stamp and the facet key in one, so a
// tap that matches is glass this frame seen through the same facets. Keys of one frame never collide (an odd multiplier
// is one to one on 16 bits); without a key it is the stamp.
uint glassFilterTag(uint stamp, uint key) {
    return (stamp ^ (key * 0x9E37u)) & 0xFFFFu;
}

static const uint kCoatHistoryFrames = 8; // a gathered coat reflection's longest history

// The glass's leftover light through its own history (the design notes, stage 1): glassReflections' light at
// each glass pixel, blended with last frame's where the camera's first reflection's virtual image was, as
// passes.TemporalAccumulation's specular virtual motion reads a plane mirror's (M8 step 7): the point along the view
// ray at the glass face's distance plus the reflection's hit distance, bilinear, each tap tested by the shared validity
// function at its own coordinate against last frame's glass faces (invariant 7), by its frame stamp (a pixel that
// wasn't glass last frame holds none), and by its facet key (decision 0241: the front reflection's motion isn't a gem's
// facets', whose images the history smeared into each other). The leftover light changes every frame in cache-cell patches (stage 0's
// measurement), which a history averages and a neighborhood clip couldn't tell from the light: a flat face's history
// is not clipped; a curved face's is, in motion, since its read is only first-order (decision 0224, below). Its
// length is capped at RestirParams::glassHistoryMax. Adds the result to the lit view (and to glassLeftover for
// dispersion's bands).
// Source: NVIDIA NRD's REBLUR, virtual motion for specular reprojection (structure only, decision 0030).
[shader("compute")]
[numthreads(64, 1, 1)]
void glassLayerHistory(uint3 dispatchThread: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint3 threadId = uint3(rowedThread(dispatchThread, 64u), 0u, 0u);
    if (params.glassLayer == nullptr || threadId.x >= params.glassList[3]) {
        return;
    }
    const uint packed = params.glassPixels[threadId.x];
    const uint2 pixel = uint2(packed & 0xFFFFu, packed >> 16);
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const float4 raw = params.glassLayer[pixelIndex];
    const uint stamp = glassFrameStamp(params.frameIndex);
    const uint previousStamp = glassFrameStamp(params.frameIndex - 1u);
    const uint key = storedFacetKey(params, pixelIndex);
    float3 history = float3(0.0);
    float historyFrames = 0.0;
    // A flat face's virtual depth, or a curved face's paraxial one stored negative (decision 0224).
    const float virtualDepth = raw.w > 0.0 ? raw.w : (raw.w < -0.01 ? -raw.w : 0.0);
    if (virtualDepth > 0.0 && params.glassHistoryValid != 0 && params.previousValid != 0) {
        const PrimaryHit face = decodePrimaryHit(params.glassFaces[pixelIndex]);
        const GpuInstance instance = params.instances[face.instance];
        const GpuGeometry geometry = params.geometries[instance.firstGeometry + face.localGeometry];
        const SurfaceHit surface = reconstructSurface(geometry, instance.objectToWorld, face.primitive, face.barycentrics);
        const float3 camera = cameraPositionOf(params.viewToWorld);
        const float3 virtualPoint = camera + normalize(surface.position - camera) * virtualDepth;
        // The image's motion from the pixel's center: the face's point lies at this frame's jittered sample, and reading
        // the history there resampled it every frame, a still camera's too, which blurred a reflected lamp's edge over
        // three pixels (as decision 0061 for the specular history).
        const float2 previousPixel =
            float2(pixel) + 0.5 +
            cameraPixel(params.previousViewToWorld, params.previousTanHalfFovY, params.size, virtualPoint) -
            cameraPixel(params.viewToWorld, params.tanHalfFovY, params.size, virtualPoint);
        const PreviousSurface previous = previousSurface(instance, geometry, face);
        PreviousFrame frame;
        frame.hits = params.previousGlassFaces;
        frame.instanceRemap = params.instanceRemap;
        frame.instanceRemapCount = params.instanceRemapCount;
        frame.viewToWorld = params.previousViewToWorld;
        frame.tanHalfFovY = params.previousTanHalfFovY;
        frame.size = params.size;
        frame.valid = true;
        PreviousTriangleCache cache = emptyTriangleCache();
        const float2 p = previousPixel - 0.5;
        const int2 base = int2(floor(p));
        const float2 f = p - float2(base);
        float weights = 0.0;
        for (int i = 0; i < 4; ++i) {
            const int2 tap = base + int2(i & 1, i >> 1);
            if (any(tap < 0) || any(tap >= int2(params.size))) {
                continue;
            }
            const uint tapIndex = uint(tap.y) * params.size.x + uint(tap.x);
            const uint2 stored = params.previousGlassHistory[tapIndex];
            if ((stored.y >> 16) != previousStamp || glassHistoryKey(stored.y) != key ||
                !reprojectionValid(previous, float2(tap) + 0.5, frame, params.geometries, params.instances, cache)) {
                continue;
            }
            const float w = ((i & 1) != 0 ? f.x : 1.0 - f.x) * ((i >> 1) != 0 ? f.y : 1.0 - f.y);
            history += w * unpackRgb9e5(stored.x);
            historyFrames += w * float(stored.y & ((1u << kGlassHistoryFrameBits) - 1u));
            weights += w;
        }
        if (weights > 1e-3) {
            history /= weights;
            historyFrames = floor(historyFrames / weights + 0.5);
        } else {
            historyFrames = 0.0;
        }
        // A curved face's history is read at its front reflection's first-order image, which misplaces what it doesn't
        // describe (the reflections inside, a highlight far from the paraxial axis): unclipped, the history smeared the
        // crystal ball's highlights into arcs in a strafe. It is clipped to this frame's neighborhood on the face, the
        // mean ± one standard deviation of the 3 x 3 curved pixels with its glass face's instance (decision 0224): a
        // grainy highlight's box spans its grain and keeps the history, where the frame shows none the box cuts it.
        // Not on still frames (GpuDenoise::still), as the denoiser's history clip: nothing moved, so the history is in
        // place, and clipping a converging history to one frame's box every frame cut the ball's settled highlights
        // by 9 points.
        // Source: Salvi, "An Excursion in Temporal Supersampling", GDC 2016 (the variance clip).
        if (raw.w < 0.0 && historyFrames > 0.0 && params.denoise.still == 0) {
            float3 sum = float3(0.0);
            float3 squares = float3(0.0);
            float count = 0.0;
            for (int i = 0; i < 9; ++i) {
                const int2 tap = int2(pixel) + int2(i % 3 - 1, i / 3 - 1);
                if (any(tap < 0) || any(tap >= int2(params.size))) {
                    continue;
                }
                const uint tapIndex = uint(tap.y) * params.size.x + uint(tap.x);
                // Only a glass pixel this frame: the layer and the faces are written at those alone, so elsewhere they
                // hold an earlier frame's (or, the layer being transient, anything). This frame's hit records and
                // replacement records are written at every pixel; the glass list takes the replaced glass chains, and
                // the smooth coats, whose face is the pixel's own hit (coatReflections; only a frame on the move gets here,
                // where no earlier frame's hit is this one's to the bit).
                const bool glassTap = params.replacements != nullptr && pixelReplaced(params, tapIndex) &&
                                      replacementGlass(params.replacements[2 * tapIndex + 1]);
                const bool coatTap = params.coatLayer != 0 && all(params.glassFaces[tapIndex] == params.hits[tapIndex]);
                if (!glassTap && !coatTap) {
                    continue;
                }
                const float4 other = params.glassLayer[tapIndex];
                if (!(other.w < 0.0) || decodePrimaryHit(params.glassFaces[tapIndex]).instance != face.instance) {
                    continue;
                }
                sum += other.rgb;
                squares += other.rgb * other.rgb;
                count += 1.0;
            }
            const float3 mean = sum / max(count, 1.0);
            const float3 deviation = sqrt(max(squares / max(count, 1.0) - mean * mean, float3(0.0)));
            history = clamp(history, max(mean - deviation, float3(0.0)), mean + deviation);
        }
    }
    // What a smooth coat mirrors, lit at the point (coatGather, decision 0252): clean enough for a shorter history,
    // which blurs less in motion, without the firefly guard, which dimmed its lamps, or the flat faces' filter, which
    // took the pattern of what it mirrors for the cache cells' patches it is there to average.
    const bool gatheredCoat = params.coatLayer != 0 && params.glassGather > 0 && !pixelReplaced(params, pixelIndex);
    const uint longest = gatheredCoat ? min(params.glassHistoryMax, kCoatHistoryFrames) : params.glassHistoryMax;
    historyFrames = min(historyFrames, float(min(longest, (1u << kGlassHistoryFrameBits) - 2u)));
    // The firefly guard (RestirParams::glassLayerFireflyScale), both ways: this frame's light at most `scale` times
    // its history, and, while the history is short (glassLayerFireflyHistory, decision 0219), the history at most
    // `scale` times this frame's, each plus 0.05 exposed. The history was read where this light's mirror image was, so
    // a light's reflection keeps its history and passes; a cache cell's rare outlier is cut on the way in, and one that
    // got in where the history was short is cut the frame after, instead of held and smeared over the history's
    // frames. In a long history an outlier weighs 1 / its length, and a cap there cut a gem's sparse reflections of
    // lights on every frame that missed them.
    float3 fresh = raw.rgb;
    const float scale = params.glassLayerFireflyScale;
    if (scale > 0.0 && historyFrames >= 1.0 && !gatheredCoat) {
        const float minimum = 0.05 / params.exposure;
        const float freshLevel = signalLevel(fresh);
        const float historyLevel = signalLevel(history);
        const float freshCap = scale * historyLevel + minimum;
        const float historyCap = scale * freshLevel + minimum;
        fresh = freshLevel > freshCap ? fresh * (freshCap / freshLevel) : fresh;
        const bool shortHistory = historyFrames < float(params.glassLayerFireflyHistory);
        history = shortHistory && historyLevel > historyCap ? history * (historyCap / historyLevel) : history;
    }
    const float3 light = lerp(history, fresh, 1.0 / (historyFrames + 1.0));
    params.glassHistory[pixelIndex] = uint2(packRgb9e5(light), uint(historyFrames + 1.0) | (key << kGlassHistoryFrameBits) | (stamp << 16));
    if (params.glassFilterOut != nullptr) {
        // The spatial filter's steps take it from here (glassLayerFilter), the last adding it to the lit view.
        // A curved face (glassReflections stored its depth negative) carries its own depth, negative, for the filter's curved steps
        // (decision 0216); 0 without them, and at a flat face with no virtual depth, which leaves it as found.
        const float depth = raw.w > 0.0 ? (gatheredCoat ? 0.0 : min(raw.w, 60000.0))
                            : raw.w < 0.0 && params.glassFilterCurvedScale > 0.0
                                ? -min(max(decodePrimaryHit(params.glassFaces[pixelIndex]).distance, 1e-3), 60000.0)
                                : 0.0;
        params.glassFilterOut[pixelIndex] =
            uint2(packRgb9e5(all(isfinite(light)) ? light : float3(0.0)),
                  (floatToHalf(depth) << 16) | glassFilterTag(stamp, key));
        return;
    }
    if (all(isfinite(light)) && any(light > 0.0)) {
        const float4 lit = gStorageImages[params.output][pixel];
        gStorageImages[params.output][pixel] = float4(lit.rgb + light, lit.a);
        if (params.glassLeftover != nullptr) {
            // Decision 0200, on top of the face's own glow (glassReflections; 0 where it has none).
            params.glassLeftover[pixelIndex] = packRgb9e5(unpackRgb9e5(params.glassLeftover[pixelIndex]) + light);
        }
    }
}

// One step of the glass layer's filter at a curved glass face's pixel (decision 0216; RestirParams::
// glassFilterCurvedScale). The flat faces' filter doesn't fit a curved face, so before 0216 its layer reached the screen
// unfiltered and a cache cell's or a path's rare bright sample sparkled on a ball. Its history is read at the front
// reflection's paraxial virtual image and clipped in motion (decision 0224); these steps still take the grain one
// frame's history leaves. Taps are this frame's curved
// glass pixels on the same face by depth (within 2% a stride pixel). The first step caps the pixel's light at the scale
// times its brightest tap's (plus a small floor), an isolated sample's firefly cut; each of the first two steps then
// blurs it with the flat faces' kernel and luminance stop, a reach of 3 pixels.
// Source: the neighborhood firefly cut of NVIDIA NRD's REBLUR (its anti-firefly pass, structure only, decision 0030),
// and the à-trous steps of Dammertz et al. 2010, as glassLayerFilter.
float3 curvedGlassStep(RestirParams* params, uint2 pixel, float4 center, uint tag) {
    const float minimum = 0.01 / params.exposure;
    const int stride = int(params.glassFilterStride);
    const float kernel[2] = { 1.0 / 2.0, 1.0 / 4.0 };
    float3 own = center.rgb;
    float brightest = 0.0;
    bool found = false;
    float3 sum = float3(0.0);
    float weights = 0.0;
    float4 taps[9];
    bool valid[9];
    for (int i = 0; i < 9; ++i) {
        const int2 offset = int2(i % 3 - 1, i / 3 - 1);
        const int2 tap = int2(pixel) + offset * stride;
        valid[i] = false;
        taps[i] = float4(0.0);
        if (i == 4 || any(tap < 0) || any(tap >= int2(params.size))) {
            continue;
        }
        const uint2 words = params.glassFilterIn[uint(tap.y) * params.size.x + uint(tap.x)];
        const float4 other = float4(unpackRgb9e5(words.x), halfToFloat(words.y >> 16));
        if ((words.y & 0xFFFFu) != tag || !(other.w < 0.0) ||
            abs(other.w - center.w) > 0.02 * float(stride) * abs(center.w)) {
            continue;
        }
        valid[i] = true;
        taps[i] = other;
        brightest = max(brightest, signalLevel(other.rgb));
        found = true;
    }
    if (stride == 1 && found) {
        const float cap = params.glassFilterCurvedScale * brightest + minimum;
        const float level = signalLevel(own);
        own = level > cap ? own * (cap / level) : own;
    }
    const float centerLevel = signalLevel(own);
    sum = kernel[0] * kernel[0] * own;
    weights = kernel[0] * kernel[0];
    for (int i = 0; i < 9; ++i) {
        if (!valid[i]) {
            continue;
        }
        const int2 offset = int2(i % 3 - 1, i / 3 - 1);
        const float otherLevel = signalLevel(taps[i].rgb);
        const float relative = abs(otherLevel - centerLevel) /
                               (params.glassFilterSigma * max(max(otherLevel, centerLevel), minimum));
        const float w = kernel[abs(offset.x)] * kernel[abs(offset.y)] * exp(-relative * relative);
        sum += w * taps[i].rgb;
        weights += w;
    }
    return sum / weights;
}

// The glass layer's spatial filter (the design notes, stage 2): one step of an edge-avoiding à-trous filter
// over the layer after its history, a 3 x 3 kernel (1/4, 1/2, 1/4 each way) at RestirParams::glassFilterStride. What the history leaves is
// the radiance cache's cells' slowly changing error, cell-sized patches independent from cell to cell, which only an
// average over cells removes. Only a flat face's pixels are filtered (a virtual depth, as the history reads them), and
// each tap must be a glass pixel this frame seen through the same facets (glassFilterTag), show the same reflected
// surface (its virtual depth within 2%), and be near the center's light (the luminances' relative difference against glassFilterSigma, squared
// in a Gaussian: a light's reflection doesn't spread). The last step adds the result to the lit view (and to
// glassLeftover for dispersion's bands).
// Sources: Dammertz, Sewtz, Hanika and Lensch, "Edge-Avoiding À-Trous Wavelet Transform for fast Global Illumination
// Filtering", HPG 2010 (the B3 kernel at growing strides, edge-stopping weights); NVIDIA RTXPT's Docs/Design.md
// (a denoiser instance a layer).
// Dispatched over the whole image in 8 x 8 groups, not over the glass list: the list is in no order, and its taps'
// scattered reads made a step cost 0.3 ms in the glass room. A pixel that isn't glass this frame returns at once.
[shader("compute")]
[numthreads(8, 8, 1)]
void glassLayerFilter(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 pixel = threadId.xy;
    if (params.glassFilterOut == nullptr || any(pixel >= params.size)) {
        return;
    }
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const uint stamp = glassFrameStamp(params.frameIndex);
    const uint own = params.glassHistory[pixelIndex].y;
    if ((own >> 16) != stamp) {
        return;
    }
    const uint tag = glassFilterTag(stamp, glassHistoryKey(own));
    const uint2 centerWords = params.glassFilterIn[pixelIndex];
    const float4 center = float4(unpackRgb9e5(centerWords.x), halfToFloat(centerWords.y >> 16));
    float3 light = center.rgb;
    if (center.w > 0.0) {
        const float centerLevel = signalLevel(center.rgb);
        const float minimum = 0.01 / params.exposure;
        const int stride = int(params.glassFilterStride);
        const float kernel[2] = { 1.0 / 2.0, 1.0 / 4.0 };
        float3 sum = float3(0.0);
        float weights = 0.0;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                const int2 tap = int2(pixel) + int2(dx, dy) * stride;
                if (any(tap < 0) || any(tap >= int2(params.size))) {
                    continue;
                }
                const uint tapIndex = uint(tap.y) * params.size.x + uint(tap.x);
                const uint2 words = params.glassFilterIn[tapIndex];
                if ((words.y & 0xFFFFu) != tag) {
                    continue; // not glass this frame (its layer is another frame's), or other facets
                }
                const float4 other = float4(unpackRgb9e5(words.x), halfToFloat(words.y >> 16));
                if (!(other.w > 0.0) || abs(other.w - center.w) > 0.02 * float(stride) * center.w) {
                    continue;
                }
                const float otherLevel = signalLevel(other.rgb);
                const float relative = abs(otherLevel - centerLevel) /
                                       (params.glassFilterSigma * max(max(otherLevel, centerLevel), minimum));
                const float w = kernel[abs(dx)] * kernel[abs(dy)] * exp(-relative * relative);
                sum += w * other.rgb;
                weights += w;
            }
        }
        light = weights > 0.0 ? sum / weights : center.rgb;
    } else if (center.w < 0.0 && params.glassFilterStride <= 2u) {
        light = curvedGlassStep(params, pixel, center, tag);
    }
    params.glassFilterOut[pixelIndex] = uint2(packRgb9e5(light), centerWords.y);
    if (params.glassFilterLast != 0 && all(isfinite(light)) && any(light > 0.0)) {
        const float4 lit = gStorageImages[params.output][pixel];
        gStorageImages[params.output][pixel] = float4(lit.rgb + light, lit.a);
        if (params.glassLeftover != nullptr) {
            // Decision 0200, on top of the face's own glow (glassReflections; 0 where it has none).
            params.glassLeftover[pixelIndex] = packRgb9e5(unpackRgb9e5(params.glassLeftover[pixelIndex]) + light);
        }
    }
}

static const uint kCoatGatherRays = 24; // coatGather's segments, a face or a surface each: a gem's inner reflections too
// How often a bounce that the cache couldn't end goes on (gatheredLight's OpenBounce). In the Backrooms it is 0.6% of
// the light in a coat; followed every time it cost 4 ms at 1440p with the coat filling the view.
static const float kCoatOpenChance = 0.25;

// The light along the mirror ray of a smooth coat, times `weight` (decision 0252): each surface the ray finds is lit at
// the point (gatheredLight), its emission whole, as the camera would see it. Glass, panes, and delta mirrors send the
// ray on, by one branch whose chance cancels its share. A smooth coat on what the ray finds is a mirror again: its base
// is lit without it and the ray goes on along the coat's reflection, while that keeps over kGlassTreeCutoff of the
// light; as one of the bounce's samples it is taken once in 25 times. Rough glass takes its own light sample and
// scatters the ray, which from there is an indirect path's (glassPathStep's rules): emission by MIS, no display-only or
// receive-only surface, the cache where it reads, and the clamp. So is a gathered bounce the cache couldn't end.
// `firstDistance`: the first segment's length (0 for a miss), the reflection's virtual depth past the coat.
// `firstKey`: which object that segment found, in the 10 high bits the layer's history keeps (storedFacetKey), 1 or more
// there; 0 for a miss.
// `glow`: the emission the camera sees sharply, but for what a random choice reached: exact every frame, so it takes no
// history, where a highlight on a curved coat smeared (decision 0255). The light-only emitters that coats seen in this
// one mirror are in it.
// Source: final gathering, as gatheredLight; the ray followed through deltas is Whitted, "An Improved Illumination Model
// for Shaded Display", CACM 1980.
float3 coatGather(RestirParams* params, SceneTables scene, float3 from, float3 toward, float3 weight, float travelled,
                  uint pixelSeed, out float firstDistance, out uint firstKey, inout float3 glow) {
    firstDistance = 0.0;
    firstKey = 0u;
    bool exact = true; // no random choice so far
    float3 seen = float3(0.0);      // the light the camera sees sharply
    float3 scattered = float3(0.0); // and the light past rough glass
    float3 start = from;
    uint body = kOutsideGlass;
    PathVertexMis previous = noPathVertex(); // what the ray left; its cameraChain: sharp so far
    previous.delta = true;
    previous.cameraChain = true;
    uint segmentSeed = restirRaySeed(pcgHash(pixelSeed ^ 0x7F4A7C15u), params.frameIndex, kBsdfCandidateSegment);
    bool counted = false; // the next surface's emission is
    [loop]
    for (uint ray = 0; ray < kCoatGatherRays; ++ray) {
        const uint raySeed = pcgHash(pixelSeed ^ (0x7F4A7C15u + ray));
        const PaneWalk walk = tracePath(scene, from, toward, kMipZero, segmentSeed, true);
        segmentSeed = restirRaySeed(pcgHash(raySeed ^ 0x9E3779B9u), params.frameIndex, kBsdfCandidateSegment);
        const PathHit hit = walk.hit;
        if (!hit.hit || walk.blocked) {
            break;
        }
        if (ray == 0) {
            firstDistance = hit.distance;
            firstKey = (1u + pcgHash(hit.geometry ^ (hit.instance * 0x9E3779B9u)) % 1023u) << 22;
        }
        exact = exact && !(walk.chance < 1.0);
        previous.bsdfPdf *= walk.chance; // as nextPathHit: the panes' chance is in the light sample's weight too
        weight *= walk.tint;
        travelled += hit.distance;
        const bool sharp = previous.cameraChain;
        const PrimaryHit record = pathPrimaryHit(params, hit);
        // Its textures at the pixel's cone, as wide as on a flat mirror.
        RestirSurface surface = buildPathSurface(params, record, toward, false, params.pixelSpread * travelled);
        const float4 draw = restirSample(raySeed, kGlassGatherGroup, params.frameIndex);
        const float3 u = draw.xyz;
        if (isPane(scene, hit.geometry)) {
            // The walk chose the pane's reflection, by the chance that cancels its reflectance.
            exact = false;
            toward = surface.frame.toWorld(float3(-surface.woLocal.x, -surface.woLocal.y, surface.woLocal.z));
            if (!(dot(toward, surface.geometricNormal) > 0.0)) {
                break;
            }
            previous.delta = true;
            start = surface.position;
            from = surface.rayOrigin;
            continue;
        }
        if (!surface.glass && body != kOutsideGlass) {
            weight *= glassAbsorption(params.materials[body], hit.distance);
            body = kOutsideGlass;
        }
        float3 light = float3(0.0); // what this surface sends back, times the weight
        if (any(surface.emission > 0.0) && !counted) {
            const float3 arrival = surface.glass ? glassArrival(params, surface, start) : float3(1.0);
            light = weight * arrival * surface.emission *
                    pathEmissionWeight(params, lightSelection(params), previous, record, surface.position, toward);
            if (sharp && exact) {
                glow += light;
                light = float3(0.0);
            }
        }
        counted = false;
        // What goes on, and its direction.
        float3 onward = float3(0.0);
        bool ends = false;
        if (surface.glass) {
            const GlassStep step =
                glassPathStep(params, scene, lightSelection(params), surface, start,
                              restirSample(raySeed, kGlassGatherGroup + 1, params.frameIndex).xyz,
                              restirRaySeed(raySeed, params.frameIndex, kShadowSegment + 10), u);
            // Rough glass's own light sample.
            scattered += weight * step.light;
            exact = false;
            if (step.valid) {
                onward = weight * step.weight;
                toward = step.direction;
                from = step.rayOrigin;
                body = leavesInside(surface, toward) ? surface.glassMaterial : kOutsideGlass;
                previous = step.vertex;
                previous.cameraChain = sharp && step.delta;
            }
        } else if (surface.reflects && (sharp || !surface.receiveOnly)) {
            float3 cached;
            float3 local = float3(0.0, 0.0, 1.0);
            if (!sharp && pathCacheLight(params, surface,
                                         surfaceCacheCellSize(params, surface) * float(1u << VCPT_CACHE_COARSE_LEVELS),
                                         cached)) {
                light += weight * cached;
            } else if (surface.bsdf.smooth && surface.bsdf.metallic >= 1.0 && !surface.bsdf.hasCoat() &&
                       !surface.bsdf.hasSheen()) {
                const BsdfSample next = surface.bsdf.sample(surface.woLocal, u);
                onward = next.valid ? weight * next.weight : float3(0.0);
                local = next.wi;
            } else {
                RestirSurface base = surface;
                base.bsdf.separateCoat();
                base.view = base.bsdf.outgoing(base.woLocal);
                if (base.bsdf.coatSeparated() && ray + 1 < kCoatGatherRays) {
                    onward = weight * base.bsdf.coatMirror(base.view, local);
                }
                if (sharp) {
                    const float3 mirrored = weight * coatLightOnly(params, scene, base, raySeed);
                    glow += exact ? mirrored : float3(0.0);
                    seen += exact ? float3(0.0) : mirrored;
                }
                if (max(onward.x, max(onward.y, onward.z)) > kGlassTreeCutoff) {
                    surface = base;
                } else {
                    onward = float3(0.0);
                }
                // Half the candidates glass's reflections take, for 4% of the light head on; twice as many on a light
                // fixture's model, a few pixels lit by one emitter among many, whose misses showed as holes in the lamp.
                const uint candidates = surface.receiveOnly ? 2u * params.glassGather : max(params.glassGather / 2u, 1u);
                OpenBounce rest;
                light += gatheredLight(params, scene, surface, weight, raySeed, sharp ? candidates : 1u, rest);
                // The open bounce goes on by a chance, in place of the coat's reflection where there is one. A draw of its
                // own: u.x picked the bounce's lobe, and shared with it kept specular bounces and dropped diffuse ones.
                if (rest.open && draw.w < kCoatOpenChance) {
                    if (sharp) {
                        seen += light;
                    } else {
                        scattered += light;
                    }
                    weight *= rest.throughput / kCoatOpenChance;
                    start = surface.position;
                    from = rest.from;
                    toward = rest.toward;
                    body = rest.body;
                    segmentSeed = rest.seed;
                    previous.delta = false;
                    previous.cameraChain = false;
                    counted = true;
                    continue;
                }
                onward *= rest.open ? 1.0 / (1.0 - kCoatOpenChance) : 1.0;
            }
            toward = surface.frame.toWorld(local);
            ends = !(dot(toward, surface.geometricNormal) > 0.0);
            from = surface.rayOrigin;
            previous.delta = true;
        }
        if (sharp) {
            seen += light;
        } else {
            scattered += light;
        }
        if (ends || !any(onward > 0.0)) {
            break;
        }
        weight = onward;
        start = surface.position;
    }
    return seen + clampGlassLight(params, scattered);
}

void addToLitView(RestirParams* params, uint2 pixel, float3 light) {
    if (all(isfinite(light)) && any(light > 0.0)) {
        const float4 lit = gStorageImages[params.output][pixel];
        gStorageImages[params.output][pixel] = float4(lit.rgb + light, lit.a);
    }
}

// The reflection of a smooth clear coat the camera sees directly (RestirParams::coatLayer, decision 0238), traced at
// every pixel: at 4% head on, one path in 25 took it, too few for a reflection that can't be shared between pixels,
// which came out as dots in motion. loadSurface decides which pixels, and leaves the coat's light out of every other
// estimator there (invariant 1). Written to the glass's layer, whose history reads it where its virtual image was and
// whose filter takes the grain, so the pixel joins the glass list after the glass's own pass has run over it.
// `gathers`: what it mirrors is lit at the point (coatGather, decision 0252). Else the reflection goes on as the
// indirect path (without the radiance cache, or RestirParams::glassGather 0): the delta's emission whole, and the light
// past it clamped, as a glass face's reflection.
// Source: the layer's, glassReflections (the delta branch taken always, at its weight).
void coatReflectionsPixel<let gathers : bool>(uint2 pixel, RestirParams* params) {
    if (any(pixel >= params.size) || params.glassLayer == nullptr) {
        return;
    }
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const PrimaryHit hit = decodePrimaryHit(params.hits[pixelIndex]);
    if (!hit.hit) {
        return;
    }
    const uint geometry = params.instances[hit.instance].firstGeometry + hit.localGeometry;
    if (!maySmoothCoat(params.materials[params.geometries[geometry].material])) {
        return;
    }
    const RestirSurface surface = loadSurface(params, pixelIndex);
    if (!surface.reflects) {
        return;
    }
    // Its own decisions, apart from the indirect path's at this pixel.
    const uint pixelSeed = pcgHash(restirPixelSeed(params, pixel) ^ 0x6C8E9CF5u);
    // What needs no history: the light-only emitters the coat mirrors, and the emission coatGather finds (its `glow`).
    float3 glow = coatLightOnly(params, sceneTables(params), surface, pixelSeed);
    if (!surface.bsdf.coatSeparated()) {
        // Seen through mirrors or glass: the rest of the coat's reflection is the indirect path's.
        addToLitView(params, pixel, pixelView(params, pixelIndex).throughput * glow);
        return;
    }
    uint slot;
    InterlockedAdd(params.glassList[3], 1u, slot);
    params.glassPixels[slot] = pixel.x | (pixel.y << 16);
    params.glassFaces[pixelIndex] = params.hits[pixelIndex];
    float3 local;
    const float weight = surface.bsdf.coatMirror(surface.view, local);
    const float3 direction = surface.frame.toWorld(local);
    float3 light = float3(0.0);
    float distance = 0.0;
    uint key = 0u;
    if (weight > 0.0 && dot(direction, surface.geometricNormal) > 0.0) {
        if (gathers) {
            light = coatGather(params, sceneTables(params), surface.rayOrigin, direction, float3(weight), hit.distance,
                               pixelSeed, distance, key, glow);
        } else {
            const GlassPathStart path = glassPathStart(params, sceneTables(params), surface.position, surface.rayOrigin,
                                                       direction, float3(weight), 1.0, true, pixelSeed);
            if (path.valid) {
                uint end;
                PathFirstVertex first;
                bool goesOn;
                const float3 incoming =
                    traceIndirect<false, false>(params, path.bounce, path.position, path.direction, path.weight, 0.0,
                                                true, true, 1.0, false, float3(0.0), float3(0.0), pixelSeed, pixel, end,
                                                first, goesOn, true);
                light = clampGlassLight(params, weight * incoming) + weight * first.emission;
                distance = path.bounce.distance;
            }
        }
    }
    if (params.glassKeys != nullptr) {
        params.glassKeys[pixelIndex] = key;
    }
    params.glassLayer[pixelIndex] = float4(all(isfinite(light)) ? light : float3(0.0),
                                           glassLayerDepth(params, hit, surface.position, distance));
    addToLitView(params, pixel, glow);
    if (params.glassLeftover != nullptr) {
        params.glassLeftover[pixelIndex] = packRgb9e5(all(isfinite(glow)) ? glow : float3(0.0));
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void coatReflections(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    coatReflectionsPixel<false>(threadId.xy, params);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void coatReflectionsGathered(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    coatReflectionsPixel<true>(threadId.xy, params);
}

// glassReflections' dispatch: a group for each 64 listed glass pixels, in rows (core.ThreadTiling): at 4K a view
// more than half glass lists over 65,535 groups.
[shader("compute")]
[numthreads(1, 1, 1)]
void glassArguments(uniform RestirParams* params) {
    const uint3 groups = rowedGroups((params.glassList[3] + 63u) / 64u);
    params.glassList[0] = groups.x;
    params.glassList[1] = groups.y;
    params.glassList[2] = groups.z;
}

// The listed threads' paths, from the start (the first pass stopped them at the bounce hit): the ordinary list, then
// the glass list from the top down. Path regeneration: each lane takes one vertex of its path a step, and a lane whose
// path has ended takes the next listed path from a shared counter at once, instead of waiting for the warp's longest.
// Paths through glass run from 1 to past 48 vertices, and with a path a lane at a time the lanes of a warp worked 21% of
// its steps (the Backrooms' diamond, still, 1440p); one path a warp, the pass took 14.9 ms against 54.7.
// Sources: Novák, Havran and Dachsbacher, "Path Regeneration for Interactive Path Tracing", Eurographics 2010 short
// papers (a finished path's lane starts a new one inside the same loop); Aila and Laine, "Understanding the Efficiency
// of Ray Traversal on GPUs", HPG 2009 (persistent threads fetching work from a global counter).
void continueListed<let caustics : bool>(uint3 threadId, RestirParams* params) {
    const uint listed = params.continuationCounts[kContinuationIndirect];
    const uint total = listed + params.continuationCounts[kContinuationIndirectGlass];
    IndirectThreadWork work;
    bool active = false;
    [loop]
    while (true) {
        if (!active) {
            uint i;
            InterlockedAdd(params.continuationCounts[kContinuationIndirectNext], 1u, i);
            if (i >= total) {
                break;
            }
            const uint2 thread = listedThread(params, i < listed ? i : continuationTop(params) - (i - listed));
            uint2 pixel;
            indirectThreadPixel(params, thread, pixel);
            work = beginIndirectThread<caustics>(params, thread, pixel);
            if (!work.traced) {
                finishIndirectThread(params, work);
                continue;
            }
            active = true;
        }
        if (stepIndirect<false, caustics>(params, work.path)) {
            finishIndirectThread(params, work);
            active = false;
        }
    }
}

// The paths `main` listed, whole. A fixed dispatch: their number isn't known on the CPU, and it's every thread only
// while the cache is cold or off.
[shader("compute")]
[numthreads(64, 1, 1)]
void continuePaths(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    continueListed<false>(threadId, params);
}

// The same with manifold next event estimation's MIS on the caustics the paths find (passes.Caustics), picked where
// some material is glass with RealtimeSettings::causticMnee: the MIS code costs registers and local memory, so scenes
// without it don't carry them.
[shader("compute")]
[numthreads(64, 1, 1)]
void continuePathsCaustics(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    continueListed<true>(threadId, params);
}
