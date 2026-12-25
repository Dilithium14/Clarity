// The radiance cache's training paths (plan: Real-time frame pipeline, pass 9, "Training paths"; the design notes, "Training paths (pass 8a)"; decisions 0047, 0053 and 0104): one pixel per tile
// traces a path from its primary hit, as the reference does (light BVH next event estimation with MIS, BSDF sampling,
// Russian roulette), and writes each of its first vertices' reflected light into that vertex's cache entry. With
// self-training (decision 0104) the path ends in the cache a vertex or two on; without, it runs in full, as below. A
// vertex's own emission is never part of what it writes (invariant 1's cache rule): the light
// reflected toward the vertex before it, L_r(x_i) = NEE(x_i) + f cos / p · (emission found at x_{i+1}, MIS-weighted,
// + L_r(x_{i+1})), computed backward once the path ends. The path runs on past the vertices it writes, up to the
// reference's bounce limit, so what they write isn't cut short (decision 0053). Each write is one sample of its cell's
// mean, so the cache holds the reference's reflected light up to its cells' spatial and temporal averaging.
//
// Which pixels: one per tile of RestirParams::cacheTrainingTile pixels on a side (VCPT_CACHE_TRAINING_TILE, 5, by
// default: 4%), at one offset for the whole frame, drawn anew each frame; and with the disocclusion boost a second at
// another offset where the shared reprojection found no history, so the cache warms where the camera reveals what it
// hadn't seen (plan: Disocclusion).
// Sources: Müller, Rousselle, Novák and Keller, "Real-time Neural Radiance Caching for Path Tracing", SIGGRAPH 2021,
// §3.5 (a sparse set of training paths, one per screen tile at a random offset; every vertex a training target);
// SHaRC 1.8.3, docs/Integration.md (structure only, decision 0030: about 4% of pixels; radiance propagated back to
// earlier vertices); pbrt-v4's PathIntegrator::Li (the path loop); self-training: Müller et al., §3.4, and SHaRC's
// cache resampling (SharcCommon.h, current main; structure only, decision 0030: the update pass ends at a depth drawn
// from 1 to SHARC_PROPAGATION_DEPTH, 2, and writes the cell's mean back along the path).

import bsdf.Frame;
import bsdf.StandardBsdf;
import core.Bindless;
import core.Hash;
import core.HashGrid;
import core.Lights;
import core.Manifold;
import core.RadianceCache;
import core.RayOffset;
import core.Reprojection;
import core.Scene;
import core.ThreadTiling;
import core.Trace;
import passes.Caustics;
import passes.RestirCommon;

// Macros don't travel through an import (the structs come with passes.RestirCommon).
#include "shared/CacheConstants.h"
#include "shared/Scene.h"

static const uint kTrainingRecords = VCPT_CACHE_TRAINING_RECORDS;
static const uint kTrainingMaxVertices = VCPT_CACHE_TRAINING_MAX_VERTICES;

// A training path's decisions at vertex d (the primary hit is d = 0): a light selection, its point and Russian
// roulette in one Sobol group, the BSDF's lobe and direction in the next. Past ReSTIR's (0, 1, 256 and up) and the
// indirect path's (8 to 9 + 2 · 63). The second path of a tile (the boost) takes its own pixel's seeds.
uint trainingLightGroup(uint depth) {
    return 1024 + 2 * depth;
}

uint trainingBsdfGroup(uint depth) {
    return 1025 + 2 * depth;
}

// The ray segments of vertex d, for their hashed alpha decisions (invariant 4). Past ReSTIR's and the indirect path's.
uint trainingRaySegment(uint depth) {
    return 512 + 2 * depth;
}

uint trainingShadowSegment(uint depth) {
    return 513 + 2 * depth;
}

// Whether a self-training path with footprint `spread` may end in the cache at `surface` (decision 0104): by the
// indirect path's rule (decision 0054), a vertex rough enough where the footprint has reached the cell's width, since a
// narrower lobe would read a whole cell's mean for light it sees sharply (the mirror corridor's blocks: 5.9% without
// the footprint, at any share of paths). And cells that read each other hold on to light that's gone, so within a
// history's length of a light or occluder change the path runs in full, as the cut entries need (a light switched off
// read +52% without this).
bool selfTrainingCanEnd(RestirParams* params, RestirSurface surface, float spread) {
    if (spread < surfaceCacheCellSize(params, surface) || !cacheRoughEnough(params, surface)) {
        return false;
    }
    return params.lightChangeCount == 0 ||
           (lightChangesAt(params, surface.position, VCPT_CACHE_HISTORY_FRAMES) == 0u &&
            !occluderAt(params, surface.position));
}

// The surface a training path starts from (decision 0161): the pixel's primary hit, seen from a cosine-distributed
// direction about `normal` (its geometric normal, turned toward the camera) instead of the camera's, as a path vertex
// (mip-0 textures and normals, as the reference reads them). A cell is keyed by position and normal alone, so its mean
// is over the directions its writers' paths left it in, and every read is a path vertex's: a ray from another surface,
// whose arrivals come about cosine distributed (the projected solid angle of what surrounds it). Written toward the
// camera, the primary vertex's light was the camera's alone: in the Backrooms' dark room the camera sees the carpet
// and walls at grazing angles, where their coat mirrors the slit's light, so every cell the camera sees took more than
// any path reading it would, and self-training (decision 0104) compounded that a bounce at a time, to 1.6 times the
// reference. The camera's filtered normal map, which brightens grazing light, stays out of the cache the same way.
// Sources: Müller, Rousselle, Novák and Keller, "Real-time Neural Radiance Caching for Path Tracing", SIGGRAPH 2021
// (the cache's inputs include the scattered direction, since what a surface reflects depends on it; a cell without
// one has to stand for its readers' directions); the direction by bsdf.Frame's sampleCosineHemisphere (pbrt-v4's).
RestirSurface trainingStartSurface(RestirParams* params, PrimaryHit hit, float3 normal, uint pixelSeed) {
    const uint hash = pcgHash(pixelSeed ^ pcgHash(params.frameIndex ^ 0x56494557u));
    const float3 local = sampleCosineHemisphere(float2(hashToUnitFloat(hash), hashToUnitFloat(pcgHash(hash))));
    const float3 tangent = perpendicularUnit(normal);
    const float3 toward = tangent * local.x + cross(normal, tangent) * local.y + normal * local.z;
    return buildPathSurface(params, hit, -toward);
}

// The surface a training path starts from at `pixelIndex`: trainingStartSurface's with the random view, else the
// camera's. False where the pixel has no surface.
bool trainingSurface(RestirParams* params, uint pixelIndex, uint pixelSeed, out RestirSurface surface) {
    if (params.cacheTrainingRandomView != 0) {
        // The camera's view of the surface never enters the path: only the side it sees, from the triangle alone.
        float3 position;
        float3 geometricNormal;
        if (!loadSurfacePlane(params, pixelIndex, position, geometricNormal)) {
            surface = loadWholeSurface(params, pixelIndex);
            surface.reflects = false;
            return false;
        }
        surface = trainingStartSurface(params, decodePrimaryHit(params.hits[pixelIndex]), geometricNormal, pixelSeed);
    } else {
        surface = loadWholeSurface(params, pixelIndex);
    }
    return true;
}

// A written training vertex whose caustic estimate needs a walk (decisions 0176 and 0177): its manifold sample's seed
// crosses two smooth glass faces, or its BSDF ray found emission through them (`chainLight`, before its MIS weight,
// with the chain's first face, the emitter, the point and the direction's density). The start vertex (`depth` 0) is
// rebuilt from its pixel as training's start; a later one from its hit and the direction that reached it. Stored as
// kCausticTrainingWords words in RestirParams::causticPixels past the pixels ReSTIR shade lists for manifold samples
// (causticTrainingWords), counted in causticList's eighth word.
struct CausticTraining {
    uint pixelIndex;
    uint depth;
    bool seeded;
    bool chain;
    uint emitter;
    float pdf;
    float3 chainLight;
    float3 firstGlass;
    float3 lightPoint;
    uint4 hit;        // a later vertex's hit, as encodeTrainingHit packs it
    float3 direction; // and the direction that reached it
    // With causticCachePaths: the vertex's ordinary cell and coarser cell, whose sample the walk writes (the light the
    // training path found, from storeCausticOrdinary, plus the caustic estimate), or kNoCacheEntry.
    uint entry;
    uint coarseEntry;
    float wavelength; // the training path's when its chain found the light (decision 0201), 0 without
};

static const uint kCausticTrainingWords = 28;
static const uint kNoCausticWalk = 0xFFFFFFFFu;

CausticTraining noCausticTraining(uint pixelIndex) {
    CausticTraining walk;
    walk.pixelIndex = pixelIndex;
    walk.depth = 0;
    walk.seeded = false;
    walk.chain = false;
    walk.emitter = VCPT_NO_EMITTER;
    walk.pdf = 0.0;
    walk.chainLight = float3(0.0);
    walk.firstGlass = float3(0.0);
    walk.lightPoint = float3(0.0);
    walk.hit = uint4(0);
    walk.direction = float3(0.0);
    walk.entry = kNoCacheEntry;
    walk.coarseEntry = kNoCacheEntry;
    walk.wavelength = 0.0;
    return walk;
}

// A path hit with its barycentrics whole, so the walk rebuilds the very surface training saw (the distance goes with
// the instance's word: the surface reads it for nothing but its cone).
uint4 encodeTrainingHit(PrimaryHit hit) {
    return uint4((hit.instance & 0xFFFFFFu) | (hit.localGeometry << 24), hit.primitive, asuint(hit.barycentrics.x),
                 asuint(hit.barycentrics.y));
}

PrimaryHit decodeTrainingHit(uint4 words, float distance) {
    PrimaryHit hit;
    hit.hit = true;
    hit.instance = words.x & 0xFFFFFFu;
    hit.localGeometry = words.x >> 24;
    hit.primitive = words.y;
    hit.barycentrics = asfloat(words.zw);
    hit.distance = distance;
    hit.replaced = false;
    return hit;
}

// The listed vertices' capacity: one for each training path, the disocclusion boost's included (RealtimeFrame's
// caustic pixels). A vertex past it keeps no sample of its caustic cell this frame.
uint causticTrainingCapacity(RestirParams* params) {
    const uint tile = params.cacheTrainingTile;
    return 2u * ((params.size.x + tile - 1u) / tile) * ((params.size.y + tile - 1u) / tile);
}

// Training's walks, in causticPixels past ReSTIR shade's list of pixels for manifold samples at the camera's hit (none
// with the caustic cells there).
uint* causticTrainingWords(RestirParams* params, uint slot) {
    const uint shadeList = params.causticMnee == kCausticsCache ? 0u : params.size.x * params.size.y;
    return params.causticPixels + shadeList + kCausticTrainingWords * slot;
}

void storeCausticTraining(RestirParams* params, uint slot, CausticTraining walk, float distance) {
    uint* words = causticTrainingWords(params, slot);
    words[0] = walk.pixelIndex;
    words[1] = (walk.seeded ? 1u : 0u) | (walk.chain ? 2u : 0u) | (walk.depth << 2u);
    words[2] = walk.emitter;
    words[3] = asuint(walk.pdf);
    words[4] = asuint(walk.chainLight.x);
    words[5] = asuint(walk.chainLight.y);
    words[6] = asuint(walk.chainLight.z);
    words[7] = asuint(walk.firstGlass.x);
    words[8] = asuint(walk.firstGlass.y);
    words[9] = asuint(walk.firstGlass.z);
    words[10] = asuint(walk.lightPoint.x);
    words[11] = asuint(walk.lightPoint.y);
    words[12] = asuint(walk.lightPoint.z);
    words[13] = walk.hit.x;
    words[14] = walk.hit.y;
    words[15] = walk.hit.z;
    words[16] = walk.hit.w;
    words[17] = asuint(distance);
    words[18] = asuint(walk.direction.x);
    words[19] = asuint(walk.direction.y);
    words[20] = asuint(walk.direction.z);
    words[21] = walk.entry;
    words[22] = walk.coarseEntry;
    words[26] = asuint(walk.wavelength);
}

// The listed vertex's ordinary sample as training found it (divided as its write would be), for the walk to add its
// caustic estimate to.
void storeCausticOrdinary(RestirParams* params, uint slot, float3 sample) {
    uint* words = causticTrainingWords(params, slot);
    words[23] = asuint(sample.x);
    words[24] = asuint(sample.y);
    words[25] = asuint(sample.z);
}

float3 loadCausticOrdinary(RestirParams* params, uint slot) {
    uint* words = causticTrainingWords(params, slot);
    return asfloat(uint3(words[23], words[24], words[25]));
}

CausticTraining loadCausticTraining(RestirParams* params, uint slot, out float distance) {
    uint* words = causticTrainingWords(params, slot);
    CausticTraining walk;
    walk.pixelIndex = words[0];
    walk.seeded = (words[1] & 1u) != 0u;
    walk.chain = (words[1] & 2u) != 0u;
    walk.depth = words[1] >> 2u;
    walk.emitter = words[2];
    walk.pdf = asfloat(words[3]);
    walk.chainLight = asfloat(uint3(words[4], words[5], words[6]));
    walk.firstGlass = asfloat(uint3(words[7], words[8], words[9]));
    walk.lightPoint = asfloat(uint3(words[10], words[11], words[12]));
    walk.hit = uint4(words[13], words[14], words[15], words[16]);
    distance = asfloat(words[17]);
    walk.direction = asfloat(uint3(words[18], words[19], words[20]));
    walk.entry = words[21];
    walk.coarseEntry = words[22];
    walk.wavelength = asfloat(words[26]);
    return walk;
}

// A training vertex's caustic noise: its manifold sample's group, and the seed its walk's rays and cell write take.
// The start vertex's is the camera's own (decision 0176's measurements); a later one's is past the training path's own
// groups (1024 to 1024 + 2 · 63).
uint causticTrainingGroup(uint depth) {
    return depth == 0u ? kCausticGroup : 1200u + depth;
}

uint causticTrainingSeed(uint pixelSeed, uint depth) {
    return depth == 0u ? pixelSeed : pcgHash(pixelSeed ^ (depth * 0x9E3779B9u));
}

// One sample of a vertex's caustic cell, its light already divided by the albedo (causticCellAlbedo), inserted whether
// it holds light or not: a cell made only by light would miss the zeros drawn before it existed, and where few
// training paths start (the far floor, in wide cells) it was evicted between its rare light samples and made again by
// the next, so it held little else: blocks there read up to 93% bright. Every written vertex gets a caustic twin, one
// entry beside its ordinary cell (decision 0177), and with lightOnlyCausticCells the start vertex a second for
// light-only emitters' share (`lightOnly`), which only the camera's hit reads.
void writeCausticCell(RestirParams* params, float3 position, float3 geometricNormal, float3 demodulated, uint seed,
                      bool lightOnly) {
    if (!all(isfinite(demodulated))) {
        return;
    }
    const GpuRadianceCache cache = params.cache;
    const CacheHashes hashes = causticCacheHashes(params, position, geometricNormal, lightOnly);
    const uint entry = insertCacheEntry(cache.fingerprints, cache.capacityMask, hashes);
    if (entry == kNoCacheEntry) {
        return;
    }
    if (params.lightChangeCount > 0) {
        const uint stale = cache.moments[entry].y & 0xFFu;
        markCacheCut(cache.cuts, entry,
                     lightChangesAt(params, position, stale) |
                         (occluderAt(params, position) ? VCPT_LIGHT_CHANGE_OCCLUDER : 0u));
    }
    accumulateCacheSample(cache.accumulation, cache.squares, cache.overflow, cache.clampSamples != 0, entry,
                          demodulated, params.exposure,
                          pcgHash(seed ^ pcgHash(params.frameIndex ^ (lightOnly ? 0x4C4F4E4Cu : 0x43415553u))));
}

// Only the performance preset's camera reads them (RestirParams::causticMnee kCausticsCache): with manifold samples at
// the camera's hit the estimate goes into the ordinary cells alone (decision 0177).
void writeCausticCells(RestirParams* params, float3 position, float3 geometricNormal, uint depth, float3 demodulated,
                       float3 lightOnlyDemodulated, uint seed) {
    if (params.causticMnee != kCausticsCache) {
        return;
    }
    writeCausticCell(params, position, geometricNormal, demodulated, seed, false);
    if (depth == 0u && lightOnlyCausticCells(params)) {
        writeCausticCell(params, position, geometricNormal, lightOnlyDemodulated, seed, true);
    }
}

// Whether a vertex's manifold sample has a seed worth a walk: passes.Caustics' causticSeeded with the vertex's noise,
// but a light-only emitter's only where its twin is written (the start vertex, with lightOnlyCausticCells).
bool causticTrainingSeeded(RestirParams* params, RestirSurface surface, uint2 pixel, uint pixelSeed, uint depth) {
    const CausticSample sample = causticSample(params, surface, pixel, causticTrainingSeed(pixelSeed, depth),
                                               causticTrainingGroup(depth));
    if (!sample.valid || (sample.triangle.lightOnly && !(depth == 0u && lightOnlyCausticCells(params)))) {
        return false;
    }
    ManifoldPath path;
    return manifoldSeed(sceneTables(params), surface.rayOrigin, sample.point, path);
}

// A written vertex's caustic estimate once its BSDF ray's chain is done: listed for the walks (its slot, which then
// writes the vertex's ordinary sample too, with causticCachePaths), or a zero (kNoCausticWalk).
uint finishCausticTraining(RestirParams* params, CausticTraining walk, float distance, float3 position,
                           float3 geometricNormal, uint pixelSeed) {
    if (walk.seeded || walk.chain) {
        uint slot;
        InterlockedAdd(params.causticList[7], 1u, slot);
        if (slot < causticTrainingCapacity(params)) {
            storeCausticTraining(params, slot, walk, distance);
            return slot;
        }
        return kNoCausticWalk;
    }
    writeCausticCells(params, position, geometricNormal, walk.depth, float3(0.0), float3(0.0),
                      causticTrainingSeed(pixelSeed, walk.depth));
    return kNoCausticWalk;
}

// One written vertex: its entry, and what its reflected light is made of, in its own terms (throughput 1 at it).
struct TrainingRecord {
    uint entry;          // kNoCacheEntry: its window was full, or it isn't written
    uint coarseEntry;    // the coarser cell over it, or kNoCacheEntry (also where it's the same entry)
    float3 lightSample;  // NEE at the vertex
    float3 weight;       // f cos / p for the direction the path left it in, Russian roulette included
    float3 emissionNext; // the emission the next vertex showed along that direction, MIS-weighted
    uint walkSlot;       // its listed walk, which writes its sample, or kNoCausticWalk
};

struct TrainingStats {
    uint overflows;
    uint samples;
};

// Traces one training path from `pixel`'s primary hit and writes its first vertices' reflected light. With
// `glassPaths` false (the entry point `main`, for scenes without glass: SceneBindings::glass) a glass vertex ends the
// path instead: its sampling raised the pass's registers from 168 to 255 on every scene, 0.11 ms of 1.88 in the
// Backrooms (2026-12-02), so the frame picks the entry point `withGlass` only where a material is glass.
//
// With `caustics` (the entry point `withCaustics`, where some material is glass and RestirParams::causticMnee is
// kCausticsCache; decision 0176) the start vertex also writes its caustic cell: the light it reflects that arrived
// through two smooth glass faces of one object, as the camera's hit would take it with manifold samples (decision
// 0174): passes.Caustics' sample with its MIS weight, plus the emission this path's first BSDF ray finds through those
// faces with the complementary weight (causticPathWeight). Both walk the manifold, which one lane of a warp would do
// alone here, so a path whose sample has a seed or whose ray found such emission is listed (CausticTraining) and
// `causticWalks` finishes its estimate; any other writes zero here (writeCausticCells). The entry point runs
// wherever the twins are trained: for the camera's hit, or for paths that end in the cache (decision 0177).
//
// With RestirParams::causticCachePaths (decision 0177) a written vertex's ordinary cell leaves out the emission its
// own BSDF ray finds through smooth glass refractions alone (`chainTail`): its caustic twin takes it, with the vertex's
// manifold sample, and a cache read adds that twin where it is readable (pathCacheLight). Found by BSDF rays alone,
// that light is a rare bright sample, and a cell it lands in stays bright for its history: in glass's reflections
// such cells showed as clumps. The vertices before it still take it, as light their path reflected.
void trainPath<let glassPaths : bool, let caustics : bool>(RestirParams* params, uint2 pixel, inout TrainingStats stats) {
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const uint pixelSeed = restirPixelSeed(params, pixel);
    RestirSurface surface;
    if (!trainingSurface(params, pixelIndex, pixelSeed, surface)) {
        return;
    }
    // Nor from glass (M10 step 2): it has no cell, and its light is the paths' that cross it.
    if (!surface.reflects || surface.glass) {
        return;
    }
    const SceneTables scene = sceneTables(params);
    const LightSelection selection = lightSelection(params);
    const float3 camera = cameraPositionOf(params.viewToWorld);
    const GpuRadianceCache cache = params.cache;

    TrainingRecord records[kTrainingRecords];
    uint recordCount = 0;
    // Past the written vertices, the rest of the path's light in the last written vertex's next vertex's terms.
    float3 tail = float3(0.0);
    float3 tailThroughput = float3(1.0);
    float3 throughput = float3(1.0); // the whole path's, for Russian roulette
    float3 sinceWritten = float3(1.0); // since the last vertex that writes a cell (VCPT_TRAINING_ROULETTE_VERTEX)
    PathVertexMis previous = noPathVertex();
    PrimaryHit hit = decodePrimaryHit(params.hits[pixelIndex]);
    float3 direction = float3(0.0);
    // Self-training (decision 0104): the path ends in the cell it reaches at a vertex drawn from 1 to the depth, so what
    // a cell takes is a neighbor's mean rather than one random walk's heavy tail. Where light reaches a room only
    // through long paths, those few samples held most of a cell's light, and cells a bright sample had just reached
    // showed as blobs for as long as their history held it. A cell not yet readable lets the path go on, so a cold
    // cache fills from full paths.
    const uint selfHash = pcgHash(pixelSeed ^ pcgHash(params.frameIndex ^ 0x53454C46u));
    bool selfTraining = float(selfHash >> 8u) * (1.0 / 16777216.0) < params.cacheSelfTraining;
    const uint selfDepth = 1u + pcgHash(selfHash) % params.cacheSelfTrainingDepth;
    float spread = 0.0; // √a, Bekaert's footprint, as the indirect path's
    float3 previousPosition = surface.position;
    float previousPdf = 0.0;
    bool previousDelta = false;
    bool previousRough = true; // whether the vertex the path last left is rough enough for its cell's mean to stand in
    // Past a glass vertex nothing is written (a record's light must be the next record's, and glass has no cell): the
    // rest is the tail's, as past the record limit. And each glass crossing's radiance factor undone, for Russian
    // roulette (GlassStep::etaScale).
    bool pastGlass = false;
    float etaScale = 1.0;
    float3 passed = float3(0.0); // light-only emitters' light along the last ray (decision 0126)
    // The last written vertex's caustic estimate (`caustics`, `pending` until its BSDF ray's chain is done): whether
    // its manifold sample has a seed, then the chain of smooth refractions its BSDF ray follows, as passes.Indirect
    // tracks it, and what that chain found. Past glass nothing more is written, so only the last written vertex's ray
    // can follow such a chain.
    CausticTraining walk = noCausticTraining(pixelIndex);
    bool pending = false;
    float pendingDistance = 0.0;
    bool causticChain = false;
    uint causticCrossings = 0;
    // From the path's first dispersive glass on (decision 0201). Without VCPT_DISPERSION_TRAINING (decision 0205) it
    // starts below 0, which refracts at n_d and is never drawn: a cell averages a dispersed caustic's colors over its
    // width anyway, and a few colored samples made the cell a colored blob where the glass's leftover light reads the
    // cache undenoised (glassTreeToCache).
    float wavelength = (params.dispersionFlags & kDispersionTraining) != 0 ? 0.0 : -1.0;
    float3 causticWeight = float3(0.0); // the BSDF direction's f cos / p
    // The chain's vertex (for its twin's zero) and what its ray found through the glass alone, in the tail's terms.
    float3 chainPosition = float3(0.0);
    float3 chainNormal = float3(0.0);
    float3 chainTail = float3(0.0);
    float3 rayOrigin = float3(0.0); // where the last vertex's ray leaves from, on the side it goes
    bool lastWritten = false;       // whether the last vertex was written
    // The solid glass the path is inside, or kOutsideGlass, as passes.Indirect's paths track it: a segment ending on a
    // surface inside the glass takes the body's absorption.
    uint glassInside = kOutsideGlass;
    float3 lastWeight = float3(0.0); // its record's weight, which panes its ray crosses then tint (M10 step 3)
    for (uint depth = 0;; ++depth) {
        if (depth > 0) {
            // The ray the last vertex chose, traced here so the loop has one ray query site whatever the vertex was
            // (a glass vertex's second one cost the pass 6% on scenes without glass).
            // Through thin glass by the indirect path's rules (M10 step 3): each pane's tint on the segment's weight,
            // its t' on the density that sampled the ray; a pane that reflects is the hit.
            // Only the variant for scenes with glass or panes walks them (decision 0195).
            const PaneWalk panes = tracePathIf<glassPaths>(
                scene, rayOrigin, direction, kMipZero,
                restirRaySeed(pixelSeed, params.frameIndex, trainingRaySegment(depth - 1)), true);
            hit = pathHit(params, panes.hit);
            hit.hit = hit.hit && !panes.blocked;
            if (glassPaths && params.thinGlass != 0) {
                throughput *= panes.tint;
                if (lastWritten) {
                    lastWeight *= panes.tint;
                    records[depth - 1].weight = lastWeight;
                } else {
                    tailThroughput *= panes.tint;
                }
                previous.bsdfPdf *= panes.chance;
                previousPdf *= panes.chance;
            }
            // The light-only emitters the ray passed through (decision 0126): emission the ray found, as the next
            // vertex's own is counted.
            passed = float3(0.0);
            if (previous.findsLightOnly) {
                passed = pathLightOnlyEmission(params, scene, selection, previous, direction, hit.distance);
                if (lastWritten) {
                    records[depth - 1].emissionNext = passed;
                } else {
                    tail += tailThroughput * passed;
                }
            }
            if (!hit.hit) {
                break; // no environment in the real-time mode
            }
            surface = buildPathSurface(params, hit, direction);
            if (glassPaths && glassInside != kOutsideGlass && !surface.glass) {
                const float3 absorbed =
                    glassAbsorption(params.materials[glassInside], length(surface.position - previousPosition));
                throughput *= absorbed;
                if (lastWritten) {
                    lastWeight *= absorbed;
                    records[depth - 1].weight = lastWeight;
                } else {
                    tailThroughput *= absorbed;
                }
            }
            if (any(surface.emission > 0.0)) {
                const float3 emission =
                    surface.emission * pathEmissionWeight(params, selection, previous, hit, surface.position, direction);
                const bool chainEmission = caustics && causticChain && causticCrossings > 0 && recordCount > 0;
                if (depth <= recordCount) {
                    records[depth - 1].emissionNext = passed + emission;
                } else if (chainEmission && params.causticCachePaths != 0) {
                    chainTail += tailThroughput * emission;
                } else {
                    tail += tailThroughput * emission;
                }
                if (chainEmission) { // the vertex's twin's BSDF half
                    const GpuInstance instance = params.instances[hit.instance];
                    walk.emitter = emitterOfHit(instance, params.geometries[instance.firstGeometry + hit.localGeometry],
                                                hit.primitive, hit.barycentrics);
                    walk.chainLight = causticWeight * tailThroughput * emission;
                    walk.wavelength = wavelength;
                    walk.lightPoint = surface.position;
                    walk.chain = true;
                }
            }
            // A pane that reflected the ray (M10 step 3): a delta vertex, weight 1, never written (no cell holds a
            // mirror's light), as a glass vertex.
            if (glassPaths && params.thinGlass != 0 &&
                isPane(scene, params.instances[hit.instance].firstGeometry + hit.localGeometry)) {
                pastGlass = true;
                causticChain = false;
                if (depth + 1 >= kTrainingMaxVertices) {
                    break;
                }
                const GpuInstance instance = params.instances[hit.instance];
                const GpuGeometry geometry = params.geometries[instance.firstGeometry + hit.localGeometry];
                const SurfaceHit paneSurface =
                    reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics);
                const PaneCrossing pane =
                    paneCrossing(params.materials[geometry.material], paneSurface, direction, kMipZero);
                const float3 reflected = reflect(direction, pane.normal);
                if (dot(reflected, pane.geometricNormal) <= 0.0) {
                    break;
                }
                direction = reflected;
                previous = pathVertex(surface, reflected, 0.0, true);
                previousPosition = paneSurface.position;
                previousPdf = 0.0;
                previousDelta = true;
                previousRough = false;
                rayOrigin = offsetRayOrigin(paneSurface.position, pane.geometricNormal);
                lastWritten = false;
                continue;
            }
            if (surface.glass) {
                if (!glassPaths) {
                    break; // never in a scene without glass
                }
                // A glass vertex (M10 step 2, stage 3 part 1): the indirect path's rules (glassPathStep), never ending
                // in the cache, never written.
                pastGlass = true;
                if (depth + 1 >= kTrainingMaxVertices) {
                    break;
                }
                const float4 glassU = restirSample(pixelSeed, trainingLightGroup(depth), params.frameIndex);
                RestirSurface glassSurface = surface;
                const float3 spectral = disperseAtGlass(
                    params, glassSurface, wavelength,
                    restirSample(pixelSeed, kWavelengthNoiseGroup + 1, params.frameIndex).x);
                throughput *= spectral;
                tailThroughput *= spectral;
                sinceWritten *= spectral;
                const GlassStep step =
                    glassPathStep(params, scene, selection, glassSurface, previousPosition, glassU.xyz,
                                  restirRaySeed(pixelSeed, params.frameIndex, trainingShadowSegment(depth)),
                                  restirSample(pixelSeed, trainingBsdfGroup(depth), params.frameIndex).xyz);
                // The glass vertex is the last record's next vertex: its light reaches that record through the tail.
                tail += tailThroughput * step.light;
                if (!step.valid) {
                    break;
                }
                float3 glassWeight = step.weight;
                throughput *= step.weight;
                sinceWritten *= step.weight; // a glass vertex is never written
                etaScale *= step.etaScale;
                // The other vertices' roulette (below, decision 0204): off, or decided on the throughput since the last
                // written vertex or on the whole path's. Glass vertices took the whole path's whatever the setting.
                if (params.trainingRoulette != VCPT_TRAINING_ROULETTE_OFF) {
                    const float3 decider =
                        params.trainingRoulette == VCPT_TRAINING_ROULETTE_VERTEX ? sinceWritten : throughput;
                    const float largest = max(decider.x, max(decider.y, decider.z)) * etaScale;
                    if (largest < 1.0) {
                        const float q = max(0.0, 1.0 - largest);
                        if (glassU.w < q) {
                            break;
                        }
                        throughput /= 1.0 - q;
                        sinceWritten /= 1.0 - q;
                        glassWeight /= 1.0 - q;
                    }
                }
                tailThroughput *= glassWeight;
                if (caustics) {
                    causticCrossings += 1;
                    walk.firstGlass = causticCrossings == 1 ? surface.position : walk.firstGlass;
                    causticChain = causticChain && step.delta && dot(step.direction, surface.geometricNormal) < 0.0 &&
                                   causticCrossings <= kCausticVertices;
                }
                direction = step.direction;
                glassInside = leavesInside(surface, step.direction) ? surface.glassMaterial : kOutsideGlass;
                previous = step.vertex;
                previousPosition = surface.position;
                previousPdf = step.pdf;
                previousDelta = step.delta;
                previousRough = false;
                rayOrigin = step.rayOrigin;
                lastWritten = false;
                continue;
            }
            causticChain = false;
            if (caustics && pending) { // the last written vertex's chain is done
                records[walk.depth].walkSlot =
                    finishCausticTraining(params, walk, pendingDistance, chainPosition, chainNormal, pixelSeed);
                pending = false;
            }
            if (!surface.reflects) {
                break;
            }
            // A receive-only surface (decision 0127) reflects toward the camera only, so no cell before it takes its light.
            // Its own cells hold its reflected light, for a camera that sees it through sharp bounces: only paths that
            // start on it write them, since past the primary hit no vertex here is the camera's. A path through mirrors
            // to it writes nothing for it, which the indirect path's rule allows: a cell too thin to read lets it go on.
            if (surface.receiveOnly) {
                break;
            }
            // A delta sample adds nothing: its density is infinite (Bekaert et al.'s specular vertices).
            const float3 segment = surface.position - previousPosition;
            spread += previousDelta ? 0.0
                                    : sqrt(dot(segment, segment) /
                                           max(previousPdf * abs(dot(direction, surface.geometricNormal)), 1e-20));
            float3 cached;
            if (selfTraining && depth >= selfDepth && previousRough && selfTrainingCanEnd(params, surface, spread) &&
                pathCacheLight(params, surface, kNoCoarseCell, cached)) {
                tail += tailThroughput * cached;
                break;
            }
        }
        // A glossy lobe sees its light sharply, which a cell's mean would blur, so the path can't end at the vertex such a
        // lobe reaches. It can again past the next rough vertex: run in full instead, every rough vertex after a glossy
        // one took a random walk's heavy tail, and where the camera sees those cells in a near-mirror, one or two to a
        // pixel, they showed as blobs (the Backrooms' metal, decision 0124).
        previousRough = cacheRoughEnough(params, surface);
        const bool written = depth < kTrainingRecords && !pastGlass;
        if (written) {
            TrainingRecord record;
            const CacheKey key =
                cacheKey(surface.position, length(surface.position - camera), surface.geometricNormal,
                         params.cacheCellsPerDistance);
            record.entry = insertCacheEntry(cache.fingerprints, cache.capacityMask, cacheHashes(key));
            stats.overflows += record.entry == kNoCacheEntry ? 1u : 0u;
            if (record.entry != kNoCacheEntry && params.lightChangeCount > 0) {
                // Changes since the entry's last sample: its frames without samples before this one (0 for an entry
                // new this frame, which has no history to cut).
                const uint stale = cache.moments[record.entry].y & 0xFFu;
                markCacheCut(cache.cuts, record.entry,
                             lightChangesAt(params, surface.position, stale) |
                                 (occluderAt(params, surface.position) ? VCPT_LIGHT_CHANGE_OCCLUDER : 0u));
            }
            record.coarseEntry = params.cacheCoarse != 0
                                     ? insertCacheEntry(cache.fingerprints, cache.capacityMask,
                                                        cacheHashes(surfaceCoarseKey(params, surface)))
                                     : kNoCacheEntry;
            if (record.coarseEntry != kNoCacheEntry && params.lightChangeCount > 0) {
                const uint stale = cache.moments[record.coarseEntry].y & 0xFFu;
                markCacheCut(cache.cuts, record.coarseEntry,
                             lightChangesAt(params, surface.position, stale) |
                                 (occluderAt(params, surface.position) ? VCPT_LIGHT_CHANGE_OCCLUDER : 0u));
            }
            record.lightSample = float3(0.0);
            record.weight = float3(0.0);
            record.emissionNext = float3(0.0);
            record.walkSlot = kNoCausticWalk;
            records[depth] = record;
            recordCount = depth + 1;
            // Its caustic twin (decision 0177): the start vertex's always, a later one's for paths that end in the
            // cache.
            if (caustics && (depth == 0 || params.causticCachePaths != 0)) {
                walk = noCausticTraining(pixelIndex);
                walk.depth = depth;
                walk.hit = encodeTrainingHit(hit);
                if (params.causticCachePaths != 0) {
                    walk.entry = records[depth].entry;
                    walk.coarseEntry = records[depth].coarseEntry;
                }
                walk.direction = direction;
                walk.seeded = causticTrainingSeeded(params, surface, pixel, pixelSeed, depth);
                pending = true;
                pendingDistance = hit.distance;
                chainPosition = surface.position;
                chainNormal = surface.geometricNormal;
            }
        }

        const float4 lightU = restirSample(pixelSeed, trainingLightGroup(depth), params.frameIndex);
        const float3 lightSample = pathLightSample(params, scene, selection, surface, lightU.xyz,
                                                   restirRaySeed(pixelSeed, params.frameIndex,
                                                                 trainingShadowSegment(depth)));
        if (written) {
            records[depth].lightSample = lightSample;
        } else {
            tail += tailThroughput * lightSample;
        }
        if (depth + 1 >= kTrainingMaxVertices) {
            break;
        }

        // The next direction, by the BSDF. Below the geometric surface the path ends (plan: Normal mapping).
        const BsdfSample next =
            surface.bsdf.sample(surface.woLocal, restirSample(pixelSeed, trainingBsdfGroup(depth), params.frameIndex).xyz);
        if (!next.valid) {
            break;
        }
        direction = surface.frame.toWorld(next.wi);
        if (dot(direction, surface.geometricNormal) <= 0.0) {
            break;
        }
        float3 weight = next.weight;
        // Russian roulette from the path's second vertex on, its survivors' weight divided by the survival probability.
        // A pixel's path decides on its whole throughput, as the reference does. Here every written vertex is an
        // estimator of its own cell, and each takes the survivor's boost: decided on the whole path's throughput, a
        // vertex that still carries most of its own light was boosted by the path's darkness before it, up to tens of
        // times on a rare survival, a cell-sized blotch for the history's 32 frames (decision 0204). Decided on the
        // throughput since the last written vertex, no written vertex is boosted past that one's 1 / albedo.
        // Source: pbrt-v4, VolPathIntegrator::Li (rrBeta.MaxComponentValue() < 1 && depth > 1).
        throughput *= weight;
        sinceWritten = (written ? float3(1.0) : sinceWritten) * weight;
        if (depth >= 1 && params.trainingRoulette != VCPT_TRAINING_ROULETTE_OFF) {
            const float3 decider = params.trainingRoulette == VCPT_TRAINING_ROULETTE_VERTEX ? sinceWritten : throughput;
            const float largest = max(decider.x, max(decider.y, decider.z)) * etaScale;
            if (largest < 1.0) {
                const float q = max(0.0, 1.0 - largest);
                if (lightU.w < q) {
                    break;
                }
                throughput /= 1.0 - q;
                sinceWritten /= 1.0 - q;
                weight /= 1.0 - q;
            }
        }
        if (written) {
            records[depth].weight = weight;
            lastWeight = weight;
        } else {
            tailThroughput *= weight;
        }
        previous = pathVertex(surface, direction, next.pdf, next.delta);
        previous.findsLightOnly = !next.delta && pathFindsLightOnly(params, surface);
        if (caustics) {
            causticChain = pending && written && !next.delta;
            causticCrossings = 0;
            if (causticChain) {
                walk.pdf = next.pdf;
                causticWeight = weight;
            }
        }
        previousPosition = surface.position;
        previousPdf = next.pdf;
        previousDelta = next.delta;
        rayOrigin = surface.rayOrigin;
        lastWritten = written;
    }

    if (caustics && pending) {
        records[walk.depth].walkSlot =
            finishCausticTraining(params, walk, pendingDistance, chainPosition, chainNormal, pixelSeed);
    }
    // The chain's light (only with causticCachePaths) is its vertex's estimate's: the walk writes the vertex's sample
    // with it. Left out only where the twin could be read already, a cell a path reached for the first time kept its
    // first chain's light, and such cells, rarely reached and evicted between visits, held one bright sample each.
    const bool chainOwned = caustics && any(chainTail > 0.0);

    // Backward: each written vertex's reflected light from the next one's, in its own terms.
    float3 reflected = tail;
    for (int i = int(recordCount) - 1; i >= 0; --i) {
        const TrainingRecord record = records[i];
        reflected = record.lightSample + record.weight * (record.emissionNext + reflected);
        // A listed vertex's sample is its walk's to write, with the caustic estimate added (decision 0177), so the cell
        // takes one sample of all its light.
        if (record.walkSlot != kNoCausticWalk && params.causticCachePaths != 0) {
            storeCausticOrdinary(params, record.walkSlot, reflected);
            stats.samples += record.entry != kNoCacheEntry ? 1u : 0u;
        } else if (record.entry != kNoCacheEntry && all(isfinite(reflected))) {
            const bool added = accumulateCacheSample(cache.accumulation, cache.squares, cache.overflow,
                                                     cache.clampSamples != 0, record.entry, reflected,
                                                     params.exposure, pcgHash(pixelSeed ^ pcgHash(params.frameIndex ^ uint(i))));
            stats.samples += added ? 1u : 0u;
        }
        if (record.coarseEntry != kNoCacheEntry && all(isfinite(reflected)) &&
            !(record.walkSlot != kNoCausticWalk && params.causticCachePaths != 0) &&
            coarseSampleKept(params, record.coarseEntry, pixelSeed ^ pcgHash(params.frameIndex ^ uint(i)))) {
            accumulateCacheSample(cache.accumulation, cache.squares, cache.overflow, cache.clampSamples != 0,
                                  record.coarseEntry, reflected, params.exposure,
                                  pcgHash(pixelSeed ^ pcgHash(params.frameIndex ^ uint(i) ^ 0x434F4152u)));
        }
        // The vertices before it take the light as found: their own cells hold it as reflected light.
        if (chainOwned && i == int(recordCount) - 1) {
            reflected += record.weight * chainTail;
        }
    }
}

// Whether a training sample goes into its coarse cell (decision 0230). A coarse cell spans 64 fine cells' area, so
// face-on it takes about 1,600 training paths a frame at 25-pixel cells, past the 1,024 samples an entry keeps a frame
// (decision 0054), and past the cap the samples kept were whichever threads' atomics landed first: an order-dependent
// subset (on lit Sponza in motion, up to 27% of a frame's samples). Fine cells never came near it. Where the cell's last
// frame passed
// VCPT_CACHE_THIN_TARGET, each sample is kept with the target over that count, chosen by a hash of its own seed: a
// random subset whatever the order, so the mean stays unbiased and the frame repeatable. Cells below it keep every
// sample. A cell's first frame has no count yet.
bool coarseSampleKept(RestirParams* params, uint entry, uint seed) {
    if ((params.cacheCoarse & VCPT_CACHE_COARSE_THINNING_BIT) == 0u) {
        return true;
    }
    const uint last = ((params.cache.moments[entry].y >> 8) & 0xFFu) << VCPT_CACHE_FRAME_COUNT_SHIFT;
    return last <= VCPT_CACHE_THIN_TARGET ||
           hashToUnitFloat(pcgHash(seed ^ 0x4B454550u)) * float(last) < float(VCPT_CACHE_THIN_TARGET);
}

// The group's statistics, added to the frame's once per group.
groupshared uint gOverflows;
groupshared uint gSamples;
groupshared uint gPaths;

void trainTiles<let glassPaths : bool, let caustics : bool>(uint3 threadId, uint groupIndex, RestirParams* params) {
    if (groupIndex == 0) {
        gOverflows = 0;
        gSamples = 0;
        gPaths = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    const uint tile = params.cacheTrainingTile;
    const uint2 tiles = (params.size + tile - 1) / tile;
    TrainingStats stats;
    stats.overflows = 0;
    stats.samples = 0;
    uint paths = 0;
    if (all(threadId.xy < tiles)) {
        // One offset for the frame's every tile, and a second, different one for the boost.
        const uint cells = tile * tile;
        const uint frameHash = pcgHash(params.frameIndex ^ pcgHash(params.seed ^ 0x54524E31u));
        const uint first = frameHash % cells;
        const uint second = (first + 1 + pcgHash(frameHash) % (cells - 1)) % cells;
        const uint2 corner = threadId.xy * tile;
        const uint2 pixel = corner + uint2(first % tile, first / tile);
        if (all(pixel < params.size)) {
            trainPath<glassPaths, caustics>(params, pixel, stats);
            ++paths;
        }
        const uint2 boost = corner + uint2(second % tile, second / tile);
        if (params.cacheTrainingBoost != 0 && all(boost < params.size) &&
            !unpackReprojection(params.reprojection[boost.y * params.size.x + boost.x]).valid) {
            trainPath<glassPaths, caustics>(params, boost, stats);
            ++paths;
        }
    }
    InterlockedAdd(gOverflows, stats.overflows);
    InterlockedAdd(gSamples, stats.samples);
    InterlockedAdd(gPaths, paths);
    GroupMemoryBarrierWithGroupSync();
    if (groupIndex == 0) {
        InterlockedAdd(params.cache.stats[VCPT_CACHE_STAT_OVERFLOWS], gOverflows);
        InterlockedAdd(params.cache.stats[VCPT_CACHE_STAT_SAMPLES], gSamples);
        InterlockedAdd(params.cache.stats[VCPT_CACHE_STAT_PATHS], gPaths);
    }
}

// Scenes without glass or thin glass (trainPath's `glassPaths`).
[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex, uniform RestirParams* params) {
    trainTiles<false, false>(threadId, groupIndex, params);
}

// Scenes with a glass material or a thin glass pane.
[shader("compute")]
[numthreads(8, 8, 1)]
void withGlass(uint3 threadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex, uniform RestirParams* params) {
    trainTiles<true, false>(threadId, groupIndex, params);
}

// Scenes with a glass material, with the radiance cache's caustic cells (decisions 0176 and 0177).
[shader("compute")]
[numthreads(8, 8, 1)]
void withCaustics(uint3 threadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex, uniform RestirParams* params) {
    trainTiles<true, true>(threadId, groupIndex, params);
}

// The listed vertices' caustic estimates (decisions 0176 and 0177): each one's manifold sample with its MIS weight,
// and the emission its BSDF ray found through the glass with the complementary one, into its caustic cell. Between
// the training and the resolve, so the frame's resolve takes them.
[shader("compute")]
[numthreads(64, 1, 1)]
void causticWalks(uint3 dispatchThread: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint3 threadId = uint3(rowedThread(dispatchThread, 64u), 0u, 0u); // causticTrainingArguments' rows
    if (threadId.x >= min(params.causticList[7], causticTrainingCapacity(params))) {
        return;
    }
    float distance;
    const CausticTraining walk = loadCausticTraining(params, threadId.x, distance);
    const uint2 pixel = uint2(walk.pixelIndex % params.size.x, walk.pixelIndex / params.size.x);
    const uint pixelSeed = restirPixelSeed(params, pixel);
    RestirSurface start;
    if (walk.depth == 0u) {
        if (!trainingSurface(params, walk.pixelIndex, pixelSeed, start)) {
            return;
        }
    } else {
        start = buildPathSurface(params, decodeTrainingHit(walk.hit, distance), walk.direction);
    }
    float3 light = float3(0.0);
    float3 lightOnlyLight = float3(0.0);
    if (walk.seeded) {
        const CausticLight sample = causticLight(params, start, pixel, causticTrainingSeed(pixelSeed, walk.depth),
                                                 causticTrainingGroup(walk.depth), true);
        const float3 sampled = sample.valid ? sample.diffuse + sample.specular : float3(0.0);
        // Each twin's estimate counts the other's emitters' samples as zeros (decision 0177).
        if (sample.lightOnly) {
            lightOnlyLight = sampled;
        } else {
            light = sampled;
        }
    }
    if (walk.chain) {
        light += walk.chainLight * causticPathWeight(params, start.position, start.rayOrigin, start.geometricNormal,
                                                     start.horizonNormal, walk.pdf, walk.firstGlass, walk.emitter,
                                                     walk.lightPoint, walk.wavelength);
    }
    const float3 albedo = causticCellAlbedo(start);
    writeCausticCells(params, start.position, start.geometricNormal, walk.depth, light / albedo, lightOnlyLight / albedo,
                      causticTrainingSeed(pixelSeed, walk.depth));
    // With causticCachePaths, the vertex's ordinary sample too: the light its training path found (without the
    // emission its BSDF ray found through the glass, which the estimate holds) plus the estimate. Light-only emitters' share stays out (decision 0175). Paths that
    // end in the cache then read the caustic light without looking up a twin.
    if (walk.entry != kNoCacheEntry || walk.coarseEntry != kNoCacheEntry) {
        const float3 sample = loadCausticOrdinary(params, threadId.x) + light;
        const GpuRadianceCache cache = params.cache;
        if (walk.entry != kNoCacheEntry) {
            accumulateCacheSample(cache.accumulation, cache.squares, cache.overflow, cache.clampSamples != 0, walk.entry,
                                  sample, params.exposure,
                                  pcgHash(pixelSeed ^ pcgHash(params.frameIndex ^ walk.depth ^ 0x57414C4Bu)));
        }
        if (walk.coarseEntry != kNoCacheEntry &&
            coarseSampleKept(params, walk.coarseEntry, pixelSeed ^ pcgHash(params.frameIndex ^ walk.depth ^ 0x57414C4Bu))) {
            accumulateCacheSample(cache.accumulation, cache.squares, cache.overflow, cache.clampSamples != 0,
                                  walk.coarseEntry, sample, params.exposure,
                                  pcgHash(pixelSeed ^ pcgHash(params.frameIndex ^ walk.depth ^ 0x434F4152u)));
        }
    }
}
