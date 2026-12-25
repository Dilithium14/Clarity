// The light guide (the design notes, "The light guide"): for each light grid cell,
// keyed by its place in the world, up to VCPT_GUIDE_ENTRIES emitters its surfaces have seen, each with counts of how
// often a shadow ray toward it from the cell was visible. ReSTIR's candidates (7a) and shading (7d) record what their
// shadow rays already found; passes.LightGuideResolve folds each frame's counts into the history once per frame, before
// anything samples from it, so the history is fixed while a frame reads it. Learning visibility alone, with the light
// BVH's unoccluded importance kept apart, follows Bokšanský and Meister: the radiance is exact and current, and a light
// group's change reaches the guide's distribution in the same frame.
// Sources: Bokšanský and Meister, "Neural Visibility Cache for Real-Time Light Sampling", JCGT 14(2), 2025 (visibility
// learned per position and light, the unoccluded estimate computed apart); Vévoda, Kondapaneni and Křivánek, "Bayesian
// online regression for adaptive direct illumination sampling", SIGGRAPH 2018 (light selection learned per region, a
// beta prior on visibility); the keys' hash grid is the radiance cache's (core.HashGrid, decision 0051).
//
// Plain values and pointers rather than shared/Realtime.h's GpuLightGrid and GpuLightGuide, whose structs live in the
// modules that include that header (core.LightGrid and core.RadianceCache do the same).

import core.HashGrid;
import core.LightGrid;

#include "shared/LightGuideConstants.h"

// A light grid cell's key in the guide's table: its cascade and its integer coordinates in the world at that cascade's
// cell size. The grid's cell indices follow the camera; its cells don't, so a cell keeps its key while the camera
// moves, as long as it stays in its cascade.
CacheHashes lightGuideKey(float3 camera, float cellSize, uint3 dims, uint cell) {
    const uint cascade = lightGridCellCascade(dims, cell);
    const float size = lightGridCascadeCellSize(cellSize, cascade);
    // The center sits half a cell past a whole multiple of the size (core.LightGrid's origins are whole cells).
    const int3 world = int3(floor(lightGridCellCenter(camera, cellSize, dims, cell) / size));
    const uint4 hash = pcg4d(uint4(uint3(world), cascade));
    CacheHashes result;
    result.slot = hash.x;
    result.fingerprint = hash.y != 0u ? hash.y : 1u;
    return result;
}

// The guide's estimate of how often an emitter is visible from its cell, from its history (visible, observed): the
// mean of a Beta(1, 1) prior updated by the counts, so an emitter seen once isn't taken as always visible.
float lightGuideVisibility(float2 history) {
    return (history.x + 1.0) / (history.y + 2.0);
}

// Records one shadow ray from a surface in `key`'s cell toward `emitter`. A visible ray lists the emitter if it isn't
// yet (and the key, if it isn't in the table); an occluded one only counts toward an emitter already listed: the guide
// lists what its cells see. A ray toward an emitter left unlisted (occluded, or visible with the list full) counts
// toward the key's unlisted emitters instead, whose visibility 7a's target takes for every emitter the key doesn't
// list. A full probe window drops the observation. Entries hold the emitter plus 1, 0 when empty, and fill in order
// (the resolve compacts them), so threads listing one emitter meet at its entry.
// Occluded rays count only toward what the frame started with: an entry with a history and a key that has one (the
// resolve leaves every listed entry with a history and releases keys without entries). Counting toward an entry or a
// key that a visible ray happened to create earlier in the same frame made the counts depend on the order threads ran
// in, and identical runs differ. `fingerprints`, `emitters`, `counts`, `history` and `unlistedCounts` are
// shared/Realtime.h's GpuLightGuide's.
void observeLightGuide(uint* fingerprints, uint* emitters, uint* counts, float2* history, uint* unlistedCounts,
                       CacheHashes key, uint emitter, bool visible) {
    const uint capacityMask = VCPT_GUIDE_CAPACITY - 1;
    const uint slot = visible ? insertCacheEntry(fingerprints, capacityMask, key)
                              : findCacheEntry(fingerprints, capacityMask, key);
    if (slot == kNoCacheEntry) {
        return;
    }
    const uint base = slot * VCPT_GUIDE_ENTRIES;
    const uint listed = emitter + 1;
    if (!visible) {
        if (!(history[base].y > 0.0)) {
            return; // a key this frame created
        }
        for (uint k = 0; k < VCPT_GUIDE_ENTRIES; ++k) {
            if (emitters[base + k] == listed && history[base + k].y > 0.0) {
                InterlockedAdd(counts[(base + k) * 2 + 1], 1u);
                return;
            }
        }
        InterlockedAdd(unlistedCounts[slot * 2 + 1], 1u);
        return;
    }
    for (uint k = 0; k < VCPT_GUIDE_ENTRIES; ++k) {
        uint entry = emitters[base + k];
        if (entry == 0) {
            InterlockedCompareExchange(emitters[base + k], 0u, listed, entry);
            entry = entry == 0 ? listed : entry;
        }
        if (entry == listed) {
            InterlockedAdd(counts[(base + k) * 2 + 1], 1u);
            InterlockedAdd(counts[(base + k) * 2], 1u);
            return;
        }
    }
    InterlockedAdd(unlistedCounts[slot * 2 + 1], 1u);
    InterlockedAdd(unlistedCounts[slot * 2], 1u);
}

// --- Sampling from the guide (the design's "The distribution" and "Slots") ---
//
// Each marked cell's block copies the guide's entries for its key, each weighed by the light BVH's probability at the
// cell times its visibility, w_e = P_BVH(e | c) v̂_e (passes.LightGridBuild, mode 1). The build then fills G of the
// cell's S slots from those weights and the rest from the light BVH, so a pixel drawing a slot uniformly gets e with
// the mixture probability q_c(e) = (S − G) / S · P_BVH(e | c) + G / S · w_e / Σ w. Every slot stores q_c of its
// emitter, whichever part drew it, and the BSDF candidate's MIS weight asks for the same q_c, so both strategies'
// densities stay exact and RIS stays unbiased. The BVH's share keeps every emitter it can choose at a probability of at
// least (S − G) / S times its own: a light the guide hasn't seen costs at most S / (S − G) times the variance.
// Sources: Vévoda, Kondapaneni and Křivánek 2018 (a learned selection blended with a defensive one); Talbot, Cline
// and Egbert, "Importance Resampling for Global Illumination", EGSR 2005, and Lin et al., "Generalized Resampled
// Importance Sampling", SIGGRAPH 2022 (exact source densities in the resampling weights).
//
// `entries` are shared/Realtime.h's GpuLightGrid::guideEntries: VCPT_GUIDE_ENTRIES per block, each (emitter, weight,
// visibility, the visibility of the cell's unlisted emitters), the last three as float bits.

// The entries' total weight for a cell's block: 0 where the guide lists nothing the BVH can choose there.
float lightGuideTotal(uint4* entries, uint block) {
    float total = 0.0;
    for (uint k = 0; k < VCPT_GUIDE_ENTRIES; ++k) {
        total += asfloat(entries[block * VCPT_GUIDE_ENTRIES + k].y);
    }
    return total;
}

// How many of a cell's slots the build draws from the guide: the share λ of them, but never the last one, so the light
// BVH always draws at least one; none where the entries weigh nothing (the cell's distribution is then the BVH's).
uint lightGuideSlots(uint slotsPerCell, float share, float total) {
    if (!(share > 0.0) || !(total > 0.0)) {
        return 0;
    }
    const uint bvhSlots = clamp(uint(float(slotsPerCell) * (1.0 - share)), 1u, slotsPerCell);
    return slotsPerCell - bvhSlots;
}

// What a block's entries say about one emitter, in one pass over them: their total weight (lightGuideTotal's, summed in
// the same order), the weight they give the emitter (summed over every entry naming it, 0 if none does), and its
// visibility for 7a's target (the first entry naming it, else the cell's unlisted emitters').
struct LightGuideProbe {
    float total;
    float weight;
    float visibility;
};

// What a probe says without the guide: no weights, and visibility 1 (the target unchanged).
LightGuideProbe emptyLightGuideProbe() {
    LightGuideProbe probe;
    probe.total = 0.0;
    probe.weight = 0.0;
    probe.visibility = 1.0;
    return probe;
}

LightGuideProbe probeLightGuide(uint4* entries, uint block, uint emitter) {
    const uint base = block * VCPT_GUIDE_ENTRIES;
    LightGuideProbe probe;
    probe.total = 0.0;
    probe.weight = 0.0;
    probe.visibility = asfloat(entries[base].w);
    bool found = false;
    for (uint k = 0; k < VCPT_GUIDE_ENTRIES; ++k) {
        const uint4 entry = entries[base + k];
        const float weight = asfloat(entry.y);
        probe.total += weight;
        if (entry.x == emitter) {
            probe.weight += weight;
            probe.visibility = found ? probe.visibility : asfloat(entry.z);
            found = true;
        }
    }
    return probe;
}

// q_c(e) from its parts: the BVH's probability and the entries' weight for e, the block's total and guided slots.
float lightGuideMixture(uint slotsPerCell, uint guided, float bvhPmf, float weight, float total) {
    if (guided == 0) {
        return bvhPmf;
    }
    return (float(slotsPerCell - guided) * bvhPmf + float(guided) * (weight / total)) / float(slotsPerCell);
}

// q_c(e) for a pixel whose cell's entries gave `probe` for e, given the BVH's probability of e at the cell: the light
// strategy's selection density, which the BSDF candidate's MIS weight needs.
float lightGuideMixturePmf(LightGuideProbe probe, uint slotsPerCell, float share, float bvhPmf) {
    return lightGuideMixture(slotsPerCell, lightGuideSlots(slotsPerCell, share, probe.total), bvhPmf, probe.weight,
                             probe.total);
}

// The entry a uniform u picks from the block's weights (its CDF, in order): the emitter, entry k with probability
// w_k / total. `noEmitter` if none weighs anything.
uint lightGuideChoose(uint4* entries, uint block, float total, float u, uint noEmitter) {
    const float target = u * total;
    float sum = 0.0;
    uint chosen = noEmitter;
    for (uint k = 0; k < VCPT_GUIDE_ENTRIES; ++k) {
        const uint4 entry = entries[block * VCPT_GUIDE_ENTRIES + k];
        const float weight = asfloat(entry.y);
        if (weight > 0.0) {
            chosen = entry.x; // the last weighed entry, should rounding leave the target past the sum
            sum += weight;
            if (target < sum) {
                break;
            }
        }
    }
    return chosen;
}

// --- Resampling by learned visibility (the design's "Resampling target", added in step 4) ---
//
// RIS selects among its candidates by the target p̂, whatever density drew them: with ReSTIR's unshadowed p̂, the
// candidates the guide draws on visible pieces lose to the BVH's on hidden ones (a listed emitter's mixture density is
// about G / S times the guide's share, far above the BVH's, so its resampling weight is that much smaller), and the
// selected sample is no more often visible than without the guide (measured in the slot scene: 0.10% of pixels either
// way). So 7a resamples by p̂ · ν(e), ν the guide's visibility estimate for e in the pixel's cell: v̂ for a listed
// emitter, and for every other one the cell's estimate for the emitters it leaves unlisted (observeLightGuide). W is
// then w_sum / (p̂(y) ν(y)), still an unbiased contribution weight, and temporal and spatial reuse resample it with
// their own unshadowed targets (generalized RIS needs only the inputs' contribution weights to be unbiased). ν is
// positive everywhere (a Beta(1, 1) mean), so no emitter with light leaves the target's support.
// Sources: Bokšanský and Meister, "Neural Visibility Cache for Real-Time Light Sampling", JCGT 14(2), 2025 (the
// candidates' selection weighed by the unoccluded estimate times the predicted visibility); Lin et al., "Generalized
// Resampled Importance Sampling", SIGGRAPH 2022 (any positive target, contribution weights through reuse).

// ν(e) for a pixel whose cell has `block`: the listed visibility, or the cell's unlisted emitters' (probeLightGuide's).
// The build stores it with each slot (GpuLightGrid::slotVisibility), so light candidates read it there: a pass over the
// entries for each of a pixel's candidates cost 3.3 ms at 1440p (the candidates pass 8.7 to 12.0 ms, lit Sponza's
// courtyard in 0.5 m pieces).
