// The light grid's build (plan: Light grid for ReSTIR candidates; the design notes, step 5): one thread per
// slot of every block the marking pass handed out draws one emitter from the light BVH at the block's cell, its
// importance taken for a receiver anywhere a pixel reading the cell can be (lightNodeImportance's receiver radius:
// the cell grown by the lookups' jitter, core.LightGrid), so no emitter that can reach such a point is ever missing.
// The slot keeps the emitter and its exact probability; a pixel that draws a slot uniformly gets an emitter with
// exactly that probability, which ReSTIR's MIS weights use as the light strategy's selection density. The cell's
// slots are stratified: slot j draws with u = (j + r) / slots for one uniform r per cell and frame, so each slot is
// still distributed as the BVH's choice while the cell's slots cover its distribution evenly.
// Source: Boksansky, Jukarainen and Wyman, "Rendering Many Lights with Grid-Based Reservoirs", Ray Tracing Gems II
// (2021), chapter 23 (a world-space grid of light pools rebuilt each frame, filled only where used; here each slot is
// one BVH sample with its known probability instead of a RIS reservoir, so the pixel's density stays exact).
//
// With the light guide on (the design notes, "Slots"), mode 1 runs first, one thread
// per block and guide entry: the entry the guide lists for the block's cell, weighed by the BVH's probability at the
// cell times its visibility, with that visibility and the cell's unlisted emitters' (for 7a's resampling target,
// core.LightGuide's lightGuideTargetVisibility; 1 where the guide has no key: no information), sorted by emitter, so
// the slots don't depend on the order in which atomics happened to list the emitters. Mode 0 then draws the
// cell's first slots from the BVH and the last ones (core.LightGuide's lightGuideSlots) from those weights, each part
// stratified on its own, and every slot keeps the mixture's probability of its emitter (core.LightGuide), whichever
// part drew it, and with 7a's target weighed its emitter's visibility.

import core.Hash;
import core.HashGrid;
import core.LightBvh;
import core.LightGrid;
import core.LightGuide;
import core.ThreadTiling;

#include "shared/Realtime.h"

static const uint kGroupSize = 64;

[shader("compute")]
[numthreads(kGroupSize, 1, 1)]
void main(uint3 dispatchThread: SV_DispatchThreadID, uniform LightGridParams* params) {
    // Rowed (core.ThreadTiling): 16,384 blocks of 256 slots are 65,536 groups, one past Vulkan's guarantee.
    const uint3 threadId = uint3(rowedThread(dispatchThread, kGroupSize), 0u, 0u);
    const GpuLightGrid grid = params.grid;
    if (params.mode == 1) {
        const uint block = threadId.x / VCPT_GUIDE_ENTRIES;
        const uint k = threadId.x - block * VCPT_GUIDE_ENTRIES;
        if (block >= min(grid.cells[0], grid.maxCells)) {
            return;
        }
        const uint cell = grid.cells[1 + block];
        const GpuLightGuide guide = params.guide;
        const uint slot = findCacheEntry(guide.fingerprints, VCPT_GUIDE_CAPACITY - 1,
                                         lightGuideKey(grid.camera, grid.cellSize, grid.dims, cell));
        uint4 entry = uint4(VCPT_NO_EMITTER, asuint(0.0), asuint(0.0), asuint(1.0));
        uint rank = k;
        if (slot != kNoCacheEntry) {
            entry.w = asuint(lightGuideVisibility(guide.unlistedHistory[slot]));
            const uint index = slot * VCPT_GUIDE_ENTRIES + k;
            const uint listed = guide.emitters[index];
            // The entry's place in emitter order, empty entries (0) last, ties by their place in the list.
            const uint order = listed != 0 ? listed : 0xFFFFFFFFu;
            rank = 0;
            for (uint j = 0; j < VCPT_GUIDE_ENTRIES; ++j) {
                const uint other = guide.emitters[slot * VCPT_GUIDE_ENTRIES + j];
                const uint otherOrder = other != 0 ? other : 0xFFFFFFFFu;
                rank += otherOrder < order || (otherOrder == order && j < k) ? 1u : 0u;
            }
            if (listed != 0) {
                const float pmf =
                    lightBvhPmf(params.lightNodes, params.lightTrails,
                                lightGridCellCenter(grid.camera, grid.cellSize, grid.dims, cell), float3(0.0),
                                listed - 1, lightGridCellRadius(grid.cellSize, grid.dims, cell, grid.jitter));
                const float visibility = lightGuideVisibility(guide.history[index]);
                entry.xyz = uint3(listed - 1, asuint(pmf * visibility), asuint(visibility));
            }
        }
        grid.guideEntries[block * VCPT_GUIDE_ENTRIES + rank] = entry;
        return;
    }
    const uint block = threadId.x / grid.slotsPerCell;
    const uint slot = threadId.x - block * grid.slotsPerCell;
    if (block >= min(grid.cells[0], grid.maxCells)) {
        return;
    }
    const uint cell = grid.cells[1 + block];
    const uint cellSeed = pcgHash(cell ^ pcgHash(params.frameIndex ^ pcgHash(params.seed ^ 0x4C474944u)));
    const float3 center = lightGridCellCenter(grid.camera, grid.cellSize, grid.dims, cell);
    const float radius = lightGridCellRadius(grid.cellSize, grid.dims, cell, grid.jitter);
    const float total = grid.guideShare > 0.0 ? lightGuideTotal(grid.guideEntries, block) : 0.0;
    const uint guided = lightGuideSlots(grid.slotsPerCell, grid.guideShare, total);
    const uint bvhSlots = grid.slotsPerCell - guided;
    uint emitter = VCPT_NO_EMITTER;
    float pmf = 0.0;
    float visibility = 1.0;
    if (slot < bvhSlots) {
        const float u = min((float(slot) + hashToUnitFloat(cellSeed)) / float(bvhSlots), kOneMinusEpsilon);
        const LightBvhChoice choice = sampleLightBvh(params.lightNodes, center, float3(0.0), u, radius);
        emitter = choice.emitter;
        pmf = choice.pmf;
        // Only an emitter the BVH chose takes the guide's share: with nothing chosen (pmf 0, emitter left at 0), the
        // slot stays empty, or it would claim a draw of emitter 0 that never happened.
        if (choice.pmf > 0.0 && (grid.guideTarget != 0 || guided != 0)) {
            const LightGuideProbe probe = probeLightGuide(grid.guideEntries, block, emitter);
            pmf = lightGuideMixture(grid.slotsPerCell, guided, choice.pmf, probe.weight, total);
            visibility = probe.visibility;
        }
    } else {
        const float u = min((float(slot - bvhSlots) + hashToUnitFloat(pcgHash(cellSeed ^ 0x47554944u))) /
                                float(guided),
                            kOneMinusEpsilon);
        emitter = lightGuideChoose(grid.guideEntries, block, total, u, VCPT_NO_EMITTER);
        if (emitter != VCPT_NO_EMITTER) {
            // The same probability mode 1 weighed the entry by, so the mixture matches the BSDF candidate's query.
            const float bvhPmf =
                lightBvhPmf(params.lightNodes, params.lightTrails, center, float3(0.0), emitter, radius);
            const LightGuideProbe probe = probeLightGuide(grid.guideEntries, block, emitter);
            pmf = lightGuideMixture(grid.slotsPerCell, guided, bvhPmf, probe.weight, total);
            visibility = probe.visibility;
        }
    }
    grid.slots[threadId.x] = uint2(pmf > 0.0 ? emitter : VCPT_NO_EMITTER, asuint(pmf));
    if (grid.guideTarget != 0) {
        grid.slotVisibility[threadId.x] = visibility;
    }
}
