// The light guide's resolve (the design notes, "Resolve, once a frame, before the
// build"): last frame's observations (core.LightGuide) folded into each entry's history, before this frame's light grid
// build or candidates read it, so nothing that samples from the guide sees it change within a frame. Two dispatches:
//   - entries (mode 0), one thread per key and entry: the history plus the frame's counts, kept to at most
//     VCPT_GUIDE_MAX_OBSERVATIONS observations so old evidence fades as new arrives; an entry nobody observed this
//     frame decays by VCPT_GUIDE_DECAY instead, and leaves once it holds fewer than VCPT_GUIDE_EVICT observations; after
//     a package set change, emitters move to this frame's indices (decision 0033) and leave if their package left;
//   - keys (mode 1), one thread per key: the key's unlisted emitters' counts folded the same way, the entries
//     compacted to the front, in order, so observations that list an emitter fill them in order, and a key left
//     without entries gives its slot back. Neither dispatch inserts, so evictions never share one with insertions
//     (core.HashGrid).
// The constants are starting values for M8's visibility-aware step 5 to tune.

import core.HashGrid;

#include "shared/Realtime.h"

static const uint kGroupSize = 64;

[shader("compute")]
[numthreads(kGroupSize, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform LightGuideResolveParams* params) {
    const GpuLightGuide guide = params.guide;
    if (params.mode == 0) {
        const uint index = threadId.x;
        if (index >= VCPT_GUIDE_CAPACITY * VCPT_GUIDE_ENTRIES) {
            return;
        }
        const uint entry = guide.emitters[index];
        if (entry == 0) {
            return;
        }
        uint emitter = entry - 1;
        if (params.emitterRemapCount != 0) {
            emitter = emitter < params.emitterRemapCount ? params.emitterRemap[emitter] : VCPT_REMOVED_INDEX;
        }
        const uint2 counts = uint2(guide.counts[index * 2], guide.counts[index * 2 + 1]);
        guide.counts[index * 2] = 0;
        guide.counts[index * 2 + 1] = 0;
        float2 history = guide.history[index];
        if (counts.y > 0) {
            history += float2(counts);
            if (history.y > VCPT_GUIDE_MAX_OBSERVATIONS) {
                history *= VCPT_GUIDE_MAX_OBSERVATIONS / history.y;
            }
        } else {
            history *= VCPT_GUIDE_DECAY;
        }
        if (emitter >= params.emitterCount || history.y < VCPT_GUIDE_EVICT) {
            guide.emitters[index] = 0;
            guide.history[index] = float2(0.0);
            return;
        }
        guide.emitters[index] = emitter + 1;
        guide.history[index] = history;
        return;
    }
    const uint key = threadId.x;
    if (key >= VCPT_GUIDE_CAPACITY || guide.fingerprints[key] == 0) {
        return;
    }
    const uint2 unlistedCounts = uint2(guide.unlistedCounts[key * 2], guide.unlistedCounts[key * 2 + 1]);
    guide.unlistedCounts[key * 2] = 0;
    guide.unlistedCounts[key * 2 + 1] = 0;
    float2 unlisted = guide.unlistedHistory[key];
    if (unlistedCounts.y > 0) {
        unlisted += float2(unlistedCounts);
        if (unlisted.y > VCPT_GUIDE_MAX_OBSERVATIONS) {
            unlisted *= VCPT_GUIDE_MAX_OBSERVATIONS / unlisted.y;
        }
    } else {
        unlisted *= VCPT_GUIDE_DECAY;
    }
    guide.unlistedHistory[key] = unlisted;
    const uint base = key * VCPT_GUIDE_ENTRIES;
    uint kept = 0;
    for (uint k = 0; k < VCPT_GUIDE_ENTRIES; ++k) {
        const uint entry = guide.emitters[base + k];
        if (entry == 0) {
            continue;
        }
        if (kept != k) {
            guide.emitters[base + kept] = entry;
            guide.history[base + kept] = guide.history[base + k];
            guide.emitters[base + k] = 0;
            guide.history[base + k] = float2(0.0);
        }
        ++kept;
    }
    if (kept == 0) {
        guide.fingerprints[key] = 0;
        guide.unlistedHistory[key] = float2(0.0);
    }
}
