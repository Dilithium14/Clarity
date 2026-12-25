// Which way this frame runs the passes that can list the threads that need a material layer's code (decision 0250):
// the pipelines without that code everywhere, then the listed threads again with it, or every thread with it from the
// start. Lists save the code's cost where few pixels show a layer, and cost more than they save where many do, since a
// listed thread's first run is wasted. The image is the same, so last frame's count of such pixels decides. One thread
// writes both ways' dispatch arguments, one of them empty, and clears the frame's continuation counts.

#include "shared/Realtime.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uniform LayerListsParams* params) {
    const bool lists = float(params.counts[VCPT_LAYER_PIXELS]) <= params.limit;
    for (uint i = 0; i < 2; ++i) {
        const uint2 groups = i == 0 ? params.frameGroups : params.indirectGroups;
        const uint listed = 3 * (VCPT_LAYER_ARGUMENTS_LISTED + i);
        const uint whole = 3 * (VCPT_LAYER_ARGUMENTS_WHOLE + i);
        params.arguments[listed] = lists ? groups.x : 0u;
        params.arguments[listed + 1] = groups.y;
        params.arguments[listed + 2] = 1u;
        params.arguments[whole] = lists ? 0u : groups.x;
        params.arguments[whole + 1] = groups.y;
        params.arguments[whole + 2] = 1u;
    }
    for (uint i = 0; i < params.countCount; ++i) {
        params.counts[i] = 0u;
    }
}
