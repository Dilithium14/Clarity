// The M1 frame's content until M2's primary rays: a pattern that shows the frame is alive (a slow color cycle and
// checkers scrolling right at kScrollSpeed pixels per second), that the whole image is covered (a white border), and
// that the orientation is right (red grows to the right, green downward). Display-referred values, written straight
// to the UNORM display image.

import core.Bindless;
#include "shared/DebugStructs.h"

static const uint kCellSize = 32;
static const float kScrollSpeed = 64.0; // pixels per second

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform TestPatternParams* params) {
    const uint2 pixel = threadId.xy;
    if (any(pixel >= params.size)) {
        return;
    }
    const float2 uv = (float2(pixel) + 0.5) / float2(params.size);
    float3 color = float3(uv.x, uv.y, 0.5 + 0.5 * sin(params.timeSeconds));

    // The checkers repeat every two cells, so scrolling by the offset modulo that period moves them without ever
    // inverting the board. Offsetting the cell parity instead (an earlier version) made them flicker.
    const uint period = 2 * kCellSize;
    const uint scroll = uint(params.timeSeconds * kScrollSpeed) % period;
    const uint checker = ((pixel.x + period - scroll) / kCellSize + pixel.y / kCellSize) & 1;
    if (checker != 0) {
        color *= 0.8;
    }
    if (any(pixel < 2) || any(pixel + 2 >= params.size)) {
        color = float3(1.0, 1.0, 1.0);
    }
    gStorageImages[params.image][pixel] = float4(color, 1.0);
}
