// Auto-exposure's histogram (plan: Real-time frame pipeline, pass 13; decisions 0058 and 0059): the stored radiance
// (the plan: "The auto-exposure histogram reads stored values directly"), averaged over each 16 x 16 tile, its mean
// luminance counted in a bin of log2 cd/m², with its place within the bin.
//
// Tiles, not pixels: a path traced frame is noisy, and the meter leaves out its darkest and brightest shares, which
// per pixel would be noise (black pixels and fireflies) rather than dark corners and lamps. A tile's mean keeps the
// scene's structure and averages most of the noise away.

import core.Bindless;
import core.Exposure;

#include "shared/Post.h"

static const uint kTilePixels = 256;

// Center-weighted metering (2026-11-09: a bright opening in the middle of the view didn't move the exposure,
// because dim walls covered more of the screen): the eye adapts mostly to what it fixates and its surround, and the
// player looks where the view points. A tile weighs 1 plus `centerWeight` times a Gaussian of its center's distance
// from the screen's, σ a fifth of the screen's height (about 12 degrees at a 60-degree field), in whole counts of
// kWeightUnits per unit of weight, so the histogram stays integer. Weighted tiles also survive the bright end's trim
// where an unweighted few would be cut. Source: a camera's center-weighted average metering (the center region
// carrying most of the reading), with the view's center standing for the player's fixation.
static const float kWeightUnits = 8.0;
static const float kCenterSigma = 0.2; // of the screen's height

uint tileWeight(ExposureHistogramParams* params, uint2 tile) {
    const float2 center = (float2(tile) + 0.5) * 16.0 - float2(params.size) * 0.5;
    const float r = length(center) / float(params.size.y);
    const float weight = 1.0 + params.centerWeight * exp(-0.5 * (r * r) / (kCenterSigma * kCenterSigma));
    return uint(weight * kWeightUnits + 0.5);
}

groupshared float gLuminance[kTilePixels];
groupshared uint gPixels;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uint groupIndex: SV_GroupIndex,
          uniform ExposureHistogramParams* params) {
    if (groupIndex == 0) {
        gPixels = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    float nits = 0.0;
    if (all(threadId.xy < params.size)) {
        nits = luminanceNits(gStorageImages[params.radiance][threadId.xy].rgb);
        nits = isfinite(nits) ? max(nits, 0.0) : 0.0; // the NaN check reports non-finite pixels
        InterlockedAdd(gPixels, 1u);
    }
    gLuminance[groupIndex] = nits;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = kTilePixels / 2; stride > 0; stride /= 2) {
        if (groupIndex < stride) {
            gLuminance[groupIndex] += gLuminance[groupIndex + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (groupIndex == 0 && gPixels > 0) {
        const float position = exposureHistogramPosition(gLuminance[0] / float(gPixels));
        if (position >= 0.0) {
            const uint bin = uint(position);
            const uint weight = tileWeight(params, threadId.xy / 16u);
            InterlockedAdd(params.histogram[bin], weight);
            InterlockedAdd(params.histogram[VCPT_EXPOSURE_HISTOGRAM_BINS + bin],
                           weight * uint((position - float(bin)) * float(VCPT_EXPOSURE_POSITION_SCALE)));
        }
    }
}
