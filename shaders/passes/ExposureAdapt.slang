// Auto-exposure's adaptation (plan: Real-time frame pipeline, pass 13; decisions 0058 and 0059): one thread meters
// the frame's histogram, sets the target exposure, and moves the adapted exposure toward it (or jumps there on a
// reset). A frame with nothing counted keeps the last state.

import core.Exposure;

#include "shared/Post.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uniform ExposureAdaptParams* params) {
    GpuExposureState state = params.state[0];
    float log2Luminance;
    if (!meterHistogram(params.histogram, params.lowPercentile, params.highPercentile, log2Luminance)) {
        if (params.reset == 0) {
            return;
        }
        log2Luminance = log2(18.0); // nothing to meter on a reset: as if a room averaging 18 cd/m²
    }
    // The eye's adaptation range: outside it, the view shows dimmer or brighter instead of being compensated.
    // Source: CIE 191:2010 (the mesopic range, 0.005 to 5 cd/m², below which the eye isn't fully light-adapted); the
    // range's ends are PostSettings's.
    const float metered = log2Luminance; // reported unclamped
    log2Luminance = clamp(log2Luminance, params.minAdaptationLog2Luminance, params.maxAdaptationLog2Luminance);
    const float target = clamp(targetLog2Exposure(params.key, log2Luminance, params.compensation),
                               params.minLog2Exposure, params.maxLog2Exposure);
    const float current = params.reset != 0 || !isfinite(state.log2Exposure) ? target : state.log2Exposure;
    const float adapted =
        clamp(adaptLog2Exposure(current, target, params.deltaSeconds, params.darkAdaptationRate,
                                params.lightAdaptationRate),
              params.minLog2Exposure, params.maxLog2Exposure);
    state.log2Exposure = adapted;
    state.exposure = exp2(adapted);
    state.meteredLog2Luminance = metered;
    state.targetLog2Exposure = target;
    params.state[0] = state;
}
