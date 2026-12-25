// Post (plan: Real-time frame pipeline, pass 13; decisions 0058 and 0059): stored radiance times the exposure (the
// adapted one, or manual), tone mapped, encoded as sRGB and quantized to 8 bits with triangular dither into the
// display. Exposure is applied here once (invariant 6).
//
// GT7, the default, maps linear Rec.2020 and outputs SDR in [0, 1] of its 250 cd/m² paper white; the result goes back
// to Rec.709 and is clamped to the gamut (plan: Tone mapping, steps 1 to 4). The comparison tone mappers see the same
// exposure with paper white as their 1.0, so all of them show the same metered scene.

import core.Bindless;
import core.Color;
import core.Hash;
import core.ToneMapping;

#include "shared/Post.h"

float3 toneMap(uint toneMapper, float3 exposed) {
    if (toneMapper == VCPT_TONE_MAPPER_AGX) {
        return agxToneMap(exposed / VCPT_PAPER_WHITE);
    }
    if (toneMapper == VCPT_TONE_MAPPER_PBR_NEUTRAL) {
        return pbrNeutralToneMap(exposed / VCPT_PAPER_WHITE);
    }
    if (toneMapper == VCPT_TONE_MAPPER_CLAMP) {
        return saturate(exposed / VCPT_PAPER_WHITE);
    }
    const Gt7ToneMapper gt7 = gt7Sdr();
    return saturate(rec2020ToRec709(gt7.apply(rec709ToRec2020(max(exposed, float3(0.0))))));
}

// Triangular dither of one 8-bit step (the sum of two uniform values, -1 to 1 step), then rounding: no banding in
// smooth gradients, and the mean of the quantized values is the unquantized one.
// Source: Wannamaker, Lipshitz and Vanderkooy, "A Theory of Nonsubtractive Dither", IEEE Transactions on Signal
// Processing 48(2), 2000 (triangular dither of 2 LSB peak to peak makes the error's mean and variance independent of
// the signal).
float3 quantize(float3 encoded, uint2 pixel, uint frameIndex, bool dither) {
    float3 offset = float3(0.0);
    if (dither) {
        const uint seed = pcgHash(pixel.x ^ pcgHash(pixel.y ^ pcgHash(frameIndex)));
        const float3 u = float3(hashToUnitFloat(pcgHash(seed)), hashToUnitFloat(pcgHash(seed + 1u)),
                                hashToUnitFloat(pcgHash(seed + 2u)));
        const float3 v = float3(hashToUnitFloat(pcgHash(seed + 3u)), hashToUnitFloat(pcgHash(seed + 4u)),
                                hashToUnitFloat(pcgHash(seed + 5u)));
        offset = u + v - 1.0;
    }
    return clamp(floor(encoded * 255.0 + 0.5 + offset), 0.0, 255.0) / 255.0;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform PostParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const float exposure = params.autoExposure != 0 ? params.state[0].exposure : params.manualExposure;
    float3 radiance = gStorageImages[params.radiance][threadId.xy].rgb;
    radiance = all(isfinite(radiance)) ? radiance : float3(0.0); // the NaN check reports them; the display shows black
    const float3 display = toneMap(params.toneMapper, radiance * exposure);
    gStorageImages[params.output][threadId.xy] =
        float4(quantize(linearToSrgb(display), threadId.xy, params.frameIndex, params.dither != 0), 1.0);
}
