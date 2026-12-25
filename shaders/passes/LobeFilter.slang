// The lobe filter (the metal plan's stage 2, the design notes; decision 0130): primary surface
// replacement through a near-mirror (raw GGX α from the delta cutoff to replaceMaxAlpha) shows the reflected surface
// as a perfect mirror would, denoised in its own space, and this pass puts the mirror's roughness back as a
// deterministic blur of that clean image: no samples, no history. After the lit view is written (the spatial filter's
// last step, or the shading without the denoiser) and before the final resolve:
//   - prepare: the lit view plus each replaced pixel's glow (passes.PrimaryRays: the light-only emitters its ray passed
//     after a near-mirror) into the pyramid's full-resolution level, premultiplied by a mask of the replaced pixels, so
//     no blur ever takes a pixel that isn't seen through a mirror; with the filter off, the glow straight into the lit
//     view.
//   - downsample: each level from the one below, [1 3 3 1] in each axis (four bilinear taps), half its size.
//   - filter: each replaced pixel's lobe as a sum of the levels. The GGX distribution of slopes is a bivariate Student
//     t with two degrees of freedom, which is exactly a Gaussian scale mixture: per-axis variance R² / (2τ), τ
//     exponential with mean 1, so the share of the lobe with σ below e is exp(-R² / (2 e²)). Each level, read through a
//     cubic B-spline, is about a Gaussian of a known σ; it takes the share of σ between its neighbors' (an octave), which
//     keeps the long tails that make a near-mirror's haze around a bright reflected light (checked numerically: the
//     discrete mixture is within 11% of GGX's density from the core out to the farthest level). The lobe's elongation
//     along the plane of incidence (1 / cos θ, capped at maxStretch) comes from three taps a level along that axis.
//     Taps renormalize by the mask: the blur takes only what the mirror shows, so it stops at the mirror's silhouette.
//     With VCPT_LOBE_FACETS a pixel on a flat-shaded mirror (a cube's face) also stops at the mirror's own edges, where
//     the faces reflect different things (decision 0134). Three more pyramids hold the masked colors times each axis of
//     the mirrors' face normals, so a pixel with face normal n reads each level weighted by n · n': its own face whole,
//     a face at 90 degrees not at all (a cube's), and one at θ by cos θ. Smooth mirrors read the colors as before.
// Sources: Ribardière, Bringier, Meneveaux and Simonot, "STD: Student's t-Distribution of Slopes for Microfacet Based
// BSDFs", Eurographics 2017 (GGX's slopes as a Student t with two degrees of freedom); Andrews and Mallows, "Scale
// Mixtures of Normal Distributions", JRSS B 36(1), 1974 (the t as a Gaussian scale mixture); Colbert and Křivánek,
// "GPU-Based Importance Sampling", GPU Gems 3 ch. 20, 2007 (a lobe read from the mip level of its footprint); Sigg and
// Hadwiger, "Fast Third-Order Texture Filtering", GPU Gems 2 ch. 20, 2005 (the cubic B-spline from four bilinear
// taps); Jimenez, "Next Generation Post Processing in Call of Duty: Advanced Warfare", SIGGRAPH 2014 Advances (a wide,
// heavy-tailed kernel as a weighted sum of a pyramid's levels).

import core.Bindless;
import core.Replacement;
import core.Scene;

#include "shared/LobeFilter.h"

static const float kHalfMax = 65504.0;


// The passes' dispatch arguments, one thread each: entry 0 prepare at full resolution, entry k (1 to `levels`) the
// downsample writing level k, entry `levels` + 1 the filter at full resolution, each in 8 x 8 groups; all zero where
// passes.PrimaryRays found no pixel replaced past a near-mirror this frame, so a frame without one (a scene without
// near-mirrors, or a view away from them) skips the filter's work and its memory traffic.
[shader("compute")]
[numthreads(16, 1, 1)]
void arguments(uint3 threadId: SV_DispatchThreadID, uniform LobeFilterParams* params) {
    const uint entry = threadId.x;
    if (entry > params.levels + 1) {
        return;
    }
    const bool any = params.nearMirrors[0] != 0;
    uint2 size = params.size;
    if (entry <= params.levels) {
        for (uint level = 0; level < entry; ++level) {
            size = (size + 1) / 2;
        }
    }
    const uint2 groups = any ? (size + 7) / 8 : uint2(0);
    params.arguments[3 * entry] = groups.x;
    params.arguments[3 * entry + 1] = groups.y;
    params.arguments[3 * entry + 2] = any ? 1u : 0u;
}

// A pyramid level's sampled slot, 1 to VCPT_LOBE_MAX_LEVELS.
uint levelSlot(LobeFilterParams* params, uint level) {
    if (level <= 4) {
        return params.pyramidLow[level - 1];
    }
    if (level <= 8) {
        return params.pyramidMid[level - 5];
    }
    return params.pyramidHigh[level - 9];
}

// Moment pyramid `axis`'s sampled slot at `level`, 1 to VCPT_LOBE_MAX_LEVELS.
uint momentSlot(LobeFilterParams* params, uint axis, uint level) {
    const uint index = axis * VCPT_LOBE_MAX_LEVELS + level - 1;
    return params.moments[index / 4][index % 4];
}

// The standard deviation of level k, in full-resolution pixels: core.Replacement's lobeLevelSigma.
float levelSigma(uint level) {
    return lobeLevelSigma(level);
}

// A level's cubic B-spline at `uv`, as four bilinear taps.
// Source: Sigg and Hadwiger, GPU Gems 2 ch. 20 (2005).
float4 sampleBSpline(uint slot, float2 uv) {
    uint width;
    uint height;
    gTextures[slot].GetDimensions(width, height);
    const float2 size = float2(width, height);
    const float2 p = uv * size - 0.5;
    const float2 i = floor(p);
    const float2 f = p - i;
    const float2 f2 = f * f;
    const float2 f3 = f2 * f;
    const float2 w0 = (1.0 - 3.0 * f + 3.0 * f2 - f3) / 6.0;
    const float2 w1 = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0;
    const float2 w2 = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0;
    const float2 w3 = f3 / 6.0;
    const float2 g0 = w0 + w1;
    const float2 g1 = w2 + w3;
    const float2 c0 = (i - 0.5 + w1 / g0) / size;
    const float2 c1 = (i + 1.5 + w3 / g1) / size;
    const SamplerState bilinear = gSamplers[kLinearClampSampler];
    const Texture2D level = gTextures[slot];
    return g0.y * (g0.x * level.SampleLevel(bilinear, float2(c0.x, c0.y), 0.0) +
                   g1.x * level.SampleLevel(bilinear, float2(c1.x, c0.y), 0.0)) +
           g1.y * (g0.x * level.SampleLevel(bilinear, float2(c0.x, c1.y), 0.0) +
                   g1.x * level.SampleLevel(bilinear, float2(c1.x, c1.y), 0.0));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void prepare(uint3 threadId: SV_DispatchThreadID, uniform LobeFilterParams* params) {
    const uint2 pixel = threadId.xy;
    if (any(pixel >= params.size)) {
        return;
    }
    // A tile without a replaced pixel (no near-mirror word, after the frame's) only clears its share of the pyramid's
    // base: the downsamples read every texel.
    if (params.nearMirrors != nullptr && params.nearMirrors[1 + lobeTileIndex(pixel, params.size)] == 0u) {
        if ((params.flags & VCPT_LOBE_FILTER) != 0) {
            gStorageImages[params.base][pixel] = float4(0.0);
            if ((params.flags & VCPT_LOBE_FACETS) != 0) {
                [ForceUnroll]
                for (uint axis = 0; axis < 3; ++axis) {
                    gStorageImages[params.momentBase[axis]][pixel] = float4(0.0);
                }
            }
        }
        return;
    }
    const uint index = pixel.y * params.size.x + pixel.x;
    const bool replaced = decodePrimaryHit(params.hits[index]).replaced;
    float3 lit = gStorageImages[params.lit][pixel].rgb;
    if (replaced && (params.flags & VCPT_LOBE_GLOW) != 0) {
        lit += decodeReplacement(params.replacements[2 * index], params.replacements[2 * index + 1]).glow;
    }
    if ((params.flags & VCPT_LOBE_FILTER) != 0) {
        const bool mirrored = replaced && gStorageImages[params.lobe][pixel].x > 0.0;
        const float4 masked = mirrored ? float4(min(lit, float3(kHalfMax)), 1.0) : float4(0.0);
        gStorageImages[params.base][pixel] = masked;
        if ((params.flags & VCPT_LOBE_FACETS) != 0) {
            const float3 normal = gStorageImages[params.facets][pixel].xyz; // 0 where not replaced
            [ForceUnroll]
            for (uint axis = 0; axis < 3; ++axis) {
                gStorageImages[params.momentBase[axis]][pixel] = masked * normal[axis];
            }
        }
    } else if (replaced) {
        gStorageImages[params.lit][pixel] = float4(lit, 1.0);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void downsample(uint3 threadId: SV_DispatchThreadID, uniform LobeFilterParams* params) {
    const uint2 pixel = threadId.xy;
    if (any(pixel >= params.targetSize)) {
        return;
    }
    uint width;
    uint height;
    gTextures[params.source].GetDimensions(width, height);
    // At ±0.75 of a source texel from the target texel's center, each bilinear tap weighs two source texels 1 : 3, so
    // the four give [1 3 3 1] / 8 in each axis.
    const float2 step = 0.75 / float2(width, height);
    const float2 uv = (float2(pixel) + 0.5) / float2(params.targetSize);
    const SamplerState bilinear = gSamplers[kLinearClampSampler];
    const Texture2D source = gTextures[params.source];
    const float4 sum = source.SampleLevel(bilinear, uv + float2(-step.x, -step.y), 0.0) +
                       source.SampleLevel(bilinear, uv + float2(step.x, -step.y), 0.0) +
                       source.SampleLevel(bilinear, uv + float2(-step.x, step.y), 0.0) +
                       source.SampleLevel(bilinear, uv + float2(step.x, step.y), 0.0);
    gStorageImages[params.target][pixel] = 0.25 * sum;
    if ((params.flags & VCPT_LOBE_FACETS) != 0) {
        [ForceUnroll]
        for (uint axis = 0; axis < 3; ++axis) {
            const Texture2D moment = gTextures[params.momentSource[axis]];
            gStorageImages[params.momentTarget[axis]][pixel] =
                0.25 * (moment.SampleLevel(bilinear, uv + float2(-step.x, -step.y), 0.0) +
                        moment.SampleLevel(bilinear, uv + float2(step.x, -step.y), 0.0) +
                        moment.SampleLevel(bilinear, uv + float2(-step.x, step.y), 0.0) +
                        moment.SampleLevel(bilinear, uv + float2(step.x, step.y), 0.0));
        }
    }
}

// A lobe's size on the screen held to what a fold in a curved mirror's image allows. passes.PrimaryRays gives each
// axis's lobe as σ / |w|: the lobe's width on the reflected surface over the pixel's (ray cones, to first order). Where
// a concave or saddle-shaped mirror focuses the pixel's cone, w passes through 0 along a line on the screen, and σ / |w|
// spikes in a band a pixel or two wide: the blur reached far across the screen there and drew neighboring highlights
// into thin bright contours (decision 0158, on Suzanne's brow and around her eyes). To second order, near a fold w grows
// as w' x with the screen distance x, so the surface points within σ of the fold's lie within √(2σ / w') pixels of it,
// not σ / |w|. With 1/lobe = |w| / σ, its gradient g on the screen is w' / σ, and the bound is √(2 / g). The gradient is
// the smaller one-sided difference along each screen axis, so a neighbor across a silhouette (or unreplaced, lobe 0)
// doesn't shrink the bound; the larger of the two axes, so a fold at any angle counts.
// Source: the first-order footprint is Igehy, "Tracing Ray Differentials", SIGGRAPH 1999, as carried by decision 0130's
// cones; the bound is its second-order Taylor expansion about the fold (the ray mapping's stationary point), derived
// here.
float2 foldBound(LobeFilterParams* params, uint2 pixel, float2 lobe) {
    const float2 inverse = 1.0 / max(lobe, 1e-3);
    float2 gradient = float2(0.0);
    [ForceUnroll]
    for (uint axis = 0; axis < 2; ++axis) {
        const int2 step = axis == 0 ? int2(1, 0) : int2(0, 1);
        const int2 last = int2(params.size) - 1;
        const float2 before = 1.0 / max(gStorageImages[params.lobe][uint2(clamp(int2(pixel) - step, 0, last))].xy, 1e-3);
        const float2 after = 1.0 / max(gStorageImages[params.lobe][uint2(clamp(int2(pixel) + step, 0, last))].xy, 1e-3);
        gradient = max(gradient, min(abs(before - inverse), abs(after - inverse)));
    }
    return min(lobe, sqrt(2.0 / max(gradient, 1e-6)));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void applyLobes(uint3 threadId: SV_DispatchThreadID, uniform LobeFilterParams* params) {
    const uint2 pixel = threadId.xy;
    if (any(pixel >= params.size)) {
        return;
    }
    if (params.nearMirrors != nullptr && params.nearMirrors[1 + lobeTileIndex(pixel, params.size)] == 0u) {
        return; // no replaced pixel in this tile
    }
    if (!decodePrimaryHit(params.hits[pixel.y * params.size.x + pixel.x]).replaced) {
        return;
    }
    const float4 center = gStorageImages[params.base][pixel];
    float4 lobe = gStorageImages[params.lobe][pixel];
    if (!(lobe.x > 0.0)) {
        return; // replaced through glass alone: not in the pyramid, and the lit view is right as it is
    }
    if ((params.flags & VCPT_LOBE_FOLD_BOUND) != 0) {
        lobe.xy = foldBound(params, pixel, lobe.xy);
    }
    // Past deltas alone (or a lobe under a tenth of a pixel) the pixel is its own mirror image.
    if (!(lobe.x > 0.1)) {
        gStorageImages[params.lit][pixel] = float4(center.rgb, 1.0);
        return;
    }
    const float stretch = clamp(lobe.x / max(lobe.y, 1e-6), 1.0, max(params.maxStretch, 1.0));
    const float across = lobe.x / stretch; // the level's σ is the lobe's across the plane of incidence
    const float2 axis = lobe.zw;
    const float2 uv = (float2(pixel) + 0.5) / float2(params.size);
    const float spread = sqrt(1.5 * (stretch * stretch - 1.0)); // three taps at 0 and ±d: σ² + 2d² / 3 = (σ stretch)²
    // On a flat-shaded mirror, its face normal (VCPT_LOBE_FACETS), and the last level's own-face color.
    const float4 facet = (params.flags & VCPT_LOBE_FACETS) != 0 ? gStorageImages[params.facets][pixel] : float4(0.0);
    const bool faceted = facet.w > 0.5;
    float3 own = center.rgb;
    float4 sum = float4(0.0);
    float below = 0.0; // the lobe's share with σ under the last edge
    for (uint level = 0; level <= params.levels; ++level) {
        // The edge between this level's σ and the next: their geometric mean (the full-resolution level's σ is 0, so
        // its edge is level 1's over √2).
        float share = 1.0 - below;
        if (level < params.levels) {
            const float edge = level == 0 ? levelSigma(1) * 0.70710678 : sqrt(levelSigma(level) * levelSigma(level + 1));
            const float cumulative = exp(-across * across / (2.0 * edge * edge));
            share = cumulative - below;
            below = cumulative;
        }
        if (!(share > params.minWeight)) {
            continue;
        }
        if (level == 0) {
            sum += share * center;
            continue;
        }
        const uint slot = levelSlot(params, level);
        const float2 offset = axis * (levelSigma(level) * spread) / float2(params.size);
        if (!faceted) {
            float4 value = sampleBSpline(slot, uv);
            if (stretch > 1.05) {
                value = (value + sampleBSpline(slot, uv + offset) + sampleBSpline(slot, uv - offset)) / 3.0;
            }
            sum += share * value;
            continue;
        }
        // The level weighted by n · n': the moments' sum along the pixel's own face normal. Each level is normalized
        // by its own weight, so near an edge the face's colors stand for the whole level; a level with none of the
        // face (or only faces turned away) keeps the last one's.
        float4 weighted = float4(0.0);
        [ForceUnroll]
        for (uint k = 0; k < 3; ++k) {
            const uint moment = momentSlot(params, k, level);
            float4 value = sampleBSpline(moment, uv);
            if (stretch > 1.05) {
                value = (value + sampleBSpline(moment, uv + offset) + sampleBSpline(moment, uv - offset)) / 3.0;
            }
            weighted += facet[k] * value;
        }
        if (weighted.a > 1e-3) {
            own = max(weighted.rgb / weighted.a, float3(0.0));
        }
        sum += share * float4(own, 1.0);
    }
    // The mask's share renormalizes: the center is always in its own mirror, so only a lobe whose every level was
    // skipped leaves nothing to divide by.
    const float3 filtered = sum.a > 1e-4 ? sum.rgb / sum.a : center.rgb;
    gStorageImages[params.lit][pixel] = float4(filtered, 1.0);
}
