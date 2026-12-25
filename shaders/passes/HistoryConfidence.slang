// History confidence from ReSTIR DI's temporal gradients (the design notes;
// RealtimeSettings::historyConfidence): three entry points after ReSTIR's shading (7d) and the checkerboard resolve.
// - gradients: one thread per 4 x 4 stratum. Its gradient pixel is the stratum's pixel, this frame or last (last
//   frame's value read at the same pixel, then the picked pixel's history through the shared reprojection, as temporal
//   reuse reads it: invariant 7), whose shaded direct light 7d found brightest. That pixel's final reservoir sample (this frame's, or last frame's in this frame's emitter indices) is
//   shaded twice at this frame's surface: with this frame's light (pose, light group multiplier) and this frame's TLAS,
//   and with last frame's light and TLAS, the same shadow ray seed for both. Where nothing changed the two are equal
//   bit for bit, so a still scene's gradients are exactly 0. Stored: |difference| and the larger value, diffuse and
//   specular apart, exposed (invariant 6) and weighted by the reservoir's W.
// - filterGradients: four à-trous steps of a 3 x 3 kernel (1, 1/2, 1/4) over the strata, no edge stopping.
// - confidence: one thread per pixel, the filtered gradients read bilinearly: (1 - |difference| / (larger + bias))
//   raised to the sensitivity, then a short temporal filter in a space raised to the power 1/4, which holds low
//   confidence longer than high; unlike RTXDI's, a fall passes it unfiltered (the history restarts on the frame the
//   light changed), only the recovery is smoothed.
// Unlike RTXDI, the two values compared are both evaluated here, on one surface: the reuse surfaces are compact
// (quantized normals, approximated BSDF inputs), and a fresh evaluation against 7d's stored value would differ in
// every pixel of a still scene.
// Sources: Schied, Peters and Dachsbacher, "Gradient Estimation for Real-time Adaptive Temporal Filtering", HPG 2018,
// §3 to 5 (gradients from one sample re-shaded in two frames, per stratum, filtered, mapped to a history weight);
// NVIDIA RTXDI's Doc/Confidence.md and its full sample's ComputeGradients.hlsl, FilterGradientsPass.hlsl and
// ConfidencePass.hlsl (the reservoir adaptation, the stratum's brightest pick, the filter's kernel, the mapping, the
// temporal filter and its defaults; read for structure only, decision 0030).

import bsdf.StandardBsdf;
import core.Bindless;
import core.Lights;
import core.Packing;
import core.Reprojection;
import core.Reservoir;
import core.Scene;
import core.Trace;
import passes.RestirCommon;

#include "shared/Scene.h"

// The stratum's side and the temporal filter's power. RTXDI_GRAD_FACTOR is 3; 4 takes the gradients from 0.48 to 0.31
// ms and the filter from 0.12 to 0.07 at 1440p (decision 0181).
static const uint kStratum = 4;
static const float kConfidencePower = 0.25;

uint2 strataSize(RestirParams* params) {
    return (params.size + kStratum - 1) / kStratum;
}

// This frame's emitter, built as previousEmitter builds last frame's (from the instance's transform and the mesh's
// positions, not the packed table), so the two agree bit for bit where the light didn't change.
EmitterTriangle currentEmitter(RestirParams* params, uint emitter) {
    EmitterTriangle triangle = restirEmitter(params, emitter);
    const GpuEmitter record = params.emitters[emitter];
    const GpuInstance instance = params.instances[record.instance];
    const GpuGeometry geometry = params.geometries[record.geometry];
    const uint3 corners = uint3(geometry.indices[record.primitive * 3], geometry.indices[record.primitive * 3 + 1],
                                geometry.indices[record.primitive * 3 + 2]);
    triangle.p0 = transformPoint(instance.objectToWorld, geometry.positions[corners.x]);
    triangle.p1 = transformPoint(instance.objectToWorld, geometry.positions[corners.y]);
    triangle.p2 = transformPoint(instance.objectToWorld, geometry.positions[corners.z]);
    emitterPiecePositions(emitterDivisions(geometry), record.flags, triangle.p0, triangle.p1, triangle.p2);
    const float3 edgeCross = cross(triangle.p1 - triangle.p0, triangle.p2 - triangle.p0);
    triangle.area = 0.5 * length(edgeCross);
    triangle.normal = safeNormalize(edgeCross, float3(0.0, 0.0, 1.0));
    triangle.groupMultiplier = params.lightGroups[instance.lightGroup].multiplier;
    return triangle;
}

// The light sample's shaded luminance at the surface, diffuse and specular, in one frame's light and TLAS (0 where
// it's occluded or contributes nothing).
float2 shadedLuminance(SceneTables scene, RestirSurface surface, EmitterTriangle triangle, float2 barycentrics,
                       uint seed) {
    const LightContribution contribution = evaluateLightSample(surface, triangle, barycentrics, true);
    if (!contribution.valid || !lightVisible(scene, surface, contribution.point, contribution.lightNormal, seed)) {
        return float2(0.0);
    }
    return float2(luminance(contribution.diffuse), luminance(contribution.specular));
}

// The gradient at a pixel, for this frame's reservoir or (`fromHistory`) last frame's at `previousPixel`.
float4 pixelGradient(RestirParams* params, uint2 pixel, bool fromHistory, uint2 previousPixel) {
    const uint index = pixel.y * params.size.x + pixel.x;
    const RestirSurface surface = loadSurface(params, index);
    if (!surface.reflects || surface.glass) {
        return float4(0.0);
    }
    Reservoir reservoir;
    if (fromHistory) {
        const uint previousIndex = previousPixel.y * params.size.x + previousPixel.x;
        const Reservoir before = unpackReservoir(params.previousReservoirs[previousIndex]);
        reservoir = translateHistory(params, before);
        if (before.valid && !reservoir.valid) {
            // Its emitter left the scene: the light it gave last frame is gone.
            const float2 value = unpackTwoHalves(params.previousDirectLuminance[previousIndex]) * params.exposure;
            return float4(value, value);
        }
    } else {
        reservoir = unpackReservoir(params.reservoirs[index]);
    }
    if (!reservoir.valid) {
        return float4(0.0);
    }
    const EmitterTriangle now = currentEmitter(params, reservoir.emitter);
    const EmitterTriangle then = previousEmitter(params, reservoir.emitter);
    float weight = reservoir.contributionWeight * params.exposure;
    if (fromHistory) {
        weight *= areaRatio(now, then); // last frame's W, in last frame's area measure
    }
    const uint seed = restirRaySeed(restirPixelSeed(params, pixel), params.frameIndex, kShadowSegment);
    const float2 valueNow = weight * shadedLuminance(sceneTables(params), surface, now, reservoir.barycentrics, seed);
    const float2 valueThen =
        weight * shadedLuminance(previousSceneTables(params), surface, then, reservoir.barycentrics, seed);
    const float4 gradient = float4(abs(valueNow - valueThen), max(valueNow, valueThen));
    return all(isfinite(gradient)) ? gradient : float4(0.0);
}

// Source: Schied et al. 2018, §4 (one gradient per stratum, at the sample re-shaded); RTXDI's ComputeGradients.hlsl
// (the brightest pixel of the stratum, this frame's or last frame's).
[shader("compute")]
[numthreads(8, 8, 1)]
void gradients(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 strata = strataSize(params);
    if (any(threadId.xy >= strata)) {
        return;
    }
    float brightest = 0.0;
    uint2 pick = uint2(0);
    bool pickFromHistory = false;
    for (uint y = 0; y < kStratum; ++y) {
        for (uint x = 0; x < kStratum; ++x) {
            const uint2 pixel = threadId.xy * kStratum + uint2(x, y);
            if (any(pixel >= params.size)) {
                continue;
            }
            const uint index = pixel.y * params.size.x + pixel.x;
            // With the checkerboard, only this frame's active field was shaded (restirThreadPixel's field).
            const bool shaded = params.checkerboard == 0 || (pixel.x & 1u) == ((pixel.y + params.frameIndex) & 1u);
            if (shaded) {
                const float2 value = unpackTwoHalves(params.directLuminance[index]);
                if (max(value.x, value.y) > brightest) {
                    brightest = max(value.x, value.y);
                    pick = pixel;
                    pickFromHistory = false;
                }
            }
            if (params.confidenceHistoryValid == 0) {
                continue;
            }
            // Last frame's candidate is its value at the same pixel: the pick only chooses which pixel's gradient to
            // take, and the picked one alone goes through the shared reprojection and temporal reuse's history pixel
            // choice (historyPixel, below). Still, the same pixel is the reprojected one; moving, the choice can fall
            // a few pixels off the brightest. Each pixel's reprojection record and a scattered read of last frame's
            // luminance cost 0.21 ms at 1440p, more than the rest of the pick (the reads are bandwidth-bound: a
            // separate pass of one thread per pixel cost the same, with global or group-shared atomics).
            const float2 value = unpackTwoHalves(params.previousDirectLuminance[index]);
            if (max(value.x, value.y) > brightest) {
                brightest = max(value.x, value.y);
                pick = pixel;
                pickFromHistory = true;
            }
        }
    }
    // Without last frame (a cut, a reset, the first frame on) there is nothing to compare: no gradient.
    float4 gradient = float4(0.0);
    if (brightest > 0.0 && params.confidenceHistoryValid != 0) {
        uint2 previous = uint2(0);
        if (pickFromHistory) {
            const uint index = pick.y * params.size.x + pick.x;
            pickFromHistory = historyPixel(params, pick, unpackReprojection(params.reprojection[index]), previous);
        }
        gradient = pixelGradient(params, pick, pickFromHistory, previous);
    }
    params.gradients[threadId.y * strata.x + threadId.x] = gradient;
}

// Source: RTXDI's FilterGradientsPass.hlsl (four à-trous steps, 1 << step strata apart, of a 3 x 3 kernel weighted 1
// at the center, 1/2 along the axes, 1/4 on the diagonals; taps outside the image left out).
[shader("compute")]
[numthreads(8, 8, 1)]
void filterGradients(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 strata = strataSize(params);
    if (any(threadId.xy >= strata)) {
        return;
    }
    const bool even = (params.confidenceStep & 1u) == 0;
    float4* source = even ? params.gradients : params.gradientsSwap;
    float4* target = even ? params.gradientsSwap : params.gradients;
    const int step = 1 << params.confidenceStep;
    float4 sum = float4(0.0);
    float weightSum = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const int2 tap = int2(threadId.xy) + int2(x, y) * step;
            if (any(tap < 0) || any(tap >= int2(strata))) {
                continue;
            }
            const float weight = (x == 0 ? 1.0 : 0.5) * (y == 0 ? 1.0 : 0.5);
            sum += weight * source[uint(tap.y) * strata.x + uint(tap.x)];
            weightSum += weight;
        }
    }
    target[threadId.y * strata.x + threadId.x] = sum / weightSum;
}

// Source: RTXDI's ConfidencePass.hlsl (the mapping, the darkness bias, and the temporal filter blended at
// 1 / (history + 1) in a space raised to the power 1/4).
[shader("compute")]
[numthreads(8, 8, 1)]
void confidence(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 pixel = threadId.xy;
    if (any(pixel >= params.size)) {
        return;
    }
    const uint index = pixel.y * params.size.x + pixel.x;
    const int2 strata = int2(strataSize(params));
    const float2 position = (float2(pixel) + 0.5) / float(kStratum) - 0.5;
    const int2 base = int2(floor(position));
    const float2 f = position - float2(base);
    float4 gradient = float4(0.0);
    for (int y = 0; y <= 1; ++y) {
        for (int x = 0; x <= 1; ++x) {
            const int2 tap = clamp(base + int2(x, y), int2(0), strata - 1);
            const float weight = (x == 0 ? 1.0 - f.x : f.x) * (y == 0 ? 1.0 - f.y : f.y);
            gradient += weight * params.gradients[uint(tap.y) * uint(strata.x) + uint(tap.x)];
        }
    }
    gradient = max(gradient, float4(0.0));
    const float2 larger = gradient.zw + params.confidenceDarknessBias;
    const float2 ratio = select(larger > 0.0, gradient.xy / max(larger, float2(1e-30)), float2(0.0));
    float2 confidence = pow(saturate(1.0 - ratio), params.confidenceSensitivity);
    if (params.confidenceHistoryValid != 0) {
        const Reprojection reprojection = unpackReprojection(params.reprojection[index]);
        if (reprojection.valid) {
            const uint2 previous = reprojection.previousPixel;
            const float2 before =
                saturate(unpackTwoHalves(params.previousConfidence[previous.y * params.size.x + previous.x]));
            const float2 blended = lerp(pow(before, kConfidencePower), pow(confidence, kConfidencePower),
                                        params.confidenceBlend);
            // A fall is taken at once, only the recovery filtered: blended alone, a light switched off read 0.1 on
            // its frame where its own value was 0.004, and a 32-frame history kept 3 frames of the old light (the
            // ghosting suite's light switch without the records: +96% bright on that frame).
            confidence = min(confidence, pow(saturate(blended), 1.0 / kConfidencePower));
        }
    }
    params.confidence[index] = packTwoHalves(confidence);
    if (params.view == kRealtimeViewConfidence) {
        gStorageImages[params.output][pixel] = float4(confidence, 0.0, 1.0);
    }
}
