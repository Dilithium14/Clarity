// The denoiser's spatial filter (plan: Real-time frame pipeline, pass 10; the design notes,
// "Spatial filter (10e)"; M8 step 5): an edge-avoiding à-trous wavelet filter over both demodulated signals at once,
// guided by each pixel's variance, after temporal accumulation (10b). One dispatch a step:
//   - step 0 (prepare): each signal's slow history with its luminance variance in alpha, into the filter's first image;
//     the variance is this frame's, over the pixel's input and the firefly ring around it (passes.
//     TemporalAccumulation's spatialVariance, decision 0153; the moments history removed, decision 0154); the edge
//     stops read 10b's compact guide (passes.RestirCommon's FilterGuide);
//   - steps 1 to N: a 5 x 5 B3 kernel at stride 2^(step - 1), ping-ponging between the filter's two images, each tap
//     weighed by the kernel and by edge stops: the shared reprojection's plane test (core.Reprojection's samePlane: the
//     filter and reprojection agree on what an edge is), the shading normals' agreement raised to normalPower, the
//     luminance difference against luminanceSigma times the center's standard deviation (its variance blurred by a
//     3 x 3 Gaussian), and for specular the roughness's relative difference and the center's roughness ramp
//     (passes.RestirCommon's roughnessRamp: a near-mirror's specular light is a reflected image, and averaging its
//     neighbors smeared a lamp's reflection over the mirror corridor's dark ones, a block 1,224 times its value; the
//     kernel grows to diffuse's by α 0.3, as 10b's history cap does). The variance is filtered with the squared
//     weights. With feedback on, step 1's output replaces the histories' color (SVGF's); off (decision 0058), the
//     histories hold temporally accumulated input only. The last step writes the lit view: the pixel's emission plus
//     each filtered signal remodulated by its own albedo.
// With normal detail (decision 0091; the design notes), each diffuse tap's light is first
// reevaluated at the center's shading normal by its irradiance vector (passes.RestirCommon's normalDetailRatio), so a
// normal map's pixel-scale shading survives the blur; the vectors are filtered with the color's weights, so each
// step's output is again light and vector at that pixel's normal, and the variance takes the ratio squared. The
// luminance stop compares the taps' light as it is.
// Before step 0, with historyFixFrames on, the history fix (10c: a dispatch at VCPT_HISTORY_FIX_GATHER, then step 0
// writes what it fixed into the histories) gives pixels with a short history their neighbors' histories, so a reveal
// starts soft instead of speckled.
// Sources: Schied, Kaplanyan, Wyman, Patney, Chaitanya, Burgess, Liu, Dachsbacher, Lefohn and Salvi, "Spatiotemporal
// Variance-Guided Filtering: Real-Time Reconstruction for Path-Traced Global Illumination", HPG 2017, §4.3 to 4.5
// (the à-trous filter with variance-guided luminance stops, the variance filtered with squared weights, the first
// iteration's feedback); Dammertz, Sewtz, Hanika and Lensch, "Edge-Avoiding À-Trous Wavelet Transform for fast Global
// Illumination Filtering", HPG 2010 (the B3 kernel at growing strides); NVIDIA NRD's RELAX (structure only, decision 0030: roughness as an edge stop for specular, and the
// specular kernel shrinking with roughness).

import bsdf.StandardBsdf;
import core.Bindless;
import core.Replacement;
import core.Reprojection;
import core.Scene;
import core.ThreadTiling;
import passes.RestirCommon;

// Macros don't travel through an import.
#include "shared/DenoiseConstants.h"

// The 7 x 7 spatial estimate's half width.
// SVGF's guard against dividing by a zero standard deviation in the luminance stop.
static const float kLuminanceEpsilon = 1e-10;
// The roughness stop's floor on the center's roughness, so near-mirrors (α at the BSDF's floor) still blend with
// neighbors of the same roughness.
static const float kMinRoughnessScale = 1e-3;

// The B3 spline's weights by |offset|: 3/8, 1/4, 1/16 (Dammertz et al. 2010).
float b3Weight(int offset) {
    const int a = abs(offset);
    return a == 0 ? 0.375 : a == 1 ? 0.25 : 0.0625;
}

// The images are half floats: values and variances past the largest finite one are clamped to it (plan: Pre-exposure,
// "Precision rules"). The filter only blends and reads them as guides, so a half's rounding (under 0.05%) doesn't
// accumulate as a history's would (decision 0061).
static const float kHalfMax = 65504.0;

// What the filter's edge stops read of a pixel (passes.RestirCommon's FilterGuide, written by 10b).
FilterGuide loadGuide(RestirParams* params, uint2 pixel) {
    return unpackFilterGuide(params.denoise.filterGuide[pixel.y * params.size.x + pixel.x]);
}

float4 halfSafe(float4 value) {
    return min(value, float4(kHalfMax));
}

// Whether a neighbor lies on the center's surface (the shared plane test, of the same kind: seen alike through
// mirrors, and receive-only or not, decision 0151), and the normals' agreement weight.
// The normal stop's power and normal detail follow the center's normalShare. Where the camera reads its normal map
// unfiltered (decision 0244), neighbors' bumps differ by far more than their light, and the pixel is the average of the
// shading of many: the stop left freshly revealed pixels their one sample, and normal detail their one bump, a column of
// dots along a wall's edge. The plane test still keeps other surfaces out.
float geometryWeight(FilterGuide center, float viewDistance, FilterGuide other, float normalPower) {
    if (!other.reflects || other.replaced != center.replaced || other.receiveOnly != center.receiveOnly ||
        !samePlane(center.position, center.geometricNormal, viewDistance, other.position, other.geometricNormal)) {
        return 0.0;
    }
    const float agreement = max(dot(center.normal, other.normal), 0.0);
    if (normalPower == 128.0) { // the default: seven multiplies, where pow takes a logarithm and an exponential
        const float x2 = agreement * agreement;
        const float x4 = x2 * x2;
        const float x8 = x4 * x4;
        const float x16 = x8 * x8;
        const float x32 = x16 * x16;
        const float x64 = x32 * x32;
        return x64 * x64;
    }
    return pow(max(agreement, 1e-4), normalPower); // the power may be 0
}

// Step 0: the slow histories with their variance, into the filter's first images, where 10b hasn't written them
// (passes.RestirCommon's filterPrepareRuns: a short history). With the history fix on, a short
// history the gather fixed takes its result first, written back into the pixel's slow and fast histories (the length
// unchanged) so the next frame accumulates onto the soft start; only short histories read the gather's images, which
// hold this frame's texels exactly there.
void prepare(RestirParams* params, uint2 pixel) {
    const GpuDenoise denoise = params.denoise;
    const float4 marker = gStorageImages[denoise.filterDiffuse0][pixel];
    if (marker.a >= 0.0) {
        return; // 10b wrote this step's output: both histories are long (decision 0113)
    }
    float4 diffuse = gStorageImages[denoise.historyDiffuse][pixel];
    float4 specular = gStorageImages[denoise.historySpecular][pixel];
    const bool normalDetail = denoise.normalDetail != 0;
    float3 direction = normalDetail ? gStorageImages[denoise.historyDirection][pixel].rgb : float3(0.0);
    const float fixFrames = float(denoise.historyFixFrames);
    if (diffuse.w < fixFrames) {
        const float4 fixedDiffuse = gStorageImages[denoise.filterDiffuse1][pixel];
        if (fixedDiffuse.a < 0.0) {
            diffuse.rgb = fixedDiffuse.rgb;
            gStorageImages[denoise.historyDiffuse][pixel] = diffuse;
            gStorageImages[denoise.fastDiffuse][pixel] = float4(diffuse.rgb, 1.0);
            if (normalDetail) {
                direction = gStorageImages[denoise.filterDirection1][pixel].rgb;
                gStorageImages[denoise.historyDirection][pixel] = float4(direction, 0.0);
            }
        }
    }
    if (specular.w < fixFrames) {
        const float4 fixedSpecular = gStorageImages[denoise.filterSpecular1][pixel];
        if (fixedSpecular.a < 0.0) {
            specular.rgb = fixedSpecular.rgb;
            gStorageImages[denoise.historySpecular][pixel] = specular;
            // Its alpha, the accumulated hit distance (decision 0122), stays.
            gStorageImages[denoise.fastSpecular][pixel] =
                float4(specular.rgb, gStorageImages[denoise.fastSpecular][pixel].a);
        }
    }
    const FilterGuide center = loadGuide(params, pixel);
    float2 variance = float2(0.0);
    if (center.reflects) {
        // This frame's spatial variance, which 10b left in the marker's color (the design notes).
        variance = filterCappedVariance(denoise, marker.rg, diffuse.w, specular.w, center.alpha);
    }
    writeFilterInput(denoise, pixel, diffuse.rgb, specular.rgb, variance, normalDetail, direction);
}

// The center's variance blurred by a 3 x 3 Gaussian (SVGF), for the luminance stop.
float blurredVariance(uint slot, uint2 pixel, uint2 size) {
    float sum = 0.0;
    float weight = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const int2 tap = int2(pixel) + int2(i, j);
            if (any(tap < 0) || any(tap >= int2(size))) {
                continue;
            }
            const float w = (i == 0 ? 0.5 : 0.25) * (j == 0 ? 0.5 : 0.25);
            sum += w * gStorageImages[slot][tap].a;
            weight += w;
        }
    }
    return sum / weight;
}

// One tap of a filter step (both kernels): its edge stops and its share of the sums.
struct TapContext {
    FilterGuide center;
    float viewDistance;
    float normalPower; // the normal stop's, scaled by the center's normalShare
    uint inDiffuse;
    uint inSpecular;
    uint inDirection;
    float diffuseRate;
    float specularRate;
    float sigmaRate;
    bool symmetricStop;
    float diffuseLuminance;
    float specularLuminance;
    bool blurDiffuse;
    bool blurSpecular;
    bool lobeWeighted;
    float3 centerView;
    float hitDistance;
    float lobeAlpha2;
    float specularNeighbors;
    float roughnessRate;
    bool normalDetail;
};

struct TapSums {
    float3 diffuse;
    float3 specular;
    float2 variance;
    float2 weight;
    float3 direction;
};

// The disk kernel's taps, and the history length at which its radius equals the à-trous step's reach.
static const uint kDiskTaps = 8;
static const float kDiskHistoryKnee = 8.0;
static const float kGoldenAngle = 2.39996323;

// Point k of n on the unit disk by Vogel's spiral (radius sqrt((k + 0.5) / n), angle k golden angles), turned by
// `turn` radians.
// Source: Vogel, "A better way to construct the sunflower head", Mathematical Biosciences 44, 1979.
float2 vogelPoint(uint k, uint n, float turn) {
    const float r = sqrt((float(k) + 0.5) / float(n));
    const float angle = float(k) * kGoldenAngle + turn;
    return r * float2(cos(angle), sin(angle));
}

// The largest share of GGX's microfacet normals the lobe weight's width reaches, at a history of no frames.
static const float kLobeHistoryVolume = 0.75;

// The lobe weight's fraction of α at a pixel whose specular history holds `frames` frames (decision 0164). A share p of
// GGX's microfacet normals lies within tan θ = α √(p / (1 − p)), so the fraction f (a tangent over α) holds
// f² / (1 + f²) of them; that share widens toward kLobeHistoryVolume by 1 / (1 + frames), so a fresh or short history
// blurs over most of its lobe, and a long one (a still view's) keeps the narrow fraction decision 0122 chose. Never
// narrower than `fraction`.
// Sources: NVIDIA NRD 4.x, Common.hlsli's GetNormalWeightParam (structure only, decision 0030: percentOfVolume =
// 0.75 lerp(lobeAngleFraction, 1, 1 / (1 + accumSpeed)), the tangent by GetSpecularLobeTanHalfAngle); the share within
// an angle: Walter, Marschner, Li and Torrance, "Microfacet Models for Refraction through Rough Surfaces", EGSR 2007.
float lobeFractionForHistory(float fraction, float frames) {
    const float f2 = fraction * fraction;
    const float longShare = min(f2 / (1.0 + f2), kLobeHistoryVolume);
    const float share = lerp(longShare, kLobeHistoryVolume, 1.0 / (1.0 + max(frames, 0.0)));
    return max(sqrt(share / (1.0 - share)), fraction);
}

void tapInto(RestirParams* params, TapContext c, int2 tap, float kernel, inout TapSums sums) {
    const FilterGuide other = loadGuide(params, uint2(tap));
    const float geometry = geometryWeight(c.center, c.viewDistance, other, c.normalPower);
    if (!(geometry > 0.0)) {
        return;
    }
    const float4 d = gStorageImages[c.inDiffuse][tap];
    const float4 s = gStorageImages[c.inSpecular][tap];
    // With the symmetric stop, the wider of the center's and the tap's (the tap's own filtered variance): the
    // lower rate, since 1 / max(a, b) is min(1 / a, 1 / b).
    const float tapDiffuseRate = c.symmetricStop ? min(c.diffuseRate, c.sigmaRate * rsqrt(max(d.a, 0.0))) : c.diffuseRate;
    const float tapSpecularRate =
        c.symmetricStop ? min(c.specularRate, c.sigmaRate * rsqrt(max(s.a, 0.0))) : c.specularRate;
    const float diffuseStops = exp(-abs(signalLevel(d.rgb) - c.diffuseLuminance) * tapDiffuseRate);
    const float wd = c.blurDiffuse ? kernel * geometry * diffuseStops : 0.0;
    const float lobe = c.lobeWeighted
                           ? specularLobeWeight(c.center, c.centerView, c.hitDistance, c.lobeAlpha2, other)
                           : c.specularNeighbors;
    // Under the lobe weight the roughness stop is one-sided: a smoother tap's light lies inside the center's
    // lobe, and averaging such taps over that lobe is the center's own blur; a rougher tap's light is
    // already blurred wider than the center would, so it's stopped as before. The roughness texture's
    // sharp texels keep their sharp reflections.
    const float rougher = c.lobeWeighted ? max(other.alpha - c.center.alpha, 0.0) : abs(other.alpha - c.center.alpha);
    const float specularStops =
        lobe * exp(-abs(signalLevel(s.rgb) - c.specularLuminance) * tapSpecularRate) *
        exp(-rougher * c.roughnessRate);
    const float ws = c.blurSpecular ? kernel * geometry * specularStops : 0.0;
    // The tap's diffuse light at the center's normal (1 without normal detail).
    float ratio = 1.0;
    if (c.normalDetail && wd > 0.0) {
        const float3 b = gStorageImages[c.inDirection][tap].rgb;
        ratio = lerp(1.0, normalDetailRatio(b, other.normal, c.center.normal, params.denoise.normalDetailLimit),
                     c.center.normalShare);
        sums.direction += wd * b;
    }
    sums.diffuse += wd * ratio * d.rgb;
    sums.specular += ws * s.rgb;
    sums.variance += float2(wd * wd * ratio * ratio * d.a, ws * ws * s.a);
    sums.weight += float2(wd, ws);
}

// Steps 1 to N: one à-trous iteration over both signals, or with `disk` one of the disk kernel's. Only the last step
// writes the lit view, whose surface rebuild is most of this shader's code: `lastStep` and `disk` are compile-time
// constants in each entry point below.
void iterate(RestirParams* params, uint2 pixel, bool lastStep, bool disk) {
    const GpuDenoise denoise = params.denoise;
    const bool fromFirst = (denoise.filterStep & 1u) != 0;
    const uint inDiffuse = fromFirst ? denoise.filterDiffuse0 : denoise.filterDiffuse1;
    const uint inSpecular = fromFirst ? denoise.filterSpecular0 : denoise.filterSpecular1;
    const uint outDiffuse = fromFirst ? denoise.filterDiffuse1 : denoise.filterDiffuse0;
    const uint outSpecular = fromFirst ? denoise.filterSpecular1 : denoise.filterSpecular0;
    const uint inDirection = fromFirst ? denoise.filterDirection0 : denoise.filterDirection1;
    const uint outDirection = fromFirst ? denoise.filterDirection1 : denoise.filterDirection0;
    const bool normalDetail = denoise.normalDetail != 0;
    const float4 centerDiffuse = gStorageImages[inDiffuse][pixel];
    const float4 centerSpecular = gStorageImages[inSpecular][pixel];
    const FilterGuide center = loadGuide(params, pixel);
    float4 diffuse = centerDiffuse;
    float4 specular = centerSpecular;
    float3 direction = normalDetail ? gStorageImages[inDirection][pixel].rgb : float3(0.0);
    if (center.reflects) {
        const int stride = 1 << (denoise.filterStep - 1);
        const float viewDistance = length(center.position);
        const float normalPower = center.normalShare * denoise.filterNormalPower;
        const float diffuseLuminance = signalLevel(centerDiffuse.rgb);
        const float specularLuminance = signalLevel(centerSpecular.rgb);
        // Reciprocals, so a tap multiplies instead of divides: this pass is bound by the instructions it issues
        // (the design notes), and its time follows their count.
        const float diffuseRate =
            1.0 / (denoise.filterLuminanceSigma * sqrt(blurredVariance(inDiffuse, pixel, params.size)) + kLuminanceEpsilon);
        const float specularRate =
            1.0 / (denoise.filterLuminanceSigma * sqrt(blurredVariance(inSpecular, pixel, params.size)) + kLuminanceEpsilon);
        const float sigmaRate = 1.0 / denoise.filterLuminanceSigma;
        const float roughnessRate = 1.0 / (denoise.filterRoughnessFraction * max(center.alpha, kMinRoughnessScale));
        const float specularNeighbors = roughnessRamp(center.alpha);
        // The lobe weight (decision 0122) takes the ramp's place below kRoughSpecularAlpha, where the pixel has a hit
        // distance and is seen directly (through mirrors the guide's positions aren't relative to the pixel's eye).
        const float hitDistance = gStorageImages[denoise.fastSpecular][pixel].a;
        const bool lobeWeighted = denoise.specularLobe > 0.0 && specularNeighbors < 1.0 && !center.replaced &&
                                  hitDistance > 0.0;
        // With lobeHistory, the fraction widens as the pixel's specular history shortens (decision 0164).
        const float lobeFraction =
            lobeWeighted && denoise.specularLobeHistory != 0
                ? lobeFractionForHistory(denoise.specularLobe, gStorageImages[denoise.historySpecular][pixel].w)
                : denoise.specularLobe;
        const float lobeAlpha = lobeFraction * max(center.alpha, kMinRoughnessScale);
        const float lobeAlpha2 = lobeAlpha * lobeAlpha;
        const float3 centerView = -normalize(center.position);
        const bool symmetricStop = denoise.filterSymmetricStop != 0;
        // A signal left out of filterSignals keeps its center alone.
        const bool blurDiffuse = (denoise.filterSignals & 1u) != 0;
        const bool blurSpecular = (denoise.filterSignals & 2u) != 0;
        // The center's tap: the kernel's weight, every stop 1.
        const float centerKernel = b3Weight(0) * b3Weight(0);
        float3 diffuseSum = centerKernel * centerDiffuse.rgb;
        float3 specularSum = centerKernel * centerSpecular.rgb;
        float2 varianceSum = centerKernel * centerKernel * float2(centerDiffuse.a, centerSpecular.a);
        float2 weightSum = float2(centerKernel);
        float3 directionSum = centerKernel * direction;
        if (!disk) {
            // Most pixels' taps all lie inside the image: they skip the test.
            const bool inside = all(int2(pixel) >= 2 * stride) && all(int2(pixel) + 2 * stride < int2(params.size));
            for (int j = -2; j <= 2; ++j) {
                const float rowKernel = b3Weight(j);
                for (int i = -2; i <= 2; ++i) {
                    if (i == 0 && j == 0) {
                        continue;
                    }
                    const int2 tap = int2(pixel) + stride * int2(i, j);
                    if (!inside && (any(tap < 0) || any(tap >= int2(params.size)))) {
                        continue;
                    }
                    const FilterGuide other = loadGuide(params, uint2(tap));
                    const float geometry = geometryWeight(center, viewDistance, other, normalPower);
                    if (!(geometry > 0.0)) {
                        continue;
                    }
                    const float kernel = b3Weight(i) * rowKernel;
                    const float4 d = gStorageImages[inDiffuse][tap];
                    const float4 s = gStorageImages[inSpecular][tap];
                    // With the symmetric stop, the wider of the center's and the tap's (the tap's own filtered variance): the
                    // lower rate, since 1 / max(a, b) is min(1 / a, 1 / b).
                    const float tapDiffuseRate = symmetricStop ? min(diffuseRate, sigmaRate * rsqrt(max(d.a, 0.0))) : diffuseRate;
                    const float tapSpecularRate =
                        symmetricStop ? min(specularRate, sigmaRate * rsqrt(max(s.a, 0.0))) : specularRate;
                    const float diffuseStops = exp(-abs(signalLevel(d.rgb) - diffuseLuminance) * tapDiffuseRate);
                    const float wd = blurDiffuse ? kernel * geometry * diffuseStops : 0.0;
                    const float lobe = lobeWeighted
                                           ? specularLobeWeight(center, centerView, hitDistance, lobeAlpha2, other)
                                           : specularNeighbors;
                    // Under the lobe weight the roughness stop is one-sided: a smoother tap's light lies inside the center's
                    // lobe, and averaging such taps over that lobe is the center's own blur; a rougher tap's light is
                    // already blurred wider than the center would, so it's stopped as before. The roughness texture's
                    // sharp texels keep their sharp reflections.
                    const float rougher = lobeWeighted ? max(other.alpha - center.alpha, 0.0) : abs(other.alpha - center.alpha);
                    const float specularStops =
                        lobe * exp(-abs(signalLevel(s.rgb) - specularLuminance) * tapSpecularRate) *
                        exp(-rougher * roughnessRate);
                    const float ws = blurSpecular ? kernel * geometry * specularStops : 0.0;
                    // The tap's diffuse light at the center's normal (1 without normal detail).
                    float ratio = 1.0;
                    if (normalDetail && wd > 0.0) {
                        const float3 b = gStorageImages[inDirection][tap].rgb;
                        ratio = lerp(1.0, normalDetailRatio(b, other.normal, center.normal, denoise.normalDetailLimit), center.normalShare);
                        directionSum += wd * b;
                    }
                    diffuseSum += wd * ratio * d.rgb;
                    specularSum += ws * s.rgb;
                    varianceSum += float2(wd * wd * ratio * ratio * d.a, ws * ws * s.a);
                    weightSum += float2(wd, ws);
                }
            }
        } else {
            TapContext context;
            context.center = center;
            context.viewDistance = viewDistance;
            context.normalPower = normalPower;
            context.inDiffuse = inDiffuse;
            context.inSpecular = inSpecular;
            context.inDirection = inDirection;
            context.diffuseRate = diffuseRate;
            context.specularRate = specularRate;
            context.sigmaRate = sigmaRate;
            context.symmetricStop = symmetricStop;
            context.diffuseLuminance = diffuseLuminance;
            context.specularLuminance = specularLuminance;
            context.blurDiffuse = blurDiffuse;
            context.blurSpecular = blurSpecular;
            context.lobeWeighted = lobeWeighted;
            context.centerView = centerView;
            context.hitDistance = hitDistance;
            context.lobeAlpha2 = lobeAlpha2;
            context.specularNeighbors = specularNeighbors;
            context.roughnessRate = roughnessRate;
            context.normalDetail = normalDetail;
            TapSums sums;
            sums.diffuse = diffuseSum;
            sums.specular = specularSum;
            sums.variance = varianceSum;
            sums.weight = weightSum;
            sums.direction = directionSum;
            // The disk (the design notes, stage 2): its radius is the à-trous step's reach (2
            // strides) scaled by sqrt(kDiskHistoryKnee / (1 + n)) for the pixel's shorter slow history n, so a fresh
            // pixel blurs wider and a long history less, as NVIDIA's REBLUR sizes its blur by 1 / (1 + its
            // accumulation speed) (structure only, decision 0030), within [1, 4 strides] pixels. The points rotate by
            // the golden angle each frame and step, so their gaps fall elsewhere next frame. Radius and
            // bounds scale by diskRadiusScale (decision 0248; the design notes, step c), which grows from 1
            // over a pixel's first frames: a fresh one's stop is loose, and with the whole reach it blurred the light on
            // surfaces just revealed.
            const float history = min(gStorageImages[denoise.historyDiffuse][pixel].w,
                                      gStorageImages[denoise.historySpecular][pixel].w);
            const float grown = denoise.diskScaleFrames > 0.0 ? saturate((history - 1.0) / denoise.diskScaleFrames) : 1.0;
            const float reach = lerp(1.0, denoise.diskRadiusScale, grown);
            const float radius = clamp(2.0 * float(stride) * reach * sqrt(kDiskHistoryKnee / (1.0 + history)), reach,
                                       4.0 * float(stride) * reach);
            const float turn = kGoldenAngle * float(params.frameIndex * 3u + denoise.filterStep);
            for (uint k = 0; k < kDiskTaps; ++k) {
                const float2 point = vogelPoint(k, kDiskTaps, turn);
                const int2 offset = int2(round(radius * point));
                const int2 tap = int2(pixel) + offset;
                if (all(offset == 0) || any(tap < 0) || any(tap >= int2(params.size))) {
                    continue;
                }
                tapInto(params, context, tap, exp(-2.0 * dot(point, point)), sums);
            }
            diffuseSum = sums.diffuse;
            specularSum = sums.specular;
            varianceSum = sums.variance;
            weightSum = sums.weight;
            directionSum = sums.direction;
        }
        // The center's own weight is the kernel's (every stop 1), so neither sum is zero.
        diffuse = float4(diffuseSum / weightSum.x, varianceSum.x / (weightSum.x * weightSum.x));
        specular = float4(specularSum / weightSum.y, varianceSum.y / (weightSum.y * weightSum.y));
        direction = directionSum / weightSum.x;
    }
    gStorageImages[outDiffuse][pixel] = halfSafe(diffuse);
    gStorageImages[outSpecular][pixel] = halfSafe(specular);
    if (normalDetail) {
        gStorageImages[outDirection][pixel] = float4(clamp(direction, -kHalfMax, kHalfMax), 0.0);
    }
    if (denoise.filterStep == 1 && denoise.filterFeedback != 0) {
        const float4 history = gStorageImages[denoise.historyDiffuse][pixel];
        gStorageImages[denoise.historyDiffuse][pixel] = float4(diffuse.rgb, history.w);
        if (normalDetail) { // within half's range: the history may be RGBA16F (decision 0149)
            gStorageImages[denoise.historyDirection][pixel] = float4(clamp(direction, -kHalfMax, kHalfMax), 0.0);
        }
        const float4 historySpecular = gStorageImages[denoise.historySpecular][pixel];
        gStorageImages[denoise.historySpecular][pixel] = float4(specular.rgb, historySpecular.w);
    }
    if (lastStep && params.view == kRealtimeViewLit) {
        const uint index = pixel.y * params.size.x + pixel.x;
        const Replacement view = pixelView(params, index);
        const RestirSurface surface = loadSurface(params, index, decodePrimaryHit(params.hits[index]), view);
        float3 lit = surface.emission;
        if (surface.reflects) {
            const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
            lit += diffuse.rgb * albedos.diffuse + specular.rgb * albedos.specular;
        }
        gStorageImages[params.output][pixel] = float4(view.throughput * lit, 1.0); // through mirrors, their reflectance
    }
}

// The history fix's gather (10c): a pixel with fewer than historyFixFrames frames in a signal's slow history takes
// the 5 x 5 neighbors' slow histories at a stride of historyFixStride / (n + 1) pixels (wide for a fresh reveal,
// shrinking as the pixel's own frames accumulate), weighed by the filter's plane and normal stops, so a reveal never
// takes an occluder's light, and by each neighbor's history length plus one, so converged neighbors lead; specular
// adds the roughness stop and the center's roughness ramp (near-mirrors take none, as in the filter). Only pixels with
// a short history and a surface are written, to the filter's second images (which step 0 doesn't read), alpha -1
// marking a fixed signal: the filter leaves only variances there, never negative, so stale texels never pass for one.
// Source: NVIDIA NRD's RELAX and REBLUR (structure only, decision 0030: the history fix of short histories by a
// sparse kernel whose stride shrinks with the frames accumulated, with geometry weights only).
void historyFixGather(RestirParams* params, uint2 pixel) {
    const GpuDenoise denoise = params.denoise;
    const float4 diffuse = gStorageImages[denoise.historyDiffuse][pixel];
    const float4 specular = gStorageImages[denoise.historySpecular][pixel];
    const float frames = float(denoise.historyFixFrames);
    if (diffuse.w >= frames && specular.w >= frames) {
        return; // most pixels: before the guide's read
    }
    float4 fixedDiffuse = float4(diffuse.rgb, 0.0);
    float4 fixedSpecular = float4(specular.rgb, 0.0);
    const bool normalDetail = denoise.normalDetail != 0;
    float3 fixedDirection = normalDetail ? gStorageImages[denoise.historyDirection][pixel].rgb : float3(0.0);
    const FilterGuide center = loadGuide(params, pixel);
    const bool shortDiffuse = diffuse.w < frames;
    const bool shortSpecular = specular.w < frames && roughnessRamp(center.alpha) > 0.0;
    if (!center.reflects || !(shortDiffuse || shortSpecular)) {
        return;
    }
    {
        const float viewDistance = length(center.position);
        const float normalPower = center.normalShare * denoise.filterNormalPower;
        const float shortest = min(shortDiffuse ? diffuse.w : frames, shortSpecular ? specular.w : frames);
        // Through a convex mirror the reflection is minified: a pixel's footprint on the reflected surface is
        // footprintScale times what a flat mirror's would be, so the same stride reaches that much farther across it,
        // past the plane stop (which can't tell a near point from a far one on one wall) into other light: the gather
        // copied the reflected highlights into a lattice at the stride (decision 0138). The stride shrinks by the scale,
        // so the taps reach as far on the reflected surface as on one seen directly.
        const float minification =
            center.replaced && denoise.historyFixMinification != 0
                ? max(pixelView(params, pixel.y * params.size.x + pixel.x).footprintScale, 1.0)
                : 1.0;
        const int stride = max(int(denoise.historyFixStride / ((shortest + 1.0) * minification) + 0.5), 1);
        const float roughnessScale = denoise.filterRoughnessFraction * max(center.alpha, kMinRoughnessScale);
        const float specularNeighbors = roughnessRamp(center.alpha);
        float3 diffuseSum = float3(0.0);
        float3 specularSum = float3(0.0);
        float2 weightSum = float2(0.0);
        float3 directionSum = float3(0.0);
        for (int j = -2; j <= 2; ++j) {
            for (int i = -2; i <= 2; ++i) {
                const int2 tap = int2(pixel) + stride * int2(i, j);
                if (any(tap < 0) || any(tap >= int2(params.size))) {
                    continue;
                }
                const bool self = i == 0 && j == 0;
                const FilterGuide other = self ? center : loadGuide(params, uint2(tap));
                const float geometry =
                    self ? 1.0 : geometryWeight(center, viewDistance, other, normalPower);
                if (!(geometry > 0.0)) {
                    continue;
                }
                const float4 d = self ? diffuse : gStorageImages[denoise.historyDiffuse][tap];
                const float4 s = self ? specular : gStorageImages[denoise.historySpecular][tap];
                const float wd = geometry * (d.w + 1.0);
                const float ws = self ? s.w + 1.0
                                      : geometry * specularNeighbors * (s.w + 1.0) *
                                            exp(-abs(other.alpha - center.alpha) / roughnessScale);
                // The neighbor's diffuse light at the center's normal, as in the filter's iterations.
                float ratio = 1.0;
                if (normalDetail) {
                    const float3 b = self ? fixedDirection : gStorageImages[denoise.historyDirection][tap].rgb;
                    ratio = self ? 1.0
                                 : lerp(1.0, normalDetailRatio(b, other.normal, center.normal, denoise.normalDetailLimit),
                                        center.normalShare);
                    directionSum += wd * b;
                }
                diffuseSum += wd * ratio * d.rgb;
                specularSum += ws * s.rgb;
                weightSum += float2(wd, ws);
            }
        }
        // The center's own weight is its history length plus one, so neither sum is zero.
        if (shortDiffuse) {
            fixedDiffuse = float4(diffuseSum / weightSum.x, -1.0);
            fixedDirection = directionSum / weightSum.x;
        }
        if (shortSpecular) {
            fixedSpecular = float4(specularSum / weightSum.y, -1.0);
        }
    }
    gStorageImages[denoise.filterDiffuse1][pixel] = float4(min(fixedDiffuse.rgb, float3(kHalfMax)), fixedDiffuse.a);
    if (normalDetail) {
        gStorageImages[denoise.filterDirection1][pixel] = float4(clamp(fixedDirection, -kHalfMax, kHalfMax), 0.0);
    }
    gStorageImages[denoise.filterSpecular1][pixel] = float4(min(fixedSpecular.rgb, float3(kHalfMax)), fixedSpecular.a);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 pixel = threadId.xy;
    if (any(pixel >= params.size)) {
        return;
    }
    if (params.denoise.filterStep == VCPT_HISTORY_FIX_GATHER) {
        historyFixGather(params, pixel);
    } else {
        prepare(params, pixel);
    }
}

// The iterations are entry points of their own, so a middle step pays for neither the steps it doesn't run nor the last
// step's surface rebuild: a pipeline carries the registers and shared memory of its costliest path (decision 0108).
// Their groups run in column tiles (decision 0112): their taps then land in what nearby groups just read. The
// prepare and history-fix step is bound by DRAM, which prefers the dispatch's own row order.
[shader("compute")]
[numthreads(8, 8, 1)]
void iterateMiddle(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 pixel = tiledThread(threadId.xy, params.size, uint2(8u), kSpatialTileWidth);
    if (any(pixel >= params.size)) {
        return;
    }
    iterate(params, pixel, false, false);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void iterateLast(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 pixel = tiledThread(threadId.xy, params.size, uint2(8u), kSpatialTileWidth);
    if (any(pixel >= params.size)) {
        return;
    }
    iterate(params, pixel, true, false);
}

// The disk kernel's steps (the design notes, stage 2), entry points of their own for the same
// reason.
[shader("compute")]
[numthreads(8, 8, 1)]
void iterateDiskMiddle(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 pixel = tiledThread(threadId.xy, params.size, uint2(8u), kSpatialTileWidth);
    if (any(pixel >= params.size)) {
        return;
    }
    iterate(params, pixel, false, true);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void iterateDiskLast(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 pixel = tiledThread(threadId.xy, params.size, uint2(8u), kSpatialTileWidth);
    if (any(pixel >= params.size)) {
        return;
    }
    iterate(params, pixel, true, true);
}
