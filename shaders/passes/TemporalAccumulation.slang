// The denoiser's temporal accumulation (plan: Real-time frame pipeline, pass 10; the design notes, "Temporal accumulation"; M8 step 4): each pixel blends 10a's demodulated diffuse and specular light into
// its histories, and with the spatial filter off writes the lit view: its emission plus each history remodulated by
// its own albedos (with it on, its last step does: passes.SpatialFilter).
//
// - History is read by surface motion: bilinear over the four pixels around the reprojected point, each tested with
//   the shared validity function at its own coordinate (invariant 7; decision 0046: never the nearest pixel alone),
//   failed taps' weights going to the others. A pixel whose footprint survived only in part keeps a history shortened
//   by the share that survived, so it doesn't stick to one surviving tap; and by the shared reprojection's footprint
//   quality where its surface now spreads over more pixels (core.Reprojection's footprintQuality).
// - Each signal keeps a slow history (its length in frames in alpha) and a fast one for anti-lag (step 6). Its
//   luminance variance is this frame's, over the input at the pixel and the firefly ring (spatialVariance; decision
//   0153, the moments history removed by decision 0154), as NVIDIA NRD's REBLUR takes its σ.
// - A history of n frames blends the new frame in at 1 / (n + 1), so up to the cap it is the plain mean of its frames;
//   at the cap it becomes an exponential average over about that many frames. Diffuse's cap is fixed; specular's grows
//   with roughness, from a near-mirror's few frames (its reflection moves with the view) to diffuse's.
// - Anti-lag (10d, antiLagSigmas): after blending, the slow history's luminance is clamped to the fast history's
//   ± antiLagSigmas standard errors of the fast mean (the frame's variance over the fast history's frames), its color
//   scaled with it, and its length shortened by the share of the gap the clamp closed, so after
//   a change the slow history re-accumulates from where the fast one is instead of fading over its whole length.
// - On frames that aren't still, the caps fall toward GpuDenoise::motionHistory with the camera's parallax at the
//   pixel (motionShare): at 20 frames a second a 32-frame history lags a moving view by over a second.
// - On still frames (still-scene accumulation: shared::GpuDenoise::still) the caps become VCPT_STILL_HISTORY, so a
//   still view keeps averaging frames instead of holding the caps' exponential average; the first frame that isn't
//   still blends at 1 / cap again, which returns every pixel to its cap. Anti-lag rests on still frames: nothing
//   changed, and its box's noise trips would keep cutting a long history.
// - With the adaptive firefly clamp (adaptiveFireflyScale, decision 0082), each signal's input is first scaled down to
//   at most that many times the larger of the reprojected slow history's luminance and its 8 neighbors' mean this
//   frame (at stride 2, itself left out, so a spike can't raise its own limit): a lone spike far above what the pixel
//   and its surroundings see is cut, while consistent light passes however bright it is. Two references, so the limit
//   doesn't collapse where one of them is dark (a reveal without history; a lone lit pixel). Near-mirror specular is
//   left uncut unless fireflyNearMirrors is set (decision 0085): its reflections of lights are rare and bright under
//   jitter, and real.
// - Specular virtual motion (virtualMotion, M8 step 7): the specular history is also read where the reflection's
//   virtual image was last frame, the point along the view ray at the surface's distance plus the specular hit
//   distance (a plane mirror's virtual image), bilinear with each tap tested by the shared validity function at its
//   own coordinate against this pixel's surface (invariant 7: the taps must show the same plane). The two reads blend
//   by roughness, virtual for near-mirrors fading to surface over the roughness ramp; where the virtual read fails
//   the surface one stands alone, and where both fail the history restarts. With virtualConfidence (decision 0092),
//   each virtual tap also counts by its confidence (virtualTapTests: last frame's shading normal within the
//   specular lobe, and its roughness), and the virtual share falls by the taps' mean confidence, so a glossy surface no
//   plane mirror describes (curved, normal-mapped) falls back to the surface read.
// - With specularConfidenceCaps (decision 0165), the reads' confidences cap their histories instead of shortening the
//   history every frame: each read keeps its frames up to specularHistoryMax times its confidence (the virtual read's
//   from its taps, the surface read's from how far the view turned against the lobe: surfaceReadConfidence), the
//   history follows the read that holds more of them, and the roughness cap gives way to specularHistoryMax. With
//   specularHistoryClip as well (decision 0166), a virtual tap that fails only the normal test still counts, but the
//   share of the history it brought is clipped to this frame's neighborhood box before it blends.
// - History is cut short within decision 0040's light change records of this frame.
// - With history confidence (RealtimeSettings::historyConfidence; passes.HistoryConfidence), each history keeps its
//   confidence's share of its frames: where ReSTIR DI's light changed this frame, recorded or not, it restarts.
// - With normal detail (decision 0091), the slow diffuse history's irradiance vector is read, blended, scaled and
//   restarted exactly as its color, so it stays the vector of the history's light (passes.SpatialFilter evaluates it).
// Sources: Schied et al., "Spatiotemporal Variance-Guided Filtering", HPG 2017, §4.1 to 4.2 (bilinear history with each
// tap tested); NVIDIA NRD's RELAX (structure only, decision 0030: history
// shortened by the footprint's surviving share, the fast history beside the slow one, and anti-lag: the slow history
// clamped to a box around the fast one and its length shortened by the clamp).

import bsdf.StandardBsdf;
import core.Bindless;
import core.Camera;
import core.Packing;
import core.Replacement;
import core.Reprojection;
import core.Scene;
import passes.RestirCommon;

#include "shared/DenoiseConstants.h"
#include "shared/ReprojectionConstants.h"
#include "shared/Scene.h"

// The fast histories are half floats: a blend stays below the largest finite one (plan: Pre-exposure, "Precision
// rules"). The slow ones are fp32 (decision 0061).
static const float kHalfMax = 65504.0;

uint specularHistoryCap(RestirParams* params, float alpha) {
    const float t = roughnessRamp(alpha);
    return uint(lerp(float(params.denoise.specularHistoryMin), float(params.denoise.specularHistoryMax), t) + 0.5);
}

// Last frame's histories at the pixel's reprojected point.
struct History {
    float4 slowDiffuse; // rgb, history length
    float4 slowSpecular;
    float3 fastDiffuse;
    float3 fastSpecular;
    float specularHit; // the accumulated specular hit distance (the fast specular history's alpha, decision 0122)
    float3 direction; // the slow diffuse history's irradiance vector, with normal detail
    float2 debt;      // the firefly clamps' owed light, diffuse and specular luminance (GpuDenoise::clampDebt)
    bool valid;
};

History readHistory(RestirParams* params, uint2 pixel, PrimaryHit hit, inout PreviousTriangleCache triangle) {
    History history;
    history.slowDiffuse = float4(0.0);
    history.slowSpecular = float4(0.0);
    history.fastDiffuse = float3(0.0);
    history.fastSpecular = float3(0.0);
    history.specularHit = 0.0;
    history.direction = float3(0.0);
    history.debt = float2(0.0);
    history.valid = false;
    const bool debts = params.denoise.clampRepayFrames > 0.0;
    const uint index = pixel.y * params.size.x + pixel.x;
    const Reprojection reprojection = unpackReprojection(params.reprojection[index]);
    if (params.denoise.accumulate == 0 || params.denoise.historyValid == 0) {
        return history;
    }
    if (!reprojection.valid) {
        // With VCPT_DENOISE_CURVED_STILL_HISTORY (opt-in), on a still frame a pixel seen through curved mirrors keeps
        // its own history: nothing moved, so it views the same mirror point, and through a crease, where the
        // normal turns within a pixel, the jittered ray reflects to another surface every frame and the shared
        // reprojection rightly rejects each one. Its history restarted every frame, so it stayed one frame's noise
        // and the adaptive clamp had only its ring to compare with: a quarter of Suzanne's highlight pixels, cut
        // darker. The history is then the mean over the jitter's footprint, as the final resolve's still history
        // (VCPT_RESOLVE_STILL_HISTORY, decision 0132). Only there: at an ordinary silhouette the demodulated light of
        // two surfaces would mix and be remodulated with one's albedo. Measured at Suzanne (the design notes): still flicker's p99 4.2 to 3.9 levels, but her settled highlights 0.820 to 0.796 of the
        // reference (0.935 to 0.890 with the clamp off): the jitter's surfaces mix there too.
        const bool keep = (params.denoise.replacedFlags & VCPT_DENOISE_CURVED_STILL_HISTORY) != 0 && hit.replaced &&
                          (uint(gStorageImages[params.motion][pixel].w + 0.5) & VCPT_MOTION_CURVED) != 0;
        if (!keep) {
            return history;
        }
        history.slowDiffuse = gStorageImages[params.denoise.previousHistoryDiffuse][pixel];
        history.slowSpecular = gStorageImages[params.denoise.previousHistorySpecular][pixel];
        history.fastDiffuse = gStorageImages[params.denoise.previousFastDiffuse][pixel].rgb;
        const float4 fastSpecular = gStorageImages[params.denoise.previousFastSpecular][pixel];
        history.fastSpecular = fastSpecular.rgb;
        history.specularHit = fastSpecular.a;
        if (params.denoise.normalDetail != 0) {
            history.direction = gStorageImages[params.denoise.previousHistoryDirection][pixel].rgb;
        }
        if (debts) {
            history.debt = gStorageImages[params.denoise.previousClampDebt][pixel].xy;
        }
        history.valid = true;
        return history;
    }
    const GpuInstance instance = params.instances[hit.instance];
    const PreviousSurface surface =
        previousSurface(instance, params.geometries[instance.firstGeometry + hit.localGeometry], hit);
    PreviousFrame frame;
    frame.hits = params.previousHits;
    frame.instanceRemap = params.instanceRemap;
    frame.instanceRemapCount = params.instanceRemapCount;
    frame.viewToWorld = params.previousViewToWorld;
    frame.tanHalfFovY = params.previousTanHalfFovY;
    frame.size = params.size;
    frame.valid = params.previousValid != 0;
    float2 point = float2(pixel) + 0.5 + gStorageImages[params.motion][pixel].xy;
    if (!all(isfinite(point))) {
        point = float2(reprojection.previousPixel) + 0.5;
    }
    const float2 corner = floor(point - 0.5);
    float2 fraction = (point - 0.5) - corner;
    // A still pixel's motion vector carries float noise (decision 0046's kHistoryCenterSnap): on a center, it's on it.
    fraction = select(fraction < kHistoryCenterSnap, float2(0.0), fraction);
    fraction = select(fraction > 1.0 - kHistoryCenterSnap, float2(1.0), fraction);
    float weight = 0.0;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const float w = (i == 0 ? 1.0 - fraction.x : fraction.x) * (j == 0 ? 1.0 - fraction.y : fraction.y);
            const int2 tap = int2(corner) + int2(i, j);
            if (!(w > 0.0) || any(tap < 0) || any(tap >= int2(params.size))) {
                continue;
            }
            const bool shared = all(uint2(tap) == reprojection.previousPixel);
            if (!shared &&
                !reprojectionValid(surface, float2(tap) + 0.5, frame, params.geometries, params.instances, triangle)) {
                continue;
            }
            history.slowDiffuse += w * gStorageImages[params.denoise.previousHistoryDiffuse][tap];
            history.slowSpecular += w * gStorageImages[params.denoise.previousHistorySpecular][tap];
            history.fastDiffuse += w * gStorageImages[params.denoise.previousFastDiffuse][tap].rgb;
            const float4 fastSpecular = gStorageImages[params.denoise.previousFastSpecular][tap];
            history.fastSpecular += w * fastSpecular.rgb;
            history.specularHit += w * fastSpecular.a;
            if (params.denoise.normalDetail != 0) {
                history.direction += w * gStorageImages[params.denoise.previousHistoryDirection][tap].rgb;
            }
            if (debts) {
                history.debt += w * gStorageImages[params.denoise.previousClampDebt][tap].xy;
            }
            weight += w;
        }
    }
    if (!(weight > 0.0)) {
        return history;
    }
    history.slowDiffuse /= weight;
    history.slowSpecular /= weight;
    history.fastDiffuse /= weight;
    history.fastSpecular /= weight;
    history.specularHit /= weight;
    history.direction /= weight;
    history.debt /= weight;
    // The footprint's surviving share shortens the history (it is at most 1 by construction), and so does the shared
    // reprojection's footprint quality, where the surface now spreads over more pixels than last frame.
    history.slowDiffuse.w =
        floor(historyLengthWithQuality(history.slowDiffuse.w * weight, reprojection.quality) + 0.5);
    history.slowSpecular.w =
        floor(historyLengthWithQuality(history.slowSpecular.w * weight, reprojection.quality) + 0.5);
    history.valid = true;
    return history;
}

// The input luminances that the firefly ring reads, tiled: each 8 x 8 group loads the 16 x 16 pixels
// around it once (4 a thread for each signal) in place of up to 34 image loads a pixel, the same values summed in the
// same order, so the results don't change. The ring's 16 loads cost 0.8 ms at 1440p (2026-11-26). The ring's stride
// (2, or 4 at half-resolution indirect light) stays within the tile's radius.
static const int kLuminanceTileRadius = 4;
static const int kLuminanceTileSide = 8 + 2 * kLuminanceTileRadius;
groupshared float gDiffuseLuminance[kLuminanceTileSide * kLuminanceTileSide];
groupshared float gSpecularLuminance[kLuminanceTileSide * kLuminanceTileSide];

// Every thread of the group calls it, before any returns (it ends in a barrier).
void loadLuminanceTile(RestirParams* params, int2 origin, uint threadIndex) {
    for (uint k = threadIndex; k < uint(kLuminanceTileSide * kLuminanceTileSide); k += 64u) {
        const int2 p = origin - kLuminanceTileRadius + int2(int(k) % kLuminanceTileSide, int(k) / kLuminanceTileSide);
        float2 luminance = float2(0.0);
        if (all(p >= 0) && all(p < int2(params.size))) {
            luminance = float2(signalLevel(gStorageImages[params.denoise.inputDiffuse][p].rgb),
                               signalLevel(gStorageImages[params.denoise.inputSpecular][p].rgb));
        }
        gDiffuseLuminance[k] = luminance.x;
        gSpecularLuminance[k] = luminance.y;
    }
    GroupMemoryBarrierWithGroupSync();
}

// A signal's input luminance (0 diffuse, 1 specular) at an in-bounds pixel within the tile's radius of the group at
// `origin`. Two arrays, not one of float2: a component picked at run time cost 0.05 ms.
float inputLuminance(uint signal, int2 p, int2 origin) {
    const int2 local = p - origin + kLuminanceTileRadius;
    const int at = local.y * kLuminanceTileSide + local.x;
    return signal == 0u ? gDiffuseLuminance[at] : gSpecularLuminance[at];
}


// Each signal's per-frame luminance variance (diffuse in x, specular in y) from this frame's input
// (decision 0153, the design notes): the sample variance over the pixel and the firefly
// ring's 8 pixels at its stride, 2 pixels or 4 at half-resolution indirect light, so the fill's 3 x 3 copies of one
// traced sample don't pass for nine samples (decision 0147). Its spread includes the light's own detail as well as
// its noise.
// Source: NVIDIA NRD's REBLUR (read for structure only, decision 0030), which takes its anti-lag's σ from a small
// spatial neighborhood each frame instead of temporal moments; SVGF (Schied et al. 2017) estimates the variance
// spatially where a history is too short for its moments.
float2 spatialVariance(RestirParams* params, uint2 pixel, int2 origin, out float2 ringMean) {
    const int stride = int(params.denoise.fireflyRingStride);
    float2 sum = float2(0.0);
    float2 squares = float2(0.0);
    float count = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const int2 p = int2(pixel) + stride * int2(i, j);
            if (all(p >= 0) && all(p < int2(params.size))) {
                const float2 l = float2(inputLuminance(0u, p, origin), inputLuminance(1u, p, origin));
                sum += l;
                squares += l * l;
                count += 1.0;
            }
        }
    }
    const float2 mean = sum / max(count, 1.0);
    ringMean = mean;
    return max(squares / max(count, 1.0) - mean * mean, 0.0) * (count / max(count - 1.0, 1.0));
}

// The variance the spatial filter's luminance stop reads (decision 0156): this frame's, or with history deviation at
// least the square of how far the accumulated light lies from this frame's input mean around the pixel. This frame's
// variance alone describes this frame's samples, but the filter blurs the history: a bright sample that a short
// history (in motion) took in a few frames ago sits in a calm neighborhood now, and the narrow stop that calm sets
// refused every neighbor, so the sample stayed a lone bright pixel until the history let it go. A temporal variance
// carries such a sample's spread (SVGF's moments: its squared distance over the frames it's in); the distance itself
// is a lower bound of that, with nothing more to store. Against the Backrooms' carpet in motion it removed 83% of the
// bright pixels and a quarter of the seed-to-seed noise, the brightness within 0.1%.
// Source: Schied et al., "Spatiotemporal Variance-Guided Filtering", HPG 2017, §4.2 (the luminance stop's variance
// from the history's moments) and §4.4.
float2 filterVariance(RestirParams* params, float2 frameVariance, float2 frameMean, float3 diffuse, float3 specular) {
    if (params.denoise.filterHistoryDeviation == 0u) {
        return frameVariance;
    }
    const float2 deviation = float2(signalLevel(diffuse), signalLevel(specular)) - frameMean;
    return max(frameVariance, deviation * deviation);
}

// GGX's share of microfacet normals the confidence's lobe holds: its half angle is atan(alpha sqrt(p / (1 - p))).
static const float kVirtualLobeShare = 0.75;
// The normal test's smallest lobe half angle, in radians: the guide's packed normals and a near-mirror's jitter.
static const float kVirtualMinLobeAngle = 0.01;

// How far a virtual tap's history can be trusted for this pixel (decision 0092): last frame's surface there must turn
// its shading normal within the specular lobe's half angle of this pixel's (a plane mirror's virtual image keeps one
// normal), and have about the same roughness (the spatial filter's roughness stop).
// Source: NVIDIA NRD 4.x, REBLUR_TemporalAccumulation.cs.hlsl's virtual history confidence (structure only, decision
// 0030: roughness and normal weights at the virtual location, the normal's within the lobe's half angle by
// GetEncodingAwareNormalWeight's double smoothstep); the half angle from GGX's distribution of microfacet normals,
// tan^2 theta / (alpha^2 + tan^2 theta) within theta (Walter, Marschner, Li and Torrance, EGSR 2007).
// The two tests apart: x the normal's, y the roughness's (the confidence is their product).
float2 virtualTapTests(RestirParams* params, uint2 tap, float3 normal, float alpha) {
    const FilterGuide before = unpackFilterGuide(params.denoise.previousFilterGuide[tap.y * params.size.x + tap.x]);
    if (!before.reflects) {
        return float2(0.0);
    }
    const float maxAngle =
        max(atan(alpha * sqrt(kVirtualLobeShare / (1.0 - kVirtualLobeShare))), kVirtualMinLobeAngle);
    const float angle = acos(clamp(dot(normal, before.normal), -1.0, 1.0));
    const float normalWeight = smoothstep(0.05, 0.95, smoothstep(0.0, 1.0, 1.0 - angle / maxAngle));
    // Between two near-mirrors (decisions 0128 and 0129) the stop below, relative to α itself, failed nearly every tap
    // on a roughness map's texels (the Backrooms' metal: α 0.00002 to 0.05 in an FBM pattern), so the history restarted
    // every frame and a moving camera saw grain; no test at all mixed sharp texels' history with blurry ones' and
    // smeared the cloudy halo the map gives a reflected light. By the ratio of the two α (e^-1 at a factor of e),
    // texels of about the same sharpness share history: on recorded metal paths the closest to the reference of the
    // three. virtualConfidence 2 keeps the stop below, 3 no test.
    if (params.denoise.virtualConfidence != 2u && alpha < kNearMirrorAlpha && before.alpha < kNearMirrorAlpha) {
        return float2(normalWeight, params.denoise.virtualConfidence == 3u
                                        ? 1.0
                                        : exp(-abs(log(max(before.alpha, 1e-5) / max(alpha, 1e-5)))));
    }
    const float roughnessScale = params.denoise.filterRoughnessFraction * max(alpha, 1e-3);
    return float2(normalWeight, exp(-abs(before.alpha - alpha) / roughnessScale));
}

// Below this normal curvature (1 / m), in every direction, a surface counts as flat for virtual motion.
static const float kVirtualFlatCurvature = 0.0125;

// How far along a curved surface last frame's reflected point was reflected (curved virtual motion): the world step from
// the hit to the point where last frame's eye, `eyeStep` from this frame's, saw the point this frame's eye sees
// reflected at distance `h` along the mirror direction. The half vector there must lie along the normal, which turns by
// K d over a step d (the curvature tensor, core.Scene's vertexCurvatureForm or, on a skinned mesh, its
// triangleCurvatureForm: convex positive); to first order in the
// step that is the 2 x 2 system
//   (M (1 / eyeDistance + 1 / h) + 2 cos θ K) d = M eyeStep / eyeDistance,  M = I - wo woᵀ in the tangent plane,
// since the mirror direction's tangential part is wo's negated. K = 0 gives the plane mirror's virtual image; a convex
// surface's reflections slide less across it, down to not at all on a tiny sphere, and each of the surface's two
// directions by its own curvature. `turned` is the shading normal there, for the tap's normal test. False where the
// surface is flat here, or where a concave one focuses the reflection on the eye.
// Sources: Jakob and Marschner, "Manifold Exploration", SIGGRAPH 2012, section 4 (the half vector constraint's
// derivatives); the same step for reprojecting reflections: Zimmer et al., "Path-space Motion Estimation and
// Decomposition for Robust Animation Filtering", EGSR 2015, section 4.
bool curvedVirtualStep(RestirParams* params, PrimaryHit hit, RestirSurface surface, float3 toSurface,
                       float eyeDistance, float3 eyeStep, float h, out float3 step, out float3 turned) {
    step = float3(0.0);
    turned = surface.frame.normal;
    const GpuInstance instance = params.instances[hit.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + hit.localGeometry];
    const float3 n = surface.frame.normal;
    const float3 u = perpendicularUnit(n);
    const float3 v = cross(n, u);
    const float3 weights = float3(1.0 - hit.barycentrics.x - hit.barycentrics.y, hit.barycentrics.x, hit.barycentrics.y);
    float3 form;
    if (!vertexCurvatureForm(geometry, instance.objectToWorld, hit.primitive, weights, surface.horizonNormal, u, v,
                             form)) {
        // A skinned mesh has no tensors, its bind pose's curvature not being the posed surface's: the posed triangle's
        // own fit, as its mirrors take (decision 0247).
        form = triangleCurvatureForm(
            reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics), u, v);
    }
    if (!(max(abs(form.x) + abs(form.y), abs(form.z) + abs(form.y)) > kVirtualFlatCurvature)) {
        return false;
    }
    if (isDoubleSided(params.materials[geometry.material])) {
        // The tensor is the front's: seen from behind, the surface bends the other way.
        const float3 p0 = transformPoint(instance.objectToWorld, geometry.positions[geometry.indices[hit.primitive * 3]]);
        const float3 p1 = transformPoint(instance.objectToWorld, geometry.positions[geometry.indices[hit.primitive * 3 + 1]]);
        const float3 p2 = transformPoint(instance.objectToWorld, geometry.positions[geometry.indices[hit.primitive * 3 + 2]]);
        form *= dot(cross(p1 - p0, p2 - p0), surface.geometricNormal) < 0.0 ? -1.0 : 1.0;
    }
    const float3 wo = -toSurface / max(eyeDistance, 1e-6);
    const float cosine = max(dot(wo, n), 0.0);
    const float2 t = float2(dot(wo, u), dot(wo, v));
    const float3 m = float3(1.0 - t.x * t.x, -t.x * t.y, 1.0 - t.y * t.y);
    const float3 a = m * (1.0 / eyeDistance + 1.0 / h) + 2.0 * cosine * form;
    const float determinant = a.x * a.z - a.y * a.y; // near 0 at a focus: a step off the surface, which no tap passes
    const float along = dot(wo, eyeStep);
    const float2 b = (float2(dot(eyeStep, u), dot(eyeStep, v)) - t * along) / eyeDistance;
    const float2 d = float2(a.z * b.x - a.y * b.y, a.x * b.y - a.y * b.x) / determinant;
    step = d.x * u + d.y * v;
    turned = normalize(n + (form.x * d.x + form.y * d.y) * u + (form.y * d.x + form.z * d.y) * v);
    return true;
}

// The specular history at a coordinate of last frame's image (virtual motion's), bilinear over the four pixels around
// it, each tested with the shared validity function against this pixel's surface and, with virtualConfidence, weighed
// by its confidence; `weight` the surviving share (times the confidence), `confidence` the mean confidence of the taps
// that passed.
struct SpecularHistory {
    float4 slow;
    float3 fast;
    float hit; // the accumulated hit distance
    float weight;
    float confidence;
    // The share of the kept taps' weight that also passed the normal test (1 unless normalClip; decision 0166).
    float normalShare;
};

// With `normalClip` (decision 0166) a tap counts by its roughness test alone, and normalShare says how much of the kept
// weight passed the normal test too.
SpecularHistory readSpecularAt(RestirParams* params, float2 point, PreviousSurface surface, PreviousFrame frame,
                               float3 normal, float alpha, bool normalClip, inout PreviousTriangleCache triangle) {
    SpecularHistory history;
    history.slow = float4(0.0);
    history.fast = float3(0.0);
    history.hit = 0.0;
    history.weight = 0.0;
    history.confidence = 0.0;
    history.normalShare = 1.0;
    float normalPassed = 0.0;
    float passed = 0.0;
    if (!all(isfinite(point))) {
        return history;
    }
    const float2 corner = floor(point - 0.5);
    const float2 fraction = (point - 0.5) - corner;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const float w = (i == 0 ? 1.0 - fraction.x : fraction.x) * (j == 0 ? 1.0 - fraction.y : fraction.y);
            const int2 tap = int2(corner) + int2(i, j);
            if (!(w > 0.0) || any(tap < 0) || any(tap >= int2(params.size)) ||
                !reprojectionValid(surface, float2(tap) + 0.5, frame, params.geometries, params.instances, triangle)) {
                continue;
            }
            passed += w;
            float c = w;
            if (params.denoise.virtualConfidence != 0) {
                const float2 tests = virtualTapTests(params, uint2(tap), normal, alpha);
                c = normalClip ? w * tests.y : w * tests.x * tests.y;
                normalPassed += w * tests.x * tests.y;
            } else {
                normalPassed += w;
            }
            if (!(c > 0.0)) {
                continue;
            }
            history.slow += c * gStorageImages[params.denoise.previousHistorySpecular][tap];
            const float4 fast = gStorageImages[params.denoise.previousFastSpecular][tap];
            history.fast += c * fast.rgb;
            history.hit += c * fast.a;
            history.weight += c;
        }
    }
    history.confidence = passed > 0.0 ? history.weight / passed : 0.0;
    history.normalShare = history.weight > 0.0 ? saturate(normalPassed / history.weight) : 1.0;
    if (history.weight > 0.0) {
        history.slow /= history.weight;
        history.fast /= history.weight;
        history.hit /= history.weight;
        // Shortened by the surviving share; with the confidence caps, by the valid share alone, since main caps the
        // frames by the confidence (decision 0165).
        const float surviving = params.denoise.specularConfidenceCaps != 0 ? passed : history.weight;
        history.slow.w = floor(history.slow.w * surviving + 0.5);
    }
    return history;
}

// The mean luminance of a signal's input at the 8 pixels `stride` away from `pixel` (it left out): the adaptive firefly
// clamp's spatial reference. The stride is 2, or 4 at half-resolution indirect light (GpuDenoise::fireflyRingStride),
// where passes.RestirCommon's filledIndirect spreads each traced sample over the 3 x 3 pixels around it: at 2, a pixel
// beside a firefly has a neighbor holding the same firefly, so only the traced pixel was cut and its 8 neighbors
// passed, a 3 x 3 patch the history held as a blob. At 4 no neighbor shares a sample with the pixel.
// Source: NVIDIA NRD's RELAX and REBLUR anti-firefly (structure only, decision 0030: a pixel's luminance bounded by
// its neighborhood's before its history sees it).
float ringMean(RestirParams* params, uint signal, uint2 pixel, int2 origin) {
    const int stride = min(int(params.denoise.fireflyRingStride), kLuminanceTileRadius);
    float sum = 0.0;
    float count = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const int2 p = int2(pixel) + stride * int2(i, j);
            if ((i != 0 || j != 0) && all(p >= 0) && all(p < int2(params.size))) {
                sum += inputLuminance(signal, p, origin);
                count += 1.0;
            }
        }
    }
    return sum / max(count, 1.0);
}

// `light` raised by `amount` of luminance in its own hue, or in `fallback`'s where it is black; the amount it could
// take in `paid` (0 where both are black: the debt waits).
float3 repayLight(float3 light, float amount, float3 fallback, out float paid) {
    const float own = signalLevel(light);
    const float other = signalLevel(fallback);
    paid = own > 0.0 || other > 0.0 ? amount : 0.0;
    return own > 0.0 ? light * (1.0 + amount / own) : other > 0.0 ? light + fallback * (amount / other) : light;
}

// The ring's brightest pixel: the clamp's neighbor reference through curved mirrors (VCPT_DENOISE_CURVED_RING_MAX),
// where the reflection is minified and the ring's mean is mostly other, darker surfaces. The center is left out as in
// ringMean, so a spike still can't raise its own limit.
float ringMax(RestirParams* params, uint signal, uint2 pixel, int2 origin) {
    const int stride = min(int(params.denoise.fireflyRingStride), kLuminanceTileRadius);
    float brightest = 0.0;
    for (int j = -1; j <= 1; ++j) {
        for (int i = -1; i <= 1; ++i) {
            const int2 p = int2(pixel) + stride * int2(i, j);
            if ((i != 0 || j != 0) && all(p >= 0) && all(p < int2(params.size))) {
                brightest = max(brightest, inputLuminance(signal, p, origin));
            }
        }
    }
    return brightest;
}

// A signal scaled down, hue kept, to at most `scale` times the larger of its two references' luminance.
float3 clampAdaptive(float3 light, float historyLuminance, float ringLuminance, float scale) {
    const float limit = scale * max(historyLuminance, ringLuminance);
    const float l = signalLevel(light);
    return l > limit && l > 0.0 ? light * (limit / l) : light;
}

struct Accumulated {
    float4 slow;
    float3 fast;
};

// Anti-lag: the slow history clamped to the fast history's mean ± `sigmas` standard errors of it, and shortened by the
// share of the slow history's distance from the fast one that the clamp removed.
void antiLag(inout Accumulated result, float variance, float sigmas, uint fastCap) {
    if (!(sigmas > 0.0) || result.slow.w < 2.0) {
        return;
    }
    const float slowLuminance = signalLevel(result.slow.rgb);
    const float fastLuminance = signalLevel(result.fast);
    const float fastFrames = min(result.slow.w, float(max(fastCap, 1u)));
    const float box = sigmas * sqrt(variance / fastFrames) + 1e-6;
    const float gap = slowLuminance - fastLuminance;
    if (abs(gap) <= box) {
        return;
    }
    const float clamped = fastLuminance + sign(gap) * box;
    if (slowLuminance > 0.0) {
        result.slow.rgb *= clamped / slowLuminance;
    }
    const float closed = (abs(gap) - box) / abs(gap); // in (0, 1]
    result.slow.w = max(floor(result.slow.w * (1.0 - closed) + 0.5), 1.0);
}

// How far into the motion cap this pixel is, 0 to 1: its parallax, the angle between its point's view directions from
// last frame's camera and this frame's (the camera's translation alone; a turn in place, or an object moving past a
// still camera, has none), in pixels, over motionParallax. The cross product's length, since a float cosine can't
// resolve a pixel's angle. Source: NVIDIA NRD 4.x, REBLUR_TemporalAccumulation.cs.hlsl's parallax in pixels (read for
// structure only, decision 0030); shortening the history by it is a measured heuristic (2026-10-23).
float motionShare(RestirParams* params, float3 position, Replacement view) {
    if (!(params.denoise.motionParallax > 0.0) || !(params.denoise.pixelAngle > 0.0)) {
        return 1.0;
    }
    // Through mirrors, from the pixel's eye this frame and last (core.Replacement).
    const float3 now = safeNormalize(position - view.eye, float3(0.0, 0.0, 1.0));
    const float3 before = safeNormalize(position - previousEye(params, view), now);
    const float parallax = length(cross(now, before)) / params.denoise.pixelAngle;
    return saturate(parallax / params.denoise.motionParallax);
}

// A cap shortened toward `motionHistory` by `share` of the way (never lengthened).
uint motionCap(uint cap, uint motionHistory, float share) {
    return min(cap, uint(lerp(float(cap), float(motionHistory), share) + 0.5));
}

// How far the surface read's specular history can be trusted (decision 0165): a reflection moves with its surface only
// while the view turns by less than the lobe's spread. The angle the view direction to the point turned since last
// frame against a0, GGX's half angle holding 75% of its microfacet normals (tan = α √3), made stricter at grazing
// views and by 1 / (1 + frames) for a long history, and relaxed where the reflected point is near the surface (the hit
// distance over the view's height at that distance: there the reflection's own parallax is small); then
// (1 − angle / a0)⁴. The lobe's spread already relaxes it for rough surfaces: raised toward 1 over the roughness ramp
// as well, glossy metal kept a share of its frames however far the view turned, and its reflections trailed (decision 0247).
// Source: NVIDIA NRD 4.x, REBLUR_TemporalAccumulation.cs.hlsl's surfaceHistoryConfidence (structure only, decision
// 0030); the half angle: Walter, Marschner, Li and Torrance, EGSR 2007.
float surfaceReadConfidence(RestirParams* params, RestirSurface surface, Replacement view, float frames,
                            float hitDistance) {
    const float3 now = safeNormalize(surface.position - view.eye, float3(0.0, 0.0, 1.0));
    const float3 before = safeNormalize(surface.position - previousEye(params, view), now);
    const float angle = length(cross(now, before)); // a float cosine can't resolve a pixel's angle
    const float alpha = max(surface.bsdf.narrowAlpha(), 1e-4);
    const float cosine = saturate(dot(surface.frame.normal, -now));
    const float viewHeight = length(surface.position - view.eye) * params.denoise.pixelAngle * float(params.size.y);
    const float near = saturate(hitDistance / max(viewHeight, 1e-6));
    const float tangent = alpha * sqrt(3.0) * lerp(cosine, 1.0, sqrt(alpha)) / (1.0 + frames) / (near + 1e-4);
    const float limit = max(atan(tangent), 1e-3);
    const float confidence = pow(saturate(1.0 - angle / limit), 4.0);
    return confidence;
}

Accumulated accumulate(float3 input, float4 slow, float3 fast, float length, uint cap, uint fastCap) {
    const float n = min(length, float(max(cap, 1u)) - 1.0);
    const float alpha = 1.0 / (n + 1.0);
    const float fastAlpha = 1.0 / (min(length, float(max(fastCap, 1u)) - 1.0) + 1.0);
    Accumulated result;
    result.slow = float4(lerp(slow.rgb, input, alpha), n + 1.0);
    result.fast = min(lerp(fast, input, fastAlpha), float3(kHalfMax));
    return result;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uint3 groupId: SV_GroupID, uint threadIndex: SV_GroupIndex,
          uniform RestirParams* params) {
    const uint2 pixel = threadId.xy;
    const int2 origin = int2(groupId.xy) * 8;
    loadLuminanceTile(params, origin, threadIndex); // before any thread returns: spatialVariance reads it
    if (any(pixel >= params.size)) {
        return;
    }
    const uint index = pixel.y * params.size.x + pixel.x;
    float3 diffuse = gStorageImages[params.denoise.inputDiffuse][pixel].rgb;
    float4 specular = gStorageImages[params.denoise.inputSpecular][pixel];
    const bool normalDetail = params.denoise.normalDetail != 0;
    float3 direction = normalDetail ? gStorageImages[params.denoise.inputDirection][pixel].rgb : float3(0.0);
    const PrimaryHit hit = decodePrimaryHit(params.hits[index]);
    const Replacement view = pixelView(params, index);
    const RestirSurface surface = loadSurface(params, index, hit, view);
    params.denoise.filterGuide[index] = packFilterGuide(surface, cameraPositionOf(params.viewToWorld), view.replaced);
    if (!surface.reflects) {
        gStorageImages[params.denoise.historyDiffuse][pixel] = float4(diffuse, 0.0);
        gStorageImages[params.denoise.historySpecular][pixel] = float4(specular.rgb, 0.0);
        gStorageImages[params.denoise.fastDiffuse][pixel] = float4(diffuse, 1.0);
        gStorageImages[params.denoise.fastSpecular][pixel] = float4(specular.rgb, 0.0);
        if (normalDetail) {
            gStorageImages[params.denoise.historyDirection][pixel] = float4(direction, 0.0);
        }
        if (params.denoise.clampRepayFrames > 0.0) {
            gStorageImages[params.denoise.clampDebt][pixel] = float4(0.0);
        }
        if (params.view == kRealtimeViewLit && params.denoise.filterIterations == 0) {
            gStorageImages[params.output][pixel] = float4(view.throughput * surface.emission, 1.0);
        }
        if (params.denoise.filterIterations != 0) {
            gStorageImages[params.denoise.filterDiffuse0][pixel] = float4(0.0, 0.0, 0.0, kFilterPrepareMarker);
        }
        return;
    }
    // One triangle cache for both reads (core.Reprojection): the virtual read's taps share the surface's instance and
    // geometry, and near the surface read's taps they mostly land on the triangle it fetched last (-0.1 ms, exact).
    PreviousTriangleCache triangle = emptyTriangleCache();
    History history = readHistory(params, pixel, hit, triangle);
    // Virtual motion for specular (see the header): blended with the surface read by roughness. Not at glass (M10 step
    // 2, stage 3 part 2): most of its light is transmitted, and a refracted image has no plane mirror's virtual image.
    const float virtualShare =
        params.denoise.virtualMotion != 0 && !surface.glass ? 1.0 - roughnessRamp(surface.bsdf.narrowAlpha()) : 0.0;
    // How much of the specular history the virtual read vouched for: where it fails, or can't be trusted, the surface
    // read's history doesn't stand in for the virtual share, since a reflection doesn't move with its surface. A
    // near-mirror then restarts its specular history instead of keeping the surface's, which trailed the reflected
    // lights behind a moving camera (2026-11-09, the Backrooms' metal cube).
    float specularTrust = 1.0 - virtualShare;
    // With the confidence caps (decision 0165): the surface read's frames and their cap, and the length the reads
    // settle on (negative: the surface read's alone).
    const bool confidenceCaps = params.denoise.specularConfidenceCaps != 0;
    // Decision 0166's clip of the history whose virtual taps failed only the normal test: its share of the history.
    // Not on still frames, where anti-lag rests too: there the virtual read is the pixel's own, a tap fails only by the
    // jitter, and clipping a converging history to one frame's box every frame would bias it.
    const bool normalClip =
        confidenceCaps && params.denoise.specularHistoryClip != 0 && params.denoise.still == 0;
    float clipShare = 0.0;
    const float specularMax =
        float(params.denoise.still != 0 ? VCPT_STILL_HISTORY : params.denoise.specularHistoryMax);
    const float surfaceFrames = history.valid ? history.slowSpecular.w : 0.0;
    const float surfaceCap =
        confidenceCaps ? specularMax * surfaceReadConfidence(params, surface, view, surfaceFrames,
                                                             history.valid ? history.specularHit : specular.w)
                       : 0.0;
    float cappedLength = -1.0;
    if (virtualShare > 0.0 && specular.w > 0.0 && params.denoise.accumulate != 0 && params.denoise.historyValid != 0) {
        // From the pixel's eye, and projected through its mirrors' unfolding (core.Replacement; the identity without).
        const float3 camera = cameraPositionOf(params.viewToWorld);
        const float3 toSurface = surface.position - view.eye;
        const float surfaceDistance = length(toSurface);
        float3 virtualPoint = view.eye + toSurface * ((surfaceDistance + specular.w) / max(surfaceDistance, 1e-6));
        float3 virtualNormal = surface.frame.normal;
        float3 curvedStep;
        float3 turned;
        if (params.denoise.virtualMotion == 2u &&
            curvedVirtualStep(params, hit, surface, toSurface, surfaceDistance, previousEye(params, view) - view.eye,
                              specular.w, curvedStep, turned)) {
            virtualPoint = surface.position + curvedStep;
            virtualNormal = turned;
        }
        const GpuInstance instance = params.instances[hit.instance];
        const PreviousSurface previous =
            previousSurface(instance, params.geometries[instance.firstGeometry + hit.localGeometry], hit);
        PreviousFrame frame;
        frame.hits = params.previousHits;
        frame.instanceRemap = params.instanceRemap;
        frame.instanceRemapCount = params.instanceRemapCount;
        frame.viewToWorld = params.previousViewToWorld;
        frame.tanHalfFovY = params.previousTanHalfFovY;
        frame.size = params.size;
        frame.valid = params.previousValid != 0;
        // Differential, as the surface's motion vector (decision 0061): the surface's motion plus the parallax between
        // the virtual point and the surface point under last frame's camera. A still camera sees both on one ray, so
        // the virtual read lands exactly where the surface's does; projecting the virtual point alone would land on the
        // jittered sample position and blur the history a little every frame.
        const float2 parallax =
            cameraPixel(params.previousViewToWorld, params.previousTanHalfFovY, params.size,
                        toCameraSpace(view, camera, virtualPoint)) -
            cameraPixel(params.previousViewToWorld, params.previousTanHalfFovY, params.size,
                        toCameraSpace(view, camera, surface.position));
        const float2 virtualPixel = float2(pixel) + 0.5 + gStorageImages[params.motion][pixel].xy + parallax;
        const SpecularHistory virtualHistory =
            readSpecularAt(params, virtualPixel, previous, frame, virtualNormal, surface.bsdf.meanAlpha(), normalClip,
                           triangle);
        if (virtualHistory.weight > 0.0) {
            specularTrust += virtualShare * virtualHistory.confidence;
            // A virtual read the pixel can't trust hands its share to the surface read (decision 0092). With the
            // confidence caps, each read's frames are capped by its confidence and the history follows the read
            // holding more of them, wholly where the virtual one holds at least as many, toward the surface one as it
            // holds fewer (decision 0165; NRD REBLUR's virtualHistoryAmount, structure only, decision 0030).
            float share = history.valid ? virtualShare * virtualHistory.confidence : 1.0;
            if (confidenceCaps) {
                const float surfaceKept = history.valid ? min(surfaceFrames, surfaceCap) : 0.0;
                const float virtualKept = min(virtualHistory.slow.w, specularMax * virtualHistory.confidence);
                share = history.valid ? saturate(1.0 + (virtualKept - surfaceKept) /
                                                           (1.0 + 0.5 * max(virtualKept, surfaceKept)))
                                      : 1.0;
                cappedLength = floor(lerp(surfaceKept, virtualKept, share) + 0.5);
                clipShare = normalClip ? share * (1.0 - virtualHistory.normalShare) : 0.0;
            }
            history.slowSpecular = lerp(history.valid ? history.slowSpecular : virtualHistory.slow, virtualHistory.slow,
                                        share);
            history.slowSpecular.w = floor(history.slowSpecular.w + 0.5);
            history.fastSpecular = lerp(history.valid ? history.fastSpecular : virtualHistory.fast, virtualHistory.fast,
                                        share);
            history.specularHit = lerp(history.valid ? history.specularHit : virtualHistory.hit, virtualHistory.hit, share);
            if (!history.valid) {
                history.slowDiffuse = float4(0.0); // diffuse has no history here: it restarts
                history.fastDiffuse = float3(0.0);
                history.direction = float3(0.0);
                history.valid = true;
            }
        }
    }
    if (params.denoise.adaptiveFireflyScale > 0.0) {
        float scale = params.denoise.adaptiveFireflyScale;
        const bool throughCurved = (uint(gStorageImages[params.motion][pixel].w + 0.5) & VCPT_MOTION_CURVED) != 0;
        // Through curved mirrors, the ring's brightest pixel (decision 0217).
        const bool curved = (params.denoise.replacedFlags & VCPT_DENOISE_CURVED_RING_MAX) != 0 && throughCurved;
        const float unclamped = signalLevel(diffuse);
        const float unclampedSpecular = signalLevel(specular.rgb);
        diffuse = clampAdaptive(diffuse, history.valid ? signalLevel(history.slowDiffuse.rgb) : 0.0,
                                curved ? ringMax(params, 0u, pixel, origin) : ringMean(params, 0u, pixel, origin),
                                scale);
        if (unclamped > 0.0) {
            direction *= signalLevel(diffuse) / unclamped; // scaled with its light
        }
        // Near-mirror specular is left alone with fireflyNearMirrors off: under jitter its reflections of lights are
        // rare and bright by nature (sub-pixel), and a limit relative to the cut history keeps cutting them.
        if (params.denoise.fireflyNearMirrors != 0 || !(surface.bsdf.alpha < kNearMirrorAlpha)) {
            specular.rgb = clampAdaptive(
                specular.rgb, history.valid ? signalLevel(history.slowSpecular.rgb) : 0.0,
                curved ? ringMax(params, 1u, pixel, origin) : ringMean(params, 1u, pixel, origin), scale);
        }
        // With GpuDenoise::clampRepayFrames, the cut light is owed, not dropped (the design notes,
        // stage 2): the debt follows the history and a share of it is repaid into this frame's input, so the clamped
        // mean converges to the unclamped one while a spike's light arrives spread over the following frames. The
        // debt is lost where the history restarts, as the cut light was before.
        // Source: Zirr, Hanika and Dachsbacher 2018, "Re-Weighting Firefly Samples for Improved Finite-Sample Monte
        // Carlo Estimates" (keep the energy of outlier samples, released as the estimate can hold it; here the
        // release is a fixed share a frame of a per-pixel debt rather than their luminance cascades).
        if (params.denoise.clampRepayFrames > 0.0) {
            history.debt += max(float2(unclamped - signalLevel(diffuse),
                                       unclampedSpecular - signalLevel(specular.rgb)),
                                float2(0.0));
            const float2 share = history.debt / params.denoise.clampRepayFrames;
            float2 paid;
            const float before = signalLevel(diffuse);
            diffuse = repayLight(diffuse, share.x, history.slowDiffuse.rgb, paid.x);
            if (before > 0.0) {
                direction *= signalLevel(diffuse) / before; // scaled with its light
            }
            specular.rgb = repayLight(specular.rgb, share.y, history.slowSpecular.rgb, paid.y);
            history.debt -= paid;
        }
    }
    float diffuseLength = history.valid ? history.slowDiffuse.w : 0.0;
    // With the confidence caps the reads settled the length (the surface read's alone where no virtual read was
    // made); otherwise it is shortened by the virtual read's trust every frame (decision 0116).
    float specularLength = 0.0;
    if (history.valid) {
        specularLength = !confidenceCaps     ? floor(history.slowSpecular.w * saturate(specularTrust) + 0.5)
                         : cappedLength >= 0.0 ? cappedLength
                                               : floor(min(surfaceFrames, surfaceCap) + 0.5);
    }
    const uint changes = lightChangesAt(params, surface.position, 0u);
    if ((changes & VCPT_LIGHT_CHANGE_GROUP) != 0u) {
        diffuseLength = min(diffuseLength, float(params.denoise.lightChangeHistory));
        specularLength = min(specularLength, float(params.denoise.lightChangeHistory));
    }
    if ((changes & VCPT_LIGHT_CHANGE_MOVED) != 0u) {
        diffuseLength = min(diffuseLength, float(params.denoise.movingLightHistory));
        specularLength = min(specularLength, float(params.denoise.movingLightHistory));
    }
    if (occluderAt(params, surface.position)) {
        diffuseLength = min(diffuseLength, float(params.denoise.occluderHistory));
        specularLength = min(specularLength, float(params.denoise.occluderHistory));
    }
    // History confidence (the design notes, stage 2): each history keeps its confidence's share of
    // its frames, so where ReSTIR DI's light changed it restarts, whatever changed it, record or not.
    // Source: NVIDIA NRD's README (history confidence from temporal gradients scales the accumulated frames; 1 keeps,
    // 0 restarts) and RTXDI's Doc/Confidence.md.
    if (params.historyConfidence != 0) {
        const float2 confidence = saturate(unpackTwoHalves(params.confidence[index]));
        diffuseLength = floor(diffuseLength * confidence.x + 0.5);
        specularLength = floor(specularLength * confidence.y + 0.5);
    }
    // Each signal's per-frame variance, from this frame's neighborhood.
    float2 frameMean;
    const float2 frameVariance = spatialVariance(params, pixel, origin, frameMean);
    // A virtual tap whose normal turned outside the lobe (a normal map's bumps) reflects something else, but how far
    // that light differs depends on what is reflected: a calm room barely, a bright strip a lot, which no geometric test
    // can tell. So with the clip its history is kept, and its share of the history is clipped to this frame's
    // neighborhood box, the ring's mean ± one standard deviation: a stale reflection outside it is cut, a calm one
    // passes (decision 0166).
    // Sources: Salvi, "An Excursion in Temporal Supersampling", GDC 2016 (variance clipping, the box's mean ± γσ with
    // γ 1); NVIDIA NRD's REBLUR (structure only, decision 0030: temporal stabilization clamps the history to the
    // current frame's spatial moments).
    if (clipShare > 0.0) {
        const float luminance = signalLevel(history.slowSpecular.rgb);
        const float deviation = sqrt(frameVariance.y);
        const float clipped = clamp(luminance, frameMean.y - deviation, frameMean.y + deviation);
        if (luminance > 0.0) {
            const float scale = lerp(1.0, clipped / luminance, clipShare);
            history.slowSpecular.rgb *= scale;
            history.fastSpecular *= scale;
        }
    }
    const bool still = params.denoise.still != 0;
    uint diffuseCap = still ? VCPT_STILL_HISTORY : params.denoise.diffuseHistory;
    // With the confidence caps, the reads' confidences stand in for the roughness cap (decision 0165).
    uint specularCap = still ? VCPT_STILL_HISTORY
                       : confidenceCaps ? params.denoise.specularHistoryMax
                                        : specularHistoryCap(params, surface.bsdf.narrowAlpha());
    if (!still && params.denoise.motionHistory != 0) {
        const float motion = motionShare(params, surface.position, view);
        diffuseCap = motionCap(diffuseCap, params.denoise.motionHistory, motion);
        specularCap = motionCap(specularCap, params.denoise.motionHistory, motion);
    }
    Accumulated d = accumulate(diffuse, history.slowDiffuse, history.fastDiffuse, diffuseLength, diffuseCap,
                               params.denoise.fastHistory);
    // The vector blends at the slow diffuse history's share (accumulate's alpha, 1 over the length it reached).
    float3 historyDirection = lerp(history.direction, direction, 1.0 / d.slow.w);
    Accumulated s = accumulate(specular.rgb, history.slowSpecular, history.fastSpecular, specularLength, specularCap,
                               params.denoise.fastHistory);
    if (!still) {
        const float blended = signalLevel(d.slow.rgb);
        antiLag(d, frameVariance.x, params.denoise.antiLagSigmas, params.denoise.fastHistory);
        antiLag(s, frameVariance.y, params.denoise.antiLagSigmas, params.denoise.fastHistory);
        if (blended > 0.0) {
            historyDirection *= signalLevel(d.slow.rgb) / blended; // scaled with its light
        }
    }
    gStorageImages[params.denoise.historyDiffuse][pixel] = d.slow;
    gStorageImages[params.denoise.historySpecular][pixel] = s.slow;
    if (params.denoise.clampRepayFrames > 0.0) {
        gStorageImages[params.denoise.clampDebt][pixel] = float4(min(history.debt, float2(kHalfMax)), 0.0, 0.0);
    }
    gStorageImages[params.denoise.fastDiffuse][pixel] = float4(d.fast, 1.0);
    // The specular hit distance, accumulated at the fast history's rate (decision 0122): one frame's is a single
    // ray's, anywhere in the lobe, and the spatial filter's lobe weight wants the distance the lobe mostly sees. A
    // frame without one (no bounce ray, or it escaped) keeps the history's.
    float specularHit = specularLength > 0.0 ? history.specularHit : 0.0;
    if (specular.w > 0.0) {
        const float fastFrames = min(specularLength, float(max(params.denoise.fastHistory, 1u)) - 1.0);
        specularHit = specularHit > 0.0 ? lerp(specularHit, specular.w, 1.0 / (fastFrames + 1.0)) : specular.w;
    }
    gStorageImages[params.denoise.fastSpecular][pixel] = float4(s.fast, min(specularHit, kHalfMax));
    if (normalDetail) {
        // Within half's range: the history may be RGBA16F (decision 0149).
        gStorageImages[params.denoise.historyDirection][pixel] =
            float4(clamp(historyDirection, -kHalfMax, kHalfMax), 0.0);
    }
    // The spatial filter's step 0 where neither history is short (passes.RestirCommon, decision 0113): the same
    // values it would read back, and the guide's roughness as it unpacks it.
    if (params.denoise.filterIterations != 0) {
        const float2 variance = filterVariance(params, frameVariance, frameMean, d.slow.rgb, s.slow.rgb);
        if (filterPrepareRuns(params.denoise, d.slow.w, s.slow.w)) {
            // Step 0 takes this frame's variance from the marker's color.
            gStorageImages[params.denoise.filterDiffuse0][pixel] =
                float4(min(variance, float2(kHalfMax)), 0.0, kFilterPrepareMarker);
        } else {
            const float alpha = unpackFilterGuide(params.denoise.filterGuide[index]).alpha;
            writeFilterInput(params.denoise, pixel, d.slow.rgb, s.slow.rgb,
                             filterCappedVariance(params.denoise, variance, d.slow.w, s.slow.w, alpha), normalDetail,
                             historyDirection);
        }
    }
    if (params.view == kRealtimeViewLit && params.denoise.filterIterations == 0) {
        const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
        gStorageImages[params.output][pixel] = float4(
            view.throughput * (surface.emission + d.slow.rgb * albedos.diffuse + s.slow.rgb * albedos.specular), 1.0);
    }
}
