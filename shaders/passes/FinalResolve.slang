// The final resolve (plan: Real-time frame pipeline, pass 12; the design notes, "Step 8 in
// detail"): temporal antialiasing of the remodulated, denoised radiance, after the spatial filter and before post.
// - History follows the motion vector of the 3 x 3 neighborhood's nearest surface, so an antialiased silhouette moves
//   with its object. It exists where any of the neighborhood's shared reprojection results is valid (invariant 7: no
//   disocclusion test of its own; decision 0086: under the jitter a silhouette pixel fails its own every few frames).
//   Without one the pixel takes this frame alone and its history length restarts. The shared reprojection's footprint
//   quality shortens the history where the surface now spreads over more pixels. A pixel seen through mirrors (primary
//   surface replacement) without one looks up to 3 pixels away, with VCPT_RESOLVE_REPLACED_SEARCH (decision 0132).
// - History (RGBA32F, its length in alpha) is read with Catmull-Rom, 12 taps (the 4 x 4 kernel's corners dropped), and
//   clipped in YCoCg toward the center of the neighborhood's variance box (mean ± γ standard deviations) intersected
//   with its min/max box; for a replaced pixel the 5 x 5 neighborhood's, with VCPT_RESOLVE_REPLACED_BOX.
// - The blend weighs each side by 1 / (1 + luminance × exposure) (exposure-relative, invariant 6; still frames go
//   without, decision 0094: under the growing cap the history would converge to the weighted mean), the current frame's
//   share 1 / (n + 1) over the first frames, down to 1 / cap (on still frames VCPT_STILL_HISTORY, so a still view
//   converges to the mean over the jitter's cycle instead of an exponential average that keeps part of the cycle's
//   swing at every edge), and raised with the surface's motion (decision 0086:
//   resampling a moving history every frame softens texture), except, with VCPT_RESOLVE_EDGE_HISTORY, where the
//   neighborhood holds a geometric edge: there the history is the antialiasing, and a large current share shows the
//   jittered frame's stair steps in motion.
// - With VCPT_RESOLVE_CURVED_CORRECTION, a replaced pixel trusts its history less as the curved mirrors' correction to
//   its motion grows (decision 0133): the paraxial image is approximate, so a translating camera's history slides along
//   Suzanne's reflections, smearing their thin highlights and trailing halos.
// Sources: Karis, "High Quality Temporal Supersampling", SIGGRAPH 2014 Advances in Real-Time Rendering (nearest-
// surface velocity, neighborhood clamping in YCoCg, weights under 1 / (1 + luma)); Salvi, "An Excursion in Temporal
// Supersampling", GDC 2016 (variance clipping, γ = 1, against the min/max box); Pedersen, Playdead's
// TemporalReprojection.shader, MIT (clipping toward the box's center); Jimenez, "Filmic SMAA", SIGGRAPH 2016 (the
// cornerless Catmull-Rom).

import core.Bindless;
import core.Color;
import core.Reprojection;
import core.Scene;

#include "shared/ReprojectionConstants.h"
#include "shared/Resolve.h"

// A neighbor's depth step, relative to the center's distance, that counts as a geometric edge: a surface seen at
// N·V 0.05 steps about 1% a pixel at 1440p's 60-degree field of view, so only far more grazing views pass for edges.
static const float kEdgeDepthStep = 0.05;

// How far a replaced pixel without a valid pixel in its 3 x 3 neighborhood looks for one (VCPT_RESOLVE_REPLACED_SEARCH):
// at Suzanne's creases at 1440p, a radius of 2 kept about two thirds of the history 3 keeps (decision 0132).
static const int kReplacedSearchRadius = 3;

// With VCPT_RESOLVE_CURVED_CORRECTION (decision 0133), in pixels of the curved mirrors' correction to a replaced pixel's
// motion (the motion image's third channel): the current frame's share rises to kCurvedShare at kCurvedSharePixels,
// and from kCurvedCertainPixels on the history is too likely misplaced for the search, the 5 x 5 box or the Karis
// weights. Each loosens what clipping rejects, or weighs toward the darker side, so with a misplaced history they kept
// stale highlights (the halos) and thinned the current ones. Measured on a recorded strafe (2026-11-20), 1440p: shares
// rising to 0.5 at 1, 2 or to 0.7 at 4 pixels read alike; gating at a quarter or half a pixel alike.
static const float kCurvedSharePixels = 2.0;
static const float kCurvedShare = 0.5;
static const float kCurvedCertainPixels = 0.25;

float luminance(float3 rgb) {
    return dot(rgb, float3(0.2126, 0.7152, 0.0722));
}

float3 loadInput(ResolveParams* params, int2 pixel) {
    return gStorageImages[params.input][uint2(clamp(pixel, int2(0), int2(params.size) - 1))].rgb;
}

float3 loadHistory(ResolveParams* params, int2 pixel) {
    return gStorageImages[params.previousHistory][uint2(clamp(pixel, int2(0), int2(params.size) - 1))].rgb;
}

// Catmull-Rom weights for a sample at fraction f past tap 1 of taps 0 to 3.
float4 catmullRomWeights(float f) {
    const float f2 = f * f;
    const float f3 = f2 * f;
    return float4(-0.5 * f3 + f2 - 0.5 * f, 1.5 * f3 - 2.5 * f2 + 1.0, -1.5 * f3 + 2.0 * f2 + 0.5 * f,
                  0.5 * f3 - 0.5 * f2);
}

// Last frame's resolved color at `point` (pixel units, centers at +0.5): Catmull-Rom over the 4 x 4 taps around it
// without the corners, renormalized; bilinear with `catmullRom` off. Negative lobes can overshoot; the clip follows.
float3 sampleHistory(ResolveParams* params, float2 point, bool catmullRom) {
    const float2 texel = point - 0.5;
    const int2 base = int2(floor(texel));
    const float2 f = texel - float2(base);
    if (!catmullRom) {
        return lerp(lerp(loadHistory(params, base), loadHistory(params, base + int2(1, 0)), f.x),
                    lerp(loadHistory(params, base + int2(0, 1)), loadHistory(params, base + int2(1, 1)), f.x), f.y);
    }
    const float4 wx = catmullRomWeights(f.x);
    const float4 wy = catmullRomWeights(f.y);
    float3 sum = float3(0.0);
    float weights = 0.0;
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            if ((i == 0 || i == 3) && (j == 0 || j == 3)) {
                continue;
            }
            const float w = wx[i] * wy[j];
            sum += w * loadHistory(params, base + int2(i - 1, j - 1));
            weights += w;
        }
    }
    return max(sum / weights, float3(0.0));
}

// `history` clipped toward the box's center onto its surface, if outside.
// Source: Playdead's TemporalReprojection.shader, clip_aabb (USE_OPTIMIZATIONS).
float3 clipToBox(float3 boxMin, float3 boxMax, float3 history) {
    const float3 center = 0.5 * (boxMax + boxMin);
    const float3 extent = 0.5 * (boxMax - boxMin) + 1e-7;
    const float3 offset = history - center;
    const float3 units = abs(offset / extent);
    const float largest = max(units.x, max(units.y, units.z));
    return largest > 1.0 ? center + offset / largest : history;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform ResolveParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const int2 pixel = int2(threadId.xy);
    const float3 current = loadInput(params, pixel);

    // The neighborhood's moments and box in YCoCg, and its nearest surface.
    float3 sum = float3(0.0);
    float3 squares = float3(0.0);
    float3 boxMin = float3(1e30);
    float3 boxMax = float3(-1e30);
    float nearest = 1e30;
    int2 nearestPixel = pixel;
    // Whether the neighborhood holds a geometric edge: a tap on another instance or geometry, a miss beside a hit, or a
    // depth step past kEdgeDepthStep of the center's distance.
    const PrimaryHit center = decodePrimaryHit(params.hits[pixel.y * params.size.x + pixel.x]);
    bool edge = false;
    bool anyValid = false;
    float validQuality = 0.0; // the best footprint quality among the neighborhood's valid pixels
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            const int2 tap = clamp(pixel + int2(x, y), int2(0), int2(params.size) - 1);
            const float3 c = rgbToYCoCg(loadInput(params, tap));
            sum += c;
            squares += c * c;
            boxMin = min(boxMin, c);
            boxMax = max(boxMax, c);
            const PrimaryHit hit = decodePrimaryHit(params.hits[tap.y * params.size.x + tap.x]);
            const float distance = hit.hit ? hit.distance : 1e29;
            edge = edge || hit.hit != center.hit ||
                   (hit.hit && (hit.instance != center.instance || hit.localGeometry != center.localGeometry ||
                                abs(hit.distance - center.distance) > kEdgeDepthStep * center.distance));
            if (distance < nearest) {
                nearest = distance;
                nearestPixel = tap;
            }
            const Reprojection tapReprojection = unpackReprojection(params.reprojection[tap.y * params.size.x + tap.x]);
            if (tapReprojection.valid) {
                anyValid = true;
                validQuality = max(validQuality, tapReprojection.quality);
            }
        }
    }
    if ((params.flags & VCPT_RESOLVE_CLOSEST_DEPTH) == 0) {
        nearestPixel = pixel;
    }
    // With VCPT_RESOLVE_REPLACED_BOX, a replaced pixel's box takes the 5 x 5 neighborhood's colors: through a curved
    // mirror the reflection is minified, so a pixel holds a whole patch of it, and the jitter picks another point of
    // that patch every frame. In a frame where none of the 3 x 3's nine points catches a highlight that the patch holds,
    // the box clipped the highlight's share out of the history, and back in the next: the flicker on Suzanne's creases
    // in motion (decision 0132). Only through curved mirrors (the motion image's fourth channel): a flat mirror's
    // reflection isn't minified, and there the wider box kept a reflected object's color in the history of the surface
    // it revealed (mirror_room's pan, decision 0137).
    // Whether this pixel's motion is close to exact: not replaced through curved mirrors, or their correction small.
    const float4 centerMotion = gStorageImages[params.motion][uint2(pixel)];
    const uint motionFlags = uint(centerMotion.w + 0.5);
    const bool curvedMirror = center.replaced && (motionFlags & VCPT_MOTION_CURVED) != 0;
    // The reactive mask (decision 0191): the camera's ray met a surface of stochastic opacity, so the pixel sees one
    // layer or the other from frame to frame and its history is their mean. The Karis weights would pull that mean
    // toward the darker layer: a sheer curtain read 3.8 display levels dark on stopping after a strafe, 0.65 without.
    const bool reactive = (params.flags & VCPT_RESOLVE_REACTIVE) != 0 && (motionFlags & VCPT_MOTION_REACTIVE) != 0;
    // With VCPT_RESOLVE_REACTIVE_OWN_MOTION, such a pixel follows its own layer's motion: the 3 x 3 holds the curtain
    // almost always, and its motion misplaced the history of the room seen through it.
    if (reactive && (params.flags & VCPT_RESOLVE_REACTIVE_OWN_MOTION) != 0) {
        nearestPixel = pixel;
    }
    const bool curvedDoubt = (params.flags & VCPT_RESOLVE_CURVED_CORRECTION) != 0;
    const bool certain = !curvedDoubt || centerMotion.z < kCurvedCertainPixels;
    float taps = 9.0;
    if (curvedMirror && certain && (params.flags & VCPT_RESOLVE_REPLACED_BOX) != 0) {
        for (int y = -2; y <= 2; ++y) {
            for (int x = -2; x <= 2; ++x) {
                if (abs(x) < 2 && abs(y) < 2) {
                    continue; // the 3 x 3, counted above
                }
                const int2 tap = clamp(pixel + int2(x, y), int2(0), int2(params.size) - 1);
                const float3 c = rgbToYCoCg(loadInput(params, tap));
                sum += c;
                squares += c * c;
                boxMin = min(boxMin, c);
                boxMax = max(boxMax, c);
            }
        }
        taps = 25.0;
    }

    // History where the chosen surface was last frame, if the shared reprojection found it there; its length is the
    // one stored at the pixel that point falls in, so the color and its length come from the same place.
    const uint nearestIndex = uint(nearestPixel.y) * params.size.x + uint(nearestPixel.x);
    // With VCPT_RESOLVE_NEIGHBORHOOD_VALIDITY, any valid pixel in the 3 x 3 neighborhood keeps the history: under the
    // jitter a silhouette's pixels flip between the two surfaces from frame to frame, and the shared reprojection
    // rightly rejects each flip, but the resolve's history there is a blend of both surfaces, which clipping keeps
    // within the neighborhood's colors. A reveal fails across the whole neighborhood.
    // With VCPT_RESOLVE_STILL_HISTORY, on a still frame (the camera and the scene unchanged, SceneFrame::still) every
    // pixel keeps its history where it is: nothing moved, so it can't be stale. Through a curved near-mirror's crease,
    // where the normal turns within a pixel, the jittered ray reflects to another surface every frame and the shared
    // reprojection rightly finds a different surface each time, across the whole neighborhood: the history restarted
    // every frame and the jitter's swing over the reflected highlights showed as flicker that never settled.
    const bool keepStill = (params.flags & VCPT_RESOLVE_STILL_HISTORY) != 0;
    const Reprojection reprojection = unpackReprojection(params.reprojection[nearestIndex]);
    const bool found =
        keepStill || reprojection.valid || ((params.flags & VCPT_RESOLVE_NEIGHBORHOOD_VALIDITY) != 0 && anyValid);
    // With VCPT_RESOLVE_REPLACED_SEARCH, a replaced pixel that still has none takes the history of the nearest valid
    // pixel within kReplacedSearchRadius, at that pixel's motion: through a curved mirror's crease the jittered ray
    // reflects to another surface every frame in motion too, so every pixel of a crease's band, a few pixels wide,
    // fails the shared reprojection and the history restarted every frame. The pixels just past the band show the same
    // mirror, moving with it. This reads the shared reprojection's results as the 3 x 3's validity does (invariant 7).
    // Only through curved mirrors: through flat ones the shared reprojection is exact, so a neighborhood without a valid
    // pixel is a reveal, and the nearest valid pixel's history is the object that hid it (decision 0137).
    int2 motionPixel = nearestPixel;
    bool searched = false;
    float searchedQuality = 0.0;
    if (!found && curvedMirror && certain && (params.flags & VCPT_RESOLVE_REPLACED_SEARCH) != 0) {
        int nearestSquare = 0x7FFFFFFF;
        for (int y = -kReplacedSearchRadius; y <= kReplacedSearchRadius; ++y) {
            for (int x = -kReplacedSearchRadius; x <= kReplacedSearchRadius; ++x) {
                const int square = x * x + y * y;
                if (square >= nearestSquare) {
                    continue;
                }
                const int2 tap = clamp(pixel + int2(x, y), int2(0), int2(params.size) - 1);
                const Reprojection tapReprojection =
                    unpackReprojection(params.reprojection[tap.y * params.size.x + tap.x]);
                if (tapReprojection.valid) {
                    nearestSquare = square;
                    motionPixel = tap;
                    searchedQuality = tapReprojection.quality;
                    searched = true;
                }
            }
        }
    }
    const float3 motionAndCorrection = gStorageImages[params.motion][uint2(motionPixel)].xyz;
    const float2 motion = keepStill ? float2(0.0) : motionAndCorrection.xy;
    const float2 point = float2(pixel) + 0.5 + motion;
    float previousLength = 0.0;
    if (params.historyValid != 0 && (found || searched) && all(point >= 0.0) && all(point < float2(params.size))) {
        // At most the cap less one, so the blend below takes at least 1 / cap: a still view's history grows past the
        // moving cap (the host's VCPT_STILL_HISTORY), and the first moving frame returns it to its cap.
        previousLength = min(gStorageImages[params.previousHistory][uint2(point)].a, float(params.historyCap) - 1.0);
        // Where the surface now spreads over more pixels than last frame, the shared reprojection's footprint quality
        // shortens the history (the chosen pixel's, or with it invalid the neighborhood's best, or the searched one's).
        const float quality = keepStill            ? 1.0
                              : reprojection.valid ? reprojection.quality
                              : found              ? validQuality
                                                   : searchedQuality;
        previousLength = historyLengthWithQuality(previousLength, quality);
    }
    float3 resolved = current;
    float historyLength = 0.0;
    if (previousLength > 0.0) {
        float3 history = sampleHistory(params, point, (params.flags & VCPT_RESOLVE_CATMULL_ROM) != 0);
        if ((params.flags & VCPT_RESOLVE_CLIP) != 0) {
            const float3 mean = sum / taps;
            const float3 deviation = sqrt(max(squares / taps - mean * mean, float3(0.0)));
            const float3 lo = max(boxMin, mean - params.clipGamma * deviation);
            const float3 hi = min(boxMax, mean + params.clipGamma * deviation);
            history = yCoCgToRgb(clipToBox(lo, hi, rgbToYCoCg(history)));
            history = max(history, float3(0.0));
        }
        float share = 1.0 / (previousLength + 1.0);
        if (params.motionPixels > 0.0 && !(edge && (params.flags & VCPT_RESOLVE_EDGE_HISTORY) != 0)) {
            share = max(share, params.motionShare * saturate(length(motion) / params.motionPixels));
        }
        if (center.replaced && curvedDoubt) {
            share = max(share, kCurvedShare * saturate(motionAndCorrection.z / kCurvedSharePixels));
        }
        float currentWeight = share;
        float historyWeight = 1.0 - share;
        if ((params.flags & VCPT_RESOLVE_KARIS) != 0 && (!center.replaced || certain) && !reactive) {
            currentWeight /= 1.0 + luminance(current) * params.exposure;
            historyWeight /= 1.0 + luminance(history) * params.exposure;
        }
        resolved = (currentWeight * current + historyWeight * history) / (currentWeight + historyWeight);
        historyLength = previousLength;
    }
    historyLength += 1.0;
    gStorageImages[params.history][threadId.xy] = float4(resolved, historyLength);
}
