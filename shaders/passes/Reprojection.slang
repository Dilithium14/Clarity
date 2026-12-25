// The shared reprojection pass (plan: Real-time frame pipeline, pass 6; invariant 7): once per frame, right after the
// primary hit, each pixel's previous-frame coordinate and whether last frame's pixel there shows the same surface, by
// core.Reprojection's reprojectionValid(). ReSTIR's temporal reuse, the denoiser and the final resolve all read this
// one result, so they can't disagree about what is disoccluded. With RealtimeSettings::footprintQuality the result
// carries core.Reprojection's footprintQuality for its consumers' history lengths.

import core.Bindless;
import core.Replacement;
import core.Reprojection;

#include "shared/ReprojectionConstants.h"
#include "shared/Realtime.h"
#include "shared/Scene.h"

// The search's window around the paraxial guess (the design notes): 5 x 5 pixels.
static const int kCurvedSearchRadius = 2;

// Last frame's pixel that saw the reflected point `surface` holds (its position in last frame's pose), searched over
// last frame's hit records around `guess` (the paraxial virtual image's motion, decision 0131) for the replaced hit
// on the same geometry nearest to it; the point's previous pixel coordinate in `found`, sub-pixel by a parabola
// through the squared distances of the best tap's neighbors along each axis. Accepted only where the point lies
// within the spacing of the best tap's neighbors' points (about a pixel of the reflection): a crease, where the
// reflected points jump between pixels, keeps the paraxial guess.
// Source: Zimmer et al. 2015, "Path-space Motion Estimation and Decomposition for Robust Animation Filtering" (a
// specular path's motion by finding last frame's path to the same reflected point; here a screen-space search).
// Last frame's reflected point at previous pixel `tap`, where its hit record is a replaced hit on `surface`'s
// geometry (rebuilt in last frame's pose); false elsewhere.
bool previousReflectedPoint(ReprojectionParams* params, PreviousSurface surface, GpuInstance instance,
                            GpuGeometry geometry, int2 tap, out float3 point) {
    point = float3(0.0);
    if (any(tap < 0) || any(tap >= int2(params.size))) {
        return false;
    }
    const PrimaryHit before = decodePrimaryHit(params.previousHits[uint(tap.y) * params.size.x + uint(tap.x)]);
    if (!before.hit || !before.replaced || before.localGeometry != surface.localGeometry) {
        return false;
    }
    const uint beforeInstance = params.instanceRemapCount == 0 ? before.instance
                                : before.instance < params.instanceRemapCount ? params.instanceRemap[before.instance]
                                                                               : VCPT_REMOVED_INDEX;
    if (beforeInstance != surface.instance) {
        return false;
    }
    float3 p0;
    float3 p1;
    float3 p2;
    previousTriangle(geometry, instance.previousObjectToWorld, before.primitive, p0, p1, p2);
    point = (1.0 - before.barycentrics.x - before.barycentrics.y) * p0 + before.barycentrics.x * p1 +
            before.barycentrics.y * p2;
    return true;
}

// No reflected point at a tap.
static const float kNoDistance = 3.4e38;

// The squared distance from `surface`'s point to last frame's reflected point at `tap` (in `point`), or kNoDistance.
float previousSquare(ReprojectionParams* params, PreviousSurface surface, GpuInstance instance, GpuGeometry geometry,
                     int2 tap, out float3 point) {
    if (!previousReflectedPoint(params, surface, instance, geometry, tap, point)) {
        return kNoDistance;
    }
    const float3 offset = point - surface.position;
    return dot(offset, offset);
}

// Last frame's pixel that saw the reflected point `surface` holds (its position in last frame's pose), searched over
// last frame's hit records around `guess` (the paraxial virtual image's motion, decision 0131) for the replaced hit
// on the same geometry nearest to it; the point's previous pixel coordinate in `found`, sub-pixel by a parabola
// through the squared distances of the best tap's neighbors along each axis. Accepted only where the point lies
// within the spacing of the best tap's neighbors' points (about a pixel of the reflection): a crease, where the
// reflected points jump between pixels, keeps the paraxial guess.
// Source: Zimmer et al. 2015, "Path-space Motion Estimation and Decomposition for Robust Animation Filtering" (a
// specular path's motion by finding last frame's path to the same reflected point; here a screen-space search).
bool curvedMirrorSearch(ReprojectionParams* params, PreviousSurface surface, float2 guess, out float2 found) {
    found = guess;
    const int2 base = int2(floor(guess));
    const GpuInstance instance = params.instances[surface.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + surface.localGeometry];
    const int width = 2 * kCurvedSearchRadius + 1;
    float best = kNoDistance;
    int2 bestTap = base;
    float3 bestPoint = float3(0.0);
    [loop]
    for (int i = 0; i < width * width; ++i) {
        const int2 tap = base + int2(i % width - kCurvedSearchRadius, i / width - kCurvedSearchRadius);
        float3 point;
        const float square = previousSquare(params, surface, instance, geometry, tap, point);
        if (square < best) {
            best = square;
            bestTap = tap;
            bestPoint = point;
        }
    }
    if (!(best < kNoDistance)) {
        return false;
    }
    // The best tap's four neighbors: their squared distances for the parabola, and the reflection's local pixel
    // spacing (the nearest of their points to the best tap's) for the acceptance.
    float4 sides = float4(kNoDistance); // left, right, up, down
    float spacing = kNoDistance;
    [loop]
    for (int k = 0; k < 4; ++k) {
        const int2 step = k == 0 ? int2(-1, 0) : k == 1 ? int2(1, 0) : k == 2 ? int2(0, -1) : int2(0, 1);
        float3 point;
        const float square = previousSquare(params, surface, instance, geometry, bestTap + step, point);
        sides[k] = square;
        if (square < kNoDistance) {
            const float3 offset = point - bestPoint;
            spacing = min(spacing, dot(offset, offset));
        }
    }
    if (!(spacing < kNoDistance) || !(best <= spacing)) {
        return false;
    }
    float2 subpixel = float2(0.0);
    const float curveX = sides.x - 2.0 * best + sides.y;
    if (sides.x < kNoDistance && sides.y < kNoDistance && curveX > 0.0) {
        subpixel.x = clamp(0.5 * (sides.x - sides.y) / curveX, -0.5, 0.5);
    }
    const float curveY = sides.z - 2.0 * best + sides.w;
    if (sides.z < kNoDistance && sides.w < kNoDistance && curveY > 0.0) {
        subpixel.y = clamp(0.5 * (sides.z - sides.w) / curveY, -0.5, 0.5);
    }
    found = float2(bestTap) + 0.5 + subpixel;
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform ReprojectionParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const PrimaryHit hit = decodePrimaryHit(params.hits[threadId.y * params.size.x + threadId.x]);
    PreviousSurface surface = previousMiss();
    float quality = 1.0;
    if (hit.hit) {
        const GpuInstance instance = params.instances[hit.instance];
        const GpuGeometry geometry = params.geometries[instance.firstGeometry + hit.localGeometry];
        surface = previousSurface(instance, geometry, hit);
        if (params.footprintQuality != 0) {
            // This frame's point and geometric normal: the same barycentrics on the triangle's current corners.
            const uint3 corners = uint3(geometry.indices[hit.primitive * 3], geometry.indices[hit.primitive * 3 + 1],
                                        geometry.indices[hit.primitive * 3 + 2]);
            const float3 p0 = transformPoint(instance.objectToWorld, geometry.positions[corners.x]);
            const float3 p1 = transformPoint(instance.objectToWorld, geometry.positions[corners.y]);
            const float3 p2 = transformPoint(instance.objectToWorld, geometry.positions[corners.z]);
            const float3 position = (1.0 - hit.barycentrics.x - hit.barycentrics.y) * p0 + hit.barycentrics.x * p1 +
                                    hit.barycentrics.y * p2;
            const float3 normal = safeNormalize(cross(p1 - p0, p2 - p0), float3(0.0, 0.0, 1.0));
            // From the pixel's eye this frame and last: through mirrors (primary surface replacement), the camera
            // unfolded back through them, the mirrors still (core.Replacement; as RestirCommon's previousEye).
            const float3x4 before = params.previousViewToWorld;
            const uint pixelIndex = threadId.y * params.size.x + threadId.x;
            const Replacement view =
                loadReplacement(params.replacements, pixelIndex, hit.replaced, params.cameraPosition);
            const float3 previousCamera = float3(before[0][3], before[1][3], before[2][3]);
            quality = footprintQuality(normal, position, view.eye, surface.position,
                                       view.eye + directionFromCamera(view, previousCamera - params.cameraPosition));
        }
    }
    float4 motion = gStorageImages[params.motion][threadId.xy];
    float2 previousPixel = float2(threadId.xy) + 0.5 + motion.xy;
    // Through curved mirrors, the paraxial motion refined by a search of last frame's pixels (the final resolve then
    // keeps the pixel's history as a flat mirror's: no curved correction left to doubt).
    if (params.curvedSearch != 0 && params.previousValid != 0 && hit.hit && hit.replaced &&
        (uint(motion.w + 0.5) & VCPT_MOTION_CURVED) != 0 && !surface.motionReset) {
        float2 found;
        if (curvedMirrorSearch(params, surface, previousPixel, found)) {
            previousPixel = found;
            motion.xy = found - (float2(threadId.xy) + 0.5);
            motion.z = 0.0;
            gStorageImages[params.motion][threadId.xy] = motion;
        }
    }

    PreviousFrame previous;
    previous.hits = params.previousHits;
    previous.instanceRemap = params.instanceRemap;
    previous.instanceRemapCount = params.instanceRemapCount;
    previous.viewToWorld = params.previousViewToWorld;
    previous.tanHalfFovY = params.previousTanHalfFovY;
    previous.size = params.size;
    previous.valid = params.previousValid != 0;

    const bool valid = reprojectionValid(surface, previousPixel, previous, params.geometries, params.instances);
    params.reprojection[threadId.y * params.size.x + threadId.x] = packReprojection(valid, previousPixel, quality);
}
