// Motion vectors and the shared reprojection validity function (invariant 7; plan: Sampling, motion vectors, and
// numerical robustness › Motion vectors, and Real-time frame pipeline, pass 6). Every temporal consumer decides whether
// a previous-frame coordinate shows the same surface with reprojectionValid() and nothing else; a consumer that
// reprojects to a coordinate of its own (specular virtual motion) calls it again at that coordinate.

import core.Camera;
import core.Scene;

#include "shared/ReprojectionConstants.h"
#include "shared/Scene.h"

// The largest distance between last frame's hit and this surface's plane, relative to the view distance. A starting
// value, to be tuned with the M6 consumers.
// Source: NVIDIA Real-time Denoisers (NRD), CommonSettings::disocclusionThreshold, default 0.01: a plane distance
// test relative to view depth.
static const float kPlaneDistanceTolerance = 0.01;

// The smallest cosine between this surface's geometric normal and last frame's hit's, both in last frame's pose. Loose
// on purpose: neighboring triangles of a low-polygon mesh differ by tens of degrees, and the identity and plane tests
// come first. A starting value, to be tuned with the M6 consumers.
static const float kMinNormalCosine = 0.5;

// Where motion vectors point for a surface that was behind the camera last frame: far outside any image, so the
// bounds test fails. Fits RG16F (largest finite half: 65504) after subtracting any pixel coordinate.
static const float kOffscreenPixel = -16384.0;

// The surface seen through a pixel this frame, as it was last frame.
struct PreviousSurface {
    bool hit;
    uint instance;
    uint localGeometry;
    float3 position; // world space, last frame's pose
    float3 normal;   // geometric (from the winding), world space, last frame's pose
    bool motionReset;
    bool replaced; // seen through mirrors (primary surface replacement): a reflected image, not the surface itself
};

// A triangle's corners in last frame's pose: previous vertex positions (skinned geometry keeps last frame's in its
// history buffer) through the instance's previous transform.
void previousTriangle(GpuGeometry geometry, float3x4 previousObjectToWorld, uint primitive, out float3 p0,
                      out float3 p1, out float3 p2) {
    const uint3 corners = uint3(geometry.indices[primitive * 3], geometry.indices[primitive * 3 + 1],
                                geometry.indices[primitive * 3 + 2]);
    p0 = transformPoint(previousObjectToWorld, geometry.previousPositions[corners.x]);
    p1 = transformPoint(previousObjectToWorld, geometry.previousPositions[corners.y]);
    p2 = transformPoint(previousObjectToWorld, geometry.previousPositions[corners.z]);
}

// The hit's point and geometric normal last frame: the same barycentrics on the triangle's previous corners.
PreviousSurface previousSurface(GpuInstance instance, GpuGeometry geometry, PrimaryHit hit) {
    float3 p0;
    float3 p1;
    float3 p2;
    previousTriangle(geometry, instance.previousObjectToWorld, hit.primitive, p0, p1, p2);
    PreviousSurface surface;
    surface.hit = true;
    surface.instance = hit.instance;
    surface.localGeometry = hit.localGeometry;
    surface.position = (1.0 - hit.barycentrics.x - hit.barycentrics.y) * p0 + hit.barycentrics.x * p1 +
                       hit.barycentrics.y * p2;
    surface.normal = safeNormalize(cross(p1 - p0, p2 - p0), float3(0.0, 0.0, 1.0));
    surface.motionReset = (instance.flags & VCPT_INSTANCE_MOTION_RESET) != 0;
    surface.replaced = hit.replaced;
    return surface;
}

// A miss: the environment, at infinity.
PreviousSurface previousMiss() {
    PreviousSurface surface;
    surface.hit = false;
    surface.instance = 0;
    surface.localGeometry = 0;
    surface.position = float3(0.0);
    surface.normal = float3(0.0, 0.0, 1.0);
    surface.motionReset = false;
    surface.replaced = false;
    return surface;
}

// Where a world-space point (w = 1) or direction (w = 0) lands in pixel coordinates under a view-projection (the
// host's projectToPixel): (0, 0) is the top-left corner, a pixel's center is at +0.5. Behind the camera,
// kOffscreenPixel.
float2 projectToPixel(float4x4 viewProjection, uint2 size, float4 world) {
    const float4 clip = mul(viewProjection, world);
    if (!(clip.w > 0.0)) {
        return float2(kOffscreenPixel);
    }
    const float2 ndc = clip.xy / clip.w;
    return float2(0.5 * (ndc.x + 1.0) * float(size.x), 0.5 * (1.0 - ndc.y) * float(size.y));
}

// The motion vector of a pixel as a difference: its surface point projected with last frame's camera, minus the same
// point projected with this frame's (both unjittered). The point is rebuilt from the hit record (quantized
// barycentrics: on a large triangle, up to several thousandths of a pixel off the ray), and the error cancels between
// the two projections, so a still surface under a still camera moves exactly 0; measured from the pixel's center
// instead, a still camera showed motion up to 0.0075 pixels, and the denoiser's bilinear history read leaked
// neighbors' light into every pixel (decision 0061). A miss moves like a direction.
float2 differentialMotionVector(PreviousSurface previous, float3 position, float3 rayDirection,
                                float4x4 previousViewProjection, float4x4 viewProjection, uint2 size) {
    if (!previous.hit) {
        return projectToPixel(previousViewProjection, size, float4(rayDirection, 0.0)) -
               projectToPixel(viewProjection, size, float4(rayDirection, 0.0));
    }
    return projectToPixel(previousViewProjection, size, float4(previous.position, 1.0)) -
           projectToPixel(viewProjection, size, float4(position, 1.0));
}

// What the validity function needs from last frame.
struct PreviousFrame {
    uint4* hits; // last frame's hit records, size.x * size.y
    // After a package set change, last frame's instance indices in this frame's tables (decision 0033): instanceRemap
    // holds instanceRemapCount entries. A count of 0: the indices are this frame's.
    uint* instanceRemap;
    uint instanceRemapCount;
    float3x4 viewToWorld;
    float tanHalfFovY;
    uint2 size;
    bool valid; // false on the first frame, and after a resize or a camera cut
};

// Last frame's instance index in this frame's tables: itself unless the package set changed, VCPT_REMOVED_INDEX for
// an instance whose package left (decision 0033).
uint currentInstance(PreviousFrame previous, uint instance) {
    if (previous.instanceRemapCount == 0) {
        return instance;
    }
    return instance < previous.instanceRemapCount ? previous.instanceRemap[instance] : VCPT_REMOVED_INDEX;
}

// The last triangle one pixel's validity tests fetched, its primitive and normal: taps landing on the triangle the
// tap before them did skip its index and vertex fetch (0.38 ms of temporal accumulation's 4.4 at 1440p, 2026-11-26).
// A pixel's taps share its surface, so its instance and geometry, and the primitive alone names the triangle.
struct PreviousTriangleCache {
    uint primitive;
    float3 normal;
};

PreviousTriangleCache emptyTriangleCache() {
    PreviousTriangleCache cache;
    cache.primitive = 0xFFFFFFFFu; // no primitive has this index
    cache.normal = float3(0.0, 0.0, 1.0);
    return cache;
}

// A triangle's unit geometric normal (its winding's), +z for a degenerate one.
float3 triangleNormal(float3 p0, float3 p1, float3 p2) {
    return safeNormalize(cross(p1 - p0, p2 - p0), float3(0.0, 0.0, 1.0));
}

// The shared function's geometric tests: whether a point and its geometric normal lie on the surface through
// `position` with `normal`, `viewDistance` from the camera: the point within the relative tolerance of the surface's
// plane and the normals within kMinNormalCosine. reprojectionValid() applies them to last frame's hit; ReSTIR's spatial
// reuse to a neighbor's (passes.RestirSpatial), so the two can't drift apart.
bool samePlane(float3 position, float3 normal, float viewDistance, float3 otherPosition, float3 otherNormal) {
    return abs(dot(otherPosition - position, normal)) <= kPlaneDistanceTolerance * viewDistance &&
           dot(otherNormal, normal) >= kMinNormalCosine;
}

// Whether last frame's pixel at `previousPixel` shows `surface`: last frame exists, the instance didn't jump, the
// coordinate is in bounds, the hit record there is the same instance and geometry (or a miss for a miss), its hit point
// lies on the surface's plane within the relative tolerance, and its triangle faces the same way. Last frame's instance
// is compared in this frame's indices, so a package set change keeps the history of what stayed.
// The plane test and the normal test follow the plan's pass 6 (depth plane distance, normal agreement and instance ID);
// a plane distance stays small along a surface seen at a grazing angle, where a depth difference would not.
// With `cache` (a PreviousTriangleCache kept across one pixel's taps), a tap on the same triangle as the tap before
// takes its normal from the cache instead of fetching the triangle again: the same normal, so the same answer.
bool reprojectionValid(PreviousSurface surface, float2 previousPixel, PreviousFrame previous, GpuGeometry* geometries,
                       GpuInstance* instances, inout PreviousTriangleCache cache) {
    if (!previous.valid || surface.motionReset) {
        return false;
    }
    if (any(previousPixel < 0.0) || any(previousPixel >= float2(previous.size))) {
        return false;
    }
    const uint2 pixel = min(uint2(previousPixel), previous.size - 1);
    const PrimaryHit before = decodePrimaryHit(previous.hits[pixel.y * previous.size.x + pixel.x]);
    if (!surface.hit || !before.hit) {
        return surface.hit == before.hit;
    }
    if (currentInstance(previous, before.instance) != surface.instance ||
        before.localGeometry != surface.localGeometry) {
        return false;
    }
    // A surface seen directly and its image in a mirror (primary surface replacement) are different signals: the
    // image is the mirror's Fresnel times the surface's light, tinted by the metal and blurred by its lobe. A floor
    // revealed behind a mirror-like object reprojected onto last frame's mirror pixel showing the same floor, passed
    // the plane test, and took the darker image's history: a dark trail behind the metal (decision 0135).
    if (before.replaced != surface.replaced) {
        return false;
    }

    const GpuInstance instance = instances[surface.instance];
    const GpuGeometry geometry = geometries[instance.firstGeometry + surface.localGeometry];
    // Last frame's hit along its camera ray; seen through mirrors (primary surface replacement), that ray's point at
    // the path's length is the unfolded virtual point, so the hit is rebuilt from its own triangle instead, and the
    // tolerance scales with the path's length (the distance the plane test's precision follows).
    float3 beforeNormal;
    float3 beforePosition;
    float viewDistance;
    if (before.replaced) {
        float3 p0;
        float3 p1;
        float3 p2;
        previousTriangle(geometry, instance.previousObjectToWorld, before.primitive, p0, p1, p2);
        beforeNormal = triangleNormal(p0, p1, p2);
        beforePosition = (1.0 - before.barycentrics.x - before.barycentrics.y) * p0 + before.barycentrics.x * p1 +
                         before.barycentrics.y * p2;
        viewDistance = before.distance;
    } else {
        if (cache.primitive != before.primitive) {
            float3 p0;
            float3 p1;
            float3 p2;
            previousTriangle(geometry, instance.previousObjectToWorld, before.primitive, p0, p1, p2);
            cache.primitive = before.primitive;
            cache.normal = triangleNormal(p0, p1, p2);
        }
        beforeNormal = cache.normal;
        const CameraRay ray =
            cameraRay(previous.viewToWorld, previous.tanHalfFovY, previous.size, float2(pixel) + 0.5);
        beforePosition = ray.origin + ray.direction * before.distance;
        viewDistance = length(surface.position - ray.origin);
    }
    return samePlane(surface.position, surface.normal, viewDistance, beforePosition, beforeNormal);
}

bool reprojectionValid(PreviousSurface surface, float2 previousPixel, PreviousFrame previous, GpuGeometry* geometries,
                       GpuInstance* instances) {
    PreviousTriangleCache cache = emptyTriangleCache();
    return reprojectionValid(surface, previousPixel, previous, geometries, instances, cache);
}

// How much of its history a pixel keeps where its surface now spreads over more pixels than last frame: one pixel's
// history read by several is stretched over them (samples stretched across newly exposed faces at
// grazing angles). The squared ratio of last frame's N·V to this frame's, both with this frame's geometric normal,
// floored at 0.1; 1 where the surface shrinks (shrinking only averages, which is fine). Consumers shorten a history of
// n frames to n × lerp(q, 1, 1 / (1 + n)) (historyLengthWithQuality).
// Source: NVIDIA NRD 4.x, REBLUR_TemporalAccumulation.cs.hlsl, sizeQuality and its use on the accumulation speed (read
// for structure only, decision 0030).
float footprintQuality(float3 normal, float3 position, float3 camera, float3 previousPosition, float3 previousCamera) {
    const float nov = abs(dot(normal, safeNormalize(camera - position, normal)));
    const float novBefore = abs(dot(normal, safeNormalize(previousCamera - previousPosition, normal)));
    const float ratio = (novBefore + 1e-3) / (nov + 1e-3);
    return lerp(0.1, 1.0, saturate(ratio * ratio));
}

// A history of `length` frames shortened by a footprint quality (NRD's use of it on its accumulation speed): long
// histories lose most, a one-frame history little.
float historyLengthWithQuality(float length, float quality) {
    return length * lerp(quality, 1.0, 1.0 / (1.0 + length));
}

// One pixel's shared reprojection result (plan: pass 6), as passes.Reprojection stores it, one uint per pixel
// (shared/ReprojectionConstants.h): whether last frame's pixel shows the same surface, which pixel that is, and the
// footprint quality. Every temporal consumer unpacks it here and tests nothing itself (invariant 7); one that
// reprojects to a coordinate of its own calls reprojectionValid() there instead.
struct Reprojection {
    bool valid;
    uint2 previousPixel; // meaningful only when valid
    float quality;       // footprintQuality(), in 31sts; 1 where not valid
};

uint packReprojection(bool valid, float2 previousPixel, float quality) {
    if (!valid) {
        return 0u;
    }
    // reprojectionValid() passes only in-bounds coordinates.
    const uint2 pixel = min(uint2(max(previousPixel, float2(0.0))), uint2(VCPT_REPROJECTION_COORDINATE_MASK));
    const uint steps = uint(round(saturate(quality) * float(VCPT_REPROJECTION_QUALITY_MASK)));
    return VCPT_REPROJECTION_VALID | (steps << VCPT_REPROJECTION_QUALITY_SHIFT) |
           (pixel.y << VCPT_REPROJECTION_Y_SHIFT) | pixel.x;
}

Reprojection unpackReprojection(uint packed) {
    Reprojection result;
    result.valid = (packed & VCPT_REPROJECTION_VALID) != 0;
    result.previousPixel = uint2(packed & VCPT_REPROJECTION_COORDINATE_MASK,
                                 (packed >> VCPT_REPROJECTION_Y_SHIFT) & VCPT_REPROJECTION_COORDINATE_MASK);
    const uint steps = (packed >> VCPT_REPROJECTION_QUALITY_SHIFT) & VCPT_REPROJECTION_QUALITY_MASK;
    result.quality = result.valid ? float(steps) / float(VCPT_REPROJECTION_QUALITY_MASK) : 1.0;
    return result;
}
