// Dispersion through glass in the real-time view (M10 step 7, decision 0200). passes.PrimaryRays traced each pixel
// through glass at the d line's IOR (the record, which the frame lights) and again at one wavelength in each of three
// bands, and kept where each band's chain landed on the record's surface. What the camera sees through the glass in a
// band is the lit view where the d line's chain lands on that point: the pixel p + J⁻¹ d, J the map from the screen to
// the surface, from the neighbors' records (central differences, one-sided at an edge) where they were seen through
// the same glass faces (the chains' keys: a gem's neighboring facets map the screen to unrelated places), and d the
// band's landing; a band whose pixel there was seen through other faces keeps the pixel's own color. Each
// pixel through dispersive glass is the bands' responses times the lit view there (bilinear), which sum to white: a
// view that doesn't disperse stays its color, and within a band every wavelength takes the band's response, the
// paper's three fixed wavelengths made continuous by moving each band's wavelength across it from frame to frame.
// Source: Yang, Wünsche and MacDonald, "Real-time Caustics and Dispersion on Arbitrary Surfaces in GPU-Accelerated Ray
// Tracing" (IVCNZ 2021): a ray for each of red, green and blue through dispersive glass.

import core.Bindless;
import core.Emission;
import core.Packing;
import core.Replacement;
import core.Scene;
import core.Spectral;

#include "shared/ScenePasses.h"

// passes.PrimaryRays' band words.
static const uint kNoBand = 0xFFFFFFFFu;
static const uint kBandElsewhere = 0xFFFFFFFEu;
static const uint kBandKeyMask = 0x0FFFFFFFu;
static const uint kBandEmissionShift = 28;

// Whether `pixel` is on the screen and was seen through the glass faces `key` names.
bool sameChain(DispersionParams* params, int2 pixel, uint key) {
    if (any(pixel < 0) || any(pixel >= int2(params.size))) {
        return false;
    }
    const uint word = params.dispersion[uint(pixel.y) * params.size.x + uint(pixel.x)].w;
    return word != kNoBand && (word & kBandKeyMask) == key;
}

// The record's own emission as the lit view holds it: through the replaced chain's throughput, at mip 0 (the lit view
// reads its emission texture at the camera's cone; a textured emitter seen through dispersive glass may differ).
float3 recordEmission(DispersionParams* params, uint pixelIndex, PrimaryHit hit, GpuInstance instance,
                      GpuGeometry geometry, SurfaceHit surface) {
    const GpuMaterial material = params.materials[geometry.material];
    const Replacement view = decodeReplacement(params.replacements[2 * pixelIndex], params.replacements[2 * pixelIndex + 1]);
    const float3 wo = normalize(view.eye - surface.position);
    if (dot(wo, surface.geometricNormal) <= 0.0 && !isDoubleSided(material)) {
        return float3(0.0);
    }
    return view.throughput * emittedRadiance(material, surface.uv, 0.0,
                                             params.lightGroups[instance.lightGroup].multiplier,
                                             abs(dot(wo, surface.geometricNormal)));
}

// The record's surface point at `pixel`, if it is the instance `wanted` seen through the same glass faces.
bool neighborPoint(DispersionParams* params, int2 pixel, uint wanted, uint key, out float3 position) {
    position = float3(0.0);
    if (!sameChain(params, pixel, key)) {
        return false;
    }
    const PrimaryHit hit = decodePrimaryHit(params.hits[uint(pixel.y) * params.size.x + uint(pixel.x)]);
    if (!hit.hit || !hit.replaced || hit.instance != wanted) {
        return false;
    }
    const GpuInstance instance = params.instances[hit.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + hit.localGeometry];
    position = reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics).position;
    return true;
}

// The surface's change across one pixel along an axis, central where both neighbors are on it.
bool pixelStep(DispersionParams* params, int2 pixel, int2 axis, uint wanted, uint key, float3 center,
               out float3 step) {
    float3 after;
    float3 before;
    const bool hasAfter = neighborPoint(params, pixel + axis, wanted, key, after);
    const bool hasBefore = neighborPoint(params, pixel - axis, wanted, key, before);
    step = hasAfter && hasBefore ? 0.5 * (after - before) : hasAfter ? after - center : center - before;
    return hasAfter || hasBefore;
}

// The light at `pixel` the glass reflects (its leftover light): it stays where it is.
float3 leftoverAt(DispersionParams* params, uint2 pixel) {
    return params.leftover != nullptr ? unpackRgb9e5(params.leftover[pixel.y * params.size.x + pixel.x]) : float3(0.0);
}

// The light seen through the glass at a point (pixel centers at + 0.5): the lit view less the glass's leftover light,
// bilinear over the taps seen through the same glass faces `key` names (a tap across a gem's facet edge or the glass's
// silhouette sees something unrelated), renormalized, its taps clamped to the screen. `fallback` where none is.
float3 litAt(DispersionParams* params, float2 point, uint key, float3 fallback) {
    const float2 p = point - 0.5;
    const int2 base = int2(floor(p));
    const float2 f = p - float2(base);
    const int2 last = int2(params.size) - 1;
    float3 sum = float3(0.0);
    float weights = 0.0;
    for (int i = 0; i < 4; ++i) {
        const int2 tap = clamp(base + int2(i & 1, i >> 1), int2(0), last);
        if (!sameChain(params, tap, key)) {
            continue;
        }
        const float w = ((i & 1) != 0 ? f.x : 1.0 - f.x) * ((i >> 1) != 0 ? f.y : 1.0 - f.y);
        sum += w * (gStorageImages[params.input][uint2(tap)].rgb - leftoverAt(params, uint2(tap)));
        weights += w;
    }
    return weights > 0.0 ? sum / weights : fallback;
}

// Whether `pixel`'s 8 x 8 tile holds a pixel seen through dispersive glass this frame (its stamp; a group is one tile,
// so its threads read one word).
bool dispersiveTile(DispersionParams* params, uint2 pixel) {
    return params.dispersion[params.size.x * params.size.y + lobeTileIndex(pixel, params.size)].x == params.tileStamp;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform DispersionParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const uint2 pixel = threadId.xy;
    if (!dispersiveTile(params, pixel)) {
        return;
    }
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const uint4 bands = params.dispersion[pixelIndex];
    if (bands.w == kNoBand) {
        return; // not seen through dispersive glass: the lit view keeps it (writeBack skips it too)
    }
    const float4 own = gStorageImages[params.input][pixel];
    const uint key = bands.w & kBandKeyMask;
    const PrimaryHit hit = decodePrimaryHit(params.hits[pixelIndex]);
    // A chain that fell back to a glass face, or whose bands all landed nowhere, keeps the pixel's own color; its
    // replacement record isn't written (writeBack still copies the output).
    if (!hit.hit || !hit.replaced || all(bands.xyz == uint3(kNoBand))) {
        gStorageImages[params.output][pixel] = own;
        return;
    }
    const GpuInstance instance = params.instances[hit.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + hit.localGeometry];
    const SurfaceHit surface = reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics);
    const float3 tangent = perpendicularUnit(surface.geometricNormal);
    const float3 bitangent = cross(surface.geometricNormal, tangent);
    float3 dx;
    float3 dy;
    const bool hasX = pixelStep(params, int2(pixel), int2(1, 0), hit.instance, key, surface.position, dx);
    const bool hasY = pixelStep(params, int2(pixel), int2(0, 1), hit.instance, key, surface.position, dy);
    // J: the surface's (tangent, bitangent) coordinates per pixel; its inverse maps a landing to pixels.
    const float a = dot(dx, tangent);
    const float b = dot(dy, tangent);
    const float c = dot(dx, bitangent);
    const float d = dot(dy, bitangent);
    const float det = a * d - b * c;
    const float scale = max(max(abs(a), abs(b)), max(abs(c), abs(d)));
    const bool invertible = hasX && hasY && abs(det) > 1e-6 * scale * scale;
    const float2 center = float2(pixel) + 0.5;
    const float3 reflected = leftoverAt(params, pixel);
    const float3 through = own.rgb - reflected;
    // What the pixel sees through the glass besides the record's emission: a band that lands elsewhere sees that much
    // of it at most, and one that lands on an emitter sees that emitter's light on top.
    const float3 rest = max(through - recordEmission(params, pixelIndex, hit, instance, geometry, surface), 0.0);
    float3 sum = reflected;
    for (uint band = 0; band < kDispersionBands; ++band) {
        const uint word = bands[band];
        float3 light = through; // a chain that ends nowhere visible: the pixel's own
        if ((bands.w & (1u << (kBandEmissionShift + band))) != 0) {
            light = rest + unpackRgb9e5(word);
        } else if (word == kBandElsewhere) {
            light = rest;
        } else if (word != kNoBand) {
            light = rest;
            if (invertible) {
                const float2 landing = unpackTwoHalves(word);
                const float2 offset = float2(d * landing.x - b * landing.y, -c * landing.x + a * landing.y) / det;
                const float length = sqrt(dot(offset, offset));
                if (length <= params.maxOffset && sameChain(params, int2(floor(center + offset)), key)) {
                    light = litAt(params, center + offset, key, rest);
                }
            }
        }
        sum += kBandResponse[band] * light;
    }
    gStorageImages[params.output][pixel] = float4(sum, own.a);
}

// The dispersed pixels back into the lit view, once every pixel's bands have read it.
[shader("compute")]
[numthreads(8, 8, 1)]
void writeBack(uint3 threadId: SV_DispatchThreadID, uniform DispersionParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    if (dispersiveTile(params, threadId.xy) && params.dispersion[threadId.y * params.size.x + threadId.x].w != kNoBand) {
        gStorageImages[params.input][threadId.xy] = gStorageImages[params.output][threadId.xy];
    }
}
