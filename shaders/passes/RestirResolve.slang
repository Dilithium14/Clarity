// Checkerboard ReSTIR's resolve (step 10; the design notes, "Step 10: checkerboard ReSTIR"): with the
// checkerboard on, 7a to 7d light only this frame's active field, and this pass fills each inactive pixel from its four
// edge neighbors, which are all active. Their demodulated diffuse and specular light is averaged over the neighbors
// on the pixel's surface (the shared plane and normal tests, core.Reprojection's samePlane, against their reuse
// surfaces), then remodulated by the pixel's own albedos and summed with its own emission, so texture and emission
// keep full resolution and only the smooth lighting is interpolated. With no neighbor on its surface it takes the
// nearest one's plane. No history is read, so the resolve adds no lag or ghosting; it's a spatial filter, so it's a
// switch (RealtimeSettings::checkerboard) until M8's denoiser takes it over. It also marks the pixel's reuse surface
// unwritten, so next frame's temporal reuse reads only reservoirs this frame wrote.
// Source: Zhdan, "ReBLUR: A Hierarchical Recurrent Denoiser", Ray Tracing Gems II, chapter 49, §49.5.1 (a missing
// checkerboard pixel rebuilt by a bilateral filter of its traced neighbors); NVIDIA RTXDI's checkerboard mode
// (structure only, decision 0030).

import bsdf.StandardBsdf;
import core.Bindless;
import core.Color;
import core.Packing;
import core.Replacement;
import core.Reprojection;
import passes.RestirCommon;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    // One thread per inactive pixel: the other half of each row from 7a to 7d's.
    const uint2 pixel = uint2(2 * threadId.x + ((threadId.y + params.frameIndex + 1) & 1u), threadId.y);
    if (any(pixel >= params.size)) {
        return;
    }
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    // Unwritten; the normal spread above the marker stays with the older words (passes.RestirCommon).
    params.surfaces[kReuseSurfaceWords * pixelIndex + 2].w &= ~kReuseSurfaceWrittenMask;

    // Under the denoiser the lit view takes only the demodulated light and its direction from here, so unless a
    // composite or another view wants the pixel's own color, the plane test needs only the surface's plane (-0.13 ms in
    // the Backrooms, -0.15 at Sponza, exact).
    const bool composite = params.direct != 0 || !(params.view == kRealtimeViewLit && params.denoise.on != 0);
    RestirSurface surface;
    surface.reflects = false;
    surface.emission = float3(0.0);
    surface.glass = false;
    float3 position = float3(0.0);
    float3 geometricNormal = float3(0.0, 0.0, 1.0);
    if (composite) {
        surface = loadSurface(params, pixelIndex);
        position = surface.position;
        geometricNormal = surface.geometricNormal;
    } else {
        surface.reflects = loadSurfacePlane(params, pixelIndex, position, geometricNormal);
    }
    float3 diffuseDemodulated = float3(0.0);
    float3 specularDemodulated = float3(0.0);
    float3 diffuseDirection = float3(0.0); // the diffuse light's irradiance vector (decision 0091), filled alike
    const bool normalDetail = params.denoise.normalDetail != 0;
    float3 direct = float3(0.0);
    float3 indirect = float3(0.0);
    if (surface.reflects) {
        const float viewDistance = length(position - pixelView(params, pixelIndex).eye);
        const int2 offsets[4] = {int2(-1, 0), int2(1, 0), int2(0, -1), int2(0, 1)};
        float3 diffuseSum = float3(0.0);
        float3 specularSum = float3(0.0);
        float3 directionSum = float3(0.0);
        float count = 0.0;
        float nearestDistance = 1e30;
        uint2 nearest = pixel;
        for (uint i = 0; i < 4; ++i) {
            const int2 neighbor = int2(pixel) + offsets[i];
            if (any(neighbor < 0) || any(neighbor >= int2(params.size))) {
                continue;
            }
            const uint index = uint(neighbor.y) * params.size.x + uint(neighbor.x);
            if ((params.surfaces[kReuseSurfaceWords * index + 1].w & kReuseSurfaceReflects) == 0) {
                continue;
            }
            const uint4 point = params.surfaces[kReuseSurfaceWords * index];
            const float3 neighborPosition = asfloat(point.xyz);
            if (samePlane(position, geometricNormal, viewDistance, neighborPosition, unpackNormal(point.w))) {
                diffuseSum += gStorageImages[params.diffuse][uint2(neighbor)].rgb;
                specularSum += gStorageImages[params.specular][uint2(neighbor)].rgb;
                if (normalDetail) {
                    directionSum += gStorageImages[params.denoise.directDirection][uint2(neighbor)].rgb;
                }
                count += 1.0;
            }
            const float distance = abs(dot(neighborPosition - position, geometricNormal));
            if (distance < nearestDistance) {
                nearestDistance = distance;
                nearest = uint2(neighbor);
            }
        }
        if (count > 0.0) {
            diffuseDemodulated = diffuseSum / count;
            specularDemodulated = specularSum / count;
            diffuseDirection = directionSum / count;
        } else if (any(nearest != pixel)) {
            diffuseDemodulated = gStorageImages[params.diffuse][nearest].rgb;
            specularDemodulated = gStorageImages[params.specular][nearest].rgb;
            if (normalDetail) {
                diffuseDirection = gStorageImages[params.denoise.directDirection][nearest].rgb;
            }
        }
        if (composite) {
            const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
            direct = diffuseDemodulated * albedos.diffuse + specularDemodulated * albedos.specular;
            indirect = indirectLight(params, pixel, albedos);
        }
    }
    gStorageImages[params.diffuse][pixel] = float4(diffuseDemodulated, 1.0);
    if (normalDetail) {
        gStorageImages[params.denoise.directDirection][pixel] = float4(diffuseDirection, 0.0);
    }
    gStorageImages[params.specular][pixel] = float4(specularDemodulated, 1.0);
    if (params.direct != 0) { // a composite only tests and checks read (RealtimeSettings::lightComposites)
        gStorageImages[params.direct][pixel] = float4(direct, 1.0);
    }
    float3 color = surface.emission + direct + indirect; // the lit view's stored radiance, for the post pass
    if (params.view == kRealtimeViewCacheCells) {
        color = cacheCellColor(surface, cameraPositionOf(params.viewToWorld), params.cacheCellsPerDistance);
    } else if (params.view == kRealtimeViewCacheLight) {
        color = cacheLightColor(params, surface);
    } else if (params.view == kRealtimeViewCacheOccupancy) {
        color = cacheOccupancyColor(params, surface, pixel);
    }
    // 8c writes the indirect ends view; with the denoiser, 10b writes the lit view.
    if (params.view != kRealtimeViewIndirectEnds && !(params.view == kRealtimeViewLit && params.denoise.on != 0)) {
        gStorageImages[params.output][pixel] = float4(color, 1.0);
    }
}
