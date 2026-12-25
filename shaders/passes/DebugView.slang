// The debug views (M2 design note, "Primary rays and debug views"): each pixel's hit rebuilt from the hit record and
// the scene tables, one view of it written to a storage image. Misses write zero, except in the motion vector view:
// the environment moves too.

import core.Bindless;
import core.Camera;
import core.Color;
import core.Emission;
import core.Hash;

#include "shared/ScenePasses.h"

// An ID hashed to a color, so neighboring IDs look different.
float3 idColor(uint id) {
    const uint hash = pcgHash(id + 1);
    return float3(hash & 0xFFu, (hash >> 8) & 0xFFu, (hash >> 16) & 0xFFu) / 255.0;
}

// LOD -2 (magnified) blue, through green and yellow, to LOD 12 red.
float3 lodColor(float lod) {
    const float t = saturate((lod + 2.0) / 14.0);
    return saturate(float3(1.5 - abs(4.0 * t - 3.0), 1.5 - abs(4.0 * t - 2.0), 1.5 - abs(4.0 * t - 1.0)));
}

// Motion vectors as colors: direction as hue, length as saturation, white at rest, fully saturated from
// kMotionViewSaturation pixels on.
static const float kMotionViewSaturation = 16.0;

float3 motionColor(float2 motion) {
    const float hue = atan2(motion.y, motion.x) * (0.5 / 3.14159265) + 0.5;
    const float3 rgb = saturate(abs(frac(hue + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
    return lerp(float3(1.0), rgb, saturate(length(motion) / kMotionViewSaturation));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform DebugViewParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const PrimaryHit hit = decodePrimaryHit(params.hits[threadId.y * params.size.x + threadId.x]);
    float4 result = float4(0.0, 0.0, 0.0, 1.0);
    if (params.view == VCPT_VIEW_MOTION_VECTORS) {
        const float2 motion = gStorageImages[params.motion][threadId.xy].xy;
        result = float4(motionColor(motion), length(motion));
    } else if (hit.hit) {
        const GpuInstance instance = params.instances[hit.instance];
        const uint geometryIndex = instance.firstGeometry + hit.localGeometry;
        const GpuGeometry geometry = params.geometries[geometryIndex];
        const GpuMaterial material = params.materials[geometry.material];
        const SurfaceHit surface =
            reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics);
        const CameraRay camera =
            cameraRay(params.viewToWorld, params.tanHalfFovY, params.size, float2(threadId.xy) + 0.5);
        const float coneWidth = params.pixelSpread * hit.distance;

        switch (params.view) {
        case VCPT_VIEW_ALBEDO:
            result.rgb = linearToSrgb(baseColor(material, surface, coneWidth, camera.direction).rgb);
            break;
        case VCPT_VIEW_SHADING_NORMAL:
            result.rgb = shadingNormal(material, surface, coneWidth, camera.direction) * 0.5 + 0.5;
            break;
        case VCPT_VIEW_GEOMETRIC_NORMAL:
            result.rgb = surface.geometricNormal * 0.5 + 0.5;
            break;
        case VCPT_VIEW_DEPTH: {
            const float range = max(params.depthMax - params.depthMin, 1e-6);
            result.rgb = saturate((hit.distance - params.depthMin) / range);
            break;
        }
        case VCPT_VIEW_INSTANCE_ID:
            result.rgb = idColor(hit.instance);
            break;
        case VCPT_VIEW_PRIMITIVE_ID:
            result.rgb = idColor(hit.primitive ^ (geometryIndex << 20));
            break;
        case VCPT_VIEW_MATERIAL_ID:
            result.rgb = idColor(geometry.material);
            break;
        case VCPT_VIEW_BARYCENTRICS:
            result.rgb = float3(1.0 - hit.barycentrics.x - hit.barycentrics.y, hit.barycentrics);
            break;
        case VCPT_VIEW_TEXTURE_LOD:
            if (material.baseColorTexture != 0) {
                const float lod = textureLod(material.baseColorTexture, surface, coneWidth, camera.direction);
                result = float4(lodColor(lod), lod);
            } else {
                result = float4(0.2, 0.2, 0.2, 0.0);
            }
            break;
        case VCPT_VIEW_EMISSION: {
            // Seen by the camera, so the cone's LOD (invariant 5 allows filtered mips here only).
            const float lod = material.emissionTexture != 0
                                  ? textureLod(material.emissionTexture, surface, coneWidth, camera.direction)
                                  : 0.0;
            const float3 radiance =
                emittedRadiance(material, surface.uv, lod, params.lightGroups[instance.lightGroup].multiplier,
                                abs(dot(camera.direction, surface.geometricNormal)));
            result.rgb = linearToSrgb(saturate(radiance * params.exposure));
            result.a = dot(radiance, float3(0.2126, 0.7152, 0.0722));
            break;
        }
        default:
            result.rgb = float3(1.0, 0.0, 1.0);
            break;
        }
    }
    gStorageImages[params.output][threadId.xy] = result;
}
