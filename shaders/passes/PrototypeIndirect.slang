// The timing prototype's indirect pass (shared/Prototype.h): the indirect path's rays for one pixel, from its primary
// hit: for each of two bounces, a continuation ray (closest hit) and a light-sampling ray from the vertex it finds.
// One thread per indirect pixel: at half resolution (decision 0021) it starts from its 2 x 2 block's top-left primary
// hit. Dummy shading: the visible light along the path.

import core.Bindless;
import core.Camera;
import core.Hash;
import core.Scene;
import core.Trace;
import passes.PrototypeCommon;

#include "shared/Prototype.h"

static const uint kBounces = 2;

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform PrototypeParams* params) {
    const uint2 indirectSize = (params.size + params.indirectScale - 1) / params.indirectScale;
    if (any(threadId.xy >= indirectSize)) {
        return;
    }
    const uint2 pixel = threadId.xy * params.indirectScale;
    SceneTables scene;
    scene.tlas = params.tlas;
    scene.geometries = params.geometries;
    scene.instances = params.instances;
    scene.materials = params.materials;
    scene.thinGlass = 0; // the M4 prototype predates thin glass
    LightTables lights;
    lights.emitters = params.emitters;
    lights.aliasTable = params.aliasTable;
    lights.lightGroups = params.lightGroups;
    lights.count = params.emitterCount;

    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const uint pixelSeed = pcgHash(pixelIndex ^ pcgHash(params.frameIndex * 2 + 1));
    const CameraRay camera =
        cameraRay(params.viewToWorld, params.tanHalfFovY, params.size, float2(pixel) + 0.5);
    PrototypeVertex vertex = primaryVertex(scene, params.hits[pixelIndex], camera.direction);
    float3 indirect = float3(0.0);
    float3 throughput = float3(0.5);
    for (uint bounce = 0; bounce < kBounces && vertex.valid; ++bounce) {
        const float3 direction = prototypeDirection(vertex, prototypeRandom(pixelSeed, 2 * bounce).xy);
        const PathHit next =
            traceClosest(scene, vertex.rayOrigin, direction, kMipZero, pcgHash(pixelSeed ^ (4 * bounce)));
        vertex = hitVertex(scene, next, direction);
        if (vertex.valid) {
            indirect += throughput * prototypeLightRay(scene, lights, vertex, prototypeRandom(pixelSeed, 2 * bounce + 1),
                                                       pcgHash(pixelSeed ^ (4 * bounce + 1)));
            throughput *= 0.5;
        }
    }
    gStorageImages[params.indirect][threadId.xy] = float4(indirect, 1.0);
}
