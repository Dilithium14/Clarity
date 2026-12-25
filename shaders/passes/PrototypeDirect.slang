// The timing prototype's direct light pass (shared/Prototype.h): ReSTIR DI's rays for one pixel, from its primary
// hit: the BSDF candidate (a closest-hit ray, which ReSTIR's BSDF candidate traces to find an emitter) and two shadow
// rays to emitters chosen from the alias table. Dummy shading: the visible light, and whether the candidate hit.

import core.Bindless;
import core.Camera;
import core.Hash;
import core.Scene;
import core.Trace;
import passes.PrototypeCommon;

#include "shared/Prototype.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform PrototypeParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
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

    const uint pixelIndex = threadId.y * params.size.x + threadId.x;
    const uint pixelSeed = pcgHash(pixelIndex ^ pcgHash(params.frameIndex * 2));
    const CameraRay camera =
        cameraRay(params.viewToWorld, params.tanHalfFovY, params.size, float2(threadId.xy) + 0.5);
    const PrototypeVertex vertex = primaryVertex(scene, params.hits[pixelIndex], camera.direction);
    float4 result = float4(0.0);
    if (vertex.valid) {
        // ReSTIR's BSDF candidate: a closest hit along a BSDF direction.
        const float3 direction = prototypeDirection(vertex, prototypeRandom(pixelSeed, 0).xy);
        const PathHit candidate = traceClosest(scene, vertex.rayOrigin, direction, kMipZero, pcgHash(pixelSeed ^ 1));
        result.w = candidate.hit ? 1.0 : 0.0;
        // ReSTIR's two shadow rays: the initial candidate's, and the final sample's.
        for (uint k = 0; k < 2; ++k) {
            result.rgb += 0.5 * prototypeLightRay(scene, lights, vertex, prototypeRandom(pixelSeed, 1 + k),
                                                  pcgHash(pixelSeed ^ (2 + k)));
        }
    }
    gStorageImages[params.direct][threadId.xy] = result;
}
