// Test shader: hits on emitter i's triangle at 16 hashed points, each mapped to its piece and its barycentrics there
// (emitterOfHit, emitterBarycentricsOfHit, as ReSTIR's BSDF candidate stores a sample), then rebuilt from that piece
// (loadEmitter). Writes, per emitter: the largest distance between the hit and the rebuilt point relative to the
// triangle's size, the largest UV difference, and how many hits found a piece of another triangle.

import core.Lights;
import core.Hash;
import core.Scene;

#include "shared/SamplingTestStructs.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform EmitterGeometryParams* params) {
    if (threadId.x >= params.count) {
        return;
    }
    const GpuEmitter emitter = params.emitters[threadId.x];
    const GpuInstance instance = params.instances[emitter.instance];
    const GpuGeometry geometry = params.geometries[emitter.geometry];
    float worstPosition = 0.0;
    float worstUv = 0.0;
    float strays = 0.0;
    for (uint k = 0; k < 16; ++k) {
        const uint hash = pcgHash(threadId.x * 16 + k);
        const float2 u = float2(hashToUnitFloat(hash), hashToUnitFloat(pcgHash(hash ^ 0x9E3779B9u)));
        const float2 b = uniformTriangleBarycentrics(u).yz;
        const SurfaceHit hit = reconstructSurface(geometry, instance.objectToWorld, emitter.primitive, b);
        const uint found = emitterOfHit(instance, geometry, emitter.primitive, b);
        const GpuEmitter piece = params.emitters[found];
        if (piece.instance != emitter.instance || piece.geometry != emitter.geometry ||
            piece.primitive != emitter.primitive) {
            strays += 1.0;
            continue;
        }
        const float2 c = emitterBarycentricsOfHit(geometry, b);
        const EmitterTriangle triangle =
            loadEmitter(piece, params.instances, params.geometries, params.materials, params.lightGroups);
        const float3 weights = float3(1.0 - c.x - c.y, c.x, c.y);
        const float3 point = weights.x * triangle.p0 + weights.y * triangle.p1 + weights.z * triangle.p2;
        const float2 uv = weights.x * triangle.uv0 + weights.y * triangle.uv1 + weights.z * triangle.uv2;
        worstPosition = max(worstPosition, length(point - hit.position) / sqrt(hit.worldArea));
        worstUv = max(worstUv, length(uv - hit.uv));
    }
    params.results[threadId.x] = float4(worstPosition, worstUv, strays, 0.0);
}
