// ReSTIR's emitter table (the design notes, step 5): one thread per emitter writes its triangle, rebuilt
// from the scene tables by core.Lights' loadEmitterTriangle, in the packed form the candidates and the shading read
// (GpuPackedEmitter). Once per frame, after skinning and the light group table, so it holds this frame's pose and
// multipliers. A light candidate then reads one record instead of following the emitter through seven tables.
// Emitter pieces (the design notes): each emitter also writes its cell code, and only
// a triangle's first piece writes a record, of the whole triangle, which every piece of it reads (restirEmitter).
// Source: NVIDIA RTXDI's light preparation pass (a per-frame packed light buffer read by the resampling passes; read for
// structure only, decision 0030).

import core.Lights;
import passes.RestirCommon;

// VCPT_EMITTER_*: macros don't travel through an import.
#include "shared/Scene.h"

static const uint kGroupSize = 64;

[shader("compute")]
[numthreads(kGroupSize, 1, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    if (threadId.x >= params.emitterCount) {
        return;
    }
    const GpuEmitter emitter = params.emitters[threadId.x];
    const uint n = emitterDivisions(params.geometries[emitter.geometry]);
    const uint cell = emitter.flags & (VCPT_EMITTER_INVERTED | (VCPT_EMITTER_CELL_MASK << VCPT_EMITTER_CELL_I_SHIFT) |
                                       (VCPT_EMITTER_CELL_MASK << VCPT_EMITTER_CELL_J_SHIFT));
    params.emitterCodes[threadId.x] = cell | ((n - 1) << VCPT_EMITTER_CODE_DIVISIONS_SHIFT);
    const uint i = (cell >> VCPT_EMITTER_CELL_I_SHIFT) & VCPT_EMITTER_CELL_MASK;
    const uint j = (cell >> VCPT_EMITTER_CELL_J_SHIFT) & VCPT_EMITTER_CELL_MASK;
    if (emitterPieceIndex(n, i, j, (cell & VCPT_EMITTER_INVERTED) != 0) == 0) {
        params.packedEmitters[threadId.x] = packEmitter(loadEmitterTriangle(
            emitter, params.instances, params.geometries, params.materials, params.lightGroups));
    }
}
