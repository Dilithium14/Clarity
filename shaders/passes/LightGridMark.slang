// The light grid's marking pass (the design notes, step 5): each pixel's primary hit marks the cell it reads
// (core.LightGrid's jittered lookup, with the offset the candidates draw), and the first pixel to reach a cell hands it the next block of slots, so the build fills only cells some pixel
// reads, densely packed whatever the cells' size. The point is rebuilt from the hit record exactly as ReSTIR's
// candidates rebuild it (passes.RestirCommon's loadSurface), and the candidates draw from the light BVH for any cell
// that got no block.

import core.LightGrid;
import core.Scene;

#include "shared/Realtime.h"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform LightGridParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const uint pixelIndex = threadId.y * params.size.x + threadId.x;
    const PrimaryHit hit = decodePrimaryHit(params.hits[pixelIndex]);
    if (!hit.hit) {
        return;
    }
    const GpuInstance instance = params.instances[hit.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + hit.localGeometry];
    const float3 position =
        reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics).position;
    const GpuLightGrid grid = params.grid;
    const uint cell = lightGridCell(grid.camera, grid.cellSize, grid.dims, grid.cascades, position,
                                    lightGridJitter(pixelIndex, params.frameIndex, params.seed, grid.jitter));
    // Most pixels find their cell marked already and only read.
    if (cell == kNoLightGridCell || grid.marks[cell] != 0) {
        return;
    }
    uint previous;
    InterlockedCompareExchange(grid.marks[cell], 0u, VCPT_LIGHT_GRID_CLAIMED, previous);
    if (previous != 0) {
        return;
    }
    uint block;
    InterlockedAdd(grid.cells[0], 1u, block);
    if (block < grid.maxCells) {
        grid.cells[1 + block] = cell;
        grid.marks[cell] = block + 1;
    } else {
        grid.marks[cell] = VCPT_LIGHT_GRID_FULL;
    }
}
