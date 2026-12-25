// The light grid's cells (plan: Light grid for ReSTIR candidates; the design notes, step 5): nested grids
// around the camera, a clipmap. Cascade c has `dims` cells of side cellSize · 2^c, placed so the camera's cell is in the
// middle, snapped to whole cells, so cells stay put while the camera moves within one. A point belongs to the finest
// cascade that holds it: small cells near the camera, where surfaces fill the screen, larger ones further out. Cells are
// numbered cascade by cascade, x fastest. The marking pass, the build and ReSTIR's candidates all map points to cells
// here, so they agree on which cell a surface belongs to. Plain values rather than shared/Realtime.h's GpuLightGrid,
// whose struct lives in the modules that include that header.
// Source: Boksansky, Jukarainen and Wyman, "Rendering Many Lights with Grid-Based Reservoirs", Ray Tracing Gems II
// (2021), chapter 23 (a scrolling clipmap around the camera); RTXDI's ReGIR onion layout (cells growing with distance
// from the camera; read for structure only, decision 0030).
//
// Lookups are jittered (decision 0036): each pixel reads the cell its point lands in after a random offset of up to half
// `jitter` cells along each axis, drawn per pixel and frame, so a cell's pool is shared by pixels scattered over a
// jittered region instead of a box with hard edges, and the cell-sized blotches that flickered every frame become fine
// grain. The marking pass and the candidates draw the same offset (lightGridJitter), so the cells marked are the cells
// read. It stays unbiased: given the offset, a hash independent of the samples, a pixel draws from one cell with that
// cell's exact probabilities, the BSDF candidate's MIS weight asks for the same cell, and every cell's importance is
// taken for a receiver anywhere a jittered point can come from (lightGridCellRadius).
// Source: Boksansky, Jukarainen and Wyman, "Rendering Many Lights with Grid-Based Reservoirs", Ray Tracing Gems II
// (2021), chapter 23 (jittered cell lookups, to hide the cells' boundaries).

import core.Hash;

static const uint kNoLightGridCell = 0xFFFFFFFFu;

float lightGridCascadeCellSize(float cellSize, uint cascade) {
    return cellSize * float(1u << cascade);
}

float3 lightGridCascadeOrigin(float3 camera, float size, uint3 dims) {
    return (floor(camera / size) - float3(dims / 2)) * size;
}

// The cell a pixel reads for `position`: the finest cascade that holds the point, and in it the cell the point lands in
// after `offset` (in cells, each component within half the jitter of zero), clamped to the cascade. kNoLightGridCell
// outside every cascade (or for a position that isn't finite).
uint lightGridCell(float3 camera, float cellSize, uint3 dims, uint cascades, float3 position, float3 offset) {
    const uint perCascade = dims.x * dims.y * dims.z;
    for (uint cascade = 0; cascade < cascades; ++cascade) {
        const float size = lightGridCascadeCellSize(cellSize, cascade);
        const float3 local = (position - lightGridCascadeOrigin(camera, size, dims)) / size;
        if (all(local >= 0.0) && all(local < float3(dims))) {
            const uint3 cell = min(uint3(max(local + offset, float3(0.0))), dims - 1);
            return cascade * perCascade + (cell.z * dims.y + cell.y) * dims.x + cell.x;
        }
    }
    return kNoLightGridCell;
}

// A pixel's lookup offset this frame, in cells: uniform in [-jitter / 2, jitter / 2) along each axis, from a hash of the
// pixel, the frame and the run's seed, so the marking pass and the candidates draw the same one.
float3 lightGridJitter(uint pixelIndex, uint frameIndex, uint seed, float jitter) {
    const uint hash = pcgHash(pixelIndex ^ pcgHash(frameIndex ^ pcgHash(seed ^ 0x4A495454u)));
    const float3 u = float3(hashToUnitFloat(hash), hashToUnitFloat(pcgHash(hash ^ 0x9E3779B9u)),
                            hashToUnitFloat(pcgHash(hash ^ 0x7F4A7C15u)));
    return (u - 0.5) * jitter;
}

uint lightGridCellCascade(uint3 dims, uint cell) {
    return cell / (dims.x * dims.y * dims.z);
}

float3 lightGridCellCenter(float3 camera, float cellSize, uint3 dims, uint cell) {
    const uint cascade = lightGridCellCascade(dims, cell);
    const uint local = cell - cascade * dims.x * dims.y * dims.z;
    const uint3 coords = uint3(local % dims.x, (local / dims.x) % dims.y, local / (dims.x * dims.y));
    const float size = lightGridCascadeCellSize(cellSize, cascade);
    return lightGridCascadeOrigin(camera, size, dims) + (float3(coords) + 0.5) * size;
}

// A ball around a cell's center that holds every point that can read the cell: the cell's half diagonal for the
// cell's own points, grown by the farthest a jittered lookup moves a point (`jitter` cells, at most half of it along
// each axis, so half the diagonal of a cell scaled by the jitter), and by 1% so a point that rounding put in this cell
// from just outside its bounds is still inside. Clamping a jittered point to its cascade only moves it closer.
float lightGridCellRadius(float cellSize, uint3 dims, uint cell, float jitter) {
    return 0.8660254 * 1.01 * (1.0 + jitter) * lightGridCascadeCellSize(cellSize, lightGridCellCascade(dims, cell));
}
