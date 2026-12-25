#pragma once

// Emitter pieces (the design notes, "Emitter pieces"): a large emissive triangle
// divided n times along each edge into the n² triangles of a regular grid in barycentric space, each its own emitter,
// so light selection can tell the parts of a large light apart. The surface, its emission and the integral don't
// change. core.Lights holds the same rules for the shaders (emitterDivisions, emitterPieceIndex, emitterPieceAt,
// emitterPieceCorners); the pieces are listed in the order emitterPieceIndex numbers them.

#include "core/Math.h"

#include <array>
#include <cstdint>
#include <vector>

namespace vcpt::scene {

// One piece: cell (i, j) of the grid, i + j < n, upright ((i, j), (i + 1, j), (i, j + 1) in units of 1/n of the
// triangle's (b1, b2)) or inverted ((i + 1, j), (i + 1, j + 1), (i, j + 1)), which only cells with i + j < n − 1 hold.
struct EmitterPieceCell {
    uint32_t i = 0;
    uint32_t j = 0;
    bool inverted = false;
};

// The divisions per edge that keep every piece's edges at most `pieceSize` long, for a triangle (or a geometry's
// triangles) whose longest edge is `longestEdge`: at least 1, at most VCPT_MAX_EMITTER_DIVISIONS. A `pieceSize` of 0
// or less keeps triangles whole.
uint32_t emitterDivisions(float longestEdge, float pieceSize);

// A piece's number within its triangle: the upright pieces row by row in j, then the inverted ones.
uint32_t emitterPieceIndex(uint32_t n, const EmitterPieceCell& cell);

// A triangle's n² pieces in the order emitterPieceIndex numbers them.
std::vector<EmitterPieceCell> emitterPieceCells(uint32_t n);

// A piece's corners as barycentrics (b1, b2) of its triangle, in its triangle's winding.
std::array<float2, 3> emitterPieceCorners(uint32_t n, const EmitterPieceCell& cell);

// The flags bits that name a piece's cell (VCPT_EMITTER_CELL_*, VCPT_EMITTER_INVERTED), to OR into GpuEmitter::flags.
uint32_t emitterPieceFlags(const EmitterPieceCell& cell);

} // namespace vcpt::scene
