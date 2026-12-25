#include "scene/EmitterPieces.h"

#include "shared/Scene.h"

#include <algorithm>
#include <cmath>

namespace vcpt::scene {

uint32_t emitterDivisions(float longestEdge, float pieceSize) {
    if (!(pieceSize > 0.0F) || !(longestEdge > pieceSize)) {
        return 1;
    }
    const float divisions = std::ceil(longestEdge / pieceSize);
    return divisions >= static_cast<float>(VCPT_MAX_EMITTER_DIVISIONS) ? VCPT_MAX_EMITTER_DIVISIONS
                                                                       : static_cast<uint32_t>(divisions);
}

uint32_t emitterPieceIndex(uint32_t n, const EmitterPieceCell& cell) {
    const uint32_t before = cell.j * (cell.j == 0 ? 0 : cell.j - 1) / 2; // rows before j shrink by one cell each
    return cell.inverted ? (n * (n + 1) / 2) + (cell.j * (n - 1)) - before + cell.i : (cell.j * n) - before + cell.i;
}

std::vector<EmitterPieceCell> emitterPieceCells(uint32_t n) {
    std::vector<EmitterPieceCell> cells;
    cells.reserve(size_t{n} * n);
    for (const bool inverted : {false, true}) {
        const uint32_t rowLength = inverted ? n - 1 : n;
        for (uint32_t j = 0; j < rowLength; ++j) {
            for (uint32_t i = 0; i + j < rowLength; ++i) {
                cells.push_back({.i = i, .j = j, .inverted = inverted});
            }
        }
    }
    return cells;
}

std::array<float2, 3> emitterPieceCorners(uint32_t n, const EmitterPieceCell& cell) {
    const auto scale = 1.0F / static_cast<float>(n);
    const auto i = static_cast<float>(cell.i);
    const auto j = static_cast<float>(cell.j);
    if (cell.inverted) {
        return {float2{i + 1.0F, j} * scale, float2{i + 1.0F, j + 1.0F} * scale, float2{i, j + 1.0F} * scale};
    }
    return {float2{i, j} * scale, float2{i + 1.0F, j} * scale, float2{i, j + 1.0F} * scale};
}

uint32_t emitterPieceFlags(const EmitterPieceCell& cell) {
    return (cell.inverted ? VCPT_EMITTER_INVERTED : 0U) | (cell.i << VCPT_EMITTER_CELL_I_SHIFT) |
           (cell.j << VCPT_EMITTER_CELL_J_SHIFT);
}

} // namespace vcpt::scene
