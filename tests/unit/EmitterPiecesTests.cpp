// Emitter pieces (scene/EmitterPieces.h): the division count, and that a triangle's pieces tile it exactly, in the
// order their numbers give, each wound as the triangle is.

#include "scene/EmitterPieces.h"
#include "shared/Scene.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdint>
#include <vector>

using namespace vcpt;

TEST_CASE("emitter divisions keep pieces within the piece size") {
    CHECK(scene::emitterDivisions(3.0F, 0.0F) == 1);  // whole
    CHECK(scene::emitterDivisions(3.0F, -1.0F) == 1); // whole
    CHECK(scene::emitterDivisions(0.4F, 0.5F) == 1);  // already small enough
    CHECK(scene::emitterDivisions(0.5F, 0.5F) == 1);
    CHECK(scene::emitterDivisions(0.51F, 0.5F) == 2);
    CHECK(scene::emitterDivisions(15.5F, 0.5F) == 31);
    CHECK(scene::emitterDivisions(1000.0F, 0.5F) == VCPT_MAX_EMITTER_DIVISIONS);
}

TEST_CASE("a triangle's emitter pieces tile it in order") {
    for (const uint32_t n : {1U, 2U, 3U, 7U, VCPT_MAX_EMITTER_DIVISIONS}) {
        CAPTURE(n);
        const std::vector<scene::EmitterPieceCell> cells = scene::emitterPieceCells(n);
        REQUIRE(cells.size() == size_t{n} * n);
        double area = 0.0;
        for (uint32_t index = 0; index < cells.size(); ++index) {
            const scene::EmitterPieceCell& cell = cells[index];
            CAPTURE(index);
            CHECK(scene::emitterPieceIndex(n, cell) == index);
            CHECK(cell.i + cell.j < (cell.inverted ? n - 1 : n));
            const auto corners = scene::emitterPieceCorners(n, cell);
            // Twice the signed area in (b1, b2): the same sign as the triangle's (0, 0), (1, 0), (0, 1), and 1/n² of
            // it, so the n² pieces cover the triangle's barycentric area 1/2 with no overlap.
            const double cross = (double(corners[1].x - corners[0].x) * double(corners[2].y - corners[0].y)) -
                                 (double(corners[1].y - corners[0].y) * double(corners[2].x - corners[0].x));
            CHECK(cross == doctest::Approx(1.0 / (double(n) * n)).epsilon(1e-5));
            area += 0.5 * cross;
            for (const float2& corner : corners) {
                CHECK(corner.x >= 0.0F);
                CHECK(corner.y >= 0.0F);
                CHECK(corner.x + corner.y <= 1.0F + 1e-6F);
            }
        }
        CHECK(area == doctest::Approx(0.5).epsilon(1e-5));
    }
}

TEST_CASE("an emitter piece's flags name its cell") {
    const scene::EmitterPieceCell cell{.i = 63, .j = 1, .inverted = true};
    const uint32_t flags = scene::emitterPieceFlags(cell) | VCPT_EMITTER_TWO_SIDED;
    CHECK(((flags >> VCPT_EMITTER_CELL_I_SHIFT) & VCPT_EMITTER_CELL_MASK) == 63);
    CHECK(((flags >> VCPT_EMITTER_CELL_J_SHIFT) & VCPT_EMITTER_CELL_MASK) == 1);
    CHECK((flags & VCPT_EMITTER_INVERTED) != 0);
    CHECK((flags & VCPT_EMITTER_TWO_SIDED) != 0);
}
