// The checked-in BSDF tables (decision 0014): current with the shader code, internally consistent, matching the
// double-precision reference where it can say anything, and a file format that rejects damage.

#include "common/BsdfReference.h"
#include "renderer/BsdfTables.h"
#include "rhi/ShaderCompiler.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

using namespace vcpt;
using renderer::BsdfTables;

namespace {

std::filesystem::path tablesPath() {
    return std::filesystem::path(VCPT_DATA_DIR) / "luts" / "bsdf_tables.bin";
}

BsdfTables loadTables() {
    auto tables = renderer::readBsdfTables(tablesPath());
    REQUIRE_MESSAGE(tables.has_value(), tables.error().message);
    return std::move(*tables);
}

} // namespace

TEST_CASE("the checked-in BSDF tables were generated from the current shader code") {
    const BsdfTables tables = loadTables();
    auto compiler =
        rhi::ShaderCompiler::create({.shaderDirectory = VCPT_SHADER_DIR, .cacheDirectory = VCPT_SHADER_CACHE});
    REQUIRE_MESSAGE(compiler.has_value(), compiler.error().message);
    const auto hash = renderer::bsdfTableSourceHash(**compiler, VCPT_SHADER_DIR);
    REQUIRE_MESSAGE(hash.has_value(), hash.error().message);
    CHECK_MESSAGE(*hash == tables.record().sourceHash,
                  "the BSDF code the tables integrate has changed: regenerate data/luts/bsdf_tables.bin with "
                  "vcpt_lutgen (see data/luts/README.md)");
}

TEST_CASE("the BSDF tables' source hash sees code, not comments or layout") {
    using renderer::codeWithoutComments;
    const std::string code = codeWithoutComments("float a = 1.0;\nfloat b = a / 2.0;\n");
    CHECK(code == "float a = 1.0; float b = a / 2.0;");
    CHECK(codeWithoutComments("// one\r\n// two\r\nfloat a = 1.0; // why\r\n\r\n\tfloat b /* half */ = a / 2.0;") ==
          code);
    CHECK(codeWithoutComments("float a = 1.0;\nfloat b = a / 3.0;\n") != code);
    // A string's slashes and spaces are code, and a comment without an end runs to the file's.
    CHECK(codeWithoutComments("import \"a//b  c\\\"\"; // d") == "import \"a//b  c\\\"\";");
    CHECK(codeWithoutComments("a /* b") == "a");
    CHECK(codeWithoutComments("a // b") == "a");
}

TEST_CASE("the BSDF tables are consistent and plausible") {
    const BsdfTables tables = loadTables();
    const renderer::BsdfTableAxes& axes = tables.axes();
    for (const float value : tables.values()) {
        REQUIRE(std::isfinite(value));
        CHECK(value >= 0.0F);
        CHECK(value <= 1.0F + 1e-6F);
    }
    // The averages are the exact integrals of the interpolated rows, so compensation and layering balance exactly.
    for (uint32_t j = 0; j < axes.roughnessCount; ++j) {
        const auto row = tables.values().subspan(tables.energyOffset() + (size_t{j} * axes.muCount), axes.muCount);
        CHECK(tables.values()[tables.energyAverageOffset() + j] ==
              doctest::Approx(
                  BsdfTables::averageOverMu(row, tables.warp(BsdfTables::alphaAtRoughness(tables.roughness(j)))))
                  .epsilon(1e-6));
    }
    for (uint32_t k = 0; k < axes.etaCount; ++k) {
        for (uint32_t j = 0; j < axes.roughnessCount; ++j) {
            const size_t start = tables.specularOffset() + (((size_t{k} * axes.roughnessCount) + j) * axes.muCount);
            CHECK(tables.values()[tables.specularAverageOffset() + (size_t{k} * axes.roughnessCount) + j] ==
                  doctest::Approx(
                      BsdfTables::averageOverMu(tables.values().subspan(start, axes.muCount),
                                                tables.warp(BsdfTables::alphaAtRoughness(tables.roughness(j)))))
                      .epsilon(1e-6));
        }
    }
    for (uint32_t side = 0; side < 2; ++side) {
        for (uint32_t k = 0; k < axes.etaCount; ++k) {
            for (uint32_t j = 0; j < axes.roughnessCount; ++j) {
                const size_t start =
                    tables.glassOffset(side) + (((size_t{k} * axes.roughnessCount) + j) * axes.muCount);
                CHECK(tables.values()[tables.glassAverageOffset(side) + (size_t{k} * axes.roughnessCount) + j] ==
                      doctest::Approx(
                          BsdfTables::averageOverMu(tables.values().subspan(start, axes.muCount),
                                                    tables.warp(BsdfTables::alphaAtRoughness(tables.roughness(j)))))
                          .epsilon(1e-6));
            }
        }
    }
    // The anisotropic table follows the glass tables and ends the file with its averages.
    CHECK(tables.glassAverageOffset(1) + (size_t{axes.etaCount} * axes.roughnessCount) == tables.anisotropyOffset());
    CHECK(tables.anisotropyAverageOffset() + (size_t{VCPT_ANISOTROPY_ROUGHNESS} * VCPT_ANISOTROPY_ROUGHNESS) ==
          tables.values().size());
    // With equal alphas it holds the isotropic lobe's energy, within both tables' tolerances, at every azimuth.
    for (const double roughness : {0.2, 0.5, 0.8}) {
        for (const double mu : {0.1, 0.3, 0.6, 1.0}) {
            for (const double phi : {0.0, 0.6, 1.5}) {
                const double alpha = BsdfTables::alphaAtRoughness(roughness);
                CHECK(std::abs(tables.energyAnisotropic(mu, phi, alpha, alpha) - tables.energy(mu, alpha)) <=
                      tables.record().anisotropicToleranceAt(mu) + tables.record().toleranceAt(mu));
            }
        }
        const double alpha = BsdfTables::alphaAtRoughness(roughness);
        CHECK(tables.energyAnisotropicAverage(alpha, alpha) ==
              doctest::Approx(tables.energyAverage(alpha)).epsilon(0.004));
    }
    // F_avg against the reference Fresnel, integrated in double.
    for (uint32_t k = 0; k < axes.etaCount; ++k) {
        const double eta = tables.eta(k);
        const double average = test::reference::integrate(
            [&](double mu) { return 2.0 * test::reference::fresnelDielectric(mu, eta) * mu; }, 0.0, 1.0, 1e-12);
        CHECK(tables.values()[tables.fresnelAverageOffset() + k] == doctest::Approx(average).epsilon(1e-5));
    }
    // At the α floor GGX is a mirror that keeps everything away from grazing, and the dielectric layer reflects
    // about its Fresnel reflectance head on: 4% for glass, plus the little its compensation adds.
    for (const double mu : {0.3, 0.6, 1.0}) {
        CHECK(tables.energy(mu, 0.002) == doctest::Approx(1.0).epsilon(1e-3));
    }
    CHECK(tables.specular(1.0, 0.002, 1.5) == doctest::Approx(0.04).epsilon(0.02));
    CHECK(tables.axes().etaMin == 1.25F); // decision 0015
    // Rougher surfaces lose more energy to multiple scattering.
    CHECK(tables.energyAverage(1.0) < tables.energyAverage(0.25));
    CHECK(tables.energyAverage(0.25) < tables.energyAverage(0.002));
    // ε_LUT is recorded per band of μ, and small enough to be useful.
    for (const float tolerance : tables.record().tolerance) {
        CHECK(tolerance > 0.0F);
        CHECK(tolerance < 0.02F);
    }
    CHECK(tables.record().toleranceAt(0.01) == tables.record().tolerance[0]);
    CHECK(tables.record().toleranceAt(0.5) == tables.record().tolerance[2]);
}

TEST_CASE("BSDF table files round trip, and damaged ones are rejected") {
    const renderer::BsdfTableAxes axes{
        .muCount = 4, .roughnessCount = 3, .etaCount = 2, .etaMin = 1.0F, .etaMax = 2.0F};
    std::vector<float> values(BsdfTables::valueCount(axes));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i) / static_cast<float>(values.size());
    }
    const BsdfTables tables(
        axes, {.strata = 16, .replicates = 4, .tolerance = {0.003F, 0.002F, 0.001F}, .sourceHash = 42}, values);
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "vcpt_bsdf_tables_test.bin";
    REQUIRE(renderer::writeBsdfTables(path, tables).has_value());
    auto read = renderer::readBsdfTables(path);
    REQUIRE_MESSAGE(read.has_value(), read.error().message);
    CHECK(read->record().sourceHash == 42);
    CHECK(read->record().strata == 16);
    CHECK(read->axes().muCount == 4);
    CHECK(std::ranges::equal(read->values(), values));

    // One flipped byte in the values (past the 104-byte header, format version 3) fails the checksum.
    {
        std::fstream file(path, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(116);
        file.put('\x7F');
    }
    auto damaged = renderer::readBsdfTables(path);
    REQUIRE_FALSE(damaged.has_value());
    CHECK(damaged.error().message.find("checksum") != std::string::npos);
    std::filesystem::remove(path);
    CHECK_FALSE(renderer::readBsdfTables(path).has_value());
}

TEST_CASE("table rows interpolate linearly on their warped axis and average exactly") {
    const renderer::BsdfTableAxes axes{
        .muCount = 9, .roughnessCount = 2, .etaCount = 2, .etaMin = 1.0F, .etaMax = 3.0F};
    std::vector<float> values(BsdfTables::valueCount(axes), 0.0F);
    BsdfTables tables(axes, {}, values);
    // The warp and its inverse agree, and pin the ends.
    for (const double alpha : {0.002, 0.3, 1.0}) {
        CHECK(BsdfTables::axisFromMu(0.0, alpha) == 0.0);
        CHECK(BsdfTables::axisFromMu(1.0, alpha) == doctest::Approx(1.0).epsilon(1e-15));
        CHECK(BsdfTables::axisFromMu(BsdfTables::muFromAxis(0.37, alpha), alpha) ==
              doctest::Approx(0.37).epsilon(1e-14));
        // The shadowing transition, μ = α, sits near the middle of every row.
        CHECK(BsdfTables::axisFromMu(alpha, alpha) == doctest::Approx(0.5 * (1.0 + alpha)).epsilon(1e-14));
    }
    // Row 1 (r = 1, α = 1) holds its own axis coordinate x_i: lookups there return x(μ) exactly.
    for (uint32_t i = 0; i < axes.muCount; ++i) {
        tables.values()[tables.energyOffset() + axes.muCount + i] = static_cast<float>(tables.axis(i));
    }
    for (const double mu : {0.0, 0.1, 0.42, 0.9, 1.0}) {
        CHECK(tables.energy(mu, 1.0) == doctest::Approx(BsdfTables::axisFromMu(mu, 1.0)).epsilon(1e-6));
    }
    CHECK(tables.energy(1.5, 1.0) == doctest::Approx(1.0)); // clamped
    // A row of arbitrary values: the closed form against adaptive quadrature of the same interpolant, segment by
    // segment.
    const std::vector<float> row = {0.1F, 0.9F, 0.4F, 0.75F, 0.2F, 1.0F, 0.0F, 0.6F, 0.3F};
    for (const double c : {0.002, 0.05, 0.6}) {
        double expected = 0.0;
        for (size_t i = 0; i + 1 < row.size(); ++i) {
            const double xa = static_cast<double>(i) / 8.0;
            const double xb = static_cast<double>(i + 1) / 8.0;
            expected += test::reference::integrate(
                [&](double mu) {
                    const double t = (BsdfTables::axisFromMu(mu, c) - xa) / (xb - xa);
                    return 2.0 * (row[i] + ((row[i + 1] - row[i]) * t)) * mu;
                },
                BsdfTables::muFromAxis(xa, c), BsdfTables::muFromAxis(xb, c), 1e-14);
        }
        // Both are double; they differ by a few 1e-10 (rounding in the quadrature or the logarithm), far below the
        // tables' float resolution.
        CAPTURE(c);
        CHECK(BsdfTables::averageOverMu(row, c) == doctest::Approx(expected).epsilon(1e-8));
    }
    // A constant row averages to itself at any α: 2∫μ dμ = 1.
    const std::vector<float> constant(9, 1.0F);
    for (const double alpha : {0.002, 0.05, 0.3, 1.0}) {
        CHECK(BsdfTables::averageOverMu(constant, alpha) == doctest::Approx(1.0).epsilon(1e-12));
    }
}

TEST_CASE("the roughness axis puts the α floor exactly on the first row and roughness 1 on the last") {
    // Found by an independent review: with an axis from r = 0, α = kMinAlpha looked up r = √0.002 = 0.0447, between
    // rows, and mixed in 10% of a rougher row, gaining up to 0.5% energy at grazing angles on every near-smooth
    // surface.
    const renderer::BsdfTableAxes axes{.muCount = 3, .roughnessCount = 4, .etaCount = 2};
    std::vector<float> values(BsdfTables::valueCount(axes), 0.0F);
    BsdfTables tables(axes, {}, values);
    for (uint32_t j = 0; j < axes.roughnessCount; ++j) {
        for (uint32_t i = 0; i < axes.muCount; ++i) {
            tables.values()[tables.energyOffset() + (size_t{j} * axes.muCount) + i] = static_cast<float>(j);
        }
    }
    CHECK(BsdfTables::alphaAtRoughness(tables.roughness(0)) == doctest::Approx(0.002).epsilon(1e-12));
    CHECK(tables.roughness(axes.roughnessCount - 1) == doctest::Approx(1.0).epsilon(1e-12));
    for (const double mu : {0.0, 0.01, 0.5, 1.0}) {
        CHECK(tables.energy(mu, 0.002) == doctest::Approx(0.0).epsilon(1e-9));
        CHECK(tables.energy(mu, 1.0) == doctest::Approx(3.0).epsilon(1e-9));
    }
}
