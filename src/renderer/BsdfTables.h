#pragma once

// The BSDF lookup tables on the host (decision 0014; shared/BsdfTables.h has the layout): the versioned file
// tools/lutgen writes and every user reads, the same interpolation bsdf.Tables does (in double, for tests and the
// generator), and the hash of the shader sources the tables were generated from, which catches stale tables.

#include "core/Error.h"
#include "rhi/ShaderCompiler.h"
#include "rhi/Vulkan.h"
#include "shared/BsdfTables.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace vcpt::renderer {

// The generator's defaults, measured in step 4 (M3 design note): with the warped μ axis these keep the interpolation
// error near 0.008 below μ = 0.05 and near 0.002 elsewhere. The IOR range is decision 0015's: the BSDF clamps IOR into
// it, since below 1.25 Fresnel's grazing peak collapses faster than any table can follow.
struct BsdfTableAxes {
    uint32_t muCount = 64;
    uint32_t roughnessCount = 48;
    uint32_t etaCount = 24;
    float etaMin = 1.25F;
    float etaMax = 3.0F;
    float muWarpMin = 0.05F; // c_min of the warped μ axis (shared/BsdfTables.h)
};

// ε_LUT is recorded per band of μ: [0, 0.05), [0.05, 0.2) and [0.2, 1]. Grazing directions are where tables struggle,
// and one global value would be the grazing one everywhere.
inline constexpr std::array<double, 2> kToleranceBandEdges = {0.05, 0.2};

// How the tables were made, and how far to trust them (decision 0014, "Consequences").
struct BsdfTableRecord {
    uint32_t strata = 0;     // per axis of each entry's jittered sample grid
    uint32_t replicates = 0; // independent jitters per entry
    float worstStandardError = 0.0F;
    float worstInterpolationError = 0.0F; // |direct − interpolated| at grid midpoints, the worst over every table
    // ε_LUT per μ band (kToleranceBandEdges): the band's worst interpolation error plus 4 worstStandardError.
    std::array<float, 3> tolerance{};
    // The same for the glass tables alone (M10 step 2), whose rows from inside jump at the critical angle: a separate
    // ε_LUT, so they don't widen the reflection tables' (format version 3).
    std::array<float, 3> glassTolerance{};
    // The anisotropic energy table's (M10 step 6; format version 4).
    std::array<float, 3> anisotropicTolerance{};
    uint64_t sourceHash = 0; // bsdfTableSourceHash() of the generator's sources

    // ε_LUT for a check at this μ.
    float toleranceAt(double mu) const;
    float glassToleranceAt(double mu) const;
    float anisotropicToleranceAt(double mu) const;
};

class BsdfTables {
public:
    BsdfTables() = default;
    BsdfTables(const BsdfTableAxes& axes, const BsdfTableRecord& record, std::vector<float> values);

    // The number of floats the layout needs for these axes.
    static size_t valueCount(const BsdfTableAxes& axes);

    const BsdfTableAxes& axes() const { return m_axes; }
    const BsdfTableRecord& record() const { return m_record; }
    void setRecord(const BsdfTableRecord& record) { m_record = record; }
    std::span<const float> values() const { return m_values; }
    std::span<float> values() { return m_values; }
    // What shaders read: values() followed by the sheen LTC table (shared/BsdfTables.h), which isn't in the file.
    std::vector<float> gpuValues() const;

    // Offsets of each table in values(), as bsdf.Tables computes them.
    size_t energyOffset() const { return 0; }
    size_t energyAverageOffset() const;
    size_t fresnelAverageOffset() const;
    size_t specularOffset() const;
    size_t specularAverageOffset() const;
    // The glass tables (M10 step 2): E_glass[side][η][r][μ], the single-scattering rough dielectric's energy albedo
    // (reflection and transmission) seen from outside (side 0, relative IOR η) or from inside (side 1, 1/η), then
    // E_glass,avg[side][η][r].
    size_t glassOffset(uint32_t side) const;
    size_t glassAverageOffset(uint32_t side) const;
    // E_aniso[r_x][r_y][√cos φ][√μ] and its averages (shared/BsdfTables.h; M10 step 6), on fixed axes.
    size_t anisotropyOffset() const;
    size_t anisotropyAverageOffset() const;
    // The table's r, φ and μ at a node, or between nodes at a fractional one.
    static double anisotropyRoughness(double j);
    static double anisotropyPhi(double p);
    static double anisotropyMu(double i);
    // The sheen LTC table in gpuValues(), after the file's tables.
    size_t sheenOffset() const { return valueCount(m_axes); }

    // The axes' node positions: x_i on the warped μ axis, r_j from √kMinAlpha to 1 (α_j = r_j²) and η_k.
    static double minRoughness();
    double axis(uint32_t i) const;
    double roughness(uint32_t j) const;
    double eta(uint32_t k) const;

    // GGX's α for a perceptual roughness: max(r², kMinAlpha).
    static double alphaAtRoughness(double roughness);
    // A row's warp constant for its α, c = max(α, muWarpMin), and the warped μ axis (shared/BsdfTables.h):
    // x = μ(1 + c) / (μ + c), and its inverse.
    double warp(double alpha) const;
    static double axisFromMu(double mu, double c);
    static double muFromAxis(double x, double c);

    // The lookups of bsdf.Tables, in double: linear interpolation, clamped at the ends.
    double energy(double mu, double alpha) const;
    double energyAverage(double alpha) const;
    double fresnelAverage(double eta) const;
    double specular(double mu, double alpha, double eta) const;
    double specularAverage(double alpha, double eta) const;
    double glass(double mu, double alpha, double eta, uint32_t side) const;
    double glassAverage(double alpha, double eta, uint32_t side) const;
    double energyAnisotropic(double mu, double phi, double alphaX, double alphaY) const;
    double energyAnisotropicAverage(double alphaX, double alphaY) const;
    // The sheen LTC's (a, b, R) at cos θo = μ and sheen roughness α, as bsdf.Tables's tableSheen.
    static std::array<double, 3> sheen(double mu, double alpha);

    // 2∫f(μ) μ dμ of a row's interpolant: piecewise linear in the warped axis x through `nodes` at x_i = i / (n − 1),
    // for warp constant c. In closed form, segment by segment.
    static double averageOverMu(std::span<const float> nodes, double c);

    // Fills E_avg from E, E_spec,avg from E_spec, E_glass,avg from E_glass and E_aniso,avg from E_aniso, as exact
    // integrals of their interpolants.
    void computeAverages();

    // The table description shaders read, for these values at `address`.
    shared::GpuBsdfTables describe(VkDeviceAddress address) const;

private:
    double row(size_t offset, uint32_t j, double mu) const;

    BsdfTableAxes m_axes;
    BsdfTableRecord m_record;
    std::vector<float> m_values;
};

Result<BsdfTables> readBsdfTables(const std::filesystem::path& path);
Result<> writeBsdfTables(const std::filesystem::path& path, const BsdfTables& tables);

// The generator's shaders: the module and its entry points.
inline constexpr const char* kBsdfTablesModule = "tools.BsdfTables";
inline constexpr std::array<const char*, 4> kBsdfTablesEntryPoints = {"singleScattering", "fresnelAverage",
                                                                      "glassScattering", "anisotropicScattering"};

// Shader source with each run of comments and white space cut to one space, and none at either end: equal for sources
// that differ in those alone.
std::string codeWithoutComments(std::string_view source);

// FNV-1a 64 over every source file the generator's entry points compile from: each file's path relative to
// `shaderDirectory`, then its code without comments. Tables whose recorded hash differs were generated from other code.
Result<uint64_t> bsdfTableSourceHash(rhi::ShaderCompiler& compiler, const std::filesystem::path& shaderDirectory);

} // namespace vcpt::renderer
