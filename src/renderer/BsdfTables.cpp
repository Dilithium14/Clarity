#include "renderer/BsdfTables.h"

#include "core/Files.h"
#include "scene/Package.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <numbers>
#include <string>
#include <utility>
#include <vcpt_sheen_ltc_table.h>

namespace vcpt::renderer {

namespace {

static_assert(std::endian::native == std::endian::little, "the table file is little-endian");

constexpr std::array<char, 8> kMagic = {'V', 'C', 'P', 'T', 'B', 'S', 'D', 'F'};
// Bump when the layout or the meaning of any value changes.
// Version 2: the roughness axis starts at √kMinAlpha. Version 3: the glass tables and their ε_LUT (M10 step 2).
// Version 4: the anisotropic energy table and its ε_LUT (M10 step 6).
constexpr uint32_t kFormatVersion = 4;

struct FileHeader {
    std::array<char, 8> magic{};
    uint32_t version = 0;
    uint32_t muCount = 0;
    uint32_t roughnessCount = 0;
    uint32_t etaCount = 0;
    float etaMin = 0.0F;
    float etaMax = 0.0F;
    uint32_t strata = 0;
    uint32_t replicates = 0;
    float worstStandardError = 0.0F;
    float worstInterpolationError = 0.0F;
    std::array<float, 3> tolerance{};
    float muWarpMin = 0.0F;
    uint64_t sourceHash = 0;
    uint64_t valueCount = 0;
    uint64_t valuesHash = 0; // FNV-1a 64 of the values' bytes
    std::array<float, 3> glassTolerance{};
    std::array<float, 3> anisotropicTolerance{};
};
static_assert(sizeof(FileHeader) == 112);

constexpr size_t kAnisotropyPairs = size_t{VCPT_ANISOTROPY_ROUGHNESS} * VCPT_ANISOTROPY_ROUGHNESS;
constexpr size_t kAnisotropyViews = size_t{VCPT_ANISOTROPY_PHI} * VCPT_ANISOTROPY_MU;

struct Axis {
    size_t index = 0;
    double weight = 0.0;
};

Axis axisPosition(double value, double low, double high, uint32_t count) {
    const double x = std::clamp((value - low) / (high - low), 0.0, 1.0) * (count - 1);
    Axis axis{.index = std::min(static_cast<size_t>(x), size_t{count} - 2)};
    axis.weight = x - static_cast<double>(axis.index);
    return axis;
}

double lerp(double a, double b, double t) {
    return a + ((b - a) * t);
}

// GGX's α floor, bsdf.Ggx kMinAlpha.
constexpr double kMinAlpha = 0.002;

} // namespace

float BsdfTableRecord::toleranceAt(double mu) const {
    if (mu < kToleranceBandEdges[0]) {
        return tolerance[0];
    }
    return mu < kToleranceBandEdges[1] ? tolerance[1] : tolerance[2];
}

float BsdfTableRecord::glassToleranceAt(double mu) const {
    if (mu < kToleranceBandEdges[0]) {
        return glassTolerance[0];
    }
    return mu < kToleranceBandEdges[1] ? glassTolerance[1] : glassTolerance[2];
}

float BsdfTableRecord::anisotropicToleranceAt(double mu) const {
    if (mu < kToleranceBandEdges[0]) {
        return anisotropicTolerance[0];
    }
    return mu < kToleranceBandEdges[1] ? anisotropicTolerance[1] : anisotropicTolerance[2];
}

BsdfTables::BsdfTables(const BsdfTableAxes& axes, const BsdfTableRecord& record, std::vector<float> values)
    : m_axes(axes)
    , m_record(record)
    , m_values(std::move(values)) {}

size_t BsdfTables::valueCount(const BsdfTableAxes& axes) {
    const size_t mu = axes.muCount;
    const size_t r = axes.roughnessCount;
    const size_t eta = axes.etaCount;
    return (r * mu) + r + eta + (eta * r * mu) + (eta * r) + (2 * eta * r * mu) + (2 * eta * r) +
           (kAnisotropyPairs * kAnisotropyViews) + kAnisotropyPairs;
}

size_t BsdfTables::energyAverageOffset() const {
    return size_t{m_axes.roughnessCount} * m_axes.muCount;
}

size_t BsdfTables::fresnelAverageOffset() const {
    return energyAverageOffset() + m_axes.roughnessCount;
}

size_t BsdfTables::specularOffset() const {
    return fresnelAverageOffset() + m_axes.etaCount;
}

size_t BsdfTables::specularAverageOffset() const {
    return specularOffset() + (size_t{m_axes.etaCount} * m_axes.roughnessCount * m_axes.muCount);
}

size_t BsdfTables::glassOffset(uint32_t side) const {
    return specularAverageOffset() + (size_t{m_axes.etaCount} * m_axes.roughnessCount) +
           (size_t{side} * m_axes.etaCount * m_axes.roughnessCount * m_axes.muCount);
}

size_t BsdfTables::glassAverageOffset(uint32_t side) const {
    return glassOffset(2) + (size_t{side} * m_axes.etaCount * m_axes.roughnessCount);
}

size_t BsdfTables::anisotropyOffset() const {
    return glassAverageOffset(2);
}

size_t BsdfTables::anisotropyAverageOffset() const {
    return anisotropyOffset() + (kAnisotropyPairs * kAnisotropyViews);
}

double BsdfTables::anisotropyRoughness(double j) {
    return minRoughness() + ((1.0 - minRoughness()) * j / (VCPT_ANISOTROPY_ROUGHNESS - 1));
}

double BsdfTables::anisotropyPhi(double p) {
    const double t = p / (VCPT_ANISOTROPY_PHI - 1);
    return std::acos(t * t);
}

double BsdfTables::anisotropyMu(double i) {
    const double x = i / (VCPT_ANISOTROPY_MU - 1);
    return x * x;
}

static_assert(ltc_sheen::kResolution == VCPT_SHEEN_LTC_RESOLUTION);

std::vector<float> BsdfTables::gpuValues() const {
    const std::span<const float> sheen = ltc_sheen::volumeTable();
    std::vector<float> values;
    values.reserve(m_values.size() + sheen.size());
    values.insert(values.end(), m_values.begin(), m_values.end());
    values.insert(values.end(), sheen.begin(), sheen.end());
    return values;
}

std::array<double, 3> BsdfTables::sheen(double mu, double alpha) {
    const std::span<const float> table = ltc_sheen::volumeTable();
    constexpr size_t kCount = ltc_sheen::kResolution;
    const auto position = [](double value) {
        const double x = std::clamp(value, 0.0, 1.0) * static_cast<double>(kCount - 1);
        const size_t index = std::min(static_cast<size_t>(x), kCount - 2);
        return std::pair{index, x - static_cast<double>(index)};
    };
    const auto [row, rowWeight] = position(alpha);
    const auto [column, columnWeight] = position(mu);
    std::array<double, 3> result{};
    for (size_t k = 0; k < 3; ++k) {
        const auto at = [&](size_t r, size_t c) {
            return static_cast<double>(table[(((r * kCount) + c) * 3) + k]);
        };
        const double low = std::lerp(at(row, column), at(row, column + 1), columnWeight);
        const double high = std::lerp(at(row + 1, column), at(row + 1, column + 1), columnWeight);
        result[k] = std::lerp(low, high, rowWeight);
    }
    return result;
}

double BsdfTables::axis(uint32_t i) const {
    return static_cast<double>(i) / (m_axes.muCount - 1);
}

double BsdfTables::alphaAtRoughness(double roughness) {
    return std::max(roughness * roughness, kMinAlpha);
}

double BsdfTables::warp(double alpha) const {
    return std::max(alpha, double{m_axes.muWarpMin});
}

double BsdfTables::axisFromMu(double mu, double c) {
    mu = std::clamp(mu, 0.0, 1.0);
    return mu * (1.0 + c) / (mu + c);
}

double BsdfTables::muFromAxis(double x, double c) {
    return x * c / (1.0 + c - x);
}

double BsdfTables::minRoughness() {
    return std::sqrt(kMinAlpha);
}

double BsdfTables::roughness(uint32_t j) const {
    return minRoughness() + ((1.0 - minRoughness()) * static_cast<double>(j) / (m_axes.roughnessCount - 1));
}

double BsdfTables::eta(uint32_t k) const {
    return m_axes.etaMin + ((m_axes.etaMax - m_axes.etaMin) * static_cast<double>(k) / (m_axes.etaCount - 1));
}

// One row of a [r][x] block at `offset`, at μ: the row's own warp places μ on its axis.
double BsdfTables::row(size_t offset, uint32_t j, double mu) const {
    const Axis m = axisPosition(axisFromMu(mu, warp(alphaAtRoughness(roughness(j)))), 0.0, 1.0, m_axes.muCount);
    const size_t at = offset + (size_t{j} * m_axes.muCount) + m.index;
    return lerp(m_values[at], m_values[at + 1], m.weight);
}

double BsdfTables::energy(double mu, double alpha) const {
    const Axis r = axisPosition(std::sqrt(alpha), minRoughness(), 1.0, m_axes.roughnessCount);
    const auto j = static_cast<uint32_t>(r.index);
    return lerp(row(energyOffset(), j, mu), row(energyOffset(), j + 1, mu), r.weight);
}

double BsdfTables::energyAverage(double alpha) const {
    const Axis r = axisPosition(std::sqrt(alpha), minRoughness(), 1.0, m_axes.roughnessCount);
    const size_t at = energyAverageOffset() + r.index;
    return lerp(m_values[at], m_values[at + 1], r.weight);
}

double BsdfTables::fresnelAverage(double eta) const {
    const Axis e = axisPosition(eta, m_axes.etaMin, m_axes.etaMax, m_axes.etaCount);
    const size_t at = fresnelAverageOffset() + e.index;
    return lerp(m_values[at], m_values[at + 1], e.weight);
}

double BsdfTables::specular(double mu, double alpha, double eta) const {
    const Axis r = axisPosition(std::sqrt(alpha), minRoughness(), 1.0, m_axes.roughnessCount);
    const Axis e = axisPosition(eta, m_axes.etaMin, m_axes.etaMax, m_axes.etaCount);
    const auto j = static_cast<uint32_t>(r.index);
    const auto slice = [&](size_t k) {
        const size_t offset = specularOffset() + (k * m_axes.roughnessCount * m_axes.muCount);
        return lerp(row(offset, j, mu), row(offset, j + 1, mu), r.weight);
    };
    return lerp(slice(e.index), slice(e.index + 1), e.weight);
}

double BsdfTables::specularAverage(double alpha, double eta) const {
    const Axis r = axisPosition(std::sqrt(alpha), minRoughness(), 1.0, m_axes.roughnessCount);
    const Axis e = axisPosition(eta, m_axes.etaMin, m_axes.etaMax, m_axes.etaCount);
    const auto at = [&](size_t k, size_t j) {
        return double{m_values[specularAverageOffset() + (k * m_axes.roughnessCount) + j]};
    };
    return lerp(lerp(at(e.index, r.index), at(e.index, r.index + 1), r.weight),
                lerp(at(e.index + 1, r.index), at(e.index + 1, r.index + 1), r.weight), e.weight);
}

double BsdfTables::glass(double mu, double alpha, double eta, uint32_t side) const {
    const Axis r = axisPosition(std::sqrt(alpha), minRoughness(), 1.0, m_axes.roughnessCount);
    const Axis e = axisPosition(eta, m_axes.etaMin, m_axes.etaMax, m_axes.etaCount);
    const auto j = static_cast<uint32_t>(r.index);
    const auto slice = [&](size_t k) {
        const size_t offset = glassOffset(side) + (k * m_axes.roughnessCount * m_axes.muCount);
        return lerp(row(offset, j, mu), row(offset, j + 1, mu), r.weight);
    };
    return lerp(slice(e.index), slice(e.index + 1), e.weight);
}

double BsdfTables::glassAverage(double alpha, double eta, uint32_t side) const {
    const Axis r = axisPosition(std::sqrt(alpha), minRoughness(), 1.0, m_axes.roughnessCount);
    const Axis e = axisPosition(eta, m_axes.etaMin, m_axes.etaMax, m_axes.etaCount);
    const auto at = [&](size_t k, size_t j) {
        return double{m_values[glassAverageOffset(side) + (k * m_axes.roughnessCount) + j]};
    };
    return lerp(lerp(at(e.index, r.index), at(e.index, r.index + 1), r.weight),
                lerp(at(e.index + 1, r.index), at(e.index + 1, r.index + 1), r.weight), e.weight);
}

double BsdfTables::energyAnisotropic(double mu, double phi, double alphaX, double alphaY) const {
    const std::array<Axis, 4> axes = {
        axisPosition(std::sqrt(alphaX), minRoughness(), 1.0, VCPT_ANISOTROPY_ROUGHNESS),
        axisPosition(std::sqrt(alphaY), minRoughness(), 1.0, VCPT_ANISOTROPY_ROUGHNESS),
        axisPosition(std::sqrt(std::abs(std::cos(phi))), 0.0, 1.0, VCPT_ANISOTROPY_PHI),
        axisPosition(std::sqrt(std::clamp(mu, 0.0, 1.0)), 0.0, 1.0, VCPT_ANISOTROPY_MU),
    };
    constexpr std::array<size_t, 4> kCounts = {VCPT_ANISOTROPY_ROUGHNESS, VCPT_ANISOTROPY_ROUGHNESS,
                                               VCPT_ANISOTROPY_PHI, VCPT_ANISOTROPY_MU};
    double sum = 0.0;
    for (uint32_t corner = 0; corner < 16; ++corner) {
        size_t index = 0;
        double weight = 1.0;
        for (size_t d = 0; d < axes.size(); ++d) {
            const bool upper = ((corner >> d) & 1U) != 0U;
            index = (index * kCounts[d]) + axes[d].index + (upper ? 1 : 0);
            weight *= upper ? axes[d].weight : 1.0 - axes[d].weight;
        }
        sum += weight * double{m_values[anisotropyOffset() + index]};
    }
    return sum;
}

double BsdfTables::energyAnisotropicAverage(double alphaX, double alphaY) const {
    const Axis x = axisPosition(std::sqrt(alphaX), minRoughness(), 1.0, VCPT_ANISOTROPY_ROUGHNESS);
    const Axis y = axisPosition(std::sqrt(alphaY), minRoughness(), 1.0, VCPT_ANISOTROPY_ROUGHNESS);
    const auto at = [&](size_t i, size_t j) {
        return double{m_values[anisotropyAverageOffset() + (i * VCPT_ANISOTROPY_ROUGHNESS) + j]};
    };
    return lerp(lerp(at(x.index, y.index), at(x.index, y.index + 1), y.weight),
                lerp(at(x.index + 1, y.index), at(x.index + 1, y.index + 1), y.weight), x.weight);
}

// Exact, segment by segment. On a segment the interpolant is f = A + B x, with x(μ) = μ(1 + c) / (μ + c), and
// x μ = (1 + c)(μ − c + c² / (μ + c)), so
// ∫ f μ dμ = A (μb² − μa²) / 2 + B (1 + c) [(μb² − μa²) / 2 − c (μb − μa) + c² ln((μb + c) / (μa + c))].
double BsdfTables::averageOverMu(std::span<const float> nodes, double c) {
    const size_t n = nodes.size();
    double sum = 0.0;
    for (size_t i = 0; i + 1 < n; ++i) {
        const double xa = static_cast<double>(i) / static_cast<double>(n - 1);
        const double xb = static_cast<double>(i + 1) / static_cast<double>(n - 1);
        const double ma = muFromAxis(xa, c);
        const double mb = muFromAxis(xb, c);
        const double slope = (double{nodes[i + 1]} - double{nodes[i]}) / (xb - xa);
        const double intercept = double{nodes[i]} - (slope * xa);
        const double squares = 0.5 * ((mb * mb) - (ma * ma));
        sum += (intercept * squares) +
               (slope * (1.0 + c) * (squares - (c * (mb - ma)) + (c * c * std::log((mb + c) / (ma + c)))));
    }
    return 2.0 * sum;
}

void BsdfTables::computeAverages() {
    const size_t mu = m_axes.muCount;
    for (size_t j = 0; j < m_axes.roughnessCount; ++j) {
        m_values[energyAverageOffset() + j] =
            static_cast<float>(averageOverMu(std::span<const float>(m_values).subspan(j * mu, mu),
                                             warp(alphaAtRoughness(roughness(static_cast<uint32_t>(j))))));
    }
    for (size_t k = 0; k < m_axes.etaCount; ++k) {
        for (size_t j = 0; j < m_axes.roughnessCount; ++j) {
            const size_t row = specularOffset() + (((k * m_axes.roughnessCount) + j) * mu);
            m_values[specularAverageOffset() + (k * m_axes.roughnessCount) + j] =
                static_cast<float>(averageOverMu(std::span<const float>(m_values).subspan(row, mu),
                                                 warp(alphaAtRoughness(roughness(static_cast<uint32_t>(j))))));
        }
    }
    // E_aniso: the interpolant is linear in t = √cos φ, so each node's share of the mean over φ is its hat function's
    // (midpoint quadrature over φ, to 1e-8); with x = √μ, 2∫f μ dμ = 4∫f x³ dx, on a segment f = A + B x: A x⁴ +
    // (4/5) B x⁵ between its ends.
    std::array<double, VCPT_ANISOTROPY_PHI> azimuthWeights{};
    constexpr uint32_t kAzimuthSteps = 1U << 16U;
    for (uint32_t step = 0; step < kAzimuthSteps; ++step) {
        const double phi = 0.5 * std::numbers::pi * (step + 0.5) / kAzimuthSteps;
        const Axis t = axisPosition(std::sqrt(std::cos(phi)), 0.0, 1.0, VCPT_ANISOTROPY_PHI);
        azimuthWeights[t.index] += (1.0 - t.weight) / kAzimuthSteps;
        azimuthWeights[t.index + 1] += t.weight / kAzimuthSteps;
    }
    for (size_t pair = 0; pair < kAnisotropyPairs; ++pair) {
        const auto views =
            std::span<const float>(m_values).subspan(anisotropyOffset() + (pair * kAnisotropyViews), kAnisotropyViews);
        std::array<double, VCPT_ANISOTROPY_MU> rows{};
        for (size_t p = 0; p < VCPT_ANISOTROPY_PHI; ++p) {
            for (size_t i = 0; i < rows.size(); ++i) {
                rows[i] += azimuthWeights[p] * double{views[(p * VCPT_ANISOTROPY_MU) + i]};
            }
        }
        double sum = 0.0;
        for (size_t i = 0; i + 1 < rows.size(); ++i) {
            const double xa = static_cast<double>(i) / (VCPT_ANISOTROPY_MU - 1);
            const double xb = static_cast<double>(i + 1) / (VCPT_ANISOTROPY_MU - 1);
            const double slope = (rows[i + 1] - rows[i]) / (xb - xa);
            const double intercept = rows[i] - (slope * xa);
            sum +=
                (intercept * (std::pow(xb, 4) - std::pow(xa, 4))) + (0.8 * slope * (std::pow(xb, 5) - std::pow(xa, 5)));
        }
        m_values[anisotropyAverageOffset() + pair] = static_cast<float>(sum);
    }
    for (uint32_t side = 0; side < 2; ++side) {
        for (size_t k = 0; k < m_axes.etaCount; ++k) {
            for (size_t j = 0; j < m_axes.roughnessCount; ++j) {
                const size_t row = glassOffset(side) + (((k * m_axes.roughnessCount) + j) * mu);
                m_values[glassAverageOffset(side) + (k * m_axes.roughnessCount) + j] =
                    static_cast<float>(averageOverMu(std::span<const float>(m_values).subspan(row, mu),
                                                     warp(alphaAtRoughness(roughness(static_cast<uint32_t>(j))))));
            }
        }
    }
}

shared::GpuBsdfTables BsdfTables::describe(VkDeviceAddress address) const {
    return {
        .data = address,
        .muCount = m_axes.muCount,
        .roughnessCount = m_axes.roughnessCount,
        .etaCount = m_axes.etaCount,
        .etaMin = m_axes.etaMin,
        .etaMax = m_axes.etaMax,
        .muWarpMin = m_axes.muWarpMin,
    };
}

Result<BsdfTables> readBsdfTables(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return makeError("can't open the BSDF tables '{}'", path.string());
    }
    FileHeader header;
    if (!file.read(reinterpret_cast<char*>(&header), sizeof(header))) {
        return makeError("'{}' is too short for a BSDF table header", path.string());
    }
    if (header.magic != kMagic) {
        return makeError("'{}' isn't a BSDF table file", path.string());
    }
    if (header.version != kFormatVersion) {
        return makeError("'{}' has table format version {}, this build reads {}: regenerate it with vcpt_lutgen",
                         path.string(), header.version, kFormatVersion);
    }
    const BsdfTableAxes axes{.muCount = header.muCount,
                             .roughnessCount = header.roughnessCount,
                             .etaCount = header.etaCount,
                             .etaMin = header.etaMin,
                             .etaMax = header.etaMax,
                             .muWarpMin = header.muWarpMin};
    if (axes.muCount < 2 || axes.roughnessCount < 2 || axes.etaCount < 2 || !(axes.etaMax > axes.etaMin) ||
        header.valueCount != BsdfTables::valueCount(axes)) {
        return makeError("'{}' has inconsistent table axes", path.string());
    }
    std::vector<float> values(header.valueCount);
    if (!file.read(reinterpret_cast<char*>(values.data()),
                   static_cast<std::streamsize>(values.size() * sizeof(float))) ||
        file.peek() != std::ifstream::traits_type::eof()) {
        return makeError("'{}' doesn't hold exactly {} table values", path.string(), header.valueCount);
    }
    if (scene::fnv1a64(std::as_bytes(std::span(values))) != header.valuesHash) {
        return makeError("'{}' fails its checksum", path.string());
    }
    const BsdfTableRecord record{
        .strata = header.strata,
        .replicates = header.replicates,
        .worstStandardError = header.worstStandardError,
        .worstInterpolationError = header.worstInterpolationError,
        .tolerance = header.tolerance,
        .glassTolerance = header.glassTolerance,
        .anisotropicTolerance = header.anisotropicTolerance,
        .sourceHash = header.sourceHash,
    };
    return BsdfTables(axes, record, std::move(values));
}

Result<> writeBsdfTables(const std::filesystem::path& path, const BsdfTables& tables) {
    const BsdfTableAxes& axes = tables.axes();
    const BsdfTableRecord& record = tables.record();
    if (tables.values().size() != BsdfTables::valueCount(axes)) {
        return makeError("BSDF tables hold {} values, their axes need {}", tables.values().size(),
                         BsdfTables::valueCount(axes));
    }
    const FileHeader header{
        .magic = kMagic,
        .version = kFormatVersion,
        .muCount = axes.muCount,
        .roughnessCount = axes.roughnessCount,
        .etaCount = axes.etaCount,
        .etaMin = axes.etaMin,
        .etaMax = axes.etaMax,
        .strata = record.strata,
        .replicates = record.replicates,
        .worstStandardError = record.worstStandardError,
        .worstInterpolationError = record.worstInterpolationError,
        .tolerance = record.tolerance,
        .muWarpMin = axes.muWarpMin,
        .sourceHash = record.sourceHash,
        .valueCount = tables.values().size(),
        .valuesHash = scene::fnv1a64(std::as_bytes(tables.values())),
        .glassTolerance = record.glassTolerance,
        .anisotropicTolerance = record.anisotropicTolerance,
    };
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        return makeError("can't write the BSDF tables '{}'", path.string());
    }
    file.write(reinterpret_cast<const char*>(&header), sizeof(header));
    file.write(reinterpret_cast<const char*>(tables.values().data()),
               static_cast<std::streamsize>(tables.values().size_bytes()));
    if (!file) {
        return makeError("writing the BSDF tables '{}' failed", path.string());
    }
    return {};
}

std::string codeWithoutComments(std::string_view source) {
    std::string code;
    code.reserve(source.size());
    bool gap = false; // white space or a comment since the last character kept
    const auto keep = [&](char c) {
        if (gap && !code.empty()) {
            code.push_back(' ');
        }
        gap = false;
        code.push_back(c);
    };
    for (size_t i = 0; i < source.size(); ++i) {
        const std::string_view rest = source.substr(i);
        if (rest.starts_with("//")) {
            i = std::min(source.find('\n', i), source.size());
            gap = true;
        } else if (rest.starts_with("/*")) {
            const size_t end = source.find("*/", i + 2);
            i = end == std::string_view::npos ? source.size() : end + 1;
            gap = true;
        } else if (source[i] == '"') { // a string literal, as it stands
            keep(source[i]);
            for (++i; i < source.size(); ++i) {
                code.push_back(source[i]);
                if (source[i] == '\\' && i + 1 < source.size()) {
                    code.push_back(source[++i]);
                } else if (source[i] == '"') {
                    break;
                }
            }
        } else if (std::string_view(" \t\r\n").contains(source[i])) {
            gap = true;
        } else {
            keep(source[i]);
        }
    }
    return code;
}

Result<uint64_t> bsdfTableSourceHash(rhi::ShaderCompiler& compiler, const std::filesystem::path& shaderDirectory) {
    std::vector<std::filesystem::path> files;
    for (const char* entryPoint : kBsdfTablesEntryPoints) {
        auto compiled = compiler.compile({.module = kBsdfTablesModule, .entryPoint = entryPoint});
        if (!compiled) {
            return std::unexpected(compiled.error());
        }
        files.insert(files.end(), compiled->dependencies.begin(), compiled->dependencies.end());
    }
    std::vector<std::string> relative;
    relative.reserve(files.size());
    for (const std::filesystem::path& file : files) {
        relative.push_back(std::filesystem::relative(file, shaderDirectory).generic_string());
    }
    std::ranges::sort(relative);
    const auto [first, last] = std::ranges::unique(relative);
    relative.erase(first, last);

    std::vector<std::byte> bytes;
    for (const std::string& name : relative) {
        const std::optional<std::string> read = readFileText(shaderDirectory / name);
        if (!read) {
            return makeError("can't read the shader source '{}'", name);
        }
        const auto append = [&](std::string_view text) {
            const auto* data = reinterpret_cast<const std::byte*>(text.data());
            bytes.insert(bytes.end(), data, data + text.size());
        };
        append(name);
        append(std::string_view("\0", 1));
        append(codeWithoutComments(*read));
    }
    return scene::fnv1a64(bytes);
}

} // namespace vcpt::renderer
