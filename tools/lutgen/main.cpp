// vcpt_lutgen: generates the BSDF lookup tables (decision 0014; the design notes, "The tables").
//
//   vcpt_lutgen output.bin [--strata N] [--replicates N] [--mu N] [--roughness N] [--eta N]
//
// Runs headless on the GPU, with validation on, through the same GGX and Fresnel code the BSDF evaluates:
// 1. E(μ, r): single-scattering albedo with F = 1, per node.
// 2. F_avg(η): the dielectric Fresnel's cosine-weighted average.
// 3. E_spec(μ, r, η): single scattering with exact Fresnel, plus the Kulla-Conty term F_ms (1 − E(μ)), whose albedo
//    is exact given the tables.
// 4. E_avg and E_spec,avg: exact integrals of the interpolated E and E_spec, so compensation and layering balance
//    exactly against what shaders interpolate.
// 5. The same quantities computed directly at every midpoint between nodes, against the interpolated tables: the
//    worst difference per band of μ, plus four times the worst standard error, is ε_LUT for that band: the furnace
//    tests' table tolerance.
// 6. E_aniso(μ, φ, α_x, α_y), the anisotropic lobe's E (M10 step 6), its averages, and its own midpoints and ε_LUT.
// Prints a summary and exits nonzero on any error or validation message.

#include "core/Assert.h"
#include "core/Error.h"
#include "core/Log.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "renderer/BsdfTables.h"
#include "rhi/BindlessSet.h"
#include "rhi/CommandList.h"
#include "rhi/Device.h"
#include "rhi/FrameScheduler.h"
#include "rhi/Instance.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "rhi/ShaderCompiler.h"
#include "shared/BsdfTables.h"
#include "shared/BsdfTablesGenerator.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <format>
#include <memory>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vcpt::tools {

namespace {

using graph::Usage;
using renderer::BsdfTables;

constexpr uint32_t kGroupSize = 64;
// The most threads one dispatch launches: Vulkan's guaranteed group count limit (65,535) times the group size. One
// such batch of 256-sample threads takes well under a second, far from the driver's timeout.
constexpr uint32_t kMaxThreadsPerDispatch = 65535U * kGroupSize;
// Node 0 of the μ axis sits at μ = 0, where the outgoing direction grazes the surface; it's evaluated here instead.
constexpr float kMinCosine = 1e-4F;
constexpr uint32_t kFresnelIntervals = 4096;
// ε_LUT adds this many worst-case standard errors to the worst interpolation error.
constexpr float kStandardErrorsInTolerance = 4.0F;

struct Options {
    std::filesystem::path output;
    uint32_t strata = 256;
    uint32_t replicates = 8;
    renderer::BsdfTableAxes axes;
};

struct Gpu {
    rhi::Instance instance;
    rhi::Device device;
    std::unique_ptr<rhi::FrameScheduler> frames;
    std::unique_ptr<rhi::BindlessSet> bindless;
    std::unique_ptr<rhi::ResourceManager> resources;
    std::unique_ptr<rhi::ShaderCompiler> compiler;
    std::unique_ptr<rhi::PipelineLibrary> pipelines;
    std::unique_ptr<graph::RenderGraph> graph;
};

struct Estimate {
    double mean = 0.0;
    double standardError = 0.0;
};

float alphaAt(double roughness) {
    return static_cast<float>(BsdfTables::alphaAtRoughness(roughness));
}

// Node (i, j)'s μ: the warped axis at row j's α, never below kMinCosine.
float nodeMu(const BsdfTables& tables, uint32_t i, uint32_t j) {
    const double mu =
        BsdfTables::muFromAxis(tables.axis(i), tables.warp(BsdfTables::alphaAtRoughness(tables.roughness(j))));
    return std::max(static_cast<float>(mu), kMinCosine);
}

// The point midway between nodes (i, j) and (i + 1, j + 1) in table coordinates: (μ, α).
std::pair<float, float> midpointMuAlpha(const BsdfTables& tables, uint32_t i, uint32_t j) {
    const double x = 0.5 * (tables.axis(i) + tables.axis(i + 1));
    const double alpha = BsdfTables::alphaAtRoughness(0.5 * (tables.roughness(j) + tables.roughness(j + 1)));
    return {static_cast<float>(BsdfTables::muFromAxis(x, tables.warp(alpha))), static_cast<float>(alpha)};
}

// One frame running `pipeline` over `threads` threads with `params`, writing `output` (Readback memory); waits for it.
template <typename Params>
Result<> runKernel(Gpu& gpu, rhi::PipelineHandle pipeline, const Params& params, uint32_t threads,
                   rhi::BufferHandle input, rhi::BufferHandle output) {
    auto begun = gpu.frames->beginFrame(VkExtent2D{});
    if (!begun) {
        return std::unexpected(begun.error());
    }
    if (!begun->has_value()) {
        return makeError("the frame scheduler skipped a headless frame");
    }
    const rhi::Frame& frame = **begun;
    const graph::BufferRef inputRef = gpu.graph->importBuffer(input);
    const graph::BufferRef outputRef = gpu.graph->importBuffer(output);
    gpu.graph->addPass("bsdf tables", {use(inputRef, Usage::ComputeRead), use(outputRef, Usage::ComputeWrite)},
                       [&](graph::PassContext& context) -> Result<> {
                           return context.commands().dispatch(pipeline, params,
                                                              (threads + kGroupSize - 1) / kGroupSize);
                       });
    gpu.graph->addPass("read back", {use(outputRef, Usage::HostRead)},
                       [](graph::PassContext&) -> Result<> { return {}; });
    if (auto executed = gpu.graph->execute(frame); !executed) {
        return std::unexpected(executed.error());
    }
    if (auto ended = gpu.frames->endFrame(frame); !ended) {
        return std::unexpected(ended.error());
    }
    return gpu.frames->waitIdle();
}

template <typename T>
Result<rhi::BufferHandle> uploadBuffer(Gpu& gpu, std::span<const T> values, const std::string& name) {
    auto handle = gpu.resources->createBuffer(
        {.name = name, .size = std::max<uint64_t>(values.size_bytes(), 16), .memory = rhi::MemoryUsage::Upload});
    if (!handle) {
        return std::unexpected(handle.error());
    }
    const rhi::Buffer& buffer = gpu.resources->buffer(*handle);
    std::memcpy(buffer.mapped, values.data(), values.size_bytes());
    if (auto flushed = gpu.resources->flush(buffer); !flushed) {
        return std::unexpected(flushed.error());
    }
    return *handle;
}

template <typename T>
Result<std::vector<T>> readBuffer(Gpu& gpu, rhi::BufferHandle handle, size_t count) {
    const rhi::Buffer& buffer = gpu.resources->buffer(handle);
    if (auto invalidated = gpu.resources->invalidate(buffer); !invalidated) {
        return std::unexpected(invalidated.error());
    }
    std::vector<T> values(count);
    std::memcpy(values.data(), buffer.mapped, count * sizeof(T));
    return values;
}

// Single-scattering albedo estimates for (μ, α, η) entries: each replicate is the mean over a jittered
// strata × strata grid, and the replicates' spread gives the standard error of their mean.
Result<std::vector<Estimate>> singleScattering(Gpu& gpu, rhi::PipelineHandle pipeline, std::span<const float4> entries,
                                               const Options& options, uint32_t& seed) {
    const uint32_t threadsPerEntry = options.replicates * options.strata;
    const size_t batchEntries = std::max<size_t>(kMaxThreadsPerDispatch / threadsPerEntry, 1);
    std::vector<Estimate> estimates;
    estimates.reserve(entries.size());
    for (size_t first = 0; first < entries.size(); first += batchEntries) {
        const std::span<const float4> batch = entries.subspan(first, std::min(batchEntries, entries.size() - first));
        const auto threads = static_cast<uint32_t>(batch.size() * threadsPerEntry);
        auto entryBuffer = uploadBuffer(gpu, batch, "lutgen entries");
        if (!entryBuffer) {
            return std::unexpected(entryBuffer.error());
        }
        auto sumBuffer = gpu.resources->createBuffer(
            {.name = "lutgen sums", .size = uint64_t{threads} * sizeof(float), .memory = rhi::MemoryUsage::Readback});
        if (!sumBuffer) {
            return std::unexpected(sumBuffer.error());
        }
        const shared::BsdfTablesParams params{
            .entries = gpu.resources->buffer(*entryBuffer).address,
            .sums = gpu.resources->buffer(*sumBuffer).address,
            .entryCount = static_cast<uint32_t>(batch.size()),
            .replicates = options.replicates,
            .strata = options.strata,
            .seed = seed++,
        };
        if (auto ran = runKernel(gpu, pipeline, params, threads, *entryBuffer, *sumBuffer); !ran) {
            return std::unexpected(ran.error());
        }
        auto sums = readBuffer<float>(gpu, *sumBuffer, threads);
        if (!sums) {
            return std::unexpected(sums.error());
        }
        const double samplesPerReplicate = static_cast<double>(options.strata) * options.strata;
        for (size_t e = 0; e < batch.size(); ++e) {
            std::vector<double> means(options.replicates, 0.0);
            for (uint32_t r = 0; r < options.replicates; ++r) {
                for (uint32_t row = 0; row < options.strata; ++row) {
                    means[r] += (*sums)[(((e * options.replicates) + r) * options.strata) + row];
                }
                means[r] /= samplesPerReplicate;
            }
            Estimate estimate;
            for (const double m : means) {
                estimate.mean += m;
            }
            estimate.mean /= options.replicates;
            double variance = 0.0;
            for (const double m : means) {
                variance += (m - estimate.mean) * (m - estimate.mean);
            }
            estimate.standardError = std::sqrt(variance / (options.replicates - 1) / options.replicates);
            estimates.push_back(estimate);
        }
        gpu.resources->destroy(*entryBuffer);
        gpu.resources->destroy(*sumBuffer);
    }
    return estimates;
}

Result<std::vector<float>> fresnelAverages(Gpu& gpu, rhi::PipelineHandle pipeline, std::span<const float> etas) {
    auto etaBuffer = uploadBuffer(gpu, etas, "lutgen etas");
    if (!etaBuffer) {
        return std::unexpected(etaBuffer.error());
    }
    auto averageBuffer = gpu.resources->createBuffer({.name = "lutgen fresnel averages",
                                                      .size = std::max<uint64_t>(etas.size_bytes(), 16),
                                                      .memory = rhi::MemoryUsage::Readback});
    if (!averageBuffer) {
        return std::unexpected(averageBuffer.error());
    }
    const shared::BsdfFresnelAverageParams params{
        .etas = gpu.resources->buffer(*etaBuffer).address,
        .averages = gpu.resources->buffer(*averageBuffer).address,
        .count = static_cast<uint32_t>(etas.size()),
        .intervals = kFresnelIntervals,
    };
    if (auto ran = runKernel(gpu, pipeline, params, params.count, *etaBuffer, *averageBuffer); !ran) {
        return std::unexpected(ran.error());
    }
    auto averages = readBuffer<float>(gpu, *averageBuffer, etas.size());
    gpu.resources->destroy(*etaBuffer);
    gpu.resources->destroy(*averageBuffer);
    return averages;
}

// Kulla-Conty's Fresnel factor for the multiple-scattering lobe, with the appendix's correction:
// F_avg² E_avg / (1 − F_avg (1 − E_avg)).
// Source: Kulla and Conty, "Revisiting Physically Based Shading at Imageworks", SIGGRAPH 2017 course notes, appendix.
double multipleScatteringFresnel(double fresnelAverage, double energyAverage) {
    return fresnelAverage * fresnelAverage * energyAverage / (1.0 - (fresnelAverage * (1.0 - energyAverage)));
}

// The worst interpolation error is reported per band of μ too: grazing angles are where the tables struggle.
constexpr std::array kMuBands = {0.0, renderer::kToleranceBandEdges[0], renderer::kToleranceBandEdges[1], 1.01};

struct Worst {
    double value = 0.0;
    std::string where;

    void consider(double candidate, std::string_view table, double mu, double alpha, double eta) {
        if (candidate > value) {
            value = candidate;
            where = std::format("{} at mu {:.4f}, alpha {:.4f}, eta {:.3f}", table, mu, alpha, eta);
        }
    }
};

Result<> generate(Gpu& gpu, const Options& options) {
    const auto start = std::chrono::steady_clock::now();
    auto ssPipeline = gpu.pipelines->createCompute(
        {.name = "lutgen single scattering",
         .shader = {.module = renderer::kBsdfTablesModule, .entryPoint = "singleScattering"}});
    auto fresnelPipeline = gpu.pipelines->createCompute(
        {.name = "lutgen fresnel average",
         .shader = {.module = renderer::kBsdfTablesModule, .entryPoint = "fresnelAverage"}});
    auto glassPipeline = gpu.pipelines->createCompute(
        {.name = "lutgen glass scattering",
         .shader = {.module = renderer::kBsdfTablesModule, .entryPoint = "glassScattering"}});
    auto anisotropicPipeline = gpu.pipelines->createCompute(
        {.name = "lutgen anisotropic scattering",
         .shader = {.module = renderer::kBsdfTablesModule, .entryPoint = "anisotropicScattering"}});
    if (!ssPipeline || !fresnelPipeline || !glassPipeline || !anisotropicPipeline) {
        return std::unexpected(!ssPipeline        ? ssPipeline.error()
                               : !fresnelPipeline ? fresnelPipeline.error()
                               : !glassPipeline   ? glassPipeline.error()
                                                  : anisotropicPipeline.error());
    }

    const renderer::BsdfTableAxes& axes = options.axes;
    BsdfTables tables(axes, {}, std::vector<float>(BsdfTables::valueCount(axes), 0.0F));
    std::span<float> values = tables.values();
    uint32_t seed = 1;
    Worst worstError;
    Worst worstInterpolation;
    std::array<Worst, kMuBands.size() - 1> bandInterpolation;
    const auto noteInterpolation = [&](double error, std::string_view table, double mu, double alpha, double eta) {
        worstInterpolation.consider(error, table, mu, alpha, eta);
        for (size_t b = 0; b + 1 < kMuBands.size(); ++b) {
            if (mu >= kMuBands[b] && mu < kMuBands[b + 1]) {
                bandInterpolation[b].consider(error, table, mu, alpha, eta);
            }
        }
    };
    const auto noteError = [&](const Estimate& estimate, std::string_view table, double mu, double alpha, double eta) {
        worstError.consider(estimate.standardError, table, mu, alpha, eta);
    };

    // 1. E(μ, r) with F = 1 (η = 0).
    std::vector<float4> entries;
    for (uint32_t j = 0; j < axes.roughnessCount; ++j) {
        for (uint32_t i = 0; i < axes.muCount; ++i) {
            entries.push_back(float4{nodeMu(tables, i, j), alphaAt(tables.roughness(j)), 0.0F, 0.0F});
        }
    }
    auto energy = singleScattering(gpu, *ssPipeline, entries, options, seed);
    if (!energy) {
        return std::unexpected(energy.error());
    }
    for (size_t n = 0; n < entries.size(); ++n) {
        values[tables.energyOffset() + n] = static_cast<float>((*energy)[n].mean);
        noteError((*energy)[n], "E", entries[n].x, entries[n].y, 0.0);
    }

    // 2. F_avg(η).
    std::vector<float> etas;
    etas.reserve(axes.etaCount);
    for (uint32_t k = 0; k < axes.etaCount; ++k) {
        etas.push_back(static_cast<float>(tables.eta(k)));
    }
    auto fresnel = fresnelAverages(gpu, *fresnelPipeline, etas);
    if (!fresnel) {
        return std::unexpected(fresnel.error());
    }
    std::ranges::copy(*fresnel, values.begin() + static_cast<ptrdiff_t>(tables.fresnelAverageOffset()));
    tables.computeAverages(); // E_avg, from E

    // 3. E_spec(μ, r, η) = single scattering with Fresnel + F_ms(r, η) (1 − E(μ, r)).
    entries.clear();
    for (uint32_t k = 0; k < axes.etaCount; ++k) {
        for (uint32_t j = 0; j < axes.roughnessCount; ++j) {
            for (uint32_t i = 0; i < axes.muCount; ++i) {
                entries.push_back(float4{nodeMu(tables, i, j), alphaAt(tables.roughness(j)), etas[k], 0.0F});
            }
        }
    }
    auto specular = singleScattering(gpu, *ssPipeline, entries, options, seed);
    if (!specular) {
        return std::unexpected(specular.error());
    }
    for (uint32_t k = 0; k < axes.etaCount; ++k) {
        for (uint32_t j = 0; j < axes.roughnessCount; ++j) {
            const double fms = multipleScatteringFresnel(values[tables.fresnelAverageOffset() + k],
                                                         values[tables.energyAverageOffset() + j]);
            for (uint32_t i = 0; i < axes.muCount; ++i) {
                const size_t n = (((size_t{k} * axes.roughnessCount) + j) * axes.muCount) + i;
                const double missing = 1.0 - values[tables.energyOffset() + (size_t{j} * axes.muCount) + i];
                values[tables.specularOffset() + n] = static_cast<float>((*specular)[n].mean + (fms * missing));
                noteError((*specular)[n], "E_spec", entries[n].x, entries[n].y, entries[n].z);
            }
        }
    }
    tables.computeAverages(); // E_spec,avg, from E_spec

    // 4. E_glass(μ, r, η, side): the rough dielectric's energy albedo, from outside and from inside (M10 step 2).
    entries.clear();
    for (uint32_t side = 0; side < 2; ++side) {
        for (uint32_t k = 0; k < axes.etaCount; ++k) {
            for (uint32_t j = 0; j < axes.roughnessCount; ++j) {
                for (uint32_t i = 0; i < axes.muCount; ++i) {
                    entries.push_back(
                        float4{nodeMu(tables, i, j), alphaAt(tables.roughness(j)), etas[k], static_cast<float>(side)});
                }
            }
        }
    }
    // Glass weights vary more than reflection's (refraction, total internal reflection from inside): four times the
    // replicates, with their own standard error, so neither widens the other's ε_LUT.
    Options glassOptions = options;
    glassOptions.replicates = options.replicates * 4;
    Worst worstGlassError;
    auto glass = singleScattering(gpu, *glassPipeline, entries, glassOptions, seed);
    if (!glass) {
        return std::unexpected(glass.error());
    }
    for (size_t n = 0; n < entries.size(); ++n) {
        values[tables.glassOffset(0) + n] = static_cast<float>((*glass)[n].mean);
        worstGlassError.consider((*glass)[n].standardError, "E_glass", entries[n].x, entries[n].y, entries[n].z);
    }
    tables.computeAverages(); // E_glass,avg, from E_glass

    // 5. Midpoints: computed directly, against the interpolated tables.
    const auto midpoint = [](double a, double b) {
        return 0.5 * (a + b);
    };
    entries.clear();
    for (uint32_t j = 0; j + 1 < axes.roughnessCount; ++j) {
        for (uint32_t i = 0; i + 1 < axes.muCount; ++i) {
            const auto [mu, alpha] = midpointMuAlpha(tables, i, j);
            entries.push_back(float4{mu, alpha, 0.0F, 0.0F});
        }
    }
    auto energyMid = singleScattering(gpu, *ssPipeline, entries, options, seed);
    if (!energyMid) {
        return std::unexpected(energyMid.error());
    }
    for (size_t n = 0; n < entries.size(); ++n) {
        const float4& e = entries[n];
        noteError((*energyMid)[n], "E (midpoint)", e.x, e.y, 0.0);
        noteInterpolation(std::abs((*energyMid)[n].mean - tables.energy(e.x, e.y)), "E", e.x, e.y, 0.0);
    }

    std::vector<float> etaMid;
    for (uint32_t k = 0; k + 1 < axes.etaCount; ++k) {
        etaMid.push_back(static_cast<float>(midpoint(tables.eta(k), tables.eta(k + 1))));
    }
    auto fresnelMid = fresnelAverages(gpu, *fresnelPipeline, etaMid);
    if (!fresnelMid) {
        return std::unexpected(fresnelMid.error());
    }
    for (size_t k = 0; k < etaMid.size(); ++k) {
        worstInterpolation.consider(std::abs((*fresnelMid)[k] - tables.fresnelAverage(etaMid[k])), "F_avg", 0.0, 0.0,
                                    etaMid[k]);
    }

    entries.clear();
    for (const float eta : etaMid) {
        for (uint32_t j = 0; j + 1 < axes.roughnessCount; ++j) {
            for (uint32_t i = 0; i + 1 < axes.muCount; ++i) {
                const auto [mu, alpha] = midpointMuAlpha(tables, i, j);
                entries.push_back(float4{mu, alpha, eta, 0.0F});
            }
        }
    }
    auto specularMid = singleScattering(gpu, *ssPipeline, entries, options, seed);
    if (!specularMid) {
        return std::unexpected(specularMid.error());
    }
    for (size_t n = 0; n < entries.size(); ++n) {
        const float4& e = entries[n];
        // What the BSDF's lobe reflects there: single scattering plus its compensation term, which it computes from
        // the interpolated tables, exactly as here.
        const double fms = multipleScatteringFresnel(tables.fresnelAverage(e.z), tables.energyAverage(e.y));
        const double direct = (*specularMid)[n].mean + (fms * (1.0 - tables.energy(e.x, e.y)));
        noteError((*specularMid)[n], "E_spec (midpoint)", e.x, e.y, e.z);
        noteInterpolation(std::abs(direct - tables.specular(e.x, e.y, e.z)), "E_spec", e.x, e.y, e.z);
    }

    // The glass tables' midpoints, with their own ε_LUT: from inside, E jumps at the critical angle, which linear
    // interpolation follows worse than anything in the reflection tables.
    Worst worstGlass;
    std::array<Worst, kMuBands.size() - 1> bandGlass;
    entries.clear();
    for (uint32_t side = 0; side < 2; ++side) {
        for (const float eta : etaMid) {
            for (uint32_t j = 0; j + 1 < axes.roughnessCount; ++j) {
                for (uint32_t i = 0; i + 1 < axes.muCount; ++i) {
                    const auto [mu, alpha] = midpointMuAlpha(tables, i, j);
                    entries.push_back(float4{mu, alpha, eta, static_cast<float>(side)});
                }
            }
        }
    }
    auto glassMid = singleScattering(gpu, *glassPipeline, entries, glassOptions, seed);
    if (!glassMid) {
        return std::unexpected(glassMid.error());
    }
    for (size_t n = 0; n < entries.size(); ++n) {
        const float4& e = entries[n];
        const auto side = static_cast<uint32_t>(e.w);
        worstGlassError.consider((*glassMid)[n].standardError, "E_glass (midpoint)", e.x, e.y, e.z);
        const double error = std::abs((*glassMid)[n].mean - tables.glass(e.x, e.y, e.z, side));
        const std::string_view table = side == 0 ? "E_glass outside" : "E_glass inside";
        worstGlass.consider(error, table, e.x, e.y, e.z);
        for (size_t b = 0; b + 1 < kMuBands.size(); ++b) {
            if (e.x >= kMuBands[b] && e.x < kMuBands[b + 1]) {
                bandGlass[b].consider(error, table, e.x, e.y, e.z);
            }
        }
    }

    // 6. E_aniso(μ, φ, α_x, α_y) with F = 1, then the same at every cell's center (M10 step 6). Last, so the tables
    // before it keep their seeds and their values.
    Worst worstAnisotropicError;
    Worst worstAnisotropic;
    std::array<Worst, kMuBands.size() - 1> bandAnisotropic;
    // Every node, or every cell's center. Only lobes stretched along x are read (StandardBsdf::stretch), so only their
    // cells are measured.
    const auto anisotropicEntries = [&](bool centers) {
        const uint32_t less = centers ? 1 : 0;
        const double offset = centers ? 0.5 : 0.0;
        std::vector<float4> list;
        for (uint32_t x = 0; x + less < VCPT_ANISOTROPY_ROUGHNESS; ++x) {
            for (uint32_t y = 0; y + less < VCPT_ANISOTROPY_ROUGHNESS && (!centers || y <= x); ++y) {
                for (uint32_t p = 0; p + less < VCPT_ANISOTROPY_PHI; ++p) {
                    for (uint32_t i = 0; i + less < VCPT_ANISOTROPY_MU; ++i) {
                        list.push_back(
                            float4{std::max(static_cast<float>(BsdfTables::anisotropyMu(i + offset)), kMinCosine),
                                   alphaAt(BsdfTables::anisotropyRoughness(x + offset)),
                                   alphaAt(BsdfTables::anisotropyRoughness(y + offset)),
                                   static_cast<float>(BsdfTables::anisotropyPhi(p + offset))});
                    }
                }
            }
        }
        return list;
    };
    entries = anisotropicEntries(false);
    auto anisotropic = singleScattering(gpu, *anisotropicPipeline, entries, options, seed);
    if (!anisotropic) {
        return std::unexpected(anisotropic.error());
    }
    for (size_t n = 0; n < entries.size(); ++n) {
        values[tables.anisotropyOffset() + n] = static_cast<float>((*anisotropic)[n].mean);
        worstAnisotropicError.consider((*anisotropic)[n].standardError, "E_aniso", entries[n].x, entries[n].y,
                                       entries[n].z);
    }
    tables.computeAverages(); // E_aniso,avg, from E_aniso
    entries = anisotropicEntries(true);
    auto anisotropicMid = singleScattering(gpu, *anisotropicPipeline, entries, options, seed);
    if (!anisotropicMid) {
        return std::unexpected(anisotropicMid.error());
    }
    for (size_t n = 0; n < entries.size(); ++n) {
        const float4& e = entries[n];
        worstAnisotropicError.consider((*anisotropicMid)[n].standardError, "E_aniso (midpoint)", e.x, e.y, e.z);
        const double error = std::abs((*anisotropicMid)[n].mean - tables.energyAnisotropic(e.x, e.w, e.y, e.z));
        // Worst's third value is named eta: here it is α_y.
        worstAnisotropic.consider(error, "E_aniso", e.x, e.y, e.z);
        for (size_t b = 0; b + 1 < kMuBands.size(); ++b) {
            if (e.x >= kMuBands[b] && e.x < kMuBands[b + 1]) {
                bandAnisotropic[b].consider(error, "E_aniso", e.x, e.y, e.z);
            }
        }
    }

    auto sourceHash = renderer::bsdfTableSourceHash(*gpu.compiler, gpu.compiler->shaderDirectory());
    if (!sourceHash) {
        return std::unexpected(sourceHash.error());
    }
    const auto worstStandardError = static_cast<float>(worstError.value);
    const auto worstInterpolationError = static_cast<float>(worstInterpolation.value);
    tables.setRecord({
        .strata = options.strata,
        .replicates = options.replicates,
        .worstStandardError = worstStandardError,
        .worstInterpolationError = worstInterpolationError,
        .tolerance =
            {static_cast<float>(bandInterpolation[0].value) + (kStandardErrorsInTolerance * worstStandardError),
             static_cast<float>(bandInterpolation[1].value) + (kStandardErrorsInTolerance * worstStandardError),
             static_cast<float>(bandInterpolation[2].value) + (kStandardErrorsInTolerance * worstStandardError)},
        .glassTolerance =
            {static_cast<float>(bandGlass[0].value + (kStandardErrorsInTolerance * worstGlassError.value)),
             static_cast<float>(bandGlass[1].value + (kStandardErrorsInTolerance * worstGlassError.value)),
             static_cast<float>(bandGlass[2].value + (kStandardErrorsInTolerance * worstGlassError.value))},
        .anisotropicTolerance =
            {static_cast<float>(bandAnisotropic[0].value + (kStandardErrorsInTolerance * worstAnisotropicError.value)),
             static_cast<float>(bandAnisotropic[1].value + (kStandardErrorsInTolerance * worstAnisotropicError.value)),
             static_cast<float>(bandAnisotropic[2].value + (kStandardErrorsInTolerance * worstAnisotropicError.value))},
        .sourceHash = *sourceHash,
    });
    if (auto written = renderer::writeBsdfTables(options.output, tables); !written) {
        return std::unexpected(written.error());
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    std::println("wrote {} ({} values) in {:.1f} s", options.output.string(), tables.values().size(), elapsed.count());
    std::println("  axes: mu {}, roughness {}, eta {} in [{}, {}]", axes.muCount, axes.roughnessCount, axes.etaCount,
                 axes.etaMin, axes.etaMax);
    std::println("  sampling: {}x{} jittered strata, {} replicates per entry", options.strata, options.strata,
                 options.replicates);
    std::println("  worst standard error {:.3g} ({})", worstError.value, worstError.where);
    std::println("  worst interpolation error {:.3g} ({})", worstInterpolation.value, worstInterpolation.where);
    for (size_t b = 0; b < bandInterpolation.size(); ++b) {
        std::println("    mu in [{}, {}): {:.3g} ({})", kMuBands[b], std::min(kMuBands[b + 1], 1.0),
                     bandInterpolation[b].value, bandInterpolation[b].where);
    }
    std::println("  tolerance (epsilon_LUT) by mu band: {:.3g}, {:.3g}, {:.3g}", tables.record().tolerance[0],
                 tables.record().tolerance[1], tables.record().tolerance[2]);
    std::println("  glass ({} replicates): worst standard error {:.3g} ({})", glassOptions.replicates,
                 worstGlassError.value, worstGlassError.where);
    std::println("  glass: worst interpolation error {:.3g} ({})", worstGlass.value, worstGlass.where);
    for (size_t b = 0; b < bandGlass.size(); ++b) {
        std::println("    mu in [{}, {}): {:.3g} ({})", kMuBands[b], std::min(kMuBands[b + 1], 1.0), bandGlass[b].value,
                     bandGlass[b].where);
    }
    std::println("  glass tolerance by mu band: {:.3g}, {:.3g}, {:.3g}", tables.record().glassTolerance[0],
                 tables.record().glassTolerance[1], tables.record().glassTolerance[2]);
    std::println("  anisotropic: worst standard error {:.3g} ({})", worstAnisotropicError.value,
                 worstAnisotropicError.where);
    std::println("  anisotropic: worst interpolation error {:.3g} ({}; eta is alpha across)", worstAnisotropic.value,
                 worstAnisotropic.where);
    std::println("  anisotropic tolerance by mu band: {:.3g}, {:.3g}, {:.3g}", tables.record().anisotropicTolerance[0],
                 tables.record().anisotropicTolerance[1], tables.record().anisotropicTolerance[2]);
    std::println("  source hash {:016x}", *sourceHash);
    return {};
}

Result<int> run(const Options& options) {
    rhi::ValidationStats validationStats;
    {
        auto instance = rhi::Instance::create(
            {.applicationName = "vcpt_lutgen", .enableValidation = true, .validationStats = &validationStats});
        if (!instance) {
            return std::unexpected(instance.error());
        }
        auto device = rhi::Device::create(*instance, nullptr);
        if (!device) {
            return std::unexpected(device.error());
        }
        Gpu gpu{.instance = std::move(*instance), .device = std::move(*device)};
        auto frames = rhi::FrameScheduler::create(gpu.device, nullptr, VkExtent2D{});
        if (!frames) {
            return std::unexpected(frames.error());
        }
        gpu.frames = std::move(*frames);
        auto bindless = rhi::BindlessSet::create(gpu.device, *gpu.frames);
        if (!bindless) {
            return std::unexpected(bindless.error());
        }
        gpu.bindless = std::move(*bindless);
        auto resources = rhi::ResourceManager::create(gpu.device, *gpu.frames, *gpu.bindless);
        if (!resources) {
            return std::unexpected(resources.error());
        }
        gpu.resources = std::move(*resources);
        auto compiler = rhi::ShaderCompiler::create({.shaderDirectory = VCPT_SHADER_DIR});
        if (!compiler) {
            return std::unexpected(compiler.error());
        }
        gpu.compiler = std::move(*compiler);
        auto pipelines = rhi::PipelineLibrary::create(gpu.device, *gpu.frames, *gpu.bindless, *gpu.compiler,
                                                      std::filesystem::path{});
        if (!pipelines) {
            return std::unexpected(pipelines.error());
        }
        gpu.pipelines = std::move(*pipelines);
        gpu.graph = std::make_unique<graph::RenderGraph>(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        gpu.graph->setSyncMode(graph::SyncMode::Precise);

        const Result<> generated = generate(gpu, options);

        gpu.graph.reset();
        gpu.pipelines.reset();
        gpu.compiler.reset();
        gpu.resources.reset();
        gpu.bindless.reset();
        if (auto idle = gpu.frames->waitIdle(); !idle) {
            return std::unexpected(idle.error());
        }
        if (!generated) {
            return std::unexpected(generated.error());
        }
    }
    if (validationStats.total() > 0) {
        log::error("{} validation message(s) were reported", validationStats.total());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

Result<Options> parseOptions(std::span<char* const> args) {
    if (args.empty()) {
        return makeError(
            "usage: vcpt_lutgen output.bin [--strata N] [--replicates N] [--mu N] [--roughness N] [--eta N]");
    }
    Options options{.output = args[0]};
    for (size_t i = 1; i < args.size(); i += 2) {
        const std::string_view option = args[i];
        if (i + 1 == args.size()) {
            return makeError("{} needs a value", option);
        }
        const std::string_view value = args[i + 1];
        uint32_t number = 0;
        const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), number);
        if (error != std::errc{} || last != value.data() + value.size()) {
            return makeError("{} needs a number, got '{}'", option, value);
        }
        if (option == "--strata" && number >= 2) {
            options.strata = number;
        } else if (option == "--replicates" && number >= 2) {
            options.replicates = number;
        } else if (option == "--mu" && number >= 2) {
            options.axes.muCount = number;
        } else if (option == "--roughness" && number >= 2) {
            options.axes.roughnessCount = number;
        } else if (option == "--eta" && number >= 2) {
            options.axes.etaCount = number;
        } else if (option == "--warp-per-mille" && number >= 1) {
            options.axes.muWarpMin = static_cast<float>(number) / 1000.0F;
        } else {
            return makeError("unknown option or value: {} {}", option, value);
        }
    }
    return options;
}

} // namespace

} // namespace vcpt::tools

int main(int argc, char** argv) {
    vcpt::configureFailureReporting();
    try {
        const std::span<char* const> args(argv, static_cast<size_t>(argc));
        const auto options = vcpt::tools::parseOptions(args.subspan(1));
        if (!options) {
            vcpt::log::error("{}", options.error().message);
            return 2;
        }
        const auto exitCode = vcpt::tools::run(*options);
        if (!exitCode) {
            vcpt::log::error("{}", exitCode.error().message);
            return EXIT_FAILURE;
        }
        return *exitCode;
    } catch (const std::exception& exception) {
        std::fputs("[error] unhandled exception: ", stderr);
        std::fputs(exception.what(), stderr);
        std::fputs("\n", stderr);
    }
    return EXIT_FAILURE;
}
