// The BSDF building blocks on the GPU (decision 0013): GGX and Fresnel values against the double-precision reference,
// the weak furnace with the plan's t-based criterion, and chi-square tests of visible normal sampling.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "common/BsdfReference.h"
#include "common/Statistics.h"
#include "graph/RenderGraph.h"
#include "renderer/BsdfTables.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "shared/BsdfTestStructs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <numbers>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace vcpt;
using shared::BsdfProbeInput;
using shared::BsdfProbeOutput;
using vcpt::test::createKernel;
using vcpt::test::GpuContext;
using vcpt::test::readbackBuffer;
using vcpt::test::readBuffer;
using vcpt::test::requireOk;
using vcpt::test::runGpuTest;
using vcpt::test::runKernel;
using vcpt::test::uploadBuffer;
namespace reference = vcpt::test::reference;

namespace {

constexpr double kPi = std::numbers::pi;
reference::Direction toReference(const float3& v) {
    return {.x = v.x, .y = v.y, .z = v.z};
}

float3 sphericalDirection(double theta, double phi) {
    return float3{static_cast<float>(std::sin(theta) * std::cos(phi)),
                  static_cast<float>(std::sin(theta) * std::sin(phi)), static_cast<float>(std::cos(theta))};
}

// |actual − expected| within `relative` of the expected magnitude, or within `absolute`.
bool close(double actual, double expected, double relative, double absolute) {
    return std::abs(actual - expected) <= std::max(relative * std::abs(expected), absolute);
}

// Whether a float32 dielectric Fresnel value is the exact one for inputs within a few float ulps of the given ones,
// within 2e-6. Next to the critical angle the curve is nearly vertical, so the rounding of the cosine itself moves the
// result far more than 2e-6; a backward-error check accepts that and still catches a wrong formula.
bool fresnelWithinRounding(float actual, float cosine, float eta) {
    constexpr double kUlps = 4.0 * std::numeric_limits<float>::epsilon();
    double low = std::numeric_limits<double>::max();
    double high = std::numeric_limits<double>::lowest();
    for (const double cosineScale : {1.0 - kUlps, 1.0, 1.0 + kUlps}) {
        for (const double etaScale : {1.0 - kUlps, 1.0, 1.0 + kUlps}) {
            const double value = reference::fresnelDielectric(cosine * cosineScale, eta * etaScale);
            low = std::min(low, value);
            high = std::max(high, value);
        }
    }
    return actual >= low - 2e-6 && actual <= high + 2e-6;
}

} // namespace

TEST_CASE("GGX and Fresnel on the GPU match the double-precision reference") {
    runGpuTest([](GpuContext& gpu) {
        std::mt19937 random(20261003);
        std::uniform_real_distribution<double> unit(0.0, 1.0);
        const auto randomDirection = [&](double cosMin) {
            const double cosTheta = cosMin + ((1.0 - cosMin) * unit(random));
            return sphericalDirection(std::acos(cosTheta), 2.0 * kPi * unit(random));
        };

        std::vector<BsdfProbeInput> inputs;
        for (const float alpha : {0.002F, 0.01F, 0.1F, 0.5F, 1.0F}) {
            for (int k = 0; k < 400; ++k) {
                // Half the microfacet normals near the lobe's peak, half anywhere above the surface.
                const double spread = std::min(1.0, 3.0 * alpha);
                const float3 m = k % 2 == 0
                                     ? randomDirection(0.0)
                                     : normalize(float3{static_cast<float>(spread * (unit(random) - 0.5)),
                                                        static_cast<float>(spread * (unit(random) - 0.5)), 1.0F});
                inputs.push_back(BsdfProbeInput{
                    .wo = k % 10 == 0 ? sphericalDirection(std::acos(1e-3), 0.4) : randomDirection(0.0),
                    .alpha = alpha,
                    .wi = randomDirection(-1.0),
                    .eta = std::array{1.0F, 1.33F, 1.5F, 2.42F, 1.0F / 1.5F}[k % 5],
                    .m = k % 50 == 1 ? float3{0.0F, 0.0F, 1.0F} : m,
                    .cosine = static_cast<float>((2.0 * unit(random)) - 1.0),
                    .f0 = float3{static_cast<float>(unit(random)), static_cast<float>(unit(random)),
                                 static_cast<float>(unit(random))},
                    .pad0 = 0.0F,
                    .tint = float3{static_cast<float>(unit(random)), static_cast<float>(unit(random)),
                                   static_cast<float>(unit(random))},
                    .pad1 = 0.0F,
                });
            }
        }

        const rhi::BufferHandle inputBuffer =
            uploadBuffer(gpu, std::span<const BsdfProbeInput>(inputs), "bsdf probe inputs");
        const rhi::BufferHandle outputBuffer =
            readbackBuffer(gpu, inputs.size() * sizeof(BsdfProbeOutput), "bsdf probe outputs");
        const shared::BsdfProbeParams params{
            .inputs = gpu.resources->buffer(inputBuffer).address,
            .outputs = gpu.resources->buffer(outputBuffer).address,
            .count = static_cast<uint32_t>(inputs.size()),
            .pad0 = 0,
        };
        runKernel(gpu, createKernel(gpu, "tests.BsdfProbe"), params, params.count, {inputBuffer}, {outputBuffer});
        const std::vector<BsdfProbeOutput> outputs = readBuffer<BsdfProbeOutput>(gpu, outputBuffer, inputs.size());

        size_t reflectionCompared = 0;
        for (size_t i = 0; i < inputs.size(); ++i) {
            CAPTURE(i);
            const BsdfProbeInput& in = inputs[i];
            const BsdfProbeOutput& out = outputs[i];
            CAPTURE(in.alpha);
            const reference::Direction wo = toReference(in.wo);
            const reference::Direction wi = toReference(in.wi);
            const reference::Direction m = toReference(in.m);
            const double alpha = in.alpha;

            const double d = reference::ggxD(m, alpha);
            CHECK(close(out.d, d, 5e-5, 1e-30));
            CHECK(close(out.lambda, reference::ggxLambda(wo, alpha), 1e-5, 1e-6));
            CHECK(close(out.g1, reference::ggxG1(wo, alpha), 1e-5, 1e-6));
            CHECK(close(out.g2, reference::ggxG2(wo, wi, alpha), 1e-5, 1e-6));
            const double cosineOm = (wo.x * m.x) + (wo.y * m.y) + (wo.z * m.z);
            const double visible = wo.z > 0.0 ? reference::ggxG1(wo, alpha) * std::max(cosineOm, 0.0) * d / wo.z : 0.0;
            CHECK(close(out.visiblePdf, visible, 1e-4, 1e-30));

            // The half vector is ill-conditioned where wi nearly opposes wo; compare where it's well defined. The
            // GPU normalizes in float, which moves D by up to about 4 x ε / α² relative near the peak.
            const double hx = wo.x + wi.x;
            const double hy = wo.y + wi.y;
            const double hz = wo.z + wi.z;
            const double hLength = std::sqrt((hx * hx) + (hy * hy) + (hz * hz));
            if (hLength > 0.05) {
                const reference::Direction h{.x = hx / hLength, .y = hy / hLength, .z = hz / hLength};
                const double cosineOh = (wo.x * h.x) + (wo.y * h.y) + (wo.z * h.z);
                const double expected = wo.z > 0.0 && cosineOh > 0.0
                                            ? reference::ggxG1(wo, alpha) * reference::ggxD(h, alpha) / (4.0 * wo.z)
                                            : 0.0;
                CHECK(close(out.reflectionPdf, expected, 2e-3, 1e-30));
                ++reflectionCompared;
            }

            CAPTURE(in.cosine);
            CAPTURE(in.eta);
            CAPTURE(out.fresnel);
            CHECK(fresnelWithinRounding(out.fresnel, in.cosine, in.eta));
            const std::array<float, 3> f82 = {out.f82.x, out.f82.y, out.f82.z};
            const std::array<float, 3> average = {out.f82Average.x, out.f82Average.y, out.f82Average.z};
            const std::array<float, 3> f0 = {in.f0.x, in.f0.y, in.f0.z};
            const std::array<float, 3> tint = {in.tint.x, in.tint.y, in.tint.z};
            for (size_t c = 0; c < 3; ++c) {
                const double mu = std::clamp(static_cast<double>(in.cosine), 0.0, 1.0);
                CHECK(close(f82[c], reference::fresnelF82(f0[c], tint[c], mu), 0.0, 2e-6));
                CHECK(close(average[c], reference::fresnelF82Average(f0[c], tint[c]), 0.0, 2e-6));
            }
        }
        CHECK(reflectionCompared > inputs.size() * 9 / 10);
        gpu.resources->destroy(inputBuffer);
        gpu.resources->destroy(outputBuffer);
    });
}

TEST_CASE("the weak furnace holds for GGX on the GPU at every roughness and view angle") {
    runGpuTest([](GpuContext& gpu) {
        // Plan, Testing › Furnace tests: 32 independent replicates per check, the standard error from their spread,
        // and a Student t bound corrected for the number of checks.
        constexpr uint32_t kReplicates = 32;
        constexpr uint32_t kChunks = 64;
        constexpr uint32_t kSamplesPerChunk = 256;
        constexpr double kLevel = 1e-3;
        // The per-sample estimate is computed in float32. Where it is nearly constant (head on, G1 = 1 and every
        // sample is D / p), its rounding, measured at up to 6.5e-8, dwarfs a standard error near 1e-9; this term
        // covers it with a 15x margin. It plays the role of the plan's ε, with no table involved.
        constexpr double kFloatTolerance = 1e-6;
        std::vector<float4> cases;
        for (const float alpha : {0.002F, 0.01F, 0.05F, 0.1F, 0.2F, 0.4F, 0.7F, 1.0F}) {
            for (const double degrees : {0.0, 20.0, 45.0, 60.0, 75.0, 85.0, 89.0, 89.9}) {
                const float3 wo = sphericalDirection(degrees * kPi / 180.0, 1.1);
                cases.push_back(float4{wo.x, wo.y, wo.z, alpha});
            }
        }
        const auto caseCount = static_cast<uint32_t>(cases.size());
        const uint32_t threads = caseCount * kReplicates * kChunks;
        const rhi::BufferHandle caseBuffer = uploadBuffer(gpu, std::span<const float4>(cases), "furnace cases");
        const rhi::BufferHandle sumBuffer = readbackBuffer(gpu, uint64_t{threads} * sizeof(float), "furnace sums");
        const shared::BsdfWeakFurnaceParams params{
            .cases = gpu.resources->buffer(caseBuffer).address,
            .sums = gpu.resources->buffer(sumBuffer).address,
            .caseCount = caseCount,
            .replicates = kReplicates,
            .chunks = kChunks,
            .samplesPerChunk = kSamplesPerChunk,
            .seed = 17,
            .pad0 = 0,
        };
        runKernel(gpu, createKernel(gpu, "tests.BsdfWeakFurnace"), params, threads, {caseBuffer}, {sumBuffer});
        const std::vector<float> sums = readBuffer<float>(gpu, sumBuffer, threads);

        const double quantile = vcpt::test::furnaceQuantile(kLevel, caseCount, kReplicates);
        double worstRatio = 0.0;
        for (uint32_t c = 0; c < caseCount; ++c) {
            std::array<double, kReplicates> means{};
            for (uint32_t r = 0; r < kReplicates; ++r) {
                double sum = 0.0;
                for (uint32_t k = 0; k < kChunks; ++k) {
                    sum += sums[(((size_t{c} * kReplicates) + r) * kChunks) + k];
                }
                means[r] = sum / (double{kChunks} * kSamplesPerChunk);
            }
            double mean = 0.0;
            for (const double m : means) {
                mean += m;
            }
            mean /= kReplicates;
            double variance = 0.0;
            for (const double m : means) {
                variance += (m - mean) * (m - mean);
            }
            const double standardError = std::sqrt(variance / (kReplicates - 1) / kReplicates);
            CAPTURE(cases[c].w);
            CAPTURE(std::acos(cases[c].z) * 180.0 / kPi);
            CAPTURE(mean);
            CAPTURE(standardError);
            CHECK(std::isfinite(mean));
            CHECK(std::abs(mean - 1.0) <= (quantile * standardError) + kFloatTolerance);
            worstRatio = std::max(worstRatio, std::abs(mean - 1.0) / std::max(standardError, 1e-300));
        }
        MESSAGE("weak furnace: ", caseCount, " checks, bound ", quantile, " standard errors, worst ", worstRatio);
        gpu.resources->destroy(caseBuffer);
        gpu.resources->destroy(sumBuffer);
    });
}

TEST_CASE("visible normal sampling, spherical cap and bounded, produces reflections distributed as its PDF "
          "(chi-square)") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kSamples = 1U << 20U;
        constexpr uint32_t kPhiCells = 160;
        constexpr uint32_t kCosCells = 80;
        constexpr uint32_t kSubdivisions = 8;
        constexpr size_t kCells = size_t{kPhiCells} * kCosCells;
        const std::array alphas = {0.05F, 0.15F, 0.4F, 1.0F};
        const std::array viewDegrees = {10.0, 50.0, 80.0};
        const double level =
            vcpt::test::sidakLevel(0.01, static_cast<uint32_t>(2 * alphas.size() * viewDegrees.size()));

        const rhi::PipelineHandle sampler = createKernel(gpu, "tests.BsdfSampleVndf");
        const rhi::PipelineHandle grid = createKernel(gpu, "tests.BsdfPdfGrid");
        const rhi::BufferHandle directionBuffer = readbackBuffer(gpu, kSamples * sizeof(float3), "vndf samples");
        const rhi::BufferHandle cellBuffer = readbackBuffer(gpu, kCells * sizeof(float), "vndf cell probabilities");
        uint32_t seed = 1;
        for (const uint32_t bounded : {0U, 1U}) {
            for (const float alpha : alphas) {
                for (const double degrees : viewDegrees) {
                    CAPTURE(bounded);
                    CAPTURE(alpha);
                    CAPTURE(degrees);
                    const float3 wo = sphericalDirection(degrees * kPi / 180.0, 0.3);
                    const shared::BsdfSampleParams sampleParams{
                        .directions = gpu.resources->buffer(directionBuffer).address,
                        .wo = wo,
                        .alpha = alpha,
                        .count = kSamples,
                        .seed = seed++,
                        .bounded = bounded,
                        .pad0 = 0,
                    };
                    runKernel(gpu, sampler, sampleParams, kSamples, {}, {directionBuffer});
                    const shared::BsdfPdfGridParams gridParams{
                        .probabilities = gpu.resources->buffer(cellBuffer).address,
                        .wo = wo,
                        .alpha = alpha,
                        .phiCells = kPhiCells,
                        .cosCells = kCosCells,
                        .subdivisions = kSubdivisions,
                        .bounded = bounded,
                    };
                    runKernel(gpu, grid, gridParams, static_cast<uint32_t>(kCells), {}, {cellBuffer});

                    const std::vector<float3> directions = readBuffer<float3>(gpu, directionBuffer, kSamples);
                    const std::vector<float> probabilities = readBuffer<float>(gpu, cellBuffer, kCells);
                    std::vector<double> observed(probabilities.size(), 0.0);
                    size_t invalid = 0;
                    size_t below = 0;
                    for (const float3& w : directions) {
                        if (!std::isfinite(w.x) || !std::isfinite(w.y) || !std::isfinite(w.z)) {
                            ++invalid;
                            continue;
                        }
                        if (bounded != 0 && w.z <= 0.0F) {
                            ++below; // a rejected reflection: the bounded density holds above the horizon only
                            continue;
                        }
                        const double phi = std::atan2(w.y, w.x);
                        const auto i =
                            std::min(static_cast<uint32_t>((phi + kPi) / (2.0 * kPi) * kPhiCells), kPhiCells - 1);
                        const double cosTheta = std::clamp(static_cast<double>(w.z), -1.0, 1.0);
                        const auto j =
                            std::min(static_cast<uint32_t>((cosTheta + 1.0) / 2.0 * kCosCells), kCosCells - 1);
                        observed[(size_t{j} * kPhiCells) + i] += 1.0;
                    }
                    CHECK(invalid == 0);
                    std::vector<double> expected;
                    expected.reserve(probabilities.size());
                    double total = 0.0;
                    for (size_t cell = 0; cell < probabilities.size(); ++cell) {
                        // The bounded density is only defined for reflections above the horizon (Eto and Tokuyoshi
                        // 2023, listing 2). Its bound is conservative: a few reflections still leave below, as
                        // rejections.
                        const bool lower = cell / kPhiCells < kCosCells / 2;
                        const double p = bounded != 0 && lower ? 0.0 : static_cast<double>(probabilities[cell]);
                        total += p;
                        expected.push_back(p * kSamples);
                    }
                    if (bounded != 0) {
                        // Above the horizon the density integrates to the sampler's acceptance rate.
                        const double acceptance = 1.0 - (static_cast<double>(below) / kSamples);
                        CAPTURE(acceptance);
                        CHECK(std::abs(total - acceptance) <=
                              (5.0 * std::sqrt(acceptance * (1.0 - acceptance) / kSamples)) + 2e-3);
                    } else {
                        // The reflection density integrates to 1 over the sphere: every visible normal reflects
                        // somewhere.
                        CHECK(total == doctest::Approx(1.0).epsilon(2e-3));
                    }
                    const vcpt::test::ChiSquareResult result = vcpt::test::chiSquareTest(observed, expected, level);
                    INFO(result.message);
                    CHECK_FALSE(result.rejected);
                }
            }
        }
        gpu.resources->destroy(directionBuffer);
        gpu.resources->destroy(cellBuffer);
    });
}

TEST_CASE("bsdf.Tables lookups on the GPU match the host's interpolation of the checked-in tables") {
    runGpuTest([](GpuContext& gpu) {
        const renderer::BsdfTables tables =
            requireOk(renderer::readBsdfTables(std::filesystem::path(VCPT_DATA_DIR) / "luts" / "bsdf_tables.bin"));
        const rhi::BufferHandle tableBuffer =
            uploadBuffer(gpu, std::span<const float>(tables.gpuValues()), "bsdf tables");

        // Inside and beyond every axis, so the clamps are exercised too.
        std::mt19937 random(5);
        std::uniform_real_distribution<float> mu(-0.1F, 1.1F);
        std::uniform_real_distribution<float> roughness(0.0F, 1.1F);
        std::uniform_real_distribution<float> eta(1.0F, 3.5F);
        std::vector<float4> queries;
        for (int i = 0; i < 4096; ++i) {
            const float r = roughness(random);
            queries.push_back(float4{mu(random), std::max(r * r, 0.002F), eta(random), 0.0F});
        }
        const rhi::BufferHandle queryBuffer = uploadBuffer(gpu, std::span<const float4>(queries), "table queries");
        const rhi::BufferHandle resultBuffer =
            readbackBuffer(gpu, queries.size() * sizeof(shared::BsdfTableLookupResult), "table lookups");
        const shared::BsdfTableLookupParams params{
            .tables = tables.describe(gpu.resources->buffer(tableBuffer).address),
            .queries = gpu.resources->buffer(queryBuffer).address,
            .results = gpu.resources->buffer(resultBuffer).address,
            .count = static_cast<uint32_t>(queries.size()),
            .pad0 = 0,
        };
        runKernel(gpu, createKernel(gpu, "tests.BsdfTableLookup"), params, params.count, {tableBuffer, queryBuffer},
                  {resultBuffer});
        const auto results = readBuffer<shared::BsdfTableLookupResult>(gpu, resultBuffer, queries.size());

        // fp32 interpolation against double: a few ulps of values below 1, plus the warp's rounding times a row's
        // slope.
        constexpr double kTolerance = 1e-5;
        for (size_t i = 0; i < queries.size(); ++i) {
            const float4& q = queries[i];
            CAPTURE(q.x);
            CAPTURE(q.y);
            CAPTURE(q.z);
            CHECK(std::abs(results[i].energy - tables.energy(q.x, q.y)) < kTolerance);
            CHECK(std::abs(results[i].energyAverage - tables.energyAverage(q.y)) < kTolerance);
            CHECK(std::abs(results[i].fresnelAverage - tables.fresnelAverage(q.z)) < kTolerance);
            CHECK(std::abs(results[i].specular - tables.specular(q.x, q.y, q.z)) < kTolerance);
            CHECK(std::abs(results[i].specularAverage - tables.specularAverage(q.y, q.z)) < kTolerance);
        }
        gpu.resources->destroy(tableBuffer);
        gpu.resources->destroy(queryBuffer);
        gpu.resources->destroy(resultBuffer);
    });
}

namespace {

// Bounded VNDF sampling's reflection density, transcribed in double from Eto and Tokuyoshi 2023, listing 2 and eq. 5,
// apart from the Slang code.
double boundedReflectionPdf(const reference::Direction& wo, const reference::Direction& wi, double alpha) {
    const double hx = wo.x + wi.x;
    const double hy = wo.y + wi.y;
    const double hz = wo.z + wi.z;
    const double h = std::sqrt((hx * hx) + (hy * hy) + (hz * hz));
    const reference::Direction m{.x = hx / h, .y = hy / h, .z = hz / h};
    const double t = std::sqrt((alpha * alpha * ((wo.x * wo.x) + (wo.y * wo.y))) + (wo.z * wo.z));
    const double a = std::min(alpha, 1.0);
    const double s = 1.0 + std::sqrt((wo.x * wo.x) + (wo.y * wo.y));
    const double k = (1.0 - (a * a)) * s * s / ((s * s) + (a * a * wo.z * wo.z));
    return reference::ggxD(m, alpha) / (2.0 * ((k * wo.z) + t));
}

} // namespace

TEST_CASE("bounded VNDF sampling estimates the same albedo as the spherical cap, never with more variance") {
    runGpuTest([](GpuContext& gpu) {
        // The single-scattering albedo with F = 1 (the integral the tables and the furnace estimate): each sample
        // weighs f cos θi / pdf, with f from the double-precision reference and pdf each sampler's own, so the
        // variances compare the samplers, not the code under test.
        constexpr uint32_t kSamples = 1U << 20U;
        const rhi::PipelineHandle sampler = createKernel(gpu, "tests.BsdfSampleVndf");
        const rhi::BufferHandle directionBuffer = readbackBuffer(gpu, kSamples * sizeof(float3), "vndf samples");
        for (const float alpha : {0.05F, 0.3F, 0.7F, 1.0F}) {
            for (const double degrees : {10.0, 50.0, 75.0, 88.0}) {
                std::array<double, 2> variance{};
                std::array<double, 2> mean{};
                std::array<double, 2> accepted{};
                for (const uint32_t bounded : {0U, 1U}) {
                    const float3 wo = sphericalDirection(degrees * kPi / 180.0, 0.3);
                    const shared::BsdfSampleParams params{
                        .directions = gpu.resources->buffer(directionBuffer).address,
                        .wo = wo,
                        .alpha = alpha,
                        .count = kSamples,
                        .seed = 77,
                        .bounded = bounded,
                        .pad0 = 0,
                    };
                    runKernel(gpu, sampler, params, kSamples, {}, {directionBuffer});
                    const std::vector<float3> directions = readBuffer<float3>(gpu, directionBuffer, kSamples);
                    const reference::Direction o = toReference(wo);
                    double sum = 0.0;
                    double sumSquares = 0.0;
                    for (const float3& w : directions) {
                        const reference::Direction i = toReference(w);
                        if (!(i.z > 0.0)) {
                            continue; // rejected, weight 0
                        }
                        accepted[bounded] += 1.0;
                        const double hx = o.x + i.x;
                        const double hy = o.y + i.y;
                        const double hz = o.z + i.z;
                        const double h = std::sqrt((hx * hx) + (hy * hy) + (hz * hz));
                        const reference::Direction m{.x = hx / h, .y = hy / h, .z = hz / h};
                        const double f = reference::ggxD(m, alpha) * reference::ggxG2(o, i, alpha) / (4.0 * o.z * i.z);
                        const double pdf = bounded != 0
                                               ? boundedReflectionPdf(o, i, alpha)
                                               : reference::ggxG1(o, alpha) * reference::ggxD(m, alpha) / (4.0 * o.z);
                        const double weight = f * i.z / pdf;
                        sum += weight;
                        sumSquares += weight * weight;
                    }
                    mean[bounded] = sum / kSamples;
                    variance[bounded] = (sumSquares / kSamples) - (mean[bounded] * mean[bounded]);
                    accepted[bounded] /= kSamples;
                }
                CAPTURE(alpha);
                CAPTURE(degrees);
                MESSAGE("alpha ", alpha, " at ", degrees, " degrees: E ", mean[0], " / ", mean[1], ", accepted ",
                        accepted[0], " / ", accepted[1], ", variance ", variance[0], " / ", variance[1]);
                // Both estimate the same integral; the bounded sampler only removes samples that would score 0.
                CHECK(std::abs(mean[0] - mean[1]) < 5.0 * std::sqrt((variance[0] + variance[1]) / kSamples) + 1e-6);
                CHECK(variance[1] <= (variance[0] * 1.01) + 1e-9);
                CHECK(accepted[1] >= accepted[0] - 1e-3);
            }
        }
        gpu.resources->destroy(directionBuffer);
    });
}
