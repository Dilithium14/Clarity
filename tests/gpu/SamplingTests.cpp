// The reference mode's sampling on the GPU against the host: Owen-scrambled Sobol bit for bit, emitter selection by
// the alias table, and the emitter records of a real scene; and ReSTIR's reservoir core.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "common/RandomEmitters.h"
#include "common/Statistics.h"
#include "core/Reservoir.h"
#include "core/Sobol.h"
#include "graph/RenderGraph.h"
#include "renderer/Reference.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "scene/AliasTable.h"
#include "scene/EmissionProfile.h"
#include "scene/GpuScene.h"
#include "scene/LightBvh.h"
#include "scene/Package.h"
#include "shared/SamplingTestStructs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <numbers>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace vcpt;
using vcpt::test::createKernel;
using vcpt::test::GpuContext;
using vcpt::test::readbackBuffer;
using vcpt::test::readBuffer;
using vcpt::test::requireOk;
using vcpt::test::runGpuTest;
using vcpt::test::runKernel;

TEST_CASE("core.Sobol on the GPU produces the host's points bit for bit") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kCount = 1U << 16U;
        const rhi::PipelineHandle kernel = createKernel(gpu, "tests.Sobol");
        const rhi::BufferHandle bitsBuffer = readbackBuffer(gpu, kCount * sizeof(uint4), "sobol bits");
        const rhi::BufferHandle valuesBuffer = readbackBuffer(gpu, kCount * sizeof(float4), "sobol values");
        for (const uint32_t seed : {0U, 1U, 0x9e3779b9U}) {
            for (const uint32_t firstIndex : {0U, 0xffff0000U}) {
                const shared::SobolTestParams params{
                    .bits = gpu.resources->buffer(bitsBuffer).address,
                    .values = gpu.resources->buffer(valuesBuffer).address,
                    .firstIndex = firstIndex,
                    .count = kCount,
                    .seed = seed,
                    .pad0 = 0,
                };
                runKernel(gpu, kernel, params, kCount, {}, {bitsBuffer, valuesBuffer});
                const std::vector<uint4> bits = readBuffer<uint4>(gpu, bitsBuffer, kCount);
                const std::vector<float4> values = readBuffer<float4>(gpu, valuesBuffer, kCount);
                size_t mismatches = 0;
                for (uint32_t i = 0; i < kCount; ++i) {
                    const uint4 expected = sobol4dBits(firstIndex + i, seed);
                    const float4 expectedValue = sobol4d(firstIndex + i, seed);
                    const bool same = bits[i].x == expected.x && bits[i].y == expected.y && bits[i].z == expected.z &&
                                      bits[i].w == expected.w && values[i].x == expectedValue.x &&
                                      values[i].y == expectedValue.y && values[i].z == expectedValue.z &&
                                      values[i].w == expectedValue.w;
                    mismatches += same ? 0 : 1;
                }
                CAPTURE(seed);
                CAPTURE(firstIndex);
                CHECK(mismatches == 0);
            }
        }
        gpu.resources->destroy(bitsBuffer);
        gpu.resources->destroy(valuesBuffer);
    });
}

TEST_CASE("core.Lights selects emitters on the GPU exactly as the host's alias table does") {
    runGpuTest([](GpuContext& gpu) {
        std::vector<float> weights;
        weights.reserve(1000);
        for (int i = 0; i < 1000; ++i) {
            weights.push_back(static_cast<float>(1 + ((i * 7919) % 97)) * (i % 13 == 0 ? 0.0F : 1.0F));
        }
        const std::vector<shared::GpuAliasBin> bins = requireOk(scene::buildAliasTable(weights));
        constexpr uint32_t kCount = 1U << 18U;
        std::vector<float> inputs;
        inputs.reserve(kCount);
        for (uint32_t i = 0; i < kCount; ++i) {
            inputs.push_back(sobol4d(i, 5).x);
        }
        const rhi::BufferHandle binBuffer =
            vcpt::test::uploadBuffer(gpu, std::span<const shared::GpuAliasBin>(bins), "alias bins");
        const rhi::BufferHandle inputBuffer = vcpt::test::uploadBuffer(gpu, std::span<const float>(inputs), "inputs");
        const rhi::BufferHandle outputBuffer = readbackBuffer(gpu, kCount * sizeof(float2), "selections");
        const shared::EmitterSelectionParams params{
            .bins = gpu.resources->buffer(binBuffer).address,
            .inputs = gpu.resources->buffer(inputBuffer).address,
            .outputs = gpu.resources->buffer(outputBuffer).address,
            .binCount = static_cast<uint32_t>(bins.size()),
            .count = kCount,
        };
        runKernel(gpu, createKernel(gpu, "tests.EmitterSelection"), params, kCount, {binBuffer, inputBuffer},
                  {outputBuffer});
        const std::vector<float2> outputs = readBuffer<float2>(gpu, outputBuffer, kCount);
        size_t mismatches = 0;
        std::vector<double> counts(bins.size(), 0.0);
        for (uint32_t i = 0; i < kCount; ++i) {
            const auto chosen = std::bit_cast<uint32_t>(outputs[i].x);
            const uint32_t expected = scene::sampleAliasTable(bins, inputs[i]);
            mismatches += chosen == expected && outputs[i].y == bins[expected].pmf ? 0 : 1;
            counts[std::min<size_t>(chosen, bins.size() - 1)] += 1.0;
        }
        CHECK(mismatches == 0);
        // And the frequencies follow the weights: a chi-square against the PMF.
        std::vector<double> expected;
        expected.reserve(bins.size());
        for (const shared::GpuAliasBin& bin : bins) {
            expected.push_back(static_cast<double>(bin.pmf) * kCount);
        }
        const test::ChiSquareResult result = test::chiSquareTest(counts, expected, 0.01);
        INFO(result.message);
        CHECK_FALSE(result.rejected);
        for (const rhi::BufferHandle buffer : {binBuffer, inputBuffer, outputBuffer}) {
            gpu.resources->destroy(buffer);
        }
    });
}

// The Slang light BVH against the host's (the design notes, step 2): the same choice for the same u,
// the same probabilities from sampling and from the PMF query, and GPU frequencies that follow the host's PMFs.
TEST_CASE("core.LightBvh samples and reports PMFs on the GPU as the host's light BVH does") {
    runGpuTest([](GpuContext& gpu) {
        const std::vector<test::TestEmitter> emitters = test::randomEmitters(300, 61);
        const scene::LightBvh bvh = requireOk(scene::buildLightBvh(test::boundsOf(emitters)));
        const std::vector<test::ShadingPoint> points = test::randomPoints(16, 62);
        constexpr uint32_t kSamplesPerPoint = 1U << 16U;
        const auto count = static_cast<uint32_t>(points.size()) * kSamplesPerPoint;
        const auto emitterCount = static_cast<uint32_t>(emitters.size());
        std::vector<float4> pointData;
        for (const test::ShadingPoint& p : points) {
            pointData.push_back({.x = p.position.x, .y = p.position.y, .z = p.position.z, .w = 0.0F});
            pointData.push_back({.x = p.normal.x, .y = p.normal.y, .z = p.normal.z, .w = 0.0F});
        }
        std::vector<float> inputs;
        inputs.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            inputs.push_back(sobol4d(i % kSamplesPerPoint, 7 + (i / kSamplesPerPoint)).x);
        }
        const rhi::BufferHandle nodeBuffer =
            vcpt::test::uploadBuffer(gpu, std::span<const shared::GpuLightNode>(bvh.nodes), "light nodes");
        const rhi::BufferHandle trailBuffer =
            vcpt::test::uploadBuffer(gpu, std::span<const uint2>(bvh.trails), "trails");
        const rhi::BufferHandle pointBuffer =
            vcpt::test::uploadBuffer(gpu, std::span<const float4>(pointData), "points");
        const rhi::BufferHandle inputBuffer = vcpt::test::uploadBuffer(gpu, std::span<const float>(inputs), "inputs");
        const rhi::BufferHandle outputBuffer = readbackBuffer(gpu, count * sizeof(float4), "choices");
        const shared::LightBvhSelectionParams params{
            .nodes = gpu.resources->buffer(nodeBuffer).address,
            .trails = gpu.resources->buffer(trailBuffer).address,
            .points = gpu.resources->buffer(pointBuffer).address,
            .inputs = gpu.resources->buffer(inputBuffer).address,
            .outputs = gpu.resources->buffer(outputBuffer).address,
            .emitterCount = emitterCount,
            .samplesPerPoint = kSamplesPerPoint,
            .count = count,
            .pad0 = 0,
        };
        runKernel(gpu, createKernel(gpu, "tests.LightBvhSelection"), params, count,
                  {nodeBuffer, trailBuffer, pointBuffer, inputBuffer}, {outputBuffer});
        const std::vector<float4> outputs = readBuffer<float4>(gpu, outputBuffer, count);

        // Float results may differ in the last bits between compilers (contraction, sqrt), so a u right at a
        // child's boundary may go the other way: allow 1 in 10,000 choices to differ, and probabilities to 1e-4.
        const auto close = [](float a, float b) {
            return std::abs(a - b) <= 1e-4F * std::max(std::abs(b), 1e-6F);
        };
        const double level = test::sidakLevel(0.01, static_cast<uint32_t>(points.size()));
        for (uint32_t p = 0; p < points.size(); ++p) {
            CAPTURE(p);
            const test::ShadingPoint& point = points[p];
            std::vector<double> observed(emitterCount + 1, 0.0);
            std::vector<double> expected(emitterCount + 1, 0.0);
            double total = 0.0;
            for (uint32_t e = 0; e < emitterCount; ++e) {
                expected[e] = scene::lightBvhPmf(bvh.nodes, bvh.trails, point.position, point.normal, e);
                total += expected[e];
            }
            expected.back() = std::max(0.0, 1.0 - total);
            uint32_t differentChoices = 0;
            uint32_t badPmfs = 0;
            for (uint32_t k = 0; k < kSamplesPerPoint; ++k) {
                const uint32_t i = (p * kSamplesPerPoint) + k;
                const float4 out = outputs[i];
                const auto host = scene::sampleLightBvh(bvh.nodes, point.position, point.normal, inputs[i]);
                const bool gpuChose = out.y > 0.0F;
                const auto chosen = std::bit_cast<uint32_t>(out.x);
                if (gpuChose != host.has_value() || (gpuChose && chosen != host->emitter)) {
                    ++differentChoices;
                } else if (gpuChose && (!close(out.y, host->pmf) || !close(out.z, host->pmf))) {
                    ++badPmfs;
                }
                if (!close(out.w, static_cast<float>(expected[i % emitterCount]))) {
                    ++badPmfs;
                }
                observed[gpuChose ? std::min(chosen, emitterCount) : emitterCount] += 1.0;
            }
            CHECK(differentChoices <= kSamplesPerPoint / 10000);
            CHECK(badPmfs == 0);
            for (double& x : expected) {
                x *= kSamplesPerPoint;
            }
            if (std::ranges::count_if(expected, [](double x) { return x > 0.0; }) < 2) {
                CHECK(observed == expected);
                continue;
            }
            const test::ChiSquareResult result = test::chiSquareTest(observed, expected, level);
            INFO(result.message);
            CHECK_FALSE(result.rejected);
        }
        for (const rhi::BufferHandle buffer : {nodeBuffer, trailBuffer, pointBuffer, inputBuffer, outputBuffer}) {
            gpu.resources->destroy(buffer);
        }
    });
}

TEST_CASE("the Cornell box's emitters are its light's two triangles, found again from their hits") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package =
            requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / "cornell_box.vcscene"));
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const scene::GpuSceneStats stats = gpuScene->stats();
        CHECK(stats.emitters == 2);
        CHECK(stats.lightNodes == 3); // the light BVH: a root over the two triangles
        // Area 0.130 x 0.105 m, radiance (17, 12, 4) cd/m2 stored as (0.17, 0.12, 0.04), one-sided:
        // power = area x luminance x pi.
        const double luminance = (0.2126 * 0.17) + (0.7152 * 0.12) + (0.0722 * 0.04);
        CHECK(stats.emittedPower == doctest::Approx(0.130 * 0.105 * luminance * std::numbers::pi).epsilon(1e-5));

        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const rhi::PipelineHandle kernel = createKernel(gpu, "tests.EmitterLookup");
        const rhi::BufferHandle resultBuffer = readbackBuffer(gpu, stats.emitters * sizeof(uint32_t), "lookups");
        vcpt::test::runFrame(gpu, [&](const rhi::Frame& frame) {
            const scene::SceneBindings bindings = requireOk(gpuScene->declareFrame(graph, *frame.transient));
            REQUIRE(bindings.emitterCount == 2);
            const graph::BufferRef results = graph.importBuffer(resultBuffer);
            std::vector<graph::Access> accesses = bindings.reads;
            accesses.push_back(use(results, graph::Usage::ComputeWrite));
            graph.addPass("emitter lookup", std::move(accesses), [&](graph::PassContext& context) -> Result<> {
                const shared::EmitterLookupParams params{
                    .emitters = bindings.emitters,
                    .instances = bindings.instances,
                    .geometries = bindings.geometries,
                    .results = context.buffer(results).address,
                    .count = bindings.emitterCount,
                    .pad0 = 0,
                };
                return context.commands().dispatch(kernel, params, 1);
            });
            graph.addPass("read back", {use(results, graph::Usage::HostRead)},
                          [](graph::PassContext&) -> Result<> { return {}; });
            requireOk(graph.execute(frame));
        });
        requireOk(gpu.frames->waitIdle());
        const std::vector<uint32_t> results = readBuffer<uint32_t>(gpu, resultBuffer, stats.emitters);
        for (uint32_t i = 0; i < results.size(); ++i) {
            CHECK(results[i] == i);
        }
        gpu.resources->destroy(resultBuffer);
    });
}

// Dispersion's spectral pieces (M10 step 7, decision 0199): the weights of wavelengths drawn by core.Spectral average
// to white (a flat spectrum stays white), never go negative, and cover the visible range; the density integrates to 1
// over it; and the Cauchy fit gives the material's IOR at the d line and its Abbe number back, V = (n_d - 1) /
// (n_F - n_C), as KHR_materials_dispersion's 20 / V.
TEST_CASE("core.Spectral: wavelength weights average to white, and the dispersed IOR keeps n_d and the Abbe number") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kCount = 1U << 16U;
        constexpr size_t kOutputs = size_t{2} * kCount;
        const rhi::BufferHandle outputBuffer = readbackBuffer(gpu, kOutputs * sizeof(float4), "spectral");
        const rhi::PipelineHandle kernel = createKernel(gpu, "tests.Spectral");
        for (const auto& [iorD, abbe] : {std::pair{1.5F, 10.0F}, std::pair{2.42F, 55.0F}, std::pair{1.33F, 64.0F}}) {
            CAPTURE(iorD);
            CAPTURE(abbe);
            const shared::SpectralTestParams params{
                .outputs = gpu.resources->buffer(outputBuffer).address,
                .iorD = iorD,
                .dispersion = 20.0F / abbe,
                .count = kCount,
                .pad0 = 0,
            };
            runKernel(gpu, kernel, params, kCount, {}, {outputBuffer});
            const std::vector<float4> outputs = readBuffer<float4>(gpu, outputBuffer, kOutputs);
            std::array<double, 3> mean{};
            float lowest = 1e9F;
            float highest = 0.0F;
            float negative = 0.0F;
            double inversePdf = 0.0;
            for (uint32_t i = 0; i < kCount; ++i) {
                const float4 weight = outputs[size_t{2} * i];
                for (size_t k = 0; k < 3; ++k) {
                    mean[k] += weight[k] / kCount;
                    negative = std::min(negative, weight[k]);
                }
                lowest = std::min(lowest, weight.w);
                highest = std::max(highest, weight.w);
                inversePdf += 1.0 / outputs[(size_t{2} * i) + 1].x / kCount;
            }
            // Stratified u: the means are quadrature over the inverse distribution, close to exact.
            CHECK(mean[0] == doctest::Approx(1.0).epsilon(2e-3));
            CHECK(mean[1] == doctest::Approx(1.0).epsilon(2e-3));
            CHECK(mean[2] == doctest::Approx(1.0).epsilon(2e-3));
            CHECK(negative >= 0.0F);
            CHECK(lowest < 362.0F);
            CHECK(highest > 828.0F);
            CHECK(inversePdf == doctest::Approx(830.0 - 360.0).epsilon(2e-3)); // E[1 / p] is the range's length
            const float4 iors = outputs[1];
            CHECK(iors.z == doctest::Approx(iorD).epsilon(1e-5));
            CHECK((iorD - 1.0F) / (iors.y - iors.w) == doctest::Approx(abbe).epsilon(1e-3));
        }
    });
}

// The shaders' emission profile is the host's (scene/EmissionProfile), whose integral gives the emitters' power: the
// unit tests check that integral against Monte Carlo, so together they tie the power to the light the GPU emits.
TEST_CASE("core.Emission's emission profile is the host's, at every angle") {
    runGpuTest([](GpuContext& gpu) {
        std::vector<float> inputs;
        for (int i = -200; i <= 1000; ++i) {
            inputs.push_back(static_cast<float>(i) / 1000.0F);
        }
        const auto count = static_cast<uint32_t>(inputs.size());
        const rhi::BufferHandle inputBuffer = vcpt::test::uploadBuffer(gpu, std::span<const float>(inputs), "inputs");
        const rhi::BufferHandle outputBuffer = readbackBuffer(gpu, count * sizeof(float), "profile");
        const rhi::PipelineHandle kernel = createKernel(gpu, "tests.EmissionProfile");
        // (inner, outer) in degrees; outer 0 is no profile.
        for (const auto& [inner, outer] : {std::pair{15.0F, 35.0F}, std::pair{0.0F, 90.0F}, std::pair{0.0F, 5.0F},
                                           std::pair{80.0F, 90.0F}, std::pair{0.0F, 0.0F}}) {
            CAPTURE(inner);
            CAPTURE(outer);
            const scene::EmissionProfile profile =
                scene::emissionProfile(scene::Material{.emissionInnerAngle = inner, .emissionOuterAngle = outer});
            const shared::EmissionProfileParams params{
                .inputs = gpu.resources->buffer(inputBuffer).address,
                .outputs = gpu.resources->buffer(outputBuffer).address,
                .cosInner = profile.cosInner,
                .cosOuter = profile.cosOuter,
                .count = count,
                .pad0 = 0,
            };
            runKernel(gpu, kernel, params, count, {inputBuffer}, {outputBuffer});
            const std::vector<float> outputs = readBuffer<float>(gpu, outputBuffer, count);
            float worst = 0.0F;
            for (uint32_t i = 0; i < count; ++i) {
                worst = std::max(worst, std::abs(outputs[i] - scene::emissionProfileWeight(profile, inputs[i])));
            }
            CHECK(worst <= 1e-6F);
        }
        gpu.resources->destroy(inputBuffer);
        gpu.resources->destroy(outputBuffer);
    });
}

// The spotlight scene (tools/scenes/make_test_scenes.py): a one-sided 0.2 m spot of radiance (300, 280, 240) with a
// 15/35 degree profile, and a two-sided 0.3 x 0.2 m panel of (20, 30, 40) with a 0/60 degree one. Their power takes Ψ
// in place of π, and the light BVH's cones stop at their outer angles.
TEST_CASE("a profiled emitter's power uses its profile's integral, and its light bounds its outer angle") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package =
            requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / "spotlight.vcscene"));
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const auto profile = [](float inner, float outer) {
            return scene::emissionProfile(scene::Material{.emissionInnerAngle = inner, .emissionOuterAngle = outer});
        };
        const scene::EmissionProfile spot = profile(15.0F, 35.0F);
        const scene::EmissionProfile panel = profile(0.0F, 60.0F);
        const double expected =
            (0.2 * 0.2 * luminance(float3{300.0F, 280.0F, 240.0F}) * scene::emissionProfilePower(spot)) +
            (2.0 * 0.3 * 0.2 * luminance(float3{20.0F, 30.0F, 40.0F}) * scene::emissionProfilePower(panel));
        const scene::GpuSceneStats stats = gpuScene->stats();
        CHECK(stats.emitters == 4);
        CHECK(stats.emittedPower == doctest::Approx(expected).epsilon(1e-5));
        // Every leaf's cone: θ_e is its emitter's outer angle.
        size_t spotLeaves = 0;
        size_t panelLeaves = 0;
        for (const shared::GpuLightNode& node : gpuScene->lightBvh().nodes) {
            if ((node.flags & VCPT_LIGHT_NODE_LEAF) == 0) {
                continue;
            }
            const bool twoSided = (node.flags & VCPT_LIGHT_NODE_TWO_SIDED) != 0;
            CHECK(node.cosThetaE == (twoSided ? panel.cosOuter : spot.cosOuter));
            (twoSided ? panelLeaves : spotLeaves) += 1;
        }
        CHECK(spotLeaves == 2);
        CHECK(panelLeaves == 2);
    });
}

TEST_CASE("a textured emitter's power is its image's, triangle by triangle") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package =
            requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / "textured_emitter.vcscene"));
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const scene::GpuSceneStats stats = gpuScene->stats();
        // The screen: 2 x 1 m in 64 triangles, stored radiance 30 times its image (tools/scenes/make_test_scenes.py),
        // a 64 x 32 texel image of 1/1024 m² texels: a white block of 16 x 16 texels and a red one of 8 x 12, whose
        // (255, 85, 85) decodes from sRGB (IEC 61966-2-1) to (1, g, g).
        CHECK(stats.emitters == 64);
        const double g = std::pow(((85.0 / 255.0) + 0.055) / 1.055, 2.4);
        const double red = 0.2126 + ((0.7152 + 0.0722) * g);
        const double litArea = (256.0 + (red * 96.0)) / 1024.0; // m², weighted by luminance
        CHECK(stats.emittedPower == doctest::Approx(30.0 * litArea * std::numbers::pi).epsilon(1e-5));
        // Triangles that cover only black texels have zero power, so the light BVH leaves them out. Each cell's
        // diagonal runs from its top left to its bottom right; a block covering a corner quarter of a cell lies on one
        // side of it. Lit: the white block's 9 cells but two such corners (16 triangles), the red block's 4 cells but
        // one (7).
        const auto lit = static_cast<uint32_t>(
            std::ranges::count_if(package.emissionAverages, [](const float3& average) { return average != float3{}; }));
        CHECK(lit == 23);
        CHECK(stats.lightNodes == (2 * lit) - 1);
    });
}

namespace {

// Both of core.Lights' ways to pick a point on a triangle, VCPT_TRIANGLE_SAMPLING_*.
constexpr std::array<uint32_t, 2> kTriangleSamplingModes = {VCPT_TRIANGLE_SAMPLING_AREA,
                                                            VCPT_TRIANGLE_SAMPLING_SOLID_ANGLE};

using Double3 = std::array<double, 3>;

Double3 sub3(const Double3& a, const Double3& b) {
    return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

double dot3(const Double3& a, const Double3& b) {
    return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
}

Double3 cross3(const Double3& a, const Double3& b) {
    return {(a[1] * b[2]) - (a[2] * b[1]), (a[2] * b[0]) - (a[0] * b[2]), (a[0] * b[1]) - (a[1] * b[0])};
}

Double3 unit3(const Double3& a) {
    const double length = std::sqrt(dot3(a, a));
    return {a[0] / length, a[1] / length, a[2] / length};
}

// The solid angle of a triangle from `origin`, in double precision.
// Source: Van Oosterom and Strackee, "The Solid Angle of a Plane Triangle", IEEE TBME 30(2), 1983.
double solidAngle(const Double3& p0, const Double3& p1, const Double3& p2, const Double3& origin) {
    const Double3 a = unit3(sub3(p0, origin));
    const Double3 b = unit3(sub3(p1, origin));
    const Double3 c = unit3(sub3(p2, origin));
    return std::abs(2.0 * std::atan2(dot3(a, cross3(b, c)), 1.0 + dot3(a, b) + dot3(a, c) + dot3(b, c)));
}

} // namespace

// The distribution of sampled points over a triangle: the triangle is cut into K² sub-triangles (the barycentric
// grid), and each one's share of the samples is chi-squared against its exact share of the whole, by solid angle where
// core.Lights samples by solid angle and by area where it falls back (or in area mode). Each sample's pdf must also
// be the whole triangle's: 1 / Ω, or the area density converted to solid angle at that point.
TEST_CASE("core.Lights samples triangles uniformly by area, or by solid angle within its limits (chi-square)") {
    runGpuTest([](GpuContext& gpu) {
        struct Case {
            const char* name;
            std::array<Double3, 3> triangle;
            Double3 origin;
        };
        const std::array cases = {
            Case{.name = "overhead, near: 2.3 sr",
                 .triangle = {{{-0.5, 1.0, -0.5}, {0.5, 1.0, -0.5}, {0.0, 1.0, 0.6}}},
                 .origin = {0.1, 0.7, 0.0}},
            Case{.name = "a long sliver: 0.12 sr",
                 .triangle = {{{-1.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.05}}},
                 .origin = {0.0, 0.5, 0.0}},
            Case{.name = "grazing: 4.1e-4 sr, just above the lower limit",
                 .triangle = {{{-0.5, 1.0, -0.5}, {0.5, 1.0, -0.5}, {0.0, 1.0, 0.6}}},
                 .origin = {3.0, 0.98, 0.0}},
            Case{.name = "nearly a hemisphere: 6.19 sr, just under the upper limit",
                 .triangle = {{{-5.0, 1.0, -5.0}, {5.0, 1.0, -5.0}, {0.0, 1.0, 6.0}}},
                 .origin = {0.0, 0.95, 0.0}},
            Case{.name = "6.25 sr: past the upper limit, by area",
                 .triangle = {{{-5.0, 1.0, -5.0}, {5.0, 1.0, -5.0}, {0.0, 1.0, 6.0}}},
                 .origin = {0.0, 0.98, 0.0}},
            Case{.name = "5e-7 sr: under the lower limit, by area",
                 .triangle = {{{0.0, 1.0, 0.0}, {0.001, 1.0, 0.0}, {0.0, 1.0, 0.001}}},
                 .origin = {0.0, 0.0, 0.0}},
        };
        constexpr uint32_t kGrid = 12;
        constexpr uint32_t kCount = 1U << 20U;
        std::vector<float2> inputs;
        inputs.reserve(kCount);
        for (uint32_t i = 0; i < kCount; ++i) {
            const float4 u = sobol4d(i, 77);
            inputs.push_back({.x = u.x, .y = u.y});
        }
        const rhi::BufferHandle inputBuffer = vcpt::test::uploadBuffer(gpu, std::span<const float2>(inputs), "inputs");
        const rhi::BufferHandle outputBuffer = readbackBuffer(gpu, kCount * sizeof(float4), "points");
        const rhi::PipelineHandle kernel = createKernel(gpu, "tests.TriangleSampling");
        const double level = test::sidakLevel(0.01, static_cast<uint32_t>(2 * cases.size()));
        const auto toFloat3 = [](const Double3& v) {
            return float3{static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])};
        };
        for (const auto& [c, mode] : std::views::cartesian_product(cases, kTriangleSamplingModes)) {
            const std::string name = c.name;
            CAPTURE(name);
            const std::string modeName = renderer::kTriangleSamplingNames[mode];
            CAPTURE(modeName);
            const auto& [p0, p1, p2] = c.triangle;
            const double omega = solidAngle(p0, p1, p2, c.origin);
            const bool bySolidAngle = mode == VCPT_TRIANGLE_SAMPLING_SOLID_ANGLE && omega >= 3e-4 && omega <= 6.22;
            const shared::TriangleSamplingParams params{
                .inputs = gpu.resources->buffer(inputBuffer).address,
                .outputs = gpu.resources->buffer(outputBuffer).address,
                .p0 = toFloat3(p0),
                .count = kCount,
                .p1 = toFloat3(p1),
                .triangleSampling = mode,
                .p2 = toFloat3(p2),
                .pad0 = 0,
                .origin = toFloat3(c.origin),
                .pad1 = 0,
            };
            runKernel(gpu, kernel, params, kCount, {inputBuffer}, {outputBuffer});
            const std::vector<float4> outputs = readBuffer<float4>(gpu, outputBuffer, kCount);

            // The cells: sub-triangle (i, j, upper) of the barycentric grid over (b1, b2), and each one's share.
            const Double3 e1 = sub3(p1, p0);
            const Double3 e2 = sub3(p2, p0);
            const Double3 normal = cross3(e1, e2);
            const double area = 0.5 * std::sqrt(dot3(normal, normal));
            const auto at = [&](double b1, double b2) {
                return Double3{p0[0] + (b1 * e1[0]) + (b2 * e2[0]), p0[1] + (b1 * e1[1]) + (b2 * e2[1]),
                               p0[2] + (b1 * e1[2]) + (b2 * e2[2])};
            };
            std::vector<double> expected(size_t{kGrid} * kGrid * 2, 0.0);
            for (uint32_t i = 0; i < kGrid; ++i) {
                for (uint32_t j = 0; i + j < kGrid; ++j) {
                    const double g = 1.0 / kGrid;
                    const std::array<std::array<Double3, 3>, 2> halves = {
                        {{at(i * g, j * g), at((i + 1) * g, j * g), at(i * g, (j + 1) * g)},
                         {at((i + 1) * g, j * g), at((i + 1) * g, (j + 1) * g), at(i * g, (j + 1) * g)}}};
                    for (size_t h = 0; h < 2; ++h) {
                        if (h == 1 && i + j + 1 >= kGrid) {
                            continue; // the diagonal row has no upper half
                        }
                        const double share =
                            bySolidAngle ? solidAngle(halves[h][0], halves[h][1], halves[h][2], c.origin) / omega
                                         : 1.0 / (kGrid * kGrid);
                        expected[(((size_t{i} * kGrid) + j) * 2) + h] = share * kCount;
                    }
                }
            }
            std::vector<double> observed(expected.size(), 0.0);
            uint32_t invalid = 0;
            uint32_t badPdfs = 0;
            for (const float4& out : outputs) {
                if (!(out.w > 0.0F)) {
                    ++invalid;
                    continue;
                }
                // The point's barycentrics, by least squares against the two edges (exact in the triangle's plane).
                const Double3 d = sub3(Double3{out.x, out.y, out.z}, p0);
                const double e11 = dot3(e1, e1);
                const double e12 = dot3(e1, e2);
                const double e22 = dot3(e2, e2);
                const double d1 = dot3(d, e1);
                const double d2 = dot3(d, e2);
                const double determinant = (e11 * e22) - (e12 * e12);
                const double b1 = std::clamp(((e22 * d1) - (e12 * d2)) / determinant, 0.0, 1.0);
                const double b2 = std::clamp(((e11 * d2) - (e12 * d1)) / determinant, 0.0, 1.0);
                const auto i = std::min(static_cast<uint32_t>(b1 * kGrid), kGrid - 1);
                const auto j = std::min(static_cast<uint32_t>(b2 * kGrid), kGrid - 1 - i);
                const bool upper = (b1 * kGrid) - i + (b2 * kGrid) - j > 1.0 && i + j + 1 < kGrid;
                observed[(((size_t{i} * kGrid) + j) * 2) + (upper ? 1 : 0)] += 1.0;
                // The density: 1 / Ω, or 1 / A converted to solid angle at this point.
                const Double3 toPoint = sub3(Double3{out.x, out.y, out.z}, c.origin);
                const double distanceSquared = dot3(toPoint, toPoint);
                const double cosine = std::abs(dot3(unit3(normal), toPoint)) / std::sqrt(distanceSquared);
                const double pdf = bySolidAngle ? 1.0 / omega : distanceSquared / (area * cosine);
                badPdfs += std::abs(out.w - pdf) <= 2e-3 * pdf ? 0 : 1;
            }
            CHECK(invalid <= kCount / 100000);
            CHECK(badPdfs == 0);
            const test::ChiSquareResult result = test::chiSquareTest(observed, expected, level);
            INFO(result.message);
            CHECK_FALSE(result.rejected);
        }
        gpu.resources->destroy(inputBuffer);
        gpu.resources->destroy(outputBuffer);
    });
}

namespace {

// Irradiance at x (normal n) from a polygon of constant radiance L, in closed form: Lambert's formula,
// E = L / 2 · Σ γ_i (n · m_i), with r_i the unit directions to the vertices, γ_i the angle between r_i and r_{i+1} and
// m_i the unit normal of their plane. The sign follows the winding; the magnitude is what a visible polygon gives.
// Source: Lambert, "Photometria", 1760; as in Arvo, "Analytic Methods for Simulated Light Transport", 1995, eq. 3.9.
double polygonIrradiance(std::span<const std::array<double, 3>> vertices, const std::array<double, 3>& x,
                         const std::array<double, 3>& n, double radiance) {
    const auto sub = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return std::array{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    };
    const auto dot = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
    };
    const auto unit = [&](const std::array<double, 3>& a) {
        const double length = std::sqrt(dot(a, a));
        return std::array{a[0] / length, a[1] / length, a[2] / length};
    };
    double sum = 0.0;
    for (size_t i = 0; i < vertices.size(); ++i) {
        const std::array<double, 3> a = unit(sub(vertices[i], x));
        const std::array<double, 3> b = unit(sub(vertices[(i + 1) % vertices.size()], x));
        const std::array<double, 3> c{(a[1] * b[2]) - (a[2] * b[1]), (a[2] * b[0]) - (a[0] * b[2]),
                                      (a[0] * b[1]) - (a[1] * b[0])};
        sum += std::acos(std::clamp(dot(a, b), -1.0, 1.0)) * dot(n, unit(c));
    }
    return std::abs(0.5 * radiance * sum);
}

} // namespace

TEST_CASE("light sampling a triangle gives the irradiance of Lambert's polygon formula") {
    runGpuTest([](GpuContext& gpu) {
        struct Case {
            const char* name;
            std::array<std::array<double, 3>, 3> triangle;
            std::array<double, 3> origin;
            std::array<double, 3> normal;
            bool twoSided;
            bool facesAway;
        };
        // The triangles wind so their normal (p1 − p0) × (p2 − p0) faces −y, down toward receivers below, unless
        // a case says it faces away.
        const std::array<std::array<double, 3>, 3> overhead = {{{-0.5, 1.0, -0.5}, {0.5, 1.0, -0.5}, {0.0, 1.0, 0.6}}};
        const std::array<std::array<double, 3>, 3> flipped = {{{-0.5, 1.0, -0.5}, {0.0, 1.0, 0.6}, {0.5, 1.0, -0.5}}};
        const auto make = [](const char* name, const std::array<std::array<double, 3>, 3>& triangle,
                             std::array<double, 3> origin, std::array<double, 3> normal, bool twoSided,
                             bool facesAway) {
            return Case{.name = name,
                        .triangle = triangle,
                        .origin = origin,
                        .normal = normal,
                        .twoSided = twoSided,
                        .facesAway = facesAway};
        };
        // Sampled by solid angle except where noted (useSolidAngleSampling's limits are 3e-4 and 6.22 sr).
        const std::array<std::array<double, 3>, 3> sliver = {{{-1.0, 1.0, 0.0}, {1.0, 1.0, 0.0}, {0.0, 1.0, 0.05}}};
        const std::array<std::array<double, 3>, 3> large = {{{-3.0, 1.0, -3.0}, {3.0, 1.0, -3.0}, {0.0, 1.0, 4.0}}};
        const std::array<std::array<double, 3>, 3> tiny = {{{0.0, 1.0, 0.0}, {0.001, 1.0, 0.0}, {0.0, 1.0, 0.001}}};
        const std::array cases = {
            make("overhead, near", overhead, {0.1, 0.7, 0.0}, {0.0, 1.0, 0.0}, false, false),
            make("overhead, far", overhead, {0.2, -4.0, 0.3}, {0.0, 1.0, 0.0}, false, false),
            make("tilted receiver", overhead, {0.0, 0.5, 0.0}, {0.6, 0.8, 0.0}, false, false),
            make("grazing: the receiver nearly in the emitter's plane", overhead, {3.0, 0.98, 0.0}, {-1.0, 0.0, 0.0},
                 false, false),
            make("one-sided, seen from behind", flipped, {0.1, 0.7, 0.0}, {0.0, 1.0, 0.0}, false, true),
            make("two-sided, seen from behind", flipped, {0.1, 0.7, 0.0}, {0.0, 1.0, 0.0}, true, false),
            make("a long sliver", sliver, {0.0, 0.5, 0.0}, {0.0, 1.0, 0.0}, false, false),
            make("large and close: 5.2 sr", large, {0.0, 0.6, 0.0}, {0.0, 1.0, 0.0}, false, false),
            make("tiny: 5e-7 sr, so by area in both modes", tiny, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, false, false),
        };
        constexpr uint32_t kReplicates = 32;
        constexpr uint32_t kSamples = 4096;
        constexpr float kRadiance = 2.5F;
        const rhi::PipelineHandle kernel = createKernel(gpu, "tests.LightIrradiance");
        const rhi::BufferHandle sumBuffer = readbackBuffer(gpu, kReplicates * sizeof(float), "irradiance sums");
        const double quantile = test::furnaceQuantile(1e-3, static_cast<uint32_t>(2 * cases.size()), kReplicates);
        const auto toFloat3 = [](const std::array<double, 3>& v) {
            return float3{static_cast<float>(v[0]), static_cast<float>(v[1]), static_cast<float>(v[2])};
        };
        for (const auto& [c, mode] : std::views::cartesian_product(cases, kTriangleSamplingModes)) {
            const std::string name = c.name;
            CAPTURE(name);
            const std::string modeName = renderer::kTriangleSamplingNames[mode];
            CAPTURE(modeName);
            const shared::LightIrradianceParams params{
                .sums = gpu.resources->buffer(sumBuffer).address,
                .p0 = toFloat3(c.triangle[0]),
                .radiance = kRadiance,
                .p1 = toFloat3(c.triangle[1]),
                .twoSided = c.twoSided ? 1U : 0U,
                .p2 = toFloat3(c.triangle[2]),
                .samples = kSamples,
                .origin = toFloat3(c.origin),
                .replicates = kReplicates,
                .normal = toFloat3(c.normal),
                .seed = 1000,
                .triangleSampling = mode,
                .pad0 = 0,
            };
            runKernel(gpu, kernel, params, kReplicates, {}, {sumBuffer});
            const std::vector<float> sums = readBuffer<float>(gpu, sumBuffer, kReplicates);
            double mean = 0.0;
            for (const float sum : sums) {
                mean += sum / static_cast<double>(kSamples) / kReplicates;
            }
            double variance = 0.0;
            for (const float sum : sums) {
                const double replicate = sum / static_cast<double>(kSamples);
                variance += (replicate - mean) * (replicate - mean);
            }
            const double standardError = std::sqrt(variance / (kReplicates - 1) / kReplicates);
            const double expected = c.facesAway ? 0.0 : polygonIrradiance(c.triangle, c.origin, c.normal, kRadiance);
            CAPTURE(mean);
            CAPTURE(expected);
            CAPTURE(standardError);
            if (c.facesAway) {
                CHECK(mean == 0.0);
            } else {
                CHECK(expected > 0.0);
                // The t bound, plus float32 rounding of the per-sample estimates.
                CHECK(std::abs(mean - expected) <= (quantile * standardError) + (1e-5 * expected));
            }
        }
        gpu.resources->destroy(sumBuffer);
    });
}

TEST_CASE("the Cornell box's light, loaded from the scene tables, faces down with its area and radiance") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package =
            requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / "cornell_box.vcscene"));
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const rhi::PipelineHandle kernel = createKernel(gpu, "tests.EmitterGeometry");
        const rhi::BufferHandle resultBuffer = readbackBuffer(gpu, 4 * sizeof(float4), "emitter geometry");
        vcpt::test::runFrame(gpu, [&](const rhi::Frame& frame) {
            const scene::SceneBindings bindings = requireOk(gpuScene->declareFrame(graph, *frame.transient));
            const graph::BufferRef results = graph.importBuffer(resultBuffer);
            std::vector<graph::Access> accesses = bindings.reads;
            accesses.push_back(use(results, graph::Usage::ComputeWrite));
            graph.addPass("emitter geometry", std::move(accesses), [&](graph::PassContext& context) -> Result<> {
                const shared::EmitterGeometryParams params{
                    .emitters = bindings.emitters,
                    .instances = bindings.instances,
                    .geometries = bindings.geometries,
                    .materials = bindings.materials,
                    .lightGroups = bindings.lightGroups,
                    .results = context.buffer(results).address,
                    .count = bindings.emitterCount,
                    .pad0 = 0,
                };
                return context.commands().dispatch(kernel, params, 1);
            });
            graph.addPass("read back", {use(results, graph::Usage::HostRead)},
                          [](graph::PassContext&) -> Result<> { return {}; });
            requireOk(graph.execute(frame));
        });
        requireOk(gpu.frames->waitIdle());
        const std::vector<float4> results = readBuffer<float4>(gpu, resultBuffer, 4);
        double area = 0.0;
        for (uint32_t e = 0; e < 2; ++e) {
            const float4 geometry = results[size_t{e} * 2];
            const float4 radiance = results[(size_t{e} * 2) + 1];
            CHECK(geometry.x == doctest::Approx(0.0).epsilon(1e-6));
            CHECK(geometry.y == doctest::Approx(-1.0).epsilon(1e-6)); // the ceiling light faces down
            CHECK(geometry.z == doctest::Approx(0.0).epsilon(1e-6));
            area += geometry.w;
            CHECK(radiance.x == doctest::Approx(0.17).epsilon(1e-5)); // (17, 12, 4) cd/m² in stored units
            CHECK(radiance.y == doctest::Approx(0.12).epsilon(1e-5));
            CHECK(radiance.z == doctest::Approx(0.04).epsilon(1e-5));
            CHECK(radiance.w == 0.0F); // one-sided
        }
        CHECK(area == doctest::Approx(0.130 * 0.105).epsilon(1e-5));
        gpu.resources->destroy(resultBuffer);
    });
}

// ReSTIR's reservoir core on the GPU against the host's copy (the design notes, step 3): the same
// selections, M and packed bits for the same inputs, W to division rounding; the selections' frequencies against the
// weights, both streamed and combined; the measure conversion and the barycentric packing.
TEST_CASE("core.Reservoir on the GPU streams, combines and packs as the host does") {
    runGpuTest([](GpuContext& gpu) {
        // Sixteen candidates at emitters up to the largest the packed form holds. Barycentrics come quantized, as
        // candidate generation quantizes them; one weight is zero and one NaN, which count toward M only.
        constexpr uint32_t kCandidates = 16;
        constexpr uint32_t kSplit = 6;
        constexpr uint32_t kZeroWeight = 3;
        constexpr uint32_t kNanWeight = 9;
        constexpr uint32_t kFirstEmitter = kReservoirEmitterMask - kCandidates + 1;
        constexpr uint32_t kCount = 1U << 17U;
        std::mt19937 random(53);
        std::uniform_real_distribution<float> range(0.05F, 4.0F);
        std::vector<float4> candidates;
        for (uint32_t k = 0; k < kCandidates; ++k) {
            const float2 b = quantizeBarycentrics({range(random) / 8.0F, range(random) / 8.0F});
            const float targetPdf = range(random);
            const float weight = k == kZeroWeight  ? 0.0F
                                 : k == kNanWeight ? std::numeric_limits<float>::quiet_NaN()
                                                   : range(random);
            candidates.push_back({.x = b.x, .y = b.y, .z = targetPdf, .w = weight});
        }
        std::vector<float> inputs;
        inputs.reserve(static_cast<size_t>(kCount) * (kCandidates + 2));
        for (uint32_t i = 0; i < kCount * (kCandidates + 2); ++i) {
            inputs.push_back(static_cast<float>(random() >> 8U) * 0x1p-24F);
        }
        // Conversions: random geometry, plus a zero distance and a NaN density.
        constexpr uint32_t kConversions = 4096;
        std::uniform_real_distribution<float> coordinate(-3.0F, 3.0F);
        std::vector<float4> conversions;
        for (uint32_t i = 0; i < kConversions; ++i) {
            const float3 origin{coordinate(random), coordinate(random), coordinate(random)};
            float3 point{coordinate(random), coordinate(random), coordinate(random)};
            float pdf = range(random) * 10.0F;
            if (i == 1) {
                point = origin;
            }
            if (i == 2) {
                pdf = std::numeric_limits<float>::quiet_NaN();
            }
            const float3 normal = test::randomUnit(random);
            conversions.push_back({.x = origin.x, .y = origin.y, .z = origin.z, .w = pdf});
            conversions.push_back({.x = point.x, .y = point.y, .z = point.z, .w = 0.0F});
            conversions.push_back({.x = normal.x, .y = normal.y, .z = normal.z, .w = 0.0F});
        }
        constexpr uint32_t kBarycentrics = 1U << 16U;
        std::uniform_real_distribution<float> unitRange(0.0F, 1.0F);
        std::vector<float2> barycentrics;
        for (uint32_t i = 0; i < kBarycentrics; ++i) {
            float2 b{.x = unitRange(random), .y = unitRange(random)};
            if (b.x + b.y > 1.0F) {
                b = {.x = 1.0F - b.x, .y = 1.0F - b.y};
            }
            barycentrics.push_back(b);
        }

        const rhi::BufferHandle candidateBuffer =
            vcpt::test::uploadBuffer(gpu, std::span<const float4>(candidates), "candidates");
        const rhi::BufferHandle inputBuffer = vcpt::test::uploadBuffer(gpu, std::span<const float>(inputs), "inputs");
        const rhi::BufferHandle conversionBuffer =
            vcpt::test::uploadBuffer(gpu, std::span<const float4>(conversions), "conversions");
        const rhi::BufferHandle barycentricBuffer =
            vcpt::test::uploadBuffer(gpu, std::span<const float2>(barycentrics), "barycentrics");
        const rhi::BufferHandle outputBuffer = readbackBuffer(gpu, 2ULL * kCount * sizeof(uint4), "reservoirs");
        const rhi::BufferHandle areaPdfBuffer = readbackBuffer(gpu, kConversions * sizeof(float), "area pdfs");
        const rhi::BufferHandle packedBuffer = readbackBuffer(gpu, kBarycentrics * sizeof(uint32_t), "packed");
        const shared::ReservoirTestParams params{
            .candidates = gpu.resources->buffer(candidateBuffer).address,
            .inputs = gpu.resources->buffer(inputBuffer).address,
            .outputs = gpu.resources->buffer(outputBuffer).address,
            .conversions = gpu.resources->buffer(conversionBuffer).address,
            .areaPdfs = gpu.resources->buffer(areaPdfBuffer).address,
            .barycentrics = gpu.resources->buffer(barycentricBuffer).address,
            .packedBarycentrics = gpu.resources->buffer(packedBuffer).address,
            .firstEmitter = kFirstEmitter,
            .candidateCount = kCandidates,
            .split = kSplit,
            .count = kCount,
            .conversionCount = kConversions,
            .barycentricCount = kBarycentrics,
        };
        runKernel(gpu, createKernel(gpu, "tests.Reservoir"), params, std::max(kCount, kBarycentrics),
                  {candidateBuffer, inputBuffer, conversionBuffer, barycentricBuffer},
                  {outputBuffer, areaPdfBuffer, packedBuffer});
        const std::vector<uint4> outputs = readBuffer<uint4>(gpu, outputBuffer, 2ULL * kCount);
        const std::vector<float> areaPdfs = readBuffer<float>(gpu, areaPdfBuffer, kConversions);
        const std::vector<uint32_t> packed = readBuffer<uint32_t>(gpu, packedBuffer, kBarycentrics);

        // The host replays every thread.
        const auto streamRange = [&](uint32_t first, uint32_t end, size_t inputBase) {
            Reservoir reservoir;
            for (uint32_t k = first; k < end; ++k) {
                const float4& c = candidates[k];
                streamCandidate(reservoir, kFirstEmitter + k, {c.x, c.y}, c.z, c.w, inputs[inputBase + k]);
            }
            finalizeReservoir(reservoir, static_cast<float>(reservoir.count));
            return reservoir;
        };
        const auto targetOf = [&](const Reservoir& r) {
            return r.valid ? candidates[r.emitter - kFirstEmitter].z : 0.0F;
        };
        const auto samePacked = [](const uint4& gpuValue, const uint4& host) {
            const auto gpuWeight = std::bit_cast<float>(gpuValue.z);
            const auto hostWeight = std::bit_cast<float>(host.z);
            return gpuValue.x == host.x && gpuValue.y == host.y && gpuValue.w == host.w &&
                   std::abs(gpuWeight - hostWeight) <= 1e-6F * hostWeight;
        };
        uint32_t mismatches = 0;
        uint32_t wrongCounts = 0;
        std::vector<double> streamedCounts(kCandidates, 0.0);
        std::vector<double> combinedCounts(kCandidates, 0.0);
        for (uint32_t i = 0; i < kCount; ++i) {
            const size_t inputBase = static_cast<size_t>(i) * (kCandidates + 2);
            const Reservoir streamed = streamRange(0, kCandidates, inputBase);
            const Reservoir first = unpackReservoir(packReservoir(streamRange(0, kSplit, inputBase)));
            const Reservoir second = unpackReservoir(packReservoir(streamRange(kSplit, kCandidates, inputBase)));
            Reservoir combined;
            combineReservoir(combined, first, targetOf(first), inputs[inputBase + kCandidates]);
            combineReservoir(combined, second, targetOf(second), inputs[inputBase + kCandidates + 1]);
            finalizeReservoir(combined, static_cast<float>(combined.count));
            mismatches += samePacked(outputs[2ULL * i], packReservoir(streamed)) ? 0 : 1;
            mismatches += samePacked(outputs[(2ULL * i) + 1], packReservoir(combined)) ? 0 : 1;
            const Reservoir gpuStreamed = unpackReservoir(outputs[2ULL * i]);
            const Reservoir gpuCombined = unpackReservoir(outputs[(2ULL * i) + 1]);
            wrongCounts += gpuStreamed.count == kCandidates && gpuCombined.count == kCandidates ? 0 : 1;
            // An invalid reservoir lands in the zero-weight candidate's cell, which rejects the test.
            streamedCounts[gpuStreamed.valid ? gpuStreamed.emitter - kFirstEmitter : kZeroWeight] += 1.0;
            combinedCounts[gpuCombined.valid ? gpuCombined.emitter - kFirstEmitter : kZeroWeight] += 1.0;
        }
        CHECK(mismatches == 0);
        CHECK(wrongCounts == 0);
        double total = 0.0;
        for (const float4& c : candidates) {
            total += std::isfinite(c.w) ? c.w : 0.0;
        }
        std::vector<double> expected;
        expected.reserve(candidates.size());
        for (const float4& c : candidates) {
            expected.push_back(std::isfinite(c.w) ? c.w / total * kCount : 0.0);
        }
        for (const std::vector<double>* counts : {&streamedCounts, &combinedCounts}) {
            const test::ChiSquareResult result = test::chiSquareTest(*counts, expected, 0.01);
            INFO(result.message);
            CHECK_FALSE(result.rejected);
        }

        uint32_t conversionMismatches = 0;
        for (uint32_t i = 0; i < kConversions; ++i) {
            const float4& o = conversions[3ULL * i];
            const float4& p = conversions[(3ULL * i) + 1];
            const float4& n = conversions[(3ULL * i) + 2];
            const float host = solidAngleToAreaPdf(o.w, {o.x, o.y, o.z}, {p.x, p.y, p.z}, {n.x, n.y, n.z});
            // Relative rounding, plus 1e-6 absolute in the cosine: near grazing (|cos θ_y| down to 1e-4 here) the
            // dot product's cancellation dominates, and the GPU may fuse it differently.
            const float3 toOrigin{o.x - p.x, o.y - p.y, o.z - p.z};
            const float distanceSquared = dot(toOrigin, toOrigin);
            const float tolerance = (1e-5F * host) + (1e-6F * o.w / distanceSquared);
            conversionMismatches += areaPdfs[i] == host || std::abs(areaPdfs[i] - host) <= tolerance ? 0 : 1;
        }
        CHECK(conversionMismatches == 0);
        CHECK(areaPdfs[1] == 0.0F);
        CHECK(areaPdfs[2] == 0.0F);

        // Packed barycentrics: each code within one of the host's (a fused multiply-add may round a halfway case the
        // other way), never summing past 65535.
        const auto difference = [](uint32_t a, uint32_t b) {
            return a > b ? a - b : b - a;
        };
        uint32_t codeMismatches = 0;
        uint32_t outside = 0;
        for (uint32_t i = 0; i < kBarycentrics; ++i) {
            const uint32_t host = packBarycentrics(barycentrics[i]);
            const bool close =
                difference(packed[i] & 0xFFFFU, host & 0xFFFFU) <= 1 && difference(packed[i] >> 16U, host >> 16U) <= 1;
            codeMismatches += close ? 0 : 1;
            outside += (packed[i] & 0xFFFFU) + (packed[i] >> 16U) <= 0xFFFFU ? 0 : 1;
        }
        CHECK(codeMismatches == 0);
        CHECK(outside == 0);

        for (const rhi::BufferHandle buffer : {candidateBuffer, inputBuffer, conversionBuffer, barycentricBuffer,
                                               outputBuffer, areaPdfBuffer, packedBuffer}) {
            gpu.resources->destroy(buffer);
        }
    });
}
