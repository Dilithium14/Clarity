// The post pass (renderer/Post; decisions 0058 and 0059): the Slang GT7 port against Polyphony Digital's own sample
// (the plan's acceptance criterion), the comparison tone mappers' ranges, auto-exposure's meter, keys, trimming and
// adaptation on images with known luminance, the display through GT7, and the dither.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "graph/RenderGraph.h"
#include "renderer/Post.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/ResourceManager.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

// The sample, unmodified, as the oracle (third_party/gt7). Its standard headers come first, so their include guards
// keep them out of the namespace; its main() is renamed out of the way.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
namespace gt7_sample {
#define main sampleMain         // NOLINT(readability-identifier-naming): renames the sample's main()
#include <gt7_tone_mapping.cpp> // NOLINT(bugprone-suspicious-include): the oracle is the sample's own source file
#undef main
} // namespace gt7_sample

#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <vector>

using namespace vcpt;
using graph::Usage;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

// The sample's own test inputs (linear Rec.2020 frame buffer values), then a sweep: luminances from 10^-4 to 10^4 in
// half stops, for gray, the primaries and secondaries, and a few mixtures, so the toe, the linear part, the shoulder
// and the chroma fade are all crossed.
std::vector<float3> gt7Inputs() {
    std::vector<float3> inputs = {float3{0.5F, 1.23F, 0.75F}, float3{12.3F, 34.3F, 56.9F},
                                  float3{1504.7F, 64.51F, 0.5F}, float3{0.0F, 0.0F, 0.0F}};
    const std::array hues = {float3{1.0F, 1.0F, 1.0F}, float3{1.0F, 0.0F, 0.0F}, float3{0.0F, 1.0F, 0.0F},
                             float3{0.0F, 0.0F, 1.0F}, float3{0.0F, 1.0F, 1.0F}, float3{1.0F, 0.0F, 1.0F},
                             float3{1.0F, 1.0F, 0.0F}, float3{1.0F, 0.6F, 0.4F}, float3{0.2F, 0.5F, 1.0F},
                             float3{0.9F, 0.9F, 0.05F}};
    for (int halfStop = -27; halfStop <= 27; ++halfStop) {
        const float scale = std::exp2(0.5F * static_cast<float>(halfStop));
        for (const float3& hue : hues) {
            inputs.push_back(float3{hue.x * scale, hue.y * scale, hue.z * scale});
        }
    }
    return inputs;
}

std::vector<float3> runToneMapping(GpuContext& gpu, uint32_t function, std::span<const float3> inputs,
                                   float peakLuminance = 0.0F) {
    std::vector<float4> padded;
    padded.reserve(inputs.size());
    for (const float3& input : inputs) {
        padded.push_back(float4{input.x, input.y, input.z, 1.0F});
    }
    const auto count = static_cast<uint32_t>(padded.size());
    const rhi::BufferHandle in = test::uploadBuffer<float4>(gpu, padded, "tone mapping inputs");
    const rhi::BufferHandle out = test::readbackBuffer(gpu, count * sizeof(float4), "tone mapping outputs");
    const rhi::PipelineHandle kernel = test::createKernel(gpu, "tests.ToneMapping");
    const shared::ToneMappingTestParams params{
        .inputs = gpu.resources->buffer(in).address,
        .outputs = gpu.resources->buffer(out).address,
        .count = count,
        .function = function,
        .peakLuminance = peakLuminance,
        .pad0 = 0,
    };
    test::runKernel(gpu, kernel, params, count, {in}, {out});
    const std::vector<float4> results = test::readBuffer<float4>(gpu, out, count);
    gpu.resources->destroy(in);
    gpu.resources->destroy(out);
    std::vector<float3> outputs;
    outputs.reserve(results.size());
    for (const float4& result : results) {
        outputs.push_back(float3{result.x, result.y, result.z});
    }
    return outputs;
}

float3 sampleToneMap(const gt7_sample::GT7ToneMapping& mapper, const float3& input) {
    const std::array in = {input.x, input.y, input.z};
    std::array<float, 3> out{};
    mapper.applyToneMapping(in.data(), out.data());
    return {out[0], out[1], out[2]};
}

// The largest difference between the port and the sample over every input, as a share of the display's target
// (1.0 in SDR; the peak / 100 in HDR).
double worstDifference(std::span<const float3> port, std::span<const float3> sample, double target) {
    double worst = 0.0;
    for (size_t i = 0; i < port.size(); ++i) {
        for (int c = 0; c < 3; ++c) {
            worst = std::max(worst, std::abs(static_cast<double>(port[i][c]) - sample[i][c]) / target);
        }
    }
    return worst;
}

// The sRGB transfer function. Source: IEC 61966-2-1:1999.
float linearToSrgb(float linear) {
    return linear <= 0.0031308F ? linear * 12.92F : 1.055F * std::pow(linear, 1.0F / 2.4F) - 0.055F;
}

float srgbToLinear(float encoded) {
    return encoded <= 0.04045F ? encoded / 12.92F : std::pow((encoded + 0.055F) / 1.055F, 2.4F);
}

// ITU-R BT.2087-0's matrices, as core.ToneMapping has them.
float3 rec709ToRec2020(const float3& c) {
    return {0.627403914928241F * c.x + 0.329283038616285F * c.y + 0.043313046455474F * c.z,
            0.069097289358233F * c.x + 0.919540395075459F * c.y + 0.011362315566308F * c.z,
            0.016391438875150F * c.x + 0.088013307877226F * c.y + 0.895595253247624F * c.z};
}

float3 rec2020ToRec709(const float3& c) {
    return {1.660491002108435F * c.x - 0.587641138788550F * c.y - 0.072849863319885F * c.z,
            -0.124550474521591F * c.x + 1.132899897125960F * c.y - 0.008349422604369F * c.z,
            -0.018150763354905F * c.x - 0.100578898008007F * c.y + 1.118729661363012F * c.z};
}

// A post pass and the images in front of and behind it, for one frame at a time.
class PostRunner {
public:
    PostRunner(GpuContext& gpu, VkExtent2D extent)
        : m_gpu(gpu)
        , m_extent(extent)
        , m_graph(*gpu.resources, *gpu.pipelines, *gpu.bindless)
        , m_post(requireOk(renderer::Post::create(*gpu.resources, *gpu.pipelines)))
        , m_fill(test::createKernel(gpu, "tests.ImageFromBuffer")) {
        m_graph.setSyncMode(graph::SyncMode::Precise);
        m_display = requireOk(gpu.resources->createBuffer({.name = "post test display readback",
                                                           .size = pixels() * 4,
                                                           .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                           .memory = rhi::MemoryUsage::Readback}));
    }
    PostRunner(const PostRunner&) = delete;
    PostRunner& operator=(const PostRunner&) = delete;
    PostRunner(PostRunner&&) = delete;
    PostRunner& operator=(PostRunner&&) = delete;
    ~PostRunner() {
        for (const rhi::BufferHandle image : m_images) {
            m_gpu.resources->destroy(image);
        }
        m_gpu.resources->destroy(m_display);
    }

    uint64_t pixels() const { return uint64_t{m_extent.width} * m_extent.height; }

    // An image of stored radiance, row by row, for frames to show.
    size_t addImage(std::span<const float4> radiance) {
        REQUIRE(radiance.size() == pixels());
        m_images.push_back(test::uploadBuffer<float4>(m_gpu, radiance, "post test radiance values"));
        return m_images.size() - 1;
    }

    // One frame showing image `image`; returns the frame's number. With `readDisplay`, the display is copied out.
    uint64_t frame(size_t image, const renderer::PostSettings& settings, float deltaSeconds, bool reset,
                   bool readDisplay = false) {
        uint64_t number = 0;
        runFrame(m_gpu, [&](const rhi::Frame& frame) {
            number = frame.number;
            if (std::optional<renderer::ExposureReading> reading = m_post.reading()) {
                m_readings[reading->frame] = *reading;
            }
            const graph::ImageRef radiance = m_graph.createImage({.name = "post test radiance",
                                                                  .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                                                                  .extent = m_extent,
                                                                  .usage = VK_IMAGE_USAGE_STORAGE_BIT});
            const graph::ImageRef display =
                m_graph.createImage({.name = "post test display",
                                     .format = VK_FORMAT_R8G8B8A8_UNORM,
                                     .extent = m_extent,
                                     .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
            const graph::BufferRef values = m_graph.importBuffer(m_images[image]);
            m_graph.addPass("fill", {use(values, Usage::ComputeRead), use(radiance, Usage::ComputeWrite)},
                            [this, values, radiance](graph::PassContext& context) -> Result<> {
                                const shared::ImageFromBufferParams params{
                                    .values = context.buffer(values).address,
                                    .size = {m_extent.width, m_extent.height},
                                    .image = context.image(radiance).storageSlot,
                                    .pad0 = 0,
                                };
                                return context.commands().dispatch(m_fill, params, (m_extent.width + 7) / 8,
                                                                   (m_extent.height + 7) / 8);
                            });
            m_post.declare(m_graph, frame, radiance, display, m_extent, settings, deltaSeconds, reset);
            if (readDisplay) {
                const graph::BufferRef target = m_graph.importBuffer(m_display);
                m_graph.addPass("copy display", {use(display, Usage::TransferSrc), use(target, Usage::TransferDst)},
                                [display, target](graph::PassContext& context) -> Result<> {
                                    context.commands().copyImageToBuffer(context.image(display),
                                                                         context.buffer(target));
                                    return {};
                                });
                m_graph.addPass("read back", {use(target, Usage::HostRead)},
                                [](graph::PassContext&) -> Result<> { return {}; });
            } else {
                m_graph.markOutput(display);
            }
            requireOk(m_graph.execute(frame));
        });
        requireOk(m_gpu.frames->waitIdle());
        return number;
    }

    std::vector<uint8_t> display() { return test::readBuffer<uint8_t>(m_gpu, m_display, pixels() * 4); }

    // Every reading so far, by the frame that wrote it (drains the rest: call between runs of frames).
    const std::map<uint64_t, renderer::ExposureReading>& readings() {
        if (std::optional<renderer::ExposureReading> reading = m_post.reading()) {
            m_readings[reading->frame] = *reading;
        }
        for (const renderer::ExposureReading& reading : m_post.drain()) {
            m_readings[reading.frame] = reading;
        }
        return m_readings;
    }

private:
    GpuContext& m_gpu;
    VkExtent2D m_extent;
    graph::RenderGraph m_graph;
    renderer::Post m_post;
    rhi::PipelineHandle m_fill;
    rhi::BufferHandle m_display;
    std::vector<rhi::BufferHandle> m_images;
    std::map<uint64_t, renderer::ExposureReading> m_readings;
};

// A gray of luminance `nits` everywhere, in stored radiance (1.0 = 100 cd/m²).
std::vector<float4> uniformImage(uint64_t pixels, float nits) {
    return std::vector<float4>(pixels, float4{nits / 100.0F, nits / 100.0F, nits / 100.0F, 1.0F});
}

constexpr float kCameraShare = 12.5F / 120.0F; // core.Exposure's kCameraMeterShare
constexpr float kPaperWhite = 2.5F;

// The EV100 auto-exposure should settle on for an average luminance (core.Exposure's targetLog2Exposure).
float expectedEv100(float nits, float share, float compensation = renderer::PostSettings{}.compensation) {
    const float log2Exposure = std::log2(share * kPaperWhite) + compensation - std::log2(nits / 100.0F);
    return std::log2(100.0F / 1.2F) - log2Exposure;
}

float krawczykShare(float nits) {
    const float a = 1.03F - 2.0F / (2.0F + std::log10(nits + 1.0F));
    return kCameraShare * a / 0.18F;
}

} // namespace

TEST_CASE("the Slang GT7 port matches Polyphony Digital's sample, in SDR and HDR") {
    runGpuTest([](GpuContext& gpu) {
        const std::vector<float3> inputs = gt7Inputs();
        // Float error, not a porting error (decision 0059): PQ's exponents (78.8, and 6.3 on the way back) amplify
        // last-bit differences, and evaluated in double precision the sample itself is off by up to 1.0e-4 of white
        // and the port by up to 1.7e-4 (the GPU's pow, exp2 and log2 are a few ulp from the CPU's). Measured worst:
        // 2.2e-4 of white in SDR, 7.4e-4 of the peak in HDR; SDR's bound is an eighth of an 8-bit step.
        constexpr double kSdrTolerance = 5e-4;
        constexpr double kHdrTolerance = 1.5e-3;
        {
            gt7_sample::GT7ToneMapping mapper{};
            mapper.initializeAsSDR();
            std::vector<float3> expected;
            expected.reserve(inputs.size());
            for (const float3& input : inputs) {
                expected.push_back(sampleToneMap(mapper, input));
            }
            const std::vector<float3> port = runToneMapping(gpu, VCPT_TONE_TEST_GT7_SDR, inputs);
            const double worst = worstDifference(port, expected, 1.0);
            MESSAGE("SDR: worst difference ", worst, " of white over ", inputs.size(), " inputs");
            CHECK(worst <= kSdrTolerance);
            // The sample's own inputs, which its test prints.
            for (size_t i = 0; i < 3; ++i) {
                for (int c = 0; c < 3; ++c) {
                    CHECK(std::abs(port[i][c] - expected[i][c]) <= kSdrTolerance);
                }
            }
        }
        for (const float peak : {250.0F, 1000.0F, 4000.0F, 10000.0F}) {
            gt7_sample::GT7ToneMapping mapper{};
            mapper.initializeAsHDR(peak);
            std::vector<float3> expected;
            expected.reserve(inputs.size());
            for (const float3& input : inputs) {
                expected.push_back(sampleToneMap(mapper, input));
            }
            const std::vector<float3> port = runToneMapping(gpu, VCPT_TONE_TEST_GT7_HDR, inputs, peak);
            const double worst = worstDifference(port, expected, peak / 100.0);
            MESSAGE("HDR ", peak, " cd/m²: worst difference ", worst, " of the peak");
            CHECK(worst <= kHdrTolerance);
        }
    });
}

TEST_CASE("Rec.709 to Rec.2020 and back is the identity, and the comparison tone mappers stay in range and in order") {
    runGpuTest([](GpuContext& gpu) {
        std::vector<float3> colors;
        colors.reserve(110);
        for (int halfStop = -27; halfStop <= 27; ++halfStop) {
            const float scale = std::exp2(0.5F * static_cast<float>(halfStop));
            colors.push_back(float3{scale, scale, scale});
            colors.push_back(float3{scale, 0.3F * scale, 0.05F * scale});
        }
        const std::vector<float3> roundTrip = runToneMapping(gpu, VCPT_TONE_TEST_REC709_ROUNDTRIP, colors);
        for (size_t i = 0; i < colors.size(); ++i) {
            for (int c = 0; c < 3; ++c) {
                CHECK(roundTrip[i][c] == doctest::Approx(colors[i][c]).epsilon(1e-5).scale(1e-6));
            }
        }
        // White stays white through the forward matrix alone (each row sums to 1), host side.
        const float3 white = rec709ToRec2020({1.0F, 1.0F, 1.0F});
        CHECK(white.x == doctest::Approx(1.0F).epsilon(1e-6));
        CHECK(white.y == doctest::Approx(1.0F).epsilon(1e-6));
        CHECK(white.z == doctest::Approx(1.0F).epsilon(1e-6));

        for (const uint32_t function : {VCPT_TONE_TEST_AGX, VCPT_TONE_TEST_PBR_NEUTRAL}) {
            const std::vector<float3> mapped = runToneMapping(gpu, function, colors);
            float previousGray = -1.0F;
            for (size_t i = 0; i < colors.size(); ++i) {
                for (int c = 0; c < 3; ++c) {
                    CHECK(std::isfinite(mapped[i][c]));
                    CHECK(mapped[i][c] >= 0.0F);
                    CHECK(mapped[i][c] <= 1.0F);
                }
                if (i % 2 == 0) { // grays: brighter in, never darker out
                    CHECK(mapped[i].y >= previousGray - 1e-6F);
                    previousGray = mapped[i].y;
                }
            }
        }
        // PBR Neutral leaves base colors under unit light alone up to its compression start, after its 0.04 offset.
        const std::vector<float3> mids = {float3{0.1F, 0.1F, 0.1F}, float3{0.3F, 0.3F, 0.3F}, float3{0.6F, 0.6F, 0.6F}};
        const std::vector<float3> neutral = runToneMapping(gpu, VCPT_TONE_TEST_PBR_NEUTRAL, mids);
        for (size_t i = 0; i < mids.size(); ++i) {
            CHECK(neutral[i].y == doctest::Approx(mids[i].y - 0.04F).epsilon(1e-5));
        }
    });
}

// The final resolve's YCoCg (M8 step 8b): gray has no chroma and its luma is itself, the primaries land where the
// transform's rows put them, and the round trip is the identity, up to float rounding, over 27 stops of brightness.
TEST_CASE("YCoCg separates gray's luma from chroma and round-trips any color") {
    runGpuTest([](GpuContext& gpu) {
        std::vector<float3> colors;
        colors.reserve(165);
        for (int halfStop = -27; halfStop <= 27; ++halfStop) {
            const float scale = std::exp2(0.5F * static_cast<float>(halfStop));
            colors.push_back(float3{scale, scale, scale});
            colors.push_back(float3{scale, 0.3F * scale, 0.05F * scale});
            colors.push_back(float3{0.02F * scale, 0.9F * scale, 0.4F * scale});
        }
        const std::vector<float3> roundTrip = runToneMapping(gpu, VCPT_TONE_TEST_YCOCG_ROUNDTRIP, colors);
        const std::vector<float3> yCoCg = runToneMapping(gpu, VCPT_TONE_TEST_YCOCG, colors);
        for (size_t i = 0; i < colors.size(); ++i) {
            // Within float rounding of the color's largest channel: a dim channel loses digits to cancellation.
            const float largest = std::max({colors[i].x, colors[i].y, colors[i].z});
            for (int c = 0; c < 3; ++c) {
                CHECK(std::abs(roundTrip[i][c] - colors[i][c]) <= 1e-6F * largest);
            }
            if (i % 3 == 0) { // gray
                CHECK(yCoCg[i].x == doctest::Approx(colors[i].x).epsilon(1e-6));
                CHECK(std::abs(yCoCg[i].y) <= 1e-6F * colors[i].x);
                CHECK(std::abs(yCoCg[i].z) <= 1e-6F * colors[i].x);
            }
        }
        const std::array primaries = {float3{1.0F, 0.0F, 0.0F}, float3{0.0F, 1.0F, 0.0F}, float3{0.0F, 0.0F, 1.0F}};
        const std::array expected = {float3{0.25F, 0.5F, -0.25F}, float3{0.5F, 0.0F, 0.5F},
                                     float3{0.25F, -0.5F, -0.25F}};
        const std::vector<float3> mapped = runToneMapping(gpu, VCPT_TONE_TEST_YCOCG, primaries);
        for (size_t i = 0; i < primaries.size(); ++i) {
            for (int c = 0; c < 3; ++c) {
                CHECK(mapped[i][c] == doctest::Approx(expected[i][c]).epsilon(1e-6));
            }
        }
    });
}

namespace {

// The meter's arithmetic alone: the eye's adaptation range wide open and every tile weighed alike, so the cases below
// see exactly the histogram's mean. The range and the center weighting have their own case.
renderer::PostSettings meterOnly(renderer::PostSettings settings) {
    settings.minAdaptationLuminance = 1e-4F;
    settings.maxAdaptationLuminance = 1e8F;
    settings.centerWeight = 0.0F;
    return settings;
}

} // namespace

TEST_CASE("auto-exposure meters a known luminance and exposes it as a camera meter would") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 256, .height = 144}; // 16 x 9 tiles
        PostRunner runner(gpu, kExtent);
        const auto meter = [&](float nits, const renderer::PostSettings& settings) {
            const size_t image = runner.addImage(uniformImage(runner.pixels(), nits));
            const uint64_t frame = runner.frame(image, meterOnly(settings), 0.0F, true);
            const auto& readings = runner.readings();
            REQUIRE(readings.contains(frame));
            return readings.at(frame);
        };
        for (const float nits : {0.05F, 3.7F, 37.0F, 1200.0F}) {
            CAPTURE(nits);
            const renderer::ExposureReading camera = meter(nits, {.key = renderer::ExposureKey::Camera});
            CHECK(camera.meteredLuminance == doctest::Approx(nits).epsilon(1e-3));
            CHECK(std::abs(camera.ev100 - expectedEv100(nits, kCameraShare)) < 0.002F);
            const renderer::ExposureReading krawczyk = meter(nits, {.key = renderer::ExposureKey::Krawczyk});
            CHECK(std::abs(krawczyk.ev100 - expectedEv100(nits, krawczykShare(nits))) < 0.002F);
            const renderer::ExposureReading brighter =
                meter(nits, {.compensation = 1.5F, .key = renderer::ExposureKey::Camera});
            CHECK(std::abs(brighter.ev100 - expectedEv100(nits, kCameraShare, 1.5F)) < 0.002F);
        }
        // An exposure of 1 at the neutral EV100 (6.38: stored 1.0 exposed to 1.0) is where a camera meter puts a scene
        // averaging 100 * 0.26 = 26 cd/m².
        CHECK(std::abs(expectedEv100(100.0F * kCameraShare * kPaperWhite, kCameraShare, 0.0F) -
                       renderer::kNeutralEv100) < 1e-4F);
    });
}

TEST_CASE("auto-exposure leaves out lamps and black corners, and averages the rest linearly") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 256, .height = 256}; // 16 x 16 tiles
        PostRunner runner(gpu, kExtent);
        // 7 of 256 tiles (2.7%) are lamps at 10,000 cd/m², 6 are black, a third of the rest 8 cd/m², the others 30.
        std::vector<float4> image(runner.pixels());
        uint32_t lamps = 0;
        uint32_t dim = 0;
        uint32_t bright = 0;
        for (uint32_t ty = 0; ty < 16; ++ty) {
            for (uint32_t tx = 0; tx < 16; ++tx) {
                const uint32_t tile = ty * 16 + tx;
                float nits = 30.0F;
                if (tile < 7) {
                    nits = 10000.0F;
                    ++lamps;
                } else if (tile < 13) {
                    nits = 0.0F;
                } else if (tile % 3 == 0) {
                    nits = 8.0F;
                    ++dim;
                } else {
                    ++bright;
                }
                for (uint32_t y = 0; y < 16; ++y) {
                    for (uint32_t x = 0; x < 16; ++x) {
                        image[(ty * 16 + y) * kExtent.width + tx * 16 + x] =
                            float4{nits / 100.0F, nits / 100.0F, nits / 100.0F, 1.0F};
                    }
                }
            }
        }
        const size_t index = runner.addImage(image);
        const auto meter = [&](const renderer::PostSettings& settings) {
            const uint64_t frame = runner.frame(index, meterOnly(settings), 0.0F, true);
            return runner.readings().at(frame).meteredLuminance;
        };
        // Everything counted (black tiles never are): the plain mean of the counted tiles.
        const float all = (static_cast<float>(lamps) * 10000.0F + static_cast<float>(dim) * 8.0F +
                           static_cast<float>(bright) * 30.0F) /
                          static_cast<float>(lamps + dim + bright);
        CHECK(meter({.lowPercentile = 0.0F, .highPercentile = 1.0F}) == doctest::Approx(all).epsilon(1e-3));
        // The defaults leave out the darkest 5% (all 8 cd/m²) and the brightest 5% (the lamps and a few 30s).
        const auto counted = static_cast<float>(lamps + dim + bright);
        const float lowCut = 0.05F * counted;
        const float highCut = 0.95F * counted;
        const float dimShare = static_cast<float>(dim) - lowCut;
        const float brightShare = highCut - static_cast<float>(dim);
        const float trimmed = (dimShare * 8.0F + brightShare * 30.0F) / (dimShare + brightShare);
        CHECK(meter({}) == doctest::Approx(trimmed).epsilon(1e-3));
    });
}

TEST_CASE("auto-exposure adapts to light quickly and to the dark slowly, and jumps on a reset") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        constexpr float kDelta = 1.0F / 60.0F;
        PostRunner runner(gpu, kExtent);
        const size_t dark = runner.addImage(uniformImage(runner.pixels(), 4.0F));
        const size_t bright = runner.addImage(uniformImage(runner.pixels(), 32.0F)); // 3 stops brighter
        const renderer::PostSettings settings =
            meterOnly({.key = renderer::ExposureKey::Camera, .darkAdaptationRate = 1.0F, .lightAdaptationRate = 3.0F});
        const float darkEv = expectedEv100(4.0F, kCameraShare);
        const float brightEv = expectedEv100(32.0F, kCameraShare);

        const uint64_t start = runner.frame(dark, settings, kDelta, true);
        std::vector<uint64_t> lighter;
        lighter.reserve(40);
        for (int i = 0; i < 40; ++i) {
            lighter.push_back(runner.frame(bright, settings, kDelta, false));
        }
        std::vector<uint64_t> darker;
        darker.reserve(40);
        for (int i = 0; i < 40; ++i) {
            darker.push_back(runner.frame(dark, settings, kDelta, false));
        }
        const uint64_t jump = runner.frame(bright, settings, kDelta, true);
        const auto& readings = runner.readings();
        REQUIRE(readings.contains(start));
        CHECK(std::abs(readings.at(start).ev100 - darkEv) < 0.002F);
        // Each frame moves the exposure by 1 - e^(-rate * dt) of the way to the target, in stops.
        for (size_t k = 0; k < lighter.size(); ++k) {
            REQUIRE(readings.contains(lighter[k]));
            const float remaining = std::exp(-3.0F * kDelta * static_cast<float>(k + 1));
            CHECK(std::abs(readings.at(lighter[k]).ev100 - (brightEv + (darkEv - brightEv) * remaining)) < 0.002F);
        }
        const float afterLighter = readings.at(lighter.back()).ev100;
        for (size_t k = 0; k < darker.size(); ++k) {
            REQUIRE(readings.contains(darker[k]));
            const float remaining = std::exp(-1.0F * kDelta * static_cast<float>(k + 1));
            CHECK(std::abs(readings.at(darker[k]).ev100 - (darkEv + (afterLighter - darkEv) * remaining)) < 0.002F);
        }
        CHECK(std::abs(readings.at(jump).ev100 - brightEv) < 0.002F);
    });
}

TEST_CASE("the post pass shows stored radiance through GT7 as the sample does, and black for non-finite pixels") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 16, .height = 8};
        PostRunner runner(gpu, kExtent);
        // Colors in stored Rec.709 radiance across the toe, the linear part, the shoulder and the gamut's edge.
        std::vector<float4> image(runner.pixels());
        for (uint64_t i = 0; i < image.size(); ++i) {
            const float scale = std::exp2(static_cast<float>(i % 32) * 0.5F - 9.0F);
            const std::array hues = {float3{1.0F, 1.0F, 1.0F}, float3{1.0F, 0.5F, 0.2F}, float3{0.05F, 0.2F, 1.0F},
                                     float3{0.0F, 1.0F, 0.0F}};
            const float3 hue = hues[(i / 32) % 4];
            image[i] = float4{hue.x * scale, hue.y * scale, hue.z * scale, 1.0F};
        }
        image[5] = float4{std::nanf(""), 1.0F, 1.0F, 1.0F};
        const size_t index = runner.addImage(image);
        const renderer::PostSettings settings{.autoExposure = false, .ev100 = 4.0F, .dither = false};
        runner.frame(index, settings, 0.0F, true, true);
        const std::vector<uint8_t> display = runner.display();

        gt7_sample::GT7ToneMapping mapper{};
        mapper.initializeAsSDR();
        const float exposure = renderer::exposureFromEv100(settings.ev100);
        int worst = 0;
        for (uint64_t i = 0; i < image.size(); ++i) {
            if (i == 5) {
                CHECK(display[i * 4] == 0);
                CHECK(display[i * 4 + 1] == 0);
                CHECK(display[i * 4 + 2] == 0);
                continue;
            }
            const float3 exposed{image[i].x * exposure, image[i].y * exposure, image[i].z * exposure};
            const float3 shown = rec2020ToRec709(sampleToneMap(mapper, rec709ToRec2020(exposed)));
            for (int c = 0; c < 3; ++c) {
                const float expected = std::round(linearToSrgb(std::clamp(shown[c], 0.0F, 1.0F)) * 255.0F);
                worst = std::max(worst, std::abs(static_cast<int>(display[i * 4 + c]) - static_cast<int>(expected)));
            }
        }
        // The GPU's float math can round a value on the edge of a step the other way.
        CHECK(worst <= 1);
    });
}

TEST_CASE("the display's dither keeps a flat field's mean between 8-bit steps") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 256, .height = 256};
        PostRunner runner(gpu, kExtent);
        // Through the plain clamp, a radiance that encodes to 100.3 of 255.
        const float target = 100.3F;
        const float exposure = renderer::exposureFromEv100(renderer::kNeutralEv100);
        const float radiance = kPaperWhite * srgbToLinear(target / 255.0F) / exposure;
        const size_t index =
            runner.addImage(std::vector<float4>(runner.pixels(), float4{radiance, radiance, radiance, 1.0F}));
        renderer::PostSettings settings{.toneMapper = renderer::ToneMapper::Clamp, .autoExposure = false};

        runner.frame(index, settings, 0.0F, true, true);
        std::vector<uint8_t> display = runner.display();
        double sum = 0.0;
        int lowest = 255;
        int highest = 0;
        for (uint64_t i = 0; i < runner.pixels(); ++i) {
            for (int c = 0; c < 3; ++c) {
                sum += display[i * 4 + c];
                lowest = std::min<int>(lowest, display[i * 4 + c]);
                highest = std::max<int>(highest, display[i * 4 + c]);
            }
        }
        const double mean = sum / static_cast<double>(runner.pixels() * 3);
        MESSAGE("dithered mean ", mean, " for ", target, ", values ", lowest, " to ", highest);
        CHECK(std::abs(mean - target) < 0.02);
        CHECK(lowest >= 99);
        CHECK(highest <= 102);

        settings.dither = false;
        runner.frame(index, settings, 0.0F, true, true);
        display = runner.display();
        uint64_t off = 0;
        for (uint64_t i = 0; i < runner.pixels(); ++i) {
            for (int c = 0; c < 3; ++c) {
                off += display[i * 4 + c] != 100 ? 1 : 0;
            }
        }
        CHECK(off == 0);
    });
}

// The eye's adaptation range and center-weighted metering: a scene dimmer than the range's floor or brighter than its
// ceiling is exposed as the floor or the ceiling, while the meter still reports what it read; and a bright patch in the
// middle of the view counts for more than its share of tiles, where the plain mean barely moves.
TEST_CASE("auto-exposure adapts only within the eye's range, and weighs the view's center") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 256, .height = 144}; // 16 x 9 tiles
        PostRunner runner(gpu, kExtent);
        const auto reading = [&](const std::vector<float4>& image, const renderer::PostSettings& settings) {
            const uint64_t frame = runner.frame(runner.addImage(image), settings, 0.0F, true);
            REQUIRE(runner.readings().contains(frame));
            return runner.readings().at(frame);
        };
        const renderer::PostSettings range{.key = renderer::ExposureKey::Camera,
                                           .minAdaptationLuminance = 5.0F,
                                           .maxAdaptationLuminance = 500.0F,
                                           .centerWeight = 0.0F};
        for (const auto& [nits, adapted] :
             {std::pair{0.5F, 5.0F}, std::pair{50.0F, 50.0F}, std::pair{5000.0F, 500.0F}}) {
            CAPTURE(nits);
            const renderer::ExposureReading read = reading(uniformImage(runner.pixels(), nits), range);
            CHECK(read.meteredLuminance == doctest::Approx(nits).epsilon(1e-3));
            CHECK(std::abs(read.ev100 - expectedEv100(adapted, kCameraShare)) < 0.002F);
        }
        // A 4 x 3-tile patch at 200 cd/m² in the middle of a 10 cd/m² view: 12 of 144 tiles. Unweighted and untrimmed,
        // the mean is 10 + 12/144 * 190 = 25.8; weighted, the center carries far more.
        std::vector<float4> image = uniformImage(runner.pixels(), 10.0F);
        for (uint32_t y = 48; y < 96; ++y) {
            for (uint32_t x = 96; x < 160; ++x) {
                image[(size_t{y} * kExtent.width) + x] = float4{2.0F, 2.0F, 2.0F, 1.0F};
            }
        }
        const renderer::PostSettings open =
            meterOnly({.key = renderer::ExposureKey::Camera, .lowPercentile = 0.0F, .highPercentile = 1.0F});
        const float plain = reading(image, open).meteredLuminance;
        CHECK(plain == doctest::Approx(10.0F + (12.0F / 144.0F) * 190.0F).epsilon(1e-3));
        renderer::PostSettings centered = open;
        centered.centerWeight = 8.0F;
        const float weighted = reading(image, centered).meteredLuminance;
        MESSAGE("bright center: plain mean ", plain, " cd/m², center-weighted ", weighted);
        CHECK(weighted > 2.0F * plain);
        // With the defaults' trim, the plain meter cuts the patch as the brightest 5%; weighted, it survives.
        const float trimmedPlain = reading(image, meterOnly({.key = renderer::ExposureKey::Camera})).meteredLuminance;
        renderer::PostSettings trimmedCentered = meterOnly({.key = renderer::ExposureKey::Camera});
        trimmedCentered.centerWeight = 8.0F;
        const float trimmedWeighted = reading(image, trimmedCentered).meteredLuminance;
        MESSAGE("with the trim: plain ", trimmedPlain, " cd/m², center-weighted ", trimmedWeighted);
        CHECK(trimmedWeighted > 3.0F * trimmedPlain);
    });
}
