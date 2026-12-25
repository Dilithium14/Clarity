#include "renderer/Post.h"

#include "rhi/CommandList.h"
#include "shared/Post.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <format>
#include <vector>

namespace vcpt::renderer {

namespace {

using graph::Usage;

constexpr uint32_t kPostGroupSize = 8;       // passes.Post's
constexpr uint32_t kHistogramGroupSize = 16; // passes.ExposureHistogram's

static_assert(static_cast<uint32_t>(ToneMapper::Gt7) == VCPT_TONE_MAPPER_GT7);
static_assert(static_cast<uint32_t>(ToneMapper::AgX) == VCPT_TONE_MAPPER_AGX);
static_assert(static_cast<uint32_t>(ToneMapper::PbrNeutral) == VCPT_TONE_MAPPER_PBR_NEUTRAL);
static_assert(static_cast<uint32_t>(ToneMapper::Clamp) == VCPT_TONE_MAPPER_CLAMP);
static_assert(static_cast<uint32_t>(ExposureKey::Camera) == VCPT_EXPOSURE_KEY_CAMERA);
static_assert(static_cast<uint32_t>(ExposureKey::Krawczyk) == VCPT_EXPOSURE_KEY_KRAWCZYK);

uint32_t groupCount(uint32_t size, uint32_t groupSize) {
    return (size + groupSize - 1) / groupSize;
}

// The log2 of exposureFromEv100(ev100): 100 / (1.2 * 2^EV100).
float log2ExposureFromEv100(float ev100) {
    return std::log2(kNitsPerRadianceUnit / 1.2F) - ev100;
}

float ev100FromLog2Exposure(float log2Exposure) {
    return std::log2(kNitsPerRadianceUnit / 1.2F) - log2Exposure;
}

} // namespace

Result<Post> Post::create(const rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines) {
    auto histogram =
        pipelines.createCompute({.name = "exposure histogram", .shader = {.module = "passes.ExposureHistogram"}});
    if (!histogram) {
        return std::unexpected(histogram.error());
    }
    auto adapt = pipelines.createCompute({.name = "exposure adapt", .shader = {.module = "passes.ExposureAdapt"}});
    if (!adapt) {
        return std::unexpected(adapt.error());
    }
    auto post = pipelines.createCompute({.name = "post", .shader = {.module = "passes.Post"}});
    if (!post) {
        return std::unexpected(post.error());
    }
    Post result;
    result.m_histogram = *histogram;
    result.m_adapt = *adapt;
    result.m_post = *post;
    result.m_resources = &resources;
    return result;
}

float Post::thresholdEv100(const PostSettings& settings) const {
    return settings.autoExposure && m_reading.has_value() ? m_reading->ev100 : settings.ev100;
}

void Post::readSlot(Slot& slot) {
    slot.pending = false;
    if (slot.buffer == nullptr || !m_resources->invalidate(*slot.buffer)) {
        return;
    }
    shared::GpuExposureState state{};
    std::memcpy(&state, slot.buffer->mapped, sizeof(state));
    if (!std::isfinite(state.log2Exposure)) {
        return;
    }
    m_reading = ExposureReading{
        .frame = slot.frame,
        .ev100 = ev100FromLog2Exposure(state.log2Exposure),
        .meteredLuminance = std::exp2(state.meteredLog2Luminance),
        .targetEv100 = ev100FromLog2Exposure(state.targetLog2Exposure),
    };
}

std::vector<ExposureReading> Post::drain() {
    std::vector<Slot*> pending;
    for (Slot& slot : m_slots) {
        if (slot.pending) {
            pending.push_back(&slot);
        }
    }
    std::ranges::sort(pending, {}, &Slot::frame);
    std::vector<ExposureReading> readings;
    for (Slot* slot : pending) {
        readSlot(*slot);
        if (m_reading && m_reading->frame == slot->frame) {
            readings.push_back(*m_reading);
        }
    }
    return readings;
}

void Post::declare(graph::RenderGraph& graph, const rhi::Frame& frame, graph::ImageRef radiance,
                   graph::ImageRef display, VkExtent2D extent, const PostSettings& settings, float deltaSeconds,
                   bool reset) {
    // The frame that last used this slot has completed: the scheduler waited for it before handing out the slot.
    Slot& slot = m_slots[frame.slot];
    if (slot.pending) {
        readSlot(slot);
    }
    graph::BufferRef state;
    if (settings.autoExposure) {
        const graph::BufferRef histogram = graph.createBuffer({
            .name = "exposure histogram",
            .size = uint64_t{2} * VCPT_EXPOSURE_HISTOGRAM_BINS * sizeof(uint32_t), // counts and position sums
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        });
        state = graph.persistentBuffer({
            .name = "exposure state",
            .size = sizeof(shared::GpuExposureState),
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        });
        const bool fresh = !graph.contentsValid(state);
        const bool jump = reset || fresh || !m_autoLastFrame;
        std::vector<graph::Access> clear = {use(histogram, Usage::TransferDst)};
        if (fresh) {
            clear.push_back(use(state, Usage::TransferDst));
        }
        graph.addPass("exposure clear", std::move(clear),
                      [histogram, state, fresh](graph::PassContext& context) -> Result<> {
                          context.commands().fillBuffer(context.buffer(histogram), 0);
                          if (fresh) {
                              context.commands().fillBuffer(context.buffer(state), 0);
                          }
                          return {};
                      });
        graph.addPass(
            "exposure histogram", {use(radiance, Usage::ComputeRead), use(histogram, Usage::ComputeReadWrite)},
            [this, radiance, histogram, extent,
             centerWeight = settings.centerWeight](graph::PassContext& context) -> Result<> {
                const shared::ExposureHistogramParams params{
                    .histogram = context.buffer(histogram).address,
                    .size = {extent.width, extent.height},
                    .radiance = context.image(radiance).storageSlot,
                    .centerWeight = std::max(centerWeight, 0.0F),
                };
                return context.commands().dispatch(m_histogram, params, groupCount(extent.width, kHistogramGroupSize),
                                                   groupCount(extent.height, kHistogramGroupSize));
            });
        const shared::ExposureAdaptParams adapt{
            .histogram = 0,
            .state = 0,
            .lowPercentile = std::clamp(settings.lowPercentile, 0.0F, 1.0F),
            .highPercentile = std::clamp(settings.highPercentile, 0.0F, 1.0F),
            .compensation = settings.compensation,
            .deltaSeconds = std::clamp(deltaSeconds, 0.0F, 0.25F),
            .darkAdaptationRate = std::max(settings.darkAdaptationRate, 0.0F),
            .lightAdaptationRate = std::max(settings.lightAdaptationRate, 0.0F),
            // The brightest scene's limit is the smallest exposure.
            .minLog2Exposure = log2ExposureFromEv100(std::max(settings.maxEv100, settings.minEv100)),
            .maxLog2Exposure = log2ExposureFromEv100(settings.minEv100),
            .key = static_cast<uint32_t>(settings.key),
            .reset = jump ? 1U : 0U,
            .minAdaptationLog2Luminance = std::log2(std::max(settings.minAdaptationLuminance, 1e-6F)),
            .maxAdaptationLog2Luminance =
                std::log2(std::max({settings.maxAdaptationLuminance, settings.minAdaptationLuminance, 1e-6F})),
        };
        graph.addPass("exposure adapt", {use(histogram, Usage::ComputeRead), use(state, Usage::ComputeReadWrite)},
                      [this, adapt, histogram, state](graph::PassContext& context) -> Result<> {
                          shared::ExposureAdaptParams params = adapt;
                          params.histogram = context.buffer(histogram).address;
                          params.state = context.buffer(state).address;
                          return context.commands().dispatch(m_adapt, params, 1);
                      });
        const graph::BufferRef readback = graph.persistentBuffer({
            .name = std::format("exposure reading {}", frame.slot),
            .size = sizeof(shared::GpuExposureState),
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .memory = rhi::MemoryUsage::Readback,
        });
        graph.addPass("exposure reading", {use(state, Usage::TransferSrc), use(readback, Usage::TransferDst)},
                      [state, readback](graph::PassContext& context) -> Result<> {
                          context.commands().copyBuffer(context.buffer(state), context.buffer(readback),
                                                        sizeof(shared::GpuExposureState));
                          return {};
                      });
        graph.addPass("exposure reading readback", {use(readback, Usage::HostRead)},
                      [](graph::PassContext&) -> Result<> { return {}; });
        slot.buffer = &graph.buffer(readback);
        slot.frame = frame.number;
        slot.pending = true;
    }
    m_autoLastFrame = settings.autoExposure;

    std::vector<graph::Access> accesses = {use(radiance, Usage::ComputeRead), use(display, Usage::ComputeWrite)};
    if (settings.autoExposure) {
        accesses.push_back(use(state, Usage::ComputeRead));
    }
    graph.addPass("post", std::move(accesses),
                  [this, radiance, display, state, extent, autoExposure = settings.autoExposure,
                   toneMapper = static_cast<uint32_t>(settings.toneMapper),
                   manualExposure = exposureFromEv100(settings.ev100), dither = settings.dither,
                   frameIndex = m_ditherFrame++](graph::PassContext& context) -> Result<> {
                      const shared::PostParams params{
                          .state = autoExposure ? context.buffer(state).address : 0,
                          .size = {extent.width, extent.height},
                          .radiance = context.image(radiance).storageSlot,
                          .output = context.image(display).storageSlot,
                          .toneMapper = toneMapper,
                          .autoExposure = autoExposure ? 1U : 0U,
                          .manualExposure = manualExposure,
                          .dither = dither ? 1U : 0U,
                          .frameIndex = frameIndex,
                          .pad0 = 0,
                      };
                      return context.commands().dispatch(m_post, params, groupCount(extent.width, kPostGroupSize),
                                                         groupCount(extent.height, kPostGroupSize));
                  });
}

} // namespace vcpt::renderer
