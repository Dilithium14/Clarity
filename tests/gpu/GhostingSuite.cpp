#include "GhostingSuite.h"

#include "GpuKernels.h"
#include "ReferenceRunner.h"
#include "graph/RenderGraph.h"
#include "renderer/BlueNoise.h"
#include "renderer/BsdfTables.h"
#include "renderer/ExrFile.h"
#include "renderer/Post.h"
#include "renderer/Reference.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "scene/Package.h"
#include "shared/ReprojectionConstants.h"
#include "shared/TestStructs.h"

#include <FLIP.h>
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <print>
#include <set>

namespace vcpt::test::ghosting {

namespace {

using graph::Usage;

constexpr uint8_t kMaxAge = 255;
constexpr std::array<uint8_t, 4> kTrailAges = {0, 1, 3, 7}; // revealed 1, 2, 4 and 8 frames ago
constexpr uint8_t kSettledAge = 32;
constexpr double kBadFlip = 0.5;
// The largest finite half float: exposed references past it are clamped before they're stored (the display shows
// them at white anyway).
constexpr float kHalfMax = 65504.0F;

// The sRGB transfer function, decoding. Source: IEC 61966-2-1:1999.
float srgbToLinear(uint8_t encoded) {
    const float c = static_cast<float>(encoded) / 255.0F;
    return c <= 0.04045F ? c / 12.92F : std::pow((c + 0.055F) / 1.055F, 2.4F);
}

// 64-bit FNV-1a, for the cache's keys: stable across runs and builds, unlike std::hash.
// Source: Fowler, Noll and Vo, the FNV hash (IETF draft-eastlake-fnv, the 64-bit FNV-1a parameters).
class Fnv {
public:
    void add(std::span<const std::byte> bytes) {
        for (const std::byte b : bytes) {
            m_hash = (m_hash ^ static_cast<uint64_t>(b)) * 0x100000001b3ULL;
        }
    }
    template <typename T>
    void addValue(const T& value) {
        add(std::as_bytes(std::span(&value, 1)));
    }
    void addString(std::string_view text) {
        add(std::as_bytes(std::span(text.data(), text.size())));
        addValue(text.size());
    }
    void addFile(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        REQUIRE_MESSAGE(file.good(), "can't read ", path.string());
        const std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        add(std::as_bytes(std::span(bytes)));
    }
    // A text file with every line ending read as CRLF, so checkouts that differ only there share their references.
    void addText(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        REQUIRE_MESSAGE(file.good(), "can't read ", path.string());
        std::string text;
        for (std::string line; std::getline(file, line);) {
            text += line;
            if (!file.eof()) {
                text += line.ends_with('\r') ? "\n" : "\r\n";
            }
        }
        add(std::as_bytes(std::span(text.data(), text.size())));
    }
    uint64_t value() const { return m_hash; }

private:
    uint64_t m_hash = 0xcbf29ce484222325ULL;
};

std::string sanitized(std::string_view name) {
    std::string result;
    for (const char c : name) {
        result += std::isalnum(static_cast<unsigned char>(c)) != 0 ? c : '-';
    }
    return result;
}

// Where a scenario's references are cached. A folder holds one size, so a frame's other files there are its earlier
// versions and never another size's: native 1440p (decision 0058) in the scenario's folder, any other size
// (VCPT_GHOSTING_SIZE) in a folder of its own below it.
std::filesystem::path referenceDirectory(const Scenario& scenario, VkExtent2D extent) {
    std::filesystem::path directory = cacheDirectory() / sanitized(scenario.name);
    if (extent.width != 2560 || extent.height != 1440) {
        directory /= std::format("{}x{}", extent.width, extent.height);
    }
    return directory;
}

// Deletes a frame's references cached under earlier keys, once `current` ("<frame>-<key>.exr") is on disk. Only
// undoing the edit that changed the key could ask for one again, and they were 9 of the cache's 15 GB (decision
// 0120). A file that can't be deleted stays; the next run tries again.
void removeSuperseded(const std::filesystem::path& current) {
    const std::string name = current.filename().string();
    const std::string_view frame = std::string_view(name).substr(0, name.find('-') + 1);
    std::vector<std::filesystem::path> superseded;
    std::error_code error;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::directory_iterator(current.parent_path(), error)) {
        const std::string other = entry.path().filename().string();
        if (other != name && other.starts_with(frame) && other.ends_with(".exr") && entry.is_regular_file(error)) {
            superseded.push_back(entry.path());
        }
    }
    for (const std::filesystem::path& path : superseded) {
        std::filesystem::remove(path, error);
    }
}

// A display (RGBA8, rows from the top) as a binary PPM, for looking at frames 1:1.
void writePpm(const std::filesystem::path& path, std::span<const uint8_t> display, VkExtent2D extent) {
    std::ofstream file(path, std::ios::binary);
    file << "P6\n" << extent.width << " " << extent.height << "\n255\n";
    for (size_t i = 0; i + 3 < display.size(); i += 4) {
        file.write(reinterpret_cast<const char*>(&display[i]),
                   3); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
    }
}

std::unique_ptr<scene::GpuScene> loadScene(GpuContext& gpu, const Scenario& scenario) {
    REQUIRE(!scenario.packages.empty());
    scene::Package first = loadCooked(scenario.packages.front());
    if (scenario.edit) {
        scenario.edit(first);
    }
    std::unique_ptr<scene::GpuScene> scene =
        requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, first));
    for (size_t i = 1; i < scenario.packages.size(); ++i) {
        requireOk(scene->addPackage(loadCooked(scenario.packages[i])));
    }
    return scene;
}

// The real-time frame and the post pass on one graph, with the display and the shared reprojection read back; and a
// second graph that shows references through the same post pass. A frame that doesn't declare the real-time frame's
// history buffers lets its graph free them, so the references' frames must never run on the real-time graph.
class RealtimeRunner {
public:
    RealtimeRunner(GpuContext& gpu, const Scenario& scenario, VkExtent2D extent)
        : m_gpu(gpu)
        , m_extent(extent)
        , m_scene(loadScene(gpu, scenario))
        , m_graph(*gpu.resources, *gpu.pipelines, *gpu.bindless)
        , m_referenceGraph(*gpu.resources, *gpu.pipelines, *gpu.bindless)
        , m_views(requireOk(renderer::SceneViews::create(*gpu.pipelines)))
        , m_realtime(requireOk(renderer::RealtimeFrame::create(*gpu.pipelines)))
        , m_post(requireOk(renderer::Post::create(*gpu.resources, *gpu.pipelines)))
        , m_referencePost(requireOk(renderer::Post::create(*gpu.resources, *gpu.pipelines)))
        , m_tables(
              requireOk(renderer::readBsdfTables(std::filesystem::path(VCPT_DATA_DIR) / "luts" / "bsdf_tables.bin")))
        , m_tableBuffer(uploadBuffer(gpu, std::span<const float>(m_tables.gpuValues()), "bsdf tables"))
        , m_blueNoiseBuffer(uploadBuffer(
              gpu,
              std::span<const uint32_t>(
                  requireOk(renderer::readBlueNoise(std::filesystem::path(VCPT_DATA_DIR) / "noise" / "fast_noise.bin"))
                      .texels),
              "blue noise"))
        , m_fill(createKernel(gpu, "tests.ImageFromBuffer")) {
        m_graph.setSyncMode(graph::SyncMode::Precise);
        m_referenceGraph.setSyncMode(graph::SyncMode::Precise);
        const auto readback = [&](const char* name) {
            return requireOk(gpu.resources->createBuffer({.name = name,
                                                          .size = pixels() * 4,
                                                          .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                          .memory = rhi::MemoryUsage::Readback}));
        };
        m_displayReadback = readback("ghosting display readback");
        m_reprojectionReadback = readback("ghosting reprojection readback");
        m_output = requireOk(gpu.resources->createImage({.name = "ghosting output",
                                                         .format = VK_FORMAT_R8G8B8A8_UNORM,
                                                         .extent = extent,
                                                         .usage = VK_IMAGE_USAGE_STORAGE_BIT}));
    }
    RealtimeRunner(const RealtimeRunner&) = delete;
    RealtimeRunner& operator=(const RealtimeRunner&) = delete;
    RealtimeRunner(RealtimeRunner&&) = delete;
    RealtimeRunner& operator=(RealtimeRunner&&) = delete;
    ~RealtimeRunner() {
        requireOk(m_gpu.frames->waitIdle());
        m_gpu.resources->destroy(m_output);
        m_gpu.resources->destroy(m_displayReadback);
        m_gpu.resources->destroy(m_reprojectionReadback);
        m_gpu.resources->destroy(m_tableBuffer);
        m_gpu.resources->destroy(m_blueNoiseBuffer);
        if (!m_radiance.isNull()) {
            m_gpu.resources->destroy(m_radiance);
        }
    }

    uint64_t pixels() const { return uint64_t{m_extent.width} * m_extent.height; }
    scene::GpuScene& scene() { return *m_scene; }

    struct Readback {
        std::vector<uint32_t> reprojection; // when asked for
        std::vector<uint8_t> display;       // RGBA8, when asked for
    };

    // One real-time frame through post at manual `ev100`, without dither. The flicker measure reads no reprojection:
    // at 1440p its copy and readback are 15 MB a frame.
    Readback frame(uint32_t index, const renderer::Camera& camera, const renderer::Camera& previousCamera,
                   const renderer::RealtimeSettings& settings, float ev100, bool readDisplay,
                   bool readReprojection = true) {
        runFrame(m_gpu, [&](const rhi::Frame& frame) {
            const scene::SceneBindings bindings = requireOk(m_scene->declareFrame(m_graph, *frame.transient));
            const renderer::SceneFrame sceneFrame{
                .camera = camera,
                .previousCamera = previousCamera,
                .extent = m_extent,
                .frameIndex = index,
                .historyValid = index > 0,
                .jitter = settings.jitter ? renderer::haltonJitter(index) : float2{0.5F, 0.5F},
                .stillFrames = index > 0 && renderer::sameCamera(camera, previousCamera) &&
                                       m_scene->version() == m_lastSceneVersion
                                   ? m_stillFrames + 1
                                   : 0,
                .framesSinceCameraMoved =
                    renderer::framesSinceCameraMoved(camera, previousCamera, index > 0, m_framesSinceCameraMoved),
                .unchangedSceneFrames = renderer::unchangedSceneFrames(
                    index > 0, m_scene->version() == m_lastSceneVersion, m_unchangedSceneFrames)};
            m_lastSceneVersion = m_scene->version();
            m_stillFrames = sceneFrame.stillFrames;
            m_unchangedSceneFrames = sceneFrame.unchangedSceneFrames;
            m_framesSinceCameraMoved = sceneFrame.framesSinceCameraMoved;
            const renderer::RealtimeFrameResources resources =
                m_realtime.declareFrame(m_graph, m_views, bindings, sceneFrame, settings,
                                        {.tables = m_tables.describe(m_gpu.resources->buffer(m_tableBuffer).address),
                                         .buffer = m_graph.importBuffer(m_tableBuffer)},
                                        m_graph.importImage(m_output),
                                        {.address = m_gpu.resources->buffer(m_blueNoiseBuffer).address,
                                         .buffer = m_graph.importBuffer(m_blueNoiseBuffer)});
            const graph::ImageRef display = createDisplay(m_graph);
            m_post.declare(m_graph, frame, resources.radiance, display, m_extent,
                           {.autoExposure = false, .ev100 = ev100, .dither = false}, 0.0F, index == 0);
            if (readReprojection) {
                copyOut(resources.reprojection, m_reprojectionReadback);
            }
            finishDisplay(m_graph, display, readDisplay);
            requireOk(m_graph.execute(frame));
        });
        requireOk(m_gpu.frames->waitIdle());
        Readback result;
        if (readReprojection) {
            result.reprojection = readBuffer<uint32_t>(m_gpu, m_reprojectionReadback, pixels());
        }
        if (readDisplay) {
            result.display = readBuffer<uint8_t>(m_gpu, m_displayReadback, pixels() * 4);
        }
        return result;
    }

    // Exposed radiance (a reference) through the same post pass at exposure 1, without dither.
    std::vector<uint8_t> display(std::span<const float4> exposed) {
        if (m_radiance.isNull()) {
            m_radiance = requireOk(m_gpu.resources->createBuffer({.name = "ghosting reference radiance",
                                                                  .size = pixels() * sizeof(float4),
                                                                  .memory = rhi::MemoryUsage::Upload}));
        }
        const rhi::Buffer& buffer = m_gpu.resources->buffer(m_radiance);
        std::memcpy(buffer.mapped, exposed.data(), exposed.size_bytes());
        requireOk(m_gpu.resources->flush(buffer));
        runFrame(m_gpu, [&](const rhi::Frame& frame) {
            graph::RenderGraph& graph = m_referenceGraph;
            const graph::ImageRef radiance = graph.createImage({.name = "ghosting reference image",
                                                                .format = VK_FORMAT_R32G32B32A32_SFLOAT,
                                                                .extent = m_extent,
                                                                .usage = VK_IMAGE_USAGE_STORAGE_BIT});
            const graph::BufferRef values = graph.importBuffer(m_radiance);
            graph.addPass("fill", {use(values, Usage::ComputeRead), use(radiance, Usage::ComputeWrite)},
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
            const graph::ImageRef display = createDisplay(graph);
            m_referencePost.declare(graph, frame, radiance, display, m_extent,
                                    {.autoExposure = false, .ev100 = kUnitExposureEv100, .dither = false}, 0.0F, true);
            finishDisplay(graph, display, true);
            requireOk(graph.execute(frame));
        });
        requireOk(m_gpu.frames->waitIdle());
        return readBuffer<uint8_t>(m_gpu, m_displayReadback, pixels() * 4);
    }

private:
    // log2(100 / 1.2): exposureFromEv100 gives 1 here, so exposed references show as they are.
    static constexpr float kUnitExposureEv100 = 6.3808217F;

    graph::ImageRef createDisplay(graph::RenderGraph& graph) const {
        return graph.createImage({.name = "ghosting display",
                                  .format = VK_FORMAT_R8G8B8A8_UNORM,
                                  .extent = m_extent,
                                  .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT});
    }

    void finishDisplay(graph::RenderGraph& graph, graph::ImageRef display, bool read) const {
        if (!read) {
            graph.markOutput(display);
            return;
        }
        const graph::BufferRef target = graph.importBuffer(m_displayReadback);
        graph.addPass("copy display", {use(display, Usage::TransferSrc), use(target, Usage::TransferDst)},
                      [display, target](graph::PassContext& context) -> Result<> {
                          context.commands().copyImageToBuffer(context.image(display), context.buffer(target));
                          return {};
                      });
        graph.addPass("read back", {use(target, Usage::HostRead)}, [](graph::PassContext&) -> Result<> { return {}; });
    }

    void copyOut(graph::BufferRef source, rhi::BufferHandle handle) {
        const graph::BufferRef target = m_graph.importBuffer(handle);
        m_graph.addPass("copy reprojection", {use(source, Usage::TransferSrc), use(target, Usage::TransferDst)},
                        [source, target, bytes = pixels() * 4](graph::PassContext& context) -> Result<> {
                            context.commands().copyBuffer(context.buffer(source), context.buffer(target), bytes);
                            return {};
                        });
        m_graph.addPass("read back", {use(target, Usage::HostRead)},
                        [](graph::PassContext&) -> Result<> { return {}; });
    }

    GpuContext& m_gpu;
    VkExtent2D m_extent;
    std::unique_ptr<scene::GpuScene> m_scene;
    uint64_t m_lastSceneVersion = ~uint64_t{0}; // for SceneFrame::stillFrames
    uint32_t m_stillFrames = 0;
    uint32_t m_framesSinceCameraMoved = renderer::kCameraNeverMoved;
    uint32_t m_unchangedSceneFrames = 0; // SceneFrame::unchangedSceneFrames
    graph::RenderGraph m_graph;
    graph::RenderGraph m_referenceGraph;
    renderer::SceneViews m_views;
    renderer::RealtimeFrame m_realtime;
    renderer::Post m_post;
    renderer::Post m_referencePost;
    renderer::BsdfTables m_tables;
    rhi::BufferHandle m_tableBuffer;
    rhi::BufferHandle m_blueNoiseBuffer;
    rhi::PipelineHandle m_fill;
    rhi::BufferHandle m_displayReadback;
    rhi::BufferHandle m_reprojectionReadback;
    rhi::BufferHandle m_radiance;
    rhi::ImageHandle m_output;
};

// Converged references of frozen frames, from the cache when it has them (plan: Ghosting references).
class References {
public:
    References(GpuContext& gpu, const Scenario& scenario, VkExtent2D extent)
        : m_gpu(gpu)
        , m_scenario(scenario)
        , m_extent(extent)
        , m_directory(referenceDirectory(scenario, extent)) {
        // Everything the reference's image depends on, apart from the frame's own state: the reference pass's source
        // files (as the shader compiler reports them, so other passes' edits don't invalidate references), the
        // packages' bytes, the extent, the sample count and the exposure.
        const rhi::PipelineHandle pass = requireOk(gpu.pipelines->createCompute(
            {.name = "reference",
             .shader = {.module = "passes.Reference", .constants = {{.name = "kSceneLayers", .value = false}}}}));
        std::vector<std::filesystem::path> sources = gpu.pipelines->pipeline(pass).dependencies;
        std::ranges::sort(sources);
        m_base.addString("ghosting references 1");
        for (const std::filesystem::path& source : sources) {
            m_base.addString(source.filename().string());
            m_base.addText(source);
        }
        for (const std::string& package : scenario.packages) {
            m_base.addString(package);
            m_base.addFile(std::filesystem::path(VCPT_COOKED_DIR) / (package + ".vcscene"));
        }
        m_base.addValue(extent.width);
        m_base.addValue(extent.height);
        m_base.addValue(scenario.referenceSamples);
        m_base.addValue(scenario.ev100);
    }

    uint32_t rendered() const { return m_rendered; }

    // The exposed reference of `frame`; frames must come in increasing order (events replay as they pass).
    std::vector<float4> frame(uint32_t frame, const renderer::Camera& camera) {
        Fnv key = m_base;
        key.addString(m_scenario.name);
        key.addValue(frame);
        key.addValue(camera.viewToWorld);
        key.addValue(camera.verticalFov);
        for (const Event& event : m_scenario.events) {
            if (event.frame <= frame) {
                key.addString(event.name);
                key.addValue(event.frame);
            }
        }
        const std::filesystem::path path = m_directory / std::format("{:04}-{:016x}.exr", frame, key.value());
        if (std::filesystem::exists(path)) {
            renderer::ExrImage image = requireOk(renderer::readExr(path));
            if (image.width == m_extent.width && image.height == m_extent.height && !image.layers.empty()) {
                removeSuperseded(path);
                return std::move(image.layers.front().pixels);
            }
        }
        if (!m_runner) {
            m_runner = std::make_unique<ReferenceRunner>(m_gpu, loadCooked(m_scenario.packages.front()), m_extent);
            for (size_t i = 1; i < m_scenario.packages.size(); ++i) {
                requireOk(m_runner->scene().addPackage(loadCooked(m_scenario.packages[i])));
            }
        }
        while (m_nextEvent < m_scenario.events.size() && m_scenario.events[m_nextEvent].frame <= frame) {
            m_scenario.events[m_nextEvent++].apply(m_runner->scene());
        }
        if (m_scenario.animate) {
            m_scenario.animate(m_runner->scene(), frame);
        }
        m_runner->reference().reset();
        const Means means = m_runner->render(camera, {}, m_scenario.referenceSamples);
        const float exposure = renderer::exposureFromEv100(m_scenario.ev100);
        std::vector<float4> exposed(means.direct.size());
        for (size_t i = 0; i < exposed.size(); ++i) {
            for (int c = 0; c < 3; ++c) {
                exposed[i][c] =
                    std::min((means.emission[i][c] + means.direct[i][c] + means.indirect[i][c]) * exposure, kHalfMax);
            }
            exposed[i].w = 1.0F;
        }
        std::filesystem::create_directories(m_directory);
        const std::array layers = {renderer::ExrLayer{.name = "", .pixels = exposed}};
        requireOk(renderer::writeExr(path, m_extent.width, m_extent.height, layers, renderer::ExrPrecision::Half));
        removeSuperseded(path);
        ++m_rendered;
        return exposed;
    }

private:
    GpuContext& m_gpu;
    const Scenario& m_scenario;
    VkExtent2D m_extent;
    std::filesystem::path m_directory;
    Fnv m_base;
    std::unique_ptr<ReferenceRunner> m_runner;
    size_t m_nextEvent = 0;
    uint32_t m_rendered = 0;
};

renderer::Camera previousCamera(const Scenario& scenario, uint32_t frame) {
    return scenario.camera(frame > 0 ? frame - 1 : 0);
}

} // namespace

std::vector<uint32_t> sampledFrames(const Scenario& scenario) {
    std::set<uint32_t> frames;
    for (uint32_t frame = 0; frame < scenario.frames; frame += 30) {
        frames.insert(frame);
    }
    for (const uint32_t frame : {0U, 1U, 2U, 4U, 8U, 16U, 32U}) {
        if (frame < scenario.frames) {
            frames.insert(frame);
        }
    }
    if (scenario.frames > 0) {
        frames.insert(scenario.frames - 1);
    }
    for (const Event& event : scenario.events) {
        for (const int offset : {-2, -1, 0, 1, 2, 4, 8, 16, 32}) {
            const int64_t frame = int64_t{event.frame} + offset;
            if (frame >= 0 && frame < int64_t{scenario.frames}) {
                frames.insert(static_cast<uint32_t>(frame));
            }
        }
    }
    return {frames.begin(), frames.end()};
}

std::vector<uint8_t> advanceAges(std::span<const uint8_t> previous, std::span<const uint32_t> reprojection,
                                 VkExtent2D extent) {
    std::vector<uint8_t> ages(reprojection.size(), 0);
    for (size_t i = 0; i < reprojection.size(); ++i) {
        const uint32_t packed = reprojection[i];
        if ((packed & VCPT_REPROJECTION_VALID) == 0 || previous.empty()) {
            continue;
        }
        const uint32_t x = packed & VCPT_REPROJECTION_COORDINATE_MASK;
        const uint32_t y = (packed >> VCPT_REPROJECTION_Y_SHIFT) & VCPT_REPROJECTION_COORDINATE_MASK;
        if (x < extent.width && y < extent.height) {
            ages[i] = static_cast<uint8_t>(std::min<uint32_t>(previous[size_t{y} * extent.width + x] + 1U, kMaxAge));
        }
    }
    return ages;
}

FrameError compareDisplays(std::span<const uint8_t> test, std::span<const uint8_t> reference,
                           std::span<const uint8_t> ages, VkExtent2D extent, uint32_t frame) {
    const size_t pixels = size_t{extent.width} * extent.height;
    REQUIRE(test.size() == pixels * 4);
    REQUIRE(reference.size() == pixels * 4);
    std::vector<float> testRgb(pixels * 3);
    std::vector<float> referenceRgb(pixels * 3);
    for (size_t i = 0; i < pixels; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            testRgb[i * 3 + c] = srgbToLinear(test[i * 4 + c]);
            referenceRgb[i * 3 + c] = srgbToLinear(reference[i * 4 + c]);
        }
    }
    FLIP::Parameters parameters;
    float mean = 0.0F;
    float* errorMap = nullptr;
    FLIP::evaluate(referenceRgb.data(), testRgb.data(), static_cast<int>(extent.width), static_cast<int>(extent.height),
                   false, parameters, false, true, mean, &errorMap);
    const std::vector<float> errors(errorMap, errorMap + pixels);
    delete[] errorMap; // NOLINT(cppcoreguidelines-owning-memory): FLIP's API allocates it with new[]

    FrameError result{.frame = frame, .mean = mean};
    std::vector<float> sorted = errors;
    const auto p99 = sorted.begin() + static_cast<std::ptrdiff_t>(0.99 * static_cast<double>(pixels - 1));
    std::ranges::nth_element(sorted, p99);
    result.p99 = *p99;
    std::array<double, 4> trailSums{};
    double settledSum = 0.0;
    double testLuminance = 0.0;
    double referenceLuminance = 0.0;
    uint64_t bad = 0;
    for (size_t i = 0; i < pixels; ++i) {
        testLuminance += (0.2126 * testRgb[i * 3]) + (0.7152 * testRgb[(i * 3) + 1]) + (0.0722 * testRgb[(i * 3) + 2]);
        referenceLuminance += (0.2126 * referenceRgb[i * 3]) + (0.7152 * referenceRgb[(i * 3) + 1]) +
                              (0.0722 * referenceRgb[(i * 3) + 2]);
        bad += errors[i] > kBadFlip ? 1 : 0;
        if (ages.empty()) {
            continue;
        }
        for (size_t a = 0; a < kTrailAges.size(); ++a) {
            if (ages[i] == kTrailAges[a]) {
                trailSums[a] += errors[i];
                ++result.trailPixels[a];
            }
        }
        if (ages[i] >= kSettledAge) {
            settledSum += errors[i];
            ++result.settledPixels;
        }
    }
    result.badShare = static_cast<double>(bad) / static_cast<double>(pixels);
    for (size_t a = 0; a < kTrailAges.size(); ++a) {
        result.trail[a] = result.trailPixels[a] > 0 ? trailSums[a] / static_cast<double>(result.trailPixels[a]) : 0.0;
    }
    result.settled = result.settledPixels > 0 ? settledSum / static_cast<double>(result.settledPixels) : 0.0;
    result.brightness = referenceLuminance > 0.0 ? testLuminance / referenceLuminance - 1.0 : 0.0;
    return result;
}

std::vector<Settling> settlingTimes(const Scenario& scenario, std::span<const FrameError> errors) {
    std::vector<Settling> result;
    result.reserve(scenario.events.size());
    for (size_t e = 0; e < scenario.events.size(); ++e) {
        const Event& event = scenario.events[e];
        const uint32_t next = e + 1 < scenario.events.size() ? scenario.events[e + 1].frame : scenario.frames;
        std::vector<double> before;
        before.reserve(errors.size());
        for (const FrameError& error : errors) {
            // The first 32 frames start without history anywhere; they're the start's settling, not a steady level.
            if (error.frame < event.frame && error.frame + 30 >= event.frame && error.frame >= kSettledAge) {
                before.push_back(error.mean);
            }
        }
        Settling settling{.event = event.name};
        if (!before.empty()) {
            std::ranges::sort(before);
            const double steady = before[before.size() / 2];
            const double bound = std::max(steady * 1.1, steady + 0.005);
            for (const FrameError& error : errors) {
                if (error.frame >= event.frame && error.frame < next && error.mean <= bound) {
                    settling.frames = error.frame - event.frame;
                    break;
                }
            }
            settling.interrupted = !settling.frames && next < scenario.frames;
        }
        result.push_back(settling);
    }
    return result;
}

std::filesystem::path cacheDirectory() {
    if (const std::optional<std::string> overridden = environmentVariable("VCPT_GHOSTING_CACHE")) {
        return *overridden;
    }
    return VCPT_GHOSTING_CACHE_DIR;
}

Report run(GpuContext& gpu, const Scenario& scenario, VkExtent2D extent, renderer::RealtimeSettings settings,
           std::string_view dumpLabel) {
    std::optional<std::filesystem::path> dump;
    if (const std::optional<std::string> dir = environmentVariable("VCPT_DUMP_DIR"); dir && !dumpLabel.empty()) {
        dump = std::filesystem::path(*dir) / sanitized(scenario.name);
        std::filesystem::create_directories(*dump);
    }
    settings.view = renderer::RealtimeView::Lit;
    settings.ev100 = scenario.ev100; // the exposure-relative thresholds see the scenario's exposure
    RealtimeRunner realtime(gpu, scenario, extent);
    References references(gpu, scenario, extent);
    const std::vector<uint32_t> sampled = sampledFrames(scenario);
    Report report;
    report.frames.reserve(sampled.size());
    std::vector<uint8_t> ages;
    size_t nextEvent = 0;
    size_t nextSample = 0;
    for (uint32_t frame = 0; frame < scenario.frames; ++frame) {
        while (nextEvent < scenario.events.size() && scenario.events[nextEvent].frame <= frame) {
            scenario.events[nextEvent++].apply(realtime.scene());
        }
        if (scenario.animate) {
            scenario.animate(realtime.scene(), frame);
        }
        const bool sample = nextSample < sampled.size() && sampled[nextSample] == frame;
        const renderer::Camera camera = scenario.camera(frame);
        RealtimeRunner::Readback readback =
            realtime.frame(frame, camera, previousCamera(scenario, frame), settings, scenario.ev100, sample);
        ages = advanceAges(ages, readback.reprojection, extent);
        if (sample) {
            ++nextSample;
            const std::vector<float4> exposed = references.frame(frame, camera);
            const std::vector<uint8_t> shown = realtime.display(exposed);
            report.frames.push_back(compareDisplays(readback.display, shown, ages, extent, frame));
            if (dump) {
                writePpm(*dump / std::format("{}-{:03}.ppm", sanitized(dumpLabel), frame), readback.display, extent);
                writePpm(*dump / std::format("reference-{:03}.ppm", frame), shown, extent);
            }
        }
    }
    report.settling = settlingTimes(scenario, report.frames);
    report.referencesRendered = references.rendered();
    return report;
}

namespace {

// Each pixel's temporal standard deviation of displayed luminance (linear, in [0, 1]) over the displays added, by
// Welford's running mean and sum of squared deviations per pixel.
// Source: Welford, "Note on a Method for Calculating Corrected Sums of Squares and Products", Technometrics 4(3), 1962.
class FlickerAccumulator {
public:
    explicit FlickerAccumulator(uint64_t pixels) : m_mean(pixels, 0.0), m_squares(pixels, 0.0) {
        // sRGB decoded once per code value: per pixel and channel, std::pow took most of a 1440p frame's measuring.
        for (uint32_t code = 0; code < 256; ++code) {
            m_decoded.at(code) = srgbToLinear(static_cast<uint8_t>(code));
        }
    }

    void add(std::span<const uint8_t> display) {
        REQUIRE(display.size() == m_mean.size() * 4);
        const auto n = static_cast<double>(++m_count);
        for (size_t i = 0; i < m_mean.size(); ++i) {
            const double luminance = (0.2126 * m_decoded[display[i * 4]]) + (0.7152 * m_decoded[display[(i * 4) + 1]]) +
                                     (0.0722 * m_decoded[display[(i * 4) + 2]]);
            const double delta = luminance - m_mean[i];
            m_mean[i] += delta / n;
            m_squares[i] += delta * (luminance - m_mean[i]);
        }
    }

    [[nodiscard]] std::vector<double> deviations() const {
        std::vector<double> result(m_mean.size());
        for (size_t i = 0; i < m_mean.size(); ++i) {
            result[i] = std::sqrt(m_squares[i] / static_cast<double>(std::max(m_count, uint32_t{2}) - 1));
        }
        return result;
    }

private:
    std::vector<double> m_mean;
    std::vector<double> m_squares;
    std::array<double, 256> m_decoded{};
    uint32_t m_count = 0;
};

// The mean, 99th percentile and maximum of per-pixel deviations (reordered).
Flicker summarizeFlicker(std::vector<double> deviations) {
    double sum = 0.0;
    for (const double deviation : deviations) {
        sum += deviation;
    }
    const auto pixels = static_cast<double>(deviations.size());
    Flicker flicker{.mean = sum / pixels};
    flicker.max = *std::ranges::max_element(deviations);
    const auto p99 = deviations.begin() + static_cast<std::ptrdiff_t>(0.99 * (pixels - 1.0));
    std::ranges::nth_element(deviations, p99);
    flicker.p99 = *p99;
    return flicker;
}

} // namespace

Flicker measureFlicker(GpuContext& gpu, const Scenario& scenario, VkExtent2D extent,
                       renderer::RealtimeSettings settings, uint32_t warmup, uint32_t frames,
                       std::string_view dumpLabel) {
    settings.view = renderer::RealtimeView::Lit;
    settings.ev100 = scenario.ev100;
    RealtimeRunner realtime(gpu, scenario, extent);
    const renderer::Camera camera = scenario.camera(0);
    const uint64_t pixels = realtime.pixels();
    FlickerAccumulator accumulator(pixels);
    std::vector<uint8_t> last;
    for (uint32_t frame = 0; frame < warmup + frames; ++frame) {
        const bool measured = frame >= warmup;
        const RealtimeRunner::Readback readback =
            realtime.frame(frame, camera, camera, settings, scenario.ev100, measured, false);
        if (!measured) {
            continue;
        }
        if (frame + 1 == warmup + frames) {
            last = readback.display;
        }
        accumulator.add(readback.display);
    }
    const std::vector<double> deviations = accumulator.deviations();
    if (const std::optional<std::string> dir = environmentVariable("VCPT_DUMP_DIR"); dir && !dumpLabel.empty()) {
        const std::filesystem::path dump = std::filesystem::path(*dir) / sanitized(scenario.name);
        std::filesystem::create_directories(dump);
        std::vector<uint8_t> map(pixels * 4, 255);
        for (uint64_t i = 0; i < pixels; ++i) {
            const auto gray = static_cast<uint8_t>(std::lround(std::clamp(deviations[i] / 0.05, 0.0, 1.0) * 255.0));
            map[i * 4] = gray;
            map[(i * 4) + 1] = gray;
            map[(i * 4) + 2] = gray;
        }
        writePpm(dump / std::format("{}-flicker.ppm", sanitized(dumpLabel)), map, extent);
        writePpm(dump / std::format("{}-last.ppm", sanitized(dumpLabel)), last, extent);
    }
    return summarizeFlicker(deviations);
}

Flicker displayFlicker(std::span<const std::vector<uint8_t>> displays) {
    REQUIRE(!displays.empty());
    FlickerAccumulator accumulator(displays.front().size() / 4);
    for (const std::vector<uint8_t>& display : displays) {
        accumulator.add(display);
    }
    return summarizeFlicker(accumulator.deviations());
}

std::vector<std::vector<uint8_t>> captureDisplays(GpuContext& gpu, const Scenario& scenario, VkExtent2D extent,
                                                  renderer::RealtimeSettings settings,
                                                  std::span<const uint32_t> frames) {
    settings.view = renderer::RealtimeView::Lit;
    settings.ev100 = scenario.ev100;
    RealtimeRunner realtime(gpu, scenario, extent);
    std::vector<std::vector<uint8_t>> displays;
    displays.reserve(frames.size());
    size_t nextEvent = 0;
    size_t next = 0;
    for (uint32_t frame = 0; frame < scenario.frames && next < frames.size(); ++frame) {
        while (nextEvent < scenario.events.size() && scenario.events[nextEvent].frame <= frame) {
            scenario.events[nextEvent++].apply(realtime.scene());
        }
        if (scenario.animate) {
            scenario.animate(realtime.scene(), frame);
        }
        const bool read = frames[next] == frame;
        RealtimeRunner::Readback readback = realtime.frame(
            frame, scenario.camera(frame), previousCamera(scenario, frame), settings, scenario.ev100, read, false);
        if (read) {
            displays.push_back(std::move(readback.display));
            ++next;
        }
    }
    REQUIRE(displays.size() == frames.size());
    return displays;
}

void print(const Scenario& scenario, const Report& report) {
    std::println("ghosting: {} ({} references rendered, the rest cached)", scenario.name, report.referencesRendered);
    std::println("  frame   mean FLIP   p99    >0.5    trail 1/2/4/8 frames (pixels)                      settled  "
                 "brightness");
    for (const FrameError& error : report.frames) {
        std::println("  {:5}   {:.4f}    {:.3f}  {:.4f}  {:.3f}/{:.3f}/{:.3f}/{:.3f} ({}/{}/{}/{})   {:.4f}  {:+.1f}%",
                     error.frame, error.mean, error.p99, error.badShare, error.trail[0], error.trail[1], error.trail[2],
                     error.trail[3], error.trailPixels[0], error.trailPixels[1], error.trailPixels[2],
                     error.trailPixels[3], error.settled, 100.0 * error.brightness);
    }
    for (const Settling& settling : report.settling) {
        if (settling.frames) {
            std::println("  settling after '{}': {} frames", settling.event, *settling.frames);
        } else if (settling.interrupted) {
            std::println("  settling after '{}': not before the next event", settling.event);
        } else {
            std::println("  settling after '{}': not within the scenario", settling.event);
        }
    }
}

} // namespace vcpt::test::ghosting
