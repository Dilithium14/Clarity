#pragma once

#include "core/Error.h"
#include "core/StructLayout.h"
#include "graph/RenderGraph.h"
#include "renderer/BlueNoise.h"
#include "renderer/BsdfTables.h"
#include "renderer/FiniteCheck.h"
#include "renderer/Post.h"
#include "renderer/PrototypeFrame.h"
#include "renderer/RealtimeFrame.h"
#include "renderer/Reference.h"
#include "renderer/SceneViews.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/Vulkan.h"

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace vcpt::rhi {
class BindlessSet;
class ResourceManager;
class UiPass;
struct Frame;
} // namespace vcpt::rhi

namespace vcpt::renderer {

#ifdef NDEBUG
inline constexpr bool kFiniteChecksByDefault = false;
#else
inline constexpr bool kFiniteChecksByDefault = true;
#endif

// What a scene frame shows: a debug view of the primary hits, or the reference path tracer.
enum class RenderMode : uint8_t {
    DebugView,
    Reference,
    Prototype, // the timing prototype: the real frame's rays with dummy shading
    Realtime,  // the real-time frame, built through M6 to M8
};

struct FrameSettings {
    float timeSeconds = 0.0F;
    VkExtent2D headlessExtent{.width = 1280, .height = 720}; // when the frame has no swapchain image
    // Presenting, the frame's height in pixels, its width from the window's aspect ratio; 0 renders at the window's
    // size. The present blit scales the frame to the window, linearly filtered: a plain resize, no upscaler (decision
    // 0213 admits only a vendor-neutral, high-quality one).
    uint32_t renderHeight = 0;
    // A frame in a window that presents nothing (a subframe of a displayed one, decision 0226): the window's size, so
    // it renders at the size the presented frame does, whatever the video memory check steps it down to. Zero:
    // headless.
    VkExtent2D windowExtent{};
    Camera camera;
    RenderMode mode = RenderMode::DebugView;
    DebugViewSettings debugView;
    ReferenceSettings reference;
    ReferenceView referenceView;
    uint32_t referenceSampleLimit = kReferenceMaxSamples;
    // Indirect lighting at full resolution instead of half, this card's default (decision 0021), for the prototype.
    // The real-time frame reads RealtimeSettings::indirectResolution, which the app sets from the same switch.
    bool fullResolutionIndirect = false;
    RealtimeSettings realtime;
    // Exposure and tone mapping for the lit real-time view and the reference mode (decisions 0058 and 0059). In auto
    // mode the real-time frame's exposure-relative thresholds take auto-exposure's latest reading, replacing
    // `realtime.ev100`; in manual mode they take `post.ev100`.
    PostSettings post;
    // The camera jumped (a teleport, a scripted cut): every temporal pass starts over (plan: Motion vectors).
    bool cameraCut = false;
    // This frame repeats the previous frame's camera and time as one more sample of the same displayed frame (the
    // real-time samples per pixel, decision 0226). It counts as still only where the displayed frame did: a subframe
    // of a moving view has zero motion but keeps the moving view's history rules (the denoiser's clip, among them).
    bool subframe = false;
};

// The video memory check before each real-time frame (decision 0231): the frame's resources are sized by a sizing graph
// against the device-local budget less a margin, and when they don't fit the frame steps down in a fixed order, logged,
// never silently.
struct MemoryGuard {
    struct Reading {
        uint64_t usage = 0;  // the device-local heaps' bytes in use by this process
        uint64_t budget = 0; // and what the driver lets it use
    };
    std::function<Reading()> query;     // rhi::Device::videoMemory
    std::function<Result<>()> waitIdle; // waits for the device and runs the deferred destructions
    // Debug: the budget is at most this many bytes (0: the driver's), to try a smaller card's step-down.
    uint64_t budgetLimit = 0;
};

// The share of the budget the check keeps free: transient uploads, acceleration structure rebuilds, the driver's own.
inline constexpr uint64_t kMemoryMarginDivisor = 10;

// The render heights the last step tries, tallest first, each below the frame's own.
inline constexpr std::array<uint32_t, 9> kMemoryStepHeights = {1800, 1600, 1440, 1200, 1080, 900, 720, 540, 360};

// Where the video memory check left the frame. The steps, in their order: half-resolution indirect light, the
// half-precision direction history, then a lower render height.
struct MemoryStepDown {
    bool halfResolutionIndirect = false;
    bool halfPrecisionDirections = false;
    uint32_t renderHeight = 0; // the lowered height; 0 when the height wasn't lowered
    bool fits = true;          // false when even the last step didn't fit: the frame renders anyway, logged
    uint64_t projected = 0;    // the bytes in use the frame is expected to leave (after any frees before it)
    uint64_t limit = 0;        // the budget less the margin

    bool steppedDown() const { return halfResolutionIndirect || halfPrecisionDirections || renderHeight != 0; }
    bool sameSteps(const MemoryStepDown& other) const {
        return halfResolutionIndirect == other.halfResolutionIndirect &&
               halfPrecisionDirections == other.halfPrecisionDirections && renderHeight == other.renderHeight &&
               fits == other.fits;
    }
};

// The steps taken, in words, for the log and the status window ("none" without any).
std::string describeMemorySteps(const MemoryStepDown& steps);

// The largest side a frame renders at: what every desktop GPU supports (maxImageDimension2D).
inline constexpr uint32_t kMaxRenderDimension = 16384;

// The frame's size for a window of `window` at FrameSettings::renderHeight `height` (0: the window's own), each side
// at most kMaxRenderDimension, the window's aspect kept.
VkExtent2D renderExtent(VkExtent2D window, uint32_t height);

// The size a frame of these settings renders at, presenting to a `target` this size (zero: it presents nothing).
VkExtent2D frameExtent(const FrameSettings& settings, VkExtent2D target);

// Turns the scene into frames: with a scene, primary rays and one debug view, or the reference path tracer; without
// one, M1's test pattern. Either is blitted to the swapchain image with the UI drawn on top. Headless, the frame is
// still rendered and marked as the frame's output.
class Renderer {
public:
    // `ui` may be null (headless). The BSDF tables and the blue noise are uploaded with the first frame. Its pipelines
    // are built on `pipelineThreads` threads, 0 meaning one per hardware thread up to 8.
    static Result<std::unique_ptr<Renderer>> create(rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines,
                                                    const rhi::BindlessSet& bindless, const BsdfTables& tables,
                                                    const BlueNoise& blueNoise, const rhi::UiPass* ui,
                                                    uint32_t pipelineThreads = 0);

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    Renderer(Renderer&&) = delete;
    Renderer& operator=(Renderer&&) = delete;
    ~Renderer();

    // Declares and executes the frame's render graph into the frame's command buffer. With a memory guard, a real-time
    // frame may render with fewer resources than `settings` ask for (memoryStepDown()).
    Result<> render(const rhi::Frame& frame, const FrameSettings& settings);

    // Turns on the video memory check for real-time frames (MemoryGuard).
    void setMemoryGuard(MemoryGuard guard) { m_memoryGuard = std::move(guard); }
    // The last real-time frame's check.
    const MemoryStepDown& memoryStepDown() const { return m_memoryStepDown; }

    graph::RenderGraph& graph() { return m_graph; }

    // The scene to trace from the next frame on; null shows the test pattern. The renderer doesn't own it.
    void setScene(scene::GpuScene* scene) {
        m_scene = scene;
        m_previousCamera.reset();
        m_previousSceneVersion.reset();
        m_postReset = true;
        if (m_reference) {
            m_reference->reset();
        }
    }

    // The NaN and Inf check after each lighting pass (plan: Debugging): on by default in debug builds.
    bool finiteChecks() const { return m_finiteChecks; }
    // Reports of frames that produced a non-finite pixel, as they arrive (kFramesInFlight frames late).
    std::vector<FiniteReport> takeFiniteReports() { return std::exchange(m_finiteReports, {}); }
    // The rest, once the GPU is idle.
    std::vector<FiniteReport> drainFiniteReports();

    // Auto-exposure's latest reading, if one has arrived (a few frames late).
    std::optional<ExposureReading> exposureReading() const {
        return m_post ? m_post->reading() : std::optional<ExposureReading>{};
    }

    // Samples per pixel in the reference mode's means.
    uint32_t referenceSamples() const { return m_reference ? m_reference->samples() : 0; }

    // Copies the next frame's display image (RGBA8, display-encoded) to host memory. Once that frame has completed,
    // takeCapture() returns it, row by row from the top.
    struct Capture {
        VkExtent2D extent{};
        std::vector<uint8_t> rgba8;
    };
    void requestCapture() { m_captureRequested = true; }
    std::optional<Capture> takeCapture();

    // Copies the reference mode's means after the next reference frame to host memory, for EXR output. Once that
    // frame has completed, takeReferenceCapture() returns them, row by row from the top, in stored radiance.
    struct ReferenceCapture {
        VkExtent2D extent{};
        uint32_t samples = 0;
        std::vector<float4> emission;
        std::vector<float4> direct;
        std::vector<float4> indirect;
    };
    void requestReferenceCapture() { m_referenceCaptureRequested = true; }
    std::optional<ReferenceCapture> takeReferenceCapture();

    // Every struct the renderer shares with its shaders, for the startup layout check.
    static std::span<const StructLayout> sharedStructLayouts();

private:
    Renderer(rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines, const rhi::BindlessSet& bindless,
             const rhi::UiPass* ui)
        : m_resources(resources)
        , m_ui(ui)
        , m_graph(resources, pipelines, bindless)
        , m_sizing(resources, pipelines, bindless, graph::GraphMode::Sizing) {}

    // A buffer whose contents never change: device-local, filled from a staging buffer by a pass on the first frame.
    struct StaticBuffer {
        rhi::BufferHandle device;
        rhi::BufferHandle staging; // until the upload pass has run
        bool uploaded = false;
    };
    static Result<StaticBuffer> createStatic(rhi::ResourceManager& resources, const char* name,
                                             std::span<const std::byte> bytes);
    // The buffer for this frame's passes, with its upload pass on the first frame.
    graph::BufferRef declareStatic(StaticBuffer& buffer, const char* uploadPass);
    graph::BufferRef declareBsdfTables() { return declareStatic(m_bsdfTables, "bsdf tables upload"); }
    // Copies the means into readback buffers for takeReferenceCapture().
    void declareReferenceCapture(const ReferenceImages& images, VkExtent2D extent);
    // The real-time frame's settings as its passes see them.
    RealtimeSettings realtimeSettings(const FrameSettings& settings, bool checking) const;
    // The video memory check: steps `settings` down until the frame fits, frees what the frame replaces first when it
    // must (or the size changed), and logs any change of step.
    Result<> fitVideoMemory(FrameSettings& settings, const rhi::Frame& frame, const scene::SceneBindings& bindings,
                            const SceneFrame& sceneFrame, bool checking);

    // Ordered by alignment, largest first (clang-analyzer's padding check).
    rhi::ResourceManager& m_resources;
    const rhi::UiPass* m_ui;
    scene::GpuScene* m_scene = nullptr;
    const rhi::Buffer* m_captureBuffer = nullptr;                  // a persistent graph buffer in host memory
    std::array<const rhi::Buffer*, 3> m_referenceCaptureBuffers{}; // persistent graph buffers in host memory
    std::vector<FiniteReport> m_finiteReports;
    shared::GpuBsdfTables m_bsdfTableDesc{};
    std::optional<FiniteCheck> m_finiteCheck;
    graph::RenderGraph m_graph;
    graph::RenderGraph m_sizing; // the video memory check's (GraphMode::Sizing)
    std::optional<MemoryGuard> m_memoryGuard;
    MemoryStepDown m_memoryStepDown;
    // What the last sizing depended on: while it's unchanged, the frame takes the same steps without sizing again (a
    // sizing takes about 180 us of the CPU at 1440p).
    struct MemoryKey {
        RealtimeSettings settings; // effective, without the exposure
        uint64_t sceneVersion = 0;
        bool checkerboard = false;
        bool historyValid = false;
        friend bool operator==(const MemoryKey&, const MemoryKey&) = default;
    };
    std::optional<MemoryKey> m_memoryKey;
    uint32_t m_frameIndex = 0;
    uint32_t m_referenceCaptureSamples = 0;
    rhi::PipelineHandle m_testPattern;
    StaticBuffer m_bsdfTables;
    StaticBuffer m_blueNoise; // FAST blue noise (renderer/BlueNoise.h), for ReSTIR's sampling
    VkExtent2D m_captureExtent{};
    VkExtent2D m_referenceCaptureExtent{};
    VkExtent2D m_memoryExtent{}; // the last checked frame's requested extent
    std::optional<SceneViews> m_sceneViews;
    std::optional<Camera> m_previousCamera;                     // last scene frame's, for motion vectors
    std::optional<IndirectResolution> m_lastIndirectResolution; // last real-time frame's, as it traced
    std::optional<uint64_t> m_previousSceneVersion; // last scene frame's GpuScene::version(), for SceneFrame::still
    uint32_t m_stillFrames = 0;                     // SceneFrame::stillFrames
    uint32_t m_framesSinceCameraMoved = kCameraNeverMoved;
    uint32_t m_unchangedSceneFrames = 0; // SceneFrame::unchangedSceneFrames
    std::optional<Reference> m_reference;
    std::optional<PrototypeFrame> m_prototype;
    std::optional<RealtimeFrame> m_realtime;
    std::optional<Post> m_post;
    std::optional<float> m_lastTimeSeconds; // last frame's FrameSettings::timeSeconds, for auto-exposure's adaptation
    HistoryTracker m_history;               // what last frame's primary hit history belongs to
    bool m_finiteChecks = kFiniteChecksByDefault;
    bool m_captureRequested = false;
    bool m_referenceCaptureRequested = false;
    bool m_postReset = true; // auto-exposure jumps to its target on the next post (a new scene)
    RenderMode m_lastMode = RenderMode::DebugView;
};

} // namespace vcpt::renderer
