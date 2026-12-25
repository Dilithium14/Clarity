#pragma once

#include "core/Error.h"
#include "core/Handle.h"
#include "rhi/ShaderCompiler.h"
#include "rhi/Vulkan.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vcpt::rhi {

class BindlessSet;
class Device;
class FrameScheduler;

struct PipelineTag;
using PipelineHandle = Handle<PipelineTag>;

// How sure a run is to dispatch a pipeline, for PipelineLibrary::deferFrom: a renderer asks for every pipeline any
// frame could need, and a test or a headless run uses a few of them.
enum class PipelineNeed : uint8_t {
    Certain,
    Likely, // some setting or scene uses it
    Rare,   // few scenes use it (the material layers' variants)
};

struct ComputePipelineDesc {
    std::string name;
    ShaderDesc shader;
    PipelineNeed need = PipelineNeed::Certain;
};

struct ComputePipeline {
    ComputePipelineDesc desc;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::vector<std::filesystem::path> dependencies;              // the source files it was compiled from
    std::vector<std::filesystem::file_time_type> dependencyTimes; // their write times when last compiled
    std::string error; // why the last reload failed; empty once a compile succeeds
};

// Where createCompute() spent its time, since the library was created: Slang (or its disk cache) and the driver,
// summed over every thread that built pipelines.
struct PipelineBuildTimes {
    double compileSeconds = 0.0;
    double buildSeconds = 0.0;
    uint32_t pipelines = 0;
    uint32_t cachedShaders = 0; // of `pipelines`, those whose SPIR-V came from the shader cache
    std::string slowest;        // the pipeline that took longest, and its seconds: a cold launch can't beat it
    double slowestSeconds = 0.0;
};

// What one reloadChanged() call did.
struct ReloadReport {
    uint32_t reloaded = 0; // pipelines rebuilt from changed sources
    uint32_t failed = 0;   // pipelines whose changed sources didn't compile (they keep their old pipeline)
};

// Every compute pipeline, behind generational handles, so a pass holds a handle and never the VkPipeline that a
// shader reload replaces. All pipelines share one layout: the bindless set (set 0) and one push constant, the device
// address of the pass's parameters in the transient allocator (decision 0006).
class PipelineLibrary {
public:
    static constexpr uint32_t kPushConstantBytes = sizeof(VkDeviceAddress);

    // The largest cache file create() loads. The driver's cache keeps every pipeline it was ever given, so each shader
    // edit adds pipelines and the file only grows (decision 0120). A larger file is ignored: that run compiles cold,
    // and saveCache() then writes only the pipelines it built.
    static constexpr uintmax_t kMaxCacheBytes = 64ULL << 20U;

    // usePipeline's threads for the rare pipelines (the renderer's default for its own batch).
    static constexpr uint32_t kRareBuildThreads = 8;

    // `cacheFile` is where the pipeline cache is loaded from and saved to; empty means no disk cache. A cache from
    // another GPU or driver, or one past kMaxCacheBytes, is ignored.
    static Result<std::unique_ptr<PipelineLibrary>> create(const Device& device, FrameScheduler& frames,
                                                           const BindlessSet& bindless, ShaderCompiler& compiler,
                                                           std::filesystem::path cacheFile);

    PipelineLibrary(const PipelineLibrary&) = delete;
    PipelineLibrary& operator=(const PipelineLibrary&) = delete;
    PipelineLibrary(PipelineLibrary&&) = delete;
    PipelineLibrary& operator=(PipelineLibrary&&) = delete;
    // Waits for the GPU, then destroys every pipeline. It doesn't save the cache; call saveCache() for that.
    ~PipelineLibrary();

    // Compiles the shader and creates the pipeline. Slang's diagnostics are in the error. A desc this library already
    // built (same name, module and entry point) returns that pipeline's handle. Inside a batch it only reserves the
    // handle, and the pipeline is built by finishBatch().
    Result<PipelineHandle> createCompute(const ComputePipelineDesc& desc);

    // Pipelines asked for between beginBatch() and finishBatch() are compiled and built at finishBatch(), on up to
    // `workers` threads (the calling one among them): Slang is most of a cold start, and it compiles one shader per
    // global session at a time, so each worker opens one of its own; the driver's pipeline cache is internally
    // synchronized. A handle createCompute() returned in the batch names a pipeline only once finishBatch() succeeds.
    // With pipeline statistics captured, one thread builds them all, in order.
    void beginBatch();
    Result<> finishBatch(uint32_t workers);
    // While set, finishBatch() compiles on `workers` threads of its own and the calling thread runs `hook` about every
    // 16 ms until they finish, with how many of the batch's pipelines are built: the app pumps its window's events and
    // draws its progress there, so a long cold start doesn't leave the window blank or unresponsive (Windows marks a
    // window that handles no messages for 5 s as not responding). Empty: the calling thread compiles too.
    using WaitHook = std::function<void(size_t built, size_t total)>;
    void setWaitHook(WaitHook hook) { m_waitHook = std::move(hook); }

    // Pipelines of this need and up are built when a command list first binds them (usePipeline), not at creation or
    // finishBatch(), so a run that never dispatches them doesn't pay for them; a shader that doesn't compile then ends
    // the run there. Off by default: the app builds everything at startup, so nothing stalls when a level with other
    // materials streams in. The GPU tests, which build one pipeline at a time, defer from Likely, and headless runs
    // from Rare.
    void deferFrom(PipelineNeed need) { m_deferFrom = need; }

    // A live, built pipeline. A null or stale handle asserts.
    const ComputePipeline& pipeline(PipelineHandle handle) const;
    // pipeline(), built first if it was deferred: a rare one with every other rare one, in parallel, since a scene that
    // needs one needs most of them (one at a time, a coated scene's first frame took 170 s on a cold cache).
    const ComputePipeline& usePipeline(PipelineHandle handle);

    // Shader hot reload: recompiles every pipeline whose source files changed since its last compile. A successful
    // compile swaps in the new pipeline (handles stay valid) and destroys the old one once its frames retire. A failed
    // one keeps the old pipeline and records the error until a later compile succeeds. Call between frames.
    ReloadReport reloadChanged();

    // Shader hot reload spread over frames: checks the write times of up to `files` of the pipelines' source files
    // (each file once, however many pipelines include it, in turn), and runs reloadChanged() once one changed. Call
    // every frame between frames. Checking every file at once stalled the CPU (68 ms every 250 ms with every variant
    // built, 6.5 ms deduplicated: a hitch in motion every ten frames).
    ReloadReport pollChanged(uint32_t files);

    // Every pipeline's current reload error, as "name: message". Empty when every shader compiles.
    std::vector<std::string> errors() const;

    VkPipelineLayout layout() const { return m_layout; }

    PipelineBuildTimes buildTimes() const { return m_buildTimes; }

    // Whether the cache file existed, matched this GPU and driver, and was used.
    bool loadedCache() const { return m_loadedCache; }

    // Writes the cache file (through a temporary file, so a crash never leaves half a cache).
    // Skips the write when the cache holds no more than it loaded (no pipeline built since was new to it).
    Result<> saveCache() const;

    // Appends what the driver reports of every pipeline built from now on to `file`: its statistics (registers,
    // instructions) and any internal representations. For M9's kernel work: timestamps say a pass is slow, this says
    // what it compiled to. False when the device lacks VK_KHR_pipeline_executable_properties.
    bool captureStatistics(std::filesystem::path file);

private:
    PipelineLibrary(VkDevice device, FrameScheduler& frames, ShaderCompiler& compiler, std::filesystem::path cacheFile)
        : m_device(device)
        , m_frames(frames)
        , m_compiler(compiler)
        , m_cacheFile(std::move(cacheFile)) {}

    Result<VkPipeline> buildPipeline(const ComputePipelineDesc& desc, const CompiledShader& shader) const;

    // One pipeline's shader and pipeline, as a worker builds them.
    struct Built {
        Result<VkPipeline> pipeline = VkPipeline{VK_NULL_HANDLE};
        std::vector<std::filesystem::path> dependencies;
        double compileSeconds = 0.0;
        double buildSeconds = 0.0;
        bool cachedShader = false;
    };
    Built build(ShaderCompiler& compiler, const ComputePipelineDesc& desc) const;
    // Stores what build() made into the pipeline's record and its times.
    Result<> store(ComputePipeline& pipeline, Built built);
    // Builds every deferred pipeline of PipelineNeed::Rare as one batch.
    Result<> buildRare();
    Result<> writeStatistics(std::string_view name, VkPipeline pipeline) const;

    VkDevice m_device = VK_NULL_HANDLE;
    FrameScheduler& m_frames;
    ShaderCompiler& m_compiler;
    std::filesystem::path m_cacheFile;
    size_t m_loadedCacheBytes = 0; // the cache data create() loaded: saveCache() skips a cache that hasn't grown
    std::filesystem::path m_statisticsFile; // empty: pipelines capture nothing
    bool m_canCaptureStatistics = false;
    VkPipelineLayout m_layout = VK_NULL_HANDLE;
    VkPipelineCache m_cache = VK_NULL_HANDLE;
    bool m_loadedCache = false;
    PipelineBuildTimes m_buildTimes;
    bool m_batching = false;
    uint32_t m_buildThreads = kRareBuildThreads; // the last batch's (the app's --pipeline-threads), for buildRare()
    std::optional<PipelineNeed> m_deferFrom;     // deferFrom()
    WaitHook m_waitHook;                         // setWaitHook()
    std::vector<PipelineHandle> m_batch;         // reserved by createCompute() inside a batch, built by finishBatch()
    HandlePool<ComputePipeline, PipelineTag> m_pipelines;
    // pollChanged()'s list: every pipeline's source files once, with the write times their pipelines were built from,
    // rebuilt after any pipeline is stored or reloaded (m_watchStale); m_watchNext is the next file to check.
    struct WatchedFile {
        std::filesystem::path path;
        std::filesystem::file_time_type time;
    };
    std::vector<WatchedFile> m_watched;
    size_t m_watchNext = 0;
    bool m_watchStale = true;
};

} // namespace vcpt::rhi
