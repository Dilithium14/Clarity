#pragma once

#include "core/Error.h"
#include "graph/GraphCompiler.h"
#include "graph/Usage.h"
#include "rhi/ResourceManager.h"
#include "rhi/Vulkan.h"

#include <array>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vcpt::rhi {
class BindlessSet;
class CommandList;
class PipelineLibrary;
struct Frame;
} // namespace vcpt::rhi

namespace vcpt::graph {

// A resource declared in the current frame. Valid until that frame's execute().
struct ImageRef {
    uint32_t index = std::numeric_limits<uint32_t>::max();
};
struct BufferRef {
    uint32_t index = std::numeric_limits<uint32_t>::max();
};

// A history resource in one frame: `current` is written this frame and read next frame as `previous`.
// `previousValid` is false on the first frame and after a resize; `previous` then reads as zeros.
struct HistoryImage {
    ImageRef previous;
    ImageRef current;
    bool previousValid = false;
};
struct HistoryBuffer {
    BufferRef previous;
    BufferRef current;
    bool previousValid = false;
};

inline Access use(ImageRef image, Usage usage) {
    return {.resource = image.index, .usage = usage};
}
inline Access use(BufferRef buffer, Usage usage) {
    return {.resource = buffer.index, .usage = usage};
}

// An image owned outside the graph (the swapchain's), used for one frame.
struct ImportedImage {
    std::string name;
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    VkImageUsageFlags usage = 0;
    ResourceState initial;           // its state when the frame starts
    std::optional<Usage> finalUsage; // the state its owner needs after the frame (Present)
};

class RenderGraph;

// One graph-owned resource's memory, for the video memory check before a frame (decision 0231): its description as
// created, and how many versions it holds.
struct ResourceFootprint {
    std::string name;
    ResourceType type = ResourceType::Image;
    ResourceKind kind = ResourceKind::Transient; // Transient, Persistent, or HistoryCurrent for a history pair
    rhi::ImageDesc image;                        // images
    rhi::BufferDesc buffer;                      // buffers
    uint32_t versions = 1;                       // 2 for a history pair
    bool declared = false;                       // declared already in the frame being built: kept as it is

    // The bytes of all its versions, by the formats' sizes (allocations round up a little).
    uint64_t bytes() const;
};

// What the next frame's declarations do to the graph's memory, against what it holds now.
struct MemoryProjection {
    uint64_t live = 0; // bytes the graph holds now
    // Of those, what the next frame keeps unchanged, persistent resources it doesn't declare, and what the frame being
    // built declared already.
    uint64_t kept = 0;
    uint64_t freeable = 0; // of those, what it replaces or no longer declares: freed by releaseUnmatched()
    uint64_t added = 0;    // bytes the next frame creates
};

// Compares a frame's declarations (a sizing graph's takeSizing()) with the graph's live resources (footprint()).
MemoryProjection projectMemory(std::span<const ResourceFootprint> live, std::span<const ResourceFootprint> next);

enum class GraphMode : uint8_t {
    Execute, // declares, creates, records and executes frames
    // Collects a frame's declarations without creating anything or recording a pass (the video memory check): pass
    // record functions are dropped, image() and buffer() return placeholders, and takeSizing() ends the frame.
    Sizing,
};

// What a pass's record function gets: the command list and the frame's resources.
class PassContext {
public:
    PassContext(const RenderGraph& graph, rhi::CommandList& commands) : m_graph(graph), m_commands(commands) {}

    rhi::CommandList& commands() { return m_commands; }
    const rhi::Image& image(ImageRef ref) const;
    const rhi::Buffer& buffer(BufferRef ref) const;

private:
    const RenderGraph& m_graph;
    rhi::CommandList& m_commands;
};

using RecordFunction = std::move_only_function<Result<>(PassContext&)>;

// The render graph: each frame, declare resources and passes, then execute(). It compiles the frame (validation and
// barriers, see GraphCompiler.h), records every barrier and pass into the frame's command buffer, and carries each
// resource's state into the next frame.
//
// Graph-owned resources live in a pool keyed by name, through the resource manager: transient and history resources
// are kept while frames keep declaring them and freed when a frame doesn't; persistent ones stay until the graph is
// destroyed. A changed description recreates the resource, and a recreated history resource starts invalid.
class RenderGraph {
public:
    RenderGraph(rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines, const rhi::BindlessSet& bindless,
                GraphMode mode = GraphMode::Execute);
    RenderGraph(const RenderGraph&) = delete;
    RenderGraph& operator=(const RenderGraph&) = delete;
    RenderGraph(RenderGraph&&) = delete;
    RenderGraph& operator=(RenderGraph&&) = delete;
    ~RenderGraph();

    ImageRef createImage(const rhi::ImageDesc& desc);
    BufferRef createBuffer(const rhi::BufferDesc& desc);
    ImageRef persistentImage(const rhi::ImageDesc& desc);
    BufferRef persistentBuffer(const rhi::BufferDesc& desc);
    HistoryImage historyImage(const rhi::ImageDesc& desc);
    HistoryBuffer historyBuffer(const rhi::BufferDesc& desc);
    ImageRef importImage(const ImportedImage& image);

    // A buffer or image the resource manager owns and the graph doesn't (scene data, acceleration structures), used
    // by this frame's passes. The graph remembers its state across frames by handle, so its owner never thinks about
    // barriers. A host-visible buffer (Upload or Readback memory) starts with valid contents: host writes made before
    // a submission are visible to it. A GPU-only buffer or an image starts undefined until a pass writes it.
    // Importing a handle again in the same frame returns the same reference.
    BufferRef importBuffer(rhi::BufferHandle handle);
    ImageRef importImage(rhi::ImageHandle handle);

    // Lets the persistent resource of that name go: it's freed like a transient once a frame stops declaring it,
    // for owners that come and go (a scene package's skinned streams, decision 0019). Unknown names are ignored.
    void releasePersistent(std::string_view name);

    // Whether the resource held valid contents when this frame declared it: false for a graph-owned resource that was
    // just created or recreated, which a persistent resource's owner must then write (clear) before reading.
    bool contentsValid(BufferRef buffer) const;

    // Marks a transient as read outside the graph (a readback), so writing it without a reader isn't an error.
    void markOutput(ImageRef image);
    void markOutput(BufferRef buffer);

    void addPass(std::string name, std::vector<Access> accesses, RecordFunction record);

    // Compiles and records the frame's declarations into the frame's command buffer, then clears them for the next
    // frame. On an error nothing is recorded, or recording stops at the failing pass.
    Result<> execute(const rhi::Frame& frame);

    // The frame's render resolution, the denominator of each pass's declared bytes per pixel.
    void setRenderExtent(VkExtent2D extent) { m_renderPixels = uint64_t{extent.width} * extent.height; }

    void setSyncMode(SyncMode mode) { m_syncMode = mode; }
    // Debug: fill every resource that holds nothing this frame with a quiet-NaN pattern before its first access
    // (compileGraph's `poison`). Resources created from then on get TRANSFER_DST usage for it.
    void setPoison(bool poison) { m_poison = poison; }
    bool poison() const { return m_poison; }
    // Debug, precise mode: every dispatch's params are read for device addresses, 8-byte words that fall inside a
    // buffer this frame declares. Barriers come from the declarations alone, so a pointer a pass doesn't declare is
    // safe only where barriers recorded for other reasons order it: after every declared write of that buffer before
    // the pass, and before every declared access after it (buffer barriers are global memory barriers, so any covering
    // one does). Params structs are shared by passes that read different parts of them, so a pointer the pass never
    // follows is reported too if it isn't covered: an audit, each finding logged once as a warning naming the pass, the
    // buffer and the other pass, to check against the pass's shader. Pointers inside tables the params point to aren't
    // followed.
    void setCheckAddresses(bool check) { m_checkAddresses = check; }
    // Its findings so far, each once.
    const std::unordered_set<std::string>& addressFindings() const { return m_reportedAddresses; }

    // The frame's resources. The references stay valid through later declarations, until execute(); pooled
    // resources' references stay valid until the pool frees or recreates them.
    const rhi::Image& image(ImageRef ref) const;
    const rhi::Buffer& buffer(BufferRef ref) const;

    // Pooled resources currently alive (for tests and the debug UI).
    size_t pooledResourceCount() const { return m_pool.size(); }

    // Every pooled resource's footprint: between frames, what the graph holds.
    std::vector<ResourceFootprint> footprint() const;

    // Sizing mode: the frame's declared resources, once each; then the graph starts over, empty. Fails with the
    // frame's declaration errors.
    Result<std::vector<ResourceFootprint>> takeSizing();

    // Before a frame's main declarations (Execute mode): destroys every pooled resource that `next` (a sizing graph's
    // frame) doesn't keep unchanged, except persistent ones it doesn't declare and those this frame declared already,
    // so the device can free them before the frame creates its own. Their destruction still waits for the frames that
    // used them: wait for the device to go idle to free them now. A history pair destroyed here starts over invalid.
    // Returns the bytes destroyed.
    uint64_t releaseUnmatched(std::span<const ResourceFootprint> next);
    // Imported resources whose state the graph is carrying between frames.
    size_t trackedResourceCount() const { return m_trackedBuffers.size() + m_trackedImages.size(); }

private:
    // One physical resource of a pool entry.
    struct Version {
        rhi::ImageDesc imageDesc;   // as requested, for spotting a changed description
        rhi::BufferDesc bufferDesc; // as requested
        rhi::ImageHandle image;
        rhi::BufferHandle buffer;
        ResourceState state;
    };

    struct PoolEntry {
        ResourceKind kind = ResourceKind::Transient; // Transient, Persistent, or HistoryCurrent for a history pair
        bool released = false; // a persistent resource freed, like a transient, once frames stop declaring it
        ResourceType type = ResourceType::Image;
        std::array<Version, 2> versions; // only [0] unless it's a history pair
        uint32_t current = 0;            // history: the version this frame writes
        uint64_t lastFrame = std::numeric_limits<uint64_t>::max();
    };

    struct Declared {
        ResourceDecl decl;
        Version* version = nullptr;       // graph-owned resources
        ResourceState* tracked = nullptr; // tracked imports: where their state lives between frames
        rhi::BufferHandle externalBuffer; // tracked imports
        rhi::ImageHandle externalImage;   // tracked imports
        rhi::Image imported;              // one-frame image imports (the swapchain)
    };

    template <typename HandleType>
    struct Tracked {
        HandleType handle;
        ResourceState state;
        uint64_t lastFrame = 0;
        uint32_t declared = 0; // this frame's declaration, once imported
    };

    static uint64_t trackingKey(uint32_t index, uint32_t generation) { return (uint64_t{generation} << 32U) | index; }

    struct Pass {
        std::string name;
        std::vector<Access> accesses;
        RecordFunction record;
    };

    PoolEntry* acquireEntry(const std::string& name, ResourceKind kind, ResourceType type);
    bool prepareImage(Version& version, const rhi::ImageDesc& desc);
    bool prepareBuffer(Version& version, const rhi::BufferDesc& desc);
    void destroyVersion(Version& version);
    uint32_t declare(ResourceDecl decl, Version* version);
    Result<> compileAndRecord(const rhi::Frame& frame);
    void recordBarriers(rhi::CommandList& commands, const BarrierBatch& batch) const;
    void collectUnused();
    // setCheckAddresses's view of the frame: every declared buffer's addresses, and each resource's accesses by
    // compiled position.
    struct AddressFrame {
        struct Range {
            VkDeviceAddress begin = 0;
            VkDeviceAddress end = 0;
            uint32_t resource = 0;
            std::string_view name;
        };
        const CompiledGraph* compiled = nullptr;
        std::vector<Range> buffers;
        std::vector<std::vector<std::pair<size_t, Usage>>> uses;
    };
    // Its check of the dispatches of the pass at compiled `position`, adding what it finds to `violations`.
    std::function<void(std::span<const std::byte>)> addressCheck(const AddressFrame& frame, size_t position,
                                                                 std::vector<std::string>& violations) const;

    rhi::ResourceManager& m_resources;
    rhi::PipelineLibrary& m_pipelines;
    const rhi::BindlessSet& m_bindless;
    GraphMode m_mode = GraphMode::Execute;
    SyncMode m_syncMode = SyncMode::Conservative;
    bool m_poison = false;
    bool m_checkAddresses = false;
    std::unordered_set<std::string> m_reportedAddresses; // setCheckAddresses's findings already logged
    uint64_t m_renderPixels = 0;
    uint64_t m_frameNumber = 0;
    std::unordered_map<std::string, PoolEntry> m_pool;
    // Node-based, so pointers to the states stay valid while other imports are added.
    std::unordered_map<uint64_t, Tracked<rhi::BufferHandle>> m_trackedBuffers;
    std::unordered_map<uint64_t, Tracked<rhi::ImageHandle>> m_trackedImages;
    std::deque<Declared> m_declared; // a deque, so image() and buffer() references survive later declarations
    std::vector<Pass> m_passes;
    std::vector<std::string> m_declarationErrors;
    // Sizing mode's placeholders for image() and buffer() (their descriptions only).
    rhi::Image m_placeholderImage;
    rhi::Buffer m_placeholderBuffer;
};

} // namespace vcpt::graph
