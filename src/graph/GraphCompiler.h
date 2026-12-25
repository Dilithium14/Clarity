#pragma once

// The render graph's compiler: from one frame's declared resources and passes to the barriers that make it correct.
// It's a pure function of its input, with no GPU access, so every hazard rule is unit-tested on its own. Execution
// turns the result into vkCmdPipelineBarrier2 calls through the RHI.
//
// Rules (the design notes, "Barrier derivation"):
// - Passes run in declaration order.
// - Each resource tracks its layout, its last write, the reads since that write, and which read usages the write
//   is already visible to.
// - A layout change or a discard gets an image barrier from the last write and every read since.
// - A write waits for the reads since the last write (WAR) and for the last write itself (WAW).
// - A read waits for the last write unless that write is already visible to the same usage.
// - Buffers share one global memory barrier per pass; images get image barriers covering every mip and layer.
// Reference: Khronos, "Synchronization Examples" (github.com/KhronosGroup/Vulkan-Docs/wiki/Synchronization-Examples),
// and Themaister, "Render graphs and Vulkan — a deep dive" (themaister.net, 2017).

#include "core/Error.h"
#include "graph/Usage.h"
#include "rhi/Vulkan.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace vcpt::graph {

enum class ResourceType : uint8_t { Image, Buffer };

enum class ResourceKind : uint8_t {
    Transient,       // lives for one frame; contents are never carried over
    Persistent,      // lives across frames, and so do its contents
    HistoryCurrent,  // this frame's version of a history resource: written here, read next frame
    HistoryPrevious, // last frame's version: read-only here
    Imported,        // owned outside the graph (swapchain image, TLAS)
};

// Where a resource stands at the start or end of a frame.
struct ResourceState {
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags2 stages = VK_PIPELINE_STAGE_2_NONE; // the last write and every read since: what to wait for
    VkAccessFlags2 writeAccess = VK_ACCESS_2_NONE;           // the last write's access, still to be made available
    bool contentsValid = false;                              // false: reading is an error, writing may discard
};

struct ResourceDecl {
    std::string name;
    ResourceType type = ResourceType::Image;
    ResourceKind kind = ResourceKind::Transient;
    VkImageUsageFlags imageUsage = 0;   // the image's creation flags, checked against each usage
    VkBufferUsageFlags bufferUsage = 0; // the buffer's creation flags, checked against each usage
    ResourceState initial;              // carried from the previous frame, or given by the importer
    // Imported only: the usage the owner needs once the frame's passes are done (Present for the swapchain).
    std::optional<Usage> finalUsage;
    // Read outside the graph (a readback or screenshot), so a transient written and never read isn't an error.
    bool output = false;
    // The whole resource's size in bytes, every mip included: what one full read or write moves. For the memory
    // traffic estimate only.
    uint64_t bytes = 0;
};

struct Access {
    uint32_t resource = 0; // index into GraphDecl::resources
    Usage usage = Usage::ComputeRead;
};

struct PassDecl {
    std::string name;
    std::vector<Access> accesses;
};

struct GraphDecl {
    std::vector<ResourceDecl> resources;
    std::vector<PassDecl> passes;
};

enum class SyncMode : uint8_t {
    Precise,      // the barriers each usage needs
    Conservative, // a full ALL_COMMANDS memory barrier before every pass, for chasing missing dependencies
};

// A memory barrier covering every buffer used by a pass. (Not called MemoryBarrier: Windows defines that as a macro.)
struct GlobalBarrier {
    VkPipelineStageFlags2 srcStages = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 srcAccess = VK_ACCESS_2_NONE;
    VkPipelineStageFlags2 dstStages = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 dstAccess = VK_ACCESS_2_NONE;

    friend bool operator==(const GlobalBarrier&, const GlobalBarrier&) = default;
};

// An image barrier over the whole image: every mip level and array layer.
struct ImageBarrier {
    uint32_t resource = 0;
    VkPipelineStageFlags2 srcStages = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 srcAccess = VK_ACCESS_2_NONE;
    VkPipelineStageFlags2 dstStages = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 dstAccess = VK_ACCESS_2_NONE;
    VkImageLayout oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageLayout newLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    friend bool operator==(const ImageBarrier&, const ImageBarrier&) = default;
};

// Every barrier needed before one pass, recorded as a single vkCmdPipelineBarrier2.
struct BarrierBatch {
    std::optional<GlobalBarrier> global;
    std::vector<ImageBarrier> images;

    bool empty() const { return !global.has_value() && images.empty(); }
};

struct CompiledPass {
    enum class Kind : uint8_t {
        Declared,     // `index` is a GraphDecl::passes index
        ClearHistory, // inserted by the graph: clear the resource `index` to zero (a history resource's previous
                      // version, before it holds a frame)
        Poison,       // inserted with `poison`: fill the resource `index` with a quiet-NaN pattern (kPoisonWord)
    };
    Kind kind = Kind::Declared;
    uint32_t index = 0;
    BarrierBatch barriers;
};

struct CompiledGraph {
    std::vector<CompiledPass> passes;
    BarrierBatch finalBarriers;             // after the last pass: imported resources to their final usage
    std::vector<ResourceState> finalStates; // per resource, the state to carry into the next frame
};

// Validates the graph and derives its barriers. Every problem found is reported, one per line: a read of contents
// nothing wrote, a transient written and never read, two layouts for one resource in one pass, a usage the resource
// wasn't created for or whose type doesn't allow it, a write to a history resource's previous version, and a history
// resource's current version left unwritten.
//
// With `poison` (a debug switch, decision 0229), every resource whose contents this frame doesn't carry (transients,
// history resources' current versions, persistent resources just created) and that has TRANSFER_DST usage is filled
// with kPoisonWord before its first access. A pass that reads where nothing wrote then reads NaN on every GPU, where an
// unwritten pixel otherwise holds last frame's data or whatever the memory held (often zeros on the dev machine), and
// the NaN checks report it. The fill counts as no write for validation, so a read of unwritten contents is still an
// error.
Result<CompiledGraph> compileGraph(const GraphDecl& graph, SyncMode mode, bool poison = false);

// A float32 quiet NaN's bits, and as an integer a value no counter or index reaches.
inline constexpr uint32_t kPoisonWord = 0x7FC00000U;

// The bytes a pass declares it moves: each access counts the resource's bytes once if it reads the contents and once
// if it writes (so read-write counts twice). Host reads aren't GPU traffic and count nothing. An estimate, per the
// plan: gathers re-read data and L2 hits never reach DRAM, so compare it with Nsight's measured traffic now and then.
uint64_t declaredPassBytes(const GraphDecl& graph, const PassDecl& pass);

} // namespace vcpt::graph
