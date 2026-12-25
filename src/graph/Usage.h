#pragma once

// How a pass uses a resource. Each usage maps to its pipeline stages, access mask and image layout in one table
// (Usage.cpp), the plan's single place for that mapping: a new usage is one new row there and nothing else.

#include "rhi/Vulkan.h"

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace vcpt::graph {

enum class Usage : uint8_t {
    ComputeSampled,        // sampled image read in a compute shader
    ComputeRead,           // storage image or buffer read in a compute shader
    ComputeWrite,          // storage image or buffer write in a compute shader
    ComputeReadWrite,      // both, in the same pass
    AccelStructBuild,      // acceleration structure built from scratch, or the destination of a copy
    AccelStructRead,       // acceleration structure traced by ray queries in a compute shader
    AccelStructBuildInput, // vertex, index or instance data read by an acceleration structure build
    AccelStructScratch,    // a build's scratch memory: written and read inside the build, meaningless after it
    AccelStructUpdate,     // acceleration structure refit in place: reads the old structure, writes the new
    AccelStructBuildRead,  // acceleration structure read by a build-stage command: a BLAS a TLAS build references,
                           // a compaction copy's source, a compacted-size query
    TransferSrc,           // copy or blit source
    TransferDst,           // copy, blit or clear destination
    ColorAttachment,       // rendered to with dynamic rendering (the UI only)
    IndirectRead,          // dispatch arguments read by an indirect dispatch (VkDispatchIndirectCommand)
    HostRead,              // read back by the CPU after the frame's work completes
    Present,               // handed to the presentation engine; only an imported image's final usage
};

constexpr size_t kUsageCount = static_cast<size_t>(Usage::Present) + 1;

struct UsageInfo {
    std::string_view name;
    VkPipelineStageFlags2 stages = VK_PIPELINE_STAGE_2_NONE;
    VkAccessFlags2 access = VK_ACCESS_2_NONE;      // every access, reads and writes
    VkAccessFlags2 writeAccess = VK_ACCESS_2_NONE; // the write part of `access`; nonzero means the usage writes
    // The layout an image must be in. UNDEFINED means the usage isn't valid on images.
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageUsageFlags imageUsage = 0;   // creation flags an image needs for this usage
    VkBufferUsageFlags bufferUsage = 0; // creation flags a buffer needs for this usage
    // Whether the usage consumes the resource's previous contents, so they must have been written. Not the same as
    // having read bits in `access`: a full acceleration structure build reads its scratch memory but not the old
    // structure.
    bool readsContents = false;
    // Scratch memory: the write leaves nothing for later passes to read, so it isn't an unread write, and the
    // contents count as undefined afterwards.
    bool scratch = false;
    bool onBuffers = false;
    bool inPasses = true; // false for usages that only describe the end of a frame (Present)

    constexpr bool onImages() const { return layout != VK_IMAGE_LAYOUT_UNDEFINED; }
    constexpr bool reads() const { return readsContents; }
    constexpr bool writes() const { return writeAccess != 0; }
};

const UsageInfo& usageInfo(Usage usage);

constexpr uint32_t usageBit(Usage usage) {
    return 1U << static_cast<uint32_t>(usage);
}

} // namespace vcpt::graph
