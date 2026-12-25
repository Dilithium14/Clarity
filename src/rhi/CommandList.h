#pragma once

#include "core/Error.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/TransientAllocator.h"
#include "rhi/Vulkan.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <type_traits>

namespace vcpt::rhi {

class BindlessSet;
class CompactionQueries;
struct AccelerationStructure;
struct BottomLevelBuild;
struct Buffer;
struct Image;
struct TopLevelBuild;

// One whole mip level of an image, read from a buffer as tightly packed rows of texel blocks. The offset must be a
// multiple of the format's block size and of 4.
struct BufferImageRegion {
    uint64_t bufferOffset = 0;
    uint32_t mipLevel = 0;
};

// What passes record through: one frame's command buffer, with the global pipeline layout, the bindless set and the
// frame's transient allocator at hand. Passes never touch the VkCommandBuffer.
class CommandList {
public:
    CommandList(VkCommandBuffer commandBuffer, PipelineLibrary& pipelines, const BindlessSet& bindless,
                TransientAllocator& transient);

    // Copies `params` into the transient allocator, then binds the pipeline, pushes the copy's address and
    // dispatches. The shader reads the struct through its `uniform Params* params` entry-point parameter.
    template <typename Params>
        requires std::is_trivially_copyable_v<Params>
    Result<> dispatch(PipelineHandle pipeline, const Params& params, uint32_t groupsX, uint32_t groupsY = 1,
                      uint32_t groupsZ = 1) {
        checkParams(std::as_bytes(std::span(&params, 1)));
        auto address = m_transient.push(params);
        if (!address) {
            return std::unexpected(address.error());
        }
        dispatchWithAddress(pipeline, *address, groupsX, groupsY, groupsZ);
        return {};
    }

    void dispatchWithAddress(PipelineHandle pipeline, VkDeviceAddress params, uint32_t groupsX, uint32_t groupsY,
                             uint32_t groupsZ);

    // As dispatch(), with the group counts read on the GPU from the VkDispatchIndirectCommand at `offset` bytes into
    // `arguments` (a pass that finds no work writes zero groups, and the dispatch costs next to nothing).
    template <typename Params>
        requires std::is_trivially_copyable_v<Params>
    Result<> dispatchIndirect(PipelineHandle pipeline, const Params& params, const Buffer& arguments, uint64_t offset) {
        checkParams(std::as_bytes(std::span(&params, 1)));
        auto address = m_transient.push(params);
        if (!address) {
            return std::unexpected(address.error());
        }
        dispatchIndirectWithAddress(pipeline, *address, arguments, offset);
        return {};
    }

    void dispatchIndirectWithAddress(PipelineHandle pipeline, VkDeviceAddress params, const Buffer& arguments,
                                     uint64_t offset);

    void copyBuffer(const Buffer& source, const Buffer& destination, uint64_t size);
    // The image's top-left `extent` (the whole image when empty) to the buffer's start, as tightly packed rows.
    void copyImageToBuffer(const Image& source, const Buffer& destination, VkExtent2D extent = {});
    // The image must be in TRANSFER_DST_OPTIMAL.
    void copyBufferToImage(const Buffer& source, const Image& destination, std::span<const BufferImageRegion> regions);
    void fillBuffer(const Buffer& buffer, uint32_t value);
    // The image must be in TRANSFER_DST_OPTIMAL.
    void clearImage(const Image& image, const VkClearColorValue& color);
    // Scales the whole source onto the whole destination, with linear filtering and format conversion.
    void blitImage(const Image& source, const Image& destination);

    // Acceleration structures (AccelerationStructures.h). Scratch addresses must be multiples of
    // DeviceLimits::accelerationStructureScratchAlignment, and scratch must hold BuildSizes::buildScratch (or
    // updateScratch for an update).
    void buildAccelerationStructure(const AccelerationStructure& destination, const BottomLevelBuild& build,
                                    VkDeviceAddress scratch);
    void buildAccelerationStructure(const AccelerationStructure& destination, const TopLevelBuild& build,
                                    VkDeviceAddress scratch);
    // A refit in place, from the same geometry layout the structure was built with (allowUpdate set).
    void updateAccelerationStructure(const AccelerationStructure& structure, const BottomLevelBuild& build,
                                     VkDeviceAddress scratch);
    // Into a structure created with the compacted size the queries reported.
    void copyCompacted(const AccelerationStructure& source, const AccelerationStructure& destination);
    // Resets the first structures.size() queries and writes each structure's compacted size into them.
    void writeCompactedSizes(std::span<const AccelerationStructure* const> structures,
                             const CompactionQueries& queries);

    // Only the render graph calls this: it's the one place barriers are recorded from.
    void pipelineBarrier(std::span<const VkMemoryBarrier2> memory, std::span<const VkImageMemoryBarrier2> images);

    TransientAllocator& transient() { return m_transient; }

    // Debug: called with each dispatch's params before it's recorded. The render graph checks that every device address
    // in them is a buffer the pass declared (RenderGraph::setCheckAddresses).
    void setParamsCheck(std::function<void(std::span<const std::byte>)> check) { m_paramsCheck = std::move(check); }

    // For RHI code that records through a library (the ImGui backend). Passes don't use it.
    VkCommandBuffer handle() const { return m_commandBuffer; }

private:
    void checkParams(std::span<const std::byte> params) const {
        if (m_paramsCheck) {
            m_paramsCheck(params);
        }
    }

    std::function<void(std::span<const std::byte>)> m_paramsCheck;
    VkCommandBuffer m_commandBuffer;
    PipelineLibrary& m_pipelines;
    TransientAllocator& m_transient;
};

} // namespace vcpt::rhi
