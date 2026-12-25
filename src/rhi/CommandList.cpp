#include "rhi/CommandList.h"

#include "core/Assert.h"
#include "rhi/BindlessSet.h"
#include "rhi/Formats.h"
#include "rhi/ResourceManager.h"

#include <vector>

namespace vcpt::rhi {

namespace {

VkImageSubresourceLayers firstMip() {
    return {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .mipLevel = 0, .baseArrayLayer = 0, .layerCount = 1};
}

VkOffset3D farCorner(VkExtent2D extent) {
    return {.x = static_cast<int32_t>(extent.width), .y = static_cast<int32_t>(extent.height), .z = 1};
}

} // namespace

CommandList::CommandList(VkCommandBuffer commandBuffer, PipelineLibrary& pipelines, const BindlessSet& bindless,
                         TransientAllocator& transient)
    : m_commandBuffer(commandBuffer)
    , m_pipelines(pipelines)
    , m_transient(transient) {
    // Every compute pipeline shares one layout, so the set stays bound across pipeline changes.
    const VkDescriptorSet set = bindless.set();
    vkCmdBindDescriptorSets(m_commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.layout(), kBindlessSet, 1, &set,
                            0, nullptr);
}

void CommandList::dispatchWithAddress(PipelineHandle pipeline, VkDeviceAddress params, uint32_t groupsX,
                                      uint32_t groupsY, uint32_t groupsZ) {
    // The minimum of maxComputeWorkGroupCount that every device meets. NVIDIA reports far more, so a larger count
    // runs on the dev machine and is undefined elsewhere; a long one-dimensional dispatch goes in rows instead
    // (shared/Dispatch.h).
    constexpr uint32_t kGuaranteedGroups = 65535;
    VCPT_ASSERT(groupsX <= kGuaranteedGroups && groupsY <= kGuaranteedGroups && groupsZ <= kGuaranteedGroups);
    vkCmdBindPipeline(m_commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.usePipeline(pipeline).pipeline);
    vkCmdPushConstants(m_commandBuffer, m_pipelines.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       PipelineLibrary::kPushConstantBytes, &params);
    vkCmdDispatch(m_commandBuffer, groupsX, groupsY, groupsZ);
}

void CommandList::dispatchIndirectWithAddress(PipelineHandle pipeline, VkDeviceAddress params, const Buffer& arguments,
                                              uint64_t offset) {
    vkCmdBindPipeline(m_commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.usePipeline(pipeline).pipeline);
    vkCmdPushConstants(m_commandBuffer, m_pipelines.layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       PipelineLibrary::kPushConstantBytes, &params);
    vkCmdDispatchIndirect(m_commandBuffer, arguments.buffer, offset);
}

void CommandList::copyBuffer(const Buffer& source, const Buffer& destination, uint64_t size) {
    const VkBufferCopy region{.srcOffset = 0, .dstOffset = 0, .size = size};
    vkCmdCopyBuffer(m_commandBuffer, source.buffer, destination.buffer, 1, &region);
}

void CommandList::copyImageToBuffer(const Image& source, const Buffer& destination, VkExtent2D extent) {
    const VkExtent2D copied = extent.width == 0 ? source.desc.extent : extent;
    VCPT_ASSERT(copied.width <= source.desc.extent.width && copied.height <= source.desc.extent.height);
    const VkBufferImageCopy region{
        .bufferOffset = 0,
        .imageSubresource = firstMip(),
        .imageExtent = {.width = copied.width, .height = copied.height, .depth = 1},
    };
    vkCmdCopyImageToBuffer(m_commandBuffer, source.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, destination.buffer, 1,
                           &region);
}

void CommandList::copyBufferToImage(const Buffer& source, const Image& destination,
                                    std::span<const BufferImageRegion> regions) {
    std::vector<VkBufferImageCopy> copies;
    copies.reserve(regions.size());
    for (const BufferImageRegion& region : regions) {
        const VkExtent2D extent = mipExtent(destination.desc.extent, region.mipLevel);
        copies.push_back(VkBufferImageCopy{
            .bufferOffset = region.bufferOffset,
            .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                 .mipLevel = region.mipLevel,
                                 .baseArrayLayer = 0,
                                 .layerCount = 1},
            .imageExtent = {.width = extent.width, .height = extent.height, .depth = 1},
        });
    }
    vkCmdCopyBufferToImage(m_commandBuffer, source.buffer, destination.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           static_cast<uint32_t>(copies.size()), copies.data());
}

void CommandList::fillBuffer(const Buffer& buffer, uint32_t value) {
    vkCmdFillBuffer(m_commandBuffer, buffer.buffer, 0, VK_WHOLE_SIZE, value);
}

void CommandList::clearImage(const Image& image, const VkClearColorValue& color) {
    const VkImageSubresourceRange range{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .levelCount = VK_REMAINING_MIP_LEVELS,
        .layerCount = VK_REMAINING_ARRAY_LAYERS,
    };
    vkCmdClearColorImage(m_commandBuffer, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1, &range);
}

void CommandList::blitImage(const Image& source, const Image& destination) {
    const VkImageBlit2 region{
        .sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2,
        .srcSubresource = firstMip(),
        .srcOffsets = {VkOffset3D{}, farCorner(source.desc.extent)},
        .dstSubresource = firstMip(),
        .dstOffsets = {VkOffset3D{}, farCorner(destination.desc.extent)},
    };
    const VkBlitImageInfo2 blit{
        .sType = VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2,
        .srcImage = source.image,
        .srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .dstImage = destination.image,
        .dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .regionCount = 1,
        .pRegions = &region,
        .filter = VK_FILTER_LINEAR,
    };
    vkCmdBlitImage2(m_commandBuffer, &blit);
}

void CommandList::pipelineBarrier(std::span<const VkMemoryBarrier2> memory,
                                  std::span<const VkImageMemoryBarrier2> images) {
    if (memory.empty() && images.empty()) {
        return;
    }
    const VkDependencyInfo dependency{
        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
        .memoryBarrierCount = static_cast<uint32_t>(memory.size()),
        .pMemoryBarriers = memory.data(),
        .imageMemoryBarrierCount = static_cast<uint32_t>(images.size()),
        .pImageMemoryBarriers = images.data(),
    };
    vkCmdPipelineBarrier2(m_commandBuffer, &dependency);
}

} // namespace vcpt::rhi
