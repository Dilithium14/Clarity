#include "graph/Usage.h"

#include "core/Assert.h"

#include <array>

namespace vcpt::graph {

namespace {

constexpr VkAccessFlags2 kStorageReadWrite = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
constexpr VkAccessFlags2 kAccelStructReadWrite =
    VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
constexpr VkAccessFlags2 kColorReadWrite =
    VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;

// One row per Usage, in enum order. Buffers are always reached through device addresses, so every compute usage
// needs SHADER_DEVICE_ADDRESS on a buffer.
constexpr std::array<UsageInfo, kUsageCount> kUsages = {{
    {
        .name = "ComputeSampled",
        .stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .access = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
        .layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        .imageUsage = VK_IMAGE_USAGE_SAMPLED_BIT,
        .readsContents = true,
    },
    {
        .name = "ComputeRead",
        .stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .access = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
        .layout = VK_IMAGE_LAYOUT_GENERAL,
        .imageUsage = VK_IMAGE_USAGE_STORAGE_BIT,
        .bufferUsage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .readsContents = true,
        .onBuffers = true,
    },
    {
        .name = "ComputeWrite",
        .stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .writeAccess = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .layout = VK_IMAGE_LAYOUT_GENERAL,
        .imageUsage = VK_IMAGE_USAGE_STORAGE_BIT,
        .bufferUsage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .onBuffers = true,
    },
    {
        .name = "ComputeReadWrite",
        .stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .access = kStorageReadWrite,
        .writeAccess = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .layout = VK_IMAGE_LAYOUT_GENERAL,
        .imageUsage = VK_IMAGE_USAGE_STORAGE_BIT,
        .bufferUsage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .readsContents = true,
        .onBuffers = true,
    },
    {
        .name = "AccelStructBuild",
        .stages = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .access = kAccelStructReadWrite,
        .writeAccess = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .bufferUsage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        .onBuffers = true,
    },
    {
        .name = "AccelStructRead",
        .stages = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        .access = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
        .bufferUsage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        .readsContents = true,
        .onBuffers = true,
    },
    {
        // Build inputs are read with SHADER_READ in the build stage (Vulkan spec, "Acceleration Structure Build
        // Operations": vertex, index, transform and instance data).
        .name = "AccelStructBuildInput",
        .stages = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .access = VK_ACCESS_2_SHADER_READ_BIT,
        .bufferUsage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        .readsContents = true,
        .onBuffers = true,
    },
    {
        .name = "AccelStructScratch",
        .stages = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .access = kAccelStructReadWrite,
        .writeAccess = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .bufferUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .scratch = true,
        .onBuffers = true,
    },
    {
        .name = "AccelStructUpdate",
        .stages = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .access = kAccelStructReadWrite,
        .writeAccess = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
        .bufferUsage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        .readsContents = true,
        .onBuffers = true,
    },
    {
        // Copies and property queries run in the build stage when VK_KHR_ray_tracing_maintenance1's copy stage isn't
        // used (Vulkan spec, vkCmdCopyAccelerationStructureKHR and vkCmdWriteAccelerationStructuresPropertiesKHR).
        .name = "AccelStructBuildRead",
        .stages = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        .access = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR,
        .bufferUsage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        .readsContents = true,
        .onBuffers = true,
    },
    {
        .name = "TransferSrc",
        .stages = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        .access = VK_ACCESS_2_TRANSFER_READ_BIT,
        .layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .bufferUsage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .readsContents = true,
        .onBuffers = true,
    },
    {
        .name = "TransferDst",
        .stages = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
        .access = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .writeAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .bufferUsage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .onBuffers = true,
    },
    {
        .name = "ColorAttachment",
        .stages = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        .access = kColorReadWrite,
        .writeAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
        .readsContents = true,
    },
    {
        .name = "IndirectRead",
        .stages = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, // dispatches read their arguments here too
        .access = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
        .bufferUsage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        .readsContents = true,
        .onBuffers = true,
    },
    {
        .name = "HostRead",
        .stages = VK_PIPELINE_STAGE_2_HOST_BIT,
        .access = VK_ACCESS_2_HOST_READ_BIT,
        .readsContents = true,
        .onBuffers = true,
    },
    {
        .name = "Present",
        .layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        .inPasses = false,
    },
}};

} // namespace

const UsageInfo& usageInfo(Usage usage) {
    const auto index = static_cast<size_t>(usage);
    VCPT_ASSERT(index < kUsages.size());
    return kUsages[index];
}

} // namespace vcpt::graph
