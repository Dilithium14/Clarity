#include "rhi/AccelerationStructures.h"

#include "rhi/CommandList.h"
#include "rhi/DebugUtils.h"
#include "rhi/Device.h"
#include "rhi/FrameScheduler.h"
#include "rhi/ResourceManager.h"

#include <cstring>
#include <utility>

namespace vcpt::rhi {

namespace {

VkBuildAccelerationStructureFlagsKHR toVulkan(const AccelerationStructureBuildFlags& flags) {
    VkBuildAccelerationStructureFlagsKHR result = 0;
    if (flags.preferFastTrace) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    }
    if (flags.preferFastBuild) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    }
    if (flags.allowCompaction) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    }
    if (flags.allowUpdate) {
        result |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    }
    return result;
}

// Everything vkCmdBuildAccelerationStructuresKHR and vkGetAccelerationStructureBuildSizesKHR need for one structure.
// `info.pGeometries` points into `geometries`, so the object must stay where it is once filled.
struct BuildInfo {
    std::vector<VkAccelerationStructureGeometryKHR> geometries;
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    std::vector<uint32_t> primitiveCounts;
    VkAccelerationStructureBuildGeometryInfoKHR info{};

    BuildInfo() = default;
    BuildInfo(const BuildInfo&) = delete;
    BuildInfo& operator=(const BuildInfo&) = delete;
    BuildInfo(BuildInfo&&) = delete;
    BuildInfo& operator=(BuildInfo&&) = delete;
    ~BuildInfo() = default;

    void fill(const BottomLevelBuild& build) {
        for (const TriangleGeometry& geometry : build.geometries) {
            geometries.push_back(VkAccelerationStructureGeometryKHR{
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
                .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
                .geometry = {.triangles =
                                 {
                                     .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                                     .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                                     .vertexData = {.deviceAddress = geometry.positions},
                                     .vertexStride = sizeof(float3),
                                     .maxVertex = geometry.vertexCount > 0 ? geometry.vertexCount - 1 : 0,
                                     .indexType = VK_INDEX_TYPE_UINT32,
                                     .indexData = {.deviceAddress = geometry.indices},
                                 }},
                .flags = geometry.opaque ? VkGeometryFlagsKHR{VK_GEOMETRY_OPAQUE_BIT_KHR} : VkGeometryFlagsKHR{0},
            });
            ranges.push_back(VkAccelerationStructureBuildRangeInfoKHR{.primitiveCount = geometry.triangleCount});
            primitiveCounts.push_back(geometry.triangleCount);
        }
        info = VkAccelerationStructureBuildGeometryInfoKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            .flags = toVulkan(build.flags),
            .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            .geometryCount = static_cast<uint32_t>(geometries.size()),
            .pGeometries = geometries.data(),
        };
    }

    void fill(const TopLevelBuild& build) {
        geometries.push_back(VkAccelerationStructureGeometryKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
            .geometry = {.instances =
                             {
                                 .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
                                 .arrayOfPointers = VK_FALSE,
                                 .data = {.deviceAddress = build.instances},
                             }},
        });
        ranges.push_back(VkAccelerationStructureBuildRangeInfoKHR{.primitiveCount = build.instanceCount});
        primitiveCounts.push_back(build.instanceCount);
        info = VkAccelerationStructureBuildGeometryInfoKHR{
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
            .flags = toVulkan(build.flags),
            .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            .geometryCount = 1,
            .pGeometries = geometries.data(),
        };
    }
};

BuildSizes querySizes(const Device& device, const BuildInfo& build) {
    VkAccelerationStructureBuildSizesInfoKHR sizes{.sType =
                                                       VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(device.handle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &build.info, build.primitiveCounts.data(), &sizes);
    return {.structure = sizes.accelerationStructureSize,
            .buildScratch = sizes.buildScratchSize,
            .updateScratch = sizes.updateScratchSize};
}

void recordBuild(VkCommandBuffer commandBuffer, BuildInfo& build) {
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = build.ranges.data();
    vkCmdBuildAccelerationStructuresKHR(commandBuffer, 1, &build.info, &ranges);
}

} // namespace

BuildSizes buildSizes(const Device& device, const BottomLevelBuild& build) {
    BuildInfo info;
    info.fill(build);
    return querySizes(device, info);
}

BuildSizes buildSizes(const Device& device, const TopLevelBuild& build) {
    BuildInfo info;
    info.fill(build);
    return querySizes(device, info);
}

TlasInstance makeTlasInstance(const float3x4& objectToWorld, uint32_t customIndex, uint8_t mask, VkDeviceAddress blas) {
    TlasInstance instance{};
    static_assert(sizeof(instance.transform) == sizeof(objectToWorld));
    std::memcpy(&instance.transform, &objectToWorld, sizeof(objectToWorld)); // both row-major 3x4
    instance.instanceCustomIndex = customIndex & 0xFFFFFFU;
    instance.mask = mask;
    instance.instanceShaderBindingTableRecordOffset = 0;
    instance.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    instance.accelerationStructureReference = blas;
    return instance;
}

void CommandList::buildAccelerationStructure(const AccelerationStructure& destination, const BottomLevelBuild& build,
                                             VkDeviceAddress scratch) {
    BuildInfo info;
    info.fill(build);
    info.info.dstAccelerationStructure = destination.handle;
    info.info.scratchData.deviceAddress = scratch;
    recordBuild(m_commandBuffer, info);
}

void CommandList::updateAccelerationStructure(const AccelerationStructure& structure, const BottomLevelBuild& build,
                                              VkDeviceAddress scratch) {
    BuildInfo info;
    info.fill(build);
    info.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    info.info.srcAccelerationStructure = structure.handle;
    info.info.dstAccelerationStructure = structure.handle;
    info.info.scratchData.deviceAddress = scratch;
    recordBuild(m_commandBuffer, info);
}

void CommandList::buildAccelerationStructure(const AccelerationStructure& destination, const TopLevelBuild& build,
                                             VkDeviceAddress scratch) {
    BuildInfo info;
    info.fill(build);
    info.info.dstAccelerationStructure = destination.handle;
    info.info.scratchData.deviceAddress = scratch;
    recordBuild(m_commandBuffer, info);
}

void CommandList::copyCompacted(const AccelerationStructure& source, const AccelerationStructure& destination) {
    const VkCopyAccelerationStructureInfoKHR copy{
        .sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR,
        .src = source.handle,
        .dst = destination.handle,
        .mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR,
    };
    vkCmdCopyAccelerationStructureKHR(m_commandBuffer, &copy);
}

void CommandList::writeCompactedSizes(std::span<const AccelerationStructure* const> structures,
                                      const CompactionQueries& queries) {
    std::vector<VkAccelerationStructureKHR> handles;
    handles.reserve(structures.size());
    for (const AccelerationStructure* structure : structures) {
        handles.push_back(structure->handle);
    }
    const auto count = static_cast<uint32_t>(handles.size());
    vkCmdResetQueryPool(m_commandBuffer, queries.pool(), 0, count);
    vkCmdWriteAccelerationStructuresPropertiesKHR(m_commandBuffer, count, handles.data(),
                                                  VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                                  queries.pool(), 0);
}

Result<CompactionQueries> CompactionQueries::create(const Device& device, FrameScheduler& frames, uint32_t capacity,
                                                    const std::string& name) {
    if (capacity == 0) {
        return makeError("compaction queries '{}' need a capacity", name);
    }
    CompactionQueries queries;
    queries.m_device = device.handle();
    queries.m_frames = &frames;
    queries.m_capacity = capacity;
    const VkQueryPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
        .queryCount = capacity,
    };
    VCPT_VK_TRY(vkCreateQueryPool(queries.m_device, &poolInfo, nullptr, &queries.m_pool));
    setName(queries.m_device, queries.m_pool, name);
    return queries;
}

CompactionQueries::CompactionQueries(CompactionQueries&& other) noexcept
    : m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
    , m_frames(std::exchange(other.m_frames, nullptr))
    , m_pool(std::exchange(other.m_pool, VK_NULL_HANDLE))
    , m_capacity(std::exchange(other.m_capacity, 0)) {}

CompactionQueries& CompactionQueries::operator=(CompactionQueries&& other) noexcept {
    if (this != &other) {
        destroy();
        m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
        m_frames = std::exchange(other.m_frames, nullptr);
        m_pool = std::exchange(other.m_pool, VK_NULL_HANDLE);
        m_capacity = std::exchange(other.m_capacity, 0);
    }
    return *this;
}

CompactionQueries::~CompactionQueries() {
    destroy();
}

void CompactionQueries::destroy() {
    if (m_pool == VK_NULL_HANDLE) {
        return;
    }
    m_frames->deferDestroy([device = m_device, pool = m_pool] { vkDestroyQueryPool(device, pool, nullptr); });
    m_pool = VK_NULL_HANDLE;
}

Result<std::vector<uint64_t>> CompactionQueries::read(uint32_t count) const {
    if (count > m_capacity) {
        return makeError("reading {} compacted sizes from a pool of {}", count, m_capacity);
    }
    std::vector<uint64_t> sizes(count);
    if (count == 0) {
        return sizes;
    }
    VCPT_VK_TRY(vkGetQueryPoolResults(m_device, m_pool, 0, count, sizes.size() * sizeof(uint64_t), sizes.data(),
                                      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return sizes;
}

Result<std::optional<std::vector<uint64_t>>> CompactionQueries::tryRead(uint32_t count) const {
    if (count > m_capacity) {
        return makeError("reading {} compacted sizes from a pool of {}", count, m_capacity);
    }
    std::vector<uint64_t> sizes(count);
    if (count == 0) {
        return std::optional(std::move(sizes));
    }
    const VkResult result = vkGetQueryPoolResults(m_device, m_pool, 0, count, sizes.size() * sizeof(uint64_t),
                                                  sizes.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result == VK_NOT_READY) {
        return std::optional<std::vector<uint64_t>>{};
    }
    if (result != VK_SUCCESS) {
        return vulkanError(result, "vkGetQueryPoolResults");
    }
    return std::optional(std::move(sizes));
}

} // namespace vcpt::rhi
