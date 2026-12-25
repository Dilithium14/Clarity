#include "rhi/GpuTimer.h"

#include "core/Assert.h"
#include "rhi/DebugUtils.h"
#include "rhi/Device.h"

#include <array>
#include <utility>
#include <vector>

namespace vcpt::rhi {

Result<GpuTimer> GpuTimer::create(const Device& device, const std::string& name) {
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(device.physicalDevice(), &properties);
    if (properties.limits.timestampPeriod <= 0.0F) {
        return makeError("the GPU doesn't support timestamp queries");
    }

    // Timestamps carry the queue family's timestampValidBits (64 on NVIDIA, fewer on some other GPUs): they're masked
    // to those bits and differenced modulo 2^bits, so a counter that wraps between a pass's two stamps still reads.
    uint32_t familyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device.physicalDevice(), &familyCount, nullptr);
    std::vector<VkQueueFamilyProperties> families(familyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(device.physicalDevice(), &familyCount, families.data());
    const uint32_t validBits =
        device.queueFamily() < familyCount ? families[device.queueFamily()].timestampValidBits : 0;
    if (validBits == 0) {
        return makeError("the GPU's queue doesn't support timestamp queries");
    }

    GpuTimer timer;
    timer.m_device = device.handle();
    timer.m_nanosecondsPerTick = properties.limits.timestampPeriod;
    timer.m_validMask = validBits >= 64 ? ~uint64_t{0} : (uint64_t{1} << validBits) - 1;
    const VkQueryPoolCreateInfo poolInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = 2 * kMaxScopes,
    };
    VCPT_VK_TRY(vkCreateQueryPool(timer.m_device, &poolInfo, nullptr, &timer.m_pool));
    setName(timer.m_device, timer.m_pool, name);
    return timer;
}

GpuTimer::GpuTimer(GpuTimer&& other) noexcept
    : m_device(std::exchange(other.m_device, VK_NULL_HANDLE))
    , m_pool(std::exchange(other.m_pool, VK_NULL_HANDLE))
    , m_nanosecondsPerTick(std::exchange(other.m_nanosecondsPerTick, 0.0))
    , m_validMask(other.m_validMask)
    , m_scopes(std::move(other.m_scopes)) {}

GpuTimer& GpuTimer::operator=(GpuTimer&& other) noexcept {
    if (this != &other) {
        destroy();
        m_device = std::exchange(other.m_device, VK_NULL_HANDLE);
        m_pool = std::exchange(other.m_pool, VK_NULL_HANDLE);
        m_nanosecondsPerTick = std::exchange(other.m_nanosecondsPerTick, 0.0);
        m_validMask = other.m_validMask;
        m_scopes = std::move(other.m_scopes);
    }
    return *this;
}

GpuTimer::~GpuTimer() {
    destroy();
}

void GpuTimer::destroy() {
    if (m_pool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(m_device, m_pool, nullptr);
        m_pool = VK_NULL_HANDLE;
    }
}

Result<std::vector<PassTiming>> GpuTimer::collect() {
    std::vector<PassTiming> timings;
    if (m_pool == VK_NULL_HANDLE || m_scopes.empty()) {
        return timings;
    }
    // Each query's value followed by its availability, so an unwritten query is skipped rather than read as zero.
    std::vector<std::array<uint64_t, 2>> results(2 * m_scopes.size());
    const VkResult result = vkGetQueryPoolResults(
        m_device, m_pool, 0, static_cast<uint32_t>(results.size()), results.size() * sizeof(results[0]), results.data(),
        sizeof(results[0]), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS && result != VK_NOT_READY) {
        return vulkanError(result, "vkGetQueryPoolResults");
    }
    timings.reserve(m_scopes.size());
    for (size_t index = 0; index < m_scopes.size(); ++index) {
        const Scope& scope = m_scopes[index];
        const std::array<uint64_t, 2>& start = results[2 * index];
        const std::array<uint64_t, 2>& stop = results[2 * index + 1];
        if (!scope.ended || start[1] == 0 || stop[1] == 0) {
            continue;
        }
        const uint64_t ticks = ((stop[0] & m_validMask) - (start[0] & m_validMask)) & m_validMask;
        timings.push_back(PassTiming{
            .name = scope.name,
            .milliseconds = static_cast<double>(ticks) * m_nanosecondsPerTick * 1e-6,
            .declaredBytes = scope.declaredBytes,
            .pixels = scope.pixels,
        });
    }
    m_scopes.clear();
    return timings;
}

void GpuTimer::reset(VkCommandBuffer commandBuffer) {
    m_scopes.clear();
    if (m_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(commandBuffer, m_pool, 0, 2 * kMaxScopes);
    }
}

std::optional<uint32_t> GpuTimer::begin(VkCommandBuffer commandBuffer, std::string name, uint64_t declaredBytes,
                                        uint64_t pixels) {
    if (m_pool == VK_NULL_HANDLE || m_scopes.size() >= kMaxScopes) {
        return std::nullopt;
    }
    const auto scope = static_cast<uint32_t>(m_scopes.size());
    m_scopes.push_back(Scope{.name = std::move(name), .declaredBytes = declaredBytes, .pixels = pixels});
    // ALL_COMMANDS: the timestamp is written once all earlier work, including this pass's barriers, has finished.
    vkCmdWriteTimestamp2(commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_pool, 2 * scope);
    return scope;
}

void GpuTimer::end(VkCommandBuffer commandBuffer, uint32_t scope) {
    VCPT_ASSERT(scope < m_scopes.size() && !m_scopes[scope].ended);
    vkCmdWriteTimestamp2(commandBuffer, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, m_pool, 2 * scope + 1);
    m_scopes[scope].ended = true;
}

} // namespace vcpt::rhi
