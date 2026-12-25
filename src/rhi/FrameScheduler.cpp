#include "rhi/FrameScheduler.h"

#include "core/Assert.h"
#include "core/Log.h"
#include "rhi/DebugUtils.h"
#include "rhi/Device.h"
#include "rhi/Swapchain.h"
#include "rhi/Vma.h"

#include <tracy/Tracy.hpp>

#include <array>
#include <format>
#include <limits>
#include <utility>

namespace vcpt::rhi {

FrameScheduler::FrameScheduler(VkDevice device, VkQueue queue, VmaAllocator allocator)
    : m_device(device)
    , m_queue(queue)
    , m_allocator(allocator) {}

Result<std::unique_ptr<FrameScheduler>> FrameScheduler::create(const Device& device, const Surface* surface,
                                                               VkExtent2D windowExtent) {
    std::unique_ptr<FrameScheduler> scheduler(new FrameScheduler(device.handle(), device.queue(), device.allocator()));
    const VkDevice vkDevice = device.handle();

    const VkSemaphoreTypeCreateInfo timelineType{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = 0,
    };
    const VkSemaphoreCreateInfo timelineInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &timelineType};
    VCPT_VK_TRY(vkCreateSemaphore(vkDevice, &timelineInfo, nullptr, &scheduler->m_timeline));
    setName(vkDevice, scheduler->m_timeline, "frame timeline");

    for (uint32_t index = 0; index < kFramesInFlight; ++index) {
        Slot& slot = scheduler->m_slots[index];
        const VkCommandPoolCreateInfo poolInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = device.queueFamily(),
        };
        VCPT_VK_TRY(vkCreateCommandPool(vkDevice, &poolInfo, nullptr, &slot.commandPool));
        setName(vkDevice, slot.commandPool, std::format("frame slot {} command pool", index));

        const VkCommandBufferAllocateInfo bufferInfo{
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = slot.commandPool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        VCPT_VK_TRY(vkAllocateCommandBuffers(vkDevice, &bufferInfo, &slot.commandBuffer));
        setName(vkDevice, slot.commandBuffer, std::format("frame slot {} command buffer", index));

        const VkSemaphoreCreateInfo semaphoreInfo{.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VCPT_VK_TRY(vkCreateSemaphore(vkDevice, &semaphoreInfo, nullptr, &slot.acquireSemaphore));
        setName(vkDevice, slot.acquireSemaphore, std::format("frame slot {} acquire semaphore", index));

        auto transient =
            TransientAllocator::create(device, kTransientBytes, std::format("frame slot {} transient", index));
        if (!transient) {
            return std::unexpected(transient.error());
        }
        slot.transient = std::move(*transient);

        auto timer = GpuTimer::create(device, std::format("frame slot {} timestamps", index));
        if (!timer) {
            return std::unexpected(timer.error());
        }
        slot.timer = std::move(*timer);
    }

    if (surface != nullptr) {
        auto swapchain = Swapchain::create(device, *surface, windowExtent);
        if (!swapchain) {
            return std::unexpected(swapchain.error());
        }
        scheduler->m_swapchain = std::move(*swapchain);
    }
    return scheduler;
}

FrameScheduler::~FrameScheduler() {
    if (auto idle = waitIdle(); !idle) {
        log::error("{}", idle.error().message);
    }
    m_swapchain.reset();
    for (const Slot& slot : m_slots) {
        if (slot.acquireSemaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(m_device, slot.acquireSemaphore, nullptr);
        }
        if (slot.commandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(m_device, slot.commandPool, nullptr);
        }
    }
    if (m_timeline != VK_NULL_HANDLE) {
        vkDestroySemaphore(m_device, m_timeline, nullptr);
    }
}

Result<std::optional<Frame>> FrameScheduler::beginFrame(VkExtent2D windowExtent, bool present) {
    ZoneScopedN("FrameScheduler::beginFrame");
    const auto slotIndex = static_cast<uint32_t>(m_frameNumber % kFramesInFlight);
    Slot& slot = m_slots[slotIndex];

    if (m_frameNumber >= kFramesInFlight) {
        ZoneScopedN("Wait for frame slot");
        const uint64_t waitValue = m_frameNumber + 1 - kFramesInFlight;
        const VkSemaphoreWaitInfo waitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &m_timeline,
            .pValues = &waitValue,
        };
        VCPT_VK_TRY(vkWaitSemaphores(m_device, &waitInfo, std::numeric_limits<uint64_t>::max()));
    }
    uint64_t completedValue = 0;
    VCPT_VK_TRY(vkGetSemaphoreCounterValue(m_device, m_timeline, &completedValue));
    m_deletionQueue.collect(completedValue);
    // VMA asks the driver for the memory budget again: it otherwise keeps its last reading for 30 allocations or frees,
    // and a steady frame makes none, so Device::videoMemory missed what other programs took since.
    // Source: VMA's documentation, "Staying within budget" (vmaSetCurrentFrameIndex every frame).
    vmaSetCurrentFrameIndex(m_allocator, static_cast<uint32_t>(m_frameNumber));
    // The frame that last used this slot has completed: its transient allocations are free, and its timings are in.
    slot.transient.reset();
    auto timings = slot.timer.collect();
    if (!timings) {
        return std::unexpected(timings.error());
    }
    if (!timings->empty()) {
        m_lastTimings = std::move(*timings);
        m_lastTimingsFrame = slot.timedFrame;
    }

    Frame frame{
        .commandBuffer = slot.commandBuffer,
        .transient = &slot.transient,
        .timer = &slot.timer,
        .number = m_frameNumber,
        .slot = slotIndex,
    };

    if (m_swapchain && (windowExtent.width == 0 || windowExtent.height == 0)) {
        return std::nullopt; // Minimized: nothing to present to.
    }
    if (m_swapchain && present) {
        const VkExtent2D current = m_swapchain->extent();
        if (m_swapchainOutOfDate || current.width != windowExtent.width || current.height != windowExtent.height) {
            if (auto recreated = recreateSwapchain(windowExtent); !recreated) {
                return std::unexpected(recreated.error());
            }
        }
        auto imageIndex = m_swapchain->acquire(slot.acquireSemaphore);
        if (!imageIndex) {
            return std::unexpected(imageIndex.error());
        }
        if (!imageIndex->has_value()) {
            m_swapchainOutOfDate = true;
            return std::nullopt;
        }
        frame.imageIndex = **imageIndex;
        frame.targetImage = m_swapchain->image(frame.imageIndex);
        frame.targetView = m_swapchain->view(frame.imageIndex);
        frame.targetExtent = m_swapchain->extent();
        frame.targetFormat = m_swapchain->format();
    }

    VCPT_VK_TRY(vkResetCommandPool(m_device, slot.commandPool, 0));
    const VkCommandBufferBeginInfo beginInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VCPT_VK_TRY(vkBeginCommandBuffer(frame.commandBuffer, &beginInfo));
    slot.timer.reset(frame.commandBuffer);
    slot.timedFrame = frame.number;
    return frame;
}

Result<> FrameScheduler::endFrame(const Frame& frame) {
    ZoneScopedN("FrameScheduler::endFrame");
    VCPT_ASSERT(frame.number == m_frameNumber);
    const Slot& slot = m_slots[frame.slot];

    VCPT_VK_TRY(vkEndCommandBuffer(frame.commandBuffer));
    if (auto flushed = slot.transient.flush(); !flushed) {
        return flushed;
    }

    // Conservative synchronization (the plan's default until the reference tracer is stable): the acquire wait
    // blocks every stage, and the signals cover every stage.
    const bool presenting = frame.targetImage != VK_NULL_HANDLE;
    const VkSemaphoreSubmitInfo waitInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = slot.acquireSemaphore,
        .stageMask = kAcquireWaitStage,
    };
    const std::array<VkSemaphoreSubmitInfo, 2> signalInfos = {
        VkSemaphoreSubmitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = m_timeline,
            .value = m_frameNumber + 1,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        },
        VkSemaphoreSubmitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = presenting ? m_swapchain->presentSemaphore(frame.imageIndex) : VK_NULL_HANDLE,
            .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        },
    };
    const VkCommandBufferSubmitInfo commandBufferInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        .commandBuffer = frame.commandBuffer,
    };
    const VkSubmitInfo2 submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = presenting ? 1U : 0U,
        .pWaitSemaphoreInfos = presenting ? &waitInfo : nullptr,
        .commandBufferInfoCount = 1,
        .pCommandBufferInfos = &commandBufferInfo,
        .signalSemaphoreInfoCount = presenting ? 2U : 1U,
        .pSignalSemaphoreInfos = signalInfos.data(),
    };
    {
        ZoneScopedN("vkQueueSubmit2");
        VCPT_VK_TRY(vkQueueSubmit2(m_queue, 1, &submitInfo, VK_NULL_HANDLE));
    }
    ++m_frameNumber;

    if (presenting) {
        auto needsRecreate = m_swapchain->present(m_queue, frame.imageIndex);
        if (!needsRecreate) {
            return std::unexpected(needsRecreate.error());
        }
        m_swapchainOutOfDate = m_swapchainOutOfDate || *needsRecreate;
    }
    return {};
}

void FrameScheduler::deferDestroy(std::move_only_function<void()> deleter) {
    // The frame being recorded (number m_frameNumber) signals m_frameNumber + 1 when it completes.
    m_deletionQueue.push(m_frameNumber + 1, std::move(deleter));
}

Result<> FrameScheduler::waitIdle() {
    if (m_frameNumber > 0) {
        const uint64_t lastValue = m_frameNumber;
        const VkSemaphoreWaitInfo waitInfo{
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &m_timeline,
            .pValues = &lastValue,
        };
        VCPT_VK_TRY(vkWaitSemaphores(m_device, &waitInfo, std::numeric_limits<uint64_t>::max()));
    }
    // Presentation isn't tracked by the timeline, so wait for the whole queue as well.
    VCPT_VK_TRY(vkQueueWaitIdle(m_queue));
    m_deletionQueue.flush();
    return {};
}

void FrameScheduler::setExclusiveFullscreen(void* monitor) {
    if (m_swapchain) {
        m_swapchain->setExclusiveMonitor(monitor);
        m_swapchainOutOfDate = true;
    }
}

Result<> FrameScheduler::recreateSwapchain(VkExtent2D windowExtent) {
    ZoneScopedN("Recreate swapchain");
    // Correct first: drain the GPU before replacing swapchain images that in-flight frames may still use.
    if (auto idle = waitIdle(); !idle) {
        return idle;
    }
    if (auto rebuilt = m_swapchain->recreate(windowExtent); !rebuilt) {
        return rebuilt;
    }
    m_swapchainOutOfDate = false;
    log::info("swapchain recreated at {}x{}", m_swapchain->extent().width, m_swapchain->extent().height);
    return {};
}

} // namespace vcpt::rhi
