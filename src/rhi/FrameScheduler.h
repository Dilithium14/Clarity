#pragma once

#include "core/Error.h"
#include "rhi/DeletionQueue.h"
#include "rhi/GpuTimer.h"
#include "rhi/TransientAllocator.h"
#include "rhi/Vulkan.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace vcpt::rhi {

class Device;
class Surface;
class Swapchain;

constexpr uint32_t kFramesInFlight = 2;

// The stage that waits for the swapchain image to be acquired (conservative: every stage). The render graph imports the
// swapchain image with this as its initial stage, which chains the image's first barrier after the acquire.
constexpr VkPipelineStageFlags2 kAcquireWaitStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

// Each frame slot's transient allocator capacity.
constexpr uint64_t kTransientBytes = 4ULL << 20U;

// One frame being recorded. The target fields are null when running headless. The target image arrives in an undefined
// layout; the render graph imports it and moves it to PRESENT_SRC by the end of the frame. The scheduler records no
// barriers.
struct Frame {
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    TransientAllocator* transient = nullptr; // this slot's allocator, already reset
    GpuTimer* timer = nullptr;               // this slot's pass timer, already reset
    uint64_t number = 0;                     // frames begun since startup
    uint32_t slot = 0;                       // number % kFramesInFlight
    uint32_t imageIndex = 0;
    VkImage targetImage = VK_NULL_HANDLE;
    VkImageView targetView = VK_NULL_HANDLE;
    VkExtent2D targetExtent{};
    VkFormat targetFormat = VK_FORMAT_UNDEFINED;
};

// Runs frames in flight. Each slot owns a command pool, a command buffer, an acquire semaphore, a transient allocator
// and a pass timer. One timeline
// semaphore gates slot reuse: frame N signals value N + 1 when its work completes, and before frame N reuses its slot
// the CPU waits for value N + 1 - kFramesInFlight, the completion of the frame that last used it.
//
// With a surface, frames render to a swapchain sized to the window. Headless, frames still record and submit, so tests
// exercise the same submission path.
class FrameScheduler {
public:
    static Result<std::unique_ptr<FrameScheduler>> create(const Device& device, const Surface* surface,
                                                          VkExtent2D windowExtent);

    FrameScheduler(const FrameScheduler&) = delete;
    FrameScheduler& operator=(const FrameScheduler&) = delete;
    FrameScheduler(FrameScheduler&&) = delete;
    FrameScheduler& operator=(FrameScheduler&&) = delete;
    ~FrameScheduler();

    // Waits for this frame's slot, recreates the swapchain if the window changed, acquires an image and starts
    // recording. Returns nullopt when there's nothing to render into this time (minimized or out-of-date window); the
    // caller skips the frame and doesn't call endFrame. Without `present` the frame acquires no image and presents
    // nothing (a subframe of a displayed one: the renderer's samples per pixel), as a headless frame.
    Result<std::optional<Frame>> beginFrame(VkExtent2D windowExtent, bool present = true);

    // Ends recording, submits, and presents.
    Result<> endFrame(const Frame& frame);

    // Runs `deleter` once the GPU has finished every frame submitted so far, plus the one being recorded.
    void deferDestroy(std::move_only_function<void()> deleter);

    // Waits for all submitted frames, then runs every pending deferred destruction.
    Result<> waitIdle();

    const Swapchain* swapchain() const { return m_swapchain.get(); }

    // Exclusive fullscreen on `monitor` (a Win32 HMONITOR), or off with nullptr, from the next frame's rebuild on.
    void setExclusiveFullscreen(void* monitor);
    uint64_t frameNumber() const { return m_frameNumber; }
    // Deferred destructions still waiting for their frame to retire.
    size_t pendingDestructionCount() const { return m_deletionQueue.size(); }

    // The pass timings of the most recent frame whose results are in (kFramesInFlight frames behind), and its number.
    const std::vector<PassTiming>& lastTimings() const { return m_lastTimings; }
    uint64_t lastTimingsFrame() const { return m_lastTimingsFrame; }

private:
    struct Slot {
        VkCommandPool commandPool = VK_NULL_HANDLE;
        VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
        VkSemaphore acquireSemaphore = VK_NULL_HANDLE;
        TransientAllocator transient;
        GpuTimer timer;
        uint64_t timedFrame = 0; // the frame number the timer's scopes belong to
    };

    // Defined where Swapchain is complete, since constructing the unique_ptr member needs its destructor.
    FrameScheduler(VkDevice device, VkQueue queue, VmaAllocator allocator);
    Result<> recreateSwapchain(VkExtent2D windowExtent);

    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    VmaAllocator m_allocator = nullptr;
    VkSemaphore m_timeline = VK_NULL_HANDLE;
    std::array<Slot, kFramesInFlight> m_slots{};
    std::unique_ptr<Swapchain> m_swapchain;
    bool m_swapchainOutOfDate = false;
    uint64_t m_frameNumber = 0;
    DeletionQueue m_deletionQueue;
    std::vector<PassTiming> m_lastTimings;
    uint64_t m_lastTimingsFrame = 0;
};

} // namespace vcpt::rhi
