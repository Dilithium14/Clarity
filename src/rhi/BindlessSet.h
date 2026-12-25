#pragma once

#include "core/Error.h"
#include "rhi/Vulkan.h"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace vcpt::rhi {

class Device;
class FrameScheduler;

// The renderer's one descriptor set (set 0, decision 0006). Every binding is a large array with update-after-bind,
// partially-bound and update-unused-while-pending, so slots are written while earlier frames are still in flight.
// Shaders index the arrays with the uint slots that images carry.
//
// Slot 0 of each array is reserved: never handed out, so a zero index means "none". Samplers fill their slots at
// creation, slot 0 being point-clamp; the image arrays' slot 0 gets a default image once the graph can initialize one.
constexpr uint32_t kBindlessSet = 0;
constexpr uint32_t kSampledImageBinding = 0;
constexpr uint32_t kStorageImageBinding = 1;
constexpr uint32_t kSamplerBinding = 2;
constexpr uint32_t kMaxSampledImages = 16384;
constexpr uint32_t kMaxStorageImages = 4096;
constexpr uint32_t kMaxSamplers = 64;

// The samplers every shader can use, by slot.
enum class SamplerSlot : uint8_t {
    PointClamp = 0,
    LinearClamp = 1,
    LinearRepeat = 2,
    AnisotropicRepeat = 3, // trilinear with up to 16x anisotropy, for SampleGrad at primary hits (decision 0062)
};
constexpr uint32_t kStandardSamplerCount = 4;
constexpr float kMaxAnisotropy = 16.0F;

class BindlessSet {
public:
    static Result<std::unique_ptr<BindlessSet>> create(const Device& device, FrameScheduler& frames);

    BindlessSet(const BindlessSet&) = delete;
    BindlessSet& operator=(const BindlessSet&) = delete;
    BindlessSet(BindlessSet&&) = delete;
    BindlessSet& operator=(BindlessSet&&) = delete;
    // Waits for the GPU first: frames in flight may still use the set.
    ~BindlessSet();

    VkDescriptorSetLayout layout() const { return m_layout; }
    VkDescriptorSet set() const { return m_set; }

    // Writes the view into a free slot and returns the slot. The sampled view must be in SHADER_READ_ONLY_OPTIMAL
    // and the storage view in GENERAL whenever a shader reads them, which is what the render graph's usages give.
    Result<uint32_t> addSampledImage(VkImageView view);
    Result<uint32_t> addStorageImage(VkImageView view);

    // Returns slots for reuse. Call only once no frame in flight can use them (from the deletion queue).
    void releaseSampledImage(uint32_t slot);
    void releaseStorageImage(uint32_t slot);

    uint32_t sampledImageCount() const { return m_sampledSlots.used(); }
    uint32_t storageImageCount() const { return m_storageSlots.used(); }

private:
    // Hands out slots 1 to capacity - 1, reusing released slots first.
    class SlotAllocator {
    public:
        explicit SlotAllocator(uint32_t capacity) : m_capacity(capacity) {}
        bool allocate(uint32_t& slot);
        void release(uint32_t slot);
        uint32_t used() const { return m_next - 1 - static_cast<uint32_t>(m_free.size()); }

    private:
        uint32_t m_capacity;
        uint32_t m_next = 1;
        std::vector<uint32_t> m_free;
    };

    BindlessSet(VkDevice device, FrameScheduler& frames) : m_device(device), m_frames(frames) {}
    void writeImage(uint32_t binding, VkDescriptorType type, uint32_t slot, VkImageView view, VkImageLayout layout);

    VkDevice m_device = VK_NULL_HANDLE;
    FrameScheduler& m_frames;
    VkDescriptorSetLayout m_layout = VK_NULL_HANDLE;
    VkDescriptorPool m_pool = VK_NULL_HANDLE;
    VkDescriptorSet m_set = VK_NULL_HANDLE;
    std::array<VkSampler, kStandardSamplerCount> m_samplers{};
    SlotAllocator m_sampledSlots{kMaxSampledImages};
    SlotAllocator m_storageSlots{kMaxStorageImages};
};

} // namespace vcpt::rhi
