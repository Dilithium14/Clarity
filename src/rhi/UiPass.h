#pragma once

#include "core/Error.h"
#include "rhi/Vulkan.h"

#include <memory>

namespace vcpt::rhi {

class CommandList;
class Device;
class Instance;
class Swapchain;
struct Image;

// Draws Dear ImGui with the vendored Vulkan backend (decision 0003) and dynamic rendering. This is the engine's one
// graphics pipeline; no lighting ever uses raster. The ImGui context must exist before create() and outlive the pass.
class UiPass {
public:
    static Result<std::unique_ptr<UiPass>> create(const Instance& instance, const Device& device,
                                                  const Swapchain& swapchain);

    UiPass(const UiPass&) = delete;
    UiPass& operator=(const UiPass&) = delete;
    UiPass(UiPass&&) = delete;
    UiPass& operator=(UiPass&&) = delete;
    ~UiPass();

    // Call before ImGui::NewFrame().
    void newFrame();

    // Draws ImGui's current draw data over the target, which must be in COLOR_ATTACHMENT_OPTIMAL: the render graph's
    // ColorAttachment usage. ImGui's own texture uploads use the backend's command buffer and barriers, outside the
    // frame (decision 0003): the one exception to "barriers only through the render graph".
    void record(CommandList& commands, const Image& target) const;

private:
    UiPass(VkDevice device, VkFormat colorFormat) : m_device(device), m_colorFormat(colorFormat) {}

    VkDevice m_device = VK_NULL_HANDLE;
    VkFormat m_colorFormat = VK_FORMAT_UNDEFINED;
    bool m_initialized = false;
};

} // namespace vcpt::rhi
