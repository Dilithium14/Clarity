#include "rhi/UiPass.h"

#include "core/Log.h"
#include "rhi/CommandList.h"
#include "rhi/DebugUtils.h"
#include "rhi/Device.h"
#include "rhi/DeviceRequirements.h"
#include "rhi/FrameScheduler.h"
#include "rhi/Instance.h"
#include "rhi/ResourceManager.h"
#include "rhi/Swapchain.h"

#include <imgui.h>
#include <imgui_impl_vulkan.h>
#include <tracy/Tracy.hpp>

#include <algorithm>

namespace vcpt::rhi {

namespace {

// Image descriptors for ImGui's own textures (the font atlas) and any debug images drawn in the UI.
constexpr uint32_t kUiDescriptorPoolSize = 64;

void onImGuiVulkanResult(VkResult result) {
    if (result != VK_SUCCESS) {
        log::error("ImGui Vulkan backend: {}", toString(result));
    }
}

} // namespace

Result<std::unique_ptr<UiPass>> UiPass::create(const Instance& instance, const Device& device,
                                               const Swapchain& swapchain) {
    std::unique_ptr<UiPass> pass(new UiPass(device.handle(), swapchain.format()));

    ImGui_ImplVulkan_InitInfo info{};
    info.ApiVersion = kMinimumVulkanVersion;
    info.Instance = instance.handle();
    info.PhysicalDevice = device.physicalDevice();
    info.Device = device.handle();
    info.QueueFamily = device.queueFamily();
    info.Queue = device.queue();
    info.DescriptorPoolSize = kUiDescriptorPoolSize;
    info.MinImageCount = swapchain.minImageCount();
    // ImGui rotates its vertex buffers through ImageCount sets, so it needs at least as many as frames in flight.
    info.ImageCount = std::max(swapchain.imageCount(), kFramesInFlight);
    info.UseDynamicRendering = true;
    info.PipelineInfoMain.PipelineRenderingCreateInfo = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
        .colorAttachmentCount = 1,
        .pColorAttachmentFormats = &pass->m_colorFormat,
    };
    info.CheckVkResultFn = onImGuiVulkanResult;

    if (!ImGui_ImplVulkan_Init(&info)) {
        return makeError("the ImGui Vulkan backend failed to initialize");
    }
    pass->m_initialized = true;
    return pass;
}

UiPass::~UiPass() {
    if (!m_initialized) {
        return;
    }
    if (const VkResult result = vkDeviceWaitIdle(m_device); result != VK_SUCCESS) {
        log::error("vkDeviceWaitIdle failed before shutting down the UI pass: {}", toString(result));
    }
    ImGui_ImplVulkan_Shutdown();
}

void UiPass::newFrame() {
    ImGui_ImplVulkan_NewFrame();
}

void UiPass::record(CommandList& commands, const Image& target) const {
    ZoneScopedN("UiPass::record");
    const VkCommandBuffer commandBuffer = commands.handle();
    // Load, not clear: the UI draws over the frame the blit just wrote.
    const VkRenderingAttachmentInfo colorAttachment{
        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
        .imageView = target.view,
        .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
    };
    const VkRenderingInfo renderingInfo{
        .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
        .renderArea = {.extent = target.desc.extent},
        .layerCount = 1,
        .colorAttachmentCount = 1,
        .pColorAttachments = &colorAttachment,
    };
    vkCmdBeginRendering(commandBuffer, &renderingInfo);
    if (ImDrawData* drawData = ImGui::GetDrawData(); drawData != nullptr) {
        ImGui_ImplVulkan_RenderDrawData(drawData, commandBuffer);
    }
    vkCmdEndRendering(commandBuffer);
}

} // namespace vcpt::rhi
