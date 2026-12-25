// VMA's implementation, compiled once. Every Vulkan function comes from volk through
// vmaImportVulkanFunctionsFromVolk, so VMA's static and dynamic loading are both off.
//
// Leaks: an allocation still alive when the allocator is destroyed is logged by name (ResourceManager names every
// allocation) and fails VCPT_ASSERT, which stays on in release, so every run's teardown checks it. VMA's default is
// assert(), compiled out of release builds, where most GPU tests run (decision 0179). Leaked Vulkan objects are core
// validation's (vkDestroyDevice reports them), and any validation message fails a run.
#include "core/Assert.h"

#include <cstdio>

#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0
#define VMA_ASSERT_LEAK(expr) VCPT_ASSERT(expr)
#define VMA_LEAK_LOG_FORMAT(format, ...)                                                                               \
    do {                                                                                                               \
        std::fprintf(stderr, "VMA leak: " format "\n", __VA_ARGS__);                                                   \
    } while (false)
#define VMA_IMPLEMENTATION
#include "rhi/Vma.h"
