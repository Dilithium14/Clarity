#pragma once

// Vulkan Memory Allocator. volk comes first (through rhi/Vulkan.h), which makes VMA declare
// vmaImportVulkanFunctionsFromVolk; Vma.cpp compiles the implementation with VMA's own function loading off.

#include "rhi/Vulkan.h"

#include <vma/vk_mem_alloc.h>
