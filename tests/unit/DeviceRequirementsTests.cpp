// The GPU requirement check is the M0 acceptance criterion "unsupported GPUs refused with a clear message". These
// tests drive it with made-up GPUs, so every requirement is proven to be checked and named without needing the
// hardware that lacks it.

#include "rhi/DeviceRequirements.h"

#include <doctest/doctest.h>

#include <string>
#include <vector>

namespace {

using vcpt::rhi::DeviceSupport;

DeviceSupport supportedDevice() {
    DeviceSupport support;
    support.name = "Test GPU";
    support.apiVersion = VK_API_VERSION_1_4;
    for (const char* extension : vcpt::rhi::requiredExtensions()) {
        support.extensions.emplace_back(extension);
    }
    for (const vcpt::rhi::FeatureRequirement& requirement : vcpt::rhi::requiredFeatures()) {
        requirement.field(support.features) = VK_TRUE;
    }
    support.hasUniversalQueue = true;
    return support;
}

} // namespace

TEST_CASE("a GPU with every requirement is accepted") {
    CHECK(vcpt::rhi::findMissingRequirements(supportedDevice()).empty());
}

TEST_CASE("each missing feature is reported by its name") {
    for (const vcpt::rhi::FeatureRequirement& requirement : vcpt::rhi::requiredFeatures()) {
        const std::string name(requirement.name);
        CAPTURE(name);
        DeviceSupport support = supportedDevice();
        requirement.field(support.features) = VK_FALSE;
        CHECK(vcpt::rhi::findMissingRequirements(support) == std::vector<std::string>{name});
    }
}

TEST_CASE("each missing extension is reported by its name") {
    for (const char* extension : vcpt::rhi::requiredExtensions()) {
        const std::string name(extension);
        CAPTURE(name);
        DeviceSupport support = supportedDevice();
        std::erase(support.extensions, name);
        CHECK(vcpt::rhi::findMissingRequirements(support) == std::vector<std::string>{name});
    }
}

TEST_CASE("a pre-1.4 GPU and a GPU without a universal queue are refused") {
    DeviceSupport oldGpu = supportedDevice();
    oldGpu.apiVersion = VK_API_VERSION_1_3;
    const std::vector<std::string> oldMissing = vcpt::rhi::findMissingRequirements(oldGpu);
    REQUIRE(oldMissing.size() == 1);
    CHECK(oldMissing[0].starts_with("Vulkan 1.4"));

    DeviceSupport noQueue = supportedDevice();
    noQueue.hasUniversalQueue = false;
    CHECK(vcpt::rhi::findMissingRequirements(noQueue).size() == 1);
}

TEST_CASE("a GPU without ray tracing reports every requirement it lacks") {
    const DeviceSupport nothing;
    const size_t expected = 1 + vcpt::rhi::requiredExtensions().size() + vcpt::rhi::requiredFeatures().size() + 1;
    CHECK(vcpt::rhi::findMissingRequirements(nothing).size() == expected);
}

TEST_CASE("an optional capability needs both its extension and its feature") {
    DeviceSupport support = supportedDevice();
    support.extensions.emplace_back(VK_KHR_SHADER_CLOCK_EXTENSION_NAME);
    support.extensions.emplace_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    support.features.positionFetch.rayTracingPositionFetch = VK_TRUE; // feature without its extension

    vcpt::rhi::DeviceCapabilities capabilities = vcpt::rhi::findCapabilities(support);
    CHECK_FALSE(capabilities.shaderClock); // extension without its feature
    CHECK(capabilities.memoryBudget);      // no feature bit needed
    CHECK_FALSE(capabilities.rayTracingPositionFetch);

    support.features.shaderClock.shaderSubgroupClock = VK_TRUE;
    capabilities = vcpt::rhi::findCapabilities(support);
    CHECK(capabilities.shaderClock);
}
