#include "GpuContext.h"

#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>

namespace vcpt::test {

std::optional<std::string> environmentVariable(const char* name) {
#ifdef _MSC_VER
    // MSVC's CRT deprecates getenv for _dupenv_s, which copies the value.
    char* value = nullptr;
    size_t length = 0;
    if (_dupenv_s(&value, &length, name) != 0 || value == nullptr) {
        return std::nullopt;
    }
    std::string result(value);
    std::free(value); // NOLINT(cppcoreguidelines-no-malloc): _dupenv_s allocates it with malloc
#else
    // NOLINTNEXTLINE(concurrency-mt-unsafe): read before any test thread could change it
    const char* value = std::getenv(name);
    if (value == nullptr) {
        return std::nullopt;
    }
    std::string result(value);
#endif
    return result.empty() ? std::nullopt : std::optional<std::string>(std::move(result));
}

void runGpuTest(const std::function<void(GpuContext&)>& body, GpuTestOptions options) {
    rhi::ValidationStats validationStats;
    {
        // VCPT_GPU_AV=1 runs every test under GPU-assisted validation (audits; several times slower), its
        // instrumented pipelines cached apart.
        const bool gpuAssistedValidation =
            options.gpuAssistedValidation || environmentVariable("VCPT_GPU_AV").value_or("0") == "1";
        rhi::Instance instance = requireOk(rhi::Instance::create({
            .applicationName = "vcpt_gpu_tests",
            .enableValidation = true,
            .gpuAssistedValidation = gpuAssistedValidation,
            .validationStats = &validationStats,
        }));
        rhi::Device device = requireOk(rhi::Device::create(instance, nullptr));
        GpuContext gpu{.instance = std::move(instance), .device = std::move(device)};
        gpu.frames = requireOk(rhi::FrameScheduler::create(gpu.device, nullptr, VkExtent2D{}));
        gpu.bindless = requireOk(rhi::BindlessSet::create(gpu.device, *gpu.frames));
        gpu.resources = requireOk(rhi::ResourceManager::create(gpu.device, *gpu.frames, *gpu.bindless));
        // Debug info only where VCPT_SHADER_DEBUG_INFO is set, for RenderDoc's source view or a validation report's
        // source lines: with it Slang took 395 s over the largest shader (glass reflections with the material layers),
        // and GPU-assisted validation kept one test instrumenting it for over 13 minutes.
        gpu.compiler = requireOk(
            rhi::ShaderCompiler::create({.shaderDirectory = VCPT_SHADER_DIR,
                                         .debugInfo = environmentVariable("VCPT_SHADER_DEBUG_INFO").has_value(),
                                         .cacheDirectory = VCPT_SHADER_CACHE}));
        const std::string cacheName = environmentVariable("VCPT_PIPELINE_CACHE_NAME").value_or("direct") +
                                      (gpuAssistedValidation ? "_gpu_av" : "");
        gpu.pipelines = requireOk(
            rhi::PipelineLibrary::create(gpu.device, *gpu.frames, *gpu.bindless, *gpu.compiler,
                                         std::filesystem::path(VCPT_TEST_PIPELINE_CACHE_DIR) / (cacheName + ".bin")));
        gpu.pipelines->deferFrom(rhi::PipelineNeed::Likely);

        body(gpu);
        requireOk(gpu.pipelines->saveCache());

        gpu.pipelines.reset();
        gpu.compiler.reset();
        gpu.resources.reset();
        gpu.bindless.reset();
        requireOk(gpu.frames->waitIdle());
    }
    if (options.expectValidationErrors) {
        CHECK_MESSAGE(validationStats.errors.load() > 0, "validation reported none of the errors the test provokes");
        CHECK_MESSAGE(validationStats.warnings.load() == 0, "validation reported ", validationStats.warnings.load(),
                      " warning(s)");
        return;
    }
    CHECK_MESSAGE(validationStats.total() == 0, "validation reported ", validationStats.errors.load(), " error(s) and ",
                  validationStats.warnings.load(), " warning(s)");
}

void runFrame(GpuContext& gpu, const std::function<void(const rhi::Frame&)>& record) {
    const std::optional<rhi::Frame> frame = requireOk(gpu.frames->beginFrame(VkExtent2D{}));
    REQUIRE(frame.has_value());
    if (record) {
        record(*frame);
    }
    requireOk(gpu.frames->endFrame(*frame));
}

} // namespace vcpt::test
