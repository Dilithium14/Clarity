#pragma once

// The GPU test harness. Each test gets a fresh headless device with core and synchronization validation on, and
// fails if any validation message is reported, including during teardown. Pipelines come from a cache file of the
// ctest entry's own (VCPT_PIPELINE_CACHE_NAME, which tests/CMakeLists.txt sets per entry; `direct` outside ctest), so
// parallel entries never overwrite each other's pipelines; the driver's own cache can't be counted on (decision 0169).

#include "core/Error.h"
#include "rhi/BindlessSet.h"
#include "rhi/Device.h"
#include "rhi/FrameScheduler.h"
#include "rhi/Instance.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "rhi/ShaderCompiler.h"

#include <doctest/doctest.h>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace vcpt::test {

// Destroyed in reverse order: pipelines, compiler, resources, the bindless set (which waits for the GPU and runs
// deferred destruction while it can still take back slots), frames, device, instance.
struct GpuContext {
    rhi::Instance instance;
    rhi::Device device;
    std::unique_ptr<rhi::FrameScheduler> frames;
    std::unique_ptr<rhi::BindlessSet> bindless;
    std::unique_ptr<rhi::ResourceManager> resources;
    std::unique_ptr<rhi::ShaderCompiler> compiler;
    std::unique_ptr<rhi::PipelineLibrary> pipelines;
};

struct GpuTestOptions {
    // GPU-assisted validation whatever VCPT_GPU_AV says (which turns it on for every test, for audits).
    bool gpuAssistedValidation = false;
    // The test provokes validation errors on purpose: at least one must be reported, and no warning.
    bool expectValidationErrors = false;
};

// Creates the context, runs `body`, tears the context down, then checks that validation reported nothing.
void runGpuTest(const std::function<void(GpuContext&)>& body, GpuTestOptions options = {});

// An environment variable's value, if it is set and not empty.
std::optional<std::string> environmentVariable(const char* name);

// Begins a headless frame, lets `record` fill its command buffer, and submits it.
void runFrame(GpuContext& gpu, const std::function<void(const rhi::Frame&)>& record = {});

// The value of a successful result; fails the test with the error's message otherwise.
template <typename T>
T requireOk(Result<T> result) {
    if (!result) {
        FAIL(result.error().message);
    }
    return std::move(*result);
}

inline void requireOk(const Result<>& result) {
    if (!result) {
        FAIL(result.error().message);
    }
}

} // namespace vcpt::test
