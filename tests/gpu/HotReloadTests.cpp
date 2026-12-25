// Shader hot reload, the M1 acceptance criterion "hot reload works without restart": a shader file edited on disk
// while the device, pipelines and graph stay alive changes what the GPU computes on the next frame, and a broken edit
// keeps the last good pipeline running while it reports the error.

#include "GpuContext.h"
#include "graph/RenderGraph.h"
#include "rhi/CommandList.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ShaderCompiler.h"

#include <doctest/doctest.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

using namespace vcpt;
using graph::Usage;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

// A shader whose push constant is the output pointer itself; it writes `value` to output[0].
std::string shaderSource(const std::string& value) {
    return "[shader(\"compute\")]\n[numthreads(1, 1, 1)]\nvoid main(uniform uint* output) { output[0] = " + value +
           "; }\n";
}

// Writes the file and moves its write time forward, so the change is seen even within the file system's time
// resolution.
void writeShader(const std::filesystem::path& path, const std::string& source) {
    std::filesystem::file_time_type previous{};
    if (std::filesystem::exists(path)) {
        previous = std::filesystem::last_write_time(path);
    }
    std::ofstream(path, std::ios::trunc) << source;
    if (std::filesystem::last_write_time(path) <= previous) {
        std::filesystem::last_write_time(path, previous + std::chrono::seconds(1));
    }
}

} // namespace

TEST_CASE("an edited shader is recompiled and used on the next frame, without a restart") {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "vcpt_gpu_tests" / "hot_reload";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    const std::filesystem::path shaderFile = directory / "Reloadable.slang";
    writeShader(shaderFile, shaderSource("1"));

    runGpuTest([&](GpuContext& gpu) {
        auto compiler = requireOk(rhi::ShaderCompiler::create({.shaderDirectory = directory}));
        auto pipelines = requireOk(
            rhi::PipelineLibrary::create(gpu.device, *gpu.frames, *gpu.bindless, *compiler, std::filesystem::path{}));
        const rhi::PipelineHandle pipeline =
            requireOk(pipelines->createCompute({.name = "reloadable", .shader = {.module = "Reloadable"}}));
        graph::RenderGraph graph(*gpu.resources, *pipelines, *gpu.bindless);

        // Runs the pipeline once and returns what it wrote.
        const auto runAndRead = [&]() {
            const rhi::Buffer* readback = nullptr;
            runFrame(gpu, [&](const rhi::Frame& frame) {
                const graph::BufferRef output =
                    graph.persistentBuffer({.name = "output", .size = 16, .memory = rhi::MemoryUsage::Readback});
                readback = &graph.buffer(output);
                graph.addPass(
                    "run", {use(output, Usage::ComputeWrite)}, [&, output](graph::PassContext& context) -> Result<> {
                        context.commands().dispatchWithAddress(pipeline, context.buffer(output).address, 1, 1, 1);
                        return {};
                    });
                graph.addPass("readback", {use(output, Usage::HostRead)},
                              [](graph::PassContext&) -> Result<> { return {}; });
                requireOk(graph.execute(frame));
            });
            requireOk(gpu.frames->waitIdle());
            requireOk(gpu.resources->invalidate(*readback));
            uint32_t value = 0;
            std::memcpy(&value, readback->mapped, sizeof(value));
            return value;
        };

        CHECK(runAndRead() == 1);

        // Nothing changed: nothing is rebuilt.
        rhi::ReloadReport report = pipelines->reloadChanged();
        CHECK(report.reloaded == 0);
        CHECK(report.failed == 0);

        writeShader(shaderFile, shaderSource("2"));
        report = pipelines->reloadChanged();
        CHECK(report.reloaded == 1);
        CHECK(pipelines->errors().empty());
        CHECK(runAndRead() == 2);

        // A broken edit keeps the last good pipeline and reports why.
        writeShader(shaderFile, "[shader(\"compute\")]\n[numthreads(1, 1, 1)]\nvoid main(uniform uint* output) { "
                                "output[0] = notDeclared; }\n");
        report = pipelines->reloadChanged();
        CHECK(report.failed == 1);
        REQUIRE(pipelines->errors().size() == 1);
        CHECK(pipelines->errors()[0].find("reloadable: ") == 0);
        CHECK(pipelines->errors()[0].find("notDeclared") != std::string::npos);
        CHECK(runAndRead() == 2);

        // It isn't retried until the file changes again.
        CHECK(pipelines->reloadChanged().failed == 0);

        // Fixing the file clears the error.
        writeShader(shaderFile, shaderSource("3"));
        report = pipelines->reloadChanged();
        CHECK(report.reloaded == 1);
        CHECK(pipelines->errors().empty());
        CHECK(runAndRead() == 3);

        // The app's per-frame poll (pollChanged) checks one file a call, in turn: nothing is rebuilt while nothing
        // changes, and an edit is found within as many calls as the pipelines have source files.
        static constexpr int kCalls = 64;
        for (int call = 0; call < kCalls; ++call) {
            CHECK(pipelines->pollChanged(1).reloaded == 0);
        }
        writeShader(shaderFile, shaderSource("4"));
        uint32_t reloaded = 0;
        for (int call = 0; call < kCalls && reloaded == 0; ++call) {
            reloaded = pipelines->pollChanged(1).reloaded;
        }
        CHECK(reloaded == 1);
        CHECK(runAndRead() == 4);
    });

    std::error_code error;
    std::filesystem::remove_all(directory, error);
}
