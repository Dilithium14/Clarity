#include "rhi/PipelineLibrary.h"

#include "core/Assert.h"
#include "core/Files.h"
#include "core/Log.h"
#include "rhi/BindlessSet.h"
#include "rhi/DebugUtils.h"
#include "rhi/Device.h"
#include "rhi/FrameScheduler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <random>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace vcpt::rhi {

namespace {

// A file's write time, or the minimum time for a file that can't be read (so it compares as changed once it
// reappears).
std::filesystem::file_time_type writeTime(const std::filesystem::path& file) {
    std::error_code error;
    const std::filesystem::file_time_type time = std::filesystem::last_write_time(file, error);
    return error ? std::filesystem::file_time_type::min() : time;
}

// The write time of each file.
std::vector<std::filesystem::file_time_type> writeTimes(const std::vector<std::filesystem::path>& files) {
    std::vector<std::filesystem::file_time_type> times;
    times.reserve(files.size());
    for (const std::filesystem::path& file : files) {
        times.push_back(writeTime(file));
    }
    return times;
}

std::vector<char> readFile(const std::filesystem::path& path) {
    std::optional<std::string> text = readFileText(path);
    return text ? std::vector<char>(text->begin(), text->end()) : std::vector<char>{};
}

// Whether cache data was written by this GPU and driver. Drivers reject foreign data themselves, but checking first
// lets the log say why the cache was dropped.
bool cacheMatches(const std::vector<char>& data, VkPhysicalDevice physicalDevice) {
    VkPipelineCacheHeaderVersionOne header{};
    if (data.size() < sizeof(header)) {
        return false;
    }
    std::memcpy(&header, data.data(), sizeof(header));
    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(physicalDevice, &properties);
    return header.headerSize >= sizeof(header) && header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE &&
           header.vendorID == properties.vendorID && header.deviceID == properties.deviceID &&
           std::memcmp(header.pipelineCacheUUID, properties.pipelineCacheUUID, VK_UUID_SIZE) == 0;
}

} // namespace

Result<std::unique_ptr<PipelineLibrary>> PipelineLibrary::create(const Device& device, FrameScheduler& frames,
                                                                 const BindlessSet& bindless, ShaderCompiler& compiler,
                                                                 std::filesystem::path cacheFile) {
    std::unique_ptr<PipelineLibrary> library(
        new PipelineLibrary(device.handle(), frames, compiler, std::move(cacheFile)));
    const VkDevice vkDevice = device.handle();
    library->m_canCaptureStatistics = device.capabilities().pipelineExecutableInfo;

    const VkDescriptorSetLayout setLayout = bindless.layout();
    const VkPushConstantRange pushConstants{
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = kPushConstantBytes,
    };
    const VkPipelineLayoutCreateInfo layoutInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &setLayout,
        .pushConstantRangeCount = 1,
        .pPushConstantRanges = &pushConstants,
    };
    VCPT_VK_TRY(vkCreatePipelineLayout(vkDevice, &layoutInfo, nullptr, &library->m_layout));
    setName(vkDevice, library->m_layout, "global pipeline layout");

    std::vector<char> cacheData;
    if (!library->m_cacheFile.empty()) {
        std::error_code error;
        const uintmax_t cacheBytes = std::filesystem::file_size(library->m_cacheFile, error);
        if (!error && cacheBytes > kMaxCacheBytes) {
            log::info("ignoring pipeline cache '{}': at {} MB it is mostly pipelines of shaders edited since, so this "
                      "run starts a new one",
                      library->m_cacheFile.string(), cacheBytes >> 20U);
        } else {
            cacheData = readFile(library->m_cacheFile);
            if (!cacheData.empty() && !cacheMatches(cacheData, device.physicalDevice())) {
                log::info("ignoring pipeline cache '{}': it was written by another GPU or driver",
                          library->m_cacheFile.string());
                cacheData.clear();
            }
        }
    }
    const VkPipelineCacheCreateInfo cacheInfo{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
        .initialDataSize = cacheData.size(),
        .pInitialData = cacheData.empty() ? nullptr : cacheData.data(),
    };
    VCPT_VK_TRY(vkCreatePipelineCache(vkDevice, &cacheInfo, nullptr, &library->m_cache));
    setName(vkDevice, library->m_cache, "pipeline cache");
    library->m_loadedCache = !cacheData.empty();
    library->m_loadedCacheBytes = cacheData.size();
    return library;
}

PipelineLibrary::~PipelineLibrary() {
    if (auto idle = m_frames.waitIdle(); !idle) {
        log::error("{}", idle.error().message);
    }
    m_pipelines.forEach([this](PipelineHandle /*handle*/, const ComputePipeline& pipeline) {
        vkDestroyPipeline(m_device, pipeline.pipeline, nullptr);
    });
    if (m_cache != VK_NULL_HANDLE) {
        vkDestroyPipelineCache(m_device, m_cache, nullptr);
    }
    if (m_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(m_device, m_layout, nullptr);
    }
}

Result<PipelineHandle> PipelineLibrary::createCompute(const ComputePipelineDesc& desc) {
    // The same pipeline asked for again gets the one already built: nothing destroys a pipeline before the library,
    // and a reload swaps it in place, so the handle stays valid for every holder. A renderer created again on one
    // library (the GPU tests make 72 in one process) otherwise added its whole set each time, and under validation
    // with debug info each set held gigabytes: gpu_denoise_bias_* grew past 13 GB and crashed (2026-12-06).
    PipelineHandle existing;
    m_pipelines.forEach([&](PipelineHandle handle, const ComputePipeline& pipeline) {
        if (existing.isNull() && pipeline.desc.name == desc.name && pipeline.desc.shader.module == desc.shader.module &&
            pipeline.desc.shader.entryPoint == desc.shader.entryPoint &&
            pipeline.desc.shader.constants == desc.shader.constants) {
            existing = handle;
        }
    });
    if (!existing.isNull()) {
        return existing;
    }
    if (m_deferFrom && desc.need >= *m_deferFrom) {
        return m_pipelines.insert(ComputePipeline{.desc = desc});
    }
    if (m_batching) {
        const PipelineHandle reserved = m_pipelines.insert(ComputePipeline{.desc = desc});
        m_batch.push_back(reserved);
        return reserved;
    }
    ComputePipeline pipeline{.desc = desc};
    if (auto stored = store(pipeline, build(m_compiler, desc)); !stored) {
        return std::unexpected(stored.error());
    }
    return m_pipelines.insert(std::move(pipeline));
}

PipelineLibrary::Built PipelineLibrary::build(ShaderCompiler& compiler, const ComputePipelineDesc& desc) const {
    Built built;
    const ShaderCacheStats before = compiler.cacheStats();
    const auto compileStart = std::chrono::steady_clock::now();
    auto shader = compiler.compile(desc.shader);
    const auto buildStart = std::chrono::steady_clock::now();
    built.compileSeconds = std::chrono::duration<double>(buildStart - compileStart).count();
    built.cachedShader = compiler.cacheStats().hits > before.hits;
    if (!shader) {
        built.pipeline = std::unexpected(shader.error());
        return built;
    }
    built.pipeline = buildPipeline(desc, *shader);
    built.buildSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - buildStart).count();
    built.dependencies = std::move(shader->dependencies);
    return built;
}

Result<> PipelineLibrary::store(ComputePipeline& pipeline, Built built) {
    m_buildTimes.compileSeconds += built.compileSeconds;
    m_buildTimes.buildSeconds += built.buildSeconds;
    if (!built.pipeline) {
        return std::unexpected(built.pipeline.error());
    }
    ++m_buildTimes.pipelines;
    if (const double seconds = built.compileSeconds + built.buildSeconds; seconds > m_buildTimes.slowestSeconds) {
        m_buildTimes.slowest = pipeline.desc.name;
        m_buildTimes.slowestSeconds = seconds;
    }
    m_buildTimes.cachedShaders += built.cachedShader ? 1U : 0U;
    pipeline.pipeline = *built.pipeline;
    pipeline.dependencyTimes = writeTimes(built.dependencies);
    pipeline.dependencies = std::move(built.dependencies);
    m_watchStale = true;
    return {};
}

void PipelineLibrary::beginBatch() {
    VCPT_ASSERT(!m_batching);
    m_batching = true;
}

Result<> PipelineLibrary::finishBatch(uint32_t workers) {
    VCPT_ASSERT(m_batching);
    m_batching = false;
    m_buildThreads = workers;
    const std::vector<PipelineHandle> batch = std::exchange(m_batch, {});
    std::vector<ComputePipelineDesc> descs;
    descs.reserve(batch.size());
    for (const PipelineHandle handle : batch) {
        descs.push_back(m_pipelines.get(handle)->desc);
    }

    // Workers take the next pipeline from a shared counter; the calling thread is worker 0, on the library's own
    // compiler, and each other has a worker compiler of its own. The slowest compiles last time go first: cold, a
    // batch in declaration order started its heaviest shaders 4.4 s in and ended on them.
    std::vector<size_t> order(descs.size());
    std::vector<double> expected(descs.size());
    for (size_t index = 0; index < descs.size(); ++index) {
        order[index] = index;
        expected[index] = m_compiler.lastCompileSeconds(descs[index].shader);
    }
    std::ranges::stable_sort(order, [&](size_t a, size_t b) { return expected[a] > expected[b]; });
    std::vector<Built> results(descs.size());
    std::atomic<size_t> next{0};
    std::atomic<size_t> built{0};
    const auto work = [&](ShaderCompiler& compiler) {
        for (size_t taken = next++; taken < descs.size(); taken = next++) {
            const size_t index = order[taken];
            results[index] = build(compiler, descs[index]);
            ++built;
        }
    };
    const size_t threads =
        m_statisticsFile.empty() ? std::clamp<size_t>(workers, 1, std::max<size_t>(descs.size(), 1)) : 1;
    {
        // With a wait hook the calling thread only waits, running the hook; every compile is a helper's.
        const bool waiting = static_cast<bool>(m_waitHook);
        const size_t helperCount = waiting ? threads : threads - 1;
        std::atomic<size_t> finished{0};
        std::vector<std::jthread> helpers;
        helpers.reserve(helperCount);
        for (size_t helper = 0; helper < helperCount; ++helper) {
            helpers.emplace_back([&] {
                const std::unique_ptr<ShaderCompiler> compiler = ShaderCompiler::createWorker(m_compiler);
                compiler->reuseSession(true);
                work(*compiler);
                ++finished;
            });
        }
        if (waiting) {
            while (finished.load() < helperCount) {
                m_waitHook(built.load(), descs.size());
                std::this_thread::sleep_for(std::chrono::milliseconds(16));
            }
        } else {
            // Each thread's compiles share a session for the batch: the modules they import are parsed once per
            // thread.
            m_compiler.reuseSession(true);
            work(m_compiler);
            m_compiler.reuseSession(false);
        }
    } // the helpers join here

    // A pipeline that failed leaves the library, so asking for it again compiles it again (and a stale handle asserts).
    std::optional<Error> firstError;
    for (size_t index = 0; index < batch.size(); ++index) {
        ComputePipeline* pipeline = m_pipelines.get(batch[index]);
        if (auto stored = store(*pipeline, std::move(results[index])); !stored) {
            m_pipelines.remove(batch[index]);
            if (!firstError) {
                firstError = stored.error();
            }
        }
    }
    if (firstError) {
        return std::unexpected(*firstError);
    }
    return {};
}

ReloadReport PipelineLibrary::reloadChanged() {
    ReloadReport report;
    // Each file's time is read once, however many pipelines depend on it: every variant is built at startup
    // (seamless level changes), and they share most of their modules, so reading each pipeline's list stat'ed the same
    // files thousands of times a poll, a CPU stall of tens of milliseconds every kShaderPollInterval that showed as a
    // hitch in motion.
    std::map<std::filesystem::path, std::filesystem::file_time_type> seen;
    m_pipelines.forEach([&](PipelineHandle /*handle*/, ComputePipeline& pipeline) {
        std::vector<std::filesystem::file_time_type> times;
        times.reserve(pipeline.dependencies.size());
        for (const std::filesystem::path& file : pipeline.dependencies) {
            const auto [entry, added] = seen.try_emplace(file);
            if (added) {
                entry->second = writeTime(file);
            }
            times.push_back(entry->second);
        }
        if (times == pipeline.dependencyTimes) {
            return;
        }
        // Whatever the outcome, these versions of the files have been tried: the next attempt waits for another edit.
        pipeline.dependencyTimes = std::move(times);
        m_watchStale = true; // pollChanged() takes these times, or it would find the failed edit changed every pass

        auto shader = m_compiler.compile(pipeline.desc.shader);
        Result<VkPipeline> built = std::unexpected(Error{});
        if (shader) {
            built = buildPipeline(pipeline.desc, *shader);
        } else {
            built = std::unexpected(shader.error());
        }
        if (!built) {
            pipeline.error = built.error().message;
            ++report.failed;
            log::error("shader reload failed for '{}':\n{}", pipeline.desc.name, pipeline.error);
            return;
        }
        m_frames.deferDestroy(
            [device = m_device, old = pipeline.pipeline] { vkDestroyPipeline(device, old, nullptr); });
        pipeline.pipeline = *built;
        pipeline.dependencies = std::move(shader->dependencies);
        pipeline.dependencyTimes = writeTimes(pipeline.dependencies);
        pipeline.error.clear();
        m_watchStale = true; // a rebuild can depend on other files
        ++report.reloaded;
        log::info("reloaded shader for '{}'", pipeline.desc.name);
    });
    return report;
}

ReloadReport PipelineLibrary::pollChanged(uint32_t files) {
    if (m_watchStale) {
        // The times the pipelines were built from: a file that changed since then compares as changed below. Where
        // two pipelines recorded different times for one file (one built before an edit, one after), the older one.
        std::map<std::filesystem::path, std::filesystem::file_time_type> times;
        m_pipelines.forEach([&](PipelineHandle /*handle*/, const ComputePipeline& pipeline) {
            for (size_t i = 0; i < pipeline.dependencies.size() && i < pipeline.dependencyTimes.size(); ++i) {
                const auto [entry, added] = times.try_emplace(pipeline.dependencies[i], pipeline.dependencyTimes[i]);
                if (!added) {
                    entry->second = std::min(entry->second, pipeline.dependencyTimes[i]);
                }
            }
        });
        m_watched.clear();
        m_watched.reserve(times.size());
        for (auto& [path, time] : times) {
            m_watched.push_back({.path = path, .time = time});
        }
        m_watchNext = 0;
        m_watchStale = false;
    }
    bool changed = false;
    for (uint32_t i = 0; i < files && i < m_watched.size(); ++i) {
        const WatchedFile& file = m_watched[m_watchNext];
        m_watchNext = (m_watchNext + 1) % m_watched.size();
        changed = changed || writeTime(file.path) != file.time;
    }
    return changed ? reloadChanged() : ReloadReport{};
}

std::vector<std::string> PipelineLibrary::errors() const {
    std::vector<std::string> errors;
    m_pipelines.forEach([&errors](PipelineHandle /*handle*/, const ComputePipeline& pipeline) {
        if (!pipeline.error.empty()) {
            errors.push_back(std::format("{}: {}", pipeline.desc.name, pipeline.error));
        }
    });
    return errors;
}

const ComputePipeline& PipelineLibrary::pipeline(PipelineHandle handle) const {
    const ComputePipeline* found = m_pipelines.get(handle);
    VCPT_ASSERT(found != nullptr && found->pipeline != VK_NULL_HANDLE); // a batch's pipeline before finishBatch()
    return *found;
}

Result<> PipelineLibrary::buildRare() {
    beginBatch();
    m_pipelines.forEach([&](PipelineHandle handle, const ComputePipeline& pipeline) {
        if (pipeline.pipeline == VK_NULL_HANDLE && pipeline.desc.need == PipelineNeed::Rare) {
            m_batch.push_back(handle);
        }
    });
    return finishBatch(m_buildThreads);
}

const ComputePipeline& PipelineLibrary::usePipeline(PipelineHandle handle) {
    ComputePipeline* found = m_pipelines.get(handle);
    VCPT_ASSERT(found != nullptr);
    if (found->pipeline == VK_NULL_HANDLE) {
        const Result<> built =
            found->desc.need == PipelineNeed::Rare ? buildRare() : store(*found, build(m_compiler, found->desc));
        if (!built) {
            log::error("pipelines built at their first use: {}", built.error().message);
        }
        found = m_pipelines.get(handle);
        VCPT_ASSERT(found != nullptr && found->pipeline != VK_NULL_HANDLE);
    }
    return *found;
}

Result<VkPipeline> PipelineLibrary::buildPipeline(const ComputePipelineDesc& desc, const CompiledShader& shader) const {
    const VkShaderModuleCreateInfo moduleInfo{
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = shader.spirv.size() * sizeof(uint32_t),
        .pCode = shader.spirv.data(),
    };
    VkShaderModule module = VK_NULL_HANDLE;
    VCPT_VK_TRY(vkCreateShaderModule(m_device, &moduleInfo, nullptr, &module));

    const bool capture = !m_statisticsFile.empty();
    const VkComputePipelineCreateInfo pipelineInfo{
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .flags = capture ? VkPipelineCreateFlags{VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR |
                                                 VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR}
                         : VkPipelineCreateFlags{0},
        .stage =
            {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = module,
                // Slang names the SPIR-V entry point "main", whatever the function is called in the source.
                .pName = "main",
            },
        .layout = m_layout,
    };
    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult result = vkCreateComputePipelines(m_device, m_cache, 1, &pipelineInfo, nullptr, &pipeline);
    vkDestroyShaderModule(m_device, module, nullptr);
    if (result != VK_SUCCESS) {
        return vulkanError(result, "vkCreateComputePipelines");
    }
    setName(m_device, pipeline, desc.name);
    if (capture) {
        if (auto written = writeStatistics(desc.name, pipeline); !written) {
            log::warning("pipeline statistics for '{}': {}", desc.name, written.error().message);
        }
    }
    return pipeline;
}

bool PipelineLibrary::captureStatistics(std::filesystem::path file) {
    if (!m_canCaptureStatistics) {
        return false;
    }
    std::ofstream(file, std::ios::trunc).flush();
    m_statisticsFile = std::move(file);
    return true;
}

Result<> PipelineLibrary::writeStatistics(std::string_view name, VkPipeline pipeline) const {
    std::ofstream out(m_statisticsFile, std::ios::app);
    const VkPipelineInfoKHR info{.sType = VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, .pipeline = pipeline};
    uint32_t executables = 0;
    VCPT_VK_TRY(vkGetPipelineExecutablePropertiesKHR(m_device, &info, &executables, nullptr));
    for (uint32_t index = 0; index < executables; ++index) {
        const VkPipelineExecutableInfoKHR executable{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR,
            .pipeline = pipeline,
            .executableIndex = index,
        };
        uint32_t count = 0;
        VCPT_VK_TRY(vkGetPipelineExecutableStatisticsKHR(m_device, &executable, &count, nullptr));
        std::vector<VkPipelineExecutableStatisticKHR> statistics(
            count, {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        VCPT_VK_TRY(vkGetPipelineExecutableStatisticsKHR(m_device, &executable, &count, statistics.data()));
        for (const VkPipelineExecutableStatisticKHR& statistic : statistics) {
            std::string value;
            switch (statistic.format) {
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                value = statistic.value.b32 != VK_FALSE ? "true" : "false";
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                value = std::to_string(statistic.value.i64);
                break;
            case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                value = std::to_string(statistic.value.u64);
                break;
            default:
                value = std::to_string(statistic.value.f64);
                break;
            }
            out << std::format("{}\t{}\t{}\t{}\n", name, index, static_cast<const char*>(statistic.name), value);
        }
        uint32_t representations = 0;
        VCPT_VK_TRY(
            vkGetPipelineExecutableInternalRepresentationsKHR(m_device, &executable, &representations, nullptr));
        std::vector<VkPipelineExecutableInternalRepresentationKHR> forms(
            representations, {.sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        VCPT_VK_TRY(
            vkGetPipelineExecutableInternalRepresentationsKHR(m_device, &executable, &representations, forms.data()));
        std::vector<std::vector<char>> data(forms.size());
        for (size_t form = 0; form < forms.size(); ++form) {
            data[form].resize(forms[form].dataSize);
            forms[form].pData = data[form].data();
        }
        VCPT_VK_TRY(
            vkGetPipelineExecutableInternalRepresentationsKHR(m_device, &executable, &representations, forms.data()));
        for (size_t form = 0; form < forms.size(); ++form) {
            out << std::format("{}\t{}\trepresentation {}\t{} bytes{}\n", name, index,
                               static_cast<const char*>(forms[form].name), data[form].size(),
                               forms[form].isText != VK_FALSE ? ", text" : ", binary");
            if (forms[form].isText != VK_FALSE) {
                out.write(data[form].data(), static_cast<std::streamsize>(std::strlen(data[form].data())));
                out << '\n';
            }
        }
    }
    return {};
}

Result<> PipelineLibrary::saveCache() const {
    if (m_cacheFile.empty()) {
        return {};
    }
    size_t size = 0;
    VCPT_VK_TRY(vkGetPipelineCacheData(m_device, m_cache, &size, nullptr));
    if (m_loadedCacheBytes != 0 && size == m_loadedCacheBytes) {
        return {};
    }
    std::vector<char> data(size);
    VCPT_VK_TRY(vkGetPipelineCacheData(m_device, m_cache, &size, data.data()));
    data.resize(size);

    // A temporary name of its own, renamed into place: processes exiting together (parallel tests) never write into
    // each other's file, and readers see a whole cache or the previous one.
    std::filesystem::path temporary = m_cacheFile;
    temporary += std::format(".{:08x}{:08x}.tmp", std::random_device{}(), std::random_device{}());
    std::error_code error;
    if (m_cacheFile.has_parent_path()) {
        std::filesystem::create_directories(m_cacheFile.parent_path(), error); // a failure shows in the write below
    }
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        file.write(data.data(), static_cast<std::streamsize>(data.size()));
        if (!file) {
            file.close();
            std::filesystem::remove(temporary, error);
            return makeError("couldn't write the pipeline cache to '{}'", temporary.string());
        }
    }
    std::filesystem::rename(temporary, m_cacheFile, error);
    if (error) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        return makeError("couldn't replace the pipeline cache '{}': {}", m_cacheFile.string(), error.message());
    }
    return {};
}

} // namespace vcpt::rhi
