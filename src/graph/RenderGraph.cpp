#include "graph/RenderGraph.h"

#include "core/Assert.h"
#include "core/Log.h"
#include "core/Strings.h"
#include "rhi/CommandList.h"
#include "rhi/DebugUtils.h"
#include "rhi/Formats.h"
#include "rhi/FrameScheduler.h"
#include "rhi/GpuTimer.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <limits>
#include <unordered_set>
#include <utility>

namespace vcpt::graph {

namespace {

constexpr uint64_t kNever = std::numeric_limits<uint64_t>::max();

bool sameDesc(const rhi::ImageDesc& a, const rhi::ImageDesc& b) {
    return a.name == b.name && a.format == b.format && a.extent.width == b.extent.width &&
           a.extent.height == b.extent.height && a.mipLevels == b.mipLevels && a.usage == b.usage;
}

bool sameDesc(const rhi::BufferDesc& a, const rhi::BufferDesc& b) {
    return a.name == b.name && a.size == b.size && a.usage == b.usage && a.memory == b.memory &&
           a.alignment == b.alignment;
}

bool sameFootprint(const ResourceFootprint& a, const ResourceFootprint& b) {
    if (a.type != b.type || a.versions != b.versions) {
        return false;
    }
    return a.type == ResourceType::Image ? sameDesc(a.image, b.image) : sameDesc(a.buffer, b.buffer);
}

} // namespace

uint64_t ResourceFootprint::bytes() const {
    const uint64_t one =
        type == ResourceType::Image ? rhi::imageBytes(image.format, image.extent, image.mipLevels) : buffer.size;
    return one * versions;
}

MemoryProjection projectMemory(std::span<const ResourceFootprint> live, std::span<const ResourceFootprint> next) {
    std::unordered_map<std::string_view, const ResourceFootprint*> declared;
    declared.reserve(next.size());
    for (const ResourceFootprint& resource : next) {
        declared.emplace(resource.name, &resource);
    }
    MemoryProjection projection;
    std::unordered_set<std::string_view> kept;
    for (const ResourceFootprint& resource : live) {
        const uint64_t bytes = resource.bytes();
        projection.live += bytes;
        const auto found = declared.find(resource.name);
        if (resource.declared || (found == declared.end() ? resource.kind == ResourceKind::Persistent
                                                          : sameFootprint(resource, *found->second))) {
            projection.kept += bytes;
            kept.insert(resource.name);
        } else {
            projection.freeable += bytes;
        }
    }
    for (const ResourceFootprint& resource : next) {
        if (!kept.contains(resource.name)) {
            projection.added += resource.bytes();
        }
    }
    return projection;
}

const rhi::Image& PassContext::image(ImageRef ref) const {
    return m_graph.image(ref);
}

const rhi::Buffer& PassContext::buffer(BufferRef ref) const {
    return m_graph.buffer(ref);
}

RenderGraph::RenderGraph(rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines,
                         const rhi::BindlessSet& bindless, GraphMode mode)
    : m_resources(resources)
    , m_pipelines(pipelines)
    , m_bindless(bindless)
    , m_mode(mode) {}

RenderGraph::~RenderGraph() {
    for (auto& [name, entry] : m_pool) {
        for (Version& version : entry.versions) {
            destroyVersion(version);
        }
    }
}

RenderGraph::PoolEntry* RenderGraph::acquireEntry(const std::string& name, ResourceKind kind, ResourceType type) {
    auto [iterator, inserted] = m_pool.try_emplace(name);
    PoolEntry& entry = iterator->second;
    if (!inserted && entry.lastFrame == m_frameNumber) {
        m_declarationErrors.push_back(std::format("'{}' is declared twice in one frame", name));
        return nullptr;
    }
    if (!inserted && (entry.kind != kind || entry.type != type)) {
        // The name now means a different kind of resource: start over.
        for (Version& version : entry.versions) {
            destroyVersion(version);
        }
        entry = PoolEntry{};
        inserted = true;
    }
    if (inserted) {
        entry.kind = kind;
        entry.type = type;
    }
    return &entry;
}

bool RenderGraph::prepareImage(Version& version, const rhi::ImageDesc& requested) {
    rhi::ImageDesc desc = requested;
    if (m_poison) {
        desc.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT; // setPoison's fill
    }
    if (m_mode == GraphMode::Sizing) {
        version.imageDesc = desc;
        return true;
    }
    if (!version.image.isNull() && sameDesc(version.imageDesc, desc)) {
        return true;
    }
    destroyVersion(version);
    auto created = m_resources.createImage(desc);
    if (!created) {
        m_declarationErrors.push_back(created.error().message);
        return false;
    }
    version.image = *created;
    version.imageDesc = desc;
    version.state = ResourceState{};
    return true;
}

bool RenderGraph::prepareBuffer(Version& version, const rhi::BufferDesc& requested) {
    rhi::BufferDesc desc = requested;
    if (m_poison) {
        desc.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT; // setPoison's fill
    }
    if (m_mode == GraphMode::Sizing) {
        version.bufferDesc = desc;
        return true;
    }
    if (!version.buffer.isNull() && sameDesc(version.bufferDesc, desc)) {
        return true;
    }
    destroyVersion(version);
    auto created = m_resources.createBuffer(desc);
    if (!created) {
        m_declarationErrors.push_back(created.error().message);
        return false;
    }
    version.buffer = *created;
    version.bufferDesc = desc;
    version.state = ResourceState{};
    return true;
}

void RenderGraph::destroyVersion(Version& version) {
    m_resources.destroy(version.image);
    m_resources.destroy(version.buffer);
    version = Version{};
}

uint32_t RenderGraph::declare(ResourceDecl decl, Version* version) {
    if (version != nullptr) {
        decl.initial = version->state;
        if (decl.type == ResourceType::Image) {
            const rhi::ImageDesc& desc =
                m_mode == GraphMode::Sizing ? version->imageDesc : m_resources.image(version->image).desc;
            decl.imageUsage = desc.usage;
            decl.bytes = rhi::imageBytes(desc.format, desc.extent, desc.mipLevels);
        } else {
            const rhi::BufferDesc& desc =
                m_mode == GraphMode::Sizing ? version->bufferDesc : m_resources.buffer(version->buffer).desc;
            decl.bufferUsage = desc.usage;
            decl.bytes = desc.size;
        }
    }
    m_declared.push_back(Declared{.decl = std::move(decl), .version = version});
    return static_cast<uint32_t>(m_declared.size() - 1);
}

ImageRef RenderGraph::createImage(const rhi::ImageDesc& desc) {
    PoolEntry* entry = acquireEntry(desc.name, ResourceKind::Transient, ResourceType::Image);
    if (entry == nullptr || !prepareImage(entry->versions[0], desc)) {
        return {};
    }
    entry->lastFrame = m_frameNumber;
    return {declare({.name = desc.name, .type = ResourceType::Image, .kind = ResourceKind::Transient},
                    &entry->versions[0])};
}

BufferRef RenderGraph::createBuffer(const rhi::BufferDesc& desc) {
    PoolEntry* entry = acquireEntry(desc.name, ResourceKind::Transient, ResourceType::Buffer);
    if (entry == nullptr || !prepareBuffer(entry->versions[0], desc)) {
        return {};
    }
    entry->lastFrame = m_frameNumber;
    return {declare({.name = desc.name, .type = ResourceType::Buffer, .kind = ResourceKind::Transient},
                    &entry->versions[0])};
}

ImageRef RenderGraph::persistentImage(const rhi::ImageDesc& desc) {
    PoolEntry* entry = acquireEntry(desc.name, ResourceKind::Persistent, ResourceType::Image);
    if (entry == nullptr || !prepareImage(entry->versions[0], desc)) {
        return {};
    }
    entry->lastFrame = m_frameNumber;
    return {declare({.name = desc.name, .type = ResourceType::Image, .kind = ResourceKind::Persistent},
                    &entry->versions[0])};
}

BufferRef RenderGraph::persistentBuffer(const rhi::BufferDesc& desc) {
    PoolEntry* entry = acquireEntry(desc.name, ResourceKind::Persistent, ResourceType::Buffer);
    if (entry == nullptr || !prepareBuffer(entry->versions[0], desc)) {
        return {};
    }
    entry->lastFrame = m_frameNumber;
    return {declare({.name = desc.name, .type = ResourceType::Buffer, .kind = ResourceKind::Persistent},
                    &entry->versions[0])};
}

bool RenderGraph::contentsValid(BufferRef buffer) const {
    VCPT_ASSERT(buffer.index < m_declared.size());
    return m_declared[buffer.index].decl.initial.contentsValid;
}

HistoryImage RenderGraph::historyImage(const rhi::ImageDesc& desc) {
    // The graph clears a previous version that doesn't hold a frame yet.
    rhi::ImageDesc withClear = desc;
    withClear.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    PoolEntry* entry = acquireEntry(desc.name, ResourceKind::HistoryCurrent, ResourceType::Image);
    if (entry == nullptr) {
        return {};
    }
    const bool consecutive = entry->lastFrame != kNever && entry->lastFrame + 1 == m_frameNumber;
    entry->current = 1 - entry->current;
    Version& current = entry->versions[entry->current];
    Version& previous = entry->versions[1 - entry->current];
    if (!prepareImage(current, withClear) || !prepareImage(previous, withClear)) {
        return {};
    }
    if (!consecutive) {
        previous.state.contentsValid = false;
    }
    entry->lastFrame = m_frameNumber;
    const bool previousValid = previous.state.contentsValid;
    const ImageRef previousRef{
        declare({.name = desc.name + " (previous)", .type = ResourceType::Image, .kind = ResourceKind::HistoryPrevious},
                &previous)};
    const ImageRef currentRef{
        declare({.name = desc.name, .type = ResourceType::Image, .kind = ResourceKind::HistoryCurrent}, &current)};
    return {.previous = previousRef, .current = currentRef, .previousValid = previousValid};
}

HistoryBuffer RenderGraph::historyBuffer(const rhi::BufferDesc& desc) {
    rhi::BufferDesc withClear = desc;
    withClear.usage |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    PoolEntry* entry = acquireEntry(desc.name, ResourceKind::HistoryCurrent, ResourceType::Buffer);
    if (entry == nullptr) {
        return {};
    }
    const bool consecutive = entry->lastFrame != kNever && entry->lastFrame + 1 == m_frameNumber;
    entry->current = 1 - entry->current;
    Version& current = entry->versions[entry->current];
    Version& previous = entry->versions[1 - entry->current];
    if (!prepareBuffer(current, withClear) || !prepareBuffer(previous, withClear)) {
        return {};
    }
    if (!consecutive) {
        previous.state.contentsValid = false;
    }
    entry->lastFrame = m_frameNumber;
    const bool previousValid = previous.state.contentsValid;
    const BufferRef previousRef{declare(
        {.name = desc.name + " (previous)", .type = ResourceType::Buffer, .kind = ResourceKind::HistoryPrevious},
        &previous)};
    const BufferRef currentRef{
        declare({.name = desc.name, .type = ResourceType::Buffer, .kind = ResourceKind::HistoryCurrent}, &current)};
    return {.previous = previousRef, .current = currentRef, .previousValid = previousValid};
}

ImageRef RenderGraph::importImage(const ImportedImage& image) {
    const uint32_t index = declare(
        {
            .name = image.name,
            .type = ResourceType::Image,
            .kind = ResourceKind::Imported,
            .imageUsage = image.usage,
            .initial = image.initial,
            .finalUsage = image.finalUsage,
            .bytes = rhi::imageBytes(image.format, image.extent, 1),
        },
        nullptr);
    m_declared[index].imported = rhi::Image{
        .desc = {.name = image.name, .format = image.format, .extent = image.extent, .usage = image.usage},
        .image = image.image,
        .view = image.view,
    };
    return {index};
}

BufferRef RenderGraph::importBuffer(rhi::BufferHandle handle) {
    if (m_mode == GraphMode::Sizing) {
        return {declare({.name = "import", .type = ResourceType::Buffer, .kind = ResourceKind::Imported}, nullptr)};
    }
    const rhi::Buffer* buffer = m_resources.findBuffer(handle);
    if (buffer == nullptr) {
        m_declarationErrors.emplace_back("importBuffer: the handle is null or stale");
        return {};
    }
    auto [iterator, inserted] =
        m_trackedBuffers.try_emplace(trackingKey(handle.index(), handle.generation()),
                                     Tracked<rhi::BufferHandle>{.handle = handle, .lastFrame = kNever});
    Tracked<rhi::BufferHandle>& tracked = iterator->second;
    if (tracked.lastFrame == m_frameNumber) {
        return {tracked.declared};
    }
    if (inserted) {
        tracked.state.contentsValid = buffer->desc.memory != rhi::MemoryUsage::GpuOnly;
    }
    tracked.lastFrame = m_frameNumber;
    const uint32_t index = declare(
        {
            .name = buffer->desc.name,
            .type = ResourceType::Buffer,
            .kind = ResourceKind::Imported,
            .bufferUsage = buffer->desc.usage,
            .initial = tracked.state,
            .bytes = buffer->desc.size,
        },
        nullptr);
    m_declared[index].tracked = &tracked.state;
    m_declared[index].externalBuffer = handle;
    tracked.declared = index;
    return {index};
}

ImageRef RenderGraph::importImage(rhi::ImageHandle handle) {
    if (m_mode == GraphMode::Sizing) {
        return {declare({.name = "import", .type = ResourceType::Image, .kind = ResourceKind::Imported}, nullptr)};
    }
    const rhi::Image* image = m_resources.findImage(handle);
    if (image == nullptr) {
        m_declarationErrors.emplace_back("importImage: the handle is null or stale");
        return {};
    }
    auto [iterator, inserted] =
        m_trackedImages.try_emplace(trackingKey(handle.index(), handle.generation()),
                                    Tracked<rhi::ImageHandle>{.handle = handle, .lastFrame = kNever});
    Tracked<rhi::ImageHandle>& tracked = iterator->second;
    if (tracked.lastFrame == m_frameNumber) {
        return {tracked.declared};
    }
    tracked.lastFrame = m_frameNumber;
    const rhi::ImageDesc& desc = image->desc;
    const uint32_t index = declare(
        {
            .name = desc.name,
            .type = ResourceType::Image,
            .kind = ResourceKind::Imported,
            .imageUsage = desc.usage,
            .initial = tracked.state,
            .bytes = rhi::imageBytes(desc.format, desc.extent, desc.mipLevels),
        },
        nullptr);
    m_declared[index].tracked = &tracked.state;
    m_declared[index].externalImage = handle;
    tracked.declared = index;
    return {index};
}

void RenderGraph::releasePersistent(std::string_view name) {
    const auto found = m_pool.find(std::string(name));
    if (found != m_pool.end() && found->second.kind == ResourceKind::Persistent) {
        found->second.released = true;
    }
}

void RenderGraph::markOutput(ImageRef image) {
    VCPT_ASSERT(image.index < m_declared.size());
    m_declared[image.index].decl.output = true;
}

void RenderGraph::markOutput(BufferRef buffer) {
    VCPT_ASSERT(buffer.index < m_declared.size());
    m_declared[buffer.index].decl.output = true;
}

void RenderGraph::addPass(std::string name, std::vector<Access> accesses, RecordFunction record) {
    if (m_mode == GraphMode::Sizing) {
        return;
    }
    m_passes.push_back(Pass{.name = std::move(name), .accesses = std::move(accesses), .record = std::move(record)});
}

const rhi::Image& RenderGraph::image(ImageRef ref) const {
    VCPT_ASSERT(ref.index < m_declared.size());
    const Declared& declared = m_declared[ref.index];
    VCPT_ASSERT(declared.decl.type == ResourceType::Image);
    if (m_mode == GraphMode::Sizing) {
        return m_placeholderImage;
    }
    if (declared.version != nullptr) {
        return m_resources.image(declared.version->image);
    }
    return declared.tracked != nullptr ? m_resources.image(declared.externalImage) : declared.imported;
}

const rhi::Buffer& RenderGraph::buffer(BufferRef ref) const {
    VCPT_ASSERT(ref.index < m_declared.size());
    const Declared& declared = m_declared[ref.index];
    VCPT_ASSERT(declared.decl.type == ResourceType::Buffer);
    if (m_mode == GraphMode::Sizing) {
        return m_placeholderBuffer;
    }
    if (declared.version != nullptr) {
        return m_resources.buffer(declared.version->buffer);
    }
    VCPT_ASSERT(declared.tracked != nullptr);
    return m_resources.buffer(declared.externalBuffer);
}

std::vector<ResourceFootprint> RenderGraph::footprint() const {
    std::vector<ResourceFootprint> resources;
    resources.reserve(m_pool.size());
    for (const auto& [name, entry] : m_pool) {
        const bool history = entry.kind == ResourceKind::HistoryCurrent;
        resources.push_back({.name = name,
                             .type = entry.type,
                             .kind = entry.kind,
                             .image = entry.versions[0].imageDesc,
                             .buffer = entry.versions[0].bufferDesc,
                             .versions = history ? 2U : 1U,
                             .declared = m_mode == GraphMode::Execute && entry.lastFrame == m_frameNumber});
    }
    return resources;
}

Result<std::vector<ResourceFootprint>> RenderGraph::takeSizing() {
    VCPT_ASSERT(m_mode == GraphMode::Sizing);
    std::vector<ResourceFootprint> resources = footprint();
    std::vector<std::string> errors = std::exchange(m_declarationErrors, {});
    m_declared.clear();
    m_passes.clear();
    m_pool.clear();
    ++m_frameNumber;
    if (!errors.empty()) {
        return makeError("render graph (sizing): {}", join(errors, "\n"));
    }
    return resources;
}

uint64_t RenderGraph::releaseUnmatched(std::span<const ResourceFootprint> next) {
    VCPT_ASSERT(m_mode == GraphMode::Execute);
    std::unordered_map<std::string_view, const ResourceFootprint*> declared;
    declared.reserve(next.size());
    for (const ResourceFootprint& resource : next) {
        declared.emplace(resource.name, &resource);
    }
    const std::vector<ResourceFootprint> live = footprint();
    uint64_t released = 0;
    for (const ResourceFootprint& resource : live) {
        const auto found = declared.find(resource.name);
        if (resource.declared || (found == declared.end() ? resource.kind == ResourceKind::Persistent
                                                          : sameFootprint(resource, *found->second))) {
            continue;
        }
        const auto entry = m_pool.find(resource.name);
        for (Version& version : entry->second.versions) {
            destroyVersion(version);
        }
        m_pool.erase(entry);
        released += resource.bytes();
    }
    return released;
}

Result<> RenderGraph::execute(const rhi::Frame& frame) {
    VCPT_ASSERT(m_mode == GraphMode::Execute);
    Result<> result = compileAndRecord(frame);
    // Whatever happened, the next frame starts with no declarations.
    m_declared.clear();
    m_passes.clear();
    m_declarationErrors.clear();
    collectUnused();
    ++m_frameNumber;
    return result;
}

namespace {

// Whether some pass's global barrier in compiled positions (from, to] orders the source stage and access before the
// destination's. Buffer barriers are global memory barriers here, so one covers every buffer.
bool barrierCovers(const CompiledGraph& compiled, size_t from, size_t to, VkPipelineStageFlags2 srcStages,
                   VkAccessFlags2 srcAccess, VkPipelineStageFlags2 dstStages, VkAccessFlags2 dstAccess) {
    const auto stages = [](VkPipelineStageFlags2 have, VkPipelineStageFlags2 need) {
        return (have & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0 || (have & need) != 0;
    };
    const auto access = [](VkAccessFlags2 have, VkAccessFlags2 need, VkAccessFlags2 generic) {
        return (have & generic) != 0 || (have & need) != 0;
    };
    for (size_t position = from + 1; position <= to && position < compiled.passes.size(); ++position) {
        const std::optional<GlobalBarrier>& global = compiled.passes[position].barriers.global;
        if (global && stages(global->srcStages, srcStages) &&
            access(global->srcAccess, srcAccess, VK_ACCESS_2_MEMORY_WRITE_BIT) &&
            stages(global->dstStages, dstStages) && access(global->dstAccess, dstAccess, VK_ACCESS_2_MEMORY_READ_BIT)) {
            return true;
        }
    }
    return false;
}

// Whether some pass's barriers in compiled positions (from, to] order the source stages before the destination's: an
// execution dependency, which any barrier's stages give, an image's included.
bool executionCovers(const CompiledGraph& compiled, size_t from, size_t to, VkPipelineStageFlags2 srcStages,
                     VkPipelineStageFlags2 dstStages) {
    const auto stages = [](VkPipelineStageFlags2 have, VkPipelineStageFlags2 need) {
        return (have & VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT) != 0 || (have & need) != 0;
    };
    for (size_t position = from + 1; position <= to && position < compiled.passes.size(); ++position) {
        const BarrierBatch& batch = compiled.passes[position].barriers;
        if (batch.global && stages(batch.global->srcStages, srcStages) && stages(batch.global->dstStages, dstStages)) {
            return true;
        }
        for (const ImageBarrier& image : batch.images) {
            if (stages(image.srcStages, srcStages) && stages(image.dstStages, dstStages)) {
                return true;
            }
        }
    }
    return false;
}

constexpr VkAccessFlags2 kShaderReads =
    VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

} // namespace

std::function<void(std::span<const std::byte>)> RenderGraph::addressCheck(const AddressFrame& frame, size_t position,
                                                                          std::vector<std::string>& violations) const {
    const Pass& pass = m_passes[frame.compiled->passes[position].index];
    // The pass's own buffers: an address into one is fine if the pass declared it for a shader stage.
    std::vector<std::pair<const AddressFrame::Range*, bool>> own;
    for (const Access& access : pass.accesses) {
        for (const AddressFrame::Range& range : frame.buffers) {
            if (range.resource == access.resource) {
                own.emplace_back(&range,
                                 (usageInfo(access.usage).stages & VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) != 0);
            }
        }
    }
    return [this, &frame, &violations, own = std::move(own), position,
            passName = std::string_view(pass.name)](std::span<const std::byte> params) {
        const auto report = [&](std::string message) {
            if (std::ranges::find(violations, message) == violations.end()) {
                violations.push_back(std::move(message));
            }
        };
        for (size_t offset = 0; offset + sizeof(uint64_t) <= params.size(); offset += sizeof(uint64_t)) {
            uint64_t word = 0;
            std::memcpy(&word, params.data() + offset, sizeof(word));
            if (word == 0) {
                continue;
            }
            const auto inside = [word](const AddressFrame::Range& range) {
                return word >= range.begin && word < range.end;
            };
            bool declared = false;
            bool shader = false;
            for (const auto& [range, forShader] : own) {
                if (inside(*range)) {
                    declared = true;
                    shader = shader || forShader;
                }
            }
            if (declared) {
                if (!shader) {
                    report(std::format("pass '{}': params at byte {} point into a buffer it declares for no shader "
                                       "stage",
                                       passName, offset));
                }
                continue;
            }
            // Undeclared: harmless to read only if barriers the frame records anyway make the frame's declared writes
            // before it visible to it, and keep the declared writes after it from starting before it (a write
            // through an undeclared pointer can't be told from a read, and isn't looked for). A buffer no pass
            // declares this frame has no such neighbors.
            const auto found = std::ranges::find_if(frame.buffers, inside);
            if (found == frame.buffers.end()) {
                continue;
            }
            const std::vector<std::pair<size_t, Usage>>& uses = frame.uses[found->resource];
            for (const auto& [at, usage] : uses) {
                const UsageInfo& info = usageInfo(usage);
                if (at < position && info.writes() &&
                    !barrierCovers(*frame.compiled, at, position, info.stages, info.writeAccess,
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, kShaderReads)) {
                    report(std::format("pass '{}': params at byte {} point into '{}', which it doesn't declare, and "
                                       "no barrier orders it after pass '{}' writes it",
                                       passName, offset, found->name, m_passes[frame.compiled->passes[at].index].name));
                }
                if (at > position && info.writes() &&
                    !executionCovers(*frame.compiled, position, at, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                     info.stages)) {
                    report(std::format("pass '{}': params at byte {} point into '{}', which it doesn't declare, and "
                                       "no barrier keeps pass '{}' from writing it first",
                                       passName, offset, found->name, m_passes[frame.compiled->passes[at].index].name));
                }
            }
        }
    };
}

Result<> RenderGraph::compileAndRecord(const rhi::Frame& frame) {
    if (!m_declarationErrors.empty()) {
        return makeError("render graph: {}", join(m_declarationErrors, "\n"));
    }

    GraphDecl graph;
    graph.resources.reserve(m_declared.size());
    for (const Declared& declared : m_declared) {
        graph.resources.push_back(declared.decl);
    }
    graph.passes.reserve(m_passes.size());
    for (const Pass& pass : m_passes) {
        graph.passes.push_back(PassDecl{.name = pass.name, .accesses = pass.accesses});
    }
    auto compiled = compileGraph(graph, m_syncMode, m_poison);
    if (!compiled) {
        return std::unexpected(compiled.error());
    }

    rhi::CommandList commands(frame.commandBuffer, m_pipelines, m_bindless, *frame.transient);
    PassContext context(*this, commands);
    // After a pass fails, the remaining passes' commands are skipped but every barrier is still recorded, so the
    // states carried into the next frame match what the command buffer does.
    Result<> outcome;
    // setCheckAddresses's frame: in conservative mode every pass waits for all earlier work, so nothing to find.
    std::vector<std::string> violations;
    std::optional<AddressFrame> addresses;
    if (m_checkAddresses && m_syncMode == SyncMode::Precise) {
        addresses.emplace();
        addresses->compiled = &*compiled;
        addresses->uses.resize(m_declared.size());
        for (uint32_t index = 0; index < m_declared.size(); ++index) {
            if (m_declared[index].decl.type == ResourceType::Buffer) {
                const rhi::Buffer& declared = buffer(BufferRef{index});
                addresses->buffers.push_back({.begin = declared.address,
                                              .end = declared.address + declared.desc.size,
                                              .resource = index,
                                              .name = declared.desc.name});
            }
        }
        for (size_t position = 0; position < compiled->passes.size(); ++position) {
            const CompiledPass& compiledPass = compiled->passes[position];
            if (compiledPass.kind == CompiledPass::Kind::Declared) {
                for (const Access& access : m_passes[compiledPass.index].accesses) {
                    addresses->uses[access.resource].emplace_back(position, access.usage);
                }
            }
        }
    }
    for (size_t position = 0; position < compiled->passes.size(); ++position) {
        const CompiledPass& pass = compiled->passes[position];
        recordBarriers(commands, pass.barriers);
        if (pass.kind == CompiledPass::Kind::ClearHistory) {
            const Declared& declared = m_declared[pass.index];
            if (declared.decl.type == ResourceType::Image) {
                commands.clearImage(image(ImageRef{pass.index}), VkClearColorValue{});
            } else {
                commands.fillBuffer(buffer(BufferRef{pass.index}), 0);
            }
            continue;
        }
        if (pass.kind == CompiledPass::Kind::Poison) {
            const Declared& declared = m_declared[pass.index];
            if (declared.decl.type == ResourceType::Image) {
                VkClearColorValue nan{};
                nan.uint32[0] = nan.uint32[1] = nan.uint32[2] = nan.uint32[3] = kPoisonWord;
                commands.clearImage(image(ImageRef{pass.index}), nan);
            } else {
                commands.fillBuffer(buffer(BufferRef{pass.index}), kPoisonWord);
            }
            continue;
        }
        Pass& declaredPass = m_passes[pass.index];
        if (!outcome) {
            continue;
        }
        commands.setParamsCheck(addresses ? addressCheck(*addresses, position, violations)
                                          : std::function<void(std::span<const std::byte>)>{});
        const rhi::ScopedCommandLabel label(commands.handle(), declaredPass.name);
        std::optional<uint32_t> timed;
        if (frame.timer != nullptr) {
            timed = frame.timer->begin(commands.handle(), declaredPass.name,
                                       declaredPassBytes(graph, graph.passes[pass.index]), m_renderPixels);
        }
        if (auto recorded = declaredPass.record(context); !recorded) {
            outcome = makeError("pass '{}': {}", declaredPass.name, recorded.error().message);
        }
        if (timed.has_value()) {
            frame.timer->end(commands.handle(), *timed);
        }
    }
    recordBarriers(commands, compiled->finalBarriers);
    for (std::string& violation : violations) {
        if (m_reportedAddresses.insert(violation).second) {
            log::warning("render graph: {}", violation);
        }
    }

    for (size_t index = 0; index < m_declared.size(); ++index) {
        if (Version* version = m_declared[index].version; version != nullptr) {
            version->state = compiled->finalStates[index];
        }
        if (ResourceState* tracked = m_declared[index].tracked; tracked != nullptr) {
            *tracked = compiled->finalStates[index];
        }
    }
    return outcome;
}

void RenderGraph::recordBarriers(rhi::CommandList& commands, const BarrierBatch& batch) const {
    std::vector<VkMemoryBarrier2> memory;
    if (batch.global.has_value()) {
        memory.push_back(VkMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            .srcStageMask = batch.global->srcStages,
            .srcAccessMask = batch.global->srcAccess,
            .dstStageMask = batch.global->dstStages,
            .dstAccessMask = batch.global->dstAccess,
        });
    }
    std::vector<VkImageMemoryBarrier2> images;
    images.reserve(batch.images.size());
    for (const ImageBarrier& barrier : batch.images) {
        images.push_back(VkImageMemoryBarrier2{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = barrier.srcStages,
            .srcAccessMask = barrier.srcAccess,
            .dstStageMask = barrier.dstStages,
            .dstAccessMask = barrier.dstAccess,
            .oldLayout = barrier.oldLayout,
            .newLayout = barrier.newLayout,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = image(ImageRef{barrier.resource}).image,
            .subresourceRange =
                {
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .levelCount = VK_REMAINING_MIP_LEVELS,
                    .layerCount = VK_REMAINING_ARRAY_LAYERS,
                },
        });
    }
    commands.pipelineBarrier(memory, images);
}

// Transient and history resources that this frame didn't declare are freed (their destruction waits for the frames
// that used them), and so are released persistent ones. Other persistent resources stay. Tracked imports are forgotten
// once their owner destroys them.
void RenderGraph::collectUnused() {
    std::erase_if(m_trackedBuffers,
                  [this](const auto& item) { return m_resources.findBuffer(item.second.handle) == nullptr; });
    std::erase_if(m_trackedImages,
                  [this](const auto& item) { return m_resources.findImage(item.second.handle) == nullptr; });
    std::erase_if(m_pool, [this](auto& item) {
        PoolEntry& entry = item.second;
        if ((entry.kind == ResourceKind::Persistent && !entry.released) || entry.lastFrame == m_frameNumber) {
            return false;
        }
        for (Version& version : entry.versions) {
            destroyVersion(version);
        }
        return true;
    });
}

} // namespace vcpt::graph
