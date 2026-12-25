#include "graph/GraphCompiler.h"

#include "core/Strings.h"

#include <algorithm>
#include <format>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vcpt::graph {

namespace {

constexpr VkPipelineStageFlags2 kNoStages = VK_PIPELINE_STAGE_2_NONE;
constexpr VkAccessFlags2 kNoAccess = VK_ACCESS_2_NONE;
constexpr VkPipelineStageFlags2 kAllCommands = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
constexpr VkAccessFlags2 kAllMemory = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

// One pass's uses of one resource, merged into a single use.
struct MergedUse {
    uint32_t resource = 0;
    VkPipelineStageFlags2 stages = kNoStages;
    VkAccessFlags2 access = kNoAccess;
    VkAccessFlags2 writeAccess = kNoAccess;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t usages = 0; // usageBit() of every usage merged in
    Usage firstUsage = Usage::ComputeRead;
    bool readsContents = false;
    bool scratchOnly = false; // every merged usage is scratch: the write leaves nothing behind

    bool reads() const { return readsContents; }
    bool writes() const { return writeAccess != 0; }
};

MergedUse toUse(uint32_t resource, Usage usage) {
    const UsageInfo& info = usageInfo(usage);
    return MergedUse{
        .resource = resource,
        .stages = info.stages,
        .access = info.access,
        .writeAccess = info.writeAccess,
        .layout = info.layout,
        .usages = usageBit(usage),
        .firstUsage = usage,
        .readsContents = info.reads(),
        .scratchOnly = info.scratch,
    };
}

// What the compiler knows about one resource as it walks the passes.
struct Tracker {
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags2 writeStages = kNoStages; // the last write (or read-only layout transition)
    VkAccessFlags2 writeAccess = kNoAccess;        // the last write's access, not yet made available
    VkPipelineStageFlags2 readStages = kNoStages;  // every read since the last write
    uint32_t visibleUsages = 0;                    // read usages the last write is already visible to
    bool contentsValid = false;
    bool poisoned = false; // filled with kPoisonWord this frame: a later write keeps the layout, not discarding it
    bool written = false;  // this frame
    bool read = false;     // this frame
};

class Compiler {
public:
    Compiler(const GraphDecl& graph, SyncMode mode, bool poison) : m_graph(graph), m_mode(mode), m_poison(poison) {}

    Result<CompiledGraph> run() {
        initTrackers();
        insertHistoryClears();
        if (m_poison) {
            insertPoison();
        }
        for (uint32_t index = 0; index < m_graph.passes.size(); ++index) {
            compilePass(index);
        }
        compileFinalUsages();
        checkFrameEnd();

        if (!m_errors.empty()) {
            return makeError("render graph: {} problem(s):\n{}", m_errors.size(), join(m_errors, "\n"));
        }
        for (const Tracker& tracker : m_trackers) {
            m_result.finalStates.push_back(ResourceState{
                .layout = tracker.layout,
                .stages = tracker.writeStages | tracker.readStages,
                .writeAccess = tracker.writeAccess,
                .contentsValid = tracker.contentsValid,
            });
        }
        return std::move(m_result);
    }

private:
    template <typename... Args>
    void error(std::format_string<Args...> format, Args&&... args) {
        m_errors.push_back(std::format(format, std::forward<Args>(args)...));
    }

    const std::string& nameOf(uint32_t resource) const { return m_graph.resources[resource].name; }

    void initTrackers() {
        m_trackers.reserve(m_graph.resources.size());
        for (const ResourceDecl& decl : m_graph.resources) {
            // A transient's contents never survive a frame, and a history resource's current version is about to be
            // overwritten, so both start out as nothing worth reading.
            const bool carriesContents =
                decl.kind != ResourceKind::Transient && decl.kind != ResourceKind::HistoryCurrent;
            m_trackers.push_back(Tracker{
                .layout = decl.initial.layout,
                .writeStages = decl.initial.stages,
                .writeAccess = decl.initial.writeAccess,
                .contentsValid = carriesContents && decl.initial.contentsValid,
            });
            if (decl.finalUsage.has_value() && decl.kind != ResourceKind::Imported) {
                error("'{}' has a final usage, but only imported resources have one", decl.name);
            }
        }
    }

    // A history resource's previous version that doesn't hold a frame yet (first frame, resize) is cleared to zero
    // before any pass reads it.
    void insertHistoryClears() {
        for (uint32_t resource = 0; resource < m_graph.resources.size(); ++resource) {
            const ResourceDecl& decl = m_graph.resources[resource];
            if (decl.kind != ResourceKind::HistoryPrevious || m_trackers[resource].contentsValid ||
                !isAccessed(resource)) {
                continue;
            }
            if (!hasCreationFlags(decl, Usage::TransferDst)) {
                error("history resource '{}' needs TRANSFER_DST usage so the graph can clear it before its first frame",
                      decl.name);
                continue;
            }
            CompiledPass clear{.kind = CompiledPass::Kind::ClearHistory, .index = resource};
            apply(toUse(resource, Usage::TransferDst), clear.barriers);
            finishBatch(clear.barriers);
            m_result.passes.push_back(std::move(clear));
        }
    }

    // Fills each resource that holds nothing this frame with kPoisonWord before its first access (compileGraph's
    // `poison`). The fill's barriers are derived like a pass's, but it leaves the tracker's validity as it was.
    void insertPoison() {
        for (uint32_t resource = 0; resource < m_graph.resources.size(); ++resource) {
            const ResourceDecl& decl = m_graph.resources[resource];
            const bool holdsNothing = decl.kind == ResourceKind::Transient ||
                                      decl.kind == ResourceKind::HistoryCurrent ||
                                      (decl.kind == ResourceKind::Persistent && !m_trackers[resource].contentsValid);
            if (!holdsNothing || !isAccessed(resource) || !hasCreationFlags(decl, Usage::TransferDst)) {
                continue;
            }
            Tracker& tracker = m_trackers[resource];
            const bool contentsValid = tracker.contentsValid;
            const bool written = tracker.written;
            CompiledPass fill{.kind = CompiledPass::Kind::Poison, .index = resource};
            apply(toUse(resource, Usage::TransferDst), fill.barriers);
            finishBatch(fill.barriers);
            m_result.passes.push_back(std::move(fill));
            tracker.contentsValid = contentsValid;
            tracker.written = written;
            tracker.poisoned = true;
        }
    }

    bool isAccessed(uint32_t resource) const {
        return std::ranges::any_of(m_graph.passes, [resource](const PassDecl& pass) {
            return std::ranges::any_of(pass.accesses,
                                       [resource](const Access& access) { return access.resource == resource; });
        });
    }

    static bool hasCreationFlags(const ResourceDecl& decl, Usage usage) {
        const UsageInfo& info = usageInfo(usage);
        if (decl.type == ResourceType::Image) {
            return (decl.imageUsage & info.imageUsage) == info.imageUsage;
        }
        return (decl.bufferUsage & info.bufferUsage) == info.bufferUsage;
    }

    // Checks one access on its own; false means it can't take part in barrier derivation.
    bool checkAccess(const PassDecl& pass, const Access& access) {
        if (access.resource >= m_graph.resources.size()) {
            error("pass '{}' uses resource index {}, but the graph has {} resources", pass.name, access.resource,
                  m_graph.resources.size());
            return false;
        }
        const ResourceDecl& decl = m_graph.resources[access.resource];
        const UsageInfo& info = usageInfo(access.usage);
        if (!info.inPasses) {
            error("pass '{}' uses '{}' as {}, which is only valid as an imported image's final usage", pass.name,
                  decl.name, info.name);
            return false;
        }
        const bool isImage = decl.type == ResourceType::Image;
        if (isImage ? !info.onImages() : !info.onBuffers) {
            error("pass '{}' uses {} '{}' as {}, which isn't valid on {}s", pass.name, isImage ? "image" : "buffer",
                  decl.name, info.name, isImage ? "image" : "buffer");
            return false;
        }
        if (!hasCreationFlags(decl, access.usage)) {
            error("pass '{}' uses '{}' as {}, but it was created without the usage flags that needs ({:#x})", pass.name,
                  decl.name, info.name, isImage ? info.imageUsage : info.bufferUsage);
            return false;
        }
        if (decl.kind == ResourceKind::HistoryPrevious && info.writes()) {
            error("pass '{}' writes '{}', the previous frame's version of a history resource, which is read-only",
                  pass.name, decl.name);
            return false;
        }
        return true;
    }

    // Merges the pass's accesses per resource, in order of first appearance.
    std::vector<MergedUse> mergeAccesses(const PassDecl& pass) {
        std::vector<MergedUse> uses;
        for (const Access& access : pass.accesses) {
            if (!checkAccess(pass, access)) {
                continue;
            }
            const MergedUse use = toUse(access.resource, access.usage);
            const auto existing =
                std::ranges::find_if(uses, [&](const MergedUse& merged) { return merged.resource == access.resource; });
            if (existing == uses.end()) {
                uses.push_back(use);
                continue;
            }
            if (m_graph.resources[access.resource].type == ResourceType::Image && existing->layout != use.layout) {
                error("pass '{}' uses '{}' as both {} and {}, which need different layouts", pass.name,
                      nameOf(access.resource), usageInfo(existing->firstUsage).name, usageInfo(access.usage).name);
                continue;
            }
            existing->stages |= use.stages;
            existing->access |= use.access;
            existing->writeAccess |= use.writeAccess;
            existing->usages |= use.usages;
            existing->readsContents = existing->readsContents || use.readsContents;
            existing->scratchOnly = existing->scratchOnly && use.scratchOnly;
        }
        return uses;
    }

    void compilePass(uint32_t index) {
        const PassDecl& pass = m_graph.passes[index];
        CompiledPass compiled{.kind = CompiledPass::Kind::Declared, .index = index};
        for (const MergedUse& use : mergeAccesses(pass)) {
            if (use.reads() && !m_trackers[use.resource].contentsValid) {
                error("pass '{}' reads '{}' ({}) before anything writes it", pass.name, nameOf(use.resource),
                      usageInfo(use.firstUsage).name);
            }
            apply(use, compiled.barriers);
        }
        finishBatch(compiled.barriers);
        m_result.passes.push_back(std::move(compiled));
    }

    // Moves imported resources to the usage their owner needs after the frame.
    void compileFinalUsages() {
        for (uint32_t resource = 0; resource < m_graph.resources.size(); ++resource) {
            const ResourceDecl& decl = m_graph.resources[resource];
            if (decl.kind != ResourceKind::Imported || !decl.finalUsage.has_value()) {
                continue;
            }
            const UsageInfo& info = usageInfo(*decl.finalUsage);
            const bool isImage = decl.type == ResourceType::Image;
            if (isImage ? !info.onImages() : !info.onBuffers) {
                error("'{}' has final usage {}, which isn't valid on {}s", decl.name, info.name,
                      isImage ? "image" : "buffer");
                continue;
            }
            if (!info.writes() && !m_trackers[resource].contentsValid) {
                error("'{}' reaches its final usage {} without being written", decl.name, info.name);
            }
            apply(toUse(resource, *decl.finalUsage), m_result.finalBarriers);
        }
        finishBatch(m_result.finalBarriers);
    }

    void checkFrameEnd() {
        for (uint32_t resource = 0; resource < m_graph.resources.size(); ++resource) {
            const ResourceDecl& decl = m_graph.resources[resource];
            const Tracker& tracker = m_trackers[resource];
            if (decl.kind == ResourceKind::Transient && tracker.written && !tracker.read && !decl.output) {
                error("transient '{}' is written and never read (mark it as an output if something outside the graph "
                      "reads it)",
                      decl.name);
            }
            if (decl.kind == ResourceKind::HistoryCurrent && !tracker.written) {
                error("history resource '{}' isn't written this frame, so next frame would read a stale version",
                      decl.name);
            }
        }
    }

    // Derives the barrier one use needs and records the use in the resource's tracker.
    void apply(const MergedUse& use, BarrierBatch& batch) {
        const ResourceDecl& decl = m_graph.resources[use.resource];
        Tracker& tracker = m_trackers[use.resource];
        const bool isImage = decl.type == ResourceType::Image;
        // Writing over contents nobody may read lets the old layout be UNDEFINED, which discards them.
        const bool discard = !tracker.contentsValid && !tracker.poisoned;
        const bool layoutChange = isImage && (tracker.layout != use.layout || discard);

        VkPipelineStageFlags2 srcStages = kNoStages;
        VkAccessFlags2 srcAccess = kNoAccess;
        if (use.writes() || layoutChange) {
            // WAR and WAW, and layout transitions, which are writes: wait for the last write and every read since.
            srcStages = tracker.writeStages | tracker.readStages;
            srcAccess = tracker.writeAccess;
        } else if ((use.usages & ~tracker.visibleUsages) != 0) {
            // RAW: make the last write visible to this usage.
            srcStages = tracker.writeStages;
            srcAccess = tracker.writeAccess;
        }
        const bool dependency = srcStages != kNoStages || srcAccess != kNoAccess;

        if (isImage) {
            if (layoutChange || dependency) {
                batch.images.push_back(ImageBarrier{
                    .resource = use.resource,
                    .srcStages = srcStages,
                    .srcAccess = srcAccess,
                    .dstStages = use.stages,
                    .dstAccess = use.access,
                    .oldLayout = discard ? VK_IMAGE_LAYOUT_UNDEFINED : tracker.layout,
                    .newLayout = use.layout,
                });
            }
        } else if (dependency) {
            GlobalBarrier& global = batch.global ? *batch.global : batch.global.emplace();
            global.srcStages |= srcStages;
            global.srcAccess |= srcAccess;
            global.dstStages |= use.stages;
            global.dstAccess |= use.access;
        }

        if (use.writes()) {
            tracker.writeStages = use.stages;
            tracker.writeAccess = use.writeAccess;
            tracker.readStages = kNoStages;
            tracker.visibleUsages = 0;
            // Scratch writes still order later accesses (the stages above), but leave no contents to read.
            tracker.contentsValid = !use.scratchOnly;
            tracker.written = tracker.written || !use.scratchOnly;
        } else if (layoutChange) {
            // A read-only layout transition: later accesses chain after it at this use's stages. The barrier made the
            // last write available, so nothing is left to flush.
            tracker.writeStages = use.stages;
            tracker.writeAccess = kNoAccess;
            tracker.readStages = use.stages;
            tracker.visibleUsages = use.usages;
        } else {
            tracker.readStages |= use.stages;
            tracker.visibleUsages |= use.usages;
        }
        if (use.reads()) {
            tracker.read = true;
        }
        if (isImage) {
            tracker.layout = use.layout;
        }
    }

    // Conservative mode: one full memory barrier, and every layout transition at ALL_COMMANDS. Barriers that only
    // carried a dependency are covered by the full barrier.
    void finishBatch(BarrierBatch& batch) const {
        if (m_mode != SyncMode::Conservative) {
            return;
        }
        batch.global = GlobalBarrier{
            .srcStages = kAllCommands,
            .srcAccess = kAllMemory,
            .dstStages = kAllCommands,
            .dstAccess = kAllMemory,
        };
        std::erase_if(batch.images, [](const ImageBarrier& barrier) { return barrier.oldLayout == barrier.newLayout; });
        for (ImageBarrier& barrier : batch.images) {
            barrier.srcStages = kAllCommands;
            barrier.srcAccess = kAllMemory;
            barrier.dstStages = kAllCommands;
            barrier.dstAccess = kAllMemory;
        }
    }

    const GraphDecl& m_graph;
    SyncMode m_mode;
    bool m_poison = false;
    std::vector<Tracker> m_trackers;
    std::vector<std::string> m_errors;
    CompiledGraph m_result;
};

} // namespace

Result<CompiledGraph> compileGraph(const GraphDecl& graph, SyncMode mode, bool poison) {
    return Compiler(graph, mode, poison).run();
}

uint64_t declaredPassBytes(const GraphDecl& graph, const PassDecl& pass) {
    uint64_t total = 0;
    for (const Access& access : pass.accesses) {
        if (access.resource >= graph.resources.size() || access.usage == Usage::HostRead) {
            continue;
        }
        const UsageInfo& info = usageInfo(access.usage);
        const uint64_t passes = (info.reads() ? 1U : 0U) + (info.writes() ? 1U : 0U);
        total += passes * graph.resources[access.resource].bytes;
    }
    return total;
}

} // namespace vcpt::graph
