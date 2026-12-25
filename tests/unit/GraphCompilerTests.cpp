#include "graph/GraphCompiler.h"
#include "graph/RenderGraph.h"
#include "graph/Usage.h"

#include <doctest/doctest.h>

#include <cstdint>
#include <format>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

// Readable failure messages for barrier comparisons.
namespace doctest {

template <>
struct StringMaker<vcpt::graph::ImageBarrier> {
    static String convert(const vcpt::graph::ImageBarrier& b) {
        return std::format("ImageBarrier{{resource {}, src {:#x}/{:#x}, dst {:#x}/{:#x}, layout {} -> {}}}", b.resource,
                           b.srcStages, b.srcAccess, b.dstStages, b.dstAccess, static_cast<int>(b.oldLayout),
                           static_cast<int>(b.newLayout))
            .c_str();
    }
};

template <>
struct StringMaker<vcpt::graph::GlobalBarrier> {
    static String convert(const vcpt::graph::GlobalBarrier& b) {
        return std::format("GlobalBarrier{{src {:#x}/{:#x}, dst {:#x}/{:#x}}}", b.srcStages, b.srcAccess, b.dstStages,
                           b.dstAccess)
            .c_str();
    }
};

} // namespace doctest

using namespace vcpt::graph;

namespace {

constexpr VkImageUsageFlags kAllImageUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                             VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                             VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
constexpr VkBufferUsageFlags kAllBufferUsage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
                                               VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                                               VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                                               VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;

constexpr VkPipelineStageFlags2 kNoStages = VK_PIPELINE_STAGE_2_NONE;
constexpr VkPipelineStageFlags2 kCompute = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
constexpr VkPipelineStageFlags2 kTransfer = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
constexpr VkPipelineStageFlags2 kColorOutput = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
constexpr VkPipelineStageFlags2 kAllCommands = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
constexpr VkAccessFlags2 kNoAccess = VK_ACCESS_2_NONE;
constexpr VkAccessFlags2 kStorageRead = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
constexpr VkAccessFlags2 kStorageWrite = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
constexpr VkAccessFlags2 kSampledRead = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
constexpr VkAccessFlags2 kAllMemory = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

constexpr VkImageLayout kUndefined = VK_IMAGE_LAYOUT_UNDEFINED;
constexpr VkImageLayout kGeneral = VK_IMAGE_LAYOUT_GENERAL;
constexpr VkImageLayout kShaderReadOnly = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

// Builds a GraphDecl one resource and pass at a time. Resources get every usage flag unless a test narrows them.
class GraphBuilder {
public:
    uint32_t image(std::string name, ResourceKind kind = ResourceKind::Transient, ResourceState initial = {}) {
        return add(ResourceDecl{
            .name = std::move(name),
            .type = ResourceType::Image,
            .kind = kind,
            .imageUsage = kAllImageUsage,
            .initial = initial,
        });
    }

    uint32_t buffer(std::string name, ResourceKind kind = ResourceKind::Transient, ResourceState initial = {}) {
        return add(ResourceDecl{
            .name = std::move(name),
            .type = ResourceType::Buffer,
            .kind = kind,
            .bufferUsage = kAllBufferUsage,
            .initial = initial,
        });
    }

    ResourceDecl& resource(uint32_t index) { return m_decl.resources[index]; }

    GraphBuilder& pass(std::string name, std::vector<Access> accesses) {
        m_decl.passes.push_back(PassDecl{.name = std::move(name), .accesses = std::move(accesses)});
        return *this;
    }

    CompiledGraph compile(SyncMode mode = SyncMode::Precise) const {
        auto compiled = compileGraph(m_decl, mode);
        if (!compiled) {
            FAIL(compiled.error().message);
        }
        return std::move(*compiled);
    }

    const GraphDecl& decl() const { return m_decl; }

    std::string compileError() const {
        auto compiled = compileGraph(m_decl, SyncMode::Precise);
        REQUIRE_FALSE(compiled.has_value());
        return compiled.error().message;
    }

private:
    uint32_t add(ResourceDecl decl) {
        m_decl.resources.push_back(std::move(decl));
        return static_cast<uint32_t>(m_decl.resources.size() - 1);
    }

    GraphDecl m_decl;
};

Access use(uint32_t resource, Usage usage) {
    return {.resource = resource, .usage = usage};
}

bool mentions(const std::string& message, const std::string& text) {
    return message.find(text) != std::string::npos;
}

} // namespace

TEST_CASE("the usage table has one consistent row per usage") {
    for (size_t index = 0; index < kUsageCount; ++index) {
        const auto usage = static_cast<Usage>(index);
        const UsageInfo& info = usageInfo(usage);
        INFO(info.name);
        CHECK_FALSE(info.name.empty());
        CHECK((info.writeAccess & ~info.access) == 0);
        CHECK((info.onImages() || info.onBuffers));
        if (info.onImages() && info.inPasses) {
            CHECK(info.imageUsage != 0);
        }
        if (info.inPasses) {
            CHECK(info.stages != kNoStages);
            CHECK((info.reads() || info.writes()));
        }
    }
}

TEST_CASE("a read after a write in the same layout makes the write visible") {
    GraphBuilder graph;
    const uint32_t image = graph.image("image");
    graph.pass("write", {use(image, Usage::ComputeWrite)}).pass("read", {use(image, Usage::ComputeRead)});
    const CompiledGraph compiled = graph.compile();

    REQUIRE(compiled.passes.size() == 2);
    // The first use of a transient discards it.
    REQUIRE(compiled.passes[0].barriers.images.size() == 1);
    CHECK(compiled.passes[0].barriers.images[0] == ImageBarrier{.resource = image,
                                                                .srcStages = kNoStages,
                                                                .srcAccess = kNoAccess,
                                                                .dstStages = kCompute,
                                                                .dstAccess = kStorageWrite,
                                                                .oldLayout = kUndefined,
                                                                .newLayout = kGeneral});
    REQUIRE(compiled.passes[1].barriers.images.size() == 1);
    CHECK(compiled.passes[1].barriers.images[0] == ImageBarrier{.resource = image,
                                                                .srcStages = kCompute,
                                                                .srcAccess = kStorageWrite,
                                                                .dstStages = kCompute,
                                                                .dstAccess = kStorageRead,
                                                                .oldLayout = kGeneral,
                                                                .newLayout = kGeneral});
    CHECK_FALSE(compiled.passes[1].barriers.global.has_value());
}

TEST_CASE("a second read with the same usage needs no barrier") {
    GraphBuilder graph;
    const uint32_t image = graph.image("image");
    graph.pass("write", {use(image, Usage::ComputeWrite)})
        .pass("read 1", {use(image, Usage::ComputeSampled)})
        .pass("read 2", {use(image, Usage::ComputeSampled)});
    const CompiledGraph compiled = graph.compile();
    REQUIRE(compiled.passes.size() == 3);
    CHECK_FALSE(compiled.passes[1].barriers.empty());
    CHECK(compiled.passes[2].barriers.empty());
}

TEST_CASE("a read in a new layout transitions the image after the write") {
    GraphBuilder graph;
    const uint32_t image = graph.image("image");
    graph.pass("write", {use(image, Usage::ComputeWrite)}).pass("sample", {use(image, Usage::ComputeSampled)});
    const CompiledGraph compiled = graph.compile();
    REQUIRE(compiled.passes[1].barriers.images.size() == 1);
    CHECK(compiled.passes[1].barriers.images[0] == ImageBarrier{.resource = image,
                                                                .srcStages = kCompute,
                                                                .srcAccess = kStorageWrite,
                                                                .dstStages = kCompute,
                                                                .dstAccess = kSampledRead,
                                                                .oldLayout = kGeneral,
                                                                .newLayout = kShaderReadOnly});
}

TEST_CASE("a write after reads waits for the reads (WAR)") {
    GraphBuilder graph;
    const uint32_t image = graph.image("image");
    graph.pass("write", {use(image, Usage::ComputeWrite)})
        .pass("sample", {use(image, Usage::ComputeSampled)})
        .pass("overwrite", {use(image, Usage::ComputeWrite)});
    const CompiledGraph compiled = graph.compile();
    REQUIRE(compiled.passes[2].barriers.images.size() == 1);
    // The read-only transition already made the first write available, so only an execution dependency remains.
    CHECK(compiled.passes[2].barriers.images[0] == ImageBarrier{.resource = image,
                                                                .srcStages = kCompute,
                                                                .srcAccess = kNoAccess,
                                                                .dstStages = kCompute,
                                                                .dstAccess = kStorageWrite,
                                                                .oldLayout = kShaderReadOnly,
                                                                .newLayout = kGeneral});
}

TEST_CASE("buffer hazards use one global memory barrier") {
    GraphBuilder graph;
    const uint32_t buffer = graph.buffer("buffer");
    graph.pass("write 1", {use(buffer, Usage::ComputeWrite)})
        .pass("write 2", {use(buffer, Usage::ComputeWrite)})
        .pass("read", {use(buffer, Usage::ComputeRead)})
        .pass("copy over", {use(buffer, Usage::TransferDst)})
        .pass("copy out", {use(buffer, Usage::TransferSrc)});
    const CompiledGraph compiled = graph.compile();
    REQUIRE(compiled.passes.size() == 5);

    // Nothing touched the buffer before its first write.
    CHECK(compiled.passes[0].barriers.empty());
    // WAW.
    REQUIRE(compiled.passes[1].barriers.global.has_value());
    CHECK(*compiled.passes[1].barriers.global ==
          GlobalBarrier{
              .srcStages = kCompute, .srcAccess = kStorageWrite, .dstStages = kCompute, .dstAccess = kStorageWrite});
    // RAW.
    REQUIRE(compiled.passes[2].barriers.global.has_value());
    CHECK(*compiled.passes[2].barriers.global ==
          GlobalBarrier{
              .srcStages = kCompute, .srcAccess = kStorageWrite, .dstStages = kCompute, .dstAccess = kStorageRead});
    // WAR, also covering the last write.
    REQUIRE(compiled.passes[3].barriers.global.has_value());
    CHECK(*compiled.passes[3].barriers.global == GlobalBarrier{.srcStages = kCompute,
                                                               .srcAccess = kStorageWrite,
                                                               .dstStages = kTransfer,
                                                               .dstAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT});
    for (const CompiledPass& pass : compiled.passes) {
        CHECK(pass.barriers.images.empty());
    }
}

TEST_CASE("a write waits for reads at stages other than the last write's") {
    GraphBuilder graph;
    const uint32_t buffer = graph.buffer("buffer");
    graph.pass("upload", {use(buffer, Usage::TransferDst)})
        .pass("read", {use(buffer, Usage::ComputeRead)})
        .pass("upload again", {use(buffer, Usage::TransferDst)})
        .pass("copy out", {use(buffer, Usage::TransferSrc)});
    const CompiledGraph compiled = graph.compile();
    REQUIRE(compiled.passes[2].barriers.global.has_value());
    // The compute read must finish before the second upload overwrites the buffer.
    CHECK(*compiled.passes[2].barriers.global == GlobalBarrier{.srcStages = kTransfer | kCompute,
                                                               .srcAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                                               .dstStages = kTransfer,
                                                               .dstAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT});
}

TEST_CASE("all barriers before a pass go into one batch") {
    GraphBuilder graph;
    const uint32_t a = graph.image("a");
    const uint32_t b = graph.image("b");
    const uint32_t c = graph.buffer("c");
    const uint32_t d = graph.buffer("d");
    graph.pass("write", {use(a, Usage::ComputeWrite), use(b, Usage::ComputeWrite), use(c, Usage::ComputeWrite)})
        .pass("copy", {use(d, Usage::TransferDst)})
        .pass("read", {use(a, Usage::ComputeSampled), use(b, Usage::ComputeRead), use(c, Usage::ComputeRead),
                       use(d, Usage::ComputeRead)});
    const CompiledGraph compiled = graph.compile();
    const BarrierBatch& batch = compiled.passes[2].barriers;
    REQUIRE(batch.images.size() == 2);
    CHECK(batch.images[0].resource == a);
    CHECK(batch.images[1].resource == b);
    REQUIRE(batch.global.has_value());
    CHECK(*batch.global == GlobalBarrier{.srcStages = kCompute | kTransfer,
                                         .srcAccess = kStorageWrite | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                         .dstStages = kCompute,
                                         .dstAccess = kStorageRead});
}

TEST_CASE("one pass's uses of a resource merge when their layouts agree") {
    GraphBuilder graph;
    const uint32_t image = graph.image("image");
    graph.pass("write", {use(image, Usage::ComputeWrite)})
        .pass("update", {use(image, Usage::ComputeRead), use(image, Usage::ComputeWrite)})
        .pass("read", {use(image, Usage::ComputeRead)});
    const CompiledGraph compiled = graph.compile();
    REQUIRE(compiled.passes[1].barriers.images.size() == 1);
    CHECK(compiled.passes[1].barriers.images[0].dstAccess == (kStorageRead | kStorageWrite));
}

TEST_CASE("a transient's first write discards it after last frame's use") {
    GraphBuilder graph;
    const uint32_t image = graph.image(
        "image", ResourceKind::Transient,
        ResourceState{.layout = kShaderReadOnly, .stages = kCompute, .writeAccess = kNoAccess, .contentsValid = true});
    graph.pass("write", {use(image, Usage::ComputeWrite)}).pass("read", {use(image, Usage::ComputeSampled)});
    const CompiledGraph compiled = graph.compile();
    REQUIRE(compiled.passes[0].barriers.images.size() == 1);
    CHECK(compiled.passes[0].barriers.images[0] == ImageBarrier{.resource = image,
                                                                .srcStages = kCompute,
                                                                .srcAccess = kNoAccess,
                                                                .dstStages = kCompute,
                                                                .dstAccess = kStorageWrite,
                                                                .oldLayout = kUndefined,
                                                                .newLayout = kGeneral});
}

TEST_CASE("conservative mode puts a full barrier before every pass") {
    GraphBuilder graph;
    const uint32_t image = graph.image("image");
    graph.pass("write", {use(image, Usage::ComputeWrite)})
        .pass("read", {use(image, Usage::ComputeRead)})
        .pass("sample", {use(image, Usage::ComputeSampled)});
    const CompiledGraph compiled = graph.compile(SyncMode::Conservative);
    const GlobalBarrier full{
        .srcStages = kAllCommands, .srcAccess = kAllMemory, .dstStages = kAllCommands, .dstAccess = kAllMemory};
    REQUIRE(compiled.passes.size() == 3);
    for (const CompiledPass& pass : compiled.passes) {
        REQUIRE(pass.barriers.global.has_value());
        CHECK(*pass.barriers.global == full);
    }
    // Layout transitions stay, at ALL_COMMANDS; a same-layout barrier is covered by the full one.
    REQUIRE(compiled.passes[0].barriers.images.size() == 1);
    CHECK(compiled.passes[0].barriers.images[0] == ImageBarrier{.resource = image,
                                                                .srcStages = kAllCommands,
                                                                .srcAccess = kAllMemory,
                                                                .dstStages = kAllCommands,
                                                                .dstAccess = kAllMemory,
                                                                .oldLayout = kUndefined,
                                                                .newLayout = kGeneral});
    CHECK(compiled.passes[1].barriers.images.empty());
    REQUIRE(compiled.passes[2].barriers.images.size() == 1);
    CHECK(compiled.passes[2].barriers.images[0].oldLayout == kGeneral);
    CHECK(compiled.passes[2].barriers.images[0].newLayout == kShaderReadOnly);
}

TEST_CASE("the swapchain is imported, transitioned through its passes and handed to presentation") {
    GraphBuilder graph;
    const uint32_t display = graph.image("display");
    const uint32_t swapchain = graph.image("swapchain", ResourceKind::Imported,
                                           ResourceState{.layout = kUndefined,
                                                         .stages = kAllCommands, // the acquire semaphore's wait stage
                                                         .writeAccess = kNoAccess,
                                                         .contentsValid = false});
    graph.resource(swapchain).imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    graph.resource(swapchain).finalUsage = Usage::Present;
    graph.pass("pattern", {use(display, Usage::ComputeWrite)})
        .pass("blit", {use(display, Usage::TransferSrc), use(swapchain, Usage::TransferDst)})
        .pass("ui", {use(swapchain, Usage::ColorAttachment)});
    const CompiledGraph compiled = graph.compile();

    const std::vector<ImageBarrier>& blit = compiled.passes[1].barriers.images;
    REQUIRE(blit.size() == 2);
    CHECK(blit[0] == ImageBarrier{.resource = display,
                                  .srcStages = kCompute,
                                  .srcAccess = kStorageWrite,
                                  .dstStages = kTransfer,
                                  .dstAccess = VK_ACCESS_2_TRANSFER_READ_BIT,
                                  .oldLayout = kGeneral,
                                  .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL});
    CHECK(blit[1] == ImageBarrier{.resource = swapchain,
                                  .srcStages = kAllCommands,
                                  .srcAccess = kNoAccess,
                                  .dstStages = kTransfer,
                                  .dstAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                  .oldLayout = kUndefined,
                                  .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});

    const std::vector<ImageBarrier>& ui = compiled.passes[2].barriers.images;
    REQUIRE(ui.size() == 1);
    CHECK(ui[0] ==
          ImageBarrier{.resource = swapchain,
                       .srcStages = kTransfer,
                       .srcAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       .dstStages = kColorOutput,
                       .dstAccess = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                       .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                       .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL});

    REQUIRE(compiled.finalBarriers.images.size() == 1);
    CHECK(compiled.finalBarriers.images[0] == ImageBarrier{.resource = swapchain,
                                                           .srcStages = kColorOutput,
                                                           .srcAccess = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                                                           .dstStages = kNoStages,
                                                           .dstAccess = kNoAccess,
                                                           .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                                           .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR});
}

TEST_CASE("a history resource's previous version is cleared before its first frame") {
    GraphBuilder graph;
    const uint32_t previous = graph.image("history (previous)", ResourceKind::HistoryPrevious);
    const uint32_t current = graph.image("history (current)", ResourceKind::HistoryCurrent);
    graph.pass("temporal", {use(previous, Usage::ComputeSampled), use(current, Usage::ComputeWrite)});
    const CompiledGraph compiled = graph.compile();

    REQUIRE(compiled.passes.size() == 2);
    CHECK(compiled.passes[0].kind == CompiledPass::Kind::ClearHistory);
    CHECK(compiled.passes[0].index == previous);
    REQUIRE(compiled.passes[0].barriers.images.size() == 1);
    CHECK(compiled.passes[0].barriers.images[0] == ImageBarrier{.resource = previous,
                                                                .srcStages = kNoStages,
                                                                .srcAccess = kNoAccess,
                                                                .dstStages = kTransfer,
                                                                .dstAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                                                .oldLayout = kUndefined,
                                                                .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL});

    CHECK(compiled.passes[1].kind == CompiledPass::Kind::Declared);
    const std::vector<ImageBarrier>& temporal = compiled.passes[1].barriers.images;
    REQUIRE(temporal.size() == 2);
    CHECK(temporal[0] == ImageBarrier{.resource = previous,
                                      .srcStages = kTransfer,
                                      .srcAccess = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                      .dstStages = kCompute,
                                      .dstAccess = kSampledRead,
                                      .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      .newLayout = kShaderReadOnly});
    CHECK(temporal[1].oldLayout == kUndefined);
}

// The debug poison: a transient is filled with kPoisonWord before its first access, and the first write keeps the
// poison's layout instead of discarding it, so pixels the pass doesn't write still read NaN.
TEST_CASE("poison fills a transient before its first write and keeps its contents") {
    GraphBuilder graph;
    const uint32_t image = graph.image("partly written");
    graph.pass("write", {use(image, Usage::ComputeWrite)});
    graph.pass("read", {use(image, Usage::ComputeRead)});
    auto compiled = compileGraph(graph.decl(), SyncMode::Precise, true);
    REQUIRE(compiled.has_value());
    REQUIRE(compiled->passes.size() == 3);
    CHECK(compiled->passes[0].kind == CompiledPass::Kind::Poison);
    CHECK(compiled->passes[0].index == image);
    CHECK(compiled->passes[1].kind == CompiledPass::Kind::Declared);
    const std::vector<ImageBarrier>& write = compiled->passes[1].barriers.images;
    REQUIRE(write.size() == 1);
    CHECK(write[0].oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    CHECK(write[0].srcStages == kTransfer);
    CHECK(write[0].srcAccess == VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

TEST_CASE("poison is no write: reading contents nothing wrote is still an error") {
    GraphBuilder graph;
    const uint32_t image = graph.image("lonely");
    graph.pass("read", {use(image, Usage::ComputeRead)});
    auto compiled = compileGraph(graph.decl(), SyncMode::Precise, true);
    REQUIRE_FALSE(compiled.has_value());
    CHECK(mentions(compiled.error().message, "pass 'read' reads 'lonely' (ComputeRead) before anything writes it"));
}

TEST_CASE("poison leaves persistent contents that carry over alone") {
    GraphBuilder graph;
    const uint32_t kept = graph.buffer("kept", ResourceKind::Persistent, ResourceState{.contentsValid = true});
    graph.pass("read", {use(kept, Usage::ComputeRead)});
    auto compiled = compileGraph(graph.decl(), SyncMode::Precise, true);
    REQUIRE(compiled.has_value());
    REQUIRE(compiled->passes.size() == 1);
    CHECK(compiled->passes[0].kind == CompiledPass::Kind::Declared);
}

TEST_CASE("next frame reads the version this frame wrote") {
    // Frame N: write the current version.
    GraphBuilder frameN;
    const uint32_t previousN = frameN.image("previous", ResourceKind::HistoryPrevious);
    const uint32_t currentN = frameN.image("current", ResourceKind::HistoryCurrent);
    frameN.pass("temporal", {use(previousN, Usage::ComputeSampled), use(currentN, Usage::ComputeWrite)});
    const CompiledGraph compiledN = frameN.compile();
    const ResourceState written = compiledN.finalStates[currentN];
    CHECK(written.contentsValid);
    CHECK(written.layout == kGeneral);
    CHECK(written.stages == kCompute);
    CHECK(written.writeAccess == kStorageWrite);

    // Frame N + 1: that physical resource is now the previous version, and it's read without a clear.
    GraphBuilder frameN1;
    const uint32_t previous = frameN1.image("previous", ResourceKind::HistoryPrevious, written);
    const uint32_t current = frameN1.image("current", ResourceKind::HistoryCurrent, compiledN.finalStates[previousN]);
    frameN1.pass("temporal", {use(previous, Usage::ComputeSampled), use(current, Usage::ComputeWrite)});
    const CompiledGraph compiled = frameN1.compile();
    REQUIRE(compiled.passes.size() == 1);
    CHECK(compiled.passes[0].kind == CompiledPass::Kind::Declared);
    REQUIRE(compiled.passes[0].barriers.images.size() == 2);
    CHECK(compiled.passes[0].barriers.images[0] == ImageBarrier{.resource = previous,
                                                                .srcStages = kCompute,
                                                                .srcAccess = kStorageWrite,
                                                                .dstStages = kCompute,
                                                                .dstAccess = kSampledRead,
                                                                .oldLayout = kGeneral,
                                                                .newLayout = kShaderReadOnly});
    // The current version overwrites last frame's previous version once its read is done.
    CHECK(compiled.passes[0].barriers.images[1] == ImageBarrier{.resource = current,
                                                                .srcStages = kCompute,
                                                                .srcAccess = kNoAccess,
                                                                .dstStages = kCompute,
                                                                .dstAccess = kStorageWrite,
                                                                .oldLayout = kUndefined,
                                                                .newLayout = kGeneral});
}

TEST_CASE("acceleration structure builds and host readbacks get their own stages") {
    GraphBuilder graph;
    const uint32_t tlas = graph.buffer("tlas", ResourceKind::Persistent);
    const uint32_t result = graph.buffer("result");
    graph.pass("build", {use(tlas, Usage::AccelStructBuild)})
        .pass("trace", {use(tlas, Usage::AccelStructRead), use(result, Usage::ComputeWrite)})
        .pass("readback", {use(result, Usage::HostRead)});
    const CompiledGraph compiled = graph.compile();

    REQUIRE(compiled.passes[1].barriers.global.has_value());
    CHECK(*compiled.passes[1].barriers.global ==
          GlobalBarrier{.srcStages = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                        .srcAccess = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                        .dstStages = kCompute,
                        .dstAccess = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR});
    REQUIRE(compiled.passes[2].barriers.global.has_value());
    CHECK(*compiled.passes[2].barriers.global == GlobalBarrier{.srcStages = kCompute,
                                                               .srcAccess = kStorageWrite,
                                                               .dstStages = VK_PIPELINE_STAGE_2_HOST_BIT,
                                                               .dstAccess = VK_ACCESS_2_HOST_READ_BIT});
    CHECK(compiled.finalStates[tlas].contentsValid);
}

TEST_CASE("dispatch arguments a compute pass writes are visible to the indirect dispatch that reads them") {
    GraphBuilder graph;
    const uint32_t arguments = graph.buffer("arguments");
    const uint32_t result = graph.buffer("result");
    graph.pass("write arguments", {use(arguments, Usage::ComputeWrite)})
        .pass("dispatch", {use(arguments, Usage::IndirectRead), use(result, Usage::ComputeWrite)})
        .pass("readback", {use(result, Usage::HostRead)});
    const CompiledGraph compiled = graph.compile();

    REQUIRE(compiled.passes[1].barriers.global.has_value());
    CHECK(*compiled.passes[1].barriers.global == GlobalBarrier{.srcStages = kCompute,
                                                               .srcAccess = kStorageWrite,
                                                               .dstStages = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                                                               .dstAccess = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT});
}

TEST_CASE("a BLAS build, its compaction and a TLAS build chain through the build stage") {
    constexpr VkPipelineStageFlags2 kBuild = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    constexpr VkAccessFlags2 kAsWrite = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    constexpr VkAccessFlags2 kAsRead = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    GraphBuilder graph;
    const uint32_t vertices = graph.buffer("vertices", ResourceKind::Imported, {.contentsValid = true});
    const uint32_t blas = graph.buffer("blas", ResourceKind::Imported);
    const uint32_t compacted = graph.buffer("compacted blas", ResourceKind::Imported);
    const uint32_t instances = graph.buffer("instances");
    const uint32_t tlas = graph.buffer("tlas", ResourceKind::Imported);
    const uint32_t scratch = graph.buffer("scratch");
    graph
        .pass("build blas", {use(vertices, Usage::AccelStructBuildInput), use(scratch, Usage::AccelStructScratch),
                             use(blas, Usage::AccelStructBuild)})
        .pass("compact", {use(blas, Usage::AccelStructBuildRead), use(compacted, Usage::AccelStructBuild)})
        .pass("write instances", {use(instances, Usage::ComputeWrite)})
        .pass("build tlas", {use(instances, Usage::AccelStructBuildInput), use(compacted, Usage::AccelStructBuildRead),
                             use(scratch, Usage::AccelStructScratch), use(tlas, Usage::AccelStructBuild)});
    const CompiledGraph compiled = graph.compile();

    // The copy reads what the build wrote.
    REQUIRE(compiled.passes[1].barriers.global.has_value());
    const GlobalBarrier beforeCopy = compiled.passes[1].barriers.global.value_or(GlobalBarrier{});
    CHECK(beforeCopy.srcStages == kBuild);
    CHECK(beforeCopy.srcAccess == kAsWrite);
    CHECK(beforeCopy.dstAccess == kAsRead);
    // The TLAS build waits for the instance writes (as build input) and for the scratch's last use (WAW).
    REQUIRE(compiled.passes[3].barriers.global.has_value());
    const GlobalBarrier& beforeTlas = *compiled.passes[3].barriers.global;
    CHECK((beforeTlas.srcStages & kCompute) != 0);
    CHECK((beforeTlas.srcStages & kBuild) != 0);
    CHECK((beforeTlas.srcAccess & kStorageWrite) != 0);
    CHECK((beforeTlas.dstAccess & VK_ACCESS_2_SHADER_READ_BIT) != 0);
    // Scratch is written and never read, which isn't an error, and its contents don't outlive the build.
    CHECK_FALSE(compiled.finalStates[scratch].contentsValid);
    CHECK(compiled.finalStates[tlas].contentsValid);
}

TEST_CASE("scratch contents can't be read after the build, and updates read the old structure") {
    SUBCASE("scratch") {
        GraphBuilder graph;
        const uint32_t scratch = graph.buffer("scratch");
        const uint32_t blas = graph.buffer("blas", ResourceKind::Persistent);
        graph.pass("build", {use(scratch, Usage::AccelStructScratch), use(blas, Usage::AccelStructBuild)})
            .pass("peek", {use(scratch, Usage::ComputeRead)});
        CHECK(mentions(graph.compileError(), "reads 'scratch'"));
    }
    SUBCASE("update") {
        GraphBuilder graph;
        const uint32_t scratch = graph.buffer("scratch");
        const uint32_t blas = graph.buffer("never built", ResourceKind::Persistent);
        graph.pass("refit", {use(scratch, Usage::AccelStructScratch), use(blas, Usage::AccelStructUpdate)});
        CHECK(mentions(graph.compileError(), "reads 'never built' (AccelStructUpdate)"));
    }
}

TEST_CASE("reading contents nothing wrote is an error") {
    SUBCASE("transient") {
        GraphBuilder graph;
        const uint32_t image = graph.image("lonely");
        graph.pass("read", {use(image, Usage::ComputeRead)});
        const std::string message = graph.compileError();
        CHECK(mentions(message, "pass 'read' reads 'lonely' (ComputeRead) before anything writes it"));
    }
    SUBCASE("persistent that was never written") {
        GraphBuilder graph;
        const uint32_t buffer = graph.buffer("cache", ResourceKind::Persistent);
        graph.pass("query", {use(buffer, Usage::ComputeRead)});
        CHECK(mentions(graph.compileError(), "reads 'cache'"));
    }
    SUBCASE("read-write counts as a read") {
        GraphBuilder graph;
        const uint32_t image = graph.image("accumulator");
        graph.pass("accumulate", {use(image, Usage::ComputeReadWrite)});
        CHECK(mentions(graph.compileError(), "reads 'accumulator'"));
    }
    SUBCASE("a swapchain presented without being written") {
        GraphBuilder graph;
        const uint32_t swapchain = graph.image("swapchain", ResourceKind::Imported);
        graph.resource(swapchain).finalUsage = Usage::Present;
        CHECK(mentions(graph.compileError(), "'swapchain' reaches its final usage Present without being written"));
    }
}

TEST_CASE("a transient written and never read is an error unless it's an output") {
    GraphBuilder graph;
    const uint32_t image = graph.image("unused");
    graph.pass("write", {use(image, Usage::ComputeWrite)});
    CHECK(mentions(graph.compileError(), "transient 'unused' is written and never read"));

    graph.resource(image).output = true;
    graph.compile();
}

TEST_CASE("one resource in two layouts in one pass is an error") {
    GraphBuilder graph;
    const uint32_t image = graph.image("image");
    graph.pass("write", {use(image, Usage::ComputeWrite)})
        .pass("feedback", {use(image, Usage::ComputeSampled), use(image, Usage::ComputeWrite)});
    CHECK(
        mentions(graph.compileError(),
                 "pass 'feedback' uses 'image' as both ComputeSampled and ComputeWrite, which need different layouts"));
}

TEST_CASE("a usage the resource can't take is an error") {
    SUBCASE("missing creation flags") {
        GraphBuilder graph;
        const uint32_t image = graph.image("sampled only");
        graph.resource(image).imageUsage = VK_IMAGE_USAGE_SAMPLED_BIT;
        graph.pass("write", {use(image, Usage::ComputeWrite)});
        CHECK(mentions(graph.compileError(), "uses 'sampled only' as ComputeWrite, but it was created without"));
    }
    SUBCASE("a buffer-only usage on an image") {
        GraphBuilder graph;
        const uint32_t image = graph.image("image");
        graph.pass("readback", {use(image, Usage::HostRead)});
        CHECK(mentions(graph.compileError(), "uses image 'image' as HostRead, which isn't valid on images"));
    }
    SUBCASE("an image-only usage on a buffer") {
        GraphBuilder graph;
        const uint32_t buffer = graph.buffer("buffer");
        graph.pass("ui", {use(buffer, Usage::ColorAttachment)});
        CHECK(mentions(graph.compileError(), "uses buffer 'buffer' as ColorAttachment, which isn't valid on buffers"));
    }
    SUBCASE("Present inside a pass") {
        GraphBuilder graph;
        const uint32_t image = graph.image("image");
        graph.pass("present", {use(image, Usage::Present)});
        CHECK(mentions(graph.compileError(), "only valid as an imported image's final usage"));
    }
    SUBCASE("an index past the end") {
        GraphBuilder graph;
        graph.pass("stray", {use(7, Usage::ComputeRead)});
        CHECK(mentions(graph.compileError(), "pass 'stray' uses resource index 7, but the graph has 0 resources"));
    }
    SUBCASE("a final usage on a resource the graph owns") {
        GraphBuilder graph;
        const uint32_t image = graph.image("image");
        graph.resource(image).finalUsage = Usage::Present;
        CHECK(mentions(graph.compileError(), "only imported resources have one"));
    }
}

TEST_CASE("history resources are read-only last frame and must be written this frame") {
    SUBCASE("writing the previous version") {
        GraphBuilder graph;
        const uint32_t previous = graph.image("previous", ResourceKind::HistoryPrevious);
        const uint32_t current = graph.image("current", ResourceKind::HistoryCurrent);
        graph.pass("bad", {use(previous, Usage::ComputeWrite), use(current, Usage::ComputeWrite)});
        CHECK(mentions(graph.compileError(), "pass 'bad' writes 'previous', the previous frame's version"));
    }
    SUBCASE("leaving the current version unwritten") {
        GraphBuilder graph;
        graph.image("current", ResourceKind::HistoryCurrent);
        CHECK(mentions(graph.compileError(), "history resource 'current' isn't written this frame"));
    }
    SUBCASE("a previous version that can't be cleared") {
        GraphBuilder graph;
        const uint32_t previous = graph.image("previous", ResourceKind::HistoryPrevious);
        graph.resource(previous).imageUsage = VK_IMAGE_USAGE_SAMPLED_BIT;
        graph.pass("read", {use(previous, Usage::ComputeSampled)});
        CHECK(mentions(graph.compileError(), "needs TRANSFER_DST usage"));
    }
}

TEST_CASE("every problem in a graph is reported") {
    GraphBuilder graph;
    const uint32_t a = graph.image("a");
    const uint32_t b = graph.image("b");
    graph.pass("first", {use(a, Usage::ComputeRead)}).pass("second", {use(b, Usage::ComputeWrite)});
    const std::string message = graph.compileError();
    CHECK(mentions(message, "2 problem(s)"));
    CHECK(mentions(message, "reads 'a'"));
    CHECK(mentions(message, "transient 'b' is written and never read"));
}

TEST_CASE("each pass declares the bytes it moves: reads and writes once each, host reads not at all") {
    GraphBuilder graph;
    const uint32_t image = graph.image("image");
    const uint32_t buffer = graph.buffer("buffer");
    graph.resource(image).bytes = 1000;
    graph.resource(buffer).bytes = 200;
    graph.pass("write", {use(image, Usage::ComputeWrite)})
        .pass("update", {use(image, Usage::ComputeReadWrite)})
        .pass("copy", {use(image, Usage::TransferSrc), use(buffer, Usage::TransferDst)})
        .pass("read and write", {use(image, Usage::ComputeRead), use(image, Usage::ComputeWrite)})
        .pass("readback", {use(buffer, Usage::HostRead)});
    const GraphDecl& decl = graph.decl();
    CHECK(declaredPassBytes(decl, decl.passes[0]) == 1000);
    CHECK(declaredPassBytes(decl, decl.passes[1]) == 2000);
    CHECK(declaredPassBytes(decl, decl.passes[2]) == 1200);
    CHECK(declaredPassBytes(decl, decl.passes[3]) == 2000);
    CHECK(declaredPassBytes(decl, decl.passes[4]) == 0);
}

// The video memory check's arithmetic (decision 0231): what a frame keeps, frees and adds against the graph's
// resources. A history pair counts twice, a persistent resource the frame doesn't declare stays, and one the frame
// being built declared already is kept as it is.
TEST_CASE("a memory projection splits the graph's resources into kept, freeable and added") {
    const auto image = [](const char* name, uint32_t side, ResourceKind kind = ResourceKind::Transient) {
        return ResourceFootprint{
            .name = name,
            .type = ResourceType::Image,
            .kind = kind,
            .image = {.name = name, .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {.width = side, .height = side}},
            .versions = kind == ResourceKind::HistoryCurrent ? 2U : 1U};
    };
    const auto buffer = [](const char* name, uint64_t size, ResourceKind kind = ResourceKind::Transient) {
        return ResourceFootprint{.name = name,
                                 .type = ResourceType::Buffer,
                                 .kind = kind,
                                 .buffer = {.name = name, .size = size},
                                 .versions = kind == ResourceKind::HistoryCurrent ? 2U : 1U};
    };
    CHECK(image("a", 16).bytes() == 16 * 16 * 8);
    CHECK(image("a", 16, ResourceKind::HistoryCurrent).bytes() == 2 * 16 * 16 * 8);

    ResourceFootprint scratch = buffer("scene scratch", 1000);
    scratch.declared = true;
    const std::vector<ResourceFootprint> live = {
        image("same", 16),                                  // kept
        image("resized", 16, ResourceKind::HistoryCurrent), // freeable: the frame declares it at 32
        buffer("cache", 4096, ResourceKind::Persistent),    // kept: persistent, not declared
        buffer("gone", 512),                                // freeable: not declared
        scratch,                                            // kept: declared already this frame
    };
    const std::vector<ResourceFootprint> next = {
        image("same", 16),
        image("resized", 32, ResourceKind::HistoryCurrent),
        buffer("new", 100),
    };
    const MemoryProjection projection = projectMemory(live, next);
    CHECK(projection.live == 2048 + 4096 + 4096 + 512 + 1000);
    CHECK(projection.kept == 2048 + 4096 + 1000);
    CHECK(projection.freeable == 4096 + 512);
    CHECK(projection.added == (2 * 32 * 32 * 8) + 100);
}
