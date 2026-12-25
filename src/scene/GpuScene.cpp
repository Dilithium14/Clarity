#include "scene/GpuScene.h"

#include "rhi/CommandList.h"
#include "rhi/Device.h"
#include "rhi/FrameScheduler.h"
#include "rhi/TransientAllocator.h"
#include "scene/AliasTable.h"
#include "scene/ScenePackage.h"
#include "shared/LightBvhRefit.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <format>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>

namespace vcpt::scene {

namespace {

using graph::Usage;
using shared::GpuAliasBin;
using shared::GpuEmitter;
using shared::GpuGeometry;
using shared::GpuInstance;
using shared::GpuLightChange;
using shared::GpuLightGroup;
using shared::GpuMaterial;

// The TLAS instance custom index is 24 bits, and so is the instance index in the primary hit record (decision 0011),
// whose top 8 bits hold a geometry's index within its mesh. The limits apply to the whole set of packages.
constexpr size_t kMaxGeometries = size_t{1} << 24U;
constexpr size_t kMaxInstances = size_t{1} << 24U;
// SceneBindings::mirrorPlanes' longest: each pixel's mirror sample picks among those in reach.
constexpr size_t kMaxMirrorPlanes = 32;

// `count` elements of T in this frame's transient memory, at least one so every address is valid.
template <typename T>
Result<rhi::TransientAllocator::Allocation> allocateTable(rhi::TransientAllocator& transient,
                                                          std::span<const T> values) {
    auto allocation = transient.allocate(std::max<size_t>(values.size(), 1) * sizeof(T));
    if (!allocation) {
        return std::unexpected(allocation.error());
    }
    if (!values.empty()) {
        std::memcpy(allocation->cpu, values.data(), values.size_bytes());
    }
    return allocation;
}

// A light change record (decision 0040) for an instance's emitters: their object-space box carried to world space by
// its transforms (a moved one's by both, covering where its light was and is), with `power` and `flags`. A skinned
// instance's emitters deform in ways the host doesn't follow, so its change reaches anywhere.
// The world box of the object-space box from `lo` to `hi` under both of an instance's transforms (where it was and
// is): its center and half diagonal.
std::pair<float3, float> sweptBox(const ScenePackage::Instance& instance, const float3& lo, const float3& hi) {
    float3 boxMin{INFINITY, INFINITY, INFINITY};
    float3 boxMax{-INFINITY, -INFINITY, -INFINITY};
    for (const float3x4& objectToWorld : {instance.objectToWorld, instance.previousObjectToWorld}) {
        for (uint32_t corner = 0; corner < 8; ++corner) {
            const float3 local{(corner & 1U) != 0 ? hi.x : lo.x, (corner & 2U) != 0 ? hi.y : lo.y,
                               (corner & 4U) != 0 ? hi.z : lo.z};
            const float3 point = transformPoint(objectToWorld, local);
            boxMin = min(boxMin, point);
            boxMax = max(boxMax, point);
        }
    }
    return {0.5F * (boxMin + boxMax), 0.5F * length(boxMax - boxMin)};
}

GpuLightChange instanceLightChange(const ScenePackage::Instance& instance, float power, uint32_t flags) {
    GpuLightChange change{
        .center = {},
        .halfDiagonal = -1.0F,
        .power = power,
        .flags = flags,
        .age = 0,
        .pad1 = 0,
    };
    if (instance.skinned != kNone) {
        return change;
    }
    std::tie(change.center, change.halfDiagonal) =
        sweptBox(instance, instance.emitterBoundsMin, instance.emitterBoundsMax);
    return change;
}

// An occluder record (decision 0097) for an instance whose geometry moved: its mesh's box under both transforms, power
// 0. A skinned instance's is its bind-pose box under them, which its limbs can leave; the influence's multiple of the
// half diagonal covers what they reach in practice (waving_figure's arms).
GpuLightChange occluderChange(const ScenePackage::Instance& instance) {
    GpuLightChange change{
        .center = {},
        .halfDiagonal = 0.0F,
        .power = 0.0F,
        .flags = VCPT_LIGHT_CHANGE_OCCLUDER,
        .age = 0,
        .pad1 = 0,
    };
    std::tie(change.center, change.halfDiagonal) = sweptBox(instance, instance.boundsMin, instance.boundsMax);
    return change;
}

} // namespace

IndexRemap remapIndices(std::span<const PackageSpan> previous, std::span<const PackageSpan> current) {
    IndexRemap remap;
    for (const PackageSpan& before : previous) {
        const auto now = std::ranges::find(current, before.id, &PackageSpan::id);
        const bool kept = now != current.end();
        // A package's emitters are all there or none are (a scene without usable emitters has none).
        const bool emittersKept = kept && now->emitterCount == before.emitterCount;
        for (uint32_t i = 0; i < before.instanceCount; ++i) {
            remap.instances.push_back(kept ? now->firstInstance + i : VCPT_REMOVED_INDEX);
        }
        for (uint32_t i = 0; i < before.emitterCount; ++i) {
            remap.emitters.push_back(emittersKept ? now->firstEmitter + i : VCPT_REMOVED_INDEX);
        }
    }
    return remap;
}

GpuScene::GpuScene(const rhi::Device& device, rhi::ResourceManager& resources, rhi::FrameScheduler& frames,
                   rhi::PipelineLibrary& pipelines)
    : m_device(device)
    , m_resources(resources)
    , m_frames(frames)
    , m_pipelines(pipelines) {}

Result<std::unique_ptr<GpuScene>> GpuScene::create(const rhi::Device& device, rhi::ResourceManager& resources,
                                                   rhi::FrameScheduler& frames, rhi::PipelineLibrary& pipelines) {
    std::unique_ptr<GpuScene> scene(new GpuScene(device, resources, frames, pipelines));
    if (auto tlas = scene->ensureTlasCapacity(1); !tlas) {
        return std::unexpected(tlas.error());
    }
    return scene;
}

Result<std::unique_ptr<GpuScene>> GpuScene::create(const rhi::Device& device, rhi::ResourceManager& resources,
                                                   rhi::FrameScheduler& frames, rhi::PipelineLibrary& pipelines,
                                                   const Package& package) {
    auto scene = create(device, resources, frames, pipelines);
    if (!scene) {
        return std::unexpected(scene.error());
    }
    if (auto added = (*scene)->addPackage(package, {.name = "scene"}); !added) {
        return std::unexpected(added.error());
    }
    return scene;
}

// The packages go with m_packages, after this body: their destructors hand their objects to the resource manager's
// deferred destruction too.
GpuScene::~GpuScene() {
    for (const Staged& upload : m_emitterUploads) {
        m_resources.destroy(upload.staging);
    }
    for (const rhi::BufferHandle buffer : m_retiringBuffers) {
        m_resources.destroy(buffer);
    }
    for (const rhi::AccelerationStructureHandle structure : m_retiringStructures) {
        m_resources.destroy(structure);
    }
    m_resources.destroy(m_tlas);
    m_resources.destroy(m_previousTlas);
    m_resources.destroy(m_emitterTable);
    m_resources.destroy(m_aliasTable);
    m_resources.destroy(m_lightNodes);
    m_resources.destroy(m_lightTrails);
    m_resources.destroy(m_lightRefitOrder);
}

Result<PackageId> GpuScene::addPackage(const Package& package, const PackageDesc& desc) {
    auto created = ScenePackage::create(m_device, m_resources, m_frames, package, desc, m_nextSerial);
    if (!created) {
        return makeError("can't add package '{}': {}", desc.name, created.error().message);
    }
    size_t instances = (*created)->instances().size();
    size_t geometries = (*created)->geometries().size();
    for (const PackageId id : m_order) {
        instances += entry(id).instances().size();
        geometries += entry(id).geometries().size();
    }
    if (instances >= kMaxInstances || geometries >= kMaxGeometries) {
        return makeError("adding package '{}' makes {} instances and {} geometries, beyond the 24-bit indices of the "
                         "TLAS and the hit record",
                         desc.name, instances, geometries);
    }
    if ((*created)->skinned() && m_skinningPipeline.isNull()) {
        auto skinning = m_pipelines.createCompute({.name = "skinning", .shader = {.module = "passes.Skinning"}});
        if (!skinning) {
            return std::unexpected(skinning.error());
        }
        m_skinningPipeline = *skinning;
    }
    if ((*created)->calabiYau() && m_calabiYauPipeline.isNull()) {
        auto calabiYau = m_pipelines.createCompute({.name = "calabi-yau", .shader = {.module = "passes.CalabiYau"}});
        if (!calabiYau) {
            return std::unexpected(calabiYau.error());
        }
        m_calabiYauPipeline = *calabiYau;
    }
    std::vector<uint32_t> groups;
    for (const std::string& group : (*created)->lightGroupNames()) {
        groups.push_back(group.empty() ? 0 : addLightGroup(group));
    }
    (*created)->setSceneLightGroups(std::move(groups));
    ++m_nextSerial;
    const PackageId id = m_packages.insert(std::move(*created));
    m_order.push_back(id);
    ++m_version;
    ++m_packageSetVersion;
    if (auto rebuilt = rebuildEmitters(); !rebuilt) {
        removePackage(id);
        return makeError("can't add package '{}': {}", desc.name, rebuilt.error().message);
    }
    return id;
}

bool GpuScene::removePackage(PackageId id) {
    std::optional<std::unique_ptr<ScenePackage>> removed = m_packages.remove(id);
    if (!removed.has_value()) {
        return false;
    }
    for (std::string& name : (*removed)->persistentResourceNames()) {
        m_releasedResources.push_back(std::move(name));
    }
    // Light the last frame showed goes with it: the next frame lists its emitters as switched off.
    if (const auto span = std::ranges::find(m_declaredSpans, id, &PackageSpan::id);
        span != m_declaredSpans.end() && span->emitterCount > 0) {
        std::vector<GpuLightChange> leaving = packageLightChanges(**removed, true);
        m_packageLightChanges.insert(m_packageLightChanges.end(), leaving.begin(), leaving.end());
    }
    removed.reset();
    std::erase(m_order, id);
    ++m_version;
    ++m_packageSetVersion;
    // Without the removed package's emitters, the rest still have valid weights.
    const Result<> rebuilt = rebuildEmitters();
    VCPT_ASSERT(rebuilt.has_value());
    return true;
}

bool GpuScene::contains(PackageId id) const {
    return m_packages.contains(id);
}

ScenePackage& GpuScene::entry(PackageId id) {
    std::unique_ptr<ScenePackage>* found = m_packages.get(id);
    VCPT_ASSERT(found != nullptr);
    return **found;
}

const ScenePackage& GpuScene::entry(PackageId id) const {
    const std::unique_ptr<ScenePackage>* found = m_packages.get(id);
    VCPT_ASSERT(found != nullptr);
    return **found;
}

const std::string& GpuScene::name(PackageId id) const {
    return entry(id).name();
}

void GpuScene::setAnimation(PackageId id, const AnimationState& state) {
    ScenePackage& target = entry(id);
    if (target.animation() != state) {
        target.setAnimation(state);
        ++m_version;
    }
}

AnimationState GpuScene::animation(PackageId id) const {
    return entry(id).animation();
}

std::span<const Animation> GpuScene::animations(PackageId id) const {
    return entry(id).animations();
}

std::optional<uint32_t> GpuScene::findLightGroup(std::string_view name) const {
    const auto found = std::ranges::find(m_lightGroups, name, &LightGroup::name);
    if (found == m_lightGroups.end()) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(found - m_lightGroups.begin());
}

uint32_t GpuScene::addLightGroup(std::string_view name) {
    if (const std::optional<uint32_t> found = findLightGroup(name)) {
        return *found;
    }
    m_lightGroups.push_back(LightGroup{.name = std::string(name)});
    return static_cast<uint32_t>(m_lightGroups.size() - 1);
}

Result<> GpuScene::setLightGroup(std::string_view name, const float3& multiplier) {
    if (name.empty()) {
        return makeError("the default light group is always 1; only named groups can be set");
    }
    for (size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(multiplier[c]) || !(multiplier[c] >= 0.0F)) {
            return makeError("light group '{}': the multiplier ({}, {}, {}) isn't finite and non-negative", name,
                             multiplier.x, multiplier.y, multiplier.z);
        }
    }
    const uint32_t group = addLightGroup(name);
    if (m_lightGroups[group].multiplier == multiplier) {
        return {};
    }
    m_lightGroups[group].multiplier = multiplier;
    if (std::ranges::find(m_changedLightGroups, group) == m_changedLightGroups.end()) {
        m_changedLightGroups.push_back(group);
    }
    m_lightSelectionStale = true;
    ++m_version;
    return {};
}

// A device buffer and its staging copy of `bytes`, copied by the next frame's emitter upload pass. Tests copy the
// buffers out again.
Result<rhi::BufferHandle> GpuScene::stageBuffer(const char* name, std::span<const std::byte> bytes) {
    auto buffer =
        m_resources.createBuffer({.name = name,
                                  .size = bytes.size(),
                                  .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT});
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    auto staging = m_resources.createBuffer({.name = std::format("{} staging", name),
                                             .size = bytes.size(),
                                             .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             .memory = rhi::MemoryUsage::Upload});
    if (!staging) {
        m_resources.destroy(*buffer);
        return std::unexpected(staging.error());
    }
    const rhi::Buffer& stagingBuffer = m_resources.buffer(*staging);
    std::memcpy(stagingBuffer.mapped, bytes.data(), bytes.size());
    if (auto flushed = m_resources.flush(stagingBuffer); !flushed) {
        m_resources.destroy(*buffer);
        m_resources.destroy(*staging);
        return std::unexpected(flushed.error());
    }
    m_emitterUploads.push_back({.staging = *staging, .buffer = *buffer, .size = bytes.size()});
    return *buffer;
}

// The emitter list and its light BVH's shape for the current set (plan: Light selection), rebuilt when the set
// changes and uploaded by the next frame: every package's emitters in package order, with their instances and
// geometries offset into the scene's tables. The BVH is shaped by the emitters' own powers, light groups aside, so a
// group switched off keeps its leaves and a group change only refits φ (stageLightSelection). Triangles with zero area
// or black emission weigh nothing; a set whose emitters all weigh nothing has no usable emitters.
Result<> GpuScene::rebuildEmitters() {
    // The old tables served the frames before this one; the resource manager waits for them.
    for (const Staged& upload : m_emitterUploads) {
        m_resources.destroy(upload.staging);
    }
    m_emitterUploads.clear();
    m_resources.destroy(m_emitterTable);
    m_resources.destroy(m_aliasTable);
    m_resources.destroy(m_lightNodes);
    m_resources.destroy(m_lightTrails);
    m_resources.destroy(m_lightRefitOrder);
    m_emitterTable = {};
    m_aliasTable = {};
    m_lightNodes = {};
    m_lightTrails = {};
    m_lightRefitOrder = {};
    m_lightRefitSteps.clear();
    m_lightBoundsPosed = false;
    m_lightBvh = {};
    m_emitterCount = 0;
    m_emittedPower = 0.0;
    m_emitterRgbPower.clear();
    m_emitterGroup.clear();
    m_lightSelectionStale = false;

    std::vector<GpuEmitter> records;
    std::vector<LightBounds> bounds;
    std::vector<float3> rgbPowers;
    std::vector<uint32_t> groups;
    double basePower = 0.0;
    uint32_t instanceOffset = 0;
    uint32_t geometryOffset = 0;
    for (const PackageId id : m_order) {
        const ScenePackage& source = entry(id);
        for (const ScenePackage::Emitter& emitter : source.emitters()) {
            GpuEmitter record = emitter.record;
            record.instance += instanceOffset;
            record.geometry += geometryOffset;
            records.push_back(record);
            bounds.push_back(emitter.bounds);
            rgbPowers.push_back(emitter.rgbPower);
            groups.push_back(source.sceneLightGroups()[source.instances()[emitter.record.instance].lightGroup]);
            basePower += emitter.power;
        }
        instanceOffset += static_cast<uint32_t>(source.instances().size());
        geometryOffset += static_cast<uint32_t>(source.geometries().size());
    }
    if (records.empty() || !(basePower > 0.0)) {
        return {};
    }
    auto lightBvh = buildLightBvh(bounds);
    if (!lightBvh) {
        return std::unexpected(lightBvh.error());
    }
    auto emitterTable = stageBuffer("scene emitters", std::as_bytes(std::span(records)));
    if (!emitterTable) {
        return std::unexpected(emitterTable.error());
    }
    m_emitterTable = *emitterTable;
    auto lightTrails = stageBuffer("scene light bvh trails", std::as_bytes(std::span(lightBvh->trails)));
    if (!lightTrails) {
        return std::unexpected(lightTrails.error());
    }
    m_lightTrails = *lightTrails;
    LightBvhRefitOrder refitOrder = lightBvhRefitOrder(*lightBvh);
    auto lightRefitOrder = stageBuffer("scene light bvh refit order", std::as_bytes(std::span(refitOrder.nodes)));
    if (!lightRefitOrder) {
        return std::unexpected(lightRefitOrder.error());
    }
    m_lightRefitOrder = *lightRefitOrder;
    m_lightRefitSteps = std::move(refitOrder.steps);
    m_lightBvh = std::move(*lightBvh);
    m_emitterRgbPower = std::move(rgbPowers);
    m_emitterGroup = std::move(groups);
    m_emitterCount = static_cast<uint32_t>(records.size());
    return stageLightSelection();
}

// The selection weights with the light groups applied (plan: Light groups, "On a change, refit the light BVH with
// the new powers"): each emitter's power is the luminance of its group's multiplier times its power per channel; the
// BVH's φ are refit to them and the alias table rebuilt, both uploaded by the next frame. An emitter whose group is at
// 0 gets power 0, so neither structure selects it; with every group at 0, nothing is selected at all.
Result<> GpuScene::stageLightSelection() {
    m_lightSelectionStale = false;
    // Replaces the tables a previous call staged, uploaded or not.
    std::erase_if(m_emitterUploads, [&](const Staged& upload) {
        if (upload.buffer == m_aliasTable || upload.buffer == m_lightNodes) {
            m_resources.destroy(upload.staging);
            return true;
        }
        return false;
    });
    m_resources.destroy(m_aliasTable);
    m_resources.destroy(m_lightNodes);
    m_aliasTable = {};
    m_lightNodes = {};
    m_emittedPower = 0.0;
    if (m_emitterCount == 0) {
        return {};
    }
    std::vector<float> powers(m_emitterCount);
    for (size_t i = 0; i < powers.size(); ++i) {
        powers[i] = luminance(m_lightGroups[m_emitterGroup[i]].multiplier * m_emitterRgbPower[i]);
        m_emittedPower += powers[i];
    }
    if (auto refit = refitLightBvhPowers(m_lightBvh, powers); !refit) {
        return refit;
    }
    std::vector<GpuAliasBin> bins;
    if (m_emittedPower > 0.0) {
        auto built = buildAliasTable(powers);
        if (!built) {
            return std::unexpected(built.error());
        }
        bins = std::move(*built);
    } else {
        // Every emitter dark: each bin keeps itself with probability 0, so a choice always has pmf 0.
        for (uint32_t i = 0; i < m_emitterCount; ++i) {
            bins.push_back(GpuAliasBin{.q = 1.0F, .alias = i, .pmf = 0.0F, .pad0 = 0});
        }
    }
    auto aliasTable = stageBuffer("scene emitter alias table", std::as_bytes(std::span(bins)));
    if (!aliasTable) {
        return std::unexpected(aliasTable.error());
    }
    m_aliasTable = *aliasTable;
    auto lightNodes = stageBuffer("scene light bvh", std::as_bytes(std::span(m_lightBvh.nodes)));
    if (!lightNodes) {
        return std::unexpected(lightNodes.error());
    }
    m_lightNodes = *lightNodes;
    return {};
}

void GpuScene::declareEmitterUploads(graph::RenderGraph& graph) {
    if (m_emitterUploads.empty()) {
        return;
    }
    std::vector<graph::Access> accesses;
    std::vector<std::pair<graph::BufferRef, graph::BufferRef>> copies;
    std::vector<uint64_t> sizes;
    for (const Staged& upload : m_emitterUploads) {
        const graph::BufferRef staging = graph.importBuffer(upload.staging);
        const graph::BufferRef buffer = graph.importBuffer(upload.buffer);
        accesses.push_back(use(staging, Usage::TransferSrc));
        accesses.push_back(use(buffer, Usage::TransferDst));
        copies.emplace_back(staging, buffer);
        sizes.push_back(upload.size);
        m_retiringBuffers.push_back(upload.staging);
    }
    m_emitterUploads.clear();
    graph.addPass("scene emitters upload", std::move(accesses),
                  [copies = std::move(copies), sizes = std::move(sizes)](graph::PassContext& context) -> Result<> {
                      for (size_t i = 0; i < copies.size(); ++i) {
                          context.commands().copyBuffer(context.buffer(copies[i].first),
                                                        context.buffer(copies[i].second), sizes[i]);
                      }
                      return {};
                  });
}

// The TLAS is sized for the set's instance count, and recreated only when the set outgrows it.
Result<> GpuScene::ensureTlasCapacity(uint32_t instances) {
    if (!m_tlas.isNull() && instances <= m_tlasCapacity) {
        return {};
    }
    const uint32_t capacity = std::max(instances, 1U);
    const rhi::BuildSizes sizes =
        rhi::buildSizes(m_device, {.instances = 0, .instanceCount = capacity, .flags = {.preferFastBuild = true}});
    auto tlas = m_resources.createAccelerationStructure(
        {.name = "scene tlas", .type = rhi::AccelerationStructureType::Top, .size = sizes.structure});
    if (!tlas) {
        return std::unexpected(tlas.error());
    }
    if (!m_tlas.isNull()) {
        m_retiringStructures.push_back(m_tlas);
    }
    m_tlas = *tlas;
    m_tlasSizes = sizes;
    m_tlasCapacity = capacity;
    return {};
}

Result<SceneBindings> GpuScene::declareFrame(graph::RenderGraph& graph, rhi::TransientAllocator& transient) {
    // Whatever the previous frame used for the last time is safe to hand to deferred destruction now.
    for (const rhi::BufferHandle buffer : m_retiringBuffers) {
        m_resources.destroy(buffer);
    }
    m_retiringBuffers.clear();
    for (const rhi::AccelerationStructureHandle structure : m_retiringStructures) {
        m_resources.destroy(structure);
    }
    m_retiringStructures.clear();
    for (const std::string& name : m_releasedResources) {
        graph.releasePersistent(name);
    }
    m_releasedResources.clear();
    if (m_lightSelectionStale) {
        if (auto staged = stageLightSelection(); !staged) {
            return std::unexpected(staged.error());
        }
    }

    for (const PackageId id : m_order) {
        ScenePackage& source = entry(id);
        source.retire();
        source.updatePose();
        if (auto built = source.declareBuilds(graph); !built) {
            return std::unexpected(built.error());
        }
    }
    declareEmitterUploads(graph);

    // This frame's tables: every package's in order, its materials, geometries, instances and emitters offset by the
    // packages before it. Skinned geometries point at this frame's skinned streams.
    std::vector<GpuMaterial> materials;
    std::vector<GpuGeometry> geometries;
    std::vector<GpuInstance> instances;
    std::vector<float4> glassSpheres;
    std::vector<std::array<float4, 4>> mirrorPlanes;
    std::vector<float4> hitEmitters; // each instance's emitters a ray can hit: their swept bounding sphere
    m_tlasEntries.clear();
    SceneBindings bindings;
    // Last frame's TLAS becomes the previous one, and this frame builds into the other. Its indices are last frame's,
    // so it's offered only while the package set is the one it was built under.
    std::swap(m_tlas, m_previousTlas);
    std::swap(m_tlasSizes, m_previousTlasSizes);
    std::swap(m_tlasCapacity, m_previousTlasCapacity);
    const bool previousTlasUsable = m_previousTlasBuilt && m_declaredPackageSet == m_packageSetVersion;
    std::vector<PackageSpan> spans;
    uint32_t emitterOffset = 0;
    for (const PackageId id : m_order) {
        ScenePackage& source = entry(id);
        const auto materialOffset = static_cast<uint32_t>(materials.size());
        const auto geometryOffset = static_cast<uint32_t>(geometries.size());
        spans.push_back({.id = id,
                         .firstInstance = static_cast<uint32_t>(instances.size()),
                         .instanceCount = static_cast<uint32_t>(source.instances().size()),
                         .firstEmitter = emitterOffset,
                         .emitterCount = m_emitterCount > 0 ? static_cast<uint32_t>(source.emitters().size()) : 0});
        materials.insert(materials.end(), source.materials().begin(), source.materials().end());
        for (const GpuMaterial& material : source.materials()) {
            bindings.glass = bindings.glass || (material.flags & VCPT_MATERIAL_GLASS) != 0;
            bindings.thinGlass = bindings.thinGlass || (material.flags & VCPT_MATERIAL_THIN_GLASS) != 0;
            // Solid glass holds its absorption in the sheen's slot (GpuMaterial) and has no sheen.
            bindings.sheen =
                bindings.sheen || ((material.flags & VCPT_MATERIAL_GLASS) == 0 &&
                                   (material.sheenOrAbsorption.x > 0.0F || material.sheenOrAbsorption.y > 0.0F ||
                                    material.sheenOrAbsorption.z > 0.0F));
            bindings.layers = bindings.layers || material.layers != 0;
            bindings.smoothCoat = bindings.smoothCoat || (material.flags & VCPT_MATERIAL_SMOOTH_COAT) != 0;
            // Solid glass holds its dispersion in the sheen roughness's slot.
            bindings.dispersion = bindings.dispersion || ((material.flags & VCPT_MATERIAL_GLASS) != 0 &&
                                                          material.sheenRoughnessOrDispersion > 0.0F);
        }
        for (GpuGeometry geometry : source.geometries()) {
            geometry.material += materialOffset;
            geometries.push_back(geometry);
        }
        if (auto skinned = source.declareSkinning(
                graph, transient, {.linear = m_skinningPipeline, .calabiYau = m_calabiYauPipeline},
                std::span(geometries).subspan(geometryOffset, source.geometries().size()), bindings);
            !skinned) {
            return std::unexpected(skinned.error());
        }
        for (const ScenePackage::Instance& instance : source.instances()) {
            if (instance.glass) {
                const auto [center, radius] = sweptBox(instance, instance.boundsMin, instance.boundsMax);
                glassSpheres.push_back(float4{center.x, center.y, center.z, radius});
            }
            if (instance.firstEmitter != VCPT_NO_EMITTER && !instance.lightOnly && m_emitterCount > 0) {
                const auto [center, radius] =
                    instance.skinned != kNone
                        ? std::pair{float3{0.0F, 0.0F, 0.0F}, INFINITY} // deforms where the host doesn't follow
                        : sweptBox(instance, instance.emitterBoundsMin, instance.emitterBoundsMax);
                hitEmitters.push_back(float4{center.x, center.y, center.z, radius});
            }
            for (const ScenePackage::MirrorPlane& mirror : instance.mirrors) {
                // Under this frame's transform: the axes scale with it; the normal is theirs (as the vertex normals
                // face).
                const float3 center = transformPoint(instance.objectToWorld, mirror.center);
                const float3 u = transformVector(instance.objectToWorld, mirror.axisU);
                const float3 v = transformVector(instance.objectToWorld, mirror.axisV);
                const float lengthU = length(u);
                const float lengthV = length(v);
                float3 normal = cross(u, v);
                if (lengthU < 1e-12F || lengthV < 1e-12F || length(normal) < 1e-12F) {
                    continue;
                }
                normal = normalize(normal);
                if (dot(normal, transformVector(instance.objectToWorld, mirror.normal)) < 0.0F) {
                    normal = normal * -1.0F;
                }
                // A mirror is its instance and geometry: every placed copy of a mesh shares the geometry index, so a
                // copy's hit matched the first copy's plane (passes.MirrorLight). The plane's offset, n . center, is
                // left to the shader, and its word holds the instance.
                const uint32_t geometry = geometryOffset + instance.firstGeometry + mirror.primitive;
                const auto instanceIndex = static_cast<uint32_t>(instances.size());
                mirrorPlanes.push_back(
                    {float4{normal.x, normal.y, normal.z, std::bit_cast<float>(instanceIndex)},
                     float4{center.x, center.y, center.z, mirror.halfU * lengthU},
                     float4{u.x / lengthU, u.y / lengthU, u.z / lengthU, mirror.halfV * lengthV},
                     float4{v.x / lengthV, v.y / lengthV, v.z / lengthV, std::bit_cast<float>(geometry)}});
            }
            instances.push_back(GpuInstance{
                .objectToWorld = instance.objectToWorld,
                .previousObjectToWorld = instance.previousObjectToWorld,
                .firstGeometry = geometryOffset + instance.firstGeometry,
                .lightGroup = source.sceneLightGroups()[instance.lightGroup],
                .flags = instance.motionReset ? VCPT_INSTANCE_MOTION_RESET : 0U,
                .firstEmitter = instance.firstEmitter != VCPT_NO_EMITTER && m_emitterCount > 0
                                    ? emitterOffset + instance.firstEmitter
                                    : VCPT_NO_EMITTER,
            });
            m_tlasEntries.push_back(
                {.objectToWorld = instance.objectToWorld,
                 .customIndex = geometryOffset + instance.firstGeometry,
                 .mask = static_cast<uint8_t>(instance.lightOnly ? VCPT_TRACE_MASK_LIGHT_ONLY
                                              : instance.glass   ? VCPT_TRACE_MASK_SCENE | VCPT_TRACE_MASK_GLASS
                                                                 : VCPT_TRACE_MASK_SCENE),
                 .blas = source.blasAddress(instance)});
        }
        emitterOffset += static_cast<uint32_t>(source.emitters().size());
    }
    if (auto capacity = ensureTlasCapacity(static_cast<uint32_t>(instances.size())); !capacity) {
        return std::unexpected(capacity.error());
    }
    declareTlasBuild(graph);

    auto materialTable = allocateTable<GpuMaterial>(transient, materials);
    auto geometryTable = allocateTable<GpuGeometry>(transient, geometries);
    auto instanceTable = allocateTable<GpuInstance>(transient, instances);
    auto glassSphereTable = allocateTable<float4>(transient, glassSpheres);
    // A mirror reflects emission onto a surface only from emitters in front of it that a ray can hit: light-only
    // emitters (decision 0100) are found by no path through a mirror, so a mirror with none in front takes no sample.
    std::erase_if(mirrorPlanes, [&](const std::array<float4, 4>& mirror) {
        const float3 normal{mirror[0].x, mirror[0].y, mirror[0].z};
        const float offset = dot(normal, float3{mirror[1].x, mirror[1].y, mirror[1].z});
        return std::ranges::none_of(hitEmitters, [&](const float4& sphere) {
            return dot(normal, float3{sphere.x, sphere.y, sphere.z}) - offset + sphere.w > 0.0F;
        });
    });
    if (mirrorPlanes.size() > kMaxMirrorPlanes) {
        std::ranges::sort(mirrorPlanes, std::greater<>(),
                          [](const std::array<float4, 4>& mirror) { return mirror[1].w * mirror[2].w; });
        mirrorPlanes.resize(kMaxMirrorPlanes);
    }
    std::vector<float4> mirrorWords;
    for (const std::array<float4, 4>& mirror : mirrorPlanes) {
        mirrorWords.insert(mirrorWords.end(), mirror.begin(), mirror.end());
    }
    auto mirrorTable = allocateTable<float4>(transient, mirrorWords);
    std::vector<GpuLightGroup> lightGroups;
    lightGroups.reserve(m_lightGroups.size());
    for (const LightGroup& group : m_lightGroups) {
        lightGroups.push_back(GpuLightGroup{.multiplier = group.multiplier, .pad0 = 0});
    }
    auto lightGroupTable = allocateTable<GpuLightGroup>(transient, lightGroups);
    std::vector<GpuLightGroup> previousLightGroups = lightGroups;
    for (size_t i = 0; i < std::min(previousLightGroups.size(), m_declaredGroupMultipliers.size()); ++i) {
        previousLightGroups[i].multiplier = m_declaredGroupMultipliers[i];
    }
    auto previousLightGroupTable = allocateTable<GpuLightGroup>(transient, previousLightGroups);
    std::vector<GpuLightChange> lightChanges = composeLightChanges(previousLightGroups);
    // Packages that joined since the last frame light the scene as their groups switching on would; those that left
    // listed theirs when they did (removePackage).
    if (m_declaredPackageSet.has_value() && *m_declaredPackageSet != m_packageSetVersion) {
        for (const PackageSpan& span : spans) {
            if (span.emitterCount > 0 && !std::ranges::contains(m_declaredSpans, span.id, &PackageSpan::id)) {
                std::vector<GpuLightChange> joining = packageLightChanges(entry(span.id), false);
                lightChanges.insert(lightChanges.end(), joining.begin(), joining.end());
            }
        }
    }
    lightChanges.insert(lightChanges.end(), m_packageLightChanges.begin(), m_packageLightChanges.end());
    m_packageLightChanges.clear();
    // Earlier frames' group changes and occluder records (decision 0097: the light an occluder changed is still
    // settling in the cache after it stops), a frame older, until VCPT_LIGHT_CHANGE_FRAMES; then this frame's join
    // them.
    std::vector<GpuLightChange> earlier;
    for (GpuLightChange change : m_recentChanges) {
        if (++change.age < VCPT_LIGHT_CHANGE_FRAMES) {
            earlier.push_back(change);
        }
    }
    m_recentChanges = earlier;
    for (const GpuLightChange& change : lightChanges) {
        if ((change.flags & VCPT_LIGHT_CHANGE_GROUP) != 0) {
            m_recentChanges.push_back(change);
            m_recentChanges.back().flags = VCPT_LIGHT_CHANGE_GROUP;
        } else if (change.flags == VCPT_LIGHT_CHANGE_OCCLUDER) {
            m_recentChanges.push_back(change);
        }
    }
    // By age, youngest first, so a reader that wants only recent changes stops at the first older one (lightChangesAt).
    std::ranges::stable_sort(earlier, {}, &GpuLightChange::age);
    lightChanges.insert(lightChanges.end(), earlier.begin(), earlier.end());
    auto lightChangeTable = allocateTable<GpuLightChange>(transient, lightChanges);
    if (!materialTable || !geometryTable || !instanceTable || !lightGroupTable || !previousLightGroupTable ||
        !lightChangeTable || !glassSphereTable || !mirrorTable) {
        return makeError("the scene's tables don't fit this frame's transient memory");
    }
    m_declaredGroupMultipliers.clear();
    for (const LightGroup& group : m_lightGroups) {
        m_declaredGroupMultipliers.push_back(group.multiplier);
    }
    bindings.lightGroups = lightGroupTable->address;
    bindings.previousLightGroups = previousLightGroupTable->address;
    bindings.lightChanges = lightChangeTable->address;
    bindings.lightChangeCount = static_cast<uint32_t>(lightChanges.size());
    bindings.changedLightGroups = std::move(m_changedLightGroups);
    m_changedLightGroups.clear();
    if (m_declaredPackageSet.has_value() && *m_declaredPackageSet != m_packageSetVersion) {
        IndexRemap remap = remapIndices(m_declaredSpans, spans);
        auto instanceRemap = allocateTable<uint32_t>(transient, remap.instances);
        auto emitterRemap = allocateTable<uint32_t>(transient, remap.emitters);
        if (!instanceRemap || !emitterRemap) {
            return makeError("the scene's index remaps don't fit this frame's transient memory");
        }
        bindings.instanceRemap = instanceRemap->address;
        bindings.emitterRemap = emitterRemap->address;
        bindings.instanceRemapCount = static_cast<uint32_t>(remap.instances.size());
        bindings.emitterRemapCount = static_cast<uint32_t>(remap.emitters.size());
        bindings.remap = std::move(remap);
    }
    m_declaredSpans = std::move(spans);
    m_declaredPackageSet = m_packageSetVersion;
    bindings.tlas = m_resources.accelerationStructure(m_tlas).address;
    if (previousTlasUsable) {
        bindings.previousTlas = m_resources.accelerationStructure(m_previousTlas).address;
    }
    m_previousTlasBuilt = true;
    bindings.materials = materialTable->address;
    bindings.geometries = geometryTable->address;
    bindings.instances = instanceTable->address;
    bindings.instanceCount = static_cast<uint32_t>(instances.size());
    bindings.glassSpheres = glassSphereTable->address;
    bindings.glassSphereCount = static_cast<uint32_t>(glassSpheres.size());
    bindings.mirrorPlanes = mirrorTable->address;
    bindings.mirrorPlaneCount = static_cast<uint32_t>(mirrorPlanes.size());
    bindings.emitterCount = m_emitterCount;
    if (m_emitterCount > 0) {
        // The reads so far are the skinned streams; the refit reads every package's too.
        std::vector<graph::Access> sceneReads = bindings.reads;
        for (const PackageId id : m_order) {
            entry(id).appendReads(graph, sceneReads);
        }
        if (auto refit = declareLightBvhRefit(graph, bindings, std::move(sceneReads)); !refit) {
            return std::unexpected(refit.error());
        }
        bindings.emitters = m_resources.buffer(m_emitterTable).address;
        bindings.aliasTable = m_resources.buffer(m_aliasTable).address;
        bindings.lightNodes = m_resources.buffer(m_lightNodes).address;
        bindings.lightTrails = m_resources.buffer(m_lightTrails).address;
        for (const rhi::BufferHandle buffer : {m_emitterTable, m_aliasTable, m_lightNodes, m_lightTrails}) {
            bindings.reads.push_back(use(graph.importBuffer(buffer), Usage::ComputeRead));
        }
    }
    bindings.reads.push_back(
        use(graph.importBuffer(m_resources.accelerationStructure(m_tlas).buffer), Usage::AccelStructRead));
    if (bindings.previousTlas != 0) {
        bindings.reads.push_back(
            use(graph.importBuffer(m_resources.accelerationStructure(m_previousTlas).buffer), Usage::AccelStructRead));
    }
    for (const PackageId id : m_order) {
        entry(id).appendReads(graph, bindings.reads);
    }
    return bindings;
}

// The light BVH refit to moving emitters (plan: Moving lights; passes.LightBvhRefit): the leaves from this frame's
// triangles, then each interior level, deepest first, each a pass the graph orders after the one before. It runs while
// any package's emitters move, and once more after they stop, so the nodes return to the rest pose; a scene whose
// emitters never move never pays for it.
Result<> GpuScene::declareLightBvhRefit(graph::RenderGraph& graph, const SceneBindings& bindings,
                                        std::vector<graph::Access> sceneReads) {
    const bool moving = std::ranges::any_of(m_order, [&](PackageId id) { return entry(id).emittersMove(); });
    if ((!moving && !m_lightBoundsPosed) || m_lightRefitSteps.empty()) {
        return {};
    }
    m_lightBoundsPosed = moving;
    if (m_lightRefitPipeline.isNull()) {
        auto pipeline =
            m_pipelines.createCompute({.name = "light bvh refit", .shader = {.module = "passes.LightBvhRefit"}});
        if (!pipeline) {
            return std::unexpected(pipeline.error());
        }
        m_lightRefitPipeline = *pipeline;
    }
    const graph::BufferRef nodes = graph.importBuffer(m_lightNodes);
    const graph::BufferRef order = graph.importBuffer(m_lightRefitOrder);
    const graph::BufferRef emitters = graph.importBuffer(m_emitterTable);
    for (size_t step = 0; step < m_lightRefitSteps.size(); ++step) {
        const bool leaves = step == 0;
        std::vector<graph::Access> accesses = {use(nodes, Usage::ComputeReadWrite), use(order, Usage::ComputeRead)};
        if (leaves) {
            accesses.push_back(use(emitters, Usage::ComputeRead));
            accesses.insert(accesses.end(), sceneReads.begin(), sceneReads.end());
        }
        const shared::LightBvhRefitParams params{
            .nodes = m_resources.buffer(m_lightNodes).address,
            .order = m_resources.buffer(m_lightRefitOrder).address,
            .emitters = m_resources.buffer(m_emitterTable).address,
            .instances = bindings.instances,
            .geometries = bindings.geometries,
            .materials = bindings.materials,
            .lightGroups = bindings.lightGroups,
            .first = m_lightRefitSteps[step].x,
            .count = m_lightRefitSteps[step].y,
            .leaves = leaves ? 1U : 0U,
            .pad0 = 0,
        };
        graph.addPass(leaves ? std::string("light bvh refit leaves") : std::format("light bvh refit level {}", step),
                      std::move(accesses), [this, params](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(m_lightRefitPipeline, params, (params.count + 63) / 64);
                      });
    }
    return {};
}

// Where the light changed since last frame (decision 0040): each instance with emitters whose light group changed or
// that moved this frame, and the larger of its power before and after (instanceLightChange has the box); and each
// instance whose geometry moved, as an occluder (decision 0097: occluderChange).
std::vector<GpuLightChange> GpuScene::composeLightChanges(std::span<const GpuLightGroup> previousGroups) const {
    std::vector<GpuLightChange> changes;
    if (m_emitterCount == 0) {
        return changes;
    }
    for (const PackageId id : m_order) {
        const ScenePackage& source = entry(id);
        const bool clip = animation(id).clip < animations(id).size();
        for (const ScenePackage::Instance& instance : source.instances()) {
            const bool skinned = instance.skinned != kNone;
            const bool moved =
                !instance.motionReset &&
                (skinned ? clip && instance.animated : instance.objectToWorld != instance.previousObjectToWorld);
            if (moved) {
                changes.push_back(occluderChange(instance));
            }
            if (instance.firstEmitter == VCPT_NO_EMITTER) {
                continue;
            }
            const uint32_t group = source.sceneLightGroups()[instance.lightGroup];
            const bool groupChanged = std::ranges::find(m_changedLightGroups, group) != m_changedLightGroups.end();
            if (!groupChanged && !moved) {
                continue;
            }
            const float3 now = m_lightGroups[group].multiplier;
            const float3 before = group < previousGroups.size() ? previousGroups[group].multiplier : now;
            changes.push_back(instanceLightChange(
                instance,
                std::max(luminance(now * instance.emitterRgbPower), luminance(before * instance.emitterRgbPower)),
                (groupChanged ? VCPT_LIGHT_CHANGE_GROUP : 0U) | (moved ? VCPT_LIGHT_CHANGE_MOVED : 0U)));
        }
    }
    return changes;
}

// A package's emitters joining or leaving the scene, as group changes (M7): to the radiance cache and temporal reuse,
// a package's light streaming in or out is its groups switching on or off. Each instance with emitters at its pose
// (a leaving one's last two),
// with its power under the multipliers the frame before the change showed (`declared`, for a package leaving) or
// this frame's (for one joining).
std::vector<GpuLightChange> GpuScene::packageLightChanges(const ScenePackage& package, bool declared) const {
    std::vector<GpuLightChange> changes;
    for (const ScenePackage::Instance& instance : package.instances()) {
        if (instance.firstEmitter == VCPT_NO_EMITTER) {
            continue;
        }
        const uint32_t group = package.sceneLightGroups()[instance.lightGroup];
        const float3 multiplier = declared && group < m_declaredGroupMultipliers.size()
                                      ? m_declaredGroupMultipliers[group]
                                      : m_lightGroups[group].multiplier;
        changes.push_back(
            instanceLightChange(instance, luminance(multiplier * instance.emitterRgbPower), VCPT_LIGHT_CHANGE_GROUP));
    }
    return changes;
}

void GpuScene::declareTlasBuild(graph::RenderGraph& graph) {
    const uint64_t alignment = m_device.limits().accelerationStructureScratchAlignment;
    const graph::BufferRef scratch = graph.createBuffer({.name = "scene tlas scratch",
                                                         .size = std::max<uint64_t>(m_tlasSizes.buildScratch, 1),
                                                         .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                         .alignment = alignment});
    std::vector<graph::Access> accesses = {
        use(scratch, Usage::AccelStructScratch),
        use(graph.importBuffer(m_resources.accelerationStructure(m_tlas).buffer), Usage::AccelStructBuild)};
    for (const PackageId id : m_order) {
        entry(id).appendBlasReads(graph, accesses, Usage::AccelStructBuildRead);
    }
    // The instance array is written into this frame's transient memory as the pass records: host writes before the
    // submission, so the build sees them without a graph resource. An empty set builds an empty TLAS.
    graph.addPass(
        "scene tlas build", std::move(accesses),
        [this, scratch, entries = m_tlasEntries](graph::PassContext& context) -> Result<> {
            const uint64_t bytes = std::max<size_t>(entries.size(), 1) * sizeof(rhi::TlasInstance);
            auto allocation = context.commands().transient().allocate(bytes);
            if (!allocation) {
                return std::unexpected(allocation.error());
            }
            for (size_t i = 0; i < entries.size(); ++i) {
                const rhi::TlasInstance tlasInstance = rhi::makeTlasInstance(
                    entries[i].objectToWorld, entries[i].customIndex, entries[i].mask, entries[i].blas);
                std::memcpy(allocation->cpu + (i * sizeof(rhi::TlasInstance)), &tlasInstance, sizeof(tlasInstance));
            }
            context.commands().buildAccelerationStructure(m_resources.accelerationStructure(m_tlas),
                                                          {.instances = allocation->address,
                                                           .instanceCount = static_cast<uint32_t>(entries.size()),
                                                           .flags = {.preferFastBuild = true}},
                                                          context.buffer(scratch).address);
            return {};
        });
}

GpuSceneStats GpuScene::stats() const {
    GpuSceneStats stats{
        .packages = m_order.size(),
        .emitters = m_emitterCount,
        .emittedPower = m_emittedPower,
        .lightGroups = m_lightGroups.size() - 1,
        .lightNodes = m_lightBvh.nodes.size(),
        .lightDepth = m_lightBvh.depth,
        .compacted = true,
    };
    for (const PackageId id : m_order) {
        const ScenePackage& source = entry(id);
        stats.meshes += source.staticMeshes();
        stats.skinnedInstances += source.skinnedInstances();
        stats.geometries += source.geometries().size();
        stats.instances += source.instances().size();
        stats.materials += source.materialCount();
        stats.textures += source.textureCount();
        stats.blasBytes += source.blasBytes();
        stats.compacted = stats.compacted && source.compacted();
    }
    return stats;
}

} // namespace vcpt::scene
