#pragma once

// The scene on the GPU (the design notes, "GPU scene" and "Animation and
// skinning"; decision 0019): a set of packages, added and removed between frames, each with its own vertex streams,
// textures, materials, compacted BLASes and skinned instances (ScenePackage). Every frame the scene composes the
// packages into one TLAS and one geometry, instance and material table, offsetting each package's indices into the
// scene's; the emitter list, its alias table and its light BVH are rebuilt whenever the set changes. All of it reaches
// the render graph as tracked imports or graph resources, so the scene never thinks about barriers.

#include "core/Error.h"
#include "core/Handle.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "rhi/AccelerationStructures.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "scene/Animation.h"
#include "scene/LightBvh.h"
#include "scene/Package.h"
#include "shared/Scene.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vcpt::rhi {
class Device;
class FrameScheduler;
class TransientAllocator;
} // namespace vcpt::rhi

namespace vcpt::scene {

class ScenePackage;

struct PackageTag;
// A package in a GpuScene; stale once the package is removed.
using PackageId = Handle<PackageTag>;

// How a package joins the scene.
struct PackageDesc {
    std::string name = "package";          // labels its GPU objects and passes
    float3x4 placement = identity<3, 4>(); // the package's space to the scene's
    // Emitter pieces (scene/EmitterPieces.h): each emissive geometry's triangles are divided so that no piece's edge
    // is longer than this, in meters, in the pose that first places the geometry; 0 keeps every triangle whole.
    float emitterPieceSize = 0.0F;
};

// Where one package's entries sit in the scene's instance and emitter tables in a frame.
struct PackageSpan {
    PackageId id;
    uint32_t firstInstance = 0;
    uint32_t instanceCount = 0;
    uint32_t firstEmitter = 0;
    uint32_t emitterCount = 0; // 0 when the scene has no usable emitters
};

// Last frame's instance and emitter indices in this frame's tables, after the package set changed (decision 0033):
// a surviving package's entries keep their order and move with its span; a removed package's map to
// VCPT_REMOVED_INDEX. Temporal history (the shared reprojection, ReSTIR's reservoirs) follows them, so what stays in
// the scene keeps its history while packages stream in and out.
struct IndexRemap {
    std::vector<uint32_t> instances; // by last frame's instance index
    std::vector<uint32_t> emitters;  // by last frame's emitter index
};

IndexRemap remapIndices(std::span<const PackageSpan> previous, std::span<const PackageSpan> current);

// What a frame's passes need to trace and shade the scene (shared/Scene.h explains the lookups).
struct SceneBindings {
    VkDeviceAddress tlas = 0;
    // Last frame's TLAS, kept for temporal reuse's visibility at last frame's surfaces (plan: Moving lights; decision
    // 0039): its instance and geometry indices are last frame's, so it's 0 on the first frame and whenever the package
    // set changed since. Skinned BLASes are refit in place, so it sees their current shape.
    VkDeviceAddress previousTlas = 0;
    VkDeviceAddress geometries = 0; // GpuGeometry[], this frame's (in transient memory)
    VkDeviceAddress instances = 0;  // GpuInstance[] by TLAS instance index, this frame's (in transient memory)
    VkDeviceAddress materials = 0;  // GpuMaterial[], this frame's (in transient memory)
    // Some material is glass (VCPT_MATERIAL_GLASS): passes whose glass code costs every scene registers pick their
    // glass variant only then (the cache's training, M10 step 2). Both variants are built at startup, so a level
    // change never compiles.
    bool glass = false;
    // Some material is thin glass (VCPT_MATERIAL_THIN_GLASS): shadow rays then find each pane by closest hit and pass
    // through it (core.Trace's segmentTransmittance) instead of ending at the first hit.
    bool thinGlass = false;
    // Some material has a sheen layer (KHR_materials_sheen): passes whose sheen code costs every scene pick their
    // variant without it only where none has (decision 0198).
    bool sheen = false;
    // Some material has a GpuMaterialLayers record (KHR_materials_anisotropy, KHR_materials_clearcoat): the passes that
    // shade materials pick their pipelines without the layers' code only where none has (renderer::LayeredPipeline).
    bool layers = false;
    // Some material's clear coat may be smooth (VCPT_MATERIAL_SMOOTH_COAT): the frame runs the coat layer only then.
    bool smoothCoat = false;
    // Some solid glass disperses (KHR_materials_dispersion): the frame traces its view through glass in three
    // wavelength bands only then (decision 0200).
    bool dispersion = false;
    // Each glass instance's bounding sphere (center, radius) under this frame's and last frame's transforms, float4[]
    // in transient memory: manifold samples run only near glass (RealtimeSettings::causticReach, decision 0182).
    VkDeviceAddress glassSpheres = 0;
    uint32_t glassSphereCount = 0;
    // The flat mirrors under this frame's transforms (the design notes), float4[4] each in transient memory:
    // the plane's unit normal toward its front and its instance's index, the rectangle's center and half width along
    // its first axis, that axis and the half height along the second, the second axis and the geometry's index in the
    // frame's table (indices as float bits; a mirror is the pair, as every copy of a mesh shares the geometry). Only
    // those with an emitter a ray can hit in front of them, the largest kMaxMirrorPlanes by area.
    VkDeviceAddress mirrorPlanes = 0;
    uint32_t mirrorPlaneCount = 0;
    uint32_t instanceCount = 0;
    VkDeviceAddress emitters = 0;    // GpuEmitter[], one per emissive triangle (0 when nothing emits)
    VkDeviceAddress aliasTable = 0;  // GpuAliasBin[emitterCount]: emitter selection by power
    VkDeviceAddress lightNodes = 0;  // GpuLightNode[]: the light BVH, root first (scene/LightBvh)
    VkDeviceAddress lightTrails = 0; // uint2[emitterCount]: each emitter's path from the root
    uint32_t emitterCount = 0;
    // GpuLightGroup[], this frame's multipliers by GpuInstance::lightGroup (in transient memory); entry 0 is the
    // default group, always 1. Never 0: every emission lookup multiplies by its group (invariant 8).
    VkDeviceAddress lightGroups = 0;
    // The groups whose multiplier changed since the previous frame, for the passes that hold history (M6 to M8: plan,
    // Light groups, "Temporal events").
    std::vector<uint32_t> changedLightGroups;
    // Last frame's multipliers (GpuLightGroup[], the same length as lightGroups; a group new this frame has its current
    // multiplier), for temporal reuse's previous-frame emitter records (plan: Moving lights).
    VkDeviceAddress previousLightGroups = 0;
    // Where the light changed since last frame (decision 0040): GpuLightChange[lightChangeCount] in transient memory,
    // one per instance whose emitters' light group changed or that moved, or whose package joined or left the scene
    // (as a group change), for temporal reuse's history limits and the radiance cache's cuts.
    VkDeviceAddress lightChanges = 0;
    uint32_t lightChangeCount = 0;
    // On the first frame after the package set changed: last frame's indices in this frame's tables (IndexRemap),
    // uint[instanceRemapCount] and uint[emitterRemapCount] in transient memory. Counts of 0 mean the indices are
    // last frame's. `remap` holds the same on the host.
    VkDeviceAddress instanceRemap = 0;
    VkDeviceAddress emitterRemap = 0;
    uint32_t instanceRemapCount = 0;
    uint32_t emitterRemapCount = 0;
    std::optional<IndexRemap> remap;
    // Every access a pass that traces and shades the scene declares: the TLAS and BLASes (AccelStructRead), the
    // vertex streams and skinned outputs (ComputeRead) and the textures (ComputeSampled).
    std::vector<graph::Access> reads;
    // This frame's skinned positions, one per skinned instance (for tests and debugging).
    std::vector<graph::BufferRef> skinnedPositions;
};

struct GpuSceneStats {
    size_t packages = 0;
    size_t meshes = 0;           // static meshes with a BLAS
    size_t skinnedInstances = 0; // each with its own skinned streams and BLAS
    size_t geometries = 0;       // entries in the geometry table
    size_t instances = 0;
    size_t materials = 0;
    size_t textures = 0;
    size_t emitters = 0;       // emissive triangles
    double emittedPower = 0.0; // their total selection weight, light groups applied (plan: Emitter records)
    size_t lightGroups = 0;    // named groups known to the scene, the default group not counted
    size_t lightNodes = 0;     // the light BVH's nodes
    uint32_t lightDepth = 0;   // its deepest leaf
    uint64_t blasBytes = 0;    // the static BLASes in use now
    bool compacted = false;    // every package's static BLASes
};

// A light group (plan: Emissive triangle lighting › Light groups): every instance whose node, or nearest named
// ancestor, carries this name in its `lightGroup` property, in any loaded package (decision 0023). Its multiplier
// scales their emission everywhere it's looked up and their power for light selection.
struct LightGroup {
    std::string name;
    float3 multiplier{1.0F, 1.0F, 1.0F}; // linear RGB, non-negative
};

// Which clip plays, and where. No clip: the rest pose.
struct AnimationState {
    uint32_t clip = kNone;
    float time = 0.0F; // seconds; the caller loops it if it wants

    friend bool operator==(const AnimationState&, const AnimationState&) = default;
};

class GpuScene {
public:
    // An empty scene.
    static Result<std::unique_ptr<GpuScene>> create(const rhi::Device& device, rhi::ResourceManager& resources,
                                                    rhi::FrameScheduler& frames, rhi::PipelineLibrary& pipelines);
    // A scene of one package, placed at the origin.
    static Result<std::unique_ptr<GpuScene>> create(const rhi::Device& device, rhi::ResourceManager& resources,
                                                    rhi::FrameScheduler& frames, rhi::PipelineLibrary& pipelines,
                                                    const Package& package);

    GpuScene(const GpuScene&) = delete;
    GpuScene& operator=(const GpuScene&) = delete;
    GpuScene(GpuScene&&) = delete;
    GpuScene& operator=(GpuScene&&) = delete;
    ~GpuScene();

    // Between frames only. Adding creates the package's GPU objects and stages its data, which reaches the GPU in
    // the next declareFrame; it fails when the package places no mesh, a texture isn't uploadable, or the scene would
    // outgrow the TLAS's 24-bit indices. Removing destroys them once the frames using them retire; false for a stale
    // id. Either bumps version().
    Result<PackageId> addPackage(const Package& package, const PackageDesc& desc = {});
    bool removePackage(PackageId id);
    // The live packages, in the order they were added: the order their indices follow in the scene's tables.
    std::span<const PackageId> packages() const { return m_order; }
    bool contains(PackageId id) const;
    const std::string& name(PackageId id) const;

    // The pose a package shows from the next frame. Changing the clip rebuilds its skinned BLASes and marks its
    // animated instances' motion as reset for that frame. A changed state bumps version().
    void setAnimation(PackageId id, const AnimationState& state);
    AnimationState animation(PackageId id) const;
    std::span<const Animation> animations(PackageId id) const;

    // Light groups by name, global across packages (decision 0023). Index 0 is the default group (the empty name,
    // always 1); a name gets its index the first time a package brings it or it's set, and keeps it, with its
    // multiplier, while packages come and go: a light switched off stays off when its package streams back in.
    std::span<const LightGroup> lightGroups() const { return m_lightGroups; }
    std::optional<uint32_t> findLightGroup(std::string_view name) const;
    // Sets a group's multiplier from the next frame on, creating the group if no package has brought it yet. The
    // emission and the light selection weights change in the same frame. Fails for the default group's empty name or
    // a negative or non-finite multiplier. A change bumps version().
    Result<> setLightGroup(std::string_view name, const float3& multiplier);

    // Changes whenever what the scene shows changes: a package added or removed, an animation state changed, or a
    // light group set. Accumulating consumers (the reference mode) start over when it does.
    uint64_t version() const { return m_version; }

    // Declares this frame's scene passes, before the passes that trace it: each package's uploads and static BLAS
    // builds (its first frame) or compaction (once the sizes are in, never waiting), skinning and skinned BLAS
    // refits; the emitter tables when the set changed; and the TLAS build. The geometry, instance and material
    // tables for this frame are written into `transient`. Call once per frame.
    Result<SceneBindings> declareFrame(graph::RenderGraph& graph, rhi::TransientAllocator& transient);

    GpuSceneStats stats() const;

    // The light BVH the GPU reads, as built on the host in the rest pose: what tests compare the shaders' selection
    // against. When emitters move, the GPU refits its copy's boxes and cones every frame (passes.LightBvhRefit).
    const LightBvh& lightBvh() const { return m_lightBvh; }
    // The GPU's copy of the nodes, for tests to read back; null when nothing emits.
    rhi::BufferHandle lightNodeBuffer() const { return m_lightNodes; }
    // Each emitter's light group, by emitter index (for tests).
    std::span<const uint32_t> emitterLightGroups() const { return m_emitterGroup; }

    // Skinned BLASes are rebuilt from scratch this often, since refits slowly degrade trace quality (plan:
    // Acceleration structures). A starting value, to be measured.
    static constexpr uint32_t kSkinnedRebuildInterval = 60;

private:
    GpuScene(const rhi::Device& device, rhi::ResourceManager& resources, rhi::FrameScheduler& frames,
             rhi::PipelineLibrary& pipelines);

    ScenePackage& entry(PackageId id);
    const ScenePackage& entry(PackageId id) const;
    Result<> rebuildEmitters();
    Result<> stageLightSelection();
    Result<rhi::BufferHandle> stageBuffer(const char* name, std::span<const std::byte> bytes);
    uint32_t addLightGroup(std::string_view name);
    Result<> ensureTlasCapacity(uint32_t instances);
    void declareEmitterUploads(graph::RenderGraph& graph);
    Result<> declareLightBvhRefit(graph::RenderGraph& graph, const SceneBindings& bindings,
                                  std::vector<graph::Access> sceneReads);
    void declareTlasBuild(graph::RenderGraph& graph);
    std::vector<shared::GpuLightChange>
    composeLightChanges(std::span<const shared::GpuLightGroup> previousGroups) const;
    std::vector<shared::GpuLightChange> packageLightChanges(const ScenePackage& package, bool declared) const;
    // The group changes of the last VCPT_LIGHT_CHANGE_FRAMES frames, with their age at the last declared frame.
    std::vector<shared::GpuLightChange> m_recentChanges;
    // Removed packages' emitters since the last declareFrame, as group changes for the next frame's list.
    std::vector<shared::GpuLightChange> m_packageLightChanges;

    const rhi::Device& m_device;
    rhi::ResourceManager& m_resources;
    rhi::FrameScheduler& m_frames;
    rhi::PipelineLibrary& m_pipelines;
    rhi::PipelineHandle m_skinningPipeline;  // created with the first skinned package
    rhi::PipelineHandle m_calabiYauPipeline; // with the first that has a Calabi-Yau surface

    HandlePool<std::unique_ptr<ScenePackage>, PackageTag> m_packages;
    std::vector<PackageId> m_order;
    uint64_t m_nextSerial = 0;
    uint64_t m_version = 0;
    // Changes only when a package is added or removed, unlike an animation or a light group change. The instance and
    // emitter indices after a removed package shift; the next frame's SceneBindings carry the remap (decision 0033).
    uint64_t m_packageSetVersion = 0;

    // The emitter list and its alias table for the current set, staged when it changes.
    struct Staged {
        rhi::BufferHandle staging;
        rhi::BufferHandle buffer;
        uint64_t size = 0;
    };
    rhi::BufferHandle m_emitterTable; // null when nothing emits
    rhi::BufferHandle m_aliasTable;
    rhi::BufferHandle m_lightNodes;
    rhi::BufferHandle m_lightTrails;
    rhi::BufferHandle m_lightRefitOrder; // LightBvhRefitOrder::nodes
    std::vector<uint2> m_lightRefitSteps;
    rhi::PipelineHandle m_lightRefitPipeline; // created the first time emitters move
    bool m_lightBoundsPosed = false;          // the GPU's nodes were last refit to a pose away from the upload
    LightBvh m_lightBvh; // its shape from the emitters' own powers, its φ with their groups' multipliers
    uint32_t m_emitterCount = 0;
    double m_emittedPower = 0.0;
    std::vector<Staged> m_emitterUploads;
    // Per emitter of the current set: its power per channel before its group, and its group.
    std::vector<float3> m_emitterRgbPower;
    std::vector<uint32_t> m_emitterGroup;

    std::vector<LightGroup> m_lightGroups{LightGroup{}};
    std::vector<uint32_t> m_changedLightGroups; // since the last declareFrame
    bool m_lightSelectionStale = false;         // a group changed: restage the alias table and the BVH's φ

    rhi::AccelerationStructureHandle m_tlas;
    rhi::BuildSizes m_tlasSizes;
    uint32_t m_tlasCapacity = 0;
    // Last frame's TLAS: the two swap every frame, so this frame builds into the one two frames old.
    rhi::AccelerationStructureHandle m_previousTlas;
    rhi::BuildSizes m_previousTlasSizes;
    uint32_t m_previousTlasCapacity = 0;
    bool m_previousTlasBuilt = false; // built by the last declared frame, under the package set it still has
    // This frame's TLAS instances, in transient memory, composed by declareFrame.
    struct TlasEntry {
        float3x4 objectToWorld;
        uint32_t customIndex = 0;
        // VCPT_TRACE_MASK_LIGHT_ONLY for light-only meshes (decision 0100); VCPT_TRACE_MASK_GLASS too for glass ones
        uint8_t mask = VCPT_TRACE_MASK_SCENE;
        VkDeviceAddress blas = 0;
    };
    std::vector<TlasEntry> m_tlasEntries;
    // Used by the frame being declared, so destroyed at the start of the next one.
    std::vector<rhi::BufferHandle> m_retiringBuffers;
    std::vector<rhi::AccelerationStructureHandle> m_retiringStructures;
    // Removed packages' persistent graph resources, released at the next declareFrame.
    std::vector<std::string> m_releasedResources;
    // The last declared frame's package spans and package set, for the next frame's remap.
    std::vector<PackageSpan> m_declaredSpans;
    std::optional<uint64_t> m_declaredPackageSet;
    std::vector<float3> m_declaredGroupMultipliers; // the last declared frame's, by group
};

} // namespace vcpt::scene
