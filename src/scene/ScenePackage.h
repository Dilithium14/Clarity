#pragma once

// One package of a GpuScene (decision 0019): its vertex streams, textures and materials; one compacted BLAS per static
// mesh; its skinned instances; its node graph and animation state; and its emitters. Everything here is in the
// package's own index space: GpuScene offsets materials, geometries, instances and emitters into the scene's when it
// composes the frame's tables. Private to the scene layer.

#include "core/Error.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "rhi/AccelerationStructures.h"
#include "rhi/CommandList.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "scene/Animation.h"
#include "scene/GpuScene.h"
#include "scene/LightBvh.h"
#include "scene/Package.h"
#include "shared/Scene.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vcpt::rhi {
class Device;
class FrameScheduler;
class TransientAllocator;
} // namespace vcpt::rhi

namespace vcpt::scene {

class ScenePackage {
public:
    // A flat mirror (the design notes): a primitive whose material is a delta mirror and whose vertices and
    // normals all lie in one plane, in object space. Its rectangle in the plane bounds its vertices.
    struct MirrorPlane {
        uint32_t primitive = 0; // within its mesh: the geometry firstGeometry + primitive
        float3 normal;          // the side its vertex normals face
        float3 center;
        float3 axisU; // unit, in the plane
        float3 axisV;
        float halfU = 0.0F;
        float halfV = 0.0F;
    };

    struct Instance {
        uint32_t node = 0;
        uint32_t firstGeometry = 0;  // package-local
        uint32_t staticBlas = kNone; // into the static BLASes, or
        uint32_t skinned = kNone;    // into the skinned instances
        bool animated = false;       // its node, an ancestor or its skin moves when a clip plays
        bool lightOnly = false;      // its mesh is light-only (decision 0100): traced under VCPT_TRACE_MASK_LIGHT_ONLY
        bool glass = false;          // some primitive of its mesh is glass: traced under VCPT_TRACE_MASK_GLASS too
        float3x4 objectToWorld;      // this frame's, placement included
        float3x4 previousObjectToWorld;
        bool motionReset = true;
        uint32_t firstEmitter = VCPT_NO_EMITTER; // package-local
        uint32_t lightGroup = 0;                 // into lightGroupNames(); 0 is the default group
        // Its emitters' box in object space (a skinned instance's in the bind pose) and their power per channel
        // before the light group: what GpuScene's light changes are built from (decision 0040).
        float3 emitterBoundsMin{};
        float3 emitterBoundsMax{};
        float3 emitterRgbPower{};
        // Its mesh's box in object space (a skinned instance's in the bind pose): an occluder record's (decision 0097).
        float3 boundsMin{};
        float3 boundsMax{};
        std::vector<MirrorPlane> mirrors; // its flat mirrors (none for a skinned instance)
    };

    // One emissive triangle, in package indices, with its selection weight and light BVH bounds from the placed rest
    // pose.
    struct Emitter {
        shared::GpuEmitter record{}; // instance and geometry package-local
        float3 rgbPower;             // per channel, before the light group's multiplier
        float power = 0.0F;          // the luminance of rgbPower
        LightBounds bounds;          // in the scene's space; bounds.power == power
    };

    // Creates the package's GPU objects and stages its data; nothing reaches the GPU until its first declareBuilds.
    // `serial` is unique for the scene's lifetime and keeps its graph resources' names apart from any other package's.
    static Result<std::unique_ptr<ScenePackage>> create(const rhi::Device& device, rhi::ResourceManager& resources,
                                                        rhi::FrameScheduler& frames, const Package& package,
                                                        const PackageDesc& desc, uint64_t serial);

    ScenePackage(const ScenePackage&) = delete;
    ScenePackage& operator=(const ScenePackage&) = delete;
    ScenePackage(ScenePackage&&) = delete;
    ScenePackage& operator=(ScenePackage&&) = delete;
    ~ScenePackage();

    const std::string& name() const { return m_name; }
    bool skinned() const { return !m_skinned.empty(); }
    // Whether an instance is moved by passes.CalabiYau in place of passes.Skinning.
    bool calabiYau() const { return std::ranges::any_of(m_skinned, &SkinnedInstance::calabiYau); }

    void setAnimation(const AnimationState& state) { m_animation = state; }
    const AnimationState& animation() const { return m_animation; }
    std::span<const Animation> animations() const { return m_sceneGraph.animations; }

    // Each frame, in this order: retire what the previous frame used for the last time, pose the instances, declare
    // the uploads and BLAS builds (first frame) or compaction (once the sizes are in), then the skinning.
    void retire();
    void updatePose();
    Result<> declareBuilds(graph::RenderGraph& graph);
    // The kernels that move skinned instances' vertices: passes.Skinning and passes.CalabiYau (null where no package
    // has such a surface).
    struct SkinningPipelines {
        rhi::PipelineHandle linear;
        rhi::PipelineHandle calabiYau;
    };
    // Skins every skinned instance, patches its entries in `geometries` (this package's slice of the frame's table),
    // and refits or rebuilds its BLAS.
    Result<> declareSkinning(graph::RenderGraph& graph, rhi::TransientAllocator& transient,
                             const SkinningPipelines& pipelines, std::span<shared::GpuGeometry> geometries,
                             SceneBindings& bindings);
    // The BLASes, streams and textures every pass that traces the scene reads.
    void appendReads(graph::RenderGraph& graph, std::vector<graph::Access>& reads) const;
    // The BLASes, with `usage`: AccelStructRead for passes that trace, AccelStructBuildRead for the TLAS build.
    void appendBlasReads(graph::RenderGraph& graph, std::vector<graph::Access>& accesses, graph::Usage usage) const;

    // The persistent graph resources this package declares, for the graph to release once it's gone.
    std::vector<std::string> persistentResourceNames() const;

    std::span<const Instance> instances() const { return m_instances; }
    std::span<const shared::GpuGeometry> geometries() const { return m_geometryTable; }
    std::span<const shared::GpuMaterial> materials() const { return m_materials; }
    std::span<const Emitter> emitters() const { return m_emitters; }
    // Whether its emitters may be away from the rest pose the light BVH was built in this frame: a skinned instance
    // carries emitters (its vertices are skinned every frame), or an animated one does while a clip is set.
    bool emittersMove() const;
    // The light group names its instances use, by Instance::lightGroup: the empty default group first, then each
    // name once (plan: Light groups; decision 0023 makes them global across the scene's packages).
    std::span<const std::string> lightGroupNames() const { return m_lightGroupNames; }
    // The scene's group index for each of lightGroupNames(), which the scene assigns when the package joins it.
    void setSceneLightGroups(std::vector<uint32_t> groups) { m_sceneLightGroups = std::move(groups); }
    std::span<const uint32_t> sceneLightGroups() const { return m_sceneLightGroups; }
    // The BLAS an instance's TLAS entry points at.
    VkDeviceAddress blasAddress(const Instance& instance) const;

    // Counts for GpuSceneStats.
    size_t staticMeshes() const { return m_staticBlases.size(); }
    size_t skinnedInstances() const { return m_skinned.size(); }
    size_t materialCount() const { return m_materialCount; }
    size_t textureCount() const { return m_textures.size(); }
    uint64_t blasBytes() const;
    bool compacted() const { return m_compaction == Compaction::Done; }

private:
    struct Upload {
        rhi::BufferHandle staging;
        rhi::BufferHandle buffer; // or
        rhi::ImageHandle image;
        std::vector<rhi::BufferImageRegion> regions; // images only
        uint64_t size = 0;                           // buffers only
    };

    struct StaticBlas {
        rhi::AccelerationStructureHandle structure;
        std::vector<rhi::TriangleGeometry> geometries;
        rhi::AccelerationStructureBuildFlags flags;
        uint64_t buildScratch = 0;
    };

    // One skinned mesh instance: its own skinned streams, geometries and BLAS.
    struct SkinnedInstance {
        std::string name;
        uint32_t instance = 0; // into m_instances
        uint32_t skin = 0;
        bool calabiYau = false;   // moved by passes.CalabiYau (kCalabiYauSkin)
        uint32_t firstVertex = 0; // the mesh's vertex range in the package streams
        uint32_t vertexCount = 0;
        uint32_t firstGeometry = 0;
        std::vector<uint64_t> vertexOffsets;  // per primitive, from the mesh's first vertex
        std::vector<VkDeviceAddress> indices; // per primitive
        std::vector<uint32_t> triangleCounts; // per primitive
        std::vector<bool> opaque;             // per primitive
        rhi::AccelerationStructureHandle blas;
        rhi::BuildSizes sizes;
        uint32_t framesSinceBuild = 0;
        bool built = false;
    };

    enum class Compaction : uint8_t { NotBuilt, AwaitingSizes, Done };

    ScenePackage(const rhi::Device& device, rhi::ResourceManager& resources)
        : m_device(device)
        , m_resources(resources) {}

    Result<rhi::BufferHandle> stageBuffer(const std::string& name, std::span<const std::byte> bytes,
                                          VkBufferUsageFlags usage);
    std::vector<float3x4> posedWorldTransforms() const;
    void declareUploads(graph::RenderGraph& graph);
    void declareStaticBlasBuilds(graph::RenderGraph& graph);
    Result<> declareCompaction(graph::RenderGraph& graph);

    const rhi::Device& m_device;
    rhi::ResourceManager& m_resources;
    std::string m_name;
    uint64_t m_serial = 0;
    float3x4 m_placement = identity<3, 4>();

    // The package's node graph, skins and clips (no geometry), for posing every frame.
    Package m_sceneGraph;
    AnimationState m_animation;
    uint32_t m_lastClip = kNone;
    bool m_firstPose = true;

    rhi::BufferHandle m_positions;
    rhi::BufferHandle m_attributes;
    rhi::BufferHandle m_indices;
    rhi::BufferHandle m_influences; // null when nothing is skinned
    rhi::BufferHandle m_curvatures; // null when the package has no curvature stream
    rhi::BufferHandle m_layers;     // GpuMaterialLayers[], null when no material has any
    std::vector<rhi::ImageHandle> m_textures;
    std::vector<shared::GpuMaterial> m_materials; // texture slots resolved; nonempty
    size_t m_materialCount = 0;                   // the package's own, without the placeholder
    std::vector<StaticBlas> m_staticBlases;
    std::vector<SkinnedInstance> m_skinned;
    std::vector<Instance> m_instances;
    std::vector<shared::GpuGeometry> m_geometryTable; // skinned entries patched every frame
    std::vector<Emitter> m_emitters;
    std::vector<std::string> m_lightGroupNames{std::string()};
    std::vector<uint32_t> m_sceneLightGroups{0};

    std::vector<Upload> m_uploads;
    std::optional<rhi::CompactionQueries> m_compactionQueries;
    Compaction m_compaction = Compaction::NotBuilt;
    // Used by the frame being declared, so destroyed at the start of the next one (destruction itself waits for the
    // GPU): staging buffers after the upload frame, original BLASes after the compaction frame.
    std::vector<rhi::BufferHandle> m_retiringBuffers;
    std::vector<rhi::AccelerationStructureHandle> m_retiringStructures;
};

} // namespace vcpt::scene
