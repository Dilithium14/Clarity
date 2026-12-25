#include "scene/ScenePackage.h"

#include "core/Packing.h"
#include "core/Parallel.h"
#include "rhi/CommandList.h"
#include "rhi/Device.h"
#include "rhi/FrameScheduler.h"
#include "rhi/TransientAllocator.h"
#include "scene/EmissionProfile.h"
#include "scene/EmitterPieces.h"
#include "scene/Ktx2.h"
#include "scene/SceneGraph.h"
#include "shared/Skinning.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <format>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

namespace vcpt::scene {

namespace {

// Stored radiance is in units of 100 cd/m² (decision 0012), as core.Emission divides.
constexpr float kNitsPerStoredUnit = 100.0F;

using graph::Usage;
using shared::GpuEmitter;
using shared::GpuGeometry;
using shared::GpuMaterial;

// Whether a primitive's triangles are opaque to ray queries. Thin glass panes are not (M10 step 3): a shadow ray's
// candidate loop must see a pane to pass it (core.Trace's segmentVisible), where an opaque triangle would end the
// query.
bool tracedOpaque(const Package& package, const Primitive& primitive) {
    const bool pane = primitive.material < package.materials.size() &&
                      (package.materials[primitive.material].flags & VCPT_MATERIAL_THIN_GLASS) != 0;
    return primitive.opaque != 0 && !pane;
}

static_assert(sizeof(VertexAttributes) == sizeof(shared::GpuVertexAttributes));
static_assert(offsetof(VertexAttributes, normal) == offsetof(shared::GpuVertexAttributes, normal));
static_assert(offsetof(VertexAttributes, tangent) == offsetof(shared::GpuVertexAttributes, tangent));
static_assert(offsetof(VertexAttributes, uv) == offsetof(shared::GpuVertexAttributes, uv));
static_assert(sizeof(VertexCurvature) == sizeof(shared::GpuVertexCurvature));
static_assert(sizeof(SkinInfluences) == 16); // read as one uint4 by passes.Skinning
static_assert(static_cast<uint32_t>(AlphaMode::Opaque) == VCPT_ALPHA_OPAQUE);
static_assert(static_cast<uint32_t>(AlphaMode::Mask) == VCPT_ALPHA_MASK);
static_assert(static_cast<uint32_t>(AlphaMode::Stochastic) == VCPT_ALPHA_STOCHASTIC);

constexpr VkBufferUsageFlags kBuildInput = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
constexpr size_t kMaxPrimitivesPerMesh = 256;
constexpr uint32_t kSkinningGroupSize = 64;

template <typename T>
std::span<const std::byte> bytesOf(const std::vector<T>& values) {
    return std::as_bytes(std::span(values));
}

uint64_t alignUp(uint64_t value, uint64_t alignment) {
    return alignment == 0 ? value : (value + alignment - 1) / alignment * alignment;
}

// Whether a material has any of GpuMaterialLayers.
bool hasLayers(const Material& material) {
    return material.anisotropyStrength > 0.0F || material.coatWeight > 0.0F;
}

// Whether some of the material's clear coat may be smooth (bsdf.Ggx's smoothFromRoughness): VCPT_MATERIAL_SMOOTH_COAT.
bool mayHaveSmoothCoat(const Material& material) {
    constexpr float kSmoothAlpha = 1e-3F;
    return material.coatWeight > 0.0F &&
           (material.coatRoughness * material.coatRoughness < kSmoothAlpha || material.coatRoughnessTexture != kNone);
}

// Nodes that a clip moves: every channel's target and everything below it.
std::vector<bool> animatedNodes(const Package& package) {
    std::vector<bool> animated(package.nodes.size(), false);
    for (const Animation& animation : package.animations) {
        for (const AnimationChannel& channel : animation.channels) {
            if (channel.node < animated.size()) {
                animated[channel.node] = true;
            }
        }
    }
    // A node is animated if any ancestor is; parents can come after children, so walk up from each.
    std::vector<bool> result(package.nodes.size(), false);
    for (uint32_t node = 0; node < package.nodes.size(); ++node) {
        for (uint32_t ancestor = node; ancestor != kNone; ancestor = package.nodes[ancestor].parent) {
            if (animated[ancestor]) {
                result[node] = true;
                break;
            }
        }
    }
    return result;
}

// A node's light group: its own name, or else its nearest named ancestor's, so a lamp object's child meshes switch
// with it. Empty for the default group.
const std::string& lightGroupOf(const Package& package, uint32_t node) {
    for (uint32_t ancestor = node; ancestor != kNone; ancestor = package.nodes[ancestor].parent) {
        if (!package.nodes[ancestor].lightGroup.empty()) {
            return package.nodes[ancestor].lightGroup;
        }
    }
    return package.nodes[node].lightGroup;
}

} // namespace

Result<std::unique_ptr<ScenePackage>> ScenePackage::create(const rhi::Device& device, rhi::ResourceManager& resources,
                                                           rhi::FrameScheduler& frames, const Package& package,
                                                           const PackageDesc& desc, uint64_t serial) {
    std::unique_ptr<ScenePackage> scene(new ScenePackage(device, resources));
    scene->m_name = desc.name;
    scene->m_serial = serial;
    scene->m_placement = desc.placement;
    scene->m_sceneGraph.nodes = package.nodes;
    scene->m_sceneGraph.skins = package.skins;
    scene->m_sceneGraph.animations = package.animations;
    scene->m_sceneGraph.rootNodes = package.rootNodes;

    // Vertex streams: the BLAS builds read positions and indices; shaders read all of them, and skinning reads the
    // bind pose and the influences. Each handle goes to the package as soon as it exists, so a later failure still
    // destroys it.
    for (const auto& [name, bytes, usage, handle] :
         {std::tuple{"positions", bytesOf(package.positions), kBuildInput, &scene->m_positions},
          std::tuple{"attributes", bytesOf(package.attributes), VkBufferUsageFlags{0}, &scene->m_attributes},
          std::tuple{"indices", bytesOf(package.indices), kBuildInput, &scene->m_indices}}) {
        auto buffer = scene->stageBuffer(name, bytes, usage);
        if (!buffer) {
            return std::unexpected(buffer.error());
        }
        *handle = *buffer;
    }
    if (!package.skinInfluences.empty()) {
        auto influences = scene->stageBuffer("skin influences", bytesOf(package.skinInfluences), 0);
        if (!influences) {
            return std::unexpected(influences.error());
        }
        scene->m_influences = *influences;
    }
    if (!package.curvatures.empty()) {
        auto curvatures = scene->stageBuffer("curvatures", bytesOf(package.curvatures), 0);
        if (!curvatures) {
            return std::unexpected(curvatures.error());
        }
        scene->m_curvatures = *curvatures;
    }
    const VkDeviceAddress positionsAddress = resources.buffer(scene->m_positions).address;
    const VkDeviceAddress attributesAddress = resources.buffer(scene->m_attributes).address;
    const VkDeviceAddress indicesAddress = resources.buffer(scene->m_indices).address;
    const VkDeviceAddress curvaturesAddress =
        scene->m_curvatures.isNull() ? VkDeviceAddress{0} : resources.buffer(scene->m_curvatures).address;

    // Textures, each in the format and with the mips the cooker chose. Inflating them (Zstd) one at a time was most of
    // a package's upload, and threads each inflating into a fresh buffer of their own mostly waited on the memory
    // manager. So every texture's header is read and its image and staging buffer made first, then the threads inflate
    // the textures straight into their staging buffers (cached host memory: Zstd reads back what it wrote).
    std::vector<Ktx2Texture> opened;
    opened.reserve(package.textures.size());
    std::vector<std::span<std::byte>> destinations;
    std::vector<uint32_t> textureSlots;
    for (size_t index = 0; index < package.textures.size(); ++index) {
        const Texture& texture = package.textures[index];
        auto image = Ktx2Texture::open(texture.ktx2);
        if (!image) {
            return makeError("texture {} ('{}'): {}", index, texture.name, image.error().message);
        }
        auto created = resources.createImage({
            .name = std::format("{} texture {}", desc.name, texture.name),
            .format = image->format(),
            .extent = {.width = image->width(), .height = image->height()},
            .mipLevels = image->levelCount(),
            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        });
        if (!created) {
            return std::unexpected(created.error());
        }
        scene->m_textures.push_back(*created);
        textureSlots.push_back(resources.image(*created).sampledSlot);
        auto staging = resources.createBuffer({.name = std::format("{} texture {} staging", desc.name, texture.name),
                                               .size = image->dataBytes(),
                                               .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                               .memory = rhi::MemoryUsage::UploadCached});
        if (!staging) {
            return std::unexpected(staging.error());
        }
        scene->m_uploads.push_back(Upload{.staging = *staging, .image = *created});
        destinations.emplace_back(static_cast<std::byte*>(resources.buffer(*staging).mapped), image->dataBytes());
        opened.push_back(std::move(*image));
    }
    const size_t firstTextureUpload = scene->m_uploads.size() - opened.size();
    std::vector<Result<std::vector<Ktx2Level>>> levels(opened.size(), std::unexpected(Error{}));
    parallelFor(opened.size(), hardwareThreads(),
                [&](size_t index) { levels[index] = opened[index].load(destinations[index]); });
    for (size_t index = 0; index < opened.size(); ++index) {
        if (!levels[index]) {
            return makeError("texture {} ('{}'): {}", index, package.textures[index].name,
                             levels[index].error().message);
        }
        Upload& upload = scene->m_uploads[firstTextureUpload + index];
        if (auto flushed = resources.flush(resources.buffer(upload.staging)); !flushed) {
            return std::unexpected(flushed.error());
        }
        for (uint32_t level = 0; level < levels[index]->size(); ++level) {
            upload.regions.push_back({.bufferOffset = (*levels[index])[level].offset, .mipLevel = level});
        }
    }

    // Materials, with texture references turned into bindless slots (0: none). The scene concatenates every
    // package's into each frame's material table.
    const auto slot = [&](uint32_t texture) {
        return texture == kNone ? 0U : textureSlots[texture];
    };
    // First the records of those with more than the material itself holds, in a buffer of their own.
    std::vector<shared::GpuMaterialLayers> layers;
    for (const Material& material : package.materials) {
        if (hasLayers(material)) {
            layers.push_back(
                {.anisotropyDirection = {std::cos(material.anisotropyRotation), std::sin(material.anisotropyRotation)},
                 .anisotropyStrength = material.anisotropyStrength,
                 .anisotropyTexture = slot(material.anisotropyTexture),
                 .coatWeight = material.coatWeight,
                 .coatRoughness = material.coatRoughness,
                 .coatNormalScale = material.coatNormalScale,
                 .coatTexture = slot(material.coatTexture),
                 .coatRoughnessTexture = slot(material.coatRoughnessTexture),
                 .coatNormalTexture = slot(material.coatNormalTexture)});
        }
    }
    VkDeviceAddress nextLayers = 0;
    if (!layers.empty()) {
        auto buffer = scene->stageBuffer("material layers", bytesOf(layers), 0);
        if (!buffer) {
            return std::unexpected(buffer.error());
        }
        scene->m_layers = *buffer;
        nextLayers = resources.buffer(scene->m_layers).address;
    }
    for (const Material& material : package.materials) {
        VkDeviceAddress materialLayers = 0;
        if (hasLayers(material)) {
            materialLayers = nextLayers;
            nextLayers += sizeof(shared::GpuMaterialLayers);
        }
        const EmissionProfile profile = emissionProfile(material);
        // Solid glass holds its absorption and dispersion where other materials hold their sheen (GpuMaterial).
        const bool glass = (material.flags & VCPT_MATERIAL_GLASS) != 0U;
        scene->m_materials.push_back(GpuMaterial{
            .baseColorFactor = material.baseColorFactor,
            .emissiveFactor = material.emissiveFactor,
            .emissiveStrength = material.emissiveStrength,
            .f82Tint = material.f82Tint,
            .metallicFactor = material.metallicFactor,
            .roughnessFactor = material.roughnessFactor,
            .ior = material.ior,
            .specularWeight = material.specularWeight,
            .normalScale = material.normalScale,
            .layers = materialLayers,
            .alphaCutoff = material.alphaCutoff,
            .baseColorTexture = slot(material.baseColorTexture),
            .metallicRoughnessTexture = slot(material.metallicRoughnessTexture),
            .normalTexture = slot(material.normalTexture),
            .emissionTexture = slot(material.emissionTexture),
            .emissionCosInner = profile.cosInner,
            .emissionCosOuter = profile.cosOuter,
            .flags = material.flags | (material.doubleSided != 0U ? VCPT_MATERIAL_DOUBLE_SIDED : 0U) |
                     (mayHaveSmoothCoat(material) ? VCPT_MATERIAL_SMOOTH_COAT : 0U) |
                     (static_cast<uint32_t>(material.alphaMode) << VCPT_MATERIAL_ALPHA_MODE_SHIFT),
            .normalSpreadTexture = slot(material.normalSpreadTexture),
            .mirrorMaxAlpha = material.mirrorMaxRoughness * material.mirrorMaxRoughness,
            .sheenOrAbsorption = glass ? material.absorption : material.sheenColor,
            .sheenRoughnessOrDispersion = glass ? material.dispersion : material.sheenRoughness,
        });
    }
    scene->m_materialCount = package.materials.size();
    if (scene->m_materials.empty()) {
        // A package without materials places nothing that uses one; this keeps its range nonempty.
        scene->m_materials.push_back(GpuMaterial{.baseColorFactor = {1.0F, 1.0F, 1.0F, 1.0F}});
    }

    // Instances: every placed mesh. A mesh node with a skin is a skinned instance with its own streams and BLAS;
    // the rest share one static BLAS per mesh.
    const std::vector<bool> animated = animatedNodes(package);
    std::vector<uint32_t> meshStaticBlas(package.meshes.size(), kNone);
    std::vector<uint32_t> meshFirstGeometry(package.meshes.size(), kNone);
    std::vector<GpuGeometry>& geometries = scene->m_geometryTable;
    const auto addGeometries = [&](const Mesh& mesh, VkDeviceAddress positions, VkDeviceAddress attributes,
                                   uint32_t meshFirstVertex) {
        const auto first = static_cast<uint32_t>(geometries.size());
        for (const Primitive& primitive : mesh.primitives) {
            const uint64_t vertex = uint64_t{primitive.firstVertex} - meshFirstVertex;
            geometries.push_back(GpuGeometry{
                .positions = positions + (vertex * sizeof(float3)),
                .previousPositions = positions + (vertex * sizeof(float3)),
                .attributes = attributes + (vertex * sizeof(VertexAttributes)),
                .indices = indicesAddress + (uint64_t{primitive.firstIndex} * sizeof(uint32_t)),
                // Skinned meshes (attributes 0 until patched each frame) keep the per-triangle fit: their bind pose's
                // curvature isn't the deformed surface's.
                .curvatures = attributes != 0 && curvaturesAddress != 0
                                  ? curvaturesAddress + (uint64_t{primitive.firstVertex} * sizeof(VertexCurvature))
                                  : VkDeviceAddress{0},
                .material = primitive.material,
                .flags = tracedOpaque(package, primitive) ? VCPT_GEOMETRY_OPAQUE : 0U,
                .triangleCount = primitive.indexCount / 3,
                .emitterOffset = VCPT_NO_EMITTER,
            });
        }
        return first;
    };

    // A primitive that is a flat delta mirror (the design notes): a metal (metallic from 0.999, as primary
    // surface replacement's mirrors) at raw GGX alpha below the delta cutoff (decision 0096's 1e-3), with no texture
    // for its base color, metallic-roughness or normals, every vertex within 0.1 mm of one plane, every normal along
    // it.
    const auto flatMirror = [&](const Primitive& primitive,
                                uint32_t index) -> std::optional<ScenePackage::MirrorPlane> {
        if (primitive.material >= package.materials.size() || primitive.indexCount < 3) {
            return std::nullopt;
        }
        const Material& material = package.materials[primitive.material];
        if (material.metallicFactor < 0.999F || material.roughnessFactor * material.roughnessFactor >= 1e-3F ||
            material.metallicRoughnessTexture != kNone || material.normalTexture != kNone ||
            material.baseColorTexture != kNone ||
            hasLayers(material) || // a stretched lobe isn't a mirror's, and a coat reflects on its own
            (material.flags & (VCPT_MATERIAL_GLASS | VCPT_MATERIAL_THIN_GLASS)) != 0U) {
            return std::nullopt;
        }
        const auto corner = [&](uint32_t i) {
            return package.positions[primitive.firstVertex + package.indices[primitive.firstIndex + i]];
        };
        float3 normal{0.0F, 0.0F, 0.0F};
        for (uint32_t t = 0; t + 2 < primitive.indexCount && length(normal) < 1e-12F; t += 3) {
            normal = cross(corner(t + 1) - corner(t), corner(t + 2) - corner(t));
        }
        if (length(normal) < 1e-12F) {
            return std::nullopt;
        }
        normal = normalize(normal);
        const float3 origin = corner(0);
        float3 facing{0.0F, 0.0F, 0.0F};
        for (uint32_t v = 0; v < primitive.vertexCount; ++v) {
            const float3 position = package.positions[primitive.firstVertex + v];
            if (std::abs(dot(position - origin, normal)) > 1e-4F) {
                return std::nullopt;
            }
            const float3 vertexNormal = unpackNormal(package.attributes[primitive.firstVertex + v].normal);
            if (std::abs(dot(vertexNormal, normal)) < 0.9999F) {
                return std::nullopt;
            }
            facing = facing + vertexNormal;
        }
        if (dot(facing, normal) < 0.0F) {
            normal = normal * -1.0F;
        }
        const float3 helper = std::abs(normal.x) < 0.9F ? float3{1.0F, 0.0F, 0.0F} : float3{0.0F, 1.0F, 0.0F};
        const float3 axisU = normalize(cross(helper, normal));
        const float3 axisV = cross(normal, axisU);
        float2 low{INFINITY, INFINITY};
        float2 high{-INFINITY, -INFINITY};
        for (uint32_t v = 0; v < primitive.vertexCount; ++v) {
            const float3 offset = package.positions[primitive.firstVertex + v] - origin;
            const float2 at{dot(offset, axisU), dot(offset, axisV)};
            low = min(low, at);
            high = max(high, at);
        }
        const float2 middle = (low + high) * 0.5F;
        return ScenePackage::MirrorPlane{.primitive = index,
                                         .normal = normal,
                                         .center = origin + (axisU * middle.x) + (axisV * middle.y),
                                         .axisU = axisU,
                                         .axisV = axisV,
                                         .halfU = (high.x - low.x) * 0.5F,
                                         .halfV = (high.y - low.y) * 0.5F};
    };

    for (const MeshInstance& placed : collectMeshInstances(package)) {
        const Mesh& mesh = package.meshes[placed.mesh];
        if (mesh.primitives.empty()) {
            continue;
        }
        if (mesh.primitives.size() > kMaxPrimitivesPerMesh) {
            return makeError("mesh {} ('{}') has {} primitives; the primary hit record holds at most {} per mesh "
                             "(decision 0011), so split it",
                             placed.mesh, mesh.name, mesh.primitives.size(), kMaxPrimitivesPerMesh);
        }
        Instance instance{.node = placed.node,
                          .animated = animated[placed.node],
                          .lightOnly = lightOnlyMesh(package, mesh),
                          .glass = std::ranges::any_of(mesh.primitives, [&](const Primitive& primitive) {
                              return primitive.material < package.materials.size() &&
                                     (package.materials[primitive.material].flags & VCPT_MATERIAL_GLASS) != 0;
                          })};
        instance.boundsMin = mesh.primitives.front().bounds.min;
        instance.boundsMax = mesh.primitives.front().bounds.max;
        if (mesh.skinned == 0) {
            for (uint32_t index = 0; index < mesh.primitives.size(); ++index) {
                if (std::optional<ScenePackage::MirrorPlane> mirror = flatMirror(mesh.primitives[index], index)) {
                    instance.mirrors.push_back(*mirror);
                }
            }
        }
        for (const Primitive& primitive : mesh.primitives) {
            instance.boundsMin = min(instance.boundsMin, primitive.bounds.min);
            instance.boundsMax = max(instance.boundsMax, primitive.bounds.max);
        }
        const std::string& group = lightGroupOf(package, placed.node);
        if (!group.empty()) {
            const auto found = std::ranges::find(scene->m_lightGroupNames, group);
            instance.lightGroup = static_cast<uint32_t>(found - scene->m_lightGroupNames.begin());
            if (found == scene->m_lightGroupNames.end()) {
                scene->m_lightGroupNames.push_back(group);
            }
        }
        const uint32_t skin = package.nodes[placed.node].skin;
        if (mesh.skinned != 0 && skin != kNone) {
            // Skinned: its vertices are skinned into the package's space every frame, so its geometries point at
            // this instance's skinned streams (patched each frame) and it has its own BLAS.
            uint32_t firstVertex = mesh.primitives.front().firstVertex;
            uint32_t lastVertex = firstVertex;
            for (const Primitive& primitive : mesh.primitives) {
                firstVertex = std::min(firstVertex, primitive.firstVertex);
                lastVertex = std::max(lastVertex, primitive.firstVertex + primitive.vertexCount);
            }
            SkinnedInstance skinned{
                .name = std::format("{} {} #{}", desc.name, mesh.name, scene->m_skinned.size()),
                .instance = static_cast<uint32_t>(scene->m_instances.size()),
                .skin = skin,
                .calabiYau = package.skins[skin].name == kCalabiYauSkin,
                .firstVertex = firstVertex,
                .vertexCount = lastVertex - firstVertex,
            };
            std::vector<rhi::TriangleGeometry> buildGeometries;
            for (const Primitive& primitive : mesh.primitives) {
                skinned.vertexOffsets.push_back(uint64_t{primitive.firstVertex} - firstVertex);
                skinned.indices.push_back(indicesAddress + (uint64_t{primitive.firstIndex} * sizeof(uint32_t)));
                skinned.triangleCounts.push_back(primitive.indexCount / 3);
                skinned.opaque.push_back(tracedOpaque(package, primitive));
                buildGeometries.push_back(rhi::TriangleGeometry{.vertexCount = primitive.vertexCount,
                                                                .triangleCount = primitive.indexCount / 3,
                                                                .opaque = tracedOpaque(package, primitive)});
            }
            skinned.sizes = rhi::buildSizes(
                device, {.geometries = buildGeometries, .flags = {.preferFastBuild = true, .allowUpdate = true}});
            auto blas = resources.createAccelerationStructure(
                {.name = std::format("skinned blas {}", skinned.name), .size = skinned.sizes.structure});
            if (!blas) {
                return std::unexpected(blas.error());
            }
            skinned.blas = *blas;
            skinned.firstGeometry = addGeometries(mesh, 0, 0, firstVertex); // patched every frame
            instance.firstGeometry = skinned.firstGeometry;
            instance.skinned = static_cast<uint32_t>(scene->m_skinned.size());
            instance.animated = true;
            scene->m_skinned.push_back(std::move(skinned));
        } else {
            if (meshStaticBlas[placed.mesh] == kNone) {
                meshFirstGeometry[placed.mesh] = addGeometries(mesh, positionsAddress, attributesAddress, 0);
                StaticBlas blas{.flags = {.preferFastTrace = true, .allowCompaction = true}};
                for (const Primitive& primitive : mesh.primitives) {
                    blas.geometries.push_back(rhi::TriangleGeometry{
                        .positions = positionsAddress + (uint64_t{primitive.firstVertex} * sizeof(float3)),
                        .vertexCount = primitive.vertexCount,
                        .indices = indicesAddress + (uint64_t{primitive.firstIndex} * sizeof(uint32_t)),
                        .triangleCount = primitive.indexCount / 3,
                        .opaque = tracedOpaque(package, primitive),
                    });
                }
                const rhi::BuildSizes sizes =
                    rhi::buildSizes(device, {.geometries = blas.geometries, .flags = blas.flags});
                auto structure = resources.createAccelerationStructure(
                    {.name = std::format("{} blas {}", desc.name, mesh.name), .size = sizes.structure});
                if (!structure) {
                    return std::unexpected(structure.error());
                }
                blas.structure = *structure;
                blas.buildScratch = sizes.buildScratch;
                meshStaticBlas[placed.mesh] = static_cast<uint32_t>(scene->m_staticBlases.size());
                scene->m_staticBlases.push_back(std::move(blas));
            }
            instance.firstGeometry = meshFirstGeometry[placed.mesh];
            instance.staticBlas = meshStaticBlas[placed.mesh];
        }
        // Emitters: every triangle of every primitive whose material emits (plan: Emitter records), or each of its
        // pieces when the package divides large emitters (PackageDesc::emitterPieceSize). Shaders rebuild their
        // positions from the scene tables; the power here, from the placed rest pose, only weighs their selection.
        const float3x4 restToWorld = mulAffine(desc.placement, placed.objectToWorld);
        uint32_t emitterOffset = 0;
        for (uint32_t p = 0; p < mesh.primitives.size(); ++p) {
            const Primitive& primitive = mesh.primitives[p];
            const Material& material = package.materials[primitive.material];
            const float3 emitted = material.emissiveFactor * (material.emissiveStrength / kNitsPerStoredUnit);
            // A display-only emitter shows only to the camera and is never light sampled (decision 0100).
            if (!(luminance(emitted) > 0.0F) || (material.flags & VCPT_MATERIAL_DISPLAY_ONLY) != 0) {
                continue;
            }
            if (instance.firstEmitter == VCPT_NO_EMITTER) {
                instance.firstEmitter = static_cast<uint32_t>(scene->m_emitters.size());
                instance.emitterBoundsMin = float3{INFINITY, INFINITY, INFINITY};
                instance.emitterBoundsMax = float3{-INFINITY, -INFINITY, -INFINITY};
            }
            const uint32_t triangleCount = primitive.indexCount / 3;
            const auto triangleCorners = [&](uint32_t t) {
                std::array<float3, 3> corners{};
                for (uint32_t k = 0; k < 3; ++k) {
                    const uint32_t index = package.indices[primitive.firstIndex + (t * 3) + k];
                    corners[k] = transformPoint(restToWorld, package.positions[primitive.firstVertex + index]);
                }
                return corners;
            };
            // Instances of a mesh share its geometries, so the first to place this one decides its divisions.
            GpuGeometry& geometry = geometries[instance.firstGeometry + p];
            if (geometry.emitterOffset == VCPT_NO_EMITTER) {
                float longestEdge = 0.0F;
                for (uint32_t t = 0; t < triangleCount; ++t) {
                    const std::array<float3, 3> corners = triangleCorners(t);
                    for (uint32_t k = 0; k < 3; ++k) {
                        longestEdge = std::max(longestEdge, length(corners[(k + 1) % 3] - corners[k]));
                    }
                }
                const uint32_t divisions = emitterDivisions(longestEdge, desc.emitterPieceSize);
                geometry.flags |= (divisions - 1) << VCPT_GEOMETRY_EMITTER_DIVISIONS_SHIFT;
            }
            geometry.emitterOffset = emitterOffset;
            const uint32_t n =
                ((geometry.flags >> VCPT_GEOMETRY_EMITTER_DIVISIONS_SHIFT) & VCPT_GEOMETRY_EMITTER_DIVISIONS_MASK) + 1;
            const std::vector<EmitterPieceCell> cells = emitterPieceCells(n);
            const bool twoSided = material.doubleSided != 0;
            // A profile narrows the emission: Ψ replaces π in the power, and nothing leaves past its outer angle, so
            // that bounds the light BVH's emission cone exactly (plan: Emission profiles).
            const EmissionProfile profile = emissionProfile(material);
            const auto psi = static_cast<float>(emissionProfilePower(profile));
            for (uint32_t t = 0; t < triangleCount; ++t) {
                const std::array<float3, 3> corners = triangleCorners(t);
                for (uint32_t k = 0; k < 3; ++k) {
                    const uint32_t index = package.indices[primitive.firstIndex + (t * 3) + k];
                    const float3& local = package.positions[primitive.firstVertex + index];
                    instance.emitterBoundsMin = min(instance.emitterBoundsMin, local);
                    instance.emitterBoundsMax = max(instance.emitterBoundsMax, local);
                }
                // A textured emitter's average radiance is the factor times the texture's average over the triangle,
                // which the cooker integrated (zero where the triangle covers only black texels: never selected). Its
                // pieces take the triangle's average: the power only weighs selection, so a piece's own average would
                // sample better, never more correctly.
                const float3 average = primitive.firstEmissionAverage != kNone
                                           ? emitted * package.emissionAverages[primitive.firstEmissionAverage + t]
                                           : emitted;
                for (const EmitterPieceCell& cell : cells) {
                    const std::array<float2, 3> weights = emitterPieceCorners(n, cell);
                    std::array<float3, 3> piece{};
                    for (size_t k = 0; k < 3; ++k) {
                        const float2 b = weights[k];
                        piece[k] = (corners[0] * (1.0F - b.x - b.y)) + (corners[1] * b.x) + (corners[2] * b.y);
                    }
                    const float area = 0.5F * length(cross(piece[1] - piece[0], piece[2] - piece[0]));
                    // Area × average radiance × Ψ (π for a Lambertian emitter, its ∫cos dω), doubled when both faces
                    // emit. Kept per channel, so a colored light group multiplier weighs it exactly.
                    const float3 rgbPower = average * (area * psi * (twoSided ? 2.0F : 1.0F));
                    const float power = luminance(rgbPower);
                    instance.emitterRgbPower = instance.emitterRgbPower + rgbPower;
                    scene->m_emitters.push_back(Emitter{
                        .record = GpuEmitter{.instance = static_cast<uint32_t>(scene->m_instances.size()),
                                             .geometry = instance.firstGeometry + p,
                                             .primitive = t,
                                             .flags = (twoSided ? VCPT_EMITTER_TWO_SIDED : 0U) |
                                                      (n > 1 ? emitterPieceFlags(cell) : 0U)},
                        .rgbPower = rgbPower,
                        .power = power,
                        .bounds = triangleLightBounds(piece, power, twoSided, profile.cosOuter),
                    });
                }
            }
            emitterOffset += triangleCount * n * n;
        }
        scene->m_instances.push_back(instance);
    }
    if (scene->m_instances.empty()) {
        return makeError("package '{}' places no mesh, so there's nothing to trace", desc.name);
    }

    if (!scene->m_staticBlases.empty()) {
        auto queries =
            rhi::CompactionQueries::create(device, frames, static_cast<uint32_t>(scene->m_staticBlases.size()),
                                           std::format("{} compaction queries", desc.name));
        if (!queries) {
            return std::unexpected(queries.error());
        }
        scene->m_compactionQueries.emplace(std::move(*queries));
    }
    return scene;
}

ScenePackage::~ScenePackage() {
    for (const Upload& upload : m_uploads) {
        m_resources.destroy(upload.staging);
    }
    retire();
    for (const StaticBlas& blas : m_staticBlases) {
        m_resources.destroy(blas.structure);
    }
    for (const SkinnedInstance& skinned : m_skinned) {
        m_resources.destroy(skinned.blas);
    }
    for (const rhi::ImageHandle texture : m_textures) {
        m_resources.destroy(texture);
    }
    for (const rhi::BufferHandle buffer :
         {m_positions, m_attributes, m_indices, m_influences, m_curvatures, m_layers}) {
        m_resources.destroy(buffer);
    }
}

Result<rhi::BufferHandle> ScenePackage::stageBuffer(const std::string& name, std::span<const std::byte> bytes,
                                                    VkBufferUsageFlags usage) {
    // A zero-byte stream (a package without that data) still gets a small buffer, so every address is valid.
    const uint64_t size = std::max<uint64_t>(bytes.size(), 16);
    const std::string fullName = std::format("{} {}", m_name, name);
    auto buffer =
        m_resources.createBuffer({.name = fullName, .size = size, .usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT});
    if (!buffer) {
        return std::unexpected(buffer.error());
    }
    auto staging = m_resources.createBuffer({.name = fullName + " staging",
                                             .size = size,
                                             .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             .memory = rhi::MemoryUsage::Upload});
    if (!staging) {
        m_resources.destroy(*buffer);
        return std::unexpected(staging.error());
    }
    const rhi::Buffer& stagingBuffer = m_resources.buffer(*staging);
    std::memset(stagingBuffer.mapped, 0, size);
    if (!bytes.empty()) {
        std::memcpy(stagingBuffer.mapped, bytes.data(), bytes.size());
    }
    if (auto flushed = m_resources.flush(stagingBuffer); !flushed) {
        return std::unexpected(flushed.error());
    }
    m_uploads.push_back(Upload{.staging = *staging, .buffer = *buffer, .size = size});
    return *buffer;
}

void ScenePackage::retire() {
    for (const rhi::BufferHandle buffer : m_retiringBuffers) {
        m_resources.destroy(buffer);
    }
    m_retiringBuffers.clear();
    for (const rhi::AccelerationStructureHandle structure : m_retiringStructures) {
        m_resources.destroy(structure);
    }
    m_retiringStructures.clear();
}

bool ScenePackage::emittersMove() const {
    const bool clip = m_animation.clip < m_sceneGraph.animations.size();
    return std::ranges::any_of(m_instances, [&](const Instance& instance) {
        return instance.firstEmitter != VCPT_NO_EMITTER && (instance.skinned != kNone || (clip && instance.animated));
    });
}

// The nodes' transforms in the package's space for this frame's animation state.
std::vector<float3x4> ScenePackage::posedWorldTransforms() const {
    std::vector<NodePose> pose = restPose(m_sceneGraph);
    if (m_animation.clip < m_sceneGraph.animations.size()) {
        sampleAnimation(m_sceneGraph.animations[m_animation.clip], m_animation.time, pose);
    }
    return computeWorldTransforms(m_sceneGraph, pose);
}

// This frame's object-to-world transforms from the animation state and the placement. Skinned instances take the
// placement alone: their vertices are skinned into the package's space (glTF ignores a skinned mesh node's own
// transform).
void ScenePackage::updatePose() {
    const std::vector<float3x4> world = posedWorldTransforms();
    const bool clipChanged = m_animation.clip != m_lastClip;
    for (Instance& instance : m_instances) {
        const float3x4 current = instance.skinned != kNone ? m_placement : mulAffine(m_placement, world[instance.node]);
        // The first frame has no previous transform, and a clip change is a jump: no motion either way.
        instance.motionReset = m_firstPose || (clipChanged && instance.animated);
        instance.previousObjectToWorld = instance.motionReset ? current : instance.objectToWorld;
        instance.objectToWorld = current;
    }
    if (clipChanged) {
        for (SkinnedInstance& skinned : m_skinned) {
            skinned.built = false; // a jump between clips is too large for a refit
        }
    }
    m_lastClip = m_animation.clip;
    m_firstPose = false;
}

Result<> ScenePackage::declareBuilds(graph::RenderGraph& graph) {
    if (m_compaction == Compaction::NotBuilt) {
        declareUploads(graph);
        declareStaticBlasBuilds(graph);
        m_compaction = m_staticBlases.empty() ? Compaction::Done : Compaction::AwaitingSizes;
    } else if (m_compaction == Compaction::AwaitingSizes) {
        return declareCompaction(graph);
    }
    return {};
}

void ScenePackage::appendReads(graph::RenderGraph& graph, std::vector<graph::Access>& reads) const {
    appendBlasReads(graph, reads, Usage::AccelStructRead);
    for (const rhi::BufferHandle buffer : {m_positions, m_attributes, m_indices}) {
        reads.push_back(use(graph.importBuffer(buffer), Usage::ComputeRead));
    }
    if (!m_curvatures.isNull()) {
        reads.push_back(use(graph.importBuffer(m_curvatures), Usage::ComputeRead));
    }
    if (!m_layers.isNull()) {
        reads.push_back(use(graph.importBuffer(m_layers), Usage::ComputeRead));
    }
    for (const rhi::ImageHandle texture : m_textures) {
        reads.push_back(use(graph.importImage(texture), Usage::ComputeSampled));
    }
}

void ScenePackage::appendBlasReads(graph::RenderGraph& graph, std::vector<graph::Access>& accesses,
                                   graph::Usage usage) const {
    for (const StaticBlas& blas : m_staticBlases) {
        accesses.push_back(use(graph.importBuffer(m_resources.accelerationStructure(blas.structure).buffer), usage));
    }
    for (const SkinnedInstance& skinned : m_skinned) {
        accesses.push_back(use(graph.importBuffer(m_resources.accelerationStructure(skinned.blas).buffer), usage));
    }
}

VkDeviceAddress ScenePackage::blasAddress(const Instance& instance) const {
    const rhi::AccelerationStructureHandle blas =
        instance.skinned != kNone ? m_skinned[instance.skinned].blas : m_staticBlases[instance.staticBlas].structure;
    return m_resources.accelerationStructure(blas).address;
}

std::vector<std::string> ScenePackage::persistentResourceNames() const {
    std::vector<std::string> names;
    names.reserve(m_skinned.size());
    for (size_t s = 0; s < m_skinned.size(); ++s) {
        names.push_back(std::format("skinned attributes {}.{}", m_serial, s));
    }
    return names;
}

uint64_t ScenePackage::blasBytes() const {
    uint64_t bytes = 0;
    for (const StaticBlas& blas : m_staticBlases) {
        bytes += m_resources.accelerationStructure(blas.structure).desc.size;
    }
    return bytes;
}

void ScenePackage::declareUploads(graph::RenderGraph& graph) {
    std::vector<graph::Access> accesses;
    struct Copy {
        graph::BufferRef staging;
        graph::BufferRef buffer;
        graph::ImageRef image;
        const Upload* upload = nullptr;
    };
    std::vector<Copy> copies;
    for (const Upload& upload : m_uploads) {
        Copy copy{.staging = graph.importBuffer(upload.staging), .upload = &upload};
        accesses.push_back(use(copy.staging, Usage::TransferSrc));
        if (!upload.image.isNull()) {
            copy.image = graph.importImage(upload.image);
            accesses.push_back(use(copy.image, Usage::TransferDst));
        } else {
            copy.buffer = graph.importBuffer(upload.buffer);
            accesses.push_back(use(copy.buffer, Usage::TransferDst));
        }
        copies.push_back(copy);
    }
    graph.addPass(std::format("{} upload", m_name), std::move(accesses),
                  [copies = std::move(copies)](graph::PassContext& context) -> Result<> {
                      for (const Copy& copy : copies) {
                          if (!copy.upload->image.isNull()) {
                              context.commands().copyBufferToImage(context.buffer(copy.staging),
                                                                   context.image(copy.image), copy.upload->regions);
                          } else {
                              context.commands().copyBuffer(context.buffer(copy.staging), context.buffer(copy.buffer),
                                                            copy.upload->size);
                          }
                      }
                      return {};
                  });
    // The staging buffers are done after this frame. The uploads' regions stay alive until the pass has recorded.
    for (const Upload& upload : m_uploads) {
        m_retiringBuffers.push_back(upload.staging);
    }
}

void ScenePackage::declareStaticBlasBuilds(graph::RenderGraph& graph) {
    if (m_staticBlases.empty()) {
        return;
    }
    // Every BLAS builds in one pass, each in its own region of one scratch buffer, so they don't wait on each other.
    const uint64_t alignment = m_device.limits().accelerationStructureScratchAlignment;
    std::vector<uint64_t> scratchOffsets;
    uint64_t scratchSize = 0;
    for (const StaticBlas& blas : m_staticBlases) {
        scratchOffsets.push_back(scratchSize);
        scratchSize = alignUp(scratchSize + blas.buildScratch, alignment);
    }
    const graph::BufferRef scratch = graph.createBuffer({.name = std::format("{} blas scratch {}", m_name, m_serial),
                                                         .size = std::max<uint64_t>(scratchSize, alignment),
                                                         .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                         .alignment = alignment});
    std::vector<graph::Access> accesses = {use(graph.importBuffer(m_positions), Usage::AccelStructBuildInput),
                                           use(graph.importBuffer(m_indices), Usage::AccelStructBuildInput),
                                           use(scratch, Usage::AccelStructScratch)};
    for (const StaticBlas& blas : m_staticBlases) {
        accesses.push_back(
            use(graph.importBuffer(m_resources.accelerationStructure(blas.structure).buffer), Usage::AccelStructBuild));
    }
    graph.addPass(std::format("{} blas builds", m_name), std::move(accesses),
                  [this, scratch, offsets = std::move(scratchOffsets)](graph::PassContext& context) -> Result<> {
                      const VkDeviceAddress base = context.buffer(scratch).address;
                      for (size_t i = 0; i < m_staticBlases.size(); ++i) {
                          const StaticBlas& blas = m_staticBlases[i];
                          context.commands().buildAccelerationStructure(
                              m_resources.accelerationStructure(blas.structure),
                              {.geometries = blas.geometries, .flags = blas.flags}, base + offsets[i]);
                      }
                      return {};
                  });

    std::vector<graph::Access> queried;
    queried.reserve(m_staticBlases.size());
    for (const StaticBlas& blas : m_staticBlases) {
        queried.push_back(use(graph.importBuffer(m_resources.accelerationStructure(blas.structure).buffer),
                              Usage::AccelStructBuildRead));
    }
    graph.addPass(std::format("{} blas compacted sizes", m_name), std::move(queried),
                  [this](graph::PassContext& context) -> Result<> {
                      std::vector<const rhi::AccelerationStructure*> structures;
                      structures.reserve(m_staticBlases.size());
                      for (const StaticBlas& blas : m_staticBlases) {
                          structures.push_back(&m_resources.accelerationStructure(blas.structure));
                      }
                      if (!m_compactionQueries.has_value()) {
                          return makeError("package '{}' has no compaction queries", m_name);
                      }
                      context.commands().writeCompactedSizes(structures, *m_compactionQueries);
                      return {};
                  });
}

// Compaction: a build-time choice the plan makes for every static BLAS (Scene, assets, and acceleration structures >
// Acceleration structures). Reference: NVIDIA, "Best Practices: Using NVIDIA RTX Ray Tracing" (2023), "Compaction".
Result<> ScenePackage::declareCompaction(graph::RenderGraph& graph) {
    if (!m_compactionQueries.has_value()) {
        return makeError("package '{}' has no compaction queries", m_name);
    }
    auto sizes = m_compactionQueries->tryRead(static_cast<uint32_t>(m_staticBlases.size()));
    if (!sizes) {
        return std::unexpected(sizes.error());
    }
    if (!sizes->has_value()) {
        return {}; // the build frame hasn't completed yet
    }
    std::vector<std::pair<rhi::AccelerationStructureHandle, rhi::AccelerationStructureHandle>> copies;
    std::vector<graph::Access> accesses;
    for (size_t i = 0; i < m_staticBlases.size(); ++i) {
        const rhi::AccelerationStructure& original = m_resources.accelerationStructure(m_staticBlases[i].structure);
        auto compacted = m_resources.createAccelerationStructure(
            {.name = original.desc.name + " (compacted)", .size = (**sizes)[i]});
        if (!compacted) {
            return std::unexpected(compacted.error());
        }
        accesses.push_back(use(graph.importBuffer(original.buffer), Usage::AccelStructBuildRead));
        accesses.push_back(
            use(graph.importBuffer(m_resources.accelerationStructure(*compacted).buffer), Usage::AccelStructBuild));
        copies.emplace_back(m_staticBlases[i].structure, *compacted);
        m_retiringStructures.push_back(m_staticBlases[i].structure);
        m_staticBlases[i].structure = *compacted;
    }
    graph.addPass(std::format("{} blas compaction", m_name), std::move(accesses),
                  [this, copies = std::move(copies)](graph::PassContext& context) -> Result<> {
                      for (const auto& [source, destination] : copies) {
                          context.commands().copyCompacted(m_resources.accelerationStructure(source),
                                                           m_resources.accelerationStructure(destination));
                      }
                      return {};
                  });
    m_compaction = Compaction::Done;
    return {};
}

// Compute skinning, then a refit (or every kSkinnedRebuildInterval frames and on a clip change, a rebuild) of each
// skinned instance's BLAS from the skinned positions. The positions are a graph history buffer: last frame's version
// is the previous positions motion vectors need (plan: GPU data layout, "Previous positions").
Result<> ScenePackage::declareSkinning(graph::RenderGraph& graph, rhi::TransientAllocator& transient,
                                       const SkinningPipelines& pipelines, std::span<GpuGeometry> geometries,
                                       SceneBindings& bindings) {
    if (m_skinned.empty()) {
        return {};
    }
    const std::vector<float3x4> world = posedWorldTransforms();
    const VkDeviceAddress bindPositions = m_resources.buffer(m_positions).address;
    const VkDeviceAddress bindAttributes = m_resources.buffer(m_attributes).address;
    const VkDeviceAddress influences = m_resources.buffer(m_influences).address;

    struct Build {
        graph::BufferRef positions;
        uint32_t skinned = 0;
        bool update = false;
    };
    std::vector<Build> builds;
    std::vector<graph::Access> buildAccesses = {use(graph.importBuffer(m_indices), Usage::AccelStructBuildInput)};
    const uint64_t alignment = m_device.limits().accelerationStructureScratchAlignment;
    std::vector<uint64_t> scratchOffsets;
    uint64_t scratchSize = 0;

    for (uint32_t s = 0; s < m_skinned.size(); ++s) {
        SkinnedInstance& skinned = m_skinned[s];
        // Named by the package's serial, so a package added later never inherits another's history.
        const graph::HistoryBuffer positions = graph.historyBuffer({
            .name = std::format("skinned positions {}.{}", m_serial, s),
            .size = uint64_t{skinned.vertexCount} * sizeof(float3),
            .usage = kBuildInput | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, // copied out by tests and captures
        });
        // Persistent: a frame may skin without any pass reading the result. GpuScene releases it with the package.
        const graph::BufferRef attributes = graph.persistentBuffer({
            .name = std::format("skinned attributes {}.{}", m_serial, s),
            .size = uint64_t{skinned.vertexCount} * sizeof(VertexAttributes),
        });
        const std::vector<float3x4> palette = jointPalette(m_sceneGraph.skins[skinned.skin], world);
        auto paletteMemory = transient.allocate(std::max<size_t>(palette.size(), 1) * sizeof(float3x4));
        if (!paletteMemory) {
            return std::unexpected(paletteMemory.error());
        }
        std::memcpy(paletteMemory->cpu, palette.data(), palette.size() * sizeof(float3x4));
        const shared::SkinningParams params{
            .bindPositions = bindPositions + (uint64_t{skinned.firstVertex} * sizeof(float3)),
            .bindAttributes = bindAttributes + (uint64_t{skinned.firstVertex} * sizeof(VertexAttributes)),
            .influences = influences + (uint64_t{skinned.firstVertex} * sizeof(SkinInfluences)),
            .palette = paletteMemory->address,
            .positions = graph.buffer(positions.current).address,
            .attributes = graph.buffer(attributes).address,
            .vertexCount = skinned.vertexCount,
            .jointCount = static_cast<uint32_t>(palette.size()),
        };
        graph.addPass(std::format("skinning {}", skinned.name),
                      {use(graph.importBuffer(m_positions), Usage::ComputeRead),
                       use(graph.importBuffer(m_attributes), Usage::ComputeRead),
                       use(graph.importBuffer(m_influences), Usage::ComputeRead),
                       use(positions.current, Usage::ComputeWrite), use(attributes, Usage::ComputeWrite)},
                      [pipeline = skinned.calabiYau ? pipelines.calabiYau : pipelines.linear,
                       params](graph::PassContext& context) -> Result<> {
                          return context.commands().dispatch(
                              pipeline, params, (params.vertexCount + kSkinningGroupSize - 1) / kSkinningGroupSize);
                      });

        // Point this instance's geometries at this frame's streams. Before a previous frame exists, the previous
        // positions are the current ones (no motion).
        const VkDeviceAddress current = graph.buffer(positions.current).address;
        const VkDeviceAddress previous = positions.previousValid ? graph.buffer(positions.previous).address : current;
        const VkDeviceAddress attributeBase = graph.buffer(attributes).address;
        for (size_t p = 0; p < skinned.vertexOffsets.size(); ++p) {
            GpuGeometry& geometry = geometries[skinned.firstGeometry + p];
            geometry.positions = current + (skinned.vertexOffsets[p] * sizeof(float3));
            geometry.previousPositions = previous + (skinned.vertexOffsets[p] * sizeof(float3));
            geometry.attributes = attributeBase + (skinned.vertexOffsets[p] * sizeof(VertexAttributes));
        }
        bindings.reads.push_back(use(positions.current, Usage::ComputeRead));
        bindings.reads.push_back(use(positions.previous, Usage::ComputeRead));
        bindings.reads.push_back(use(attributes, Usage::ComputeRead));
        bindings.skinnedPositions.push_back(positions.current);

        const bool update = skinned.built && skinned.framesSinceBuild < GpuScene::kSkinnedRebuildInterval;
        skinned.framesSinceBuild = update ? skinned.framesSinceBuild + 1 : 0;
        skinned.built = true;
        builds.push_back(Build{.positions = positions.current, .skinned = s, .update = update});
        buildAccesses.push_back(use(positions.current, Usage::AccelStructBuildInput));
        buildAccesses.push_back(use(graph.importBuffer(m_resources.accelerationStructure(skinned.blas).buffer),
                                    update ? Usage::AccelStructUpdate : Usage::AccelStructBuild));
        scratchOffsets.push_back(scratchSize);
        scratchSize =
            alignUp(scratchSize + (update ? skinned.sizes.updateScratch : skinned.sizes.buildScratch), alignment);
    }

    const graph::BufferRef scratch =
        graph.createBuffer({.name = std::format("{} skinned blas scratch {}", m_name, m_serial),
                            .size = std::max<uint64_t>(scratchSize, alignment),
                            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            .alignment = alignment});
    buildAccesses.push_back(use(scratch, Usage::AccelStructScratch));
    graph.addPass(std::format("{} skinned blas refits", m_name), std::move(buildAccesses),
                  [this, builds = std::move(builds), scratch,
                   offsets = std::move(scratchOffsets)](graph::PassContext& context) -> Result<> {
                      const VkDeviceAddress base = context.buffer(scratch).address;
                      for (size_t i = 0; i < builds.size(); ++i) {
                          const SkinnedInstance& skinned = m_skinned[builds[i].skinned];
                          const VkDeviceAddress positions = context.buffer(builds[i].positions).address;
                          std::vector<rhi::TriangleGeometry> geometries;
                          geometries.reserve(skinned.vertexOffsets.size());
                          for (size_t p = 0; p < skinned.vertexOffsets.size(); ++p) {
                              geometries.push_back(rhi::TriangleGeometry{
                                  .positions = positions + (skinned.vertexOffsets[p] * sizeof(float3)),
                                  .vertexCount = skinned.vertexCount - static_cast<uint32_t>(skinned.vertexOffsets[p]),
                                  .indices = skinned.indices[p],
                                  .triangleCount = skinned.triangleCounts[p],
                                  .opaque = skinned.opaque[p],
                              });
                          }
                          const rhi::BottomLevelBuild build{.geometries = geometries,
                                                            .flags = {.preferFastBuild = true, .allowUpdate = true}};
                          const rhi::AccelerationStructure& blas = m_resources.accelerationStructure(skinned.blas);
                          if (builds[i].update) {
                              context.commands().updateAccelerationStructure(blas, build, base + offsets[i]);
                          } else {
                              context.commands().buildAccelerationStructure(blas, build, base + offsets[i]);
                          }
                      }
                      return {};
                  });
    return {};
}

} // namespace vcpt::scene
