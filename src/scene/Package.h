#pragma once

// The cooked scene package (.vcscene): what the offline cooker writes and the engine loads straight into GPU buffers
// (the design notes, "Cooked package").
//
// File layout, little-endian:
// - A header: the magic "VCSC", the format version, the cooker version, and the section count.
// - A section table: each entry holds a kind, an offset, a size and a 64-bit XXH3 hash of the section's bytes.
// - The sections, each starting on a 16-byte boundary. Bulk arrays inside a section also start on 16-byte
//   boundaries, so vertex data can be uploaded as is.
// The reader rejects other versions, truncation and hash mismatches, then validates every cross-reference.

#include "core/Error.h"
#include "core/Math.h"
#include "shared/Scene.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vcpt::scene {

// Bumped whenever any section's layout changes; the reader accepts exactly this version.
constexpr uint32_t kPackageVersion = 13;

// "No reference" for every index field.
constexpr uint32_t kNone = 0xFFFFFFFFU;

// One vertex's shading attributes, as the GPU reads them.
struct VertexAttributes {
    uint32_t normal = 0;  // octahedral, two 16-bit snorm components
    uint32_t tangent = 0; // octahedral, 16 + 15 bits snorm, the bitangent sign in the top bit
    float2 uv;
};
static_assert(sizeof(VertexAttributes) == 16);

// One vertex's curvature tensor K in object space: the normal's change along a tangent step, dn = K dp, symmetric and
// with K n = 0. Six halves (xx, xy, xz, yy, yz, zz), two to a word, the first in the low 16 bits; as the GPU reads them
// (GpuVertexCurvature). Cooked per vertex by Rusinkiewicz 2004's section 4 (tools/cooker/MeshCooking.cpp).
struct VertexCurvature {
    std::array<uint32_t, 3> halves{};
};
static_assert(sizeof(VertexCurvature) == 12);

// A skinned vertex's four joint influences. Weights are unorm16 and sum to 65535.
struct SkinInfluences {
    std::array<uint16_t, 4> joints{};
    std::array<uint16_t, 4> weights{};
};
static_assert(sizeof(SkinInfluences) == 16);

struct Bounds {
    float3 min;
    float3 max;
};

// One draw's worth of a mesh: one material, a range of the package's vertex streams and of its index stream.
// Indices are relative to firstVertex.
struct Primitive {
    uint32_t material = kNone;
    uint32_t firstVertex = 0;
    uint32_t vertexCount = 0;
    uint32_t firstIndex = 0;
    uint32_t indexCount = 0;
    uint32_t opaque = 1; // 1 when the material is opaque: the BLAS geometry gets the OPAQUE flag
    Bounds bounds;
    // When the material has an emission texture: this primitive's first entry in Package::emissionAverages, one per
    // triangle. Otherwise kNone.
    uint32_t firstEmissionAverage = kNone;
};

struct Mesh {
    std::string name;
    uint32_t skinned = 0; // 1 when its vertices have SkinInfluences
    std::vector<Primitive> primitives;
};

enum class AlphaMode : uint8_t { Opaque, Mask, Stochastic };

// NormalSpread: a normal map's spread, cooked from the same image as its Normal texture (the design notes, step 1).
// Anisotropy: KHR_materials_anisotropy's direction times its strength, as a two-channel vector.
// Coat: KHR_materials_clearcoat's weight (red) and roughness (green); one texture where both come from one image.
enum class TextureUsage : uint8_t { BaseColor, MetallicRoughness, Normal, Emission, NormalSpread, Anisotropy, Coat };

struct Texture {
    std::string name;
    TextureUsage usage = TextureUsage::BaseColor;
    std::vector<std::byte> ktx2; // a complete KTX2 file
};

// The plan's first-version material parameters (Materials > Material parameters).
struct Material {
    std::string name;
    float4 baseColorFactor{1.0F, 1.0F, 1.0F, 1.0F};
    float metallicFactor = 1.0F;
    float roughnessFactor = 1.0F;
    float3 emissiveFactor;
    float emissiveStrength = 1.0F; // nits
    float ior = 1.5F;
    float specularWeight = 1.0F;
    float3 f82Tint{1.0F, 1.0F, 1.0F};
    float normalScale = 1.0F;
    AlphaMode alphaMode = AlphaMode::Opaque;
    float alphaCutoff = 0.5F;
    uint32_t doubleSided = 0;
    uint32_t emissionHdr = 0; // the emission texture needs HDR range (BC6H)
    // The emission profile (plan: Emission profiles), in degrees from the emitting face's normal: full emission within
    // the inner angle, none from the outer angle on. An outer angle of 0 means no profile (diffuse emission).
    float emissionInnerAngle = 0.0F;
    float emissionOuterAngle = 0.0F;
    uint32_t flags = 0; // VCPT_MATERIAL_*: light-only or display-only emitters (decision 0100)
    uint32_t baseColorTexture = kNone;
    uint32_t metallicRoughnessTexture = kNone;
    uint32_t normalTexture = kNone;
    uint32_t emissionTexture = kNone;
    // Beside a normal map: how far each mip texel's normals spread, from the same image (TextureUsage::NormalSpread).
    uint32_t normalSpreadTexture = kNone;
    // The real-time frame replaces this material as a mirror below this roughness, whatever its metallic (decision
    // 0157; extras.mirrorMaxRoughness); 0 for the renderer's own cutoff alone.
    float mirrorMaxRoughness = 0.0F;
    // Solid glass's dispersion as KHR_materials_dispersion gives it, 20 / Abbe number (0: none). Carried for the
    // spectral glass (M10 step 7); the renderers draw it without dispersion until then.
    float dispersion = 0.0F;
    // Solid glass's absorption coefficient per meter, -ln(attenuation color) / attenuation distance from
    // KHR_materials_volume (M10 step 7): Beer-Lambert's sigma along each segment inside; 0 for clear glass.
    float3 absorption;
    // A sheen layer (KHR_materials_sheen's factors; M10 step 5, decision 0192): black for none.
    float3 sheenColor;
    float sheenRoughness = 0.0F;
    // Anisotropic specular lobes (KHR_materials_anisotropy; M10 step 6): how far they stretch, 0 (isotropic) to 1,
    // along a direction `anisotropyRotation` radians counterclockwise from the tangent.
    float anisotropyStrength = 0.0F;
    float anisotropyRotation = 0.0F;
    uint32_t anisotropyTexture = kNone;
    // A clear coat over everything below it (KHR_materials_clearcoat; M10 step 6): its weight, 0 for none, its own
    // roughness, and textures read in their red and green channels, with a normal map of its own (without one it takes
    // the vertex normal, not the base's map).
    float coatWeight = 0.0F;
    float coatRoughness = 0.0F;
    float coatNormalScale = 1.0F;
    uint32_t coatTexture = kNone;
    uint32_t coatRoughnessTexture = kNone;
    uint32_t coatNormalTexture = kNone;
};

// Every texture index a material holds: a new one goes here too, so validation checks it and an attached part's moves
// with its textures.
constexpr std::array kMaterialTextures{
    &Material::baseColorTexture, &Material::metallicRoughnessTexture, &Material::normalTexture,
    &Material::emissionTexture,  &Material::normalSpreadTexture,      &Material::anisotropyTexture,
    &Material::coatTexture,      &Material::coatRoughnessTexture,     &Material::coatNormalTexture,
};

struct Node {
    std::string name;
    uint32_t parent = kNone;
    float3 translation;
    Quaternion rotation;
    float3 scale{1.0F, 1.0F, 1.0F};
    uint32_t mesh = kNone;
    uint32_t skin = kNone;
    uint32_t camera = kNone;
    std::string lightGroup; // a custom property on the Blender object; empty for the default group
};

// The skin a Calabi-Yau surface turning in four dimensions has (an armature's name in Blender): passes.CalabiYau moves
// its vertices in place of linear blend skinning, its joints as that shader says.
constexpr std::string_view kCalabiYauSkin = "calabi-yau";

struct Skin {
    std::string name;
    std::vector<uint32_t> joints;              // node indices
    std::vector<float3x4> inverseBindMatrices; // one per joint (affine)
};

enum class AnimationPath : uint8_t { Translation, Rotation, Scale };

enum class Interpolation : uint8_t { Step, Linear, CubicSpline };

// One animated property of one node. `values` holds 3 floats per key for translation and scale, 4 for rotation
// (x, y, z, w); cubic splines store an in-tangent, the value and an out-tangent per key, as glTF does.
struct AnimationChannel {
    uint32_t node = kNone;
    AnimationPath path = AnimationPath::Translation;
    Interpolation interpolation = Interpolation::Linear;
    std::vector<float> times; // seconds, increasing
    std::vector<float> values;
};

struct Animation {
    std::string name;
    std::vector<AnimationChannel> channels;
};

struct Camera {
    std::string name;
    float verticalFov = 1.0F; // radians
    float near = 0.01F;
};

struct Package {
    uint32_t cookerVersion = 0;
    // Vertex streams, indexed by Primitive::firstVertex. skinInfluences is empty, or as long as positions.
    std::vector<float3> positions;
    std::vector<VertexAttributes> attributes;
    std::vector<SkinInfluences> skinInfluences;
    // Empty, or as long as positions: zero for skinned meshes' vertices, which keep the per-triangle fit (decision
    // 0158).
    std::vector<VertexCurvature> curvatures;
    std::vector<uint32_t> indices;
    std::vector<Mesh> meshes;
    // The emission texture's average over each triangle's UV footprint at mip 0, linear RGB, for the light selection
    // power of textured emitters (plan: Emitter records, the power estimate). Indexed by
    // Primitive::firstEmissionAverage plus the triangle.
    std::vector<float3> emissionAverages;
    std::vector<Material> materials;
    std::vector<Texture> textures;
    std::vector<Node> nodes;
    std::vector<Skin> skins;
    std::vector<Animation> animations;
    std::vector<Camera> cameras;
    std::vector<uint32_t> rootNodes;
};

std::vector<std::byte> serialize(const Package& package);

// Parses and then validates. Errors name the section, and for references the record and field.
Result<Package> deserialize(std::span<const std::byte> bytes);

// Every broken cross-reference and range: out-of-range indices, a node hierarchy with a cycle, stream lengths that
// disagree, animation channels whose value count doesn't match their keys. Empty means the package is consistent.
std::vector<std::string> validate(const Package& package);

// Whether every primitive of `mesh` has a light-only material (decision 0100): its instances then trace under
// VCPT_TRACE_MASK_LIGHT_ONLY alone, so no ray hits them. validate() rejects a mesh with some light-only primitives and
// some not, since a mask is per instance.
bool lightOnlyMesh(const Package& package, const Mesh& mesh);

Result<> writePackageFile(const std::filesystem::path& path, const Package& package);
Result<Package> readPackageFile(const std::filesystem::path& path);

// FNV-1a, 64-bit. Source: Fowler, Noll and Vo, "FNV hash" (IETF draft-eastlake-fnv). Byte-serial, about 1 GB/s:
// keys and small files only (texture cache keys, the BSDF tables).
uint64_t fnv1a64(std::span<const std::byte> bytes);
// A package section's hash: XXH3, 64-bit (Collet, xxHash 0.8, github.com/Cyan4973/xxHash), about 14 GB/s here against
// FNV-1a's 1 (decision 0193).
uint64_t sectionHash(std::span<const std::byte> bytes);

} // namespace vcpt::scene
