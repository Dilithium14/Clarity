#ifndef VCPT_SHARED_SCENE_H
#define VCPT_SHARED_SCENE_H

// The scene as shaders read it: per-vertex attributes, one GpuGeometry per mesh primitive, one GpuInstance per placed
// mesh, one GpuMaterial per material (the design notes, "GPU scene").
//
// A ray query hit finds its data like this:
//   instance = instances[CommittedInstanceIndex()]
//   geometry = geometries[CommittedInstanceID() + CommittedGeometryIndex()]  (the custom index is the first geometry)
//   material = materials[geometry.material]

#include "shared/Prelude.h"

// The structs' flag values. Macros don't travel through a Slang import, so these stay outside the guard below: every
// includer gets them.

// GpuGeometry::flags
#define VCPT_GEOMETRY_OPAQUE 1U // built OPAQUE: ray queries commit its hits without asking
// Bits 16 to 23: the emitter divisions per edge of each emissive triangle, minus one (emitter pieces; the design notes): n divisions split a triangle into n² pieces, each its own emitter.
#define VCPT_GEOMETRY_EMITTER_DIVISIONS_SHIFT 16U
#define VCPT_GEOMETRY_EMITTER_DIVISIONS_MASK 0xFFU
#define VCPT_MAX_EMITTER_DIVISIONS 64U

// GpuInstance::flags
#define VCPT_INSTANCE_MOTION_RESET 1U // teleported, respawned or cut to another clip this frame: no valid history

// GpuGeometry::emitterOffset and GpuInstance::firstEmitter when nothing emits.
#define VCPT_NO_EMITTER 0xFFFFFFFFU

// An entry of the previous-to-current index remaps (scene::IndexRemap; decision 0033) for an instance or emitter whose
// package left the scene.
#define VCPT_REMOVED_INDEX 0xFFFFFFFFU

// GpuEmitter::flags
#define VCPT_EMITTER_TWO_SIDED 1U // the material is double-sided: it emits from both faces
// A piece of a divided triangle: its cell (i, j) in the triangle's barycentric grid (bits 8 to 15 and 16 to 23), and
// whether it is the cell's inverted triangle rather than its upright one.
#define VCPT_EMITTER_INVERTED 2U
#define VCPT_EMITTER_CELL_I_SHIFT 8U
#define VCPT_EMITTER_CELL_J_SHIFT 16U
#define VCPT_EMITTER_CELL_MASK 0xFFU
// A piece's cell code (ReSTIR's emitter table, passes.RestirEmitters): its GpuEmitter cell bits, and in bits 24 to 31
// its triangle's divisions minus one (0 for a whole triangle).
#define VCPT_EMITTER_CODE_DIVISIONS_SHIFT 24U

// GpuLightChange::flags
#define VCPT_LIGHT_CHANGE_GROUP 1U // its light group's multiplier changed
#define VCPT_LIGHT_CHANGE_MOVED 2U // its emitters moved
// Its geometry moved (decision 0097): an occluder record, whose power is 0 and whose influence is its half diagonal
// times RestirParams::occluderInfluence, since what light it blocks or bounces depends on the light around it.
#define VCPT_LIGHT_CHANGE_OCCLUDER 4U
// How many frames a group change stays listed (the radiance cache's history window, VCPT_CACHE_HISTORY_FRAMES).
#define VCPT_LIGHT_CHANGE_FRAMES 32U

// How light sampling chooses an emitter: the power alias table (M4's), or the light BVH (M5's).
#define VCPT_LIGHT_SELECTION_ALIAS 0U
#define VCPT_LIGHT_SELECTION_BVH 1U

// How light sampling picks a point on the chosen triangle: uniform in area (M4's), or uniform in the solid angle it
// subtends where that is stable (M5's; core.Lights' useSolidAngleSampling).
#define VCPT_TRIANGLE_SAMPLING_AREA 0U
#define VCPT_TRIANGLE_SAMPLING_SOLID_ANGLE 1U

// GpuLightNode::flags
#define VCPT_LIGHT_NODE_LEAF 1U      // `index` is an emitter, not the right child
#define VCPT_LIGHT_NODE_TWO_SIDED 2U // some emitter below emits from both faces

// GpuMaterial::flags (decision 0100)
// Light-only: sampled by light sampling and ReSTIR, never hit by any ray (its instances trace under
// VCPT_TRACE_MASK_LIGHT_ONLY), so its light samples take MIS weight 1.
#define VCPT_MATERIAL_LIGHT_ONLY 1U
// Display-only: out of the emitter table; its emission counts only where the camera sees it, directly or through delta
// bounces.
#define VCPT_MATERIAL_DISPLAY_ONLY 2U
// Receive-only (decision 0127): lit as any surface, but its reflected light reaches the camera only, directly or along
// a chain of sharp bounces (delta samples, or the single-scattering GGX lobe below VCPT_NEAR_MIRROR_ALPHA); a path that
// reaches it any other way ends there with nothing reflected. A light fixture's model whose light-only quad lights the
// scene, so the model can't light it a second time.
#define VCPT_MATERIAL_RECEIVE_ONLY 4U
// Solid glass (M10 step 2): a closed mesh of clear dielectric, shaded by bsdf.Glass (reflection and refraction through
// its surface, Kulla and Conty's compensation) in place of the standard BSDF. From glTF's KHR_materials_transmission at
// factor 1 with KHR_materials_volume's thickness above 0.
#define VCPT_MATERIAL_GLASS 8U
// Thin glass (M10 step 3): a pane of one sheet of triangles, shaded by bsdf.ThinGlass: it reflects in the mirror
// direction or passes light straight through, tinted by the base color, for every ray type (invariant 3). Emits
// nothing. From glTF's KHR_materials_transmission at factor 1 without KHR_materials_volume (or with thickness 0).
#define VCPT_MATERIAL_THIN_GLASS 16U
// Partly a mirror (decision 0235): between 0 and VCPT_MIRROR_MATERIAL_SHARE of its metallic-roughness texels are
// near-mirror metal (metallic from VCPT_MIRROR_MIN_METALLIC, GGX α below VCPT_NEAR_MIRROR_ALPHA), as the cooker counts
// them at mip 0: a fabric's gold thread. The real-time frame replaces it past delta mirrors only, since the lobe
// filter's blur on such texels, next to texels shaded as themselves, showed the two methods in texel-sized patches.
#define VCPT_MATERIAL_PARTLY_MIRROR 32U
// Both sides shade and emit (glTF's doubleSided). The GPU material's alone, as the alpha mode below: the package holds
// each in a field of its own.
#define VCPT_MATERIAL_DOUBLE_SIDED 64U
// Some of the material's clear coat may be smooth, by its roughness factor or texture (set when the scene loads): the
// real-time mode traces that coat's reflection at every pixel (passes.Indirect's coatReflections).
#define VCPT_MATERIAL_SMOOTH_COAT 128U
// Bits 8 and 9: the alpha mode (VCPT_ALPHA_*; core.Scene's alphaMode).
#define VCPT_MATERIAL_ALPHA_MODE_SHIFT 8U
#define VCPT_MATERIAL_ALPHA_MODE_MASK 3U

// Below this GGX α a lobe reflects an image (a near-mirror): the real-time passes' kNearMirrorAlpha, and what counts as
// a sharp bounce for receive-only surfaces in both modes.
#define VCPT_NEAR_MIRROR_ALPHA 0.05
// The smallest metallic a replaced mirror has (decision 0235): an 8-bit map's stored 1.0, which JPEG leaves at 254 or
// 255. And the share of a material's texels that must pass the mirror test for it to count as wholly a mirror.
#define VCPT_MIRROR_MIN_METALLIC 0.99
#define VCPT_MIRROR_MATERIAL_SHARE 0.95

// TLAS instance masks (decision 0100): every ray query traces under VCPT_TRACE_MASK_SCENE, so instances of
// light-only meshes, masked VCPT_TRACE_MASK_LIGHT_ONLY alone, are never hit.
#define VCPT_TRACE_MASK_SCENE 1U
#define VCPT_TRACE_MASK_LIGHT_ONLY 2U
// Beside VCPT_TRACE_MASK_SCENE on instances with a glass primitive (VCPT_MATERIAL_GLASS): manifold next event
// estimation's seed and projection rays trace the glass alone (M10 step 2, caustics).
#define VCPT_TRACE_MASK_GLASS 4U

// The alpha mode in GpuMaterial::flags, as scene::AlphaMode
#define VCPT_ALPHA_OPAQUE 0U
#define VCPT_ALPHA_MASK 1U
#define VCPT_ALPHA_STOCHASTIC 2U

// In Slang, the structs live in one module, core.Scene, which defines VCPT_SCENE_MODULE before including this file.
// Every other shader that includes this header (directly or through a pass's parameter header) imports that module
// instead, so the structs are never declared twice.
#if defined(__SLANG__) && !defined(VCPT_SCENE_MODULE)
import core.Scene;
#else

VCPT_SHARED_BEGIN

// One vertex's shading attributes: core/Packing.h's octahedral encodings and a UV. The same bytes as the package's
// scene::VertexAttributes.
struct GpuVertexAttributes {
    uint32_t normal;  // octahedral snorm 16:16
    uint32_t tangent; // octahedral snorm 16:15, bitangent sign in bit 31
    float2 uv;
};

// One vertex's curvature tensor in object space, six halves (xx, xy, xz, yy, yz, zz), two to a word, the first in the
// low 16 bits (decision 0158). The same bytes as the package's scene::VertexCurvature.
struct GpuVertexCurvature {
    uint32_t xxXy;
    uint32_t xzYy;
    uint32_t yzZz;
};

// One mesh primitive. Its indices are relative to its own first vertex, which `positions` and `attributes` point at.
struct GpuGeometry {
    VCPT_PTR(float3) positions;
    VCPT_PTR(float3) previousPositions; // the same as positions unless the mesh is skinned
    VCPT_PTR(GpuVertexAttributes) attributes;
    VCPT_PTR(uint32_t) indices;
    // Per vertex, or null: skinned meshes and packages without the stream, whose mirrors take each triangle's own fit.
    VCPT_PTR(GpuVertexCurvature) curvatures;
    uint32_t material;
    uint32_t flags;
    uint32_t triangleCount;
    // Where this geometry's triangles start among its instance's emitters (GpuInstance::firstEmitter), or
    // VCPT_NO_EMITTER: triangle t's emitters are instance.firstEmitter + emitterOffset + t n² onward, its n² pieces
    // (n from flags; 1 for whole triangles). The same for every instance of a mesh, since they share geometries.
    uint32_t emitterOffset;
};

// One placed mesh, indexed by the TLAS instance index.
struct GpuInstance {
    float3x4 objectToWorld;
    float3x4 previousObjectToWorld;
    uint32_t firstGeometry; // also the TLAS instance's custom index
    uint32_t lightGroup;    // into the frame's GpuLightGroup table; 0 is the default group, always 1
    uint32_t flags;
    uint32_t firstEmitter; // this instance's first entry in the emitter list, or VCPT_NO_EMITTER
};

// One emissive triangle (plan: Emissive triangle lighting › Emitter records). Its world positions, emission and
// material come from the scene tables at use, exactly as a hit rebuilds them, so light sampling always matches the
// geometry being traced, whatever moves. Only the selection weight is computed once, at load.
struct GpuEmitter {
    uint32_t instance;
    uint32_t geometry;  // the global geometry index: the instance's firstGeometry plus the mesh-local index
    uint32_t primitive; // within the geometry: the triangle this emitter is, or a piece of
    uint32_t flags;     // VCPT_EMITTER_*
};

// One bin of the emitters' alias table (Vose's method, as pbrt-v4's AliasTable): u · count picks a bin, and its
// remainder below q keeps the bin, else takes its alias. pmf is the emitter's own selection probability.
struct GpuAliasBin {
    float q;
    uint32_t alias;
    float pmf;
    uint32_t pad0;
};

// One light group's multiplier (plan: Emissive triangle lighting › Light groups): every emission lookup of an
// instance in the group multiplies by it (invariant 8), and so does its emitters' selection power.
struct GpuLightGroup {
    float3 multiplier; // linear RGB, non-negative
    uint32_t pad0;
};

// Where the light changed (decision 0040), for temporal reuse's history limits and the radiance cache's cuts: one
// instance's emitters whose light group's multiplier changed, or that moved, or that joined or left the scene with
// their package (a group change, at their power while present: M7), as their box's center and half diagonal in world
// space (a moved one's covering where they were too), with the larger of their power before and after (the luminance
// of their per-channel power times the group's multiplier). A negative half diagonal: anywhere (a skinned
// instance, whose box the host doesn't follow). Group changes stay listed for VCPT_LIGHT_CHANGE_FRAMES frames, aging,
// so the cache can cut entries whose first sample since the change comes later (M7 step 7); temporal reuse reads
// this frame's (age 0) only. The list runs by age, youngest first (M7 step 8: a reader stops at the first change older
// than it wants).
struct GpuLightChange {
    float3 center;
    float halfDiagonal;
    float power;
    uint32_t flags; // VCPT_LIGHT_CHANGE_*
    uint32_t age;   // frames since the change: 0 this frame
    uint32_t pad1;
};

// One node of the emitters' light BVH (plan: Light selection, the target stage; the design notes):
// what the importance of every emitter below it is bounded by. An interior node's left child follows it; `index` is
// its right child. A leaf holds one emitter, and `index` is that emitter. Uncompressed for now; quantizing to pbrt-v4's
// 32 bytes waits for a timestamp (M9).
struct GpuLightNode {
    float3 boundsMin;
    uint32_t index;
    float3 boundsMax;
    float power; // φ: the emitters' summed power, in stored units times m²·sr
    float3 axis; // the orientation cone: every emitter's normal is within θ_o of it
    float cosThetaO;
    float cosThetaE; // every emitter emits at most θ_e past its normal: π/2 for diffuse, a profile's outer angle
    uint32_t flags;  // VCPT_LIGHT_NODE_*
    uint32_t pad0;
    uint32_t pad1;
};

// What only a few materials have (M10 step 6), in a record of their own: a material without any points to none, and the
// material itself stays one cache line.
struct GpuMaterialLayers {
    // Anisotropy (KHR_materials_anisotropy): the direction the specular lobes stretch along, in the tangent frame (the
    // cosine and sine of its rotation from the tangent), and how far, 0 to 1.
    float2 anisotropyDirection;
    float anisotropyStrength;
    uint32_t anisotropyTexture; // BC5: the direction times the strength, [-1, 1] mapped to [0, 1]; 0 for none
    // The clear coat (KHR_materials_clearcoat): its weight (0: none), roughness and normal map.
    float coatWeight;
    float coatRoughness;
    float coatNormalScale;
    uint32_t coatTexture;          // BC5: the weight in R; 0 for none
    uint32_t coatRoughnessTexture; // BC5: the roughness in G
    uint32_t coatNormalTexture;    // BC5: unit x and y in [0, 1]; 0: the coat takes the vertex normal
    uint32_t pad0;
    uint32_t pad1;
};

// The plan's first-version material parameters (Materials > Material parameters). Textures are bindless sampled
// slots; 0 means none.
struct GpuMaterial {
    float4 baseColorFactor;
    float3 emissiveFactor;
    float emissiveStrength; // nits
    float3 f82Tint;
    float metallicFactor;
    float roughnessFactor;
    float ior;
    float specularWeight;
    float normalScale;
    VCPT_PTR(GpuMaterialLayers) layers; // what few materials have; null for the rest, which pay nothing for it
    float alphaCutoff;
    uint32_t baseColorTexture;         // BC7 sRGB
    uint32_t metallicRoughnessTexture; // BC5: R metallic, G roughness
    uint32_t normalTexture;            // BC5: unit x and y in [0, 1]
    uint32_t emissionTexture;          // BC7 sRGB or BC6H
    // The emission profile (core.Emission's emissionProfile): cosines of its inner and outer angles from the emitting
    // face's normal; equal for none.
    float emissionCosInner;
    float emissionCosOuter;
    uint32_t flags; // VCPT_MATERIAL_*
    // BC4: each mip texel's normal spread, sqrt(1 - r) with r its mean normal's length (core.Scene's normalSpread;
    // the design notes, step 1); 0 without a normal map
    uint32_t normalSpreadTexture;
    // The raw GGX α below which the real-time frame replaces this material as a mirror whatever its metallic (decision
    // 0157; the cooker's extras.mirrorMaxRoughness squared), when above RealtimeSettings::replaceMaxAlpha; 0 for none.
    float mirrorMaxAlpha;
    // Shared by two kinds of material that never meet, so the struct stays 128 bytes, one cache line (at 144 bytes most
    // materials straddled two, and ReSTIR candidates, which reads one at every candidate's hit, took 0.13 ms more in a
    // scene without glass; M10 step 7):
    // - every material but solid glass: a sheen layer over the BSDF (KHR_materials_sheen; M10 step 5, decision 0192),
    //   its color (black for none) and roughness;
    // - solid glass (VCPT_MATERIAL_GLASS), which never reads a sheen: its absorption coefficient per meter of world
    //   space, Beer-Lambert's sigma along each segment inside (KHR_materials_volume's attenuation, -ln(color) /
    //   distance; 0 for clear glass), and its dispersion, 20 / Abbe number (KHR_materials_dispersion; 0 for none).
    float3 sheenOrAbsorption;
    float sheenRoughnessOrDispersion;
};

VCPT_SHARED_END

#endif

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(GpuVertexAttributes) == 16);
static_assert(sizeof(GpuVertexCurvature) == 12);
static_assert(sizeof(GpuGeometry) == 56);
static_assert(sizeof(GpuInstance) == 112);
static_assert(sizeof(GpuMaterialLayers) == 48);
static_assert(sizeof(GpuMaterial) == 128);
static_assert(sizeof(GpuEmitter) == 16);
static_assert(sizeof(GpuAliasBin) == 16);
static_assert(sizeof(GpuLightNode) == 64);
static_assert(sizeof(GpuLightChange) == 32);

inline constexpr std::array kGpuVertexAttributesFields = {
    VCPT_FIELD(GpuVertexAttributes, normal),
    VCPT_FIELD(GpuVertexAttributes, tangent),
    VCPT_FIELD(GpuVertexAttributes, uv),
};
inline constexpr StructLayout kGpuVertexAttributesLayout{
    .name = "GpuVertexAttributes",
    .module = "core.Scene",
    .size = sizeof(GpuVertexAttributes),
    .fields = kGpuVertexAttributesFields,
};

inline constexpr std::array kGpuVertexCurvatureFields = {
    VCPT_FIELD(GpuVertexCurvature, xxXy),
    VCPT_FIELD(GpuVertexCurvature, xzYy),
    VCPT_FIELD(GpuVertexCurvature, yzZz),
};
inline constexpr StructLayout kGpuVertexCurvatureLayout{
    .name = "GpuVertexCurvature",
    .module = "core.Scene",
    .size = sizeof(GpuVertexCurvature),
    .fields = kGpuVertexCurvatureFields,
};

inline constexpr std::array kGpuGeometryFields = {
    VCPT_FIELD(GpuGeometry, positions),     VCPT_FIELD(GpuGeometry, previousPositions),
    VCPT_FIELD(GpuGeometry, attributes),    VCPT_FIELD(GpuGeometry, indices),
    VCPT_FIELD(GpuGeometry, curvatures),    VCPT_FIELD(GpuGeometry, material),
    VCPT_FIELD(GpuGeometry, flags),         VCPT_FIELD(GpuGeometry, triangleCount),
    VCPT_FIELD(GpuGeometry, emitterOffset),
};
inline constexpr StructLayout kGpuGeometryLayout{
    .name = "GpuGeometry",
    .module = "core.Scene",
    .size = sizeof(GpuGeometry),
    .fields = kGpuGeometryFields,
};

inline constexpr std::array kGpuInstanceFields = {
    VCPT_FIELD(GpuInstance, objectToWorld), VCPT_FIELD(GpuInstance, previousObjectToWorld),
    VCPT_FIELD(GpuInstance, firstGeometry), VCPT_FIELD(GpuInstance, lightGroup),
    VCPT_FIELD(GpuInstance, flags),         VCPT_FIELD(GpuInstance, firstEmitter),
};
inline constexpr StructLayout kGpuInstanceLayout{
    .name = "GpuInstance",
    .module = "core.Scene",
    .size = sizeof(GpuInstance),
    .fields = kGpuInstanceFields,
};

inline constexpr std::array kGpuMaterialLayersFields = {
    VCPT_FIELD(GpuMaterialLayers, anisotropyDirection),
    VCPT_FIELD(GpuMaterialLayers, anisotropyStrength),
    VCPT_FIELD(GpuMaterialLayers, anisotropyTexture),
    VCPT_FIELD(GpuMaterialLayers, coatWeight),
    VCPT_FIELD(GpuMaterialLayers, coatRoughness),
    VCPT_FIELD(GpuMaterialLayers, coatNormalScale),
    VCPT_FIELD(GpuMaterialLayers, coatTexture),
    VCPT_FIELD(GpuMaterialLayers, coatRoughnessTexture),
    VCPT_FIELD(GpuMaterialLayers, coatNormalTexture),
    VCPT_FIELD(GpuMaterialLayers, pad0),
    VCPT_FIELD(GpuMaterialLayers, pad1),
};
inline constexpr StructLayout kGpuMaterialLayersLayout{
    .name = "GpuMaterialLayers",
    .module = "core.Scene",
    .size = sizeof(GpuMaterialLayers),
    .fields = kGpuMaterialLayersFields,
};

inline constexpr std::array kGpuMaterialFields = {
    VCPT_FIELD(GpuMaterial, baseColorFactor),
    VCPT_FIELD(GpuMaterial, emissiveFactor),
    VCPT_FIELD(GpuMaterial, emissiveStrength),
    VCPT_FIELD(GpuMaterial, f82Tint),
    VCPT_FIELD(GpuMaterial, metallicFactor),
    VCPT_FIELD(GpuMaterial, roughnessFactor),
    VCPT_FIELD(GpuMaterial, ior),
    VCPT_FIELD(GpuMaterial, specularWeight),
    VCPT_FIELD(GpuMaterial, normalScale),
    VCPT_FIELD(GpuMaterial, layers),
    VCPT_FIELD(GpuMaterial, alphaCutoff),
    VCPT_FIELD(GpuMaterial, baseColorTexture),
    VCPT_FIELD(GpuMaterial, metallicRoughnessTexture),
    VCPT_FIELD(GpuMaterial, normalTexture),
    VCPT_FIELD(GpuMaterial, emissionTexture),
    VCPT_FIELD(GpuMaterial, emissionCosInner),
    VCPT_FIELD(GpuMaterial, emissionCosOuter),
    VCPT_FIELD(GpuMaterial, flags),
    VCPT_FIELD(GpuMaterial, normalSpreadTexture),
    VCPT_FIELD(GpuMaterial, mirrorMaxAlpha),
    VCPT_FIELD(GpuMaterial, sheenOrAbsorption),
    VCPT_FIELD(GpuMaterial, sheenRoughnessOrDispersion),
};
inline constexpr StructLayout kGpuMaterialLayout{
    .name = "GpuMaterial",
    .module = "core.Scene",
    .size = sizeof(GpuMaterial),
    .fields = kGpuMaterialFields,
};

inline constexpr std::array kGpuEmitterFields = {
    VCPT_FIELD(GpuEmitter, instance),
    VCPT_FIELD(GpuEmitter, geometry),
    VCPT_FIELD(GpuEmitter, primitive),
    VCPT_FIELD(GpuEmitter, flags),
};
inline constexpr StructLayout kGpuEmitterLayout{
    .name = "GpuEmitter",
    .module = "core.Scene",
    .size = sizeof(GpuEmitter),
    .fields = kGpuEmitterFields,
};

inline constexpr std::array kGpuAliasBinFields = {
    VCPT_FIELD(GpuAliasBin, q),
    VCPT_FIELD(GpuAliasBin, alias),
    VCPT_FIELD(GpuAliasBin, pmf),
    VCPT_FIELD(GpuAliasBin, pad0),
};
inline constexpr StructLayout kGpuAliasBinLayout{
    .name = "GpuAliasBin",
    .module = "core.Scene",
    .size = sizeof(GpuAliasBin),
    .fields = kGpuAliasBinFields,
};

inline constexpr std::array kGpuLightGroupFields = {
    VCPT_FIELD(GpuLightGroup, multiplier),
    VCPT_FIELD(GpuLightGroup, pad0),
};
inline constexpr StructLayout kGpuLightGroupLayout{
    .name = "GpuLightGroup",
    .module = "core.Scene",
    .size = sizeof(GpuLightGroup),
    .fields = kGpuLightGroupFields,
};

inline constexpr std::array kGpuLightChangeFields = {
    VCPT_FIELD(GpuLightChange, center), VCPT_FIELD(GpuLightChange, halfDiagonal), VCPT_FIELD(GpuLightChange, power),
    VCPT_FIELD(GpuLightChange, flags),  VCPT_FIELD(GpuLightChange, age),          VCPT_FIELD(GpuLightChange, pad1),
};
inline constexpr StructLayout kGpuLightChangeLayout{
    .name = "GpuLightChange",
    .module = "core.Scene",
    .size = sizeof(GpuLightChange),
    .fields = kGpuLightChangeFields,
};

inline constexpr std::array kGpuLightNodeFields = {
    VCPT_FIELD(GpuLightNode, boundsMin), VCPT_FIELD(GpuLightNode, index), VCPT_FIELD(GpuLightNode, boundsMax),
    VCPT_FIELD(GpuLightNode, power),     VCPT_FIELD(GpuLightNode, axis),  VCPT_FIELD(GpuLightNode, cosThetaO),
    VCPT_FIELD(GpuLightNode, cosThetaE), VCPT_FIELD(GpuLightNode, flags), VCPT_FIELD(GpuLightNode, pad0),
    VCPT_FIELD(GpuLightNode, pad1),
};
inline constexpr StructLayout kGpuLightNodeLayout{
    .name = "GpuLightNode",
    .module = "core.Scene",
    .size = sizeof(GpuLightNode),
    .fields = kGpuLightNodeFields,
};

} // namespace vcpt::shared

#endif

#endif
