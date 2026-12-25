#ifndef VCPT_SHARED_SCENE_PASSES_H
#define VCPT_SHARED_SCENE_PASSES_H

// Parameter structs of the passes that trace and view the scene: passes.PrimaryRays, passes.DebugView and
// passes.MotionHeatmap.

#include "shared/Prelude.h"
#include "shared/Scene.h"

// DebugViewParams::view (renderer::DebugView mirrors these). The heatmap is its own pass (passes.MotionHeatmap); the
// debug view pass draws it in magenta.
#define VCPT_VIEW_ALBEDO 0U
#define VCPT_VIEW_SHADING_NORMAL 1U
#define VCPT_VIEW_GEOMETRIC_NORMAL 2U
#define VCPT_VIEW_DEPTH 3U
#define VCPT_VIEW_INSTANCE_ID 4U
#define VCPT_VIEW_PRIMITIVE_ID 5U
#define VCPT_VIEW_MATERIAL_ID 6U
#define VCPT_VIEW_BARYCENTRICS 7U
#define VCPT_VIEW_TEXTURE_LOD 8U
#define VCPT_VIEW_EMISSION 9U
#define VCPT_VIEW_MOTION_VECTORS 10U
#define VCPT_VIEW_MOTION_HEATMAP 11U
#define VCPT_VIEW_COUNT 12U

// PrimaryRaysParams::replaceFlags: what the replacement records past near-mirrors (raw GGX α from the delta cutoff to
// replaceMaxAlpha; the metal plan's stage 2, the design notes, decision 0130).
#define VCPT_REPLACE_GLOW 1U // the light-only emitters along the ray after each near-mirror (Replacement::glow)
#define VCPT_REPLACE_LOBE 2U // each replaced pixel's lobe footprint on the screen, for passes.LobeFilter
// Specular antialiasing past near-mirrors: the glow over the pixel's reflected footprint, and the replaced surface's
// texture LOD widened by curved mirrors (the record's footprint scale)
#define VCPT_REPLACE_FOOTPRINT 4U
// The replaced pixels' motion through curved mirrors as if each were flat (the path's length), not from the curved
// mirror's virtual image (passes.PrimaryRays, virtualImageDistance; the metal plan's stage 4). For every replacement.
#define VCPT_REPLACE_FLAT_MOTION 8U
// Each replaced pixel's first mirror's face normal and whether its triangle is flat (PrimaryRaysParams::facets), so
// passes.LobeFilter's blur stops at a faceted mirror's edges (decision 0134)
#define VCPT_REPLACE_FACETS 16U
// Materials with their own mirror cutoff (GpuMaterial::mirrorMaxAlpha, decision 0157) are replaced up to it, whatever
// their metallic.
#define VCPT_REPLACE_MATERIALS 32U
// Mirrors bend by the geometry's per-vertex curvature tensors where it has them (GpuGeometry::curvatures, decision
// 0158); without, by each triangle's own fit.
#define VCPT_REPLACE_VERTEX_CURVATURE 64U
// Smooth solid glass the camera sees first is replaced through: the primary ray refracts through its body to the first
// surface past it (M10 step 2, stage 3 part 3); off, glass is the hit (part 2 shades it).
#define VCPT_REPLACE_GLASS 128U
// With VCPT_REPLACE_GLASS: a glass object seen through mirrors (the chain's first) is crossed too, its first face and
// the view there written for the leftover light (PrimaryRaysParams::glassHits; decision 0203); off, it is the record.
#define VCPT_REPLACE_GLASS_IN_MIRRORS 256U
// With dispersion: each pixel's bands take the frame's jitter plus the pixel's own offset (the R2 sequence over the
// screen), so neighbors carry wavelengths across each band; off, every pixel takes the frame's alone (decision 0208).
#define VCPT_REPLACE_DISPERSION_PIXEL_JITTER 512U
// A mirror's metallic test takes the stored 1.0 of an 8-bit map, from VCPT_MIRROR_MIN_METALLIC: JPEG leaves a fully
// metallic texel at 254 or 255, and the test from 0.999 replaced only the 255s, in texel-sized patches (decision 0235);
// off, from 0.999.
#define VCPT_REPLACE_STORED_METAL 1024U
// Materials only partly a mirror (VCPT_MATERIAL_PARTLY_MIRROR) are replaced past near-mirrors too, texel by texel, as
// before decision 0235; off (the default), past delta mirrors only.
#define VCPT_REPLACE_PARTLY_MIRRORS 2048U

VCPT_SHARED_BEGIN

// passes.PrimaryRays: one ray per pixel through pixel + jitter (the center, or the host's Halton (2, 3); tests jitter
// uniformly to compare with the box-filtered reference), alpha-tested in the candidate loop, written as the 16-byte hit
// record (decision 0011), plus each pixel's analytic motion vector: the pixel delta from this frame to the last, in an
// RGBA16F storage image (the curved mirrors' correction in B, decision 0133), from the point the ray went through.
struct PrimaryRaysParams {
    uint64_t tlas;
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuMaterial) materials;
    VCPT_PTR(uint4) hits; // size.x * size.y records, row by row
    float3x4 viewToWorld;
    float4x4 previousViewProjection; // last frame's camera, unjittered (renderer::viewProjection)
    float4x4 viewProjection;         // this frame's, unjittered: the motion vector is differential (decision 0061)
    uint2 size;
    float tanHalfFovY;
    float pixelSpread;   // the ray cone's spread angle per pixel (core/Math.h pixelSpreadAngle)
    uint32_t frameIndex; // seeds the hashed decisions
    uint32_t motion;     // storage image slot (RGBA16F)
    float2 jitter;       // where in the pixel the ray goes, in [0, 1)²: (0.5, 0.5) is the center
    // Primary surface replacement (M8 step 9; core.Replacement): up to replaceMirrors mirrors (0: off), metals whose
    // raw GGX α (roughness²) is below replaceMaxAlpha (the BSDF's smooth cutoff: a delta, decision 0096), the replaced
    // pixels' views into `replacements` (two uint4 a pixel, row by row).
    VCPT_PTR(uint4) replacements;
    uint32_t replaceMirrors;
    float replaceMaxAlpha;
    VCPT_PTR(GpuLightGroup) lightGroups; // the light group multipliers, for the glow (invariant 8)
    uint32_t replaceFlags;               // VCPT_REPLACE_*
    // Storage image slot (RGBA16F), with VCPT_REPLACE_LOBE: a replaced pixel's near-mirror lobe on the screen, as its
    // GGX scale in pixels along and across the plane of incidence and that plane's direction in pixels (x right, y
    // down); 0 where not replaced or past deltas alone.
    uint32_t lobe;
    // Storage image slot (RGBA16F), with VCPT_REPLACE_FACETS: a replaced pixel's first mirror's geometric normal
    // (world, toward the camera) and 1 in alpha where that mirror's triangle is flat-shaded; 0 where not replaced:
    // passes.LobeFilter's guide.
    uint32_t facets;
    // With VCPT_REPLACE_GLASS: the BSDF tables' IOR range, which glass's IOR is clamped into (bsdf.Glass's
    // RoughGlass::create), so the refracted chain bends as the reference's glass does.
    float glassEtaMin;
    // With VCPT_REPLACE_LOBE or VCPT_REPLACE_GLOW, a word set to 1 (cleared before the pass) where any pixel is
    // replaced past a near-mirror: passes.LobeFilter's dispatches run only then (0 when not wanted).
    VCPT_PTR(uint32_t) nearMirrors;
    float glassEtaMax;
    // With `dispersion`: where in each wavelength band this frame's band chains go, in [0, 1) (decision 0200).
    float dispersionJitter;
    // With VCPT_REPLACE_GLASS and the glass's leftover light wanted: two sources a glass-replaced pixel, two records
    // each: a glass face's hit record, then through mirrors the direction the chain arrived with (xyz, floats) and the
    // mirrors' throughput (w, RGB9E5), all 0 without mirrors (decision 0203; RestirParams::glassHits). The first is
    // the glass the camera sees first, or the mirrored glass without one; the second, all 0 unless both are there, the
    // glass seen in a mirror past glass seen first (decision 0210). Null otherwise.
    VCPT_PTR(uint4) glassHits;
    // With glassHits: the glass-replaced pixels as a list, so the glass's leftover light runs on them alone.
    // `glassList` holds a dispatch's arguments (three words, passes.Indirect's glassArguments) and the count (the
    // fourth, cleared before the primary rays); `glassPixels` the pixels, x | y << 16, in no order.
    VCPT_PTR(uint) glassList;
    VCPT_PTR(uint) glassPixels;
    // Dispersion's band chains (decision 0200), with VCPT_REPLACE_GLASS where some glass disperses; null otherwise: per
    // pixel, where a chain through dispersive glass at each band's wavelength (core.Spectral's bandWavelength) lands
    // against the record's surface, as two halves in the surface's plane (core.Scene's perpendicularUnit of its
    // geometric normal, then normal x that), one word a band; 0xFFFFFFFF where the band has none, 0xFFFFFFFE where it
    // lands on another surface. The fourth word keys the chain by the glass faces it crossed (its low 28 bits), and
    // flags the bands that land on an emitter (bits 28 to 30), whose word is then the emission they see (RGB9E5); the
    // whole word 0xFFFFFFFF where the pixel isn't seen through dispersive glass (passes.PrimaryRays' bandLandings).
    // After the pixels, one entry per 8 x 8 tile (core.Replacement's lobeTileIndex): its first word is frameIndex + 1
    // on frames where some pixel of the tile is seen through dispersive glass, so passes.Dispersion's groups skip the
    // other tiles after one read (a stamp, not a flag: nothing clears it).
    VCPT_PTR(uint4) dispersion;
    // With VCPT_REPLACE_LOBE: at each near-mirror, the lobe's spread gains this many times the reflected direction's
    // range across the pixel (geometric specular antialiasing, RealtimeSettings::lobePixelFootprint); 0: off.
    float pixelLobe;
    // With VCPT_REPLACE_FOOTPRINT: the glow's rays along a side of its grid at most (RealtimeSettings::glowMaxSide).
    uint32_t glowMaxSide;
};

// passes.Dispersion (decision 0200): each pixel through dispersive glass as the sum over the bands of the band's
// response times the lit view where the band's chain lands, found through the neighbors' surfaces (the record's map
// from the screen to its surface, inverted), into `output`, then written back into the lit view (writeBack); every
// other pixel untouched by either.
struct DispersionParams {
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuMaterial) materials;
    VCPT_PTR(GpuLightGroup) lightGroups;
    VCPT_PTR(uint4)
    replacements; // the replaced pixels' views, for the throughput the record's emission is seen through
    VCPT_PTR(uint4) hits;
    VCPT_PTR(uint4) dispersion; // PrimaryRaysParams::dispersion
    uint2 size;
    uint32_t input;     // storage image slot: the lit view (RGBA32F), read, and written back
    uint32_t output;    // storage image slot: the dispersed pixels (RGBA32F), scratch
    float maxOffset;    // the longest a band's offset may reach, in pixels; a longer one keeps the pixel's own color
    uint32_t tileStamp; // this frame's PrimaryRaysParams::frameIndex + 1: the tiles holding dispersive pixels
    // Each pixel's glass leftover light, RGB9E5 (RestirParams::glassLeftover): reflected, not seen through the glass,
    // so it stays at its pixel; null without it.
    VCPT_PTR(uint32_t) leftover;
};

// passes.DebugView: rebuilds each pixel's hit and writes one view of it to a storage image. Data views (normals,
// barycentrics, IDs) are written as values, not display-encoded; albedo is sRGB-encoded. The texture LOD view writes
// the raw LOD to alpha. The emission view applies `exposure` to the stored radiance, clamps and sRGB-encodes it, and
// writes the stored (unexposed) luminance to alpha. The motion vector view colors direction by hue and length by
// saturation, and writes the length in pixels to alpha.
struct DebugViewParams {
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuMaterial) materials;
    VCPT_PTR(GpuLightGroup) lightGroups; // the frame's light group multipliers, by GpuInstance::lightGroup
    VCPT_PTR(uint4) hits;
    float3x4 viewToWorld;
    uint2 size;
    float tanHalfFovY;
    float pixelSpread;
    uint32_t output; // storage image slot
    uint32_t view;   // VCPT_VIEW_*
    float depthMin;  // the depth view maps [depthMin, depthMax] to black to white
    float depthMax;
    float exposure;  // 100 / (1.2 * 2^EV100): stored radiance to display (decision 0012)
    uint32_t motion; // storage image slot: the primary ray pass's motion vectors
};

// passes.MotionHeatmap (plan: Motion vectors, debug view): warps last frame's source image (the albedo view) by each
// pixel's motion vector with bilinear filtering, and shows |warped - current| where the shared validity function
// passes and a fixed blue where it fails. Alpha holds the raw difference (the mean over RGB), or -1 where invalid.
struct MotionHeatmapParams {
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(uint4) hits;
    VCPT_PTR(uint4) previousHits;
    VCPT_PTR(uint32_t) instanceRemap; // last frame's instances in this frame's (scene::SceneBindings::instanceRemap)
    float3x4 previousViewToWorld;
    uint2 size;
    float previousTanHalfFovY;
    uint32_t previousValid;      // the history holds last frame
    uint32_t motion;             // storage image slot
    uint32_t current;            // storage image slot: this frame's source image
    uint32_t previous;           // sampled image slot: last frame's source image
    uint32_t output;             // storage image slot
    uint32_t instanceRemapCount; // 0: last frame's instance indices are this frame's
    uint32_t pad0;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(PrimaryRaysParams) == 344);
static_assert(sizeof(DispersionParams) == 88);
static_assert(sizeof(DebugViewParams) == 128);
static_assert(sizeof(MotionHeatmapParams) == 128);

inline constexpr std::array kPrimaryRaysParamsFields = {
    VCPT_FIELD(PrimaryRaysParams, tlas),
    VCPT_FIELD(PrimaryRaysParams, geometries),
    VCPT_FIELD(PrimaryRaysParams, instances),
    VCPT_FIELD(PrimaryRaysParams, materials),
    VCPT_FIELD(PrimaryRaysParams, hits),
    VCPT_FIELD(PrimaryRaysParams, viewToWorld),
    VCPT_FIELD(PrimaryRaysParams, previousViewProjection),
    VCPT_FIELD(PrimaryRaysParams, viewProjection),
    VCPT_FIELD(PrimaryRaysParams, size),
    VCPT_FIELD(PrimaryRaysParams, tanHalfFovY),
    VCPT_FIELD(PrimaryRaysParams, pixelSpread),
    VCPT_FIELD(PrimaryRaysParams, frameIndex),
    VCPT_FIELD(PrimaryRaysParams, motion),
    VCPT_FIELD(PrimaryRaysParams, jitter),
    VCPT_FIELD(PrimaryRaysParams, replacements),
    VCPT_FIELD(PrimaryRaysParams, replaceMirrors),
    VCPT_FIELD(PrimaryRaysParams, replaceMaxAlpha),
    VCPT_FIELD(PrimaryRaysParams, lightGroups),
    VCPT_FIELD(PrimaryRaysParams, replaceFlags),
    VCPT_FIELD(PrimaryRaysParams, lobe),
    VCPT_FIELD(PrimaryRaysParams, facets),
    VCPT_FIELD(PrimaryRaysParams, glassEtaMin),
    VCPT_FIELD(PrimaryRaysParams, nearMirrors),
    VCPT_FIELD(PrimaryRaysParams, glassEtaMax),
    VCPT_FIELD(PrimaryRaysParams, dispersionJitter),
    VCPT_FIELD(PrimaryRaysParams, glassHits),
    VCPT_FIELD(PrimaryRaysParams, glassList),
    VCPT_FIELD(PrimaryRaysParams, glassPixels),
    VCPT_FIELD(PrimaryRaysParams, dispersion),
    VCPT_FIELD(PrimaryRaysParams, pixelLobe),
    VCPT_FIELD(PrimaryRaysParams, glowMaxSide),
};
inline constexpr StructLayout kPrimaryRaysParamsLayout{
    .name = "PrimaryRaysParams",
    .module = "passes.PrimaryRays",
    .size = sizeof(PrimaryRaysParams),
    .fields = kPrimaryRaysParamsFields,
};

inline constexpr std::array kDispersionParamsFields = {
    VCPT_FIELD(DispersionParams, geometries),   VCPT_FIELD(DispersionParams, instances),
    VCPT_FIELD(DispersionParams, materials),    VCPT_FIELD(DispersionParams, lightGroups),
    VCPT_FIELD(DispersionParams, replacements), VCPT_FIELD(DispersionParams, hits),
    VCPT_FIELD(DispersionParams, dispersion),   VCPT_FIELD(DispersionParams, size),
    VCPT_FIELD(DispersionParams, input),        VCPT_FIELD(DispersionParams, output),
    VCPT_FIELD(DispersionParams, maxOffset),    VCPT_FIELD(DispersionParams, tileStamp),
    VCPT_FIELD(DispersionParams, leftover),
};
inline constexpr StructLayout kDispersionParamsLayout{
    .name = "DispersionParams",
    .module = "passes.Dispersion",
    .size = sizeof(DispersionParams),
    .fields = kDispersionParamsFields,
};

inline constexpr std::array kDebugViewParamsFields = {
    VCPT_FIELD(DebugViewParams, geometries),  VCPT_FIELD(DebugViewParams, instances),
    VCPT_FIELD(DebugViewParams, materials),   VCPT_FIELD(DebugViewParams, lightGroups),
    VCPT_FIELD(DebugViewParams, hits),        VCPT_FIELD(DebugViewParams, viewToWorld),
    VCPT_FIELD(DebugViewParams, size),        VCPT_FIELD(DebugViewParams, tanHalfFovY),
    VCPT_FIELD(DebugViewParams, pixelSpread), VCPT_FIELD(DebugViewParams, output),
    VCPT_FIELD(DebugViewParams, view),        VCPT_FIELD(DebugViewParams, depthMin),
    VCPT_FIELD(DebugViewParams, depthMax),    VCPT_FIELD(DebugViewParams, exposure),
    VCPT_FIELD(DebugViewParams, motion),
};
inline constexpr StructLayout kDebugViewParamsLayout{
    .name = "DebugViewParams",
    .module = "passes.DebugView",
    .size = sizeof(DebugViewParams),
    .fields = kDebugViewParamsFields,
};

inline constexpr std::array kMotionHeatmapParamsFields = {
    VCPT_FIELD(MotionHeatmapParams, geometries),    VCPT_FIELD(MotionHeatmapParams, instances),
    VCPT_FIELD(MotionHeatmapParams, hits),          VCPT_FIELD(MotionHeatmapParams, previousHits),
    VCPT_FIELD(MotionHeatmapParams, instanceRemap), VCPT_FIELD(MotionHeatmapParams, previousViewToWorld),
    VCPT_FIELD(MotionHeatmapParams, size),          VCPT_FIELD(MotionHeatmapParams, previousTanHalfFovY),
    VCPT_FIELD(MotionHeatmapParams, previousValid), VCPT_FIELD(MotionHeatmapParams, motion),
    VCPT_FIELD(MotionHeatmapParams, current),       VCPT_FIELD(MotionHeatmapParams, previous),
    VCPT_FIELD(MotionHeatmapParams, output),        VCPT_FIELD(MotionHeatmapParams, instanceRemapCount),
    VCPT_FIELD(MotionHeatmapParams, pad0),
};
inline constexpr StructLayout kMotionHeatmapParamsLayout{
    .name = "MotionHeatmapParams",
    .module = "passes.MotionHeatmap",
    .size = sizeof(MotionHeatmapParams),
    .fields = kMotionHeatmapParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
