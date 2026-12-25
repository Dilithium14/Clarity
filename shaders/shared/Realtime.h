#ifndef VCPT_SHARED_REALTIME_H
#define VCPT_SHARED_REALTIME_H

// Parameter structs of the real-time frame's passes (plan: Real-time frame pipeline; the design notes).

#include "shared/BsdfTables.h"
#include "shared/DenoiseConstants.h"
#include "shared/LightGuideConstants.h"
#include "shared/Prelude.h"
#include "shared/RadianceCache.h"
#include "shared/ReprojectionConstants.h"
#include "shared/Scene.h"

// The views passes.ReprojectionView shows, as renderer::RealtimeView.
// GpuPackedEmitter::flags
#define VCPT_PACKED_EMITTER_TWO_SIDED 1U  // core.Lights' EmitterTriangle::twoSided
#define VCPT_PACKED_EMITTER_LIGHT_ONLY 2U // EmitterTriangle::lightOnly (decision 0100)
#define VCPT_PACKED_EMITTER_GROUP 4U      // its light group's multiplier isn't 1 (decision 0111)

#define VCPT_REALTIME_VIEW_LIT 0U          // what the frame lights so far: the emission seen plus ReSTIR's direct light
#define VCPT_REALTIME_VIEW_REPROJECTION 1U // the shared reprojection result: valid, invalid, or a miss carried over
#define VCPT_REALTIME_VIEW_SAMPLES 2U      // ReSTIR's selected sample per pixel as a hashed color (passes.RestirShade)
#define VCPT_REALTIME_VIEW_CACHE_CELLS 3U  // the radiance cache's cell per pixel as a hashed color (passes.RestirShade)
#define VCPT_REALTIME_VIEW_CACHE_LIGHT 4U  // the radiance cache's light at each primary hit's cell
#define VCPT_REALTIME_VIEW_CACHE_OCCUPANCY 5U // each primary hit's cell by its slot in the probe window, and a bar
#define VCPT_REALTIME_VIEW_INDIRECT_ENDS 6U   // how each pixel's indirect path ended (passes.Indirect writes it)
#define VCPT_REALTIME_VIEW_GUIDE 7U      // what the light guide lists at each primary hit's cell (passes.RestirShade)
#define VCPT_REALTIME_VIEW_CONFIDENCE 8U // history confidence: red diffuse, green specular (passes.HistoryConfidence)

// Which of last frame's pixels ReSTIR's temporal reuse reads, as renderer::HistorySelection (passes.RestirCommon's
// historyPixel).
#define VCPT_HISTORY_NEAREST 0U    // the shared reprojection's: the pixel the reprojected point lands in
#define VCPT_HISTORY_STOCHASTIC 1U // one of the four nearest, with bilinear probabilities, drawn per pixel and frame

// How ReSTIR's reuse weighs reservoirs from other surfaces, as renderer::BiasCorrection (the design notes,
// "Temporal reuse").
#define VCPT_BIAS_CORRECTION_NONE 0U       // 1/M: darkens where the surfaces' targets or visibility differ
#define VCPT_BIAS_CORRECTION_UNSHADOWED 1U // MIS weights from each surface's unshadowed target
#define VCPT_BIAS_CORRECTION_RAY_TRACED 2U // and the other surface's visibility: unbiased while geometry is still

// The uint4 words of one pixel's reuse surface (passes.RestirCommon's storeReuseSurface).
#define VCPT_REUSE_SURFACE_WORDS 3U

// RestirParams::primaryNormalFiltering: how the primary hit reads its normal map.
#define VCPT_PRIMARY_NORMALS_MIP0 0U     // at mip 0, as the reference (the bumps' shading averaged by the jitter)
#define VCPT_PRIMARY_NORMALS_FILTERED 1U // at its footprint's LOD, the mips' directions only
// At its footprint's LOD with the mips' spread (the design notes, step 1): the BSDF convolved with
// the texel's normals (StandardBsdf's spreadNormals)
#define VCPT_PRIMARY_NORMALS_SPREAD 2U
// filtered, but at mip 0 where the view grazes the surface (decision 0244)
#define VCPT_PRIMARY_NORMALS_GRAZING_MIP0 3U

// RestirParams::cacheJitter: the plane a cache read's position is jittered in (0: no jitter).
#define VCPT_CACHE_JITTER_SHADING_PLANE 1U   // the shading frame's, which a normal map tilts
#define VCPT_CACHE_JITTER_GEOMETRIC_PLANE 2U // the geometric normal's, the cells' own (decision 0121)

// RestirParams::indirectTerms: the indirect path's light by where it enters the path (passes.Indirect), the bounce hit
// being vertex 1.
#define VCPT_INDIRECT_TERM_FIRST_LIGHT 1U // the bounce hit's light sample
#define VCPT_INDIRECT_TERM_LATER_LIGHT 2U // later vertices' light samples
#define VCPT_INDIRECT_TERM_FIRST_CACHE 4U // the cache read that ends the path at the bounce hit
#define VCPT_INDIRECT_TERM_LATER_CACHE 8U // a cache read at a later vertex
#define VCPT_INDIRECT_TERM_EMISSION 16U   // emission a later BSDF ray finds
#define VCPT_INDIRECT_TERM_ALL 31U

// Where ReSTIR's sampling decisions come from, as renderer::Sampling (M6 step 11): hashed Owen-scrambled Sobol, or
// FAST blue noise (data/noise/fast_noise.bin's set 0, product filters, or set 1, separate).
#define VCPT_SAMPLING_SOBOL 0U
#define VCPT_SAMPLING_FAST_PRODUCT 1U
#define VCPT_SAMPLING_FAST_SEPARATE 2U

// The most BSDF candidates a near-mirror pixel draws (RestirParams::nearMirrorBsdfCandidates; decision 0049).
#define VCPT_MAX_BSDF_CANDIDATES 4U

// Which pixels the indirect path (pass 8c) traces, as renderer::IndirectResolution (decisions 0021 and 0047).
#define VCPT_INDIRECT_HALF_ROTATING 0U // one per 2 x 2 block, moving around the block each frame
#define VCPT_INDIRECT_HALF_FIXED 1U    // one per 2 x 2 block, its top-left pixel
#define VCPT_INDIRECT_FULL 2U          // every pixel

VCPT_SHARED_BEGIN

// RestirParams::causticMnee: how the light reaching the camera's hit through two smooth glass faces is found.
#define VCPT_CAUSTICS_OFF 0U
#define VCPT_CAUSTICS_MNEE_ALONE 1U // manifold samples without an indirect path to share by MIS
#define VCPT_CAUSTICS_MNEE 2U       // manifold samples, MIS with the indirect path's first bounce
#define VCPT_CAUSTICS_CACHE 3U      // the radiance cache's caustic cells (decision 0176)

// passes.Reprojection (plan: pass 6): per pixel, where its surface was last frame and whether last frame's pixel there
// shows it, by the shared validity function (invariant 7). One uint per pixel in a buffer (the bindless storage images
// are float), packed by core.Reprojection's packReprojection; every temporal consumer reads this and tests nothing
// itself.
struct ReprojectionParams {
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(uint4) hits;
    VCPT_PTR(uint4) previousHits;
    VCPT_PTR(uint32_t) instanceRemap; // last frame's instances in this frame's (scene::SceneBindings::instanceRemap)
    VCPT_PTR(uint32_t) reprojection;  // out: size.x * size.y
    float3x4 previousViewToWorld;
    uint2 size;
    float previousTanHalfFovY;
    uint32_t previousValid;       // the history holds last frame of the same scene (no reset, cut or resize)
    uint32_t motion;              // storage image slot: the primary ray pass's motion vectors
    uint32_t instanceRemapCount;  // 0: last frame's instance indices are this frame's
    float3 cameraPosition;        // this frame's, world space
    uint32_t footprintQuality;    // RealtimeSettings::footprintQuality: 0 stores a quality of 1 everywhere
    VCPT_PTR(uint4) replacements; // primary surface replacement's records (RestirParams::replacements), or null
    // RealtimeSettings::curvedMirrorSearch: a pixel seen through curved mirrors looks for last frame's pixel that saw
    // the same reflected point around its paraxial motion, and writes the motion it finds
    // (the design notes).
    uint32_t curvedSearch;
    uint32_t pad0;
};

// passes.ReprojectionView: the reprojection result as colors, for the real-time mode's reprojection view.
// The layer lists' word in the continuation counts (passes.RestirCommon's kContinuation* are the others): the frame's
// pixels whose surface has a material layer, counted by 7a. And their arguments (passes.LayerLists), a
// VkDispatchIndirectCommand each: a pass over the frame's threads, then one over the indirect path's, both by lists or
// both whole.
#define VCPT_LAYER_PIXELS 10U
#define VCPT_LAYER_ARGUMENTS_LISTED 0U
#define VCPT_LAYER_ARGUMENTS_WHOLE 2U
#define VCPT_LAYER_ARGUMENTS 4U

struct LayerListsParams {
    VCPT_PTR(uint32_t) counts;    // RestirParams::continuationCounts, last frame's
    VCPT_PTR(uint32_t) arguments; // VCPT_LAYER_ARGUMENTS commands
    uint2 frameGroups;            // the groups of a pass over the frame's threads
    uint2 indirectGroups;         // and over the indirect path's
    float limit;                  // the most pixels with a layer that lists are for (RealtimeSettings::layerListLimit)
    uint32_t countCount;          // the words of `counts`
};

struct ReprojectionViewParams {
    VCPT_PTR(uint32_t) reprojection;
    uint2 size;
    uint32_t output; // storage image slot
    uint32_t pad0;
};

// The light grid (plan: Light grid for ReSTIR candidates; the design notes, step 5): nested grids around
// the camera (core.LightGrid) whose cells each hold a pool of light samples, drawn every frame from the light BVH at
// the cell. Only cells some pixel lands in get a pool: the marking pass hands each a block of slots, up to maxCells; a
// cell past that, and a point outside every cascade, draw from the light BVH instead. With the light guide on, a share
// of each cell's slots draws from the emitters the guide lists for the cell (core.LightGuide's mixture).
#define VCPT_LIGHT_GRID_CLAIMED 0xFFFFFFFFU // a mark while the marking pass hands the cell its block
#define VCPT_LIGHT_GRID_FULL 0xFFFFFFFEU    // a marked cell that found no block left

struct GpuLightGrid {
    float3 camera;  // every cascade is placed around it
    float cellSize; // the finest cascade's; each next one doubles it
    uint3 dims;     // cells per cascade
    uint32_t cascades;
    VCPT_PTR(uint32_t) marks; // per cell: 0, 1 + its block, or VCPT_LIGHT_GRID_FULL; cleared each frame
    VCPT_PTR(uint32_t) cells; // [0] the blocks handed out (may pass maxCells), then each block's cell
    VCPT_PTR(uint2) slots;    // per block, slotsPerCell samples (emitter, its probability at the cell as float bits)
    // per block, VCPT_GUIDE_ENTRIES of the guide's entries for its cell (emitter or VCPT_NO_EMITTER; as float bits its
    // weight, the light BVH's probability at the cell times the guide's visibility; that visibility; the visibility of
    // the emitters the cell doesn't list); null unless the guide samples or weighs 7a's target
    VCPT_PTR(uint4) guideEntries;
    VCPT_PTR(float) slotVisibility; // per slot, its emitter's visibility for 7a's target; null with that off
    uint32_t slotsPerCell;          // 0: no grid (candidates from the light BVH at each surface)
    uint32_t maxCells;
    float jitter;         // lookups move each point by up to half this many cells along each axis (core.LightGrid)
    float guideShare;     // λ: the share of a cell's slots drawn from the guide where it lists something (0: none)
    uint32_t guideTarget; // 1: 7a resamples by p̂ times the guide's visibility (core.LightGuide)
    // 1: a warp's lanes take neighboring slots of their cells from one random base (passes.RestirCandidates)
    uint32_t coherentPicks;
};

// The light guide's tables (core.LightGuide), persistent across frames: VCPT_GUIDE_CAPACITY keys, each with
// VCPT_GUIDE_ENTRIES entries. Null with the guide off.
struct GpuLightGuide {
    VCPT_PTR(uint32_t) fingerprints;   // per key: its fingerprint, or 0 for an empty slot
    VCPT_PTR(uint32_t) emitters;       // per key and entry: the emitter plus 1, or 0
    VCPT_PTR(uint32_t) counts;         // per key and entry: this frame's visible and observed rays (two words)
    VCPT_PTR(float2) history;          // per key and entry: visible and observed, folded by passes.LightGuideResolve
    VCPT_PTR(uint32_t) unlistedCounts; // per key: this frame's rays toward emitters it doesn't list (two words)
    VCPT_PTR(float2) unlistedHistory;  // per key: their visible and observed, folded
    uint32_t on;                       // 1: 7a and 7d record their shadow rays
    uint32_t pad0;
};

// passes.LightGridMark (per pixel: marks the cell its primary hit lands in, handing it a block of slots) and
// passes.LightGridBuild (mode 0, per block and slot: one sample at the block's cell; mode 1, per block and guide entry:
// the entry and its weight, before mode 0 reads them).
struct LightGridParams {
    GpuLightGrid grid;
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(uint4) hits;
    VCPT_PTR(GpuLightNode) lightNodes;
    VCPT_PTR(uint2) lightTrails; // for the BVH's probability of a given emitter (the guide's entries and slots)
    uint2 size;                  // pixels
    uint32_t seed;
    uint32_t frameIndex;
    GpuLightGuide guide; // the guide's table (mode 1); null with it off
    uint32_t mode;
    uint32_t pad0;
};

// passes.LightGuideResolve: mode 0 folds each entry's counts into its history, mode 1 compacts each key's entries.
struct LightGuideResolveParams {
    GpuLightGuide guide;
    VCPT_PTR(uint32_t) emitterRemap; // last frame's emitters in this frame's indices (decision 0033)
    uint32_t emitterRemapCount;      // 0: last frame's indices are this frame's
    uint32_t emitterCount;
    uint32_t mode;
    uint32_t pad0;
};

// One emitter's triangle as ReSTIR reads it (core.Lights' EmitterTriangle, written by passes.RestirEmitters once per
// frame): a light candidate reads contiguous bytes instead of following the emitter record through the instance,
// geometry, index, position, attribute, material and light group tables. The fields a reader may skip come last: the
// group multiplier and the uvs (restirEmitter).
struct GpuPackedEmitter {
    float3 p0;
    uint32_t emissionTexture;
    float3 p1;
    float area;
    float3 p2;
    uint32_t flags; // VCPT_PACKED_EMITTER_*
    float3 normal;
    float emissionCosInner;
    float3 emission; // emissive factor times strength (nits), before the texture
    float emissionCosOuter;
    float3 groupMultiplier;
    float pad0;
    float2 uv0;
    float2 uv1;
    float2 uv2;
    float2 pad1;
};

// The real-time frame's lighting passes, ReSTIR DI (plan: pass 7; the design notes) and the indirect path
// (pass 8; the design notes). passes.RestirCandidates (7a) resamples each pixel's
// initial candidates, light BVH samples and the BSDF candidate, into one reservoir, traces its visibility and stores
// the BSDF candidate's hit for the indirect path (M7). passes.RestirTemporal (7b) combines it with last frame's
// reservoir where the shared reprojection found the same surface. passes.RestirSpatial (7c) combines that with a few
// neighbors' by pairwise MIS. passes.RestirShade (7d) shades the reservoir's
// sample: demodulated diffuse and specular direct light, their sum, and the lit view (the emission seen plus the direct
// light, exposed, plus the indirect light); a sample it finds occluded is dropped from the reservoir that the next
// frame reuses. passes.Indirect (8c), between 7a and 7b, continues the path from 7a's bounce hit.
// The denoiser's first passes (plan: Real-time frame pipeline, pass 10; the design notes,
// "Denoiser input", "Temporal accumulation", "Spatial filter"): passes.DenoiseInput (10a) sums the direct and indirect
// light per lobe, demodulated, and clamps fireflies; passes.TemporalAccumulation (10b) blends them into per-pixel
// histories; passes.SpatialFilter (10e) filters them and writes the lit view remodulated (10b does without it). All
// images at the frame's resolution.
struct GpuDenoise {
    uint32_t on;                 // 1: 10a and 10b run, and the lit view comes from 10b
    uint32_t accumulate;         // 1: temporal accumulation; 0: each frame's input alone (a test of 10a)
    float fireflyLimit;          // each signal's exposed luminance is clamped here before accumulation (0: off)
    uint32_t diffuseHistory;     // diffuse's history length cap, in frames
    uint32_t specularHistoryMin; // specular's, at a near-mirror ...
    uint32_t specularHistoryMax; // ... and from kRoughSpecularAlpha up
    uint32_t fastHistory;        // the fast history's cap (anti-lag, M8 step 6)
    uint32_t lightChangeHistory; // the history cap within a light group change of this frame (decision 0040's records)
    uint32_t movingLightHistory; // and near emitters that moved this frame
    uint32_t occluderHistory;    // and near geometry that moved this frame (decision 0097)
    // The spatial filter's specular lobe weight (decision 0122): each tap counts by how far its reflection lies
    // inside the center's GGX lobe narrowed to this fraction of its α (0: off, the roughness ramp alone).
    float specularLobe;
    uint32_t historyValid;   // the previous history images hold last frame's (else every pixel starts over)
    uint32_t inputDiffuse;   // storage image slots: 10a's demodulated diffuse (RGBA16F) and specular, with the
    uint32_t inputSpecular;  // hit distance in alpha (RGBA16F)
    uint32_t historyDiffuse; // the slow histories, history length in alpha (RGBA32F): this frame's and last
    uint32_t historySpecular;
    uint32_t previousHistoryDiffuse;
    uint32_t previousHistorySpecular;
    uint32_t fastDiffuse;  // the fast histories (RGBA16F)
    uint32_t fastSpecular; // its alpha: the specular hit distance, accumulated as the fast history (decision 0122)
    uint32_t previousFastDiffuse;
    uint32_t previousFastSpecular;
    // The spatial filter (10e, passes.SpatialFilter; M8 step 5): its à-trous iterations (0: off, 10b writes the lit
    // view), this dispatch's step (0 prepares, 1 to filterIterations iterate), and whether step 1 feeds the histories.
    uint32_t filterIterations;
    uint32_t filterStep;
    uint32_t filterFeedback;
    float filterLuminanceSigma;    // the luminance stop's width, in the center's standard deviations (SVGF's 4; here 1)
    float filterNormalPower;       // the shading normals' agreement raised to this (SVGF's 128)
    float filterRoughnessFraction; // specular's roughness stop's width, a fraction of the center's α (RELAX's 0.15)
    uint32_t filterDiffuse0;       // storage image slots: the filter's ping-pong images, each signal's color with its
    uint32_t filterDiffuse1;       // luminance variance in alpha (RGBA16F)
    uint32_t filterSpecular0;
    uint32_t filterSpecular1;
    // The history fix (10c; M8 step 6): pixels with fewer frames of history than this take a geometry-weighted
    // average of their neighbors' histories at a stride of historyFixStride / (n + 1) pixels (0: off; it needs the
    // spatial filter's guide and images; VCPT_HISTORY_FIX_GATHER runs its gather, step 0 applies it).
    uint32_t historyFixFrames;
    float historyFixStride;
    // Anti-lag (10d; M8 step 6): the slow history is clamped to the fast history's mean ± antiLagSigmas of the fast
    // mean's standard error, and shortened by how far it moved (0: off).
    float antiLagSigmas;
    // Still-scene accumulation this frame (RealtimeSettings::stillAccumulation and SceneFrame::still): the history caps
    // above become VCPT_STILL_HISTORY, anti-lag rests, and the spatial filter's variance shrinks past the caps.
    uint32_t still;
    // 1: the spatial filter's luminance stop takes the larger of the center's and the tap's standard deviations, so a
    // dark pixel accepts a bright neighbor as readily as the bright one accepts it (M8 step 6e).
    uint32_t filterSymmetricStop;
    // Which signals the spatial filter blurs: bit 0 diffuse, bit 1 specular (a measurement's split by lobe; the
    // other signal passes through its iterations unblurred).
    uint32_t filterSignals;
    // The adaptive firefly clamp (M8 step 6e; 0: the fixed clamp at fireflyLimit, in 10a): in 10b, each signal's
    // luminance at most this many times the larger of its reprojected slow history's and its 8 neighbors' (at stride
    // 2, itself left out) this frame, so a lone spike far above what the pixel and its surroundings see is cut and
    // consistent light, however bright, passes.
    float adaptiveFireflyScale;
    // 1: specular history follows virtual motion (the reflection's virtual image), blended with surface motion by
    // roughness (M8 step 7), as a plane mirror's; 2: on a curved surface by its curvature (decision 0237).
    uint32_t virtualMotion;
    // 1: the adaptive firefly clamp also cuts near-mirror specular (GGX alpha below passes.RestirCommon's
    // kNearMirrorAlpha); 0: near-mirror specular passes uncut (decision 0085).
    uint32_t fireflyNearMirrors;
    // Shorter history while the camera moves: on frames that aren't still, each signal's cap falls
    // toward motionHistory frames as the pixel's parallax (the angle the camera's translation alone turned its view
    // direction, in pixels of pixelAngle radians) reaches motionParallax pixels (motionHistory 0: off).
    uint32_t motionHistory;
    float motionParallax;
    float pixelAngle;
    // Normal-map detail (decision 0091; the design notes): with normalDetail, the diffuse
    // signal carries its luminance irradiance vector b in these images' rgb (b . n is its luminance at the shading
    // normal n it was lit with; RGBA16F, the history RGBA32F as the slow histories), and the spatial filter and the
    // history fix reevaluate each tap's diffuse light at the center's normal by (b . n_center) / (b . n_tap), clamped
    // to [0, normalDetailLimit].
    uint32_t normalDetail;
    float normalDetailLimit;
    uint32_t directDirection;   // 7d's (and the checkerboard resolve's), at full resolution
    uint32_t indirectDirection; // 8c's and ReSTIR GI shading's, at the indirect resolution
    uint32_t inputDirection;    // 10a's sum of the two
    uint32_t historyDirection;  // 10b's, beside the slow diffuse history: this frame's and last
    uint32_t previousHistoryDirection;
    uint32_t filterDirection0; // the spatial filter's ping-pong images
    uint32_t filterDirection1;
    // 1: virtual motion's taps are weighed by their confidence, last frame's shading normal and roughness there against
    // this pixel's (decision 0092; the design notes), read from last frame's guide. Where
    // both are near-mirrors, the roughness test is by the ratio of their α (1, decision 0129), decision 0092's stop
    // (2), or none (3, decision 0128); renderer::VirtualRoughness.
    uint32_t virtualConfidence;
    // 1: the history fix's stride shrinks by a replaced pixel's footprint scale (core.Replacement's footprintScale),
    // so through a convex mirror its taps reach as far on the reflected surface as on one seen directly (decision
    // 0138).
    uint32_t historyFixMinification;
    // The disk kernel's radius and its bounds times this: at full resolution RealtimeSettings::denoiseDiskScale
    // (decision 0248), at half-resolution indirect light denoiseHalfResDiskScale (the design notes,
    // step c: a traced sample's light fills a 3 x 3 patch, and the disk's smallest radius stayed inside it).
    float diskRadiusScale;
    // The history, in frames, over which the scale grows from 1 to diskRadiusScale; 0: whole at once
    // (RealtimeSettings::denoiseDiskScaleFrames).
    float diskScaleFrames;
    // The adaptive firefly clamp's ring, in pixels: 2, or 4 at half-resolution indirect light, where the fill spreads a
    // traced sample over the 3 x 3 pixels around it and a ring at 2 holds the same sample (the design notes, "The clamp's ring").
    uint32_t fireflyRingStride;
    // 1: the spatial filter's luminance stop takes at least the square of how far the pixel's accumulated light lies
    // from this frame's input around it (decision 0156), so an outlier a short history still holds is blurred, not
    // kept as a lone bright pixel because this frame's samples around it agree.
    uint32_t filterHistoryDeviation;
    // 1: the spatial filter's lobe weight widens as the pixel's specular history shortens, from specularLobe's share of
    // the lobe's microfacet normals toward 75% at no history (decision 0164; passes.SpatialFilter's
    // lobeFractionForHistory).
    uint32_t specularLobeHistory;
    // 1: each specular history read keeps its frames up to specularHistoryMax times its confidence (the virtual read's
    // from its taps, the surface read's from the view's turn against the lobe) instead of the history shortening by the
    // virtual read's trust every frame, and the history follows the read holding more frames (decision 0165;
    // passes.TemporalAccumulation).
    uint32_t specularConfidenceCaps;
    // 1, with specularConfidenceCaps: a virtual tap that fails only the normal test still counts toward the virtual
    // read, and the share of the history it brought is clipped to this frame's neighborhood box (decision 0166;
    // passes.TemporalAccumulation).
    uint32_t specularHistoryClip;
    // At pixels seen through curved mirrors, VCPT_DENOISE_CURVED_* (shared/DenoiseConstants.h): the adaptive firefly
    // clamp's reference and the history kept in place on still frames.
    uint32_t replacedFlags;
    // The firefly clamp's owed light (RealtimeSettings::fireflyClampRepayFrames): above 0, the light the clamps cut is
    // carried per pixel as a debt (each signal's luminance; RGBA16F, rg used, this frame's and last) that travels with
    // the history and is repaid into the input at 1 / clampRepayFrames a frame, so the clamped mean converges to the
    // unclamped one while no frame takes a spike (passes.TemporalAccumulation).
    uint32_t clampDebt;
    uint32_t previousClampDebt;
    float clampRepayFrames;
    // per pixel, what the spatial filter's edge stops and virtual motion's confidence read (passes.TemporalAccumulation
    // writes it every frame: passes.RestirCommon's packFilterGuide), and last frame's (null without a valid one)
    VCPT_PTR(uint4) filterGuide;
    VCPT_PTR(uint4) previousFilterGuide;
};

struct RestirParams {
    uint64_t tlas;
    uint64_t previousTlas; // last frame's, for visibility at last frame's surfaces (0: use `tlas`; decision 0039)
    VCPT_PTR(GpuGeometry) geometries;
    VCPT_PTR(GpuInstance) instances;
    VCPT_PTR(GpuMaterial) materials;
    VCPT_PTR(GpuEmitter) emitters;
    VCPT_PTR(GpuLightNode) lightNodes;
    VCPT_PTR(uint2) lightTrails;
    VCPT_PTR(GpuLightGroup) lightGroups; // the frame's light group multipliers, by GpuInstance::lightGroup
    VCPT_PTR(uint4) hits;                // the primary hit records, size.x * size.y
    VCPT_PTR(uint4) previousHits;        // last frame's
    VCPT_PTR(uint32_t) reprojection;     // the shared reprojection result per pixel (passes.Reprojection)
    VCPT_PTR(uint4) candidates;          // 7a's reservoir per pixel, packed (core.Reservoir's packReservoir)
    VCPT_PTR(uint4) temporalReservoirs;  // 7b's output: `reservoirs` itself without spatial reuse, else 7c's input
    VCPT_PTR(uint4) reservoirs;          // after temporal and spatial reuse: shaded by 7d, reused next frame
    VCPT_PTR(uint4) previousReservoirs;  // last frame's `reservoirs`
    VCPT_PTR(uint4) bounceHits;          // the BSDF candidate's hit per pixel, as a primary hit record (a miss: none)
    // Each pixel's reuse surface, 3 uint4 (passes.RestirCommon's storeReuseSurface): written by 7a, read by 7b to 7d.
    VCPT_PTR(uint4) surfaces;
    VCPT_PTR(uint4) previousSurfaces; // last frame's `surfaces`
    VCPT_PTR(uint32_t) instanceRemap; // last frame's instances in this frame's (checkerboard temporal reuse's validity)
    VCPT_PTR(uint32_t) blueNoise;     // data/noise/fast_noise.bin's texels (RGBA8 as uint32), or null
    VCPT_PTR(GpuPackedEmitter) packedEmitters;   // this frame's emitters as ReSTIR reads them (passes.RestirEmitters)
    VCPT_PTR(uint32_t) emitterCodes;             // each emitter's piece cell code (VCPT_EMITTER_CODE_*)
    VCPT_PTR(GpuLightGroup) previousLightGroups; // last frame's light group multipliers
    VCPT_PTR(uint32_t) emitterRemap;             // last frame's emitters in this frame's indices (decision 0033)
    VCPT_PTR(GpuLightChange) lightChanges;       // where the light changed since last frame (decision 0040)
    GpuBsdfTables tables;
    GpuLightGrid grid; // light candidates come from the pixel's cell when it has one, else from the light BVH
    float3x4 viewToWorld;
    float3x4 previousViewToWorld;
    uint2 size;
    float pixelSpread; // the ray cone's spread angle per pixel, for the primary hit's texture LOD
    uint32_t emitterCount;
    uint32_t frameIndex;       // the Sobol index of this frame's decisions
    uint32_t seed;             // mixed into every pixel's seeds: 0 in the app, one per run in tests
    uint32_t lightCandidates;  // light BVH candidates per pixel
    uint32_t bsdfCandidates;   // 0 or 1
    uint32_t triangleSampling; // VCPT_TRIANGLE_SAMPLING_*
    uint32_t diffuse;          // storage image slots, written by 7d: demodulated diffuse and specular (RGBA16F),
    uint32_t specular;         // their remodulated sum (RGBA32F), and the view: the lit view's stored radiance
    uint32_t direct;           // (RGBA32F, for the post pass), the other views display-encoded (RGBA8)
    uint32_t output;
    float exposure;             // 100 / (1.2 * 2^EV100), for the exposure-relative thresholds (invariant 6)
    uint32_t emitterRemapCount; // 0: last frame's emitter indices are this frame's
    uint32_t lightChangeCount;
    uint32_t temporalReuse;  // 0: 7b passes the candidates through (also when the reservoir history isn't last frame's)
    uint32_t historyLimit;   // last frame's M is capped at this many times the candidates' M
    uint32_t biasCorrection; // VCPT_BIAS_CORRECTION_*, for temporal reuse
    uint32_t spatialReuse;   // 0: no pass 7c (7b writes `reservoirs` itself)
    uint32_t spatialNeighbors;        // neighbors 7c tries, each in a disk that halves after a rejected one
    float spatialRadius;              // the disk's starting radius, in pixels
    uint32_t spatialBiasCorrection;   // VCPT_BIAS_CORRECTION_*, for spatial reuse
    float terminatorCutoff;           // > 0: the terminator offset's cutoff (decisions 0037, 0038); 0: off
    uint32_t lightChangeHistoryLimit; // historyLimit near a light group that changed this frame (decision 0040)
    uint32_t movingLightHistoryLimit; // and near emitters that moved
    // An occluder record's influence (decision 0097): its swept box's half diagonal times this (0: no occluder records
    // count).
    float occluderInfluence;
    // ReSTIR GI's history cap within an occluder record, in multiples of the fresh sample's M (decision 0097): a
    // history sample carries the light its point had, which a door swinging shut takes away.
    uint32_t giOccluderHistory;
    // How many frames an occluder record's caps hold, counting the one it moved in (decision 0097: after a door swings
    // shut, the radiance cache feeds its own old light back to itself unless its history stays short while it drains),
    // at most VCPT_LIGHT_CHANGE_FRAMES.
    uint32_t occluderFrames;
    // ReSTIR GI moves a sample between receivers only where the reconnection Jacobian is within [1 / this, this] (0: no
    // limit; passes.RestirCommon's movedGiTarget).
    float giJacobianLimit;
    uint32_t spatialNeighborsLongHistory; // neighbors 7c tries where temporal reuse kept a long history
    uint32_t spatialLongHistory;          // frames of history that count as long (M at least this + 1 times 7a's)
    uint32_t spatialNeighborsSettled;     // and where the pixel also reprojected onto itself
    uint32_t checkerboard;                // 1: 7a to 7d on the active field only, a resolve fills the rest (step 10)
    uint32_t instanceRemapCount;          // 0: last frame's instance indices are this frame's
    float previousTanHalfFovY;
    uint32_t previousValid;    // the shared reprojection's: last frame is the same scene's (no reset, cut or resize)
    uint32_t visibilityReuse;  // 1: occluded samples are dropped from reservoirs before they're reused (Bitterli 2020)
    uint32_t sampling;         // VCPT_SAMPLING_*
    uint32_t view;             // VCPT_REALTIME_VIEW_*, all but _REPROJECTION: what 7d writes to `output`
    uint32_t motion;           // storage image slot: the primary ray pass's motion vectors (for historySelection)
    uint32_t historySelection; // VCPT_HISTORY_*
    // The indirect path's bounce limit (8c): how many of its vertices scatter, 7a's bounce hit the first (0: no
    // indirect path, and 7a traces its BSDF ray only for the BSDF candidate).
    uint32_t indirectBounces;
    uint32_t indirectResolution; // VCPT_INDIRECT_*
    uint32_t indirectDiffuse;    // storage image slots, written by 8c: demodulated diffuse (RGBA16F) and specular light
    uint32_t indirectSpecular;   // with the hit distance in alpha (RGBA16F), at the indirect resolution (the lit view
    uint32_t indirect;           // reads these), and their remodulated sum (RGBA32F) at full resolution, for tests
    // BSDF candidates on near-mirrors (passes.RestirCommon's kNearMirrorAlpha), 1 to VCPT_MAX_BSDF_CANDIDATES, with
    // bsdfCandidates 1 (decision 0049); one elsewhere.
    uint32_t nearMirrorBsdfCandidates;
    uint32_t nearMirrorTemporalReuse; // 0: near-mirrors take no part in temporal reuse (decision 0049: 1)
    uint32_t cacheOn;                 // 1: the radiance cache runs: 8a trains it, 8b resolves it (decision 0053)
    GpuRadianceCache cache;           // its buffers; all 0 with it off
    uint32_t cacheTrainingBoost;      // 1: a second training path per tile where the reprojection found no history
    uint32_t cacheTermination;        // 1: the indirect path ends in the cache (8c; decision 0054)
    float cacheCellsPerDistance;      // the cache's cell scale (shared/CacheConstants.h): from the pixel footprint
    // 8c ends early only at vertices at least this rough (GGX α), or of a small specular share (decision 0054)
    float cacheTerminationAlpha;
    float cacheSelfTraining;          // the share of training paths that may end in the cache (decision 0104)
    uint32_t cacheSelfTrainingDepth;  // they end at a vertex drawn from 1 to this
    uint32_t cacheGlossyVerticesFree; // 1: vertices too glossy to end at don't count against the bounce limit
    // 1: the cache cuts history near light changes (decision 0055): 8a marks, 8b cuts, 8c declines stale entries
    uint32_t cacheLightChangeCut;
    uint32_t cacheTrainingTile; // 8a's tile side in pixels (decision 0053): one training path per tile
    // The coarser cell behind noisy cells (decision 0105): 0 off; else, in the low byte, 1 plus the frames of fade
    // left, up to VCPT_CACHE_COARSE_SETTLE_FRAMES while the camera moves (at 1 training writes it but no read takes
    // it), and VCPT_CACHE_COARSE_THINNING_BIT: its training samples are thinned to the frame cap (decision 0230).
    uint32_t cacheCoarse;
    // The surface the camera's first glass mirrors has its light gathered by a pass of its own (passes.Indirect's
    // glassFrontLight): a light sample resampled from this many candidates and one bounce into the cache. 0: read from
    // its cache cell (RealtimeSettings::glassGatherCandidates, decision 0251).
    uint32_t glassGather;
    GpuDenoise denoise;  // passes 10a and 10b (M8 step 4)
    GpuLightGuide guide; // the light guide: 7a and 7d record their shadow rays in it; null with it off
    // MCMC mutations of each visible final sample in 7d (the design notes): steps per pixel and
    // frame (0: off), and the range their rotation angles are drawn from, log-uniformly, in radians.
    uint32_t mutations;
    float mutationAngleMin;
    float mutationAngleMax;
    // ReSTIR GI (the design notes): 1 runs it; 8c writes each traced pixel's initial sample into
    // `giSamples` (two uint4 a pixel at the indirect resolution: passes.RestirCommon's GiReservoir).
    uint32_t giOn;
    VCPT_PTR(uint4) giSamples;
    VCPT_PTR(uint4) giReservoirs;         // after reuse: shaded by passes.RestirGiShade, reused next frame
    VCPT_PTR(uint4) previousGiReservoirs; // last frame's `giReservoirs`
    uint32_t giTemporalReuse;             // 1: passes.RestirGiTemporal combines the sample with last frame's reservoir
    uint32_t giSpatialNeighbors;          // neighbors passes.RestirGiSpatial tries (0: no spatial reuse)
    uint32_t giHistoryLimit;              // the GI history's M cap, in multiples of the fresh sample's
    float giBoilingFilter;                // the boiling filter's strength in (0, 1] (0: off)
    uint32_t giMutations;                 // mutations of each cache-ended final GI sample (passes.RestirGiShade)
    float giRoughAlpha;                   // GGX α from which a GI sample point is shared across receivers
    uint32_t giLightChangeFrames;         // frames after a group change within which GI keeps 1 x M of history
    float
        textureFootprintScale; // the primary hit's texture footprint in pixels (2^RealtimeSettings's LOD bias; 1: one)
    uint32_t primaryNormalFiltering; // VCPT_PRIMARY_NORMALS_*: the primary hit's normal map, filtered or at mip 0
    // A path vertex's metallic-roughness texture is filtered over this share of the path's footprint (passes.Indirect;
    // decision 0142); 0: mip 0, as the reference.
    float pathTextureFootprint;
    // Temporal reuse's output, spatial reuse's input: its own buffer with spatial reuse, else `giReservoirs`.
    VCPT_PTR(uint4) giTemporalReservoirs;
    // Primary surface replacement's records (M8 step 9; core.Replacement: two uint4 a pixel, where the hit record is
    // marked replaced), or null with it off: every pass that rebuilds a pixel's surface takes its view from them.
    VCPT_PTR(uint4) replacements;
    // ReSTIR GI moves a sample between receivers only where its point is at least this far from both (meters; 0: no
    // limit; passes.RestirCommon's movedGiTarget, GRIS's distance condition).
    float giReconnectionDistance;
    // Threads a pass's rare branch sends to its continuation pass, packed x | y << 16 (decision 0109). One list, used
    // by one pass at a time, with a count for each (passes.RestirCommon's kContinuation*); the stride is the threads a
    // continuation runs.
    uint32_t continuationStride;
    VCPT_PTR(uint) continuations;
    VCPT_PTR(uint) continuationCounts;
    // 1: 8c ends no path in the cache, by its footprint, at a vertex the camera sees through near-mirror bounces
    // (decision 0115); 0 lets it, as before
    uint32_t cacheSharpReflections;
    // Nonzero: cache reads look at a point jittered by a tent up to a cell in the surface's plane
    // (passes.RestirCommon's cacheReadPosition): a tent filter across cells over frames, so no cell shows as a square
    // in a reflection. VCPT_CACHE_JITTER_SHADING_PLANE in the shading frame's plane, VCPT_CACHE_JITTER_GEOMETRIC_PLANE
    // in the geometric normal's (decision 0121).
    uint32_t cacheJitter;
    // Which of the indirect path's terms count (VCPT_INDIRECT_TERM_*; all by default): a measurement switch that
    // splits its light by where it entered the path. The path itself, and every decision along it, stays the same.
    uint32_t indirectTerms;
    // Path vertices of GGX α below this find light-only emitters with their BSDF ray too, MIS-weighted against the
    // light sample (decision 0126); 0: light sampling alone at weight 1 everywhere, as decision 0100 had it.
    float lightOnlyMisAlpha;
    // Primary hits of GGX α below this find light-only emitters with ReSTIR DI's BSDF candidates too, and their light
    // candidates on light-only emitters take MIS against the BSDF (the design notes); 0:
    // light candidates alone at weight 1 there, as decision 0100 had it.
    float lightOnlyCandidateAlpha;
    // 1: at half resolution ReSTIR GI's temporal and spatial reuse run between blocks, each block's reservoir received
    // by its traced pixel (the design notes, step 2); 0: the fresh sample passes through there.
    uint32_t giHalfResolutionReuse;
    // 1: ReSTIR GI moves a sample only between receivers both at least giRoughAlpha rough (decision 0160); 0: any.
    uint32_t giRoughReceivers;
    // 1: a training path leaves its primary hit toward a cosine-distributed direction rather than the camera's, so its
    // cells hold the light path vertices read (decision 0161); 0: toward the camera.
    uint32_t cacheTrainingRandomView;
    // 1: passes.Indirect's glassReflections also brings back the reflections inside the glass the refracted chain
    // leaves (RealtimeSettings::glassInnerReflections); 0: the front face's alone.
    uint32_t glassInnerReflections;
    // With primary surface replacement through glass and its leftover light (RealtimeSettings::glassReflections; M10
    // step 2, stage 3 part 3): each glass-replaced pixel's first glass face, as its hit record (passes.PrimaryRays),
    // where passes.Indirect's glassReflections starts the front reflection's path, then the view there through
    // mirrors, and a second such pair for glass seen in a mirror past it (PrimaryRaysParams::glassHits, decision 0203);
    // else null.
    VCPT_PTR(uint4) glassHits;
    // The glass's leftover light is added undenoised, so each of its paths' light past what its delta bounce finds
    // directly is clamped to this exposed luminance (RealtimeSettings::glassReflectionLimit; 0: off): caustics through
    // the glass, found by BSDF rays alone, are single bright pixels there.
    float glassReflectionLimit;
    // 1: the front face's reflection is a path (RealtimeSettings::glassFrontPath); 0: with the radiance cache, followed
    // deterministically as the reflections inside are (passes.Indirect's glassTreeToCache).
    uint32_t glassFrontPath;
    // With glassHits: the glass-replaced pixels as a list, so the glass's leftover light runs on them alone.
    // `glassList` holds a dispatch's arguments (three words, passes.Indirect's glassArguments) and the count (the
    // fourth, cleared before the primary rays); `glassPixels` the pixels, x | y << 16, in no order.
    VCPT_PTR(uint) glassList;
    VCPT_PTR(uint) glassPixels;
    // Caustics at the camera's hit through two smooth glass faces (VCPT_CAUSTICS_*): manifold next event estimation
    // there (RealtimeSettings::causticMnee), MIS-weighted against the emission the indirect path's first bounce ray
    // finds through smooth glass refractions alone, or alone without an indirect path; or the radiance cache's caustic
    // cells (RealtimeSettings::causticCache), which training fills with the same MIS estimate; or off.
    uint32_t causticMnee;
    // 1: with causticMnee, light-only emitters too (RealtimeSettings::causticLightOnly).
    uint32_t causticLightOnly;
    // 1: paths that end in the radiance cache read its caustic cells too, and training leaves the light its BSDF rays
    // find through smooth glass alone out of an ordinary cell whose caustic twin is readable
    // (RealtimeSettings::causticCachePaths; decision 0177); 0: the ordinary cells hold that light.
    uint32_t causticCachePaths;
    // VCPT_DISPERSION_* bits: SLABS, a path or manifold sample that leaves dispersive glass along the direction it
    // entered by drops its wavelength and weight (passes.RestirCommon's kSlabExitCosine; RealtimeSettings::
    // dispersionSlabs, decision 0202); TRAINING, cache training's paths take wavelengths at dispersive glass
    // (RealtimeSettings::cacheTrainingDispersion, decision 0205; without it they refract at n_d); PATHS, the indirect
    // paths and manifold samples take them (RealtimeSettings::pathDispersion; without it they refract at n_d); GLOSSY,
    // also from camera surfaces that aren't diffuse-dominant (RealtimeSettings::glossyPathDispersion, decision
    // 0212).
    uint32_t dispersionFlags;
    // With causticMnee: the pixels whose light sample's seed crosses glass, listed by ReSTIR shade for passes.Caustics.
    // `causticList` holds a dispatch's arguments (three words, passes.Caustics' causticArguments) and the count (the
    // fourth, cleared each frame); `causticPixels` the pixels' indices, in no order. With the caustic cells, the next
    // four words are training's walks' (passes.CacheTraining), whose entries follow the pixels in causticPixels.
    VCPT_PTR(uint) causticList;
    VCPT_PTR(uint) causticPixels;
    // History confidence from ReSTIR DI's temporal gradients (the design notes;
    // RealtimeSettings::historyConfidence; passes.HistoryConfidence), all null with it off. 7d keeps each pixel's
    // shaded direct luminance, diffuse and specular as two halves, which picks each 4 x 4 stratum's gradient pixel.
    VCPT_PTR(uint32_t) directLuminance;
    VCPT_PTR(uint32_t) previousDirectLuminance; // last frame's
    // Per stratum: |difference| and the larger value, diffuse and specular (x, y, z, w); the filter's ping-pong pair,
    // the gradients pass writing and the last step leaving the result in `gradients`.
    VCPT_PTR(float4) gradients;
    VCPT_PTR(float4) gradientsSwap;
    VCPT_PTR(uint32_t) confidence;         // per pixel: diffuse and specular confidence in [0, 1] as two halves
    VCPT_PTR(uint32_t) previousConfidence; // last frame's, for the temporal filter
    uint32_t historyConfidence;            // 1: 7d keeps its luminance and the confidence passes run
    uint32_t confidenceStep;               // the filter's dispatch: its step is 1 << confidenceStep strata
    float confidenceSensitivity;           // confidence = (1 - |difference| / (larger + bias))^this
    float confidenceDarknessBias;          // that bias, an exposed luminance (invariant 6)
    float confidenceBlend;                 // the temporal filter's weight on this frame: 1 / (its history + 1)
    uint32_t confidenceHistoryValid;       // previousConfidence and previousDirectLuminance hold last frame's
    // Each glass instance's bounding sphere (center, radius; scene::SceneBindings::glassSpheres). Manifold samples, and
    // the MIS weight that shares their light with the paths, run only at receivers within (1 + causticReach) radii of
    // one; elsewhere the paths take that light whole (decision 0182). causticReach 0: everywhere.
    VCPT_PTR(float4) glassSpheres;
    uint32_t glassSphereCount;
    float causticReach;
    // 1: some material is thin glass (scene::SceneBindings::thinGlass, M10 step 3): light samples' shadow rays carry
    // the panes' transmittance (core.Trace's segmentLight)
    uint32_t thinGlass;
    // Cache training's Russian roulette (RealtimeSettings::trainingRoulette, VCPT_TRAINING_ROULETTE_*; decision 0204).
    uint32_t trainingRoulette;
    // Where some glass disperses (decision 0200): glassReflections also keeps each glass pixel's leftover light here,
    // RGB9E5 a pixel (cleared to 0 each frame), so passes.Dispersion resamples only the light through the glass; else
    // null.
    VCPT_PTR(uint32_t) glassLeftover;
    // The leftover light's own history (the design notes, stage 1), with RealtimeSettings::glassLayerHistory;
    // else null. glassReflections writes each glass pixel's light (rgb) and its reflection's virtual depth (w: the
    // distance from the camera to the reflection's virtual image; on a curved face its front reflection's paraxial
    // image, stored negative, and -1e-6 where it has none, decision 0224; 0 at a flat face without one, glass seen in
    // mirrors) to `glassLayer`, its glass face's record to `glassFaces`, and a hash of the flat faces its light crossed
    // to `glassKeys` (0 through curved glass; null: none, RealtimeSettings::glassLayerFacetKeys, decision 0241);
    // a smooth clear coat's pixel holds the object its mirror ray met instead (decision 0255);
    // passes. Indirect's glassLayerHistory reads last frame's history where the virtual image was and adds the result
    // to the lit view. `glassHistory`: RGB9E5, then the history's length in the low 6 bits, the facet key in the next
    // 10, and the frame's stamp in the high 16 (a pixel last written in another frame holds none).
    VCPT_PTR(float4) glassLayer;
    VCPT_PTR(uint4) glassFaces;
    VCPT_PTR(uint4) previousGlassFaces;
    VCPT_PTR(uint2) glassHistory;
    VCPT_PTR(uint2) previousGlassHistory;
    VCPT_PTR(uint32_t) glassKeys;
    uint32_t glassHistoryValid; // last frame's glass buffers hold the same scene's (no reset, cut or resize)
    uint32_t glassHistoryMax;   // the history's longest, in frames
    // A frame's layer brighter than this many times its history, plus 0.05 exposed, is scaled down to it before it
    // blends, and the history brighter than this many times the frame's too while the history is shorter than
    // glassLayerFireflyHistory frames (RealtimeSettings::glassLayerFireflyScale, 0: off; and
    // glassLayerFireflyHistoryFrames).
    float glassLayerFireflyScale;
    // The layer's spatial filter (the design notes, stage 2; RealtimeSettings::glassLayerFilterSteps): one
    // dispatch a step, each reading glassFilterIn and writing glassFilterOut at a stride of glassFilterStride pixels;
    // the step with glassFilterLast adds the result to the lit view. Each pixel RGB9E5, then its virtual depth as a
    // half in the high 16 bits and the frame's stamp with the facet key below (passes.Indirect's glassFilterTag: a
    // pixel last written in another frame isn't glass this frame). Null glassFilterOut: no filter, the history pass
    // adds the layer itself.
    uint32_t glassFilterStride;
    VCPT_PTR(uint2) glassFilterIn;
    VCPT_PTR(uint2) glassFilterOut;
    uint32_t glassFilterLast;
    float glassFilterSigma; // the luminance stop's relative difference (RealtimeSettings::glassLayerFilterSigma)
    // The flat mirrors (scene::SceneBindings::mirrorPlanes, float4[4] each) and their count, and 1 where the camera's
    // hits take a light sample through them (RealtimeSettings::mirrorNee, the design notes).
    VCPT_PTR(float4) mirrorPlanes;
    uint32_t mirrorPlaneCount;
    uint32_t mirrorNee;
    // On curved glass faces (a negative layer depth), the layer filter's first step caps a pixel's light at this many
    // times its brightest curved neighbor's, and its first two steps blur within the face's depth (RealtimeSettings::
    // glassLayerCurvedFirefly; 0: curved faces' layer passes as found).
    float glassFilterCurvedScale;
    uint32_t glassLayerFireflyHistory;
    // A glass tree's ray that lands on a receive-only surface takes its light from a light sample resampled from this
    // many candidates, not the cache; 0: the cache (RealtimeSettings::glassTreeReceiveOnly and glassTreeCandidates,
    // decisions 0220 and 0221).
    uint32_t glassTreeReceiveOnly;
    // 1: curved glass faces' layer carries its front reflection's paraxial virtual depth, negative, and
    // glassLayerHistory reads its history there (RealtimeSettings::glassLayerCurvedHistory, decision 0224).
    uint32_t glassCurvedHistory;
    // 1: a smooth clear coat the camera sees directly reflects in the glass layer (passes.Indirect's coatReflections),
    // not in the estimators of the pixel's own light (passes.RestirCommon's loadSurface;
    // RealtimeSettings::coatReflections).
    uint32_t coatLayer;
    float tanHalfFovY; // this frame's, as previousTanHalfFovY
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(ReprojectionParams) == 152);
static_assert(sizeof(ReprojectionViewParams) == 24);
static_assert(sizeof(LayerListsParams) == 40);
static_assert(sizeof(GpuLightGrid) == 96);
static_assert(sizeof(LightGridParams) == 216);
static_assert(sizeof(GpuPackedEmitter) == 128);
static_assert(sizeof(GpuDenoise) == 280);
static_assert(sizeof(RestirParams) == 1544);
static_assert(sizeof(GpuLightGuide) == 56);
static_assert(sizeof(LightGuideResolveParams) == 80);

inline constexpr std::array kReprojectionParamsFields = {
    VCPT_FIELD(ReprojectionParams, geometries),
    VCPT_FIELD(ReprojectionParams, instances),
    VCPT_FIELD(ReprojectionParams, hits),
    VCPT_FIELD(ReprojectionParams, previousHits),
    VCPT_FIELD(ReprojectionParams, instanceRemap),
    VCPT_FIELD(ReprojectionParams, reprojection),
    VCPT_FIELD(ReprojectionParams, previousViewToWorld),
    VCPT_FIELD(ReprojectionParams, size),
    VCPT_FIELD(ReprojectionParams, previousTanHalfFovY),
    VCPT_FIELD(ReprojectionParams, previousValid),
    VCPT_FIELD(ReprojectionParams, motion),
    VCPT_FIELD(ReprojectionParams, instanceRemapCount),
    VCPT_FIELD(ReprojectionParams, cameraPosition),
    VCPT_FIELD(ReprojectionParams, footprintQuality),
    VCPT_FIELD(ReprojectionParams, replacements),
    VCPT_FIELD(ReprojectionParams, curvedSearch),
    VCPT_FIELD(ReprojectionParams, pad0),
};
inline constexpr StructLayout kReprojectionParamsLayout{
    .name = "ReprojectionParams",
    .module = "passes.Reprojection",
    .size = sizeof(ReprojectionParams),
    .fields = kReprojectionParamsFields,
};

inline constexpr std::array kReprojectionViewParamsFields = {
    VCPT_FIELD(ReprojectionViewParams, reprojection),
    VCPT_FIELD(ReprojectionViewParams, size),
    VCPT_FIELD(ReprojectionViewParams, output),
    VCPT_FIELD(ReprojectionViewParams, pad0),
};
inline constexpr StructLayout kReprojectionViewParamsLayout{
    .name = "ReprojectionViewParams",
    .module = "passes.ReprojectionView",
    .size = sizeof(ReprojectionViewParams),
    .fields = kReprojectionViewParamsFields,
};

inline constexpr std::array kLayerListsParamsFields = {
    VCPT_FIELD(LayerListsParams, counts),      VCPT_FIELD(LayerListsParams, arguments),
    VCPT_FIELD(LayerListsParams, frameGroups), VCPT_FIELD(LayerListsParams, indirectGroups),
    VCPT_FIELD(LayerListsParams, limit),       VCPT_FIELD(LayerListsParams, countCount),
};
inline constexpr StructLayout kLayerListsParamsLayout{
    .name = "LayerListsParams",
    .module = "passes.LayerLists",
    .size = sizeof(LayerListsParams),
    .fields = kLayerListsParamsFields,
};

inline constexpr std::array kGpuPackedEmitterFields = {
    VCPT_FIELD(GpuPackedEmitter, p0),
    VCPT_FIELD(GpuPackedEmitter, emissionTexture),
    VCPT_FIELD(GpuPackedEmitter, p1),
    VCPT_FIELD(GpuPackedEmitter, area),
    VCPT_FIELD(GpuPackedEmitter, p2),
    VCPT_FIELD(GpuPackedEmitter, flags),
    VCPT_FIELD(GpuPackedEmitter, normal),
    VCPT_FIELD(GpuPackedEmitter, emissionCosInner),
    VCPT_FIELD(GpuPackedEmitter, emission),
    VCPT_FIELD(GpuPackedEmitter, emissionCosOuter),
    VCPT_FIELD(GpuPackedEmitter, groupMultiplier),
    VCPT_FIELD(GpuPackedEmitter, pad0),
    VCPT_FIELD(GpuPackedEmitter, uv0),
    VCPT_FIELD(GpuPackedEmitter, uv1),
    VCPT_FIELD(GpuPackedEmitter, uv2),
    VCPT_FIELD(GpuPackedEmitter, pad1),
};
inline constexpr StructLayout kGpuPackedEmitterLayout{
    .name = "GpuPackedEmitter",
    .module = "passes.RestirCommon",
    .size = sizeof(GpuPackedEmitter),
    .fields = kGpuPackedEmitterFields,
};

inline constexpr std::array kGpuLightGridFields = {
    VCPT_FIELD(GpuLightGrid, camera),         VCPT_FIELD(GpuLightGrid, cellSize),
    VCPT_FIELD(GpuLightGrid, dims),           VCPT_FIELD(GpuLightGrid, cascades),
    VCPT_FIELD(GpuLightGrid, marks),          VCPT_FIELD(GpuLightGrid, cells),
    VCPT_FIELD(GpuLightGrid, slots),          VCPT_FIELD(GpuLightGrid, guideEntries),
    VCPT_FIELD(GpuLightGrid, slotVisibility), VCPT_FIELD(GpuLightGrid, slotsPerCell),
    VCPT_FIELD(GpuLightGrid, maxCells),       VCPT_FIELD(GpuLightGrid, jitter),
    VCPT_FIELD(GpuLightGrid, guideShare),     VCPT_FIELD(GpuLightGrid, guideTarget),
    VCPT_FIELD(GpuLightGrid, coherentPicks),
};
inline constexpr StructLayout kGpuLightGridLayout{
    .name = "GpuLightGrid",
    .module = "passes.LightGridBuild",
    .size = sizeof(GpuLightGrid),
    .fields = kGpuLightGridFields,
};

inline constexpr std::array kGpuLightGuideFields = {
    VCPT_FIELD(GpuLightGuide, fingerprints),
    VCPT_FIELD(GpuLightGuide, emitters),
    VCPT_FIELD(GpuLightGuide, counts),
    VCPT_FIELD(GpuLightGuide, history),
    VCPT_FIELD(GpuLightGuide, unlistedCounts),
    VCPT_FIELD(GpuLightGuide, unlistedHistory),
    VCPT_FIELD(GpuLightGuide, on),
    VCPT_FIELD(GpuLightGuide, pad0),
};
inline constexpr StructLayout kGpuLightGuideLayout{
    .name = "GpuLightGuide",
    .module = "passes.LightGuideResolve",
    .size = sizeof(GpuLightGuide),
    .fields = kGpuLightGuideFields,
};

inline constexpr std::array kLightGuideResolveParamsFields = {
    VCPT_FIELD(LightGuideResolveParams, guide),
    VCPT_FIELD(LightGuideResolveParams, emitterRemap),
    VCPT_FIELD(LightGuideResolveParams, emitterRemapCount),
    VCPT_FIELD(LightGuideResolveParams, emitterCount),
    VCPT_FIELD(LightGuideResolveParams, mode),
    VCPT_FIELD(LightGuideResolveParams, pad0),
};
inline constexpr StructLayout kLightGuideResolveParamsLayout{
    .name = "LightGuideResolveParams",
    .module = "passes.LightGuideResolve",
    .size = sizeof(LightGuideResolveParams),
    .fields = kLightGuideResolveParamsFields,
};

inline constexpr std::array kLightGridParamsFields = {
    VCPT_FIELD(LightGridParams, grid),       VCPT_FIELD(LightGridParams, geometries),
    VCPT_FIELD(LightGridParams, instances),  VCPT_FIELD(LightGridParams, hits),
    VCPT_FIELD(LightGridParams, lightNodes), VCPT_FIELD(LightGridParams, lightTrails),
    VCPT_FIELD(LightGridParams, size),       VCPT_FIELD(LightGridParams, seed),
    VCPT_FIELD(LightGridParams, frameIndex), VCPT_FIELD(LightGridParams, guide),
    VCPT_FIELD(LightGridParams, mode),       VCPT_FIELD(LightGridParams, pad0),
};
inline constexpr StructLayout kLightGridParamsLayout{
    .name = "LightGridParams",
    .module = "passes.LightGridBuild",
    .size = sizeof(LightGridParams),
    .fields = kLightGridParamsFields,
};

inline constexpr std::array kRestirParamsFields = {
    VCPT_FIELD(RestirParams, tlas),
    VCPT_FIELD(RestirParams, previousTlas),
    VCPT_FIELD(RestirParams, geometries),
    VCPT_FIELD(RestirParams, instances),
    VCPT_FIELD(RestirParams, materials),
    VCPT_FIELD(RestirParams, emitters),
    VCPT_FIELD(RestirParams, lightNodes),
    VCPT_FIELD(RestirParams, lightTrails),
    VCPT_FIELD(RestirParams, lightGroups),
    VCPT_FIELD(RestirParams, hits),
    VCPT_FIELD(RestirParams, previousHits),
    VCPT_FIELD(RestirParams, reprojection),
    VCPT_FIELD(RestirParams, candidates),
    VCPT_FIELD(RestirParams, temporalReservoirs),
    VCPT_FIELD(RestirParams, reservoirs),
    VCPT_FIELD(RestirParams, previousReservoirs),
    VCPT_FIELD(RestirParams, bounceHits),
    VCPT_FIELD(RestirParams, surfaces),
    VCPT_FIELD(RestirParams, previousSurfaces),
    VCPT_FIELD(RestirParams, instanceRemap),
    VCPT_FIELD(RestirParams, blueNoise),
    VCPT_FIELD(RestirParams, packedEmitters),
    VCPT_FIELD(RestirParams, emitterCodes),
    VCPT_FIELD(RestirParams, previousLightGroups),
    VCPT_FIELD(RestirParams, emitterRemap),
    VCPT_FIELD(RestirParams, lightChanges),
    VCPT_FIELD(RestirParams, tables),
    VCPT_FIELD(RestirParams, grid),
    VCPT_FIELD(RestirParams, viewToWorld),
    VCPT_FIELD(RestirParams, previousViewToWorld),
    VCPT_FIELD(RestirParams, size),
    VCPT_FIELD(RestirParams, pixelSpread),
    VCPT_FIELD(RestirParams, emitterCount),
    VCPT_FIELD(RestirParams, frameIndex),
    VCPT_FIELD(RestirParams, seed),
    VCPT_FIELD(RestirParams, lightCandidates),
    VCPT_FIELD(RestirParams, bsdfCandidates),
    VCPT_FIELD(RestirParams, triangleSampling),
    VCPT_FIELD(RestirParams, diffuse),
    VCPT_FIELD(RestirParams, specular),
    VCPT_FIELD(RestirParams, direct),
    VCPT_FIELD(RestirParams, output),
    VCPT_FIELD(RestirParams, exposure),
    VCPT_FIELD(RestirParams, emitterRemapCount),
    VCPT_FIELD(RestirParams, lightChangeCount),
    VCPT_FIELD(RestirParams, temporalReuse),
    VCPT_FIELD(RestirParams, historyLimit),
    VCPT_FIELD(RestirParams, biasCorrection),
    VCPT_FIELD(RestirParams, spatialReuse),
    VCPT_FIELD(RestirParams, spatialNeighbors),
    VCPT_FIELD(RestirParams, spatialRadius),
    VCPT_FIELD(RestirParams, spatialBiasCorrection),
    VCPT_FIELD(RestirParams, terminatorCutoff),
    VCPT_FIELD(RestirParams, lightChangeHistoryLimit),
    VCPT_FIELD(RestirParams, movingLightHistoryLimit),
    VCPT_FIELD(RestirParams, occluderInfluence),
    VCPT_FIELD(RestirParams, giOccluderHistory),
    VCPT_FIELD(RestirParams, occluderFrames),
    VCPT_FIELD(RestirParams, giJacobianLimit),
    VCPT_FIELD(RestirParams, spatialNeighborsLongHistory),
    VCPT_FIELD(RestirParams, spatialLongHistory),
    VCPT_FIELD(RestirParams, spatialNeighborsSettled),
    VCPT_FIELD(RestirParams, checkerboard),
    VCPT_FIELD(RestirParams, instanceRemapCount),
    VCPT_FIELD(RestirParams, previousTanHalfFovY),
    VCPT_FIELD(RestirParams, previousValid),
    VCPT_FIELD(RestirParams, visibilityReuse),
    VCPT_FIELD(RestirParams, sampling),
    VCPT_FIELD(RestirParams, view),
    VCPT_FIELD(RestirParams, motion),
    VCPT_FIELD(RestirParams, historySelection),
    VCPT_FIELD(RestirParams, indirectBounces),
    VCPT_FIELD(RestirParams, indirectResolution),
    VCPT_FIELD(RestirParams, indirectDiffuse),
    VCPT_FIELD(RestirParams, indirectSpecular),
    VCPT_FIELD(RestirParams, indirect),
    VCPT_FIELD(RestirParams, nearMirrorBsdfCandidates),
    VCPT_FIELD(RestirParams, nearMirrorTemporalReuse),
    VCPT_FIELD(RestirParams, cacheOn),
    VCPT_FIELD(RestirParams, cache),
    VCPT_FIELD(RestirParams, cacheTrainingBoost),
    VCPT_FIELD(RestirParams, cacheTermination),
    VCPT_FIELD(RestirParams, cacheCellsPerDistance),
    VCPT_FIELD(RestirParams, cacheTerminationAlpha),
    VCPT_FIELD(RestirParams, cacheSelfTraining),
    VCPT_FIELD(RestirParams, cacheSelfTrainingDepth),
    VCPT_FIELD(RestirParams, cacheGlossyVerticesFree),
    VCPT_FIELD(RestirParams, cacheLightChangeCut),
    VCPT_FIELD(RestirParams, cacheTrainingTile),
    VCPT_FIELD(RestirParams, cacheCoarse),
    VCPT_FIELD(RestirParams, glassGather),
    VCPT_FIELD(RestirParams, denoise),
    VCPT_FIELD(RestirParams, guide),
    VCPT_FIELD(RestirParams, mutations),
    VCPT_FIELD(RestirParams, mutationAngleMin),
    VCPT_FIELD(RestirParams, mutationAngleMax),
    VCPT_FIELD(RestirParams, giOn),
    VCPT_FIELD(RestirParams, giSamples),
    VCPT_FIELD(RestirParams, giReservoirs),
    VCPT_FIELD(RestirParams, previousGiReservoirs),
    VCPT_FIELD(RestirParams, giTemporalReuse),
    VCPT_FIELD(RestirParams, giSpatialNeighbors),
    VCPT_FIELD(RestirParams, giHistoryLimit),
    VCPT_FIELD(RestirParams, giBoilingFilter),
    VCPT_FIELD(RestirParams, giMutations),
    VCPT_FIELD(RestirParams, giRoughAlpha),
    VCPT_FIELD(RestirParams, giLightChangeFrames),
    VCPT_FIELD(RestirParams, textureFootprintScale),
    VCPT_FIELD(RestirParams, primaryNormalFiltering),
    VCPT_FIELD(RestirParams, pathTextureFootprint),
    VCPT_FIELD(RestirParams, giTemporalReservoirs),
    VCPT_FIELD(RestirParams, replacements),
    VCPT_FIELD(RestirParams, giReconnectionDistance),
    VCPT_FIELD(RestirParams, continuationStride),
    VCPT_FIELD(RestirParams, continuations),
    VCPT_FIELD(RestirParams, continuationCounts),
    VCPT_FIELD(RestirParams, cacheSharpReflections),
    VCPT_FIELD(RestirParams, cacheJitter),
    VCPT_FIELD(RestirParams, indirectTerms),
    VCPT_FIELD(RestirParams, lightOnlyMisAlpha),
    VCPT_FIELD(RestirParams, lightOnlyCandidateAlpha),
    VCPT_FIELD(RestirParams, giHalfResolutionReuse),
    VCPT_FIELD(RestirParams, giRoughReceivers),
    VCPT_FIELD(RestirParams, cacheTrainingRandomView),
    VCPT_FIELD(RestirParams, glassInnerReflections),
    VCPT_FIELD(RestirParams, glassHits),
    VCPT_FIELD(RestirParams, glassReflectionLimit),
    VCPT_FIELD(RestirParams, glassFrontPath),
    VCPT_FIELD(RestirParams, glassList),
    VCPT_FIELD(RestirParams, glassPixels),
    VCPT_FIELD(RestirParams, causticMnee),
    VCPT_FIELD(RestirParams, causticLightOnly),
    VCPT_FIELD(RestirParams, causticCachePaths),
    VCPT_FIELD(RestirParams, dispersionFlags),
    VCPT_FIELD(RestirParams, causticList),
    VCPT_FIELD(RestirParams, causticPixels),
    VCPT_FIELD(RestirParams, directLuminance),
    VCPT_FIELD(RestirParams, previousDirectLuminance),
    VCPT_FIELD(RestirParams, gradients),
    VCPT_FIELD(RestirParams, gradientsSwap),
    VCPT_FIELD(RestirParams, confidence),
    VCPT_FIELD(RestirParams, previousConfidence),
    VCPT_FIELD(RestirParams, historyConfidence),
    VCPT_FIELD(RestirParams, confidenceStep),
    VCPT_FIELD(RestirParams, confidenceSensitivity),
    VCPT_FIELD(RestirParams, confidenceDarknessBias),
    VCPT_FIELD(RestirParams, confidenceBlend),
    VCPT_FIELD(RestirParams, confidenceHistoryValid),
    VCPT_FIELD(RestirParams, glassSpheres),
    VCPT_FIELD(RestirParams, glassSphereCount),
    VCPT_FIELD(RestirParams, causticReach),
    VCPT_FIELD(RestirParams, thinGlass),
    VCPT_FIELD(RestirParams, trainingRoulette),
    VCPT_FIELD(RestirParams, glassLeftover),
    VCPT_FIELD(RestirParams, glassLayer),
    VCPT_FIELD(RestirParams, glassFaces),
    VCPT_FIELD(RestirParams, previousGlassFaces),
    VCPT_FIELD(RestirParams, glassHistory),
    VCPT_FIELD(RestirParams, previousGlassHistory),
    VCPT_FIELD(RestirParams, glassKeys),
    VCPT_FIELD(RestirParams, glassHistoryValid),
    VCPT_FIELD(RestirParams, glassHistoryMax),
    VCPT_FIELD(RestirParams, glassLayerFireflyScale),
    VCPT_FIELD(RestirParams, glassFilterStride),
    VCPT_FIELD(RestirParams, glassFilterIn),
    VCPT_FIELD(RestirParams, glassFilterOut),
    VCPT_FIELD(RestirParams, glassFilterLast),
    VCPT_FIELD(RestirParams, glassFilterSigma),
    VCPT_FIELD(RestirParams, mirrorPlanes),
    VCPT_FIELD(RestirParams, mirrorPlaneCount),
    VCPT_FIELD(RestirParams, mirrorNee),
    VCPT_FIELD(RestirParams, glassFilterCurvedScale),
    VCPT_FIELD(RestirParams, glassLayerFireflyHistory),
    VCPT_FIELD(RestirParams, glassTreeReceiveOnly),
    VCPT_FIELD(RestirParams, glassCurvedHistory),
    VCPT_FIELD(RestirParams, coatLayer),
    VCPT_FIELD(RestirParams, tanHalfFovY),
};
inline constexpr std::array kGpuDenoiseFields = {
    VCPT_FIELD(GpuDenoise, on),
    VCPT_FIELD(GpuDenoise, accumulate),
    VCPT_FIELD(GpuDenoise, fireflyLimit),
    VCPT_FIELD(GpuDenoise, diffuseHistory),
    VCPT_FIELD(GpuDenoise, specularHistoryMin),
    VCPT_FIELD(GpuDenoise, specularHistoryMax),
    VCPT_FIELD(GpuDenoise, fastHistory),
    VCPT_FIELD(GpuDenoise, lightChangeHistory),
    VCPT_FIELD(GpuDenoise, movingLightHistory),
    VCPT_FIELD(GpuDenoise, occluderHistory),
    VCPT_FIELD(GpuDenoise, specularLobe),
    VCPT_FIELD(GpuDenoise, historyValid),
    VCPT_FIELD(GpuDenoise, inputDiffuse),
    VCPT_FIELD(GpuDenoise, inputSpecular),
    VCPT_FIELD(GpuDenoise, historyDiffuse),
    VCPT_FIELD(GpuDenoise, historySpecular),
    VCPT_FIELD(GpuDenoise, previousHistoryDiffuse),
    VCPT_FIELD(GpuDenoise, previousHistorySpecular),
    VCPT_FIELD(GpuDenoise, fastDiffuse),
    VCPT_FIELD(GpuDenoise, fastSpecular),
    VCPT_FIELD(GpuDenoise, previousFastDiffuse),
    VCPT_FIELD(GpuDenoise, previousFastSpecular),
    VCPT_FIELD(GpuDenoise, filterIterations),
    VCPT_FIELD(GpuDenoise, filterStep),
    VCPT_FIELD(GpuDenoise, filterFeedback),
    VCPT_FIELD(GpuDenoise, filterLuminanceSigma),
    VCPT_FIELD(GpuDenoise, filterNormalPower),
    VCPT_FIELD(GpuDenoise, filterRoughnessFraction),
    VCPT_FIELD(GpuDenoise, filterDiffuse0),
    VCPT_FIELD(GpuDenoise, filterDiffuse1),
    VCPT_FIELD(GpuDenoise, filterSpecular0),
    VCPT_FIELD(GpuDenoise, filterSpecular1),
    VCPT_FIELD(GpuDenoise, historyFixFrames),
    VCPT_FIELD(GpuDenoise, historyFixStride),
    VCPT_FIELD(GpuDenoise, antiLagSigmas),
    VCPT_FIELD(GpuDenoise, still),
    VCPT_FIELD(GpuDenoise, filterSymmetricStop),
    VCPT_FIELD(GpuDenoise, filterSignals),
    VCPT_FIELD(GpuDenoise, adaptiveFireflyScale),
    VCPT_FIELD(GpuDenoise, virtualMotion),
    VCPT_FIELD(GpuDenoise, fireflyNearMirrors),
    VCPT_FIELD(GpuDenoise, motionHistory),
    VCPT_FIELD(GpuDenoise, motionParallax),
    VCPT_FIELD(GpuDenoise, pixelAngle),
    VCPT_FIELD(GpuDenoise, normalDetail),
    VCPT_FIELD(GpuDenoise, normalDetailLimit),
    VCPT_FIELD(GpuDenoise, directDirection),
    VCPT_FIELD(GpuDenoise, indirectDirection),
    VCPT_FIELD(GpuDenoise, inputDirection),
    VCPT_FIELD(GpuDenoise, historyDirection),
    VCPT_FIELD(GpuDenoise, previousHistoryDirection),
    VCPT_FIELD(GpuDenoise, filterDirection0),
    VCPT_FIELD(GpuDenoise, filterDirection1),
    VCPT_FIELD(GpuDenoise, virtualConfidence),
    VCPT_FIELD(GpuDenoise, historyFixMinification),
    VCPT_FIELD(GpuDenoise, diskRadiusScale),
    VCPT_FIELD(GpuDenoise, diskScaleFrames),
    VCPT_FIELD(GpuDenoise, fireflyRingStride),
    VCPT_FIELD(GpuDenoise, filterHistoryDeviation),
    VCPT_FIELD(GpuDenoise, specularLobeHistory),
    VCPT_FIELD(GpuDenoise, specularConfidenceCaps),
    VCPT_FIELD(GpuDenoise, specularHistoryClip),
    VCPT_FIELD(GpuDenoise, replacedFlags),
    VCPT_FIELD(GpuDenoise, clampDebt),
    VCPT_FIELD(GpuDenoise, previousClampDebt),
    VCPT_FIELD(GpuDenoise, clampRepayFrames),
    VCPT_FIELD(GpuDenoise, filterGuide),
    VCPT_FIELD(GpuDenoise, previousFilterGuide),
};
inline constexpr StructLayout kGpuDenoiseLayout{
    .name = "GpuDenoise",
    .module = "passes.RestirCommon",
    .size = sizeof(GpuDenoise),
    .fields = kGpuDenoiseFields,
};

inline constexpr StructLayout kRestirParamsLayout{
    .name = "RestirParams",
    .module = "passes.RestirCommon",
    .size = sizeof(RestirParams),
    .fields = kRestirParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
