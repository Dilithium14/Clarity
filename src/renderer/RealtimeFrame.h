#pragma once

// The real-time frame (plan: Real-time frame pipeline): the primary hit, written into the "primary hits" history buffer
// the debug views share; the shared reprojection, one result per pixel that every temporal pass reads (invariant 7);
// ReSTIR DI (the design notes); the indirect path with its radiance cache and ReSTIR GI
// (the design notes); the denoiser and the final resolve
// (the design notes); and a display: the lit view or a debug view.

#include "core/Error.h"
#include "graph/RenderGraph.h"
#include "renderer/LayeredPipeline.h"
#include "renderer/Reference.h"
#include "renderer/SceneViews.h"
#include "rhi/PipelineLibrary.h"
#include "scene/GpuScene.h"
#include "shared/BsdfTables.h"
#include "shared/LobeFilter.h"
#include "shared/Realtime.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace vcpt::renderer {

// What the real-time mode shows, as shared/Realtime.h's VCPT_REALTIME_VIEW_*.
enum class RealtimeView : uint8_t {
    Lit,          // the frame's light so far
    Reprojection, // the shared reprojection result: green where valid (brighter with motion), red where not
    Samples,      // ReSTIR's selected sample per pixel as a hashed color, black without one: pixels sharing a sample
                  // show as patches of one color (copies through reuse; step 12)
    CacheCells,   // the radiance cache's cell at each primary hit as a hashed color, shaded by the view angle: its
                  // size, level steps and normal octants (M7 step 3)
    CacheLight,   // the radiance cache's light at each primary hit's cell, remodulated and exposed; dark blue where the
                  // cell has no entry (M7 step 5)
    CacheOccupancy, // each primary hit's cell by where its entry sits in the probe window, green (its home slot) to
                    // red (the last), magenta where the window is full, dark where it has no entry; along the top a
                    // bar of the live entries' share of the table (white tick: half) (M7 step 5)
    IndirectEnds,   // how each pixel's indirect path ended: in the cache at the bounce hit (green), one vertex later
                    // (yellow) or later still (orange); at the bounce limit without an entry to read (red); by a miss,
                    // Russian roulette or an emitter (blue); none, where the primary hit doesn't reflect (black)
    Guide,          // what the light guide lists at each primary hit's cell (its jittered lookup, as 7a reads it):
                    // red, the share of VCPT_GUIDE_ENTRIES listed; green, the best listed emitter's estimated
                    // visibility; dark blue where the cell has no key, black outside the grid or with the guide off
                    // (the design notes, step 3)
    Confidence,     // history confidence (with historyConfidence): red diffuse, green specular, yellow where both
                    // hold and black where the light changed (the design notes)
};

// For ImGui.
inline constexpr std::array<const char*, 9> kRealtimeViewNames = {"lit",           "reprojection", "samples",
                                                                  "cache-cells",   "cache-light",  "cache-occupancy",
                                                                  "indirect-ends", "guide",        "confidence"};

// Whether a view needs the radiance cache trained, whatever RealtimeSettings::radianceCache says.
constexpr bool viewNeedsCache(RealtimeView view) {
    return view == RealtimeView::CacheLight || view == RealtimeView::CacheOccupancy ||
           view == RealtimeView::IndirectEnds;
}

struct RealtimeSettings;
// Whether a frame with these settings runs the radiance cache: for the indirect path, or for a view of it.
bool cacheRuns(const RealtimeSettings& settings);

// How ReSTIR's reuse weighs reservoirs from other surfaces, as shared/Realtime.h's VCPT_BIAS_CORRECTION_* (plan rules:
// every bias-introducing technique gets a switch). RayTraced is unbiased while the geometry is still (the visibility
// at last frame's surface is traced in this frame's scene); Unshadowed darkens where visibility changed between the
// surfaces; None (1/M) also where their targets differ.
enum class BiasCorrection : uint8_t {
    None,
    Unshadowed,
    RayTraced,
};

// For ImGui and the command line.
inline constexpr std::array<const char*, 3> kBiasCorrectionNames = {"none", "unshadowed", "ray-traced"};

// When ReSTIR runs as a checkerboard (step 10; decisions 0043, 0044, 0148 and 0228): never (the default: decision
// 0044, before the denoiser, found it doubled the noise in motion at the scale of 16 x 16 pixel patches; decision 0228
// found its half-resolution indirect light made blobs in motion), while the camera moves (the performance preset's:
// decision 0148, about 5.5 ms less then, 18 ms on the 2026-12-13 walk), or always (a still view then reuses
// neighbors' histories, noisier).
enum class Checkerboard : uint8_t {
    Off,
    Moving,
    Always,
};

inline constexpr std::array<const char*, 3> kCheckerboardNames = {"off", "moving", "always"};

// The spatial filter's taps (RealtimeSettings::spatialFilterKernel).
enum class FilterKernel : uint8_t {
    Atrous,
    Disk,
};
inline constexpr std::array<const char*, 2> kFilterKernelNames = {"atrous", "disk"};

// Where ReSTIR's sampling decisions come from (M6 step 11; the design notes): hashed Owen-scrambled Sobol,
// or FAST spatiotemporal blue noise optimized for a Gaussian in space and an exponential moving average over time, the
// two filters combined as a product or added.
enum class Sampling : uint8_t {
    Sobol,
    FastProduct,
    FastSeparate,
};

inline constexpr std::array<const char*, 3> kSamplingNames = {"sobol", "fast-product", "fast-separate"};

// Which of last frame's pixels ReSTIR's temporal reuse reads, as shared/Realtime.h's VCPT_HISTORY_* (step 12). The
// shared reprojection rounds the reprojected point to the pixel it lands in, so the offset to last frame's pixel is
// constant over bands of pixels and steps by one at their edges, where two pixels read one history or one is skipped:
// moving forward, the edges form a grid warped by the perspective, and inside each cell last frame's noise moves as a
// rigid block. Stochastic selection picks one of the four nearest pixels with bilinear probabilities per pixel and
// frame, so no edge stays put and the history follows the surface on average (decision 0046).
enum class HistorySelection : uint8_t {
    Nearest,
    Stochastic,
};

inline constexpr std::array<const char*, 2> kHistorySelectionNames = {"nearest", "stochastic"};

// Cache training's Russian roulette, as shared/CacheConstants.h's VCPT_TRAINING_ROULETTE_* (decision 0204).
enum class TrainingRoulette : uint8_t {
    Path,
    Vertex,
    Off,
};

inline constexpr std::array<const char*, 3> kTrainingRouletteNames = {"path", "vertex", "off"};

// Which pixels the indirect path traces, as shared/Realtime.h's VCPT_INDIRECT_*: one per 2 x 2 block by default
// (decision 0021), moving around the block each frame (decision 0047) or at its top-left pixel, or every pixel.
enum class IndirectResolution : uint8_t {
    HalfRotating,
    HalfFixed,
    Full,
};

inline constexpr std::array<const char*, 3> kIndirectResolutionNames = {"half", "half-fixed", "full"};

// Virtual motion's roughness test where the pixel and the tap are both near-mirrors (decisions 0128 and 0129): by the
// ratio of their α (the default), by the stop relative to α that rougher surfaces take (decision 0092's), or none.
enum class VirtualRoughness : uint8_t {
    Ratio,
    Strict,
    Off,
};

inline constexpr std::array<const char*, 3> kVirtualRoughnessNames = {"ratio", "strict", "off"};

// The indirect path's highest bounce limit: the reference's (kReferenceMaxBounces), less the primary hit's bounce.
inline constexpr uint32_t kMaxIndirectBounces = kReferenceMaxBounces - 1;
// The most neighbors ReSTIR GI's spatial reuse tries (passes.RestirGiSpatial's kMaxGiSpatialNeighbors).
inline constexpr uint32_t kMaxGiSpatialNeighbors = 8;
// The cache's training tile side (RealtimeSettings::cacheTrainingTile), in pixels.
inline constexpr uint32_t kMinCacheTrainingTile = 2;
inline constexpr uint32_t kMaxCacheTrainingTile = 8;

// The most BSDF candidates a near-mirror pixel draws (decision 0049).
inline constexpr uint32_t kMaxBsdfCandidates = VCPT_MAX_BSDF_CANDIDATES;

// The most light candidates a pixel draws (the plan's range is 8 to 32).
inline constexpr uint32_t kMaxLightCandidates = 32;

// The most neighbors spatial reuse tries per pixel (passes.RestirSpatial's kMaxSpatialNeighbors; the plan's range is
// 3 to 5).
inline constexpr uint32_t kMaxSpatialNeighbors = 8;

// The uint4 words of one pixel's reuse surface, written by ReSTIR's 7a and read by 7b to 7d (step 10).
inline constexpr uint64_t kReuseSurfaceWords = VCPT_REUSE_SURFACE_WORDS;

// The light grid around the camera (core.LightGrid): cascades of 48 x 24 x 48 cells, each doubling the last one's cell
// size, so with 0.25 m cells near the camera the fourth reaches 48 m to each side and 24 m up and down. Pools for up to
// 16384 cells a frame (with 256 slots, 32 MB; lit Sponza at 1440p uses about 2000); points outside every cascade, and
// cells past that count, draw their light candidates from the light BVH.
inline constexpr uint3 kLightGridDims{48U, 24U, 48U};
inline constexpr uint32_t kLightGridCascades = 4;
inline constexpr uint32_t kLightGridMaxCells = 16384;
inline constexpr uint32_t kMaxLightGridSlots = 256;
inline constexpr uint32_t kMaxRestirMutations = 8;
inline constexpr uint32_t kMaxRestirGiMutations = 4;
// passes.LobeFilter's least share of a level worth reading.
inline constexpr float kLobeMinWeight = 1e-3F;
inline constexpr uint32_t kMaxSpatialFilterIterations = 5; // SVGF's count: strides up to 16, a 65 x 65 footprint
inline constexpr float kMaxLightGridJitter = 4.0F; // cells (8 measured no better, and 2.5 ms slower: decision 0036)

// Where 7b and 7c go in the frame (RealtimeSettings::diReuseOrder).
enum class DiReuseOrder : uint8_t {
    AfterIndirect,  // after the indirect path and ReSTIR GI, before 7d
    BeforeTraining, // right after 7a, before the cache's training
    BeforeIndirect, // after the cache's resolve, before 8c
};

struct RealtimeSettings {
    RealtimeView view = RealtimeView::Lit;
    // The exposure the exposure-relative thresholds take (invariant 6): the radiance cache's fixed point and clamp,
    // light change influence. The display's exposure is the post pass's (renderer/Post.h), which the app's renderer
    // copies here: manual, or auto-exposure's latest reading.
    float ev100 = kNeutralEv100;
    // ReSTIR DI's initial candidates: light BVH samples (decision 0030: 8 to start) and the BSDF candidate. Either may
    // be off (tests: each strategy alone converges to the same image), not both.
    uint32_t lightCandidates = 8;
    bool bsdfCandidate = true;
    // BSDF candidates on near-mirrors (GGX α below 0.05), where only BSDF sampling finds a lamp's reflection (decision
    // 0049): 1 to kMaxBsdfCandidates, one more ray each. Unbiased whatever the count (it depends on the material
    // alone).
    uint32_t nearMirrorBsdfCandidates = 3;
    // Temporal reuse on near-mirrors (decision 0049: on). Off, the brightest highlights on normal-mapped near-mirrors
    // flicker less (with the primary ray jittered within its pixel, their history sample is often worthless), but the
    // rest of those surfaces lose the history they need: in lit Sponza's plant view, 5.9% of lit pixels black against
    // 1.9%.
    bool nearMirrorTemporalReuse = true;
    // How light candidates pick a point: by area, unlike the reference (decision 0032: under resampling it is as good
    // or better and cheaper).
    TriangleSampling triangleSampling = TriangleSampling::Area;
    // MCMC mutations of each visible final sample in 7d (the design notes): Metropolis-Hastings
    // steps per pixel and frame (0: off), each rotating the sample's direction by an angle drawn log-uniformly between
    // the two angles (radians) and tracing the light point it finds. Unbiased; they decorrelate neighbors' copies of
    // one sample: under lit Sponza's roof one mutation took the clumps from 36% of the lit pixels to none for 0.8 ms at
    // 1440p (decision 0067).
    uint32_t restirMutations = 1;
    // ReSTIR GI's spatial reuse: neighbors tried in a disk of `spatialRadius` pixels (0: off; at half resolution with
    // restirGiHalfResolutionReuse). 2 by default, the balanced preset's (decision 0144); the quality preset's 3.
    uint32_t restirGiSpatialNeighbors = 2;
    float restirMutationAngleMin = 0.0005F;
    float restirMutationAngleMax = 0.05F;
    uint32_t seed = 0; // mixed into every pixel's seeds: 0 in the app, one per independent run in tests
    // Light candidates from the light grid (plan: Light grid for ReSTIR candidates; decision 0030), else a light BVH
    // walk per candidate. Unbiased either way; the grid trades the candidates' fit to each surface for cost.
    bool lightGrid = true;
    // Write the direct and indirect light's composites (RealtimeFrameResources::direct and indirect, RGBA32F at full
    // resolution). No pass of the frame reads them: tests and the debug build's finite checks do, so the app turns
    // them off in release (48 bytes a pixel of writes; decision 0113).
    bool lightComposites = true;
    // ReSTIR GI (the design notes; decisions 0069 and 0070): the first bounce's sample, resampled across
    // pixels and frames, in place of the indirect path's own light. On by default (decision 0077).
    bool restirGi = true;
    bool restirGiTemporalReuse = true; // ReSTIR GI's temporal reuse
    // At half resolution, ReSTIR GI's temporal and spatial reuse between blocks, each block's reservoir received by its
    // traced pixel (the design notes, step 2; RTXDI's checkerboard ReSTIR GI); off, the fresh
    // sample passes through there, as before. Unbiased either way.
    bool restirGiHalfResolutionReuse = true;
    // The spatial filter's taps (the design notes, stage 2): 8 on a disk rotated each frame whose
    // radius shrinks with the pixel's history, as NVIDIA's REBLUR sizes its blur (every preset's: decisions 0145 and
    // 0248), or the à-trous 5 x 5's 24 a step. The edge stops are the same.
    FilterKernel spatialFilterKernel = FilterKernel::Disk;
    // ReSTIR GI's history cap, in multiples of the fresh sample's M (ReSTIR DI's historyLimit is its own): 10 copies a
    // lucky sample to fewer pixels than 20 under lit Sponza's roof (decision 0073).
    uint32_t restirGiHistoryLimit = 10;
    // The same cap on frames where the camera moved (decision 0227; 0: restirGiHistoryLimit then too). Temporal reuse
    // keeps a pixel's GI sample for up to the cap's frames, so consecutive frames' indirect light is largely one
    // sample, while the denoiser averages its motion history (8 frames at its parallax) as if each frame were new: its
    // blur shrinks for a convergence that didn't happen, and the samples spatial reuse spread stay as blobs. At 2 on a
    // Backrooms walk, blob-scale noise -12% and the error against the reference -7%; still views keep the full cap.
    // On at 2 since the ghosting suite and Sponza's roof measurement passed with it (2026-12-16, the decision's
    // amendment).
    uint32_t restirGiMotionHistoryLimit = 2;
    // RTXDI's boiling filter on ReSTIR GI's temporal reservoirs, its strength in (0, 1] (0: off; a bias, decision
    // 0073): a reservoir whose luminance times W exceeds its 16 x 16 group's mean over nonzero ones by (10 / strength -
    // 9) times is emptied, so a rare bright sample doesn't spread through reuse (passes.RestirGiBoilingFilter).
    float restirGiBoilingFilter = 0.0F;
    // MCMC mutations of each pixel's final ReSTIR GI sample per frame, 0 (off) to kMaxRestirGiMutations
    // (the design notes, option A): only samples whose light is the radiance cache's at their
    // point, each mutation moving the point to a nearby one whose light is the cache's there too.
    uint32_t restirGiMutations = 0;
    // ReSTIR GI moves a sample to another receiver only where its point is at least this rough (GGX α; decision
    // 0070): reuse assumes the point sends a receiver the light it sent its own, exact for a purely diffuse point.
    float restirGiRoughAlpha = 0.3F;
    // ReSTIR GI moves a sample between receivers only where the reconnection Jacobian (x_s's |cos| over the squared
    // distance, new receiver against old) is within [1 / this, this]; below 1: no limit. Unbiased, as the roughness
    // test: the reverse shift fails too (the design notes, approach 2; RTXDI's 10). Off by default:
    // the reconnection distance below fixed the Backrooms' thin-wall blobs, and this guard added nothing to it
    // (decision 0101).
    float restirGiJacobianLimit = 0.0F;
    // ReSTIR GI moves a sample between receivers only where its point is at least this far from both, in meters (0:
    // no limit). Unbiased, as the roughness test (GRIS's distance condition, §7.5). Without it, a pixel in a crease
    // (its point a fraction of a millimeter from its sample) ran away: copies of one sample, reused between pixels
    // that see it very differently, grew its weight frame after frame (decision 0101: 2 mm stopped it; 1 cm leaves
    // margin and keeps most of a corner's reuse).
    float restirGiReconnectionDistance = 0.01F;
    // In a scene with a material that has a layer (anisotropy, a clear coat), ReSTIR's and the indirect path's passes
    // run without the layers' code and rerun with it only the threads that met such a material, in frames after one
    // where at most this share of the pixels showed one; past it, every thread carries the code (decision 0250). The
    // image is the same. 0 never lists, 1 always does, for timing and comparing the two. Here for the packing.
    float layerListLimit = 0.25F;
    // ReSTIR GI moves a sample only between receivers both at least restirGiRoughAlpha rough, as it already requires of
    // the sample point (decision 0160; GRIS reconnects between two rough vertices). On a glossy floor in motion, reuse
    // kept one point of a nearby wall for many frames and between neighbors: sparkles along the walls the denoiser
    // could not average (seed-to-seed noise 8x the fresh sample's). Unbiased, as the roughness test on the point.
    bool restirGiRoughReceivers = true;
    // For this many frames after a light group changes, ReSTIR GI's temporal reuse keeps at most once the fresh
    // sample's M within the change's influence (0: only on the frame of the change, as decision 0040's caps): its
    // history samples carry the light their points had, and the radiance cache those samples read refills over
    // frames after its cut (decision 0077: 8 brings the light switch's settling from 30 frames back to 16).
    uint32_t restirGiLightChangeFrames = 8;
    // ReSTIR GI's history cap within decision 0097's occluder records (geometry that moved this frame), in multiples
    // of the fresh sample's M: its history's samples hold the light their points had before the occluder moved.
    uint32_t restirGiOccluderHistory = 1;
    // How many frames the occluder caps (here, the denoiser's and the cache's) hold near geometry that moved, counting
    // the frame it moved in (decision 0097), 1 to VCPT_LIGHT_CHANGE_FRAMES.
    uint32_t occluderFrames = 32;
    uint32_t lightGridSlots = 256;   // light samples per cell (decision 0036)
    float lightGridCellSize = 0.25F; // the finest cascade's, in meters
    // Lookups jittered by up to half this many cells along each axis (decision 0036): 0 shows the cells as blotches.
    float lightGridJitter = 4.0F;
    // The light guide (the design notes): each light grid cell learns which emitters
    // its surfaces see, from the shadow rays 7a and 7d trace anyway, draws `lightGuideShare` of its slots from them
    // (λ; the rest from the light BVH, always at least one slot), and with `lightGuideTarget` 7a resamples by p̂ times
    // the guide's visibility estimate (core.LightGuide), without which the drawn candidates lose to the BVH's in
    // resampling. With neither it learns without sampling. Unbiased either way. On by default (decision 0065: with the
    // app's 1 m emitter pieces); it needs the light grid.
    // A warp's lanes in one light grid cell take neighboring slots from one random base (M9 Phase D, stage 1c): each
    // lane's slot stays uniform over the cell's, so the light density is unchanged, but the lanes read few emitter
    // records instead of one each. Unbiased; neighbors' candidates become correlated.
    bool lightGridCoherentPicks = true;
    bool lightGuide = true;
    float lightGuideShare = 0.5F;
    bool lightGuideTarget = true;
    // Temporal reuse (plan: pass 7; Bitterli et al. 2020's history cap of 20 times the current M), ray-traced bias
    // correction by default (decision 0034: about 0.1 ms at 1440p against up to 15% darkening at shadow edges).
    bool temporalReuse = true;
    uint32_t historyLimit = 20;
    // Shorter history where the light changed (decision 0040): within the influence of an instance whose light group
    // changed this frame, and of emitters that moved. The history's samples follow last frame's light, which after a
    // change is a poor fit: switching a group off left one frame's error 25 times its steady level, and a long
    // history under moving lights was worse than none. Unbiased whatever the limits, since a pixel's limit depends on
    // where its surface is, never on which sample its history holds. 0: no history that frame.
    uint32_t lightChangeHistoryLimit = 0;
    uint32_t movingLightHistoryLimit = 1;
    BiasCorrection biasCorrection = BiasCorrection::RayTraced;
    // Spatial reuse (plan: pass 7, one pass on this card): neighbors tried in a disk of `spatialRadius` pixels that
    // halves after each rejected one (Bitterli et al. 2020's 3 in 30 pixels for their unbiased mode), combined by
    // pairwise MIS (Bitterli's dissertation, §9.1) with `spatialBiasCorrection`.
    bool spatialReuse = true;
    uint32_t spatialNeighbors = 3;
    // Adaptive neighbor counts (step 10; decision 0042): `spatialNeighbors` where temporal reuse kept fewer than
    // `spatialLongHistory` frames of history, `spatialNeighborsLongHistory` where it kept more, and
    // `spatialNeighborsSettled` where in addition the camera and the pixel's surface haven't moved since last frame (0:
    // the pixel keeps its own reservoir). Unbiased whatever the counts, since a pixel's count depends on its own M and
    // its reprojection, never on which sample it holds. 3 / 2 / 1 by default, the balanced preset's (decision 0144);
    // the quality preset's 5 / 3 / 1 (decision 0042).
    uint32_t spatialNeighborsLongHistory = 2;
    uint32_t spatialNeighborsSettled = 1;
    uint32_t spatialLongHistory = 20;
    // Checkerboard ReSTIR (step 10; the design notes): 7a to 7d run on half the pixels, a checkerboard
    // that alternates every frame, and a resolve fills the other half from its four edge neighbors' demodulated light
    // (a spatial filter, so a switch; M8's denoiser takes the resolve over).
    Checkerboard checkerboard = Checkerboard::Off; // decision 0228 (0148 had it on while moving)
    // Visibility reuse (Bitterli et al. 2020, §5): 7a traces its selected sample and drops it if occluded, and the
    // shading drops what it finds occluded, so occluded samples don't spread through reuse. Off, reservoirs keep
    // occluded samples and only the shading's ray tests them (for measuring the cheaper bias corrections, step 10).
    bool visibilityReuse = true;
    Sampling sampling = Sampling::Sobol;
    // Stochastic by default (decision 0046): nearest showed a grid of rigid blocks moving forward.
    HistorySelection historySelection = HistorySelection::Stochastic;
    // Dispersion's bands (dispersionBands): the longest a band's offset reaches on the screen, in pixels. Here for
    // the packing.
    float dispersionMaxOffset = 64.0F;
    float spatialRadius = 30.0F;
    BiasCorrection spatialBiasCorrection = BiasCorrection::RayTraced;
    // The shadow terminator fix (decisions 0028, 0037 and 0038): shadow rays that graze a pixel's triangle leave from
    // Hanika's offset point on the smooth surface its vertex normals imply, all of the way at and below the triangle's
    // horizon and none once the light is `terminatorCutoff` (a cosine) above it; light is accepted above the vertex
    // normal's horizon. 0.3 is Dilithium's choice from lit Sponza (Cycles' default is 0.1; 0.4 removes most of the
    // remaining artifacts without leaks, and above 0.8 the image goes wrong). Off, coarse smooth-shaded meshes show
    // triangle-shaped shadows at their terminators, as in the reference.
    bool terminatorOffset = true;
    // The primary hit reads its textures at a ray cone's LOD (plan: Texture level of detail), against aliasing. Off, at
    // mip 0, as the reference reads them (the alpha test in the primary rays and the surface's shading alike): the
    // filtering is a bias against the reference (decision 0057). Beside terminatorOffset, in its padding.
    bool primaryTextureFiltering = true;
    // Primary surface replacement (M8 step 9; plan: Primary surface replacement): a primary ray that meets a mirror (a
    // smooth metal: a delta lobe, decision 0096) continues to what it reflects, up to kReplacementMirrors mirrors, and
    // that surface takes the primary hit's place, its light scaled by the mirrors' reflectance: exact for a delta. On
    // by default (decision 0096).
    bool primarySurfaceReplacement = true;
    // Past near-mirrors (replaceMaxAlpha above kReplacementMaxAlpha; the metal plan's stage 2, decision 0130): the lobe
    // filter (passes.LobeFilter) blurs each replaced pixel by its near-mirrors' GGX lobe, the haze the replacement
    // drops, and the glow adds the light-only emitters the ray passed after a near-mirror, the light their light
    // sampling owned before (invariant 1's amendment). Each a switch: off, the replaced image is a perfect mirror's.
    bool lobeFilter = true;
    bool replacementGlow = true;
    bool specularAntialiasing = true; // past near-mirrors (decision 0130): the glow's and textures' footprint
    // The replaced pixels' motion through curved mirrors from the mirror's virtual image (the metal plan's stage 4);
    // off, as if each mirror were flat. Deltas and near-mirrors alike.
    bool curvedMirrorMotion = true;
    // Geometric specular antialiasing past near-mirrors: at each one the lobe's spread gains this many times the
    // reflected direction's range across the pixel (twice the mirror's curvature times the pixel's width there), so
    // the lobe filter averages a crease's reflection over about the pixel's footprint, which the reference's samples
    // average and one jittered ray a frame doesn't. On moving frames only: still, the resolve's accumulation of the
    // jittered rays is that average. A bias (a blur where the normal turns within a pixel, in motion); 0: off. 1 by
    // default (decision 0233).
    float lobePixelFootprint = 1.0F;
    // The glow's rays along a side of its grid over the pixel's reflected footprint: 2, and up to this many where
    // curved mirrors spread the footprint wider than a flat one's, so metal seen in metal flickers less. Unbiased;
    // 2: four rays everywhere (decision 0249).
    uint32_t glowMaxSide = 6;
    float terminatorCutoff = 0.3F;
    // The raw GGX α below which a metal counts as a mirror for the replacement: kReplacementMaxAlpha, a delta, is
    // exact. Above it (the metal plan, the design notes) a near-mirror is replaced through its
    // shading normal's mirror direction and its lobe's blur is put back by the lobe filter. The default since decision
    // 0136 replaces near-mirrors up to α 0.05; kReplacementMaxAlpha goes back to deltas alone.
    float replaceMaxAlpha = kNearMirrorReplacementMaxAlpha;
    // The lobe filter's elongation along the plane of incidence (1 / cos θ) is capped at this: three taps a level hold
    // about three before the lobe turns lumpy.
    float lobeFilterMaxStretch = 3.0F;
    // With the jitter, the primary hit's texture LOD is biased by this many mip levels (negative: sharper; decision
    // 0090): the resolve averages the jittered samples over the pixel, so a whole pixel's footprint filters twice and
    // loses the reference's texture detail (the reference reads mip 0 and averages over the pixel). Without the jitter
    // it doesn't apply. -1 since the look at lit Sponza's chiselled pillar with normal detail (2026-10-24; decision
    // 0091).
    float primaryTextureLodBias = -1.0F;
    // The indirect path (plan: pass 8; the design notes): from 7a's bounce hit, next event
    // estimation with MIS at each vertex, BSDF sampling and Russian roulette, up to this many scattering vertices, the
    // bounce hit the first (the plan's 2; the reference's depth is kMaxIndirectBounces). 0: no indirect light.
    uint32_t indirectBounces = 2;
    // Which of the indirect path's terms count (VCPT_INDIRECT_TERM_*), for measurements that split its light by where
    // it entered the path; the paths themselves don't change.
    uint32_t indirectTerms = VCPT_INDIRECT_TERM_ALL;
    // Full resolution by default (decision 0058): every pixel gets a fresh indirect sample each frame. Half resolution
    // stays a budget knob the denoiser handles too (10a's joint bilateral fill).
    IndirectResolution indirectResolution = IndirectResolution::Full;
    // The radiance cache (plan: pass 9; decisions 0047, 0052, 0053 and 0054): trained by 8a and resolved by 8b each
    // frame the indirect path runs (or a cache view is shown), and the indirect path ends in it. Off, or with
    // `cacheTermination` off, the indirect path is the unbiased one (with the bounce limit at 63).
    bool radianceCache = true;
    bool cacheTermination = true;   // the indirect path ends in the cache (decision 0054)
    bool cacheClamp = false;        // the per-sample clamp at 1024 times display white (decisions 0052, 0054, 0072)
    bool cacheTrainingBoost = true; // a second training path per tile where the reprojection found no history
    // A training path leaves its primary hit toward a cosine-distributed direction, not the camera's (decision 0161):
    // a cell keyed by position and normal stands for the directions path vertices read it from. Toward the camera,
    // grazing views that mirror bright light filled the cells the camera sees, and self-training compounded it (the
    // Backrooms' dark room behind the slit: walls 1.61 times the reference, 1.02 with this).
    bool cacheTrainingRandomView = true;
    // A cell spans this many pixels' footprint at its distance (decision 0054; shared/CacheConstants.h).
    float cachePixelsPerCell = VCPT_CACHE_PIXELS_PER_CELL;
    // One training path per tile of this many pixels on a side (decision 0053), kMinCacheTrainingTile to
    // kMaxCacheTrainingTile.
    uint32_t cacheTrainingTile = VCPT_CACHE_TRAINING_TILE;
    // The glossy rule (decision 0054; shared/CacheConstants.h): the indirect path ends early only at vertices at least
    // this rough (GGX α) or of a small specular share; 0 lets it end at any vertex but a near-mirror. With
    // `cacheGlossyVerticesFree`, glossier vertices don't count against the bounce limit (up to
    // VCPT_CACHE_GLOSSY_VERTICES vertices in all).
    float cacheTerminationAlpha = static_cast<float>(VCPT_CACHE_TERMINATION_ALPHA);
    // Decision 0126: at path vertices glossier than this (GGX α), the BSDF ray's segment also finds light-only
    // emitters, MIS-weighted against the vertex's light sample, which alone left a light-only emitter's highlight on a
    // glossy vertex to single samples of the GGX peak (fireflies to 10 000 units in the Backrooms' metal room). The
    // same integral either way; 0 turns it off (light sampling alone at weight 1: decision 0100). Off by default:
    // no difference showed in the app (the thin cache cells own most of the fireflies), and it cost 0.14 to 0.17 ms of
    // `indirect continue`. 0.1 covers the near-mirrors; at 0.3 the Backrooms' fixture metal (α 0.16, centimeters from
    // its emitter) joins, and the moving-camera blob test read twice the hot pixels, cause open.
    float lightOnlyMisAlpha = 0.0F;
    // ReSTIR DI's BSDF candidates at primary hits of GGX α below this find light-only emitters too (a segment traced
    // against them alone, up to the candidate's hit), and the light candidates on them take MIS against the BSDF's
    // density (the design notes). The same integral either way; 0 leaves them to light
    // candidates alone at weight 1 (decision 0100), which at a glossy hit leaves a light-only emitter's highlight to
    // the rare light candidate in the GGX peak. 0.2 by default (decision 0232).
    float lightOnlyCandidateAlpha = 0.2F;
    // Self-training (decision 0104): this share of training paths ends in the cache, at a vertex drawn from 1 to
    // cacheSelfTrainingDepth; 0 traces every path in full (decision 0053), so its bias can be measured.
    float cacheSelfTraining = 1.0F;
    uint32_t cacheSelfTrainingDepth = 2;
    // Reads lean on a coarser cell where a cell's mean is noisy (decision 0105); off reads each cell alone.
    bool cacheCoarse = true;
    // The coarse cell's training samples thinned at random to the frame cap where its last frame passed it (decision
    // 0230); off, past the cap the order the atomics land in decides which samples it keeps.
    bool cacheCoarseThinning = true;
    bool cacheGlossyVerticesFree = true;
    // Decision 0115: no path ends in the cache, by its footprint, at a vertex the camera sees through near-mirror
    // bounces, where single cells showed as blotches in the reflection. Off from 2026-11-09 (its extra bounce added
    // grain the denoiser left on near-mirrors); on by default again since decision 0128 (2026-11-17), with the
    // near-mirror history kept in motion and the troffers' fireflies gone (decision 0127): +0.35 ms on the Backrooms
    // route, about +3 ms where the metal fills a 1440p view.
    bool cacheSharpReflections = true;
    // Cache reads at a point jittered up to a cell in the tangent plane, a tent filter over frames
    // (passes.RestirCommon's cacheReadPosition): no cell shows as a flashing square in a glossy reflection. Off reads
    // each point's own cell.
    bool cacheJitter = true;
    // The jitter in the geometric normal's plane instead of the shading frame's (decision 0121): the indirect
    // path's first pass then reads no normal map at the bounce hits it ends at (1.8 ms in the Backrooms at
    // 1440p, 0.6 at Sponza), and the Backrooms' image reads 0.5% darker. On by default (no difference seen in the app).
    bool cacheJitterGeometric = true;
    // Cache training's Russian roulette (decision 0204): on the throughput since the last written vertex, so no cell
    // takes a survivor's boost for the path's darkness before it; Path is pbrt-v4's whole-path rule. Here for
    // the packing.
    TrainingRoulette trainingRoulette = TrainingRoulette::Vertex;
    // Entries trained within a light change's influence (decision 0040's records) keep at most this many times the
    // frame's samples of history (M7 step 7): after a light group's change, and near emitters that moved.
    uint32_t cacheLightChangeHistory = 0;
    uint32_t cacheMovingLightHistory = 1;
    // Near geometry that moved (decision 0097's occluder records): a door's swing changes the light of the room it
    // opens onto, which no light change records.
    uint32_t cacheOccluderHistory = 1;
    // Off: the caps above don't apply, and 8c reads entries whose last sample predates a group change (decision 0055).
    bool cacheLightChangeCut = true;
    // The denoiser (plan: pass 10; the design notes; M8 step 4 on), in the lit view: 10a sums
    // each lobe's direct and indirect light, demodulated; 10b accumulates them over time and, for now, writes the lit
    // view remodulated. Off, the lit view is ReSTIR's and the indirect path's light as is.
    bool denoise = true;
    bool temporalAccumulation = true; // off: each frame's input alone (a test of 10a)
    // The firefly clamp (a bias, measured): each signal's exposed luminance at most fireflyLimit before accumulation.
    bool fireflyClamp = true;
    // Whether the adaptive clamp also cuts near-mirror specular (decision 0085). Under sub-pixel jitter a near-mirror's
    // reflection of a light lands in a few of a pixel's frames at full brightness: rare, bright, and real, which a
    // limit relative to the (already cut) history keeps cutting. Off, lit Sponza's near-mirror plant highlights read
    // 0.998 of converged instead of 0.980, and nothing else measured moved. On by default since 2026-11-10
    // (Dilithium's choice, decision 0122's amendment): the Backrooms' glossy metal shows fireflies without it.
    bool fireflyClampNearMirrors = true;
    // At half-resolution indirect light, the adaptive clamp's ring of neighbors at 4 pixels instead of 2
    // (the design notes, "The clamp's ring"). The fill spreads each traced sample over the 3 x 3
    // pixels around it, so at 2 every pixel beside a firefly has a neighbor holding the same firefly, and the clamp cut
    // only the traced pixel and let its 8 neighbors through: a patch the history then held, a blob. At 4 the ring
    // holds other samples only, as at full resolution.
    bool fireflyClampBlockRing = true;
    // Through curved mirrors (primary surface replacement), the adaptive clamp compares with its ring's brightest
    // neighbor instead of their mean (the design notes): there the reflection is minified, the
    // ring at 2 pixels shows other, darker surfaces, and where the shared reprojection fails (a quarter of Suzanne's
    // highlight pixels every frame, still or not) the ring was the clamp's only reference: it cut real highlights, a
    // little differently each frame. A lone firefly still meets a dim ring.
    bool fireflyClampCurvedMax = true;
    // On still frames, a pixel seen through curved mirrors whose shared reprojection failed keeps its own denoiser
    // history in place, as the final resolve's still history keeps every pixel's (decision 0132): through Suzanne's
    // creases the jittered ray finds another reflected surface every frame, so a quarter of her highlight pixels
    // restart their history every frame even with the camera still. Off: it steadied them (still flicker's p99 4.2 to
    // 3.9 levels) but darkened her settled highlights (0.820 to 0.796 of the reference), the jitter's surfaces mixed
    // and remodulated with one albedo (the design notes).
    bool denoiseCurvedStillHistory = false;
    // Above 0, the adaptive firefly clamp keeps the light it cuts (the design notes, stage
    // 2): each pixel carries what its clamps cut as a debt that follows its denoiser history and is repaid into the
    // input at 1 / this a frame, so the clamped mean converges to the unclamped one while a spike's light arrives
    // spread over the following frames. Lost where the history restarts. 0 (the default until a look at 1:1 in the
    // app): the cut light is dropped. The adaptive clamp cost the Backrooms' metal room view about 5% of its light
    // settled; at 16 and 64 frames it recovers 2.8 and 2.1 of those points for 13% and 6% more specks.
    float fireflyClampRepayFrames = 0.0F;
    // The spatial filter's specular lobe weight (decision 0122; a bias, 0: off): below kRoughSpecularAlpha each
    // specular tap counts by how far its reflection lies inside the center's GGX lobe narrowed to this fraction of
    // its α, where the roughness ramp alone gave glossy metal almost no blur and near-mirrors none.
    float denoiseSpecularLobe = 0.2F; // 0.2 with sharp reflections (decision 0128)
    float fireflyLimit = 64.0F;
    // The glass's leftover paths (glassReflections) are added undenoised, so each one's light past what its delta
    // bounce finds directly is clamped to this exposed luminance (a bias, measured; 0: off): caustics through the glass
    // were single bright pixels on it. The lights it mirrors stay exact.
    float glassReflectionLimit = 1.0F;
    // Manifold samples (causticMnee) run only at receivers within (1 + this) radii of some glass instance's bounding
    // sphere; elsewhere the paths take that light whole (decision 0182). Light-only emitters' light through glass is
    // left out past it. 0: everywhere.
    float causticReach = 2.0F;
    // The adaptive firefly clamp (decision 0082; 0: the fixed clamp at fireflyLimit): with the firefly clamp on, each
    // signal's luminance at most this many times the larger of the pixel's reprojected slow history's and its
    // neighbors' mean this frame. A fixed exposed limit low enough to calm sparse light (1 looked right under lit
    // Sponza's roof) cuts ordinary light elsewhere; relative to the pixel's surroundings only the outliers go.
    // Decision 0083: 16, neutral in lit views and at least the fixed clamp's equal elsewhere (decision 0082).
    float adaptiveFireflyScale = 16.0F;
    // History length caps, in frames (the plan: diffuse 32, specular by roughness from about 4 near a mirror to 32).
    uint32_t diffuseHistory = 32;
    uint32_t specularHistoryMin = 4;
    uint32_t specularHistoryMax = 32;
    uint32_t fastHistory = 4; // the fast history (the plan: about 4 frames), for anti-lag (step 6)
    // Shorter history while the camera moves: on frames that aren't still, both signals' caps fall toward
    // denoiseMotionHistory frames as a pixel's parallax (the camera's translation, in pixels a frame) reaches
    // denoiseMotionParallax (0: off). A turn in place keeps the full caps.
    uint32_t denoiseMotionHistory = 8; // 0.4 s at 20 frames a second (decision 0167; 4 in decision 0089)
    float denoiseMotionParallax = 8.0F;
    // History caps within decision 0040's light change records of this frame: after a group's change, and near
    // emitters that moved.
    uint32_t denoiseLightChangeHistory = 0;
    uint32_t denoiseMovingLightHistory = 1;
    uint32_t denoiseOccluderHistory = 1; // near geometry that moved (decision 0097)
    // An occluder record's reach (decision 0097): each moving instance's swept box's half diagonal times this, within
    // which the denoiser and the radiance cache cap their history at the occluder limits above (0: off).
    float occluderInfluence = 4.0F;
    // The spatial filter (10e; M8 step 5): à-trous iterations over both signals after 10b (0: off), edge-stopped by the
    // shared plane test, normals, luminance against the variance, and roughness for specular. A bias (it blurs within a
    // surface), measured by the denoiser's bias test. Feedback (SVGF's: step 1's output becomes the color history) is
    // off by default (decision 0058).
    uint32_t spatialFilterIterations = 3;
    // Which signals the spatial filter blurs, for measurements that split its effect by lobe: bit 0 diffuse, bit 1
    // specular (the design notes, step 1).
    uint32_t spatialFilterSignals = 3;
    // Normal detail's ratio clamp (denoiseNormalDetail, below): a neighbor's light counts at most this many times over
    // at the pixel's normal.
    float denoiseNormalDetailLimit = 4.0F;
    bool spatialFilterFeedback = false;
    // The luminance stop's width from the larger of the center's and the tap's standard deviations (M8 step 6e): with
    // the center's alone, a pixel holding a rare bright sample (a large variance) averages its dark neighbors in while
    // they (small variances) reject it, so the light it carried is lost: the roof's recess read a quarter dark.
    bool spatialFilterSymmetricStop = true; // decision 0081
    // The luminance stop's variance at least the square of the pixel's accumulated light's distance from this frame's
    // input mean around it (decision 0156). The stop's variance is this frame's alone (decision 0153), so a bright
    // sample a short history took in earlier frames, against a calm neighborhood now, set a narrow stop that refused
    // every neighbor: in motion, lone bright pixels across the Backrooms' carpet. Off, the variance is the frame's.
    bool spatialFilterHistoryDeviation = true;
    // The spatial filter's lobe weight widens as a pixel's specular history shortens (decision 0164): from
    // denoiseSpecularLobe's share of the lobe toward 75% of it at no history, by 1 / (1 + frames), as NRD's REBLUR
    // widens its lobe angle by accumulation speed. In motion a glossy floor's specular history is a few frames, and the
    // narrow fraction left its contact reflections' rare bright samples alone; a still view keeps the fraction.
    bool denoiseSpecularLobeHistory = true;
    // Each specular history read keeps its frames up to specularHistoryMax times its confidence, and the history
    // follows the read holding more of them (decision 0165, NRD REBLUR's structure): the virtual read's confidence from
    // its taps (decision 0092), the surface read's from how far the view turned against the lobe. Off, the history
    // shortens by the virtual read's trust every frame (decision 0116), which held a glossy floor's history at a few
    // frames in motion, and the roughness cap applies.
    bool specularConfidenceCaps = true;
    // With specularConfidenceCaps: a virtual tap that fails only the normal test still counts, and the share of the
    // history it brought is clipped to this frame's neighborhood box (decision 0166). A normal map's bumps fail the
    // test though the light they reflect barely differs on a calm floor; the box still cuts a stale bright reflection.
    bool specularHistoryClip = true;
    // History confidence (with its parameters at the end; the design notes): off while measured.
    bool historyConfidence = false;
    // Normal-map detail through the denoiser (decision 0091): the diffuse signal carries its irradiance vector, and the
    // spatial filter and the history fix evaluate each neighbor's light at the pixel's own shading normal, so a normal
    // map's pixel-scale shading survives the blur. On since the look at lit Sponza's chiselled pillar (2026-10-24).
    bool denoiseNormalDetail = true;
    // The slow diffuse history's irradiance vector (normal detail's) in half precision, RGBA16F, instead of fp32
    // (decision 0149): temporal accumulation −0.22 ms, images at their run-to-run floor.
    bool denoiseHalfDirectionHistory = true;
    // With primaryNormalMapFiltering (below), the normal map's mips keep their bumps' spread (the design notes, step 1): the cooker's normal spread texture convolves the primary hit's BSDF with each
    // texel's normals (the diffuse lobe's cosine convolved with them, the specular lobe widened by their slope
    // variance), so a distant bumpy surface shades as its bumps do instead of smoother and brighter. Off by default
    // until it passes its gates (decision 0155): it removes the Backrooms route's 1.7% brightness in motion, but
    // overcorrects the carpet near the camera by 1 to 2 points, adds 6% noise to still frames and costs 0.4 ms.
    bool normalMapSpread = false;
    // With primaryNormalMapFiltering and without normalMapSpread, the normal map at mip 0 where the view grazes the
    // surface (decision 0244): there the bumps that tilt past the eye shade dark, which no filtered normal shows, and
    // the Backrooms' far carpet read 9 levels bright. Everywhere else the filtered map keeps the frame quiet.
    bool normalMapGrazingMip0 = true;
    // Still-scene accumulation (decision 0080): while the camera and the scene stay unchanged (SceneFrame::still), the
    // denoiser's histories grow past their caps, so a still view keeps converging instead of plateauing at the caps'
    // noise; the first change returns every pixel to its cap. What it can't see is change the scene doesn't record (an
    // object a game moves without a scene call).
    bool stillAccumulation = true;
    // Still frames in a row (SceneFrame::stillFrames) before the denoiser's still-scene accumulation starts, as
    // resolveStillDelay is the resolve's: until then the histories keep their caps, so the frames a view takes to warm
    // up (the radiance cache's cold cells above all) leave the history instead of holding a share of it for hundreds
    // of frames.
    uint32_t stillAccumulationDelay = 96; // decision 0104
    // The primary rays' Halton (2, 3) jitter over 16 phases (plan: pass 1; M8 step 8), else the pixel centers. On by
    // default since step 8c, with the final resolve: without one, remodulation shows each frame's jittered texture and
    // edges.
    bool jitter = true;
    // The primary hit's normal map at its texture LOD (primaryTextureFiltering). Off, the normal map at mip 0 while the
    // other textures stay filtered: a normal map's mips average its bumps into a flatter normal, so a bumpy surface
    // shades smoother and brighter the farther it is, where the reference reads mip 0 and averages the shading over the
    // pixel, as the jitter and the resolve do here. Off is much noisier, so on by default.
    bool primaryNormalMapFiltering = true;
    // primaryTextureLodBias scaled in by the frames since the camera last moved, from 0 when it moves to the full bias
    // after kLodBiasStillFrames (decision 0141): the bias stands for the pixel average the resolve builds from a
    // converged jittered history (decision 0090), which a moving camera doesn't have. Off, the full bias in motion
    // too: textures then shimmer in a band a few feet out, where it holds them at mip 0 above one texel a pixel.
    bool motionAdaptiveLodBias = true;
    // A path vertex's metallic-roughness texture at the LOD of a tenth of the path's footprint (decision 0142: the ray
    // cones of plan: Texture level of detail, underestimated as inside a path tracer). Off, mip 0 as the reference
    // reads it. Base color, normal map and emission stay at mip 0 either way.
    bool pathTextureCones = true;
    // The final resolve (plan: pass 12; passes.FinalResolve; M8 step 8b), lit view only: temporal antialiasing of the
    // remodulated radiance, on by default since step 8c. Off, post reads the remodulated radiance. Its parts, each a
    // switch: variance clipping in YCoCg, `resolveClipGamma` standard deviations wide; blend weights under 1 / (1 +
    // luminance x exposure) (Karis); the motion of the 3 x 3 neighborhood's nearest surface; Catmull-Rom history reads
    // (else bilinear). The current frame's share falls from 1 / (n + 1) to 1 / `resolveHistoryCap`.
    bool resolve = true;
    bool resolveClip = true;
    bool resolveKarisWeights = true;
    bool resolveClosestDepth = true;
    bool resolveCatmullRom = true;
    // Whether any pixel of the 3 x 3 neighborhood with a valid shared reprojection keeps the resolve's history (else
    // only the chosen pixel's): under the jitter, silhouette pixels flip between surfaces and fail it every few frames.
    bool resolveNeighborhoodValidity = true;
    // Whether a 3 x 3 neighborhood holding a geometric edge (another instance or geometry, a miss, or a depth step)
    // keeps the history's share in motion instead of taking resolveMotionShare (edges stayed a little aliased in
    // motion): at an edge the history is the antialiasing; inside a surface the motion share keeps texture sharp.
    bool resolveEdgeHistory = true;
    // Still-scene accumulation for the resolve (edges shimmered without it): on still frames (SceneFrame::still) the
    // resolve's cap is VCPT_STILL_HISTORY and clipping and the Karis weights are skipped, so its history converges to
    // the mean of the jitter's 16 phases. At the moving cap of 16 the blend is an exponential average, which keeps
    // about a sixth of a 16-frame cycle's swing: a high-contrast edge pulses with the jitter. Clipping to the jittered
    // 3 x 3 neighborhood cuts back a sliver the jitter missed this frame (a face seen nearly edge-on), every few
    // frames. And under the growing cap the Karis weights make the history converge to their weighted mean, darker than
    // the box filter (decision 0094: light_groups' still view -12%). Every still frame also keeps every pixel's history
    // where it is, valid or not by the shared reprojection: nothing moved, and through a curved near-mirror's crease
    // the jitter alone sends each frame's ray to another reflected surface (2026-11-19).
    bool resolveStillAccumulation = true;
    // Frames since the scene last changed or the history last restarted (SceneFrame::unchangedSceneFrames) before the
    // resolve's growing cap and its skipping of clipping may start, on still frames (decision 0094; the Karis weights
    // stop on the first still frame): a change under a still camera (a light switched) is one frame that isn't still,
    // and from the next the growing cap would give the frames its input takes to converge to the new state the same
    // weight as every later one (light_groups' light switched on: settled in 59 frames, against 16 without it). A
    // camera that stops changes nothing its input converges to, so they start at once (decision 0132): counted from the
    // camera's stop, the delay kept clipping on a still view for 1.6 s, and with it the flicker on Suzanne's creases.
    uint32_t resolveStillDelay = 96; // decisions 0094, 0104, 0132
    // Frames since the scene last changed or the history last restarted before still frames skip clipping (decision
    // 0162), apart from the growing cap's resolveStillDelay: the cap has to wait for the input to converge, or its
    // first frames keep their weight for good; the clip only has to let the history follow a sudden change, which the
    // moving cap's average then tracks. Clipped through the whole delay, a still view's normal-map detail lost a
    // quarter of its contrast for 1.6 s after every scene change, and flickered on curved mirrors' creases.
    uint32_t resolveStillClipDelay = 16;
    // Replaced pixels (primary surface replacement) in the resolve (decision 0132): one with no valid pixel in its 3 x
    // 3 neighborhood takes the history of the nearest valid pixel within 3 pixels (VCPT_RESOLVE_REPLACED_SEARCH), and
    // each clips to its 5 x 5 neighborhood's box (VCPT_RESOLVE_REPLACED_BOX). Through a curved mirror's crease the
    // jittered ray reflects to another surface every frame, so the crease's band failed the shared reprojection and
    // restarted its history every frame in motion, and the 3 x 3's nine points of a minified reflection clipped its
    // highlights in and out. Both only through curved mirrors (decision 0137): through flat ones the shared
    // reprojection is exact, so a neighborhood without a valid pixel is a reveal, and both kept the revealing object's
    // color.
    bool resolveReplacedSearch = true;
    bool resolveReplacedBox = true;
    // Replaced pixels trust their history less as the curved mirrors' correction to their motion grows
    // (VCPT_RESOLVE_CURVED_CORRECTION, decision 0133): a larger current share, and past a quarter pixel without the
    // search, the 5 x 5 box or the Karis weights. The paraxial image is approximate, so where it moves the motion most
    // a translating camera's history slid along the reflections: halos around Suzanne's highlights and thin, smeared
    // reflected lines. Zero in a pure rotation, so the search's and the box's gains there stay.
    bool resolveCurvedCorrection = true;
    // Pixels in the reactive mask, whose camera ray met a surface of stochastic opacity (sheer curtains: one layer or
    // the other from frame to frame), blend without the Karis weights (VCPT_RESOLVE_REACTIVE, M10 step 4, decision
    // 0191): they pulled the layers' mean toward the darker one, 3.8 display levels on a sheer curtain in motion.
    bool resolveReactive = true;
    // And take their history along their own motion, not the 3 x 3's nearest surface's
    // (VCPT_RESOLVE_REACTIVE_OWN_MOTION, M10 step 4, stage 2): behind a curtain the nearest surface is the curtain.
    bool resolveReactiveOwnMotion = false;
    // The lobe filter (lobeFilter, above) stops at a flat-shaded mirror's edges (VCPT_LOBE_FACETS, decision 0134): its
    // blur crossed a cube's edges from one face's reflection into the next, softening its corners. Here beside the
    // other bools for the struct's packing.
    bool lobeFilterFacets = true;
    // Materials with their own mirror cutoff (GpuMaterial::mirrorMaxAlpha, decision 0157) are replaced up to it,
    // whatever their metallic; off, every material takes replaceMaxAlpha and the metallic test. Here for the packing.
    bool materialMirrors = true;
    // A mirror's metallic test from 0.99, an 8-bit map's stored 1.0 (VCPT_REPLACE_STORED_METAL, decision 0235); off,
    // from 0.999, where JPEG's 254s fell back to the unreplaced path in texel-sized patches. Here for the packing.
    bool storedMetalMirrors = true;
    // Materials only partly a mirror (VCPT_MATERIAL_PARTLY_MIRROR, decision 0235) replaced past near-mirrors too, texel
    // by texel (VCPT_REPLACE_PARTLY_MIRRORS); off, past delta mirrors only. Here for the packing.
    bool partlyMirrorReplacement = false;
    // Mirrors bend the ray cones and the virtual image by the geometry's per-vertex curvature tensors, blended at the
    // hit (decision 0158); off, by each triangle's own fit, which stepped at every edge of a subdivided mesh and broke
    // the lobe filter's blur on Suzanne into triangle-shaped shards. Here for the packing.
    bool vertexCurvature = true;
    // The lobe filter holds each lobe to what a fold in a curved mirror's image allows (VCPT_LOBE_FOLD_BOUND, decision
    // 0158): where a mirror focuses the pixel's cone the first-order lobe spikes, and its blur drew highlights into
    // thin bright contours along the focus lines. Here for the packing.
    bool lobeFilterFoldBound = true;
    // Primary surface replacement refracts through smooth solid glass the camera sees first (VCPT_REPLACE_GLASS; M10
    // step 2, stage 3 part 3), to the first surface past it; off, the glass is the hit and its light the indirect
    // path's at one sample a pixel (part 2). Here for the packing.
    bool glassReplacement = true;
    // With glassReplacement: a glass object seen through mirrors is replaced through too, its leftover light through
    // the mirrors' throughput (VCPT_REPLACE_GLASS_IN_MIRRORS, decision 0203); off, it is the hit, as decision 0173 had.
    bool glassInMirrors = true;
    // With glassReplacement, in the lit view with the indirect path: the light the refracted chain leaves out, the
    // front face's reflection, from one more path a glass-replaced pixel, added after the denoiser
    // (passes.Indirect's glassReflections). Off, that light is lost (about 4% head-on, more at grazing angles).
    bool glassReflections = true;
    // With glassReflections: the reflections inside the glass the chain leaves (at the face it leaves by, the
    // reflection back inside, about 4% of the light head-on through a sphere), followed out of the glass to the
    // radiance cache (passes.Indirect's glassInnerBranch; decision 0173); off, that light is lost. Here for the
    // packing.
    bool glassInnerReflections = true;
    // With glassReflections: the leftover light through its own history (the design notes, stage 1;
    // passes.Indirect's glassLayerHistory), read where the camera's first reflection's virtual image was last frame,
    // at most glassLayerHistoryFrames long; off, it is added to the lit view undenoised. Here for the packing.
    bool glassLayerHistory = true;
    // With glassLayerHistory: curved glass faces' leftover light through that history too, read where the front
    // reflection's paraxial virtual image was (passes.Indirect's curvedReflectionDepth, decision 0224); off, a curved
    // face's layer reaches the screen through the layer filter's curved steps alone (decision 0216). Here for the
    // packing.
    bool glassLayerCurvedHistory = true;
    // With glassLayerHistory: that history and the layer's filter blend only pixels whose light crossed the same flat
    // faces (passes.Indirect's facetKey, decision 0241), or whose smooth clear coat mirrors the same object (decision
    // 0255); off, they blend a gem's facets into each other, and mirrored objects leave trails. Here for the packing.
    bool glassLayerFacetKeys = true;
    // With glassLayerHistory, in the lit view with the indirect path: a smooth clear coat the camera sees directly has
    // its reflection traced at every pixel in the glass's layer (passes.Indirect's coatReflections, decision 0238),
    // what it finds lit at the point with glassGatherCandidates (decision 0252); off, it is one of the indirect path's
    // samples, 4% of them head on. Here for the packing.
    bool coatReflections = true;
    // With glassReflections: the front face's reflection as a path, its light past its delta bounce clamped at
    // glassReflectionLimit; off (the default, decision 0173), with the radiance cache it is followed as the reflections
    // inside are: one ray, its surface's emission and cache light, or the glass it meets followed through. The path
    // cost 7.6 ms at 1440p with a glass sphere filling much of the screen, and glass seen in the glass's reflection was
    // noisy. Here for the packing.
    bool glassFrontPath = false;
    // A ray of the glass's leftover light (its tree into the cache) that lands on a receive-only surface takes that
    // surface's light from one light sample instead of the cache, which holds none of it (decision 0220): the camera
    // sees the surface there through smooth glass, as the light path table has it.
    bool glassTreeReceiveOnly = true;
    // Per-scene variants (decision 0198): passes whose code for a material feature costs scenes without it take a
    // variant built without that code (link-time constants) where no loaded material has the feature; off, every scene
    // runs the full pipelines, for timing the difference. Here for the packing.
    bool sceneVariants = true;
    // Dispersion in the real-time view (decision 0200): where some glass disperses, the camera's chain through glass is
    // traced again at one wavelength in each of three bands, and each pixel through it takes the lit view where each
    // band lands (passes.Dispersion), the bands' wavelengths moving across them from frame to frame. Off, glass
    // refracts at its d line's IOR alone. Here for the packing.
    bool dispersionBands = true;
    // A path or manifold sample that leaves dispersive glass along the direction it entered by (a slab or window's
    // parallel faces) drops its wavelength and weight, which there are only color noise; off, every path keeps its
    // wavelength (decision 0202). Here for the packing.
    bool dispersionSlabs = true;
    // Each pixel's bands offset from the frame's wavelength jitter by its own (VCPT_REPLACE_DISPERSION_PIXEL_JITTER,
    // decision 0208); off, every pixel takes the frame's, and in motion the fire slides and skips. Here for the
    // packing.
    bool dispersionPixelJitter = true;
    // Next event estimation through flat mirrors at the camera's surface (passes.MirrorLight, the design notes): the light a flat mirror reflects from an emitter, shared by MIS with the indirect path's bounce
    // into the mirror; off, the path alone finds it, as rare bright samples the firefly clamp cuts. Here for the
    // packing.
    bool mirrorNee = true;
    // Where ReSTIR DI's temporal and spatial reuse (7b, 7c) are declared among the indirect chain's passes: the same
    // work and image in any order; only what precise sync lets overlap changes (the design notes, A7).
    DiReuseOrder diReuseOrder = DiReuseOrder::AfterIndirect;
    // Cache training's paths take wavelengths at dispersive glass, as the real-time paths do; off (the default), they
    // refract at n_d, and the cells hold uncolored light (decision 0205).
    bool cacheTrainingDispersion = false;
    // The indirect paths and manifold caustic samples take wavelengths at dispersive glass (decision 0201); off, they
    // refract at n_d and carry uncolored light, as cache training's do (diagnosis of colored flashes off glass).
    bool pathDispersion = true;
    // With pathDispersion, also from camera surfaces that aren't diffuse-dominant (metal, glossy views); off (the
    // default), their paths refract at n_d, which removed single colored pixels flashing on metal (decision 0212).
    bool glossyPathDispersion = false;
    // With pathDispersion, a path's wavelength colors all the light it carries; off (the default), only the emission
    // it finds through its glass chain (the focused caustic): at the first rough vertex past the glass its weight is
    // divided out, and that vertex's light sample, cache read and later bounces carry the light uncolored, the
    // refracted room whose colors cancel over wavelengths (decision 0214).
    bool broadPathDispersion = false;
    // The glass's reflections inside dispersive glass (the leftover light's inner branch) at one wavelength a pixel,
    // dithered over the screen and the frames, which the glass layer's history and filter average; off, they refract
    // at n_d and stay white where the reference shows rainbows (decision 0225). Off by default until its colored
    // specks on barely dispersive glass's small reflections are gone (+27% on the glass walk). Here for the packing.
    bool leftoverDispersion = false;
    // With curvedMirrorMotion, the shared reprojection refines a replaced pixel's motion through curved mirrors by
    // searching last frame's hit records around the paraxial guess for the pixel that saw the same reflected point
    // (the design notes); where it finds one, the final resolve keeps that pixel's history as
    // a flat mirror's. Off (the default until it wins): the paraxial motion and decision 0133's doubt alone. Its
    // first measurement (the design note) raised settled highlights but deepened the dip right after motion.
    bool curvedMirrorSearch = false;
    // Caustics by manifold next event estimation at the camera's rough hit (Hanika, Droske and Fascione 2015; M10 step
    // 2, caustics option (a)): one light sample a pixel whose straight segment crosses smooth glass is walked onto the
    // refracted path that obeys Snell's law at every face, and its light joins ReSTIR DI's (passes.RestirShade's
    // caustic variant, run only where some material is glass). It shares that light by MIS with the emission the
    // indirect path's first bounce ray finds through smooth refractions alone (invariant 1): near a caustic's focus the
    // manifold's geometry term spikes, and the BSDF rays find the light well. Off, those caustics are the paths' alone
    // (the performance preset, decision 0144). Here for the packing.
    bool causticMnee = true;
    // With causticMnee: light-only emitters too (decision 0100), which no ray finds, so no other strategy lights
    // anything through glass with them; the reference samples them the same way (decision 0175,
    // ReferenceSettings::causticLightOnly). Off, glass shadows them completely. Here for the packing.
    bool causticLightOnly = true;
    // Caustics carried by the radiance cache (M10 step 2, caustics option (b); decision 0176), where causticMnee is
    // off: training paths take causticMnee's estimate at their start vertices into caustic cells beside the cache's
    // cells, and the camera's rough hit reads its cell's, jittered as a path's read; the indirect path's first bounce
    // leaves that light to the cell where it's readable. 4% of the manifold walks, at the cell's resolution (the
    // performance preset's). Needs the radiance cache. Here for the packing.
    bool causticCache = false;
    // Paths that end in the radiance cache read its caustic cells too (decision 0177), with either caustic option:
    // training fills them wherever the cache runs, and leaves the light its BSDF rays find through smooth glass alone
    // out of an ordinary cell whose caustic cell is readable. Off, the ordinary cells hold that light as BSDF rays
    // find it, rare and bright: in glass's reflections such cells showed as clumps. Here for the packing.
    bool causticCachePaths = true;
    // The history fix's stride shrinks by a replaced pixel's footprint scale (decision 0138): through a convex mirror
    // the same stride reached so far across the minified reflection that the gather copied its highlights into a
    // lattice at the stride, on the metal in motion. Here beside the other bools for the struct's packing.
    bool historyFixMinification = true;
    // The footprint quality (core.Reprojection's footprintQuality; against samples stretched across newly exposed faces
    // at grazing angles): where a surface now covers more pixels than last frame, the squared ratio of last frame's N·V
    // to this frame's (floored at 0.1) shortens every temporal history read there: the denoiser's, ReSTIR DI's and GI's
    // M, and the final resolve's. Source: NRD's REBLUR (sizeQuality).
    bool footprintQuality = true;
    // Specular virtual motion (M8 step 7; the plan's pass 10): specular history read where the reflection's virtual
    // image was last frame, the point behind the surface at the specular hit distance, checked with the shared
    // validity function there and blended with surface motion by roughness (virtual for near-mirrors, surface from
    // the roughness ramp's top); when it fails, surface motion; when that fails, a reset.
    bool specularVirtualMotion = true;
    // Virtual motion on a curved surface by its curvature (decision 0237): the reflection there slides less than in a
    // plane mirror, whose virtual image put its history at the wrong place and smeared highlights on glossy curved
    // metal. Off, every surface counts as a plane mirror.
    bool specularCurvedVirtualMotion = true;
    // Virtual motion's confidence (decision 0092): each virtual tap weighed by last frame's shading normal (within the
    // specular lobe) and roughness there against the pixel's, so a curved or normal-mapped glossy surface, which no
    // plane mirror's virtual image describes, falls back to surface motion (lit Sponza's gold trim).
    bool specularVirtualConfidence = true;
    // The confidence's roughness test between two near-mirrors (decisions 0128 and 0129). A roughness map varies α
    // from texel to texel: decision 0092's stop, relative to α itself, failed nearly every virtual tap on the
    // Backrooms' metal, so its history restarted every frame in motion (grain); with no test, history from sharp and
    // blurry texels mixed and the reflected lights' cloudy halo smeared (a loss of clarity in motion). The ratio of the
    // two α keeps texels of similar sharpness together.
    VirtualRoughness specularVirtualRoughness = VirtualRoughness::Ratio;
    // The final resolve's numbers (its switches are above, beside the other flags).
    float resolveClipGamma = 1.0F;
    // The current frame's share rises toward `resolveMotionShare` as the surface moves toward `resolveMotionPixels`
    // pixels a frame (0: off): a moving history is resampled every frame, which softens texture.
    float resolveMotionPixels = 32.0F;
    float resolveMotionShare = 0.5F;
    uint32_t resolveHistoryCap = 16;
    // The luminance stop's width, in one frame's standard deviations. The stop compares accumulated histories, whose
    // noise is about the root of their length smaller, so SVGF's 4 let the filter blur light across real edges (past
    // the corners of a lit doorway); 1 with a disk of twice the reach takes out more noise and keeps the edge. A
    // history under 4 frames widens it by 4 over its length, up to SVGF's 4 at one frame (decision 0248).
    float spatialFilterLuminanceSigma = 1.0F;
    float spatialFilterNormalPower = 128.0F;
    float spatialFilterRoughnessFraction = 0.15F;
    // The history fix (10c; the design notes, "History fix and anti-lag"; a bias, measured
    // by the ghosting suite's trail error): a pixel with fewer than historyFixFrames frames of history (0: off) takes
    // its neighbors' histories, weighed by the spatial filter's plane and normal stops and by their own history
    // lengths, over a 5 x 5 kernel at a stride of historyFixStride / (n + 1) pixels, written back into its histories
    // so a reveal starts soft. Needs the spatial filter on.
    uint32_t historyFixFrames = 4;
    uint32_t glassLayerHistoryFrames = 16; // glassLayerHistory's longest
    // glassLayerHistory's firefly guard (a bias; 0: off): a frame's layer brighter than this many times its history,
    // plus 0.05 exposed, is scaled down to that before it blends, so a cache cell's rare outlier isn't held and smeared
    // over the history's frames.
    float glassLayerFireflyScale = 8.0F; // 4 took 4.6% of the layer's light (the design notes)
    // The guard's other way, the history brighter than glassLayerFireflyScale times the frame's scaled down to it, only
    // while the history is shorter than this many frames (decision 0219): there an outlier that got in is cut the frame
    // after; in a longer history it weighs 1 / its length, and cutting it there cut a gem's sparse reflections of
    // lights on every dark frame (the diamond 0.820 of the reference with it always on, 0.928 at 4). 0: never; past
    // glassLayerHistoryFrames: always (the guard before decision 0219).
    uint32_t glassLayerFireflyHistoryFrames = 4;
    // That light sample, resampled from this many candidate lights by their unshadowed light, one shadow ray for the
    // chosen (decision 0221): one sample mostly picked another emitter than the fixture's own quad and brought nothing.
    uint32_t glassTreeCandidates = 8;
    // The surface the camera's first glass (a face or a pane) mirrors: its light gathered at the point, by a light
    // sample resampled from this many candidates and one bounce into the radiance cache; 0: read from its cache cell,
    // whose edges showed as patches around the lamps mirrored in a pane (decision 0251). What a smooth clear coat
    // mirrors takes half as many, or twice on a light fixture's model; 0: that reflection goes on as a path (0252).
    uint32_t glassGatherCandidates = 8;
    // With glassLayerHistory, the layer's spatial filter (the design notes, stage 2; a bias): this many
    // edge-stopping à-trous steps (3 x 3 taps, 1/4, 1/2, 1/4 each way, at strides 1, 2, 4, ...) over its flat faces'
    // pixels, each tap stopped by the reflection's virtual depth and by its luminance's relative difference against
    // glassLayerFilterSigma; 0: off.
    uint32_t glassLayerFilterSteps = 6;
    float glassLayerFilterSigma = 0.5F;
    // With the layer's filter, its treatment of curved glass faces (spheres, smooth-shaded shapes), which have no
    // virtual depth for the history or the flat faces' filter, so their leftover light reached the screen as found and
    // its rare bright samples sparkled: the first step caps a pixel's light at this many times its brightest curved
    // neighbor's (plus a small floor), and the first two steps blur within the face's depth and the luminance stop, a
    // reach of 3 pixels (a bias); 0: off (decision 0216).
    float glassLayerCurvedFirefly = 2.0F;
    // A quarter of RELAX's 14. At 14 the first frame's p99 FLIP nearly doubled (decision 0078), and at 7 creases, whose
    // history the jitter keeps short, copied light from far along them: the gather has no luminance stop, and one there
    // loses light (decision 0248).
    float historyFixStride = 3.5F;
    // Anti-lag (10d; the design note's "History fix and anti-lag"; a bias, measured by the ghosting suite): each
    // signal's slow history is clamped to its fast history's mean ± antiLagSigmas of the fast mean's standard error
    // (from the frame's luminance variance over the fast history's frames), then shortened in proportion to how
    // far it moved, so after a change the slow history follows the fast one instead of fading over its whole length
    // (0: off; RELAX uses 2). Off by default (decision 0079): no scenario so far shows lag it removes (light changes
    // are decision 0040's records', reveals have no history), and at 2 the still courtyard's flicker rose 23%.
    float antiLagSigmas = 0.0F;
    // The spatial filter's disk kernel reaches this many times farther at half-resolution indirect light, its smallest
    // radius too (the design notes, step c; 1: as at full resolution). A bias: it blurs wider within
    // a surface. 2 by default (decisions 0146 and 0148): half resolution runs in every preset's moving frames but
    // quality's, and the 2x disk there is Dilithium's choice.
    float denoiseHalfResDiskScale = 2.0F;
    // The same at full resolution (decision 0248): the blobs in dim rooms are wider than the disk reached at 1.
    float denoiseDiskScale = 2.0F;
    // The scale grows from 1 to denoiseDiskScale over this many frames of a pixel's history: at the whole reach from
    // the first frame, the light on surfaces a moving lamp had just revealed was blurred (0: whole at once).
    float denoiseDiskScaleFrames = 3.0F;
    // History confidence from ReSTIR DI's temporal gradients (the design notes; A-SVGF's gradients in
    // RTXDI's form): each 3 x 3 stratum shades one pixel's light sample with this frame's light and last frame's, and
    // the filtered differences give each pixel a confidence in its history. Its switch, historyConfidence, sits with
    // the denoiser's (stage 1: the confidence alone, which no pass uses yet). Its parameters are RTXDI's full sample's
    // defaults.
    float confidenceSensitivity = 8.0F;      // confidence = (1 - |difference| / (larger + bias))^this
    float confidenceDarknessBias = 0x1p-12F; // that bias, an exposed luminance: noise in the dark doesn't invalidate
    float confidenceHistory = 0.75F;         // the confidence's own temporal filter, in frames

    // Member by member (the video memory check's key, decision 0231).
    friend bool operator==(const RealtimeSettings&, const RealtimeSettings&) = default;
};

// Named sets of the trades decision 0143 orders (the design notes, Phase F; decisions 0144 and 0145): each
// sets only its own fields and leaves every other setting as it is. RealtimeSettings's defaults are the balanced
// preset's, with no checkerboard (decision 0228); quality keeps the neighbor counts from before and takes 2 samples,
// for cards with time to spare; performance adds checkerboard ReSTIR DI while the camera moves (decision 0148),
// half-resolution indirect light on still frames too and fewer light candidates (Dilithium's choice: decision 0145),
// the filter's disk reaching twice as far at half resolution (decisions 0146 and 0148).
enum class Preset : uint8_t {
    Quality,
    Balanced,
    Performance,
};
inline constexpr std::array<const char*, 3> kPresetNames = {"quality", "balanced", "performance"};

// The fields a preset sets: ReSTIR DI's spatial neighbors where history is short and where it is long, ReSTIR GI's
// spatial neighbors, ReSTIR DI's light candidates, the denoiser's spatial filter iterations and kernel, whether
// indirect light is traced at full resolution (half: IndirectResolution::HalfRotating), the disk's reach at half
// resolution (RealtimeSettings::denoiseHalfResDiskScale), when ReSTIR DI runs as a checkerboard, and whether caustics
// take manifold samples (RealtimeSettings::causticMnee: quality and balanced) or the radiance cache's caustic cells
// (causticCache: the performance preset; decisions 0174 and 0176). Also the app's samples per pixel (subframes a
// displayed frame, decision 0226; not a RealtimeSettings field, so applyPreset below leaves it to the app): 2 for
// quality, 1 otherwise.
struct PresetValues {
    uint32_t spatialNeighbors = 0;
    uint32_t spatialNeighborsLongHistory = 0;
    uint32_t restirGiSpatialNeighbors = 0;
    uint32_t lightCandidates = 0;
    uint32_t spatialFilterIterations = 0;
    FilterKernel spatialFilterKernel = FilterKernel::Atrous;
    Checkerboard checkerboard = Checkerboard::Off;
    bool fullResolutionIndirect = true;
    float halfResDiskScale = 1.0F;
    bool causticMnee = true;
    bool causticCache = false;
    uint32_t samplesPerPixel = 1;
    bool operator==(const PresetValues&) const = default;
};

[[nodiscard]] constexpr PresetValues presetValues(Preset preset) {
    const RealtimeSettings defaults{};
    PresetValues values{.spatialNeighbors = defaults.spatialNeighbors,
                        .spatialNeighborsLongHistory = defaults.spatialNeighborsLongHistory,
                        .restirGiSpatialNeighbors = defaults.restirGiSpatialNeighbors,
                        .lightCandidates = defaults.lightCandidates,
                        .spatialFilterIterations = defaults.spatialFilterIterations,
                        .spatialFilterKernel = defaults.spatialFilterKernel,
                        .checkerboard = defaults.checkerboard,
                        .fullResolutionIndirect = defaults.indirectResolution == IndirectResolution::Full,
                        .halfResDiskScale = defaults.denoiseHalfResDiskScale,
                        .causticMnee = defaults.causticMnee,
                        .causticCache = defaults.causticCache};
    switch (preset) {
    case Preset::Quality:
        values.spatialNeighbors = 5;
        values.spatialNeighborsLongHistory = 3;
        values.restirGiSpatialNeighbors = 3;
        values.samplesPerPixel = 2;
        break;
    case Preset::Balanced:
        break;
    case Preset::Performance:
        values.lightCandidates = 6;
        values.checkerboard = Checkerboard::Moving; // decisions 0148 and 0228
        values.fullResolutionIndirect = false;
        values.causticMnee = false;
        values.causticCache = true;
        break;
    }
    return values;
}

// Sets `settings`'s preset fields to `preset`'s.
constexpr void applyPreset(RealtimeSettings& settings, Preset preset) {
    const PresetValues values = presetValues(preset);
    settings.spatialNeighbors = values.spatialNeighbors;
    settings.spatialNeighborsLongHistory = values.spatialNeighborsLongHistory;
    settings.restirGiSpatialNeighbors = values.restirGiSpatialNeighbors;
    settings.lightCandidates = values.lightCandidates;
    settings.spatialFilterIterations = values.spatialFilterIterations;
    settings.spatialFilterKernel = values.spatialFilterKernel;
    settings.indirectResolution =
        values.fullResolutionIndirect ? IndirectResolution::Full : IndirectResolution::HalfRotating;
    settings.denoiseHalfResDiskScale = values.halfResDiskScale;
    settings.checkerboard = values.checkerboard;
    settings.causticMnee = values.causticMnee;
    settings.causticCache = values.causticCache;
}

// The BSDF tables a frame shades with: their description and the graph buffer it points into.
struct BsdfTablesBinding {
    shared::GpuBsdfTables tables{};
    graph::BufferRef buffer;
};

// FAST blue noise's buffer (renderer/BlueNoise.h), for Sampling::FastProduct and FastSeparate. Without it (an
// address of 0), ReSTIR samples with Sobol whatever the setting.
struct BlueNoiseBinding {
    uint64_t address = 0;
    graph::BufferRef buffer;
};

// What a real-time frame declared, for later passes and tests. The ReSTIR resources exist only in the lit view.
// The history the denoiser keeps while the camera moves, in frames, for a span of `seconds` at `frameSeconds` a frame
// (decision 0106): the lag stays the same as the frame rate rises, and the frames it gains go to noise. Within 2 and
// the diffuse history's default cap, where more would change nothing.
[[nodiscard]] inline uint32_t motionHistoryFrames(float seconds, float frameSeconds) {
    const float frames = seconds / std::max(frameSeconds, 1e-4F);
    return static_cast<uint32_t>(std::clamp(std::round(frames), 2.0F, 32.0F));
}

struct RealtimeFrameResources {
    graph::HistoryBuffer hits;
    graph::ImageRef motion;
    // With RealtimeSettings::primarySurfaceReplacement, the replaced pixels' views (SceneViews::replacementBufferDesc,
    // core.Replacement); else unset.
    graph::BufferRef replacements;
    // With RealtimeSettings::glassReflections: each glass-replaced pixel's first glass face (RestirParams::glassHits);
    // else unset.
    graph::BufferRef glassHits;
    // With glassHits: the glass-replaced pixels' list, its dispatch arguments and count, and its entries
    // (RestirParams::glassList and glassPixels).
    graph::BufferRef glassList;
    graph::BufferRef glassPixels;
    // Dispersion's band landings (PrimaryRaysParams::dispersion) and the dispersed pixels' scratch image (decision
    // 0200), where some glass disperses.
    graph::BufferRef dispersion;
    graph::ImageRef dispersed;
    graph::BufferRef glassLeftover; // RestirParams::glassLeftover, with dispersion and the glass's leftover light
    // With RealtimeSettings::glassLayerHistory: the leftover light's layer this frame, and its history with the glass
    // faces it was seen on (RestirParams::glassLayer, glassFaces, glassHistory).
    graph::BufferRef glassLayer;
    graph::HistoryBuffer glassFaces;
    graph::HistoryBuffer glassHistory;
    graph::BufferRef glassKeys;   // the flat faces its light crossed, or what a coat mirrors, hashed
    graph::BufferRef glassFilter; // the layer filter's second image, with glassLayerFilterSteps
    // How the light through two smooth glass faces reaches the camera's hit (RestirParams::causticMnee,
    // VCPT_CAUSTICS_*: causticMode).
    uint32_t caustics = 0;
    // Whether training fills the radiance cache's caustic cells (decisions 0176 and 0177), and whether paths that end
    // in the cache read them (RestirParams::causticCachePaths).
    bool causticTwins = false;
    bool causticCachePaths = false;
    bool coatLayer = false; // smooth coats take the glass list too (RestirParams::coatLayer)
    // With caustics by manifold next event estimation (RealtimeSettings::causticMnee, where some material is glass):
    // the pixels whose light sample's seed crosses glass, as a list (RestirParams::causticList and causticPixels).
    graph::BufferRef causticList;
    graph::BufferRef causticPixels;
    // With the lobe filter (RealtimeSettings::lobeFilter, past near-mirrors): passes.PrimaryRays' lobe footprints, and
    // the pyramid passes.LobeFilter reads (level 0 at full resolution, `lobeLevels` more); else unset.
    graph::ImageRef lobe;
    std::array<graph::ImageRef, VCPT_LOBE_MAX_LEVELS + 1> lobePyramid{};
    // With RealtimeSettings::lobeFilterFacets: the mirrors' face normals the primary rays write
    // (PrimaryRaysParams::facets), and the lobe filter's three moment pyramids (LobeFilterParams), each shaped as
    // lobePyramid; else unset.
    graph::ImageRef facets;
    std::array<std::array<graph::ImageRef, VCPT_LOBE_MAX_LEVELS + 1>, 3> momentPyramids{};
    uint32_t lobeLevels = 0;
    // Past near-mirrors with the glow or the lobe filter: the primary rays' word (MirrorReplacement::nearMirrors) and
    // the lobe filter's dispatch arguments (LobeFilterParams::arguments), so it costs nothing on frames without one.
    graph::BufferRef nearMirrors;
    graph::BufferRef lobeArguments;
    graph::BufferRef reprojection;       // one uint per pixel, packed as core.Reprojection's packReprojection
    graph::BufferRef continuations;      // threads a pass's rare branch sends to its continuation (decision 0109)
    graph::BufferRef continuationCounts; // how many, for each pass
    graph::BufferRef candidates; // one packed reservoir per pixel (core.Reservoir): the candidates, after visibility
    graph::BufferRef temporal;   // after temporal reuse: the reservoirs' current version without spatial reuse
    graph::HistoryBuffer reservoirs; // after temporal and spatial reuse, the samples the shading found occluded dropped
    graph::BufferRef bounceHits;     // the BSDF candidate's hit per pixel, as a primary hit record, for M7
    graph::HistoryBuffer surfaces;   // each pixel's reuse surface (3 uint4), written by 7a and read by 7b to 7d
    // History confidence (RealtimeSettings::historyConfidence; passes.HistoryConfidence), else unset: 7d's direct
    // luminance and the confidence per pixel (uint, two halves), the gradients per 3 x 3 stratum and their swap
    // (float4).
    bool historyConfidence = false;
    graph::HistoryBuffer directLuminance;
    graph::HistoryBuffer confidence;
    graph::BufferRef gradients;
    graph::BufferRef gradientsSwap;
    graph::BufferRef packedEmitters; // this frame's emitters as ReSTIR reads them (shared::GpuPackedEmitter)
    graph::BufferRef emitterCodes;   // each emitter's piece cell code, beside it (VCPT_EMITTER_CODE_*)
    graph::ImageRef diffuse;         // RGBA16F: demodulated diffuse direct light
    graph::ImageRef specular;        // RGBA16F: demodulated specular direct light
    graph::ImageRef direct;          // RGBA32F: the direct light, remodulated (until M8's remodulation, for tests)
    graph::ImageRef radiance;        // RGBA32F, lit view only: emission plus direct and indirect light, for post
    // With the final resolve (RealtimeSettings::resolve): the remodulated radiance it reads (RGBA32F), and its history
    // (RGBA32F, the history length in alpha). `radiance` is then its output, with the history length in alpha too.
    bool resolve = false;
    graph::ImageRef remodulated;
    graph::HistoryImage resolveHistory;
    // The denoiser's images, lit view with RealtimeSettings::denoise: 10a's inputs (RGBA16F), and 10b's slow histories
    // (RGBA32F, their length in alpha; decision 0061), and fast histories (RGBA16F); the luminance statistics come from
    // each frame's neighborhood (decision 0153; the moments history removed, decision 0154).
    bool denoise = false;
    graph::ImageRef denoiseDiffuse;
    graph::ImageRef denoiseSpecular;
    graph::HistoryImage historyDiffuse;
    graph::HistoryImage historySpecular;
    graph::HistoryImage fastDiffuse;
    graph::HistoryImage fastSpecular;
    // The spatial filter's ping-pong images (RGBA16F: color, luminance variance) and its edge stops' guide (16 bytes
    // a pixel, written by 10b), with it on.
    graph::ImageRef filterDiffuse0;
    graph::ImageRef filterDiffuse1;
    graph::ImageRef filterSpecular0;
    graph::ImageRef filterSpecular1;
    // The denoiser's per-pixel guide (16 bytes, written by 10b every frame): the spatial filter's edge stops, and last
    // frame's for virtual motion's confidence.
    graph::HistoryBuffer filterGuide;
    // With RealtimeSettings::denoiseNormalDetail (decision 0091): the diffuse signal's irradiance vectors, RGBA16F
    // (shared::GpuDenoise's direction images): 7d's, the indirect path's (at the indirect resolution), 10a's sum, 10b's
    // history (RGBA16F by default, decision 0149) and the spatial filter's ping-pong images.
    bool normalDetail = false;
    bool clampDebt = false; // RealtimeSettings::fireflyClampRepayFrames above 0 (clampDebts, below)
    graph::ImageRef directDirection;
    graph::ImageRef indirectDirection;
    graph::ImageRef denoiseDirection;
    graph::HistoryImage historyDirection;
    // With RealtimeSettings::fireflyClampRepayFrames (clampDebt): the clamps' owed light per pixel
    // (shared::GpuDenoise::clampDebt).
    graph::HistoryImage clampDebts;
    graph::ImageRef filterDirection0;
    graph::ImageRef filterDirection1;
    // The indirect path's light (with RealtimeSettings::indirectBounces above 0): demodulated diffuse, and specular
    // with the bounce ray's length in alpha, both RGBA16F at the indirect resolution (one pixel per 2 x 2 block at
    // half), which the lit view remodulates by each pixel's albedos; and for tests their remodulated sum, RGBA32F at
    // full resolution (at half, each block's traced value in all four pixels).
    graph::ImageRef indirectDiffuse;
    graph::ImageRef indirectSpecular;
    graph::ImageRef indirect;
    // ReSTIR GI's reservoirs at the indirect resolution (the design notes), with RealtimeSettings::restirGi.
    bool gi = false;
    graph::BufferRef giSamples;        // each traced pixel's fresh sample (8c)
    graph::HistoryBuffer giReservoirs; // after reuse, reused next frame
    bool giSpatial = false;            // spatial reuse runs (RealtimeSettings::restirGiSpatialNeighbors)
    graph::BufferRef giTemporal;       // after temporal reuse, before spatial reuse
    graph::BufferRef lightGridMarks;   // per cell, its block of slots if a pixel of this frame lands in it (grid on)
    graph::BufferRef lightGridCells;   // the blocks handed out, and each block's cell
    graph::BufferRef lightGridSlots;   // per block, its cell's light samples
    graph::BufferRef lightGridGuideEntries;   // per block, the guide's entries for its cell (the guide sampling)
    graph::BufferRef lightGridSlotVisibility; // per slot, its emitter's visibility for 7a's target (the guide's)
    // The radiance cache's persistent buffers (shared::GpuRadianceCache's), when it runs; `cacheOverflow` only with
    // its clamp off. `cacheStats` is the frame's statistics (VCPT_CACHE_STAT_*).
    bool cache = false;
    graph::BufferRef cacheFingerprints;
    graph::BufferRef cacheAccumulation;
    graph::BufferRef cacheSquares;
    graph::BufferRef cacheOverflow;
    graph::BufferRef cacheResolved;
    graph::BufferRef cacheMoments;
    graph::BufferRef cacheStats;
    graph::BufferRef cacheCuts; // VCPT_CACHE_CUT_* bits per entry
    // The light guide's persistent buffers (shared::GpuLightGuide's), when it runs.
    bool guide = false;
    graph::BufferRef guideFingerprints;
    graph::BufferRef guideEmitters;
    graph::BufferRef guideCounts;
    graph::BufferRef guideHistory;
    graph::BufferRef guideUnlistedCounts;
    graph::BufferRef guideUnlistedHistory;
};

// The radiance cache's capacity, in entries (decision 0047).
inline constexpr uint32_t kCacheCapacity = 1U << VCPT_CACHE_CAPACITY_LOG2;

class RealtimeFrame {
public:
    static Result<RealtimeFrame> create(rhi::PipelineLibrary& pipelines);

    // The reprojection buffer's description for an extent: 4 bytes per pixel.
    static rhi::BufferDesc reprojectionBufferDesc(VkExtent2D extent);
    // The indirect path's demodulated images' extent: the frame's, or one pixel per 2 x 2 block at half resolution.
    static VkExtent2D indirectExtent(VkExtent2D extent, IndirectResolution resolution);
    // Whether checkerboard ReSTIR runs this frame: always, or while the camera moves.
    static bool checkerboardThisFrame(const RealtimeSettings& settings, const SceneFrame& frame);
    // The settings a frame runs with: with the checkerboard this frame, full-resolution indirect light runs at half
    // resolution, rotating (only the checkerboard's active pixels have 7a's bounce hit, and the rotating pixel is
    // always one of them; at full resolution 8c read inactive pixels' unwritten records, and the GPU faulted). The
    // checkerboard is off by default (decisions 0044 and 0228).
    static RealtimeSettings effectiveSettings(const RealtimeSettings& settings, const SceneFrame& frame);
    // A reservoir buffer's: 16 bytes per pixel (decision 0030).
    static rhi::BufferDesc reservoirBufferDesc(const char* name, VkExtent2D extent);
    // The direct light's images: the demodulated lobes in RGBA16F, the sum in RGBA32F; all copyable for tests.
    static rhi::ImageDesc lightImageDesc(const char* name, VkExtent2D extent, VkFormat format);

    // Declares the frame: primary rays (through `views`), the shared reprojection, ReSTIR DI in the lit view, and the
    // selected view into `output`, a storage image of the frame's extent. Last frame's hits count only where
    // `frame.historyValid`.
    RealtimeFrameResources declareFrame(graph::RenderGraph& graph, const SceneViews& views,
                                        const scene::SceneBindings& scene, const SceneFrame& frame,
                                        const RealtimeSettings& settings, const BsdfTablesBinding& tables,
                                        graph::ImageRef output, const BlueNoiseBinding& noise = {}) const;

    // The shared reprojection pass alone: `reprojection` from this frame's and last frame's hits (with
    // `footprintQuality`, RealtimeSettings::footprintQuality's).
    void declareReprojection(graph::RenderGraph& graph, const scene::SceneBindings& scene, const SceneFrame& frame,
                             const graph::HistoryBuffer& hits, graph::BufferRef replacements, graph::ImageRef motion,
                             graph::BufferRef reprojection, bool footprintQuality, bool curvedSearch) const;

private:
    // The light grid around the camera from this frame's hits: the cells pixels land in are marked, then filled.
    void declareLightGrid(graph::RenderGraph& graph, const scene::SceneBindings& scene, const SceneFrame& frame,
                          const RealtimeSettings& settings, const shared::GpuLightGrid& grid,
                          const RealtimeFrameResources& resources) const;

    // The light guide's buffers into `resources`, their clear (on the first frame and after a cut), and its resolve.
    void declareLightGuide(graph::RenderGraph& graph, const scene::SceneBindings& scene, const SceneFrame& frame,
                           RealtimeFrameResources& resources) const;

    // The radiance cache's buffers into `resources`, and their clear (decision 0053).
    static void declareCache(graph::RenderGraph& graph, const SceneFrame& frame, const RealtimeSettings& settings,
                             RealtimeFrameResources& resources);

    // The lobe filter (decision 0130) over `lit`, the lit view, in place: the glow and, with the filter, the pyramid
    // and the blur of the replaced pixels.
    void declareLobeFilter(graph::RenderGraph& graph, const SceneFrame& frame, const RealtimeSettings& settings,
                           const RealtimeFrameResources& resources, graph::ImageRef lit) const;

    // The final resolve (pass 12): `resources.remodulated` into its history, whose current image is
    // `resources.radiance`.
    void declareResolve(graph::RenderGraph& graph, const SceneFrame& frame, const RealtimeSettings& settings,
                        const RealtimeFrameResources& resources) const;

    // Dispersion (decision 0200): each pixel of `lit` through dispersive glass resampled by its bands' landings into
    // `resources.dispersed`, then written back into `lit`; the other pixels untouched.
    void declareDispersion(graph::RenderGraph& graph, const scene::SceneBindings& scene, const SceneFrame& frame,
                           const RealtimeSettings& settings, const RealtimeFrameResources& resources,
                           graph::ImageRef lit) const;

    // ReSTIR DI from this frame's hits: initial candidates and visibility (7a), the indirect path from 7a's bounce hits
    // (8c), temporal reuse (7b), spatial reuse (7c), then the final shading (7d) into the resources' light images and
    // `output`.
    void declareRestir(graph::RenderGraph& graph, const scene::SceneBindings& scene, const SceneFrame& frame,
                       const RealtimeSettings& settings, const BsdfTablesBinding& tables,
                       const shared::GpuLightGrid& grid, const RealtimeFrameResources& resources,
                       graph::ImageRef output, const BlueNoiseBinding& noise) const;

    rhi::PipelineHandle m_reprojection;
    rhi::PipelineHandle m_reprojectionView;
    rhi::PipelineHandle m_lightGridMark;
    rhi::PipelineHandle m_lightGridBuild;
    rhi::PipelineHandle m_lightGuideResolve;
    rhi::PipelineHandle m_restirEmitters;
    LayeredPipeline m_restirCandidates;
    LayeredPipeline m_restirCandidatesContinue;
    LayeredPipeline m_restirCandidatesLightOnly; // decision 0232's variants
    LayeredPipeline m_restirCandidatesContinueLightOnly;
    LayeredPipeline m_restirTemporal;
    LayeredPipeline m_restirSpatial;
    LayeredPipeline m_restirShade;
    LayeredPipeline m_restirShadeCaustics; // for scenes with glass, with RealtimeSettings::causticMnee
    LayeredPipeline m_caustics;            // the listed pixels' manifold walks (passes.Caustics)
    LayeredPipeline m_historyGradients;    // history confidence (passes.HistoryConfidence)
    rhi::PipelineHandle m_historyGradientFilter;
    rhi::PipelineHandle m_historyConfidence;
    rhi::PipelineHandle m_causticArguments;
    LayeredPipeline m_restirResolve;
    LayeredPipeline m_indirect;
    LayeredPipeline m_indirectContinue;
    rhi::PipelineHandle m_indirectContinueNoSheen; // without the sheen layer's code (decision 0198)
    rhi::PipelineHandle m_dispersion;              // decision 0200
    rhi::PipelineHandle m_dispersionWriteBack;
    LayeredPipeline m_indirectContinueCaustics; // for scenes with glass, with RealtimeSettings::causticMnee
    LayeredPipeline m_glassReflections;         // passes.Indirect's glassReflections
    LayeredPipeline m_glassReflectionsCached;   // and its variant whose branches all end in the cache
    LayeredPipeline m_glassFrontLight;          // passes.Indirect's glassFrontLight
    LayeredPipeline m_coatReflections;          // passes.Indirect's coatReflections
    LayeredPipeline m_coatReflectionsGathered;  // and its variant that lights what the coat mirrors at the point
    rhi::PipelineHandle m_glassArguments;       // and its arguments
    rhi::PipelineHandle m_glassLayerHistory;    // passes.Indirect's glassLayerHistory
    rhi::PipelineHandle m_glassLayerFilter;     // and glassLayerFilter
    LayeredPipeline m_restirGiShade;
    LayeredPipeline m_restirGiTemporal;
    LayeredPipeline m_restirGiSpatial;
    rhi::PipelineHandle m_restirGiBoilingFilter;
    LayeredPipeline m_cacheTraining;
    LayeredPipeline m_cacheTrainingGlass;           // for scenes with glass (SceneBindings::glass)
    LayeredPipeline m_cacheTrainingCaustics;        // for scenes with glass, with the caustic cells
    LayeredPipeline m_cacheCausticWalks;            // the same scenes: training's listed caustic walks
    rhi::PipelineHandle m_causticTrainingArguments; // and their arguments
    rhi::PipelineHandle m_cacheResolve;
    rhi::PipelineHandle m_denoiseInput;
    LayeredPipeline m_temporalAccumulation;
    rhi::PipelineHandle m_spatialFilter;           // the history fix's gather and step 0
    rhi::PipelineHandle m_spatialFilterMiddle;     // the iterations before the last
    LayeredPipeline m_spatialFilterLast;           // the last iteration, which writes the lit view
    rhi::PipelineHandle m_spatialFilterDiskMiddle; // the same with the disk kernel (FilterKernel::Disk)
    LayeredPipeline m_spatialFilterDiskLast;
    rhi::PipelineHandle m_layerLists; // picks lists or whole layered pipelines for the frame (decision 0250)
    rhi::PipelineHandle m_lobeArguments;
    rhi::PipelineHandle m_lobePrepare;
    rhi::PipelineHandle m_lobeDownsample;
    rhi::PipelineHandle m_lobeFilter;
    rhi::PipelineHandle m_finalResolve;
};

} // namespace vcpt::renderer
