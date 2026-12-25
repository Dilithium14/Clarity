#pragma once

// The passes that trace the scene from the camera and show it: primary rays into the 16-byte hit record (decision
// 0011) with analytic motion vectors, the debug views rebuilt from it, and the motion vector heatmap
// (the design notes, "Primary rays and debug views" and "Motion vectors and the
// heatmap").

#include "core/Error.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "rhi/PipelineLibrary.h"
#include "scene/GpuScene.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace vcpt::renderer {

// The views of shared/ScenePasses.h, in the same order.
enum class DebugView : uint8_t {
    Albedo,
    ShadingNormal,
    GeometricNormal,
    Depth,
    InstanceId,
    PrimitiveId,
    MaterialId,
    Barycentrics,
    TextureLod,
    Emission,
    MotionVectors,
    MotionHeatmap, // its own pass: the albedo view warped by the motion vectors, against this frame's
};

// Null-terminated, for ImGui.
inline constexpr std::array<const char*, 12> kDebugViewNames = {
    "albedo",      "shading normal", "geometric normal", "depth",    "instance ID",    "primitive ID",
    "material ID", "barycentrics",   "texture LOD",      "emission", "motion vectors", "motion heatmap",
};

// Stored radiance is in units of 100 cd/m² (decision 0012); exposure maps it for display.
inline constexpr float kNitsPerRadianceUnit = 100.0F;

// The EV100 at which a stored 1.0 (100 cd/m²) displays as 1.0: log2(100 / 1.2).
inline constexpr float kNeutralEv100 = 6.380822F;

// Stored radiance to display: 100 / (1.2 * 2^EV100). The saturating luminance at EV100 is 1.2 * 2^EV100 cd/m², and
// a stored value is luminance / 100.
// Source: Lagarde and de Rousiers, "Moving Frostbite to Physically Based Rendering", SIGGRAPH 2014 course notes,
// on camera exposure (S = 100, K = 12.5, q = 0.65).
float exposureFromEv100(float ev100);

struct Camera {
    float3x4 viewToWorld = identity<3, 4>(); // camera space as in glTF: looking down -z, +y up
    float verticalFov = 1.0F;                // radians
};

// Projection after the world-to-view transform, unjittered, for the camera at this extent (perspective() with an
// infinite reversed-z far plane; only x, y and w matter to motion vectors).
float4x4 viewProjection(const Camera& camera, VkExtent2D extent);

struct DebugViewSettings {
    DebugView view = DebugView::Albedo;
    float depthMin = 0.0F; // the depth view maps [depthMin, depthMax] meters to black to white
    float depthMax = 10.0F;
    float ev100 = kNeutralEv100; // the emission view's exposure (the post pass's from M8)
    // The primary rays replace mirrors with what they reflect (M8 step 9), as the real-time frame does with
    // RealtimeSettings::primarySurfaceReplacement: the views show the replaced surfaces, and the motion vectors follow
    // them through the mirrors.
    bool primarySurfaceReplacement = false;
    bool curvedMirrorMotion = true; // RealtimeSettings::curvedMirrorMotion
    bool glassReplacement = true;   // RealtimeSettings::glassReplacement
};

// Primary surface replacement (M8 step 9; passes.PrimaryRays, core.Replacement): the most mirrors a primary ray
// continues through, and the raw GGX α (roughness²) a mirror stays below: bsdf.Ggx's kSmoothAlpha, where the lobe is a
// delta (decision 0096), so the replacement is exact. Decision 0058 started at α 0.01, which took GGX's floor for a
// mirror and lost its tails' haze (6.6 and 9.1% dark on mirror pixels). Four mirrors (decision 0159; two before): a
// chain that ends on a mirror shades it as a rough metal, and where curved metal faces itself (an ear and the head
// beside it) the third mirror's shading speckled in motion. A chain through glass alone goes further
// (passes.PrimaryRays' kGlassInterfaces, decision 0178).
inline constexpr uint32_t kReplacementMirrors = 4;
inline constexpr float kReplacementMaxAlpha = 1e-3F;
// The real-time frame's default (RealtimeSettings::replaceMaxAlpha, decision 0136): near-mirrors up to raw GGX α 0.05
// are replaced too, their lobe put back by the lobe filter (decision 0130). The metal plan's stop rule shipped it.
inline constexpr float kNearMirrorReplacementMaxAlpha = 0.05F;

// What one frame's primary rays replace: up to `mirrors` mirrors (0: none), metals with roughness² below `maxAlpha`,
// each replaced pixel's view written to `records` (SceneViews::replacementBufferDesc).
// Past near-mirrors (`maxAlpha` above kReplacementMaxAlpha; decision 0130), `flags` (VCPT_REPLACE_*) record the
// glow in the records and the lobe footprints into `lobe`.
struct MirrorReplacement {
    graph::BufferRef records;
    uint32_t mirrors = 0;
    float maxAlpha = kReplacementMaxAlpha;
    uint32_t flags = 0;
    graph::ImageRef lobe;   // with VCPT_REPLACE_LOBE
    graph::ImageRef facets; // with VCPT_REPLACE_FACETS (PrimaryRaysParams::facets)
    // A word the caller cleared, which the primary rays set where any pixel is replaced past a near-mirror
    // (PrimaryRaysParams::nearMirrors); unset: not written.
    graph::BufferRef nearMirrors;
    // With VCPT_REPLACE_GLASS: the BSDF tables' IOR range (PrimaryRaysParams::glassEtaMin and glassEtaMax).
    float glassEtaMin = 1.0F;
    float glassEtaMax = 1.0F;
    // With VCPT_REPLACE_GLASS: where the primary rays write each glass-replaced pixel's first glass face
    // (PrimaryRaysParams::glassHits); unset: not written.
    graph::BufferRef glassHits;
    // With glassHits: the list of glass-replaced pixels, its arguments and count (cleared by the caller) and its
    // entries (PrimaryRaysParams::glassList and glassPixels).
    graph::BufferRef glassList;
    graph::BufferRef glassPixels;
    // With VCPT_REPLACE_GLASS where some glass disperses: each pixel's band landings (PrimaryRaysParams::dispersion,
    // decision 0200), written for every pixel, and this frame's place in the bands; unset: not written.
    graph::BufferRef dispersion;
    float dispersionJitter = 0.0F;
    // With VCPT_REPLACE_LOBE: PrimaryRaysParams::pixelLobe.
    float pixelLobe = 0.0F;
    // With VCPT_REPLACE_FOOTPRINT: PrimaryRaysParams::glowMaxSide.
    uint32_t glowMaxSide = 2;
};

// One frame of the scene from the camera. `previousCamera` is last frame's (the same as `camera` on the first).
// `historyValid` is false when last frame's history doesn't belong to this frame: the first frame, another scene, a
// camera cut, or a frame that didn't write the primary hits (the reference mode). Every temporal consumer treats it
// as a full disocclusion. A package set change isn't one: the scene's index remaps carry what stayed (decision 0033).
// `jitter` is where in each pixel the primary rays go: the center, or haltonJitter() with RealtimeSettings::jitter;
// tests draw it uniformly per frame, so a mean over frames is the reference's box filter.
inline constexpr uint32_t kCameraNeverMoved = ~uint32_t{0};

struct SceneFrame {
    Camera camera;
    Camera previousCamera;
    VkExtent2D extent{};
    uint32_t frameIndex = 0;
    bool historyValid = true;
    float2 jitter{0.5F, 0.5F};
    // How many frames in a row, this one included, nothing the image depends on changed since the frame before: the
    // camera, and the scene's version() (packages, animation states, light groups); 0 when something did. The
    // denoiser's still-scene accumulation keeps converging on still frames (RealtimeSettings::stillAccumulation), the
    // final resolve's on still frames once unchangedSceneFrames numbers more than RealtimeSettings::resolveStillDelay.
    uint32_t stillFrames = 0;
    // Frames since the camera last moved, whatever the scene did; kCameraNeverMoved until it first does, as after a
    // cut. The radiance cache's coarser cell is for cells motion has just reached (decision 0105).
    uint32_t framesSinceCameraMoved = kCameraNeverMoved;
    // How many frames in a row, this one included, the scene's version() held and the history stayed valid, whatever
    // the camera did (unchangedSceneFrames()); 0 when either changed. The final resolve's still accumulation waits on
    // it, not on stillFrames: after a change its input takes frames to converge, after a camera stop it doesn't.
    uint32_t unchangedSceneFrames = 0;
    // Last frame traced indirect light at another resolution (RealtimeFrame::effectiveSettings: the performance
    // preset's half resolution while moving). ReSTIR GI's reservoirs then hold last frame's layout, so its history
    // starts over.
    bool indirectResolutionChanged = false;

    [[nodiscard]] bool still() const { return stillFrames > 0; }
};

// Whether two cameras are the same view, exactly: a still camera's matrix is bit for bit last frame's.
inline bool sameCamera(const Camera& a, const Camera& b) {
    for (uint32_t row = 0; row < 3; ++row) {
        for (uint32_t column = 0; column < 4; ++column) {
            if (a.viewToWorld[row][column] != b.viewToWorld[row][column]) {
                return false;
            }
        }
    }
    return a.verticalFov == b.verticalFov;
}

// SceneFrame::framesSinceCameraMoved from last frame's.
inline uint32_t framesSinceCameraMoved(const Camera& camera, const Camera& previous, bool historyValid, uint32_t last) {
    if (!historyValid) {
        return kCameraNeverMoved;
    }
    if (!sameCamera(camera, previous)) {
        return 0;
    }
    return last == kCameraNeverMoved ? last : last + 1;
}

// SceneFrame::unchangedSceneFrames from last frame's: `sameScene` when the scene's version() is last frame's.
inline uint32_t unchangedSceneFrames(bool historyValid, bool sameScene, uint32_t last) {
    return historyValid && sameScene ? last + 1 : 0;
}

// The phases of the primary rays' jitter (plan: pass 1).
inline constexpr uint32_t kJitterPhases = 16;

// Where in its pixel frame `frameIndex`'s primary rays go under the jitter (SceneFrame::jitter): the Halton (2, 3)
// points 1 to kJitterPhases, cycling (point 0, the pixel's corner, is skipped). Each new point falls in the largest
// gap the recent ones leave, so a short history covers the pixel evenly.
// Sources: Halton, "On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional
// integrals", Numerische Mathematik 2, 1960; Karis, "High Quality Temporal Supersampling", SIGGRAPH 2014 Advances in
// Real-Time Rendering (Halton jitter, 8 to 16 phases).
float2 haltonJitter(uint32_t frameIndex);

// Whether last frame's primary hit history belongs to this frame (SceneFrame::historyValid): only if last frame
// rendered the same scene and wrote its primary hits, and the camera didn't cut. Packages may have come and gone in
// between: the scene's index remaps follow them (decision 0033).
class HistoryTracker {
public:
    // For each frame that renders a scene: whether last frame's history is this frame's. Records this frame.
    // `writesHits` is false for modes that don't trace primary hits (the reference).
    bool advance(const void* scene, bool writesHits, bool cameraCut) {
        const bool valid = m_written && m_scene == scene && !cameraCut;
        m_scene = scene;
        m_written = writesHits;
        return valid;
    }
    // For a frame without a scene (the test pattern): the history skips it.
    void skip() { m_written = false; }

private:
    const void* m_scene = nullptr;
    bool m_written = false;
};

// What declareFrame() declared, for callers that read more than the output.
struct SceneFrameResources {
    graph::HistoryBuffer hits; // this frame's records in `current`
    graph::ImageRef motion;    // RGBA16F, a transient (motionImageDesc)
    // With DebugViewSettings::primarySurfaceReplacement, the replaced pixels' views (replacementBufferDesc); else
    // unset.
    graph::BufferRef replacements;
};

class SceneViews {
public:
    static Result<SceneViews> create(rhi::PipelineLibrary& pipelines);

    // The hit buffer's description for an extent: 16 bytes per pixel.
    static rhi::BufferDesc hitBufferDesc(VkExtent2D extent);
    // The replacement records' description: 32 bytes per pixel (core.Replacement).
    static rhi::BufferDesc replacementBufferDesc(VkExtent2D extent);
    // The motion vectors' description: RGBA16F, pixels from this frame to the last in RG; in B, the curved mirrors'
    // correction to them, in pixels (passes.PrimaryRays, decision 0133); A unused.
    static rhi::ImageDesc motionImageDesc(VkExtent2D extent);
    // The heatmap's source image (the albedo view), kept as a history image.
    static rhi::ImageDesc heatmapSourceDesc(VkExtent2D extent);

    // The whole scene view for a frame: primary rays into the "primary hits" history buffer and a motion vector
    // image, then the selected view into `output` (a storage image of the frame's extent). The heatmap renders the
    // albedo view into the "heatmap source" history image first.
    SceneFrameResources declareFrame(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                     const SceneFrame& frame, const DebugViewSettings& settings,
                                     graph::ImageRef output) const;

    // Traces one ray per pixel (through `frame.jitter`) into `hits` (written whole) and its motion vector into
    // `motion`. Alpha tests read the ray cone's LOD, or mip 0 without `textureFiltering` (as the reference).
    // With `replacement.mirrors` above 0, mirrors are replaced by what they reflect (passes.PrimaryRays).
    void declarePrimaryRays(graph::RenderGraph& graph, const scene::SceneBindings& scene, const SceneFrame& frame,
                            graph::BufferRef hits, graph::ImageRef motion, bool textureFiltering = true,
                            const MirrorReplacement& replacement = {}) const;

    // Writes one view of `hits` to `output`, a storage image of the same extent. Not the heatmap.
    void declareDebugView(graph::RenderGraph& graph, const scene::SceneBindings& scene, const Camera& camera,
                          VkExtent2D extent, graph::BufferRef hits, graph::ImageRef motion, graph::ImageRef output,
                          const DebugViewSettings& settings) const;

    // Warps `source.previous` by the motion vectors and writes the heatmap of its difference from `source.current`
    // to `output`, checking every pixel with the shared validity function against `hits.previous`.
    void declareMotionHeatmap(graph::RenderGraph& graph, const scene::SceneBindings& scene, const SceneFrame& frame,
                              const graph::HistoryBuffer& hits, graph::ImageRef motion,
                              const graph::HistoryImage& source, graph::ImageRef output) const;

private:
    rhi::PipelineHandle m_primaryRays;
    rhi::PipelineHandle m_primaryRaysGlass; // the entry point withGlass, for scenes with glass (SceneBindings::glass)
    rhi::PipelineHandle m_debugView;
    rhi::PipelineHandle m_motionHeatmap;
};

} // namespace vcpt::renderer
