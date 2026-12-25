#pragma once

// The reference mode (the design notes, "The reference mode" and "Outputs and the component
// split"): passes.Reference adds one path per pixel per frame into three persistent RGBA32F running means (emission,
// direct, indirect), reset whenever anything that changes the image changes; passes.ReferenceDisplay shows them.

#include "core/Error.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "renderer/LayeredPipeline.h"
#include "renderer/SceneViews.h"
#include "rhi/PipelineLibrary.h"
#include "scene/GpuScene.h"
#include "shared/BsdfTables.h"

#include <array>
#include <cstdint>
#include <optional>

namespace vcpt::renderer {

// What the display shows, in the order of shared/Reference.h's VCPT_COMPONENT_*.
enum class ReferenceComponent : uint8_t {
    Total,
    Emission,
    Direct,
    Indirect,
};

inline constexpr std::array<const char*, 4> kReferenceComponentNames = {"total", "emission", "direct", "indirect"};

// How paths find emitters, in the order of VCPT_STRATEGY_*. MIS is the reference; light sampling alone and BSDF
// sampling alone converge to the same image and exist to test it.
enum class ReferenceStrategy : uint8_t {
    Mis,
    LightOnly,
    BsdfOnly,
};

// How light sampling chooses an emitter, in the order of VCPT_LIGHT_SELECTION_*: M4's power alias table, or M5's light
// BVH (decision 0024). Both are unbiased; the BVH weighs emitters by where they are and which way they face, and is the
// default (decision 0025: lower error at equal time on every scene measured).
enum class LightSelection : uint8_t {
    Alias,
    Bvh,
};

inline constexpr std::array<const char*, 2> kLightSelectionNames = {"alias", "bvh"};

// How light sampling picks a point on the chosen triangle, in the order of VCPT_TRIANGLE_SAMPLING_*: uniform in area
// (M4's), or uniform in the solid angle it subtends where that is between 3e-4 and 6.22 sr, falling back to area
// outside (M5's, Peters' formulation of Arvo's map, and the default: decision 0026).
enum class TriangleSampling : uint8_t {
    Area,
    SolidAngle,
};

inline constexpr std::array<const char*, 2> kTriangleSamplingNames = {"area", "solid-angle"};

// The plan's bounce cap: 64 scattering vertices, so paths of up to 65 segments (Mitsuba's max_depth 65).
inline constexpr uint32_t kReferenceMaxBounces = 64;
// Burley's shuffled Sobol with 16 direction numbers repeats after 2^16 samples (design note, "Sampling").
inline constexpr uint32_t kReferenceMaxSamples = 1U << 16U;

// Everything that changes the converged image: any change resets the accumulation.
struct ReferenceSettings {
    float3 environment{}; // the debug environment's radiance in stored units; zero is off
    uint32_t maxBounces = kReferenceMaxBounces;
    ReferenceStrategy strategy = ReferenceStrategy::Mis;
    LightSelection lightSelection = LightSelection::Bvh;
    TriangleSampling triangleSampling = TriangleSampling::SolidAngle;
    uint32_t seed = 0; // mixed into every pixel's sample seeds; tests render independent replicates with it
    // Mitsuba 3's conductor model (separable masking, no compensation) for cross-validation renders only (decision
    // 0017): never a quality setting.
    bool validationBsdf = false;
    // Light-only emitters (decision 0100) light through smooth glass at the first rough vertex the camera sees through
    // delta bounces, by manifold next event estimation, as the real-time frame's caustic samples do (decision 0175): no
    // ray finds them, so no other strategy reaches them through glass. Off, glass shadows them completely.
    bool causticLightOnly = true;

    friend bool operator==(const ReferenceSettings&, const ReferenceSettings&) = default;
};

// Which of the means is shown; changing it never resets them. Exposure and tone mapping are the post pass's.
struct ReferenceView {
    ReferenceComponent component = ReferenceComponent::Total;
};

// One frame of the reference mode.
struct ReferenceFrame {
    Camera camera;
    VkExtent2D extent{};
    ReferenceSettings settings;
    uint64_t sceneVersion = 0; // GpuScene::version(): packages, poses and light groups; a change resets
    shared::GpuBsdfTables tables{};
    graph::BufferRef tableBuffer; // the buffer `tables` points into, read by the pass
};

// The three running means, after this frame's sample.
struct ReferenceImages {
    graph::ImageRef emission;
    graph::ImageRef direct;
    graph::ImageRef indirect;
    bool sampled = false; // this frame added a sample (false once the limit is reached)
};

class Reference {
public:
    static Result<Reference> create(rhi::PipelineLibrary& pipelines);

    // An accumulation image's description: RGBA32F, the running mean in RGB.
    static rhi::ImageDesc accumulationDesc(const char* name, VkExtent2D extent);

    // Adds this frame's sample to the means, first resetting them if the camera, extent, scene version or settings
    // changed since the last frame (or reset() was called). Once `sampleLimit` samples are in, adds nothing.
    ReferenceImages declareFrame(graph::RenderGraph& graph, const scene::SceneBindings& scene,
                                 const ReferenceFrame& frame, uint32_t sampleLimit);

    // Writes one component of `images`, or their sum, in stored radiance into `output` (a float storage image), for
    // the post pass.
    void declareDisplay(graph::RenderGraph& graph, const ReferenceImages& images, VkExtent2D extent,
                        const ReferenceView& view, graph::ImageRef output) const;

    // Starts over at the next frame (a new scene, for one).
    void reset() { m_last.reset(); }

    // Samples per pixel in the means.
    uint32_t samples() const { return m_samples; }

private:
    // What the last frame traced: the accumulation continues only while it stays the same.
    struct Key {
        float3x4 viewToWorld;
        float verticalFov = 0.0F;
        uint32_t width = 0;
        uint32_t height = 0;
        ReferenceSettings settings;
        uint64_t sceneVersion = 0;

        friend bool operator==(const Key&, const Key&) = default;
    };

    LayeredPipeline m_trace;
    rhi::PipelineHandle m_display;
    std::optional<Key> m_last;
    uint32_t m_samples = 0;
};

} // namespace vcpt::renderer
