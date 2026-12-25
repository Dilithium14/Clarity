#pragma once

// Post (plan: Real-time frame pipeline, pass 13; decisions 0058 and 0059): histogram auto-exposure, then exposure,
// tone mapping and sRGB with dither from stored radiance into the display. The lit real-time view and the reference
// mode both end here, so they're shown alike.
//
// Auto-exposure keeps its state on the GPU, so the display uses this frame's exposure. The host reads a copy back
// kFramesInFlight frames late (FiniteCheck's slots), for the UI and for the real-time frame's exposure-relative
// thresholds (invariant 6), which never need this exact frame's value.

#include "core/Error.h"
#include "graph/RenderGraph.h"
#include "renderer/SceneViews.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace vcpt::renderer {

// shared/Post.h's VCPT_TONE_MAPPER_*.
enum class ToneMapper : uint8_t {
    Gt7, // the default (plan: Tone mapping)
    AgX,
    PbrNeutral,
    Clamp, // exposure and a clamp at paper white only, for comparisons
};

inline constexpr std::array<const char*, 4> kToneMapperNames = {"gt7", "agx", "pbr-neutral", "clamp"};

// shared/Post.h's VCPT_EXPOSURE_KEY_*: where the metered average luminance is exposed to.
enum class ExposureKey : uint8_t {
    Camera,   // where a camera's reflected-light meter puts it (ISO 2720), saturation at GT7's paper white
    Krawczyk, // that shifted by Krawczyk et al.'s adaptive key: brighter in bright scenes, darker in dim ones
};

inline constexpr std::array<const char*, 2> kExposureKeyNames = {"camera", "krawczyk"};

struct PostSettings {
    ToneMapper toneMapper = ToneMapper::Gt7;
    // Auto-exposure by default (decision 0058: no hand-picked exposure per scene). Off, the exposure is `ev100`'s;
    // tests and references use that.
    bool autoExposure = true;
    float ev100 = kNeutralEv100;
    // Auto-exposure's settings (decision 0059).
    // Dilithium's choice after comparing both keys in the app (decision 0059): Krawczyk's adaptive key, 0.75 stops
    // darker.
    float compensation = -0.75F; // stops, as on a camera
    ExposureKey key = ExposureKey::Krawczyk;
    float lowPercentile = 0.05F; // the darkest and brightest counted tiles left out of the meter
    float highPercentile = 0.95F;
    float darkAdaptationRate = 1.75F; // per second, while the exposure rises
    float lightAdaptationRate = 3.0F; // per second, while it falls: eyes adapt to light faster than to the dark
    float minEv100 = -6.0F;           // the adapted exposure's range
    float maxEv100 = 22.0F;
    // The eye's adaptation range, in metered cd/m² (no night vision in a dim room, no full compensation staring into
    // lights): below 5 cd/m², the top of the CIE's mesopic range (CIE 191:2010), the eye is no longer fully
    // light-adapted, so a dimmer view shows dimmer; above 500 cd/m², bright indoor lighting's upper end, a brighter
    // view shows brighter. Within the range the meter adapts as before.
    // The floor is Dilithium's choice in the app: at 5 the room lit only indirectly looked too bright, 14 looked right,
    // and 12 is between them.
    float minAdaptationLuminance = 12.0F;
    float maxAdaptationLuminance = 500.0F;
    // Center-weighted metering: a tile weighs 1 plus this times a Gaussian (σ a fifth of the screen's height) of its
    // distance from the center, where the player looks; 8 gives the center about half the meter, as a camera's
    // center-weighted mode does. 0 meters every tile alike.
    float centerWeight = 8.0F;
    bool dither = true;
};

// What the host last read of auto-exposure (kFramesInFlight frames late).
struct ExposureReading {
    uint64_t frame = 0;            // the frame that wrote it (rhi::Frame::number)
    float ev100 = 0.0F;            // the applied exposure, as EV100 (decision 0012's formula)
    float meteredLuminance = 0.0F; // the meter's average, cd/m²
    float targetEv100 = 0.0F;
};

class Post {
public:
    static Result<Post> create(const rhi::ResourceManager& resources, rhi::PipelineLibrary& pipelines);

    // Declares the frame's post into `display` (RGBA8) from `radiance` (a float storage image of stored radiance,
    // both of `extent`). `deltaSeconds` drives adaptation; `reset` jumps to the target (a cut, a new scene, a mode
    // change). Call once a frame with the frame's scheduler slot; frames that skip it keep their slots' readings.
    void declare(graph::RenderGraph& graph, const rhi::Frame& frame, graph::ImageRef radiance, graph::ImageRef display,
                 VkExtent2D extent, const PostSettings& settings, float deltaSeconds, bool reset);

    // The latest reading of auto-exposure, if one has arrived.
    std::optional<ExposureReading> reading() const { return m_reading; }

    // Reads every frame still unread, oldest first, and returns their readings. Call once the GPU is idle (tests).
    std::vector<ExposureReading> drain();

    // The exposure-relative thresholds' EV100 this frame: manual, or the latest reading (the manual value until the
    // first arrives).
    float thresholdEv100(const PostSettings& settings) const;

private:
    struct Slot {
        const rhi::Buffer* buffer = nullptr; // a persistent graph buffer in readback memory
        uint64_t frame = 0;
        bool pending = false;
    };

    void readSlot(Slot& slot);

    rhi::PipelineHandle m_histogram;
    rhi::PipelineHandle m_adapt;
    rhi::PipelineHandle m_post;
    std::array<Slot, rhi::kFramesInFlight> m_slots{};
    std::optional<ExposureReading> m_reading;
    const rhi::ResourceManager* m_resources = nullptr;
    bool m_autoLastFrame = false; // whether the state holds last frame's exposure
    // The dither's frame, counted here rather than taken from the scheduler: how many frames the app's loading screen
    // drew before the first varies from run to run.
    uint32_t m_ditherFrame = 0;
};

} // namespace vcpt::renderer
