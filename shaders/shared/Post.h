#ifndef VCPT_SHARED_POST_H
#define VCPT_SHARED_POST_H

// Parameter structs of the post passes (plan: Real-time frame pipeline, pass 13; decisions 0058 and 0059):
// passes.ExposureHistogram and passes.ExposureAdapt (histogram auto-exposure), and passes.Post (exposure, tone
// mapping, sRGB with dither, into the display).

#include "shared/PostConstants.h"
#include "shared/Prelude.h"

VCPT_SHARED_BEGIN

// The auto-exposure state, persistent across frames (passes.ExposureAdapt writes it; passes.Post reads it). The host
// reads a copy kFramesInFlight frames late, for the UI and the frame's exposure-relative thresholds.
struct GpuExposureState {
    float exposure;            // stored radiance to exposed, applied by passes.Post
    float log2Exposure;        // the adapted exposure's log2, which adaptation moves
    float meteredLog2Luminance; // the metered average luminance's log2, in cd/m²
    float targetLog2Exposure;  // where adaptation is heading
};

struct ExposureHistogramParams {
    VCPT_PTR(uint32_t) histogram; // VCPT_EXPOSURE_HISTOGRAM_BINS tile counts, then as many position sums; cleared
    uint2 size;
    uint32_t radiance; // storage image slot: stored radiance (1.0 = 100 cd/m²)
    // A tile weighs 1 plus this times a Gaussian of its distance from the screen's center (passes.ExposureHistogram's
    // center weighting; 0: every tile alike)
    float centerWeight;
};

struct ExposureAdaptParams {
    VCPT_PTR(uint32_t) histogram;
    VCPT_PTR(GpuExposureState) state;
    float lowPercentile;  // the darkest share of counted pixels left out of the average
    float highPercentile; // the share below which pixels are counted (the brightest 1 - high left out)
    float compensation;   // in stops, added to the target
    float deltaSeconds;   // since last frame, for adaptation
    float darkAdaptationRate;  // per second, while the exposure rises (the scene got darker)
    float lightAdaptationRate; // per second, while it falls (the scene got brighter)
    float minLog2Exposure;     // the adapted exposure's range, from the EV100 limits
    float maxLog2Exposure;
    uint32_t key;   // VCPT_EXPOSURE_KEY_*
    uint32_t reset; // 1: jump to the target (the first frame, a cut, a new scene)
    // The eye's adaptation range (passes.ExposureAdapt): the metered luminance is clamped to it, log2 cd/m², so a scene
    // dimmer or brighter than the range shows dimmer or brighter instead of being compensated
    float minAdaptationLog2Luminance;
    float maxAdaptationLog2Luminance;
};

struct PostParams {
    VCPT_PTR(GpuExposureState) state; // read when `autoExposure` is 1
    uint2 size;
    uint32_t radiance;    // storage image slot: stored radiance
    uint32_t output;      // storage image slot: the display (RGBA8, sRGB-encoded)
    uint32_t toneMapper;  // VCPT_TONE_MAPPER_*
    uint32_t autoExposure;
    float manualExposure; // 100 / (1.2 * 2^EV100), when `autoExposure` is 0
    uint32_t dither;      // 1: triangular dither of one 8-bit step before quantizing
    uint32_t frameIndex;  // seeds the dither
    uint32_t pad0;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(GpuExposureState) == 16);
static_assert(sizeof(ExposureHistogramParams) == 24);
static_assert(sizeof(ExposureAdaptParams) == 64);
static_assert(sizeof(PostParams) == 48);

inline constexpr std::array kGpuExposureStateFields = {
    VCPT_FIELD(GpuExposureState, exposure),
    VCPT_FIELD(GpuExposureState, log2Exposure),
    VCPT_FIELD(GpuExposureState, meteredLog2Luminance),
    VCPT_FIELD(GpuExposureState, targetLog2Exposure),
};
inline constexpr StructLayout kGpuExposureStateLayout{
    .name = "GpuExposureState",
    .module = "passes.ExposureAdapt",
    .size = sizeof(GpuExposureState),
    .fields = kGpuExposureStateFields,
};

inline constexpr std::array kExposureHistogramParamsFields = {
    VCPT_FIELD(ExposureHistogramParams, histogram),
    VCPT_FIELD(ExposureHistogramParams, size),
    VCPT_FIELD(ExposureHistogramParams, radiance),
    VCPT_FIELD(ExposureHistogramParams, centerWeight),
};
inline constexpr StructLayout kExposureHistogramParamsLayout{
    .name = "ExposureHistogramParams",
    .module = "passes.ExposureHistogram",
    .size = sizeof(ExposureHistogramParams),
    .fields = kExposureHistogramParamsFields,
};

inline constexpr std::array kExposureAdaptParamsFields = {
    VCPT_FIELD(ExposureAdaptParams, histogram),
    VCPT_FIELD(ExposureAdaptParams, state),
    VCPT_FIELD(ExposureAdaptParams, lowPercentile),
    VCPT_FIELD(ExposureAdaptParams, highPercentile),
    VCPT_FIELD(ExposureAdaptParams, compensation),
    VCPT_FIELD(ExposureAdaptParams, deltaSeconds),
    VCPT_FIELD(ExposureAdaptParams, darkAdaptationRate),
    VCPT_FIELD(ExposureAdaptParams, lightAdaptationRate),
    VCPT_FIELD(ExposureAdaptParams, minLog2Exposure),
    VCPT_FIELD(ExposureAdaptParams, maxLog2Exposure),
    VCPT_FIELD(ExposureAdaptParams, key),
    VCPT_FIELD(ExposureAdaptParams, reset),
    VCPT_FIELD(ExposureAdaptParams, minAdaptationLog2Luminance),
    VCPT_FIELD(ExposureAdaptParams, maxAdaptationLog2Luminance),
};
inline constexpr StructLayout kExposureAdaptParamsLayout{
    .name = "ExposureAdaptParams",
    .module = "passes.ExposureAdapt",
    .size = sizeof(ExposureAdaptParams),
    .fields = kExposureAdaptParamsFields,
};

inline constexpr std::array kPostParamsFields = {
    VCPT_FIELD(PostParams, state),        VCPT_FIELD(PostParams, size),
    VCPT_FIELD(PostParams, radiance),     VCPT_FIELD(PostParams, output),
    VCPT_FIELD(PostParams, toneMapper),   VCPT_FIELD(PostParams, autoExposure),
    VCPT_FIELD(PostParams, manualExposure), VCPT_FIELD(PostParams, dither),
    VCPT_FIELD(PostParams, frameIndex),   VCPT_FIELD(PostParams, pad0),
};
inline constexpr StructLayout kPostParamsLayout{
    .name = "PostParams",
    .module = "passes.Post",
    .size = sizeof(PostParams),
    .fields = kPostParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
