// Histogram auto-exposure (plan: Real-time frame pipeline, pass 13; decisions 0058 and 0059): binning a tile's mean
// luminance, metering the histogram, the exposure that puts the metered luminance where a camera's meter would, and
// adaptation over time.
//
// No scene-specific value enters. The meter averages luminance as a camera's reflected-light meter does, and the
// exposure follows the photographic standard behind decision 0012's formula, with the sensor's saturation at GT7's
// SDR paper white. Krawczyk et al.'s key can shift that with the scene's luminance, so a dim room stays dim.

#include "shared/PostConstants.h"

static const float kExposureBinWidth =
    (VCPT_EXPOSURE_HISTOGRAM_MAX_LOG2 - VCPT_EXPOSURE_HISTOGRAM_MIN_LOG2) / float(VCPT_EXPOSURE_HISTOGRAM_BINS);
static const float kNitsPerStoredUnit = 100.0; // decision 0012
// A reflected-light meter's average over the saturating luminance: (K / S) / (78 / (S q)) = 12.5 / (1.2 * 100), with
// S = 100, K = 12.5, q = 0.65. Source: ISO 2720:1974 (K) and ISO 12232 (saturation-based speed), as in Lagarde and de
// Rousiers, "Moving Frostbite to Physically Based Rendering", SIGGRAPH 2014 course notes (renderer/SceneViews.h).
static const float kCameraMeterShare = 12.5 / 120.0;
static const float kReinhardKey = 0.18; // the conventional key Krawczyk et al.'s adaptive key departs from

// Rec.709 luminance of stored radiance, in cd/m².
public float luminanceNits(float3 radiance) {
    return dot(radiance, float3(0.2126, 0.7152, 0.0722)) * kNitsPerStoredUnit;
}

// Where a luminance in cd/m² falls in the histogram, in bins: its bin is the integer part and its place within the bin
// the fraction, clamped to the histogram's range. Negative for black and non-finite values, which aren't counted.
public float exposureHistogramPosition(float nits) {
    if (!(nits > 0.0) || isinf(nits)) {
        return -1.0;
    }
    const float position = (log2(nits) - VCPT_EXPOSURE_HISTOGRAM_MIN_LOG2) / kExposureBinWidth;
    return clamp(position, 0.0, float(VCPT_EXPOSURE_HISTOGRAM_BINS) - 1.0 / float(VCPT_EXPOSURE_POSITION_SCALE));
}

// A bin's mean log2 luminance, from its tiles' summed positions within it.
float exposureBinMeanLog2(uint* histogram, uint bin) {
    const float count = float(histogram[bin]);
    const float within = count > 0.0 ? float(histogram[VCPT_EXPOSURE_HISTOGRAM_BINS + bin]) /
                                           (count * float(VCPT_EXPOSURE_POSITION_SCALE))
                                     : 0.5;
    return VCPT_EXPOSURE_HISTOGRAM_MIN_LOG2 + (float(bin) + within) * kExposureBinWidth;
}

// The log2 of the histogram's average luminance in cd/m²: the mean luminance of the counted tiles between the `low`
// and `high` shares of the count (darkest first), so a few lamps seen directly or black corners don't move it. An
// arithmetic mean, as a camera's averaging meter reads, which also stays where it is under noise (a log-average of
// noisy values falls far below the scene's light). False when nothing was counted.
public bool meterHistogram(uint* histogram, float low, float high, out float log2Luminance) {
    uint total = 0;
    for (uint i = 0; i < VCPT_EXPOSURE_HISTOGRAM_BINS; ++i) {
        total += histogram[i];
    }
    log2Luminance = 0.0;
    if (total == 0) {
        return false;
    }
    const float lowCount = clamp(low, 0.0, 1.0) * float(total);
    const float highCount = max(clamp(high, 0.0, 1.0) * float(total), lowCount);
    float weight = 0.0;
    float sum = 0.0;
    float below = 0.0;
    uint crossing = VCPT_EXPOSURE_HISTOGRAM_BINS - 1; // the bin holding the `low` share, if the window is empty
    bool crossed = false;
    for (uint i = 0; i < VCPT_EXPOSURE_HISTOGRAM_BINS; ++i) {
        const float count = float(histogram[i]);
        const float overlap = max(min(below + count, highCount) - max(below, lowCount), 0.0);
        weight += overlap;
        sum += overlap * exp2(exposureBinMeanLog2(histogram, i)); // within a quarter stop, mean of logs ~ log of mean
        if (!crossed && below + count >= lowCount && count > 0.0) {
            crossing = i;
            crossed = true;
        }
        below += count;
    }
    log2Luminance = weight > 0.0 ? log2(sum / weight) : exposureBinMeanLog2(histogram, crossing);
    return true;
}

// The share of paper white the metered luminance is exposed to: a camera meter's, or that times Krawczyk et al.'s
// adaptive key over the conventional 0.18, which brightens bright scenes and darkens dim ones as lightness perception
// does.
// Source: Krawczyk, Myszkowski and Seidel, "Lightness Perception in Tone Reproduction for High Dynamic Range Images",
// Eurographics 2005 (key = 1.03 - 2 / (2 + log10(L + 1)), L the scene's average luminance in cd/m²); Reinhard, Stark,
// Shirley and Ferwerda, "Photographic Tone Reproduction for Digital Images", SIGGRAPH 2002 (the key of 0.18).
public float exposedShare(uint key, float log2Luminance) {
    if (key == VCPT_EXPOSURE_KEY_KRAWCZYK) {
        const float a = 1.03 - 2.0 / (2.0 + log10(exp2(log2Luminance) + 1.0));
        return kCameraMeterShare * max(a, 0.0) / kReinhardKey;
    }
    return kCameraMeterShare;
}

// The log2 of the exposure that puts the metered luminance at its share of paper white, `compensation` stops
// brighter. Exposed = stored * exposure; GT7 reads exposed 1.0 as 100 cd/m² and shapes the rest, as a camera's exposure
// sets the sensor and the print's curve does the rest.
public float targetLog2Exposure(uint key, float log2Luminance, float compensation) {
    const float share = max(exposedShare(key, log2Luminance), 1e-4);
    return log2(share * VCPT_PAPER_WHITE) + compensation - (log2Luminance - log2(kNitsPerStoredUnit));
}

// One frame of adaptation toward `target`, exponentially in log2 exposure: slower while the exposure rises (eyes adapt
// to the dark more slowly than to light).
public float adaptLog2Exposure(float current, float target, float deltaSeconds, float darkRate, float lightRate) {
    const float rate = target > current ? darkRate : lightRate;
    const float step = 1.0 - exp(-max(deltaSeconds, 0.0) * max(rate, 0.0));
    return current + (target - current) * step;
}
