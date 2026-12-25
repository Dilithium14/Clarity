#ifndef VCPT_SHARED_POST_CONSTANTS_H
#define VCPT_SHARED_POST_CONSTANTS_H

// The post passes' constants (shared/Post.h's parameter structs use them), without structs, so core.Exposure can
// include them while the passes declare the structs (a module that imports one declaring them can't declare them too).

// PostParams::toneMapper (renderer::ToneMapper mirrors these).
#define VCPT_TONE_MAPPER_GT7 0U
#define VCPT_TONE_MAPPER_AGX 1U
#define VCPT_TONE_MAPPER_PBR_NEUTRAL 2U
#define VCPT_TONE_MAPPER_CLAMP 3U

// ExposureAdaptParams::key (renderer::ExposureKey mirrors these): where the metered average luminance is exposed to.
#define VCPT_EXPOSURE_KEY_CAMERA 0U   // where a camera's reflected-light meter puts it, saturation at paper white
#define VCPT_EXPOSURE_KEY_KRAWCZYK 1U // that shifted by Krawczyk et al.'s adaptive key (2005)

// The histogram's bins: log2 of a 16 x 16 tile's mean luminance in cd/m², from VCPT_EXPOSURE_HISTOGRAM_MIN_LOG2 to
// _MAX_LOG2 (about 0.001 to 4 million cd/m²), a quarter stop each. Darker tiles fall in the first bin, brighter in the
// last; black tiles aren't counted.
#define VCPT_EXPOSURE_HISTOGRAM_BINS 128U
// After the counts, each bin sums its tiles' positions within it, in 1/VCPT_EXPOSURE_POSITION_SCALE of a bin, so the
// meter isn't quantized to bin centers (a quarter stop). Each tile adds at most 1023, so even 8K's 130,000 tiles in one
// bin can't wrap.
#define VCPT_EXPOSURE_POSITION_SCALE 1024U
#define VCPT_EXPOSURE_HISTOGRAM_MIN_LOG2 (-10.0)
#define VCPT_EXPOSURE_HISTOGRAM_MAX_LOG2 22.0

// GT7's SDR paper white, 250 cd/m², in exposed frame buffer units (1.0 = 100 cd/m²). Auto-exposure puts a camera's
// saturation there, and the comparison tone mappers take their white from it.
#define VCPT_PAPER_WHITE 2.5

#endif
