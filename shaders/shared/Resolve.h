#ifndef VCPT_SHARED_RESOLVE_H
#define VCPT_SHARED_RESOLVE_H

// The final resolve's parameters (plan: Real-time frame pipeline, pass 12; passes.FinalResolve; M8 step 8).

#include "shared/Prelude.h"

// ResolveParams::flags: each part of the resolve, behind a switch (plan rules: every bias-introducing technique gets
// one).
#define VCPT_RESOLVE_CLIP 1u          // variance clipping in YCoCg (else the history is taken as it is)
#define VCPT_RESOLVE_KARIS 2u         // blend weights under 1 / (1 + luminance x exposure)
#define VCPT_RESOLVE_CLOSEST_DEPTH 4u // the nearest surface's motion in the 3 x 3 neighborhood (else the pixel's own)
#define VCPT_RESOLVE_CATMULL_ROM 8u   // Catmull-Rom history reads (else bilinear)
#define VCPT_RESOLVE_NEIGHBORHOOD_VALIDITY 16u // any valid pixel in the 3 x 3 neighborhood keeps the history
#define VCPT_RESOLVE_EDGE_HISTORY 32u          // geometric edges keep the history's share in motion
#define VCPT_RESOLVE_STILL_HISTORY 64u         // a still frame keeps every pixel's history in place (nothing moved)
// Replaced pixels (primary surface replacement) with no valid pixel in their 3 x 3 neighborhood take the history of the
// nearest valid pixel within 3 pixels, its motion and footprint quality
#define VCPT_RESOLVE_REPLACED_SEARCH 128u
#define VCPT_RESOLVE_REPLACED_BOX 256u // replaced pixels clip to the 5 x 5 neighborhood's box (else the 3 x 3's)
// Replaced pixels trust their history less as the curved mirrors' correction to their motion grows (the motion image's
// third channel): a larger current share, and past a quarter pixel neither the search, the 5 x 5 box nor the Karis
// weights (decision 0133)
#define VCPT_RESOLVE_CURVED_CORRECTION 512u
// Pixels in the reactive mask (the motion image's fourth channel, VCPT_MOTION_REACTIVE: the primary ray met a surface
// of stochastic opacity) blend without the Karis weights (M10 step 4, decision 0191)
#define VCPT_RESOLVE_REACTIVE 1024u
// Pixels in the reactive mask take their history along their own motion, not the 3 x 3's nearest surface's (M10 step 4,
// stage 2): behind a sheer curtain the nearest surface is the curtain's, so the room seen through it took its history
// from where the curtain had been
#define VCPT_RESOLVE_REACTIVE_OWN_MOTION 2048u

VCPT_SHARED_BEGIN

struct ResolveParams {
    VCPT_PTR(uint4) hits;            // this frame's primary hit records, for the nearest surface
    VCPT_PTR(uint32_t) reprojection; // the shared reprojection's packed results (core.Reprojection)
    uint2 size;
    uint32_t input;           // storage image slot: the remodulated radiance (stored units)
    uint32_t motion;          // storage image slot: motion vectors (RGBA16F, pixels; the curved correction in B,
                              // VCPT_MOTION_* flags in A)
    uint32_t previousHistory; // storage image slot: last frame's resolved radiance (RGBA32F), length in alpha
    uint32_t history;         // storage image slot: this frame's, written; also the lit view's radiance, for post
    uint32_t historyValid;    // 0: the first frame, a cut, a resize (SceneFrame::historyValid)
    uint32_t flags;           // VCPT_RESOLVE_*
    uint32_t historyCap;      // the current frame's share never falls below 1 / historyCap
    float clipGamma;          // the variance box's half width, in standard deviations
    float exposure;           // stored radiance to display, for the Karis weights (invariant 6)
    // The current frame's share rises toward `motionShare` as the surface moves toward `motionPixels` a frame (0: off):
    // resampling a moving history each frame softens it.
    float motionPixels;
    float motionShare;
    uint32_t pad0;
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(ResolveParams) == 72);

inline constexpr std::array kResolveParamsFields = {
    VCPT_FIELD(ResolveParams, hits),         VCPT_FIELD(ResolveParams, reprojection),
    VCPT_FIELD(ResolveParams, size),         VCPT_FIELD(ResolveParams, input),
    VCPT_FIELD(ResolveParams, motion),       VCPT_FIELD(ResolveParams, previousHistory),
    VCPT_FIELD(ResolveParams, history),      VCPT_FIELD(ResolveParams, historyValid),
    VCPT_FIELD(ResolveParams, flags),        VCPT_FIELD(ResolveParams, historyCap),
    VCPT_FIELD(ResolveParams, clipGamma),    VCPT_FIELD(ResolveParams, exposure),
    VCPT_FIELD(ResolveParams, motionPixels), VCPT_FIELD(ResolveParams, motionShare),
    VCPT_FIELD(ResolveParams, pad0),
};
inline constexpr StructLayout kResolveParamsLayout{
    .name = "ResolveParams",
    .module = "passes.FinalResolve",
    .size = sizeof(ResolveParams),
    .fields = kResolveParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
