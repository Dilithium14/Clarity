#ifndef VCPT_SHARED_DENOISE_CONSTANTS_H
#define VCPT_SHARED_DENOISE_CONSTANTS_H

// The denoiser's constants (the design notes), shared by its passes and the host. Macros
// only, so a module can include it beside an import of passes.RestirCommon without declaring a type twice.

// passes.SpatialFilter's filterStep (shared::GpuDenoise) for the history fix's gather (10c), before the filter's step
// 0, which applies it.
#define VCPT_HISTORY_FIX_GATHER 1000U

// The history caps on still frames with still-scene accumulation (shared::GpuDenoise::still): far past any view held
// still, so the histories keep converging (a frame's weight 1 / (n + 1)).
#define VCPT_STILL_HISTORY 65536U

// shared::GpuDenoise::replacedFlags, for pixels seen through curved mirrors (the motion image's VCPT_MOTION_CURVED;
// the design notes). The adaptive firefly clamp's neighbor reference is its ring's brightest
// pixel instead of the ring's mean (decision 0217).
#define VCPT_DENOISE_CURVED_RING_MAX 1U
// On a still frame (the camera and the scene unchanged), a pixel whose shared reprojection failed keeps its own
// history in place (opt-in, the design notes: it darkened the highlights it steadied).
#define VCPT_DENOISE_CURVED_STILL_HISTORY 2U

#endif
