#ifndef VCPT_SHARED_REPROJECTION_CONSTANTS_H
#define VCPT_SHARED_REPROJECTION_CONSTANTS_H

// The shared reprojection result's packing (core.Reprojection's packReprojection; one uint per pixel), shared by the
// shaders and the host's readers. Macros only, so core.Reprojection can include it without declaring a type twice.
// Bit 31: valid. Bits 0 to 12 and 13 to 25: last frame's pixel, x and y (images up to 8191 pixels a side). Bits 26 to
// 30: the footprint quality, in 31sts (core.Reprojection's footprintQuality).
#define VCPT_REPROJECTION_VALID 0x80000000U
#define VCPT_REPROJECTION_COORDINATE_MASK 0x1FFFU
#define VCPT_REPROJECTION_Y_SHIFT 13U
#define VCPT_REPROJECTION_QUALITY_SHIFT 26U
#define VCPT_REPROJECTION_QUALITY_MASK 0x1FU

// The motion image's fourth channel (the primary ray pass's, RGBA16F) holds flags, as a small whole number.
#define VCPT_MOTION_CURVED 1U   // seen through curved mirrors (primary surface replacement)
#define VCPT_MOTION_REACTIVE 2U // the reactive mask: the camera's ray met a surface of stochastic opacity (decision 0191)

#endif
