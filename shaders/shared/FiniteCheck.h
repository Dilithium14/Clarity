#ifndef VCPT_SHARED_FINITE_CHECK_H
#define VCPT_SHARED_FINITE_CHECK_H

// The NaN and Inf check (plan: Code soundness rules, "No NaN escapes"; Debugging): passes.FiniteCheck scans an image a
// pass just wrote and records the first non-finite pixel it finds.

#include "shared/Prelude.h"

VCPT_SHARED_BEGIN

// One frame's findings, cleared at the start of the frame. The first check (in pass order) to find a non-finite pixel
// claims `check` and writes one of its pixels; every check counts its bad pixels.
struct GpuFiniteReport {
    uint32_t check;     // 1 + the index of the check that found one, or 0 for none
    uint32_t x;         // the pixel
    uint32_t y;
    uint32_t badPixels; // over every check of the frame
    float4 value;       // the pixel's value
};

struct FiniteCheckParams {
    VCPT_PTR(GpuFiniteReport) report;
    uint2 size;
    uint32_t image; // storage image slot
    uint32_t check; // this check's index within the frame
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(GpuFiniteReport) == 32);
static_assert(sizeof(FiniteCheckParams) == 24);

inline constexpr std::array kGpuFiniteReportFields = {
    VCPT_FIELD(GpuFiniteReport, check),     VCPT_FIELD(GpuFiniteReport, x),     VCPT_FIELD(GpuFiniteReport, y),
    VCPT_FIELD(GpuFiniteReport, badPixels), VCPT_FIELD(GpuFiniteReport, value),
};
inline constexpr StructLayout kGpuFiniteReportLayout{
    .name = "GpuFiniteReport",
    .module = "passes.FiniteCheck",
    .size = sizeof(GpuFiniteReport),
    .fields = kGpuFiniteReportFields,
};

inline constexpr std::array kFiniteCheckParamsFields = {
    VCPT_FIELD(FiniteCheckParams, report),
    VCPT_FIELD(FiniteCheckParams, size),
    VCPT_FIELD(FiniteCheckParams, image),
    VCPT_FIELD(FiniteCheckParams, check),
};
inline constexpr StructLayout kFiniteCheckParamsLayout{
    .name = "FiniteCheckParams",
    .module = "passes.FiniteCheck",
    .size = sizeof(FiniteCheckParams),
    .fields = kFiniteCheckParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
