#ifndef VCPT_SHARED_DEBUG_STRUCTS_H
#define VCPT_SHARED_DEBUG_STRUCTS_H

// Parameter structs of the debug passes in shaders/debug/.

#include "shared/Prelude.h"

VCPT_SHARED_BEGIN

// debug.TestPattern: the M1 frame's content until M2's primary rays replace it.
struct TestPatternParams {
    uint32_t image; // storage image slot of the display image
    uint2 size;
    float timeSeconds; // drives the color cycle and the checker scroll
};

VCPT_SHARED_END

#ifndef __SLANG__

namespace vcpt::shared {

static_assert(sizeof(TestPatternParams) == 16);

inline constexpr std::array kTestPatternParamsFields = {
    VCPT_FIELD(TestPatternParams, image),
    VCPT_FIELD(TestPatternParams, size),
    VCPT_FIELD(TestPatternParams, timeSeconds),
};
inline constexpr StructLayout kTestPatternParamsLayout{
    .name = "TestPatternParams",
    .module = "debug.TestPattern",
    .size = sizeof(TestPatternParams),
    .fields = kTestPatternParamsFields,
};

} // namespace vcpt::shared

#endif

#endif
