// The wrapper around ltc-sheen's fitted table (README.md): declares the names the unmodified upstream file defines, then
// includes it. Not upstream code.
#include "vcpt_sheen_ltc_table.h"

#include <cstddef>
#include <span>

namespace {

struct Vector3f {
    float x;
    float y;
    float z;
    Vector3f() = default;
    constexpr Vector3f(double a, double b, double c)
        : x(static_cast<float>(a))
        , y(static_cast<float>(b))
        , z(static_cast<float>(c)) {}
};

struct SheenLTC {
    static const Vector3f _ltcParamTableVolume[32][32];
};

#include "ltc_table_sheen_volume.cpp"

static_assert(sizeof(Vector3f) == 3 * sizeof(float));

} // namespace

namespace vcpt::ltc_sheen {

std::span<const float> volumeTable() {
    return {&SheenLTC::_ltcParamTableVolume[0][0].x, kResolution * kResolution * 3};
}

} // namespace vcpt::ltc_sheen
