// The wrapper around ltc-sheen's fitted table (README.md): Zeltner, Burley and Chiang 2022, "Practical
// Multiple-Scattering Sheen Using Linearly Transformed Cosines", the fit to the SGGX fiber volume. Not upstream code.
#pragma once

#include <cstddef>
#include <span>

namespace vcpt::ltc_sheen {

// Nodes per axis: α (the sheen roughness, rows) and cos θo (columns), each from 0 to 1.
inline constexpr std::size_t kResolution = 32;

// kResolution × kResolution entries of (a, b, R), row-major by α: the LTC's inverse matrix [[a, 0, b], [0, a, 0],
// [0, 0, 1]] and the layer's albedo R. 3072 floats.
std::span<const float> volumeTable();

} // namespace vcpt::ltc_sheen
