#pragma once

// Each textured emitter triangle's average emission, for its light selection power (plan: Emissive triangle lighting ›
// Emitter records, the power estimate; the design notes, "Textured emitters").

#include "cooker/TextureCooking.h"
#include "core/Math.h"

#include <array>
#include <cstdint>

namespace vcpt::tools {

// Past this many texels in a triangle's UV bounds, averageOverUvTriangle samples points rather than clipping texels.
constexpr uint64_t kMaxCoveredTexels = uint64_t{1} << 24;

// The image's average over a triangle given by its three UVs: each mip 0 texel weighted by the area of the triangle it
// covers, wrapping as the engine's sampler does (always repeat). Texels are boxes here; the sampler's bilinear filter
// differs from that only within half a texel of the footprint's edges, which a selection weight can ignore.
// A triangle with no area in UV space is averaged over random points instead (its UVs still vary along a line), and so
// is one whose UV bounds hold more than kMaxCoveredTexels texels (many repeats): a Monte Carlo estimate, within about
// 0.2% of the texels' spread. Non-finite UVs give the whole image's average.
float3 averageOverUvTriangle(const LinearImage& image, const std::array<float2, 3>& uvs);

} // namespace vcpt::tools
