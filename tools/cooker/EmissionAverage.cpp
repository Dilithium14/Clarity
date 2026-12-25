#include "cooker/EmissionAverage.h"

#include "core/Assert.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace vcpt::tools {

namespace {

using Double2 = Vector<double, 2>;
using Double3 = Vector<double, 3>;

// A convex polygon in texel space. A triangle clipped by a texel's four sides has at most seven corners.
struct Polygon {
    std::array<Double2, 8> points{};
    size_t count = 0;

    void push(const Double2& point) {
        VCPT_ASSERT(count < points.size());
        points[count++] = point;
    }
};

// The part of `polygon` on one side of an axis-aligned line: where coordinate `axis` is at least `bound` (sign 1) or at
// most `bound` (sign -1). Source: Sutherland and Hodgman, "Reentrant Polygon Clipping", CACM 17(1), 1974.
Polygon clip(const Polygon& polygon, size_t axis, double bound, double sign) {
    Polygon kept;
    for (size_t i = 0; i < polygon.count; ++i) {
        const Double2& a = polygon.points[i];
        const Double2& b = polygon.points[(i + 1) % polygon.count];
        const double da = sign * (a[axis] - bound);
        const double db = sign * (b[axis] - bound);
        if (da >= 0.0) {
            kept.push(a);
        }
        if ((da >= 0.0) != (db >= 0.0)) {
            Double2 crossing = a + ((b - a) * (da / (da - db)));
            crossing[axis] = bound; // exactly on the line, whatever the division rounded to
            kept.push(crossing);
        }
    }
    return kept;
}

// The shoelace formula.
double area(const Polygon& polygon) {
    double twice = 0.0;
    for (size_t i = 0; i < polygon.count; ++i) {
        const Double2& a = polygon.points[i];
        const Double2& b = polygon.points[(i + 1) % polygon.count];
        twice += (a.x * b.y) - (b.x * a.y);
    }
    return 0.5 * std::abs(twice);
}

// The texel index along one axis of `size` texels, wrapped as the sampler's repeat mode wraps.
size_t wrap(double coordinate, uint32_t size) {
    const double extent = size;
    const double wrapped = coordinate - (std::floor(coordinate / extent) * extent);
    return std::min(static_cast<size_t>(std::max(wrapped, 0.0)), size_t{size} - 1);
}

const float3& texel(const LinearImage& image, double x, double y) {
    return image.texels[(wrap(y, image.height) * image.width) + wrap(x, image.width)];
}

float3 toFloat3(const Double3& sum, double weight) {
    return float3{static_cast<float>(sum.x / weight), static_cast<float>(sum.y / weight),
                  static_cast<float>(sum.z / weight)};
}

float3 imageAverage(const LinearImage& image) {
    Double3 sum;
    for (const float3& value : image.texels) {
        sum += Double3{value.x, value.y, value.z};
    }
    return toFloat3(sum, static_cast<double>(image.texels.size()));
}

// A Monte Carlo estimate of the area average: the nearest texels at kSampledPoints uniform points of the triangle, by
// Turk's square root map (Turk, "Generating Random Points in Triangles", Graphics Gems, 1990; pbrt-v4's
// SampleUniformTriangle), from a fixed SplitMix64 stream (Steele, Lea and Flood, "Fast Splittable Pseudorandom Number
// Generators", OOPSLA 2014), so cooking stays deterministic. Random rather than a regular grid: a triangle spanning
// many repeats of the image would alias a grid with the image's period. It stays defined when the UVs are collinear.
float3 sampledAverage(const LinearImage& image, const std::array<Double2, 3>& corners) {
    constexpr uint32_t kSampledPoints = 1U << 18;
    uint64_t state = 0x5EED5EED5EED5EEDULL;
    const auto uniform = [&state] {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return static_cast<double>((z ^ (z >> 31U)) >> 11U) * 0x1p-53;
    };
    Double3 sum;
    for (uint32_t i = 0; i < kSampledPoints; ++i) {
        const double s = std::sqrt(uniform());
        const double t = uniform();
        const Double2 point =
            corners[0] + ((corners[1] - corners[0]) * (s * (1.0 - t))) + ((corners[2] - corners[0]) * (s * t));
        const float3& value = texel(image, point.x, point.y);
        sum += Double3{value.x, value.y, value.z};
    }
    return toFloat3(sum, kSampledPoints);
}

} // namespace

float3 averageOverUvTriangle(const LinearImage& image, const std::array<float2, 3>& uvs) {
    VCPT_ASSERT(image.width > 0 && image.height > 0 && image.texels.size() == size_t{image.width} * image.height);
    std::array<Double2, 3> corners{};
    for (size_t k = 0; k < 3; ++k) {
        corners[k] = Double2{double{uvs[k].x} * image.width, double{uvs[k].y} * image.height};
        if (!std::isfinite(corners[k].x) || !std::isfinite(corners[k].y)) {
            return imageAverage(image);
        }
    }
    const Double2 lo = min(min(corners[0], corners[1]), corners[2]);
    const Double2 hi = max(max(corners[0], corners[1]), corners[2]);
    const Double2 first{std::floor(lo.x), std::floor(lo.y)};
    const Double2 last{std::ceil(hi.x), std::ceil(hi.y)};
    const Double2 edge1 = corners[1] - corners[0];
    const Double2 edge2 = corners[2] - corners[0];
    const double triangleArea = 0.5 * std::abs((edge1.x * edge2.y) - (edge1.y * edge2.x));
    // Below a millionth of a texel, the clipped areas are mostly rounding; far from the origin, texel coordinates stop
    // being exact integers in a double.
    constexpr double kFar = 0x1p40;
    if (!(triangleArea > 1e-6) || (last.x - first.x) * (last.y - first.y) > static_cast<double>(kMaxCoveredTexels) ||
        std::max({-first.x, -first.y, last.x, last.y}) > kFar) {
        return sampledAverage(image, corners);
    }

    Polygon triangle;
    for (const Double2& corner : corners) {
        triangle.push(corner);
    }
    Double3 sum;
    double covered = 0.0;
    // Row by row: clip to the row's strip once, then each texel of the strip to the strip's extent.
    for (auto row = static_cast<int64_t>(first.y); row < static_cast<int64_t>(last.y); ++row) {
        const auto y = static_cast<double>(row);
        const Polygon strip = clip(clip(triangle, 1, y, 1.0), 1, y + 1.0, -1.0);
        if (strip.count < 3) {
            continue;
        }
        double stripLo = strip.points[0].x;
        double stripHi = strip.points[0].x;
        for (size_t k = 1; k < strip.count; ++k) {
            stripLo = std::min(stripLo, strip.points[k].x);
            stripHi = std::max(stripHi, strip.points[k].x);
        }
        for (auto column = static_cast<int64_t>(std::floor(stripLo)); column < static_cast<int64_t>(std::ceil(stripHi));
             ++column) {
            const auto x = static_cast<double>(column);
            const double weight = area(clip(clip(strip, 0, x, 1.0), 0, x + 1.0, -1.0));
            if (weight > 0.0) {
                const float3& value = texel(image, x, y);
                sum += Double3{value.x, value.y, value.z} * weight;
                covered += weight;
            }
        }
    }
    if (!(covered > 0.0)) {
        return sampledAverage(image, corners);
    }
    return toFloat3(sum, covered);
}

} // namespace vcpt::tools
