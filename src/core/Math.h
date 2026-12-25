#pragma once

// Host-side vectors and matrices, named like Slang's so shared host/shader structs read the same on both sides
// (decision 0005). Every type is a plain aggregate of 4-byte scalars, so its C++ layout equals Slang's scalar layout.
//
// Matrices use column vectors with row-major storage: mul(M, v) transforms v, M[i] is row i, and an affine matrix
// keeps its translation in the last column (M[0].w, M[1].w, M[2].w). Shaders compile with -matrix-layout-row-major,
// so a matrix uploads as is, and float3x4 is bit-identical to VkTransformMatrixKHR.

#include "core/Assert.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>

namespace vcpt {

template <typename T, size_t N>
struct Vector;

template <typename T>
struct Vector<T, 2> {
    T x{};
    T y{};

    constexpr T& operator[](size_t index) {
        VCPT_ASSERT(index < 2);
        return index == 0 ? x : y;
    }
    constexpr const T& operator[](size_t index) const {
        VCPT_ASSERT(index < 2);
        return index == 0 ? x : y;
    }
    friend constexpr bool operator==(const Vector&, const Vector&) = default;
};

template <typename T>
struct Vector<T, 3> {
    T x{};
    T y{};
    T z{};

    constexpr T& operator[](size_t index) {
        VCPT_ASSERT(index < 3);
        return index == 0 ? x : (index == 1 ? y : z);
    }
    constexpr const T& operator[](size_t index) const {
        VCPT_ASSERT(index < 3);
        return index == 0 ? x : (index == 1 ? y : z);
    }
    friend constexpr bool operator==(const Vector&, const Vector&) = default;
};

template <typename T>
struct Vector<T, 4> {
    T x{};
    T y{};
    T z{};
    T w{};

    constexpr T& operator[](size_t index) {
        VCPT_ASSERT(index < 4);
        return index == 0 ? x : (index == 1 ? y : (index == 2 ? z : w));
    }
    constexpr const T& operator[](size_t index) const {
        VCPT_ASSERT(index < 4);
        return index == 0 ? x : (index == 1 ? y : (index == 2 ? z : w));
    }
    friend constexpr bool operator==(const Vector&, const Vector&) = default;
};

// Rows x Cols floats, stored row by row. M[i] is row i.
template <size_t Rows, size_t Cols>
struct Matrix {
    std::array<Vector<float, Cols>, Rows> rows{};

    constexpr Vector<float, Cols>& operator[](size_t row) { return rows[row]; }
    constexpr const Vector<float, Cols>& operator[](size_t row) const { return rows[row]; }
    friend constexpr bool operator==(const Matrix&, const Matrix&) = default;
};

using float2 = Vector<float, 2>;
using float3 = Vector<float, 3>;
using float4 = Vector<float, 4>;
using int2 = Vector<int32_t, 2>;
using int3 = Vector<int32_t, 3>;
using int4 = Vector<int32_t, 4>;
using uint2 = Vector<uint32_t, 2>;
using uint3 = Vector<uint32_t, 3>;
using uint4 = Vector<uint32_t, 4>;
using float3x3 = Matrix<3, 3>;
using float3x4 = Matrix<3, 4>;
using float4x4 = Matrix<4, 4>;

static_assert(sizeof(float3) == 12 && alignof(float3) == 4);
static_assert(sizeof(float4) == 16 && alignof(float4) == 4);
static_assert(sizeof(uint3) == 12 && alignof(uint3) == 4);
static_assert(sizeof(float3x3) == 36 && alignof(float3x3) == 4);
static_assert(sizeof(float3x4) == 48 && alignof(float3x4) == 4);
static_assert(sizeof(float4x4) == 64 && alignof(float4x4) == 4);
static_assert(std::is_trivially_copyable_v<float3> && std::is_standard_layout_v<float3>);
static_assert(std::is_trivially_copyable_v<float4x4> && std::is_standard_layout_v<float4x4>);

namespace detail {

template <typename T, size_t N, typename Function, size_t... Index>
constexpr Vector<T, N> generate(Function&& function, std::index_sequence<Index...> /*indices*/) {
    return Vector<T, N>{function(Index)...};
}

// The vector whose component i is function(i).
template <typename T, size_t N, typename Function>
constexpr Vector<T, N> generate(Function&& function) {
    return generate<T, N>(std::forward<Function>(function), std::make_index_sequence<N>{});
}

} // namespace detail

// Component-wise arithmetic, as in Slang: vector op vector, vector op scalar, scalar op vector.

template <typename T, size_t N>
constexpr Vector<T, N> operator+(const Vector<T, N>& a, const Vector<T, N>& b) {
    return detail::generate<T, N>([&](size_t i) { return static_cast<T>(a[i] + b[i]); });
}

template <typename T, size_t N>
constexpr Vector<T, N> operator-(const Vector<T, N>& a, const Vector<T, N>& b) {
    return detail::generate<T, N>([&](size_t i) { return static_cast<T>(a[i] - b[i]); });
}

template <typename T, size_t N>
constexpr Vector<T, N> operator*(const Vector<T, N>& a, const Vector<T, N>& b) {
    return detail::generate<T, N>([&](size_t i) { return static_cast<T>(a[i] * b[i]); });
}

template <typename T, size_t N>
constexpr Vector<T, N> operator/(const Vector<T, N>& a, const Vector<T, N>& b) {
    return detail::generate<T, N>([&](size_t i) { return static_cast<T>(a[i] / b[i]); });
}

template <typename T, size_t N>
constexpr Vector<T, N> operator*(const Vector<T, N>& v, T s) {
    return detail::generate<T, N>([&](size_t i) { return static_cast<T>(v[i] * s); });
}

template <typename T, size_t N>
constexpr Vector<T, N> operator*(T s, const Vector<T, N>& v) {
    return v * s;
}

template <typename T, size_t N>
constexpr Vector<T, N> operator/(const Vector<T, N>& v, T s) {
    return detail::generate<T, N>([&](size_t i) { return static_cast<T>(v[i] / s); });
}

template <typename T, size_t N>
constexpr Vector<T, N> operator-(const Vector<T, N>& v) {
    return detail::generate<T, N>([&](size_t i) { return static_cast<T>(-v[i]); });
}

template <typename T, size_t N>
constexpr Vector<T, N>& operator+=(Vector<T, N>& a, const Vector<T, N>& b) {
    a = a + b;
    return a;
}

template <typename T, size_t N>
constexpr Vector<T, N>& operator-=(Vector<T, N>& a, const Vector<T, N>& b) {
    a = a - b;
    return a;
}

template <typename T, size_t N>
constexpr Vector<T, N>& operator*=(Vector<T, N>& a, const Vector<T, N>& b) {
    a = a * b;
    return a;
}

template <typename T, size_t N>
constexpr Vector<T, N>& operator*=(Vector<T, N>& v, T s) {
    v = v * s;
    return v;
}

template <typename T, size_t N>
constexpr Vector<T, N>& operator/=(Vector<T, N>& v, T s) {
    v = v / s;
    return v;
}

template <typename T, size_t N>
constexpr T dot(const Vector<T, N>& a, const Vector<T, N>& b) {
    T sum{};
    for (size_t i = 0; i < N; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

// Right-handed: cross(x, y) = z.
template <typename T>
constexpr Vector<T, 3> cross(const Vector<T, 3>& a, const Vector<T, 3>& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

template <typename T, size_t N>
constexpr Vector<T, N> min(const Vector<T, N>& a, const Vector<T, N>& b) {
    return detail::generate<T, N>([&](size_t i) { return b[i] < a[i] ? b[i] : a[i]; });
}

template <typename T, size_t N>
constexpr Vector<T, N> max(const Vector<T, N>& a, const Vector<T, N>& b) {
    return detail::generate<T, N>([&](size_t i) { return a[i] < b[i] ? b[i] : a[i]; });
}

template <size_t N>
constexpr Vector<float, N> lerp(const Vector<float, N>& a, const Vector<float, N>& b, float t) {
    return a + (b - a) * t;
}

// Rec. 709 (sRGB primaries) luminance of linear RGB: how the renderer weighs colored power.
constexpr float luminance(const Vector<float, 3>& rgb) {
    return (0.2126F * rgb.x) + (0.7152F * rgb.y) + (0.0722F * rgb.z);
}

template <size_t N>
float length(const Vector<float, N>& v) {
    return std::sqrt(dot(v, v));
}

// A zero or non-finite length leaves the vector unchanged instead of producing NaN.
template <size_t N>
Vector<float, N> normalize(const Vector<float, N>& v) {
    const float vectorLength = length(v);
    return vectorLength > 0.0F && std::isfinite(vectorLength) ? v / vectorLength : v;
}

template <size_t Rows, size_t Cols>
constexpr Matrix<Rows, Cols> identity() {
    constexpr size_t kDiagonal = Rows < Cols ? Rows : Cols;
    Matrix<Rows, Cols> result;
    for (size_t i = 0; i < kDiagonal; ++i) {
        result[i][i] = 1.0F;
    }
    return result;
}

template <size_t Rows, size_t Inner, size_t Cols>
constexpr Matrix<Rows, Cols> mul(const Matrix<Rows, Inner>& a, const Matrix<Inner, Cols>& b) {
    Matrix<Rows, Cols> result;
    for (size_t row = 0; row < Rows; ++row) {
        for (size_t col = 0; col < Cols; ++col) {
            float sum = 0.0F;
            for (size_t k = 0; k < Inner; ++k) {
                sum += a[row][k] * b[k][col];
            }
            result[row][col] = sum;
        }
    }
    return result;
}

// Transforms the column vector v.
template <size_t Rows, size_t Cols>
constexpr Vector<float, Rows> mul(const Matrix<Rows, Cols>& m, const Vector<float, Cols>& v) {
    return detail::generate<float, Rows>([&](size_t row) { return dot(m[row], v); });
}

template <size_t Rows, size_t Cols>
constexpr Matrix<Cols, Rows> transpose(const Matrix<Rows, Cols>& m) {
    Matrix<Cols, Rows> result;
    for (size_t row = 0; row < Rows; ++row) {
        for (size_t col = 0; col < Cols; ++col) {
            result[col][row] = m[row][col];
        }
    }
    return result;
}

// Affine transforms: a float3x4 is a float4x4 whose implied last row is (0, 0, 0, 1).

constexpr float4x4 toFloat4x4(const float3x4& m) {
    return {{m[0], m[1], m[2], float4{0.0F, 0.0F, 0.0F, 1.0F}}};
}

// Drops the last row, which must be (0, 0, 0, 1) for the result to mean the same transform.
constexpr float3x4 toFloat3x4(const float4x4& m) {
    return {{m[0], m[1], m[2]}};
}

// The affine transform that applies b, then a.
constexpr float3x4 mulAffine(const float3x4& a, const float3x4& b) {
    return toFloat3x4(mul(toFloat4x4(a), toFloat4x4(b)));
}

constexpr float3 transformPoint(const float3x4& m, const float3& p) {
    return mul(m, float4{p.x, p.y, p.z, 1.0F});
}

constexpr float3 transformVector(const float3x4& m, const float3& v) {
    return mul(m, float4{v.x, v.y, v.z, 0.0F});
}

constexpr float3x4 makeTranslation(const float3& t) {
    return {{float4{1.0F, 0.0F, 0.0F, t.x}, float4{0.0F, 1.0F, 0.0F, t.y}, float4{0.0F, 0.0F, 1.0F, t.z}}};
}

constexpr float3x4 makeScale(const float3& s) {
    return {{float4{s.x, 0.0F, 0.0F, 0.0F}, float4{0.0F, s.y, 0.0F, 0.0F}, float4{0.0F, 0.0F, s.z, 0.0F}}};
}

// Right-handed rotation by `radians` about `axis` (normalized here): counterclockwise when the axis points at the
// viewer, so a quarter turn about +Y takes +X to -Z.
float3x4 makeRotation(const float3& axis, float radians);

// The inverse, or nullopt when the matrix is singular or the result isn't finite. Computed in double precision.
std::optional<float4x4> inverse(const float4x4& m);

// The inverse of an affine transform, or nullopt when its 3x3 part is singular. Computed in double precision.
std::optional<float3x4> inverseAffine(const float3x4& m);

// A rotation quaternion in glTF's order: (x, y, z) is the vector part, w the scalar part. Identity is (0, 0, 0, 1).
struct Quaternion {
    float x = 0.0F;
    float y = 0.0F;
    float z = 0.0F;
    float w = 1.0F;

    friend constexpr bool operator==(const Quaternion&, const Quaternion&) = default;
};

// Right-handed: counterclockwise when the axis points at the viewer, like makeRotation.
Quaternion quaternionFromAxisAngle(const float3& axis, float radians);

// The Hamilton product: the rotation that applies b, then a.
constexpr Quaternion operator*(const Quaternion& a, const Quaternion& b) {
    return {
        .x = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        .y = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        .z = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        .w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
}

constexpr float dot(const Quaternion& a, const Quaternion& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// A zero quaternion becomes the identity instead of NaN.
Quaternion normalize(const Quaternion& q);

// Spherical linear interpolation along the shorter arc (q and -q are the same rotation), as glTF animation specifies.
Quaternion slerp(const Quaternion& a, const Quaternion& b, float t);

float3x3 toRotationMatrix(const Quaternion& q);

// glTF's node transform: scale, then rotate, then translate (T * R * S).
float3x4 composeTrs(const float3& translation, const Quaternion& rotation, const float3& scale);

// The camera's view-to-world transform for a camera at `eye` looking at `target`. Camera space follows glTF: the
// camera looks down its -z, with +y up and +x right.
float3x4 lookAt(const float3& eye, const float3& target, const float3& up);

struct Ray {
    float3 origin;
    float3 direction; // unit length
};

// The primary ray through `pixel` (pixel coordinates, (0, 0) at the top-left corner; a pixel's center is at +0.5)
// for a camera with this view-to-world transform and vertical field of view.
Ray cameraRay(const float3x4& viewToWorld, float verticalFov, uint2 size, float2 pixel);

// Projection with an infinite far plane and reversed z (near maps to depth 1): clip = P * view position. Only x, y
// and w matter to the ray tracer (motion vectors project with it); depth is never used for visibility.
float4x4 perspective(float verticalFov, float aspect, float near);

// Where a world-space point lands in pixel coordinates (the inverse of cameraRay), or nullopt behind the camera.
std::optional<float2> projectToPixel(const float4x4& viewProjection, uint2 size, const float3& world);

// The angle between neighboring primary rays, the ray cone's spread at the camera.
// Source: Akenine-Möller et al., "Texture Level of Detail Strategies for Real-Time Ray Tracing", Ray Tracing Gems
// (2019), chapter 20.
float pixelSpreadAngle(float verticalFov, uint32_t height);

} // namespace vcpt
