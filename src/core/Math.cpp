#include "core/Math.h"

#include <array>
#include <cmath>
#include <optional>

namespace vcpt {

namespace {

using Row3 = std::array<double, 3>;
using Row4 = std::array<double, 4>;

Row3 crossD(const Row3& a, const Row3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

double dotD(const Row3& a, const Row3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

bool isUsableDeterminant(double determinant) {
    return determinant != 0.0 && std::isfinite(determinant);
}

template <size_t Rows, size_t Cols>
bool isFinite(const Matrix<Rows, Cols>& m) {
    for (size_t row = 0; row < Rows; ++row) {
        for (size_t col = 0; col < Cols; ++col) {
            if (!std::isfinite(m[row][col])) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

// Rodrigues' rotation formula: R = cos(t) I + sin(t) [k]x + (1 - cos(t)) k k^T for a unit axis k.
// Source: Rodrigues (1840); in matrix form, Murray, Li and Sastry, "A Mathematical Introduction to Robotic
// Manipulation" (1994), chapter 2.
float3x4 makeRotation(const float3& axis, float radians) {
    const float3 k = normalize(axis);
    const float c = std::cos(radians);
    const float s = std::sin(radians);
    const float t = 1.0F - c;
    return {{
        float4{c + k.x * k.x * t, k.x * k.y * t - k.z * s, k.x * k.z * t + k.y * s, 0.0F},
        float4{k.y * k.x * t + k.z * s, c + k.y * k.y * t, k.y * k.z * t - k.x * s, 0.0F},
        float4{k.z * k.x * t - k.y * s, k.z * k.y * t + k.x * s, c + k.z * k.z * t, 0.0F},
    }};
}

// General 4x4 inverse from the 2x2 sub-determinants of the top two and bottom two rows (Laplace expansion).
// Source: Eberly, "The Laplace Expansion Theorem: Computing the Determinants and Inverses of Matrices", Geometric
// Tools (2008).
std::optional<float4x4> inverse(const float4x4& m) {
    std::array<Row4, 4> a{};
    for (size_t row = 0; row < 4; ++row) {
        for (size_t col = 0; col < 4; ++col) {
            a[row][col] = m[row][col];
        }
    }

    const double s0 = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    const double s1 = a[0][0] * a[1][2] - a[0][2] * a[1][0];
    const double s2 = a[0][0] * a[1][3] - a[0][3] * a[1][0];
    const double s3 = a[0][1] * a[1][2] - a[0][2] * a[1][1];
    const double s4 = a[0][1] * a[1][3] - a[0][3] * a[1][1];
    const double s5 = a[0][2] * a[1][3] - a[0][3] * a[1][2];

    const double c5 = a[2][2] * a[3][3] - a[2][3] * a[3][2];
    const double c4 = a[2][1] * a[3][3] - a[2][3] * a[3][1];
    const double c3 = a[2][1] * a[3][2] - a[2][2] * a[3][1];
    const double c2 = a[2][0] * a[3][3] - a[2][3] * a[3][0];
    const double c1 = a[2][0] * a[3][2] - a[2][2] * a[3][0];
    const double c0 = a[2][0] * a[3][1] - a[2][1] * a[3][0];

    const double determinant = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
    if (!isUsableDeterminant(determinant)) {
        return std::nullopt;
    }
    const double inv = 1.0 / determinant;

    const std::array<Row4, 4> b = {{
        {(a[1][1] * c5 - a[1][2] * c4 + a[1][3] * c3), (-a[0][1] * c5 + a[0][2] * c4 - a[0][3] * c3),
         (a[3][1] * s5 - a[3][2] * s4 + a[3][3] * s3), (-a[2][1] * s5 + a[2][2] * s4 - a[2][3] * s3)},
        {(-a[1][0] * c5 + a[1][2] * c2 - a[1][3] * c1), (a[0][0] * c5 - a[0][2] * c2 + a[0][3] * c1),
         (-a[3][0] * s5 + a[3][2] * s2 - a[3][3] * s1), (a[2][0] * s5 - a[2][2] * s2 + a[2][3] * s1)},
        {(a[1][0] * c4 - a[1][1] * c2 + a[1][3] * c0), (-a[0][0] * c4 + a[0][1] * c2 - a[0][3] * c0),
         (a[3][0] * s4 - a[3][1] * s2 + a[3][3] * s0), (-a[2][0] * s4 + a[2][1] * s2 - a[2][3] * s0)},
        {(-a[1][0] * c3 + a[1][1] * c1 - a[1][2] * c0), (a[0][0] * c3 - a[0][1] * c1 + a[0][2] * c0),
         (-a[3][0] * s3 + a[3][1] * s1 - a[3][2] * s0), (a[2][0] * s3 - a[2][1] * s1 + a[2][2] * s0)},
    }};

    float4x4 result;
    for (size_t row = 0; row < 4; ++row) {
        for (size_t col = 0; col < 4; ++col) {
            result[row][col] = static_cast<float>(b[row][col] * inv);
        }
    }
    if (!isFinite(result)) {
        return std::nullopt;
    }
    return result;
}

// For an affine [A | t], the inverse is [A^-1 | -A^-1 t]. With rows a0, a1, a2 of A, the columns of A^-1 are
// a1 x a2, a2 x a0 and a0 x a1, divided by det A = a0 . (a1 x a2) (the adjugate written with cross products).
std::optional<float3x4> inverseAffine(const float3x4& m) {
    std::array<Row3, 3> rows{};
    Row3 translation{};
    for (size_t row = 0; row < 3; ++row) {
        rows[row] = {m[row][0], m[row][1], m[row][2]};
        translation[row] = m[row][3];
    }

    const std::array<Row3, 3> columns = {
        crossD(rows[1], rows[2]),
        crossD(rows[2], rows[0]),
        crossD(rows[0], rows[1]),
    };
    const double determinant = dotD(rows[0], columns[0]);
    if (!isUsableDeterminant(determinant)) {
        return std::nullopt;
    }
    const double inv = 1.0 / determinant;

    float3x4 result;
    for (size_t row = 0; row < 3; ++row) {
        // Row `row` of A^-1 holds component `row` of each column.
        const Row3 inverseRow = {columns[0][row] * inv, columns[1][row] * inv, columns[2][row] * inv};
        for (size_t col = 0; col < 3; ++col) {
            result[row][col] = static_cast<float>(inverseRow[col]);
        }
        result[row][3] = static_cast<float>(-dotD(inverseRow, translation));
    }
    if (!isFinite(result)) {
        return std::nullopt;
    }
    return result;
}

Quaternion quaternionFromAxisAngle(const float3& axis, float radians) {
    const float3 k = normalize(axis);
    const float s = std::sin(0.5F * radians);
    return {.x = k.x * s, .y = k.y * s, .z = k.z * s, .w = std::cos(0.5F * radians)};
}

Quaternion normalize(const Quaternion& q) {
    const float length = std::sqrt(dot(q, q));
    if (!(length > 0.0F) || !std::isfinite(length)) {
        return {};
    }
    return {.x = q.x / length, .y = q.y / length, .z = q.z / length, .w = q.w / length};
}

// Source: Shoemake, "Animating Rotation with Quaternion Curves", SIGGRAPH 1985. glTF 2.0 specifies slerp for rotation
// channels and the shorter of the two arcs.
Quaternion slerp(const Quaternion& a, const Quaternion& b, float t) {
    float cosine = dot(a, b);
    Quaternion target = b;
    if (cosine < 0.0F) {
        target = {.x = -b.x, .y = -b.y, .z = -b.z, .w = -b.w};
        cosine = -cosine;
    }
    float weightA = 1.0F - t;
    float weightB = t;
    // Nearly the same rotation: sin(theta) is too small to divide by, and linear interpolation is exact enough.
    if (cosine < 0.9995F) {
        const float theta = std::acos(cosine);
        const float sine = std::sin(theta);
        weightA = std::sin((1.0F - t) * theta) / sine;
        weightB = std::sin(t * theta) / sine;
    }
    return normalize(Quaternion{
        .x = weightA * a.x + weightB * target.x,
        .y = weightA * a.y + weightB * target.y,
        .z = weightA * a.z + weightB * target.z,
        .w = weightA * a.w + weightB * target.w,
    });
}

float3x3 toRotationMatrix(const Quaternion& q) {
    const float xx = q.x * q.x;
    const float yy = q.y * q.y;
    const float zz = q.z * q.z;
    const float xy = q.x * q.y;
    const float xz = q.x * q.z;
    const float yz = q.y * q.z;
    const float wx = q.w * q.x;
    const float wy = q.w * q.y;
    const float wz = q.w * q.z;
    return {{
        float3{1.0F - 2.0F * (yy + zz), 2.0F * (xy - wz), 2.0F * (xz + wy)},
        float3{2.0F * (xy + wz), 1.0F - 2.0F * (xx + zz), 2.0F * (yz - wx)},
        float3{2.0F * (xz - wy), 2.0F * (yz + wx), 1.0F - 2.0F * (xx + yy)},
    }};
}

float3x4 composeTrs(const float3& translation, const Quaternion& rotation, const float3& scale) {
    const float3x3 r = toRotationMatrix(rotation);
    float3x4 result;
    for (size_t row = 0; row < 3; ++row) {
        result[row] = float4{r[row].x * scale.x, r[row].y * scale.y, r[row].z * scale.z, translation[row]};
    }
    return result;
}

float3x4 lookAt(const float3& eye, const float3& target, const float3& up) {
    const float3 back = normalize(eye - target);
    float3 right = cross(up, back);
    if (!(length(right) > 1e-6F)) {
        // Looking straight along `up`: any perpendicular will do.
        right = cross(std::abs(back.y) < 0.9F ? float3{0.0F, 1.0F, 0.0F} : float3{1.0F, 0.0F, 0.0F}, back);
    }
    right = normalize(right);
    const float3 trueUp = cross(back, right);
    return {{
        float4{right.x, trueUp.x, back.x, eye.x},
        float4{right.y, trueUp.y, back.y, eye.y},
        float4{right.z, trueUp.z, back.z, eye.z},
    }};
}

Ray cameraRay(const float3x4& viewToWorld, float verticalFov, uint2 size, float2 pixel) {
    const float tanHalf = std::tan(0.5F * verticalFov);
    const float aspect = static_cast<float>(size.x) / static_cast<float>(size.y);
    const float ndcX = 2.0F * pixel.x / static_cast<float>(size.x) - 1.0F;
    const float ndcY = 1.0F - 2.0F * pixel.y / static_cast<float>(size.y);
    const float3 direction{ndcX * tanHalf * aspect, ndcY * tanHalf, -1.0F};
    return {
        .origin = float3{viewToWorld[0].w, viewToWorld[1].w, viewToWorld[2].w},
        .direction = normalize(transformVector(viewToWorld, direction)),
    };
}

float4x4 perspective(float verticalFov, float aspect, float near) {
    const float tanHalf = std::tan(0.5F * verticalFov);
    return {{
        float4{1.0F / (aspect * tanHalf), 0.0F, 0.0F, 0.0F},
        float4{0.0F, 1.0F / tanHalf, 0.0F, 0.0F},
        float4{0.0F, 0.0F, 0.0F, near},
        float4{0.0F, 0.0F, -1.0F, 0.0F},
    }};
}

std::optional<float2> projectToPixel(const float4x4& viewProjection, uint2 size, const float3& world) {
    const float4 clip = mul(viewProjection, float4{world.x, world.y, world.z, 1.0F});
    if (!(clip.w > 0.0F)) {
        return std::nullopt;
    }
    const float ndcX = clip.x / clip.w;
    const float ndcY = clip.y / clip.w;
    return float2{0.5F * (ndcX + 1.0F) * static_cast<float>(size.x), 0.5F * (1.0F - ndcY) * static_cast<float>(size.y)};
}

float pixelSpreadAngle(float verticalFov, uint32_t height) {
    return std::atan(2.0F * std::tan(0.5F * verticalFov) / static_cast<float>(height));
}

} // namespace vcpt
