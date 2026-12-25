#include "core/Math.h"
#include "rhi/Vulkan.h"

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <numbers>
#include <optional>

using namespace vcpt;

namespace {

constexpr float kTolerance = 1e-5F;

template <size_t N>
bool approxEqual(const Vector<float, N>& a, const Vector<float, N>& b, float tolerance = kTolerance) {
    for (size_t i = 0; i < N; ++i) {
        if (std::abs(a[i] - b[i]) > tolerance) {
            return false;
        }
    }
    return true;
}

template <size_t Rows, size_t Cols>
bool approxEqual(const Matrix<Rows, Cols>& a, const Matrix<Rows, Cols>& b, float tolerance = kTolerance) {
    for (size_t row = 0; row < Rows; ++row) {
        if (!approxEqual(a[row], b[row], tolerance)) {
            return false;
        }
    }
    return true;
}

// A rotation, non-uniform scale and translation, so every element of the 3x4 is nonzero.
float3x4 makeTestTransform() {
    const float3x4 scale = makeScale({2.0F, 0.5F, 3.0F});
    const float3x4 rotation = makeRotation({1.0F, 2.0F, 3.0F}, 0.7F);
    const float3x4 translation = makeTranslation({4.0F, -5.0F, 6.0F});
    return mulAffine(translation, mulAffine(rotation, scale));
}

// A projective matrix: a perspective-style last row and an asymmetric upper part.
constexpr float4x4 kProjective = {{
    float4{1.2F, 0.1F, -0.3F, 0.5F},
    float4{0.0F, 1.5F, 0.2F, -0.4F},
    float4{0.0F, 0.0F, 0.01F, 0.1F},
    float4{0.0F, 0.0F, -1.0F, 0.0F},
}};

} // namespace

TEST_CASE("math types have the scalar layout shared structs rely on") {
    static_assert(sizeof(float3x4) == sizeof(VkTransformMatrixKHR));

    // Row-major storage: an affine matrix copies straight into a TLAS instance transform, translation and all.
    const float3x4 translation = makeTranslation({1.0F, 2.0F, 3.0F});
    VkTransformMatrixKHR vulkan{};
    std::memcpy(&vulkan, &translation, sizeof(vulkan));
    CHECK(vulkan.matrix[0][3] == 1.0F);
    CHECK(vulkan.matrix[1][3] == 2.0F);
    CHECK(vulkan.matrix[2][3] == 3.0F);
    CHECK(vulkan.matrix[0][0] == 1.0F);
    CHECK(vulkan.matrix[0][1] == 0.0F);
}

TEST_CASE("vector arithmetic is component-wise") {
    static_assert(float3{1.0F, 2.0F, 3.0F} + float3{4.0F, 5.0F, 6.0F} == float3{5.0F, 7.0F, 9.0F});
    static_assert(float3{1.0F, 2.0F, 3.0F} * float3{2.0F, 3.0F, 4.0F} == float3{2.0F, 6.0F, 12.0F});
    static_assert(float2{1.0F, -2.0F} * 2.0F == float2{2.0F, -4.0F});
    static_assert(2.0F * float2{1.0F, -2.0F} == float2{2.0F, -4.0F});
    static_assert(-float4{1.0F, -2.0F, 3.0F, -4.0F} == float4{-1.0F, 2.0F, -3.0F, 4.0F});
    static_assert(uint3{1, 2, 3} + uint3{1, 1, 1} == uint3{2, 3, 4});
    static_assert(min(int2{1, 5}, int2{3, 2}) == int2{1, 2});
    static_assert(max(int2{1, 5}, int2{3, 2}) == int2{3, 5});

    float3 v{1.0F, 2.0F, 3.0F};
    v += float3{1.0F, 1.0F, 1.0F};
    v *= 2.0F;
    v -= float3{0.0F, 2.0F, 4.0F};
    v /= 2.0F;
    CHECK(v == float3{2.0F, 2.0F, 2.0F});

    CHECK(v[0] == 2.0F);
    v[2] = 7.0F;
    CHECK(v.z == 7.0F);
    CHECK(lerp(float2{0.0F, 2.0F}, float2{4.0F, 6.0F}, 0.25F) == float2{1.0F, 3.0F});
}

TEST_CASE("cross product is right-handed") {
    constexpr float3 kX{1.0F, 0.0F, 0.0F};
    constexpr float3 kY{0.0F, 1.0F, 0.0F};
    constexpr float3 kZ{0.0F, 0.0F, 1.0F};
    static_assert(cross(kX, kY) == kZ);
    static_assert(cross(kY, kZ) == kX);
    static_assert(cross(kZ, kX) == kY);
    static_assert(dot(float3{1.0F, 2.0F, 3.0F}, float3{4.0F, -5.0F, 6.0F}) == 12.0F);
}

TEST_CASE("normalize gives unit length and never produces NaN") {
    const float3 n = normalize(float3{3.0F, 4.0F, 12.0F});
    CHECK(length(n) == doctest::Approx(1.0F));
    CHECK(approxEqual(n, float3{3.0F / 13.0F, 4.0F / 13.0F, 12.0F / 13.0F}));

    CHECK(normalize(float3{}) == float3{});
}

TEST_CASE("matrices use column vectors with the translation in the last column") {
    const float3x4 translation = makeTranslation({1.0F, 2.0F, 3.0F});
    CHECK(translation[0].w == 1.0F);
    CHECK(translation[1].w == 2.0F);
    CHECK(translation[2].w == 3.0F);

    CHECK(mul(toFloat4x4(translation), float4{0.0F, 0.0F, 0.0F, 1.0F}) == float4{1.0F, 2.0F, 3.0F, 1.0F});
    CHECK(transformPoint(translation, float3{1.0F, 1.0F, 1.0F}) == float3{2.0F, 3.0F, 4.0F});
    CHECK(transformVector(translation, float3{1.0F, 1.0F, 1.0F}) == float3{1.0F, 1.0F, 1.0F});
}

TEST_CASE("mulAffine applies its right operand first") {
    const float3x4 scale = makeScale({2.0F, 3.0F, 4.0F});
    const float3x4 translation = makeTranslation({1.0F, 0.0F, 0.0F});
    const float3 p{1.0F, 1.0F, 1.0F};

    // Scale, then translate.
    CHECK(transformPoint(mulAffine(translation, scale), p) == float3{3.0F, 3.0F, 4.0F});
    CHECK(transformPoint(mulAffine(translation, scale), p) == transformPoint(translation, transformPoint(scale, p)));
}

TEST_CASE("matrix products agree with transforming a vector twice") {
    const float4x4 a = toFloat4x4(makeTestTransform());
    const float4 v{0.3F, -1.2F, 2.5F, 1.0F};
    CHECK(approxEqual(mul(mul(a, kProjective), v), mul(a, mul(kProjective, v)), 1e-4F));

    static_assert(mul(identity<4, 4>(), kProjective) == kProjective);
    static_assert(mul(kProjective, identity<4, 4>()) == kProjective);
}

TEST_CASE("rotations are right-handed and preserve length") {
    const float quarterTurn = std::numbers::pi_v<float> / 2.0F;
    CHECK(approxEqual(transformVector(makeRotation({0.0F, 1.0F, 0.0F}, quarterTurn), {1.0F, 0.0F, 0.0F}),
                      float3{0.0F, 0.0F, -1.0F}));
    CHECK(approxEqual(transformVector(makeRotation({0.0F, 0.0F, 1.0F}, quarterTurn), {1.0F, 0.0F, 0.0F}),
                      float3{0.0F, 1.0F, 0.0F}));
    CHECK(approxEqual(transformVector(makeRotation({1.0F, 0.0F, 0.0F}, quarterTurn), {0.0F, 1.0F, 0.0F}),
                      float3{0.0F, 0.0F, 1.0F}));

    // The axis needn't be normalized.
    const float3x4 rotation = makeRotation({1.0F, 2.0F, 3.0F}, 1.1F);
    const float3 v{0.5F, -2.0F, 1.5F};
    CHECK(length(transformVector(rotation, v)) == doctest::Approx(length(v)));
    // A rotation's inverse is its transpose.
    const float3x3 upper = {{float3{rotation[0].x, rotation[0].y, rotation[0].z},
                             float3{rotation[1].x, rotation[1].y, rotation[1].z},
                             float3{rotation[2].x, rotation[2].y, rotation[2].z}}};
    CHECK(approxEqual(mul(upper, transpose(upper)), identity<3, 3>()));
}

TEST_CASE("transpose swaps rows and columns") {
    const float3x4 m = makeTestTransform();
    const Matrix<4, 3> t = transpose(m);
    CHECK(t[3][0] == m[0][3]);
    CHECK(t[1][2] == m[2][1]);
    CHECK(transpose(t) == m);
}

TEST_CASE("inverse undoes general and projective matrices") {
    const std::optional<float4x4> scaleInverse = inverse(toFloat4x4(makeScale({2.0F, 4.0F, 8.0F})));
    REQUIRE(scaleInverse.has_value());
    CHECK(*scaleInverse == toFloat4x4(makeScale({0.5F, 0.25F, 0.125F})));

    for (const float4x4& m : {toFloat4x4(makeTestTransform()), kProjective}) {
        const std::optional<float4x4> inv = inverse(m);
        REQUIRE(inv.has_value());
        CHECK(approxEqual(mul(m, *inv), identity<4, 4>(), 1e-5F));
        CHECK(approxEqual(mul(*inv, m), identity<4, 4>(), 1e-5F));
    }
}

TEST_CASE("inverseAffine matches the general inverse") {
    const float3x4 m = makeTestTransform();
    const std::optional<float3x4> affine = inverseAffine(m);
    const std::optional<float4x4> general = inverse(toFloat4x4(m));
    REQUIRE(affine.has_value());
    REQUIRE(general.has_value());
    CHECK(approxEqual(*affine, toFloat3x4(*general)));

    const float3 p{1.0F, -2.0F, 0.5F};
    CHECK(approxEqual(transformPoint(*affine, transformPoint(m, p)), p, 1e-5F));
}

TEST_CASE("singular and non-finite matrices have no inverse") {
    const float3x4 flat = makeScale({1.0F, 0.0F, 1.0F});
    CHECK_FALSE(inverseAffine(flat).has_value());
    CHECK_FALSE(inverse(toFloat4x4(flat)).has_value());

    float4x4 withNaN = identity<4, 4>();
    withNaN[1][2] = std::nanf("");
    CHECK_FALSE(inverse(withNaN).has_value());
}

namespace {

float3x3 upper3x3(const float3x4& m) {
    return {{float3{m[0].x, m[0].y, m[0].z}, float3{m[1].x, m[1].y, m[1].z}, float3{m[2].x, m[2].y, m[2].z}}};
}

bool sameRotation(const Quaternion& a, const Quaternion& b, float tolerance = kTolerance) {
    return approxEqual(toRotationMatrix(a), toRotationMatrix(b), tolerance);
}

} // namespace

TEST_CASE("quaternions rotate the same way as rotation matrices") {
    const float quarterTurn = std::numbers::pi_v<float> / 2.0F;
    const Quaternion aboutY = quaternionFromAxisAngle({0.0F, 1.0F, 0.0F}, quarterTurn);
    CHECK(approxEqual(mul(toRotationMatrix(aboutY), float3{1.0F, 0.0F, 0.0F}), float3{0.0F, 0.0F, -1.0F}));

    const float3 axis{1.0F, 2.0F, 3.0F};
    CHECK(approxEqual(toRotationMatrix(quaternionFromAxisAngle(axis, 1.1F)), upper3x3(makeRotation(axis, 1.1F))));
    CHECK(toRotationMatrix(Quaternion{}) == identity<3, 3>());
}

TEST_CASE("the quaternion product applies its right operand first") {
    const Quaternion a = quaternionFromAxisAngle({0.0F, 0.0F, 1.0F}, 0.4F);
    const Quaternion b = quaternionFromAxisAngle({1.0F, 1.0F, 0.0F}, 1.3F);
    CHECK(approxEqual(toRotationMatrix(a * b), mul(toRotationMatrix(a), toRotationMatrix(b))));
}

TEST_CASE("slerp follows the shorter arc at constant speed") {
    const Quaternion start{};
    const Quaternion end = quaternionFromAxisAngle({0.0F, 0.0F, 1.0F}, std::numbers::pi_v<float> / 2.0F);
    CHECK(sameRotation(slerp(start, end, 0.0F), start));
    CHECK(sameRotation(slerp(start, end, 1.0F), end));
    CHECK(sameRotation(slerp(start, end, 0.5F),
                       quaternionFromAxisAngle({0.0F, 0.0F, 1.0F}, std::numbers::pi_v<float> / 4.0F)));

    // -end is the same rotation; slerp must still take the 90 degree path, not the 270 degree one.
    const Quaternion negated{.x = -end.x, .y = -end.y, .z = -end.z, .w = -end.w};
    CHECK(sameRotation(slerp(start, negated, 0.5F), slerp(start, end, 0.5F)));

    // Nearly identical rotations interpolate without dividing by a vanishing sine.
    const Quaternion nearly = quaternionFromAxisAngle({0.0F, 0.0F, 1.0F}, 1e-5F);
    const Quaternion middle = slerp(start, nearly, 0.5F);
    CHECK(std::isfinite(middle.x));
    CHECK(std::abs(dot(middle, middle) - 1.0F) < 1e-5F);

    CHECK(normalize(Quaternion{.x = 0.0F, .y = 0.0F, .z = 0.0F, .w = 0.0F}) == Quaternion{});
}

TEST_CASE("TRS composes as translate, rotate, scale") {
    const float3 t{1.0F, 2.0F, 3.0F};
    const Quaternion r = quaternionFromAxisAngle({0.0F, 1.0F, 0.0F}, std::numbers::pi_v<float> / 2.0F);
    const float3 s{2.0F, 3.0F, 4.0F};
    const float3 p{1.0F, 1.0F, 1.0F};
    // Scale (2, 3, 4), then a quarter turn about y takes x to -z: (4, 3, -2), then translate.
    CHECK(approxEqual(transformPoint(composeTrs(t, r, s), p), float3{5.0F, 5.0F, 1.0F}));
}

TEST_CASE("lookAt points the camera's -z at the target with +y up") {
    const float3x4 view = lookAt({0.0F, 0.0F, 5.0F}, {0.0F, 0.0F, 0.0F}, {0.0F, 1.0F, 0.0F});
    CHECK(approxEqual(transformVector(view, {0.0F, 0.0F, -1.0F}), float3{0.0F, 0.0F, -1.0F}));
    CHECK(approxEqual(transformVector(view, {1.0F, 0.0F, 0.0F}), float3{1.0F, 0.0F, 0.0F}));
    CHECK(approxEqual(transformPoint(view, {0.0F, 0.0F, 0.0F}), float3{0.0F, 0.0F, 5.0F}));

    // Looking straight down still gives an orthonormal frame.
    const float3x4 down = lookAt({0.0F, 5.0F, 0.0F}, {0.0F, 0.0F, 0.0F}, {0.0F, 1.0F, 0.0F});
    CHECK(approxEqual(transformVector(down, {0.0F, 0.0F, -1.0F}), float3{0.0F, -1.0F, 0.0F}));
    const float3x3 basis = upper3x3(down);
    CHECK(approxEqual(mul(basis, transpose(basis)), identity<3, 3>()));
}

TEST_CASE("camera rays cover the field of view, and projection maps their points back to the pixel") {
    const float fov = std::numbers::pi_v<float> / 3.0F;
    const uint2 size{1600, 900};
    const float3x4 view = lookAt({1.0F, 2.0F, 3.0F}, {0.0F, 1.0F, -4.0F}, {0.0F, 1.0F, 0.0F});
    const float3 forward = transformVector(view, {0.0F, 0.0F, -1.0F});

    const Ray center = cameraRay(view, fov, size, {800.0F, 450.0F});
    CHECK(approxEqual(center.origin, float3{1.0F, 2.0F, 3.0F}));
    CHECK(approxEqual(center.direction, forward));
    // The top edge of the image is half the field of view above the forward direction.
    const Ray top = cameraRay(view, fov, size, {800.0F, 0.0F});
    CHECK(std::acos(dot(top.direction, forward)) == doctest::Approx(fov / 2.0F).epsilon(1e-4));

    const float4x4 viewProjection = mul(perspective(fov, 1600.0F / 900.0F, 0.01F), toFloat4x4(*inverseAffine(view)));
    for (const float2 pixel : {float2{0.5F, 0.5F}, float2{800.0F, 450.0F}, float2{1599.5F, 300.25F}}) {
        for (const float distance : {0.1F, 3.0F, 250.0F}) {
            const Ray ray = cameraRay(view, fov, size, pixel);
            const std::optional<float2> projected =
                projectToPixel(viewProjection, size, ray.origin + ray.direction * distance);
            REQUIRE(projected.has_value());
            CHECK(approxEqual(*projected, pixel, 2e-3F));
        }
    }
    CHECK_FALSE(projectToPixel(viewProjection, size, center.origin - forward).has_value());
}

TEST_CASE("the pixel spread angle is the angle between neighboring primary rays") {
    const float fov = std::numbers::pi_v<float> / 3.0F;
    const float spread = pixelSpreadAngle(fov, 900);
    const float3x4 view = identity<3, 4>();
    const Ray middle = cameraRay(view, fov, {900, 900}, {450.5F, 450.5F});
    const Ray below = cameraRay(view, fov, {900, 900}, {450.5F, 451.5F});
    // atan2 rather than acos: acos loses most of float's precision this close to 1.
    const float angle =
        std::atan2(length(cross(middle.direction, below.direction)), dot(middle.direction, below.direction));
    CHECK(angle == doctest::Approx(spread).epsilon(1e-3));
}
