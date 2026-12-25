// Anisotropic texture filtering's gradients at primary hits (decision 0062): core.Scene's setPixelFootprint against an
// independent host computation, which intersects each pixel's ray with the triangle's plane, finds the point's
// barycentrics by areas and interpolates the UV, on a camera-facing triangle (a known step), a glancing floor (the
// footprint stretched along one axis only) and a ray parallel to the plane (no gradients).

#include "GpuContext.h"
#include "GpuKernels.h"
#include "core/Math.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::runGpuTest;

namespace {

struct FootprintCase {
    std::array<float3, 3> corners;
    std::array<float2, 3> uvs;
    float3 origin;
    float3 direction;
    float3 directionDx;
    float3 directionDy;
};

float3 cross3(const float3& a, const float3& b) {
    return float3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

float dot3(const float3& a, const float3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

float3 sub3(const float3& a, const float3& b) {
    return float3{a.x - b.x, a.y - b.y, a.z - b.z};
}

// The UV where the ray along `direction` meets the case's triangle plane, by areas.
float2 uvAlong(const FootprintCase& c, const float3& direction) {
    const float3 e1 = sub3(c.corners[1], c.corners[0]);
    const float3 e2 = sub3(c.corners[2], c.corners[0]);
    const float3 n = cross3(e1, e2);
    const float t = dot3(sub3(c.corners[0], c.origin), n) / dot3(direction, n);
    const float3 point{c.origin.x + t * direction.x, c.origin.y + t * direction.y, c.origin.z + t * direction.z};
    const float3 v = sub3(point, c.corners[0]);
    const float area = dot3(n, n);
    const float b1 = dot3(cross3(v, e2), n) / area;
    const float b2 = dot3(cross3(e1, v), n) / area;
    return float2{c.uvs[0].x + b1 * (c.uvs[1].x - c.uvs[0].x) + b2 * (c.uvs[2].x - c.uvs[0].x),
                  c.uvs[0].y + b1 * (c.uvs[1].y - c.uvs[0].y) + b2 * (c.uvs[2].y - c.uvs[0].y)};
}

std::vector<float4> runFootprints(GpuContext& gpu, const std::vector<FootprintCase>& cases) {
    std::vector<float4> inputs;
    inputs.reserve(cases.size() * 7);
    for (const FootprintCase& c : cases) {
        inputs.push_back(float4{c.corners[0].x, c.corners[0].y, c.corners[0].z, c.uvs[0].x});
        inputs.push_back(float4{c.corners[1].x, c.corners[1].y, c.corners[1].z, c.uvs[1].x});
        inputs.push_back(float4{c.corners[2].x, c.corners[2].y, c.corners[2].z, c.uvs[2].x});
        inputs.push_back(float4{c.origin.x, c.origin.y, c.origin.z, c.uvs[0].y});
        inputs.push_back(float4{c.direction.x, c.direction.y, c.direction.z, c.uvs[1].y});
        inputs.push_back(float4{c.directionDx.x, c.directionDx.y, c.directionDx.z, c.uvs[2].y});
        inputs.push_back(float4{c.directionDy.x, c.directionDy.y, c.directionDy.z, 0.0F});
    }
    const auto count = static_cast<uint32_t>(cases.size());
    const rhi::BufferHandle in = test::uploadBuffer<float4>(gpu, inputs, "footprint inputs");
    const rhi::BufferHandle out = test::readbackBuffer(gpu, count * sizeof(float4), "footprint outputs");
    const shared::TextureFootprintTestParams params{
        .inputs = gpu.resources->buffer(in).address,
        .outputs = gpu.resources->buffer(out).address,
        .count = count,
        .pad0 = 0,
    };
    test::runKernel(gpu, test::createKernel(gpu, "tests.TextureFootprint"), params, count, {in}, {out});
    std::vector<float4> results = test::readBuffer<float4>(gpu, out, count);
    gpu.resources->destroy(in);
    gpu.resources->destroy(out);
    return results;
}

} // namespace

TEST_CASE("primary hits' UV gradients follow the pixel footprint on a facing triangle, a glancing floor and a parallel "
          "ray") {
    runGpuTest([](GpuContext& gpu) {
        constexpr float kStep = 1.0F / 1024.0F; // the image-plane step between pixels at view z = 1
        const float3 origin{0.0F, 0.0F, 0.0F};
        // A camera-facing triangle at z = -2 whose U runs along x and V along y, one unit each per two meters.
        const FootprintCase facing{
            .corners = {float3{-1.0F, -1.0F, -2.0F}, float3{1.0F, -1.0F, -2.0F}, float3{-1.0F, 1.0F, -2.0F}},
            .uvs = {float2{0.0F, 0.0F}, float2{1.0F, 0.0F}, float2{0.0F, 1.0F}},
            .origin = origin,
            .direction = float3{0.1F, 0.2F, -1.0F},
            .directionDx = float3{0.1F + kStep, 0.2F, -1.0F},
            .directionDy = float3{0.1F, 0.2F - kStep, -1.0F},
        };
        // A floor a meter below the camera, seen at a glancing angle far down -z.
        const FootprintCase glancing{
            .corners = {float3{-5.0F, -1.0F, 0.0F}, float3{5.0F, -1.0F, 0.0F}, float3{-5.0F, -1.0F, -50.0F}},
            .uvs = {float2{0.0F, 0.0F}, float2{10.0F, 0.0F}, float2{0.0F, 50.0F}},
            .origin = origin,
            .direction = float3{0.02F, -0.05F, -1.0F},
            .directionDx = float3{0.02F + kStep, -0.05F, -1.0F},
            .directionDy = float3{0.02F, -0.05F - kStep, -1.0F},
        };
        // A ray along the floor: no intersection, no gradients.
        FootprintCase parallel = glancing;
        parallel.directionDx = float3{0.02F, 0.0F, -1.0F};
        const std::vector<float4> results = runFootprints(gpu, {facing, glancing, parallel});

        for (size_t i = 0; i < 2; ++i) {
            const FootprintCase& c = i == 0 ? facing : glancing;
            CAPTURE(i);
            const float2 hit = uvAlong(c, c.direction);
            const float2 dx = uvAlong(c, c.directionDx);
            const float2 dy = uvAlong(c, c.directionDy);
            const float2 expectedDx{dx.x - hit.x, dx.y - hit.y};
            const float2 expectedDy{dy.x - hit.x, dy.y - hit.y};
            const float scale = std::max(
                {std::abs(expectedDx.x), std::abs(expectedDx.y), std::abs(expectedDy.x), std::abs(expectedDy.y)});
            CHECK(std::abs(results[i].x - expectedDx.x) <= 1e-3F * scale);
            CHECK(std::abs(results[i].y - expectedDx.y) <= 1e-3F * scale);
            CHECK(std::abs(results[i].z - expectedDy.x) <= 1e-3F * scale);
            CHECK(std::abs(results[i].w - expectedDy.y) <= 1e-3F * scale);
        }
        // The facing triangle's step is the pixel's footprint over the UV's scale: 2 m away, 2 m per unit.
        CHECK(results[0].x == doctest::Approx(kStep).epsilon(1e-3));
        CHECK(std::abs(results[0].y) < 1e-6F);
        // The glancing floor stretches the footprint in depth (V) far more than across (U): the anisotropy hardware
        // filtering resolves.
        CHECK(std::abs(results[1].w) > 10.0F * std::abs(results[1].x));
        // The parallel ray leaves both gradients zero.
        CHECK(results[2].x == 0.0F);
        CHECK(results[2].y == 0.0F);
        CHECK(results[2].z == 0.0F);
        CHECK(results[2].w == 0.0F);
    });
}
