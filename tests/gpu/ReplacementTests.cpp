// Primary surface replacement where the glass and dispersion batch fixed it by eye (decisions 0202 and 0203), on
// glass_seams: the noise of each fixed region against an ordinary region of the same view, one frame of the raw lit
// view (no denoiser, no resolve) seed against seed. A region that falls back to the path image (one path sample a
// pixel) is noisier than one replaced; each bound sits between the fix's ratio and the ratio with the fix removed.

#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "RestirRunner.h"
#include "core/Math.h"
#include "renderer/RealtimeFrame.h"
#include "scene/Package.h"
#include "scene/SceneGraph.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <map>
#include <numbers>
#include <optional>
#include <random>
#include <vector>

using namespace vcpt;
using namespace vcpt::test;

namespace {

constexpr VkExtent2D kSize{.width = 320, .height = 180};
constexpr uint32_t kSeeds = 4; // two pairs
constexpr uint32_t kWarmFrames = 8;
constexpr uint32_t kHistoryWarmFrames = 48; // the glass layer history test's, the cache warmed
constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;

// glass_seams' geometry (tools/scenes/make_test_scenes.py).
constexpr float3 kSlabLo{-0.6F, -0.005F, 1.0F};
constexpr float3 kSlabHi{0.6F, 0.9F, 1.1F};
constexpr float kSlabIor = 1.5F;
constexpr float kMirrorZ = -1.0F;
constexpr float kMirrorX0 = -1.4F;
constexpr float kMirrorX1 = 0.2F;
constexpr float kMirrorY0 = 0.2F;
constexpr float kMirrorY1 = 1.8F;
// glass_guide's.
constexpr float3 kGuideLo{-1.5F, 0.6F, -0.015F};
constexpr float3 kGuideHi{1.5F, 1.2F, 0.015F};

// Which region a pixel's center ray lands in; 0 is none of the measured ones.
enum class Region : uint8_t { Unmeasured, Fixed, Ordinary };

// The package's `index`th camera, placed by its node.
renderer::Camera cameraAt(const scene::Package& package, uint32_t index) {
    const std::vector<float3x4> world = scene::computeWorldTransforms(package);
    for (uint32_t node = 0; node < package.nodes.size(); ++node) {
        if (package.nodes[node].camera != scene::kNone && index-- == 0) {
            return {.viewToWorld = world[node], .verticalFov = package.cameras[package.nodes[node].camera].verticalFov};
        }
    }
    FAIL("the package has too few cameras");
    return {};
}

// Where a ray meets the plane z = `z` (ahead of it), or nothing.
std::optional<float3> atZ(const Ray& ray, float z) {
    if (std::abs(ray.direction.z) < 1e-6F) {
        return std::nullopt;
    }
    const float t = (z - ray.origin.z) / ray.direction.z;
    if (!(t > 0.0F)) {
        return std::nullopt;
    }
    return ray.origin + (ray.direction * t);
}

bool inside(float value, float lo, float hi, float margin) {
    return value > lo + margin && value < hi - margin;
}

// Whether a ray meets an axis-aligned box ahead of it (the slab method).
bool hitsBox(const Ray& ray, const float3& lo, const float3& hi) {
    float near = 0.0F;
    float far = 1e30F;
    for (int axis = 0; axis < 3; ++axis) {
        const float origin = axis == 0 ? ray.origin.x : axis == 1 ? ray.origin.y : ray.origin.z;
        const float direction = axis == 0 ? ray.direction.x : axis == 1 ? ray.direction.y : ray.direction.z;
        const float a = axis == 0 ? lo.x : axis == 1 ? lo.y : lo.z;
        const float c = axis == 0 ? hi.x : axis == 1 ? hi.y : hi.z;
        if (std::abs(direction) < 1e-9F) {
            if (origin < a || origin > c) {
                return false;
            }
            continue;
        }
        const float t0 = (a - origin) / direction;
        const float t1 = (c - origin) / direction;
        near = std::max(near, std::min(t0, t1));
        far = std::min(far, std::max(t0, t1));
    }
    return near <= far;
}

// Each pixel's region by `classify`, kept only where its 3 x 3 neighborhood agrees (edges and their jitter left out).
std::vector<Region> regions(const renderer::Camera& camera, const auto& classify) {
    std::vector<Region> raw(size_t{kSize.width} * kSize.height);
    for (uint32_t y = 0; y < kSize.height; ++y) {
        for (uint32_t x = 0; x < kSize.width; ++x) {
            const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, uint2{kSize.width, kSize.height},
                                      float2{static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
            raw[(size_t{y} * kSize.width) + x] = classify(ray);
        }
    }
    std::vector<Region> kept(raw.size(), Region::Unmeasured);
    for (uint32_t y = 1; y + 1 < kSize.height; ++y) {
        for (uint32_t x = 1; x + 1 < kSize.width; ++x) {
            const Region center = raw[(size_t{y} * kSize.width) + x];
            bool agree = true;
            for (uint32_t dy = 0; dy < 3; ++dy) {
                for (uint32_t dx = 0; dx < 3; ++dx) {
                    agree = agree && raw[(size_t{y + dy - 1} * kSize.width) + (x + dx - 1)] == center;
                }
            }
            kept[(size_t{y} * kSize.width) + x] = agree ? center : Region::Unmeasured;
        }
    }
    return kept;
}

// One frame's lit luminance after kWarmFrames still frames at pixel centers, per seed.
std::array<std::vector<float>, kSeeds> frames(GpuContext& gpu, const scene::Package& package,
                                              const renderer::Camera& camera, renderer::RealtimeSettings settings) {
    settings.denoise = false;
    settings.resolve = false;
    std::array<std::vector<float>, kSeeds> luminances;
    for (uint32_t seed = 0; seed < kSeeds; ++seed) {
        RestirRunner runner(gpu, package, kSize);
        settings.seed = seed;
        std::mt19937 random(seed);
        LightImages last;
        runner.readImages(false);
        runner.render(camera, settings, kWarmFrames, random, last, false);
        runner.readImages(true);
        runner.render(camera, settings, 1, random, last, false, true);
        CHECK(runner.finiteReports().empty());
        REQUIRE(!last.litMean.empty());
        luminances[seed].resize(last.litMean.size());
        for (size_t i = 0; i < last.litMean.size(); ++i) {
            luminances[seed][i] = luminance(float3{last.litMean[i].x, last.litMean[i].y, last.litMean[i].z});
        }
    }
    return luminances;
}

struct Noise {
    double fixed = 0.0;    // the median relative seed-to-seed difference in the fixed region
    double ordinary = 0.0; // and in the ordinary one
    size_t fixedPixels = 0;
    size_t ordinaryPixels = 0;
};

// Each seed pair's |a - b| / (a + b) at each pixel, its median over a region: the raw frame's typical relative noise.
// A median, since the raw frame's rare fireflies (a few pixels of the room) would decide a mean of squares; a region
// shaded at one path sample a pixel is noisy at most of its pixels, which moves the median. A pixel black in both
// seeds counts as the largest difference, 1: as 0, a regression that blacked out the fixed region read as noiseless
// and passed.
Noise noise(const std::array<std::vector<float>, kSeeds>& luminances, const std::vector<Region>& mask) {
    std::array<std::vector<double>, 3> differences;
    std::array<size_t, 3> count{};
    for (size_t i = 0; i < mask.size(); ++i) {
        for (uint32_t pair = 0; pair < kSeeds; pair += 2) {
            const double a = luminances[pair][i];
            const double b = luminances[pair + 1][i];
            differences[static_cast<size_t>(mask[i])].push_back(a + b > 0.0 ? std::abs(a - b) / (a + b) : 1.0);
        }
        ++count[static_cast<size_t>(mask[i])];
    }
    const auto median = [](std::vector<double>& values) {
        if (values.empty()) {
            return 0.0;
        }
        const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
        std::nth_element(values.begin(), middle, values.end());
        return *middle;
    };
    return {.fixed = median(differences[static_cast<size_t>(Region::Fixed)]),
            .ordinary = median(differences[static_cast<size_t>(Region::Ordinary)]),
            .fixedPixels = count[static_cast<size_t>(Region::Fixed)],
            .ordinaryPixels = count[static_cast<size_t>(Region::Ordinary)]};
}

Noise measure(GpuContext& gpu, const scene::Package& package, uint32_t cameraIndex,
              const renderer::RealtimeSettings& settings, const auto& classify) {
    const renderer::Camera camera = cameraAt(package, cameraIndex);
    const std::vector<Region> mask = regions(camera, classify);
    return noise(frames(gpu, package, camera, settings), mask);
}

// Two consecutive frames' lit luminance on glass_seams' first camera after kHistoryWarmFrames, every frame through a
// uniform jitter: the glass layer's tests' frames.
std::array<std::vector<float>, 2> twoFrames(GpuContext& gpu, const scene::Package& package,
                                            const renderer::Camera& camera,
                                            const renderer::RealtimeSettings& settings) {
    RestirRunner runner(gpu, package, kSize);
    std::mt19937 random(7);
    LightImages last;
    runner.readImages(false);
    runner.render(camera, settings, kHistoryWarmFrames, random, last, true);
    std::array<std::vector<float>, 2> luminances;
    runner.readImages(true);
    for (std::vector<float>& frame : luminances) {
        runner.render(camera, settings, 1, random, last, true, true);
        CHECK(runner.finiteReports().empty());
        REQUIRE(!last.litMean.empty());
        frame.resize(last.litMean.size());
        for (size_t i = 0; i < frame.size(); ++i) {
            frame[i] = luminance(float3{last.litMean[i].x, last.litMean[i].y, last.litMean[i].z});
        }
    }
    return luminances;
}

// The glass's leftover light alone in those frames: each less the same frame without glass reflections (the rest of
// the frame takes the same decisions).
std::array<std::vector<float>, 2> leftoverFrames(GpuContext& gpu, const scene::Package& package,
                                                 const renderer::Camera& camera,
                                                 const renderer::RealtimeSettings& settings) {
    renderer::RealtimeSettings none = settings;
    none.glassReflections = false;
    const std::array<std::vector<float>, 2> base = twoFrames(gpu, package, camera, none);
    std::array<std::vector<float>, 2> light = twoFrames(gpu, package, camera, settings);
    for (size_t frame = 0; frame < 2; ++frame) {
        for (size_t i = 0; i < light[frame].size(); ++i) {
            light[frame][i] = std::max(light[frame][i] - base[frame][i], 0.0F);
        }
    }
    return light;
}

// The slab's pixels on glass_seams' first camera.
std::vector<Region> slabMask(const renderer::Camera& camera) {
    return regions(camera,
                   [](const Ray& ray) { return hitsBox(ray, kSlabLo, kSlabHi) ? Region::Fixed : Region::Unmeasured; });
}

// The reference's luminance, emission included.
std::vector<float> referenceLuminance(GpuContext& gpu, const scene::Package& package, const renderer::Camera& camera,
                                      uint32_t samples) {
    ReferenceRunner runner(gpu, package, kSize);
    const Means means = runner.render(camera, {.maxBounces = 64}, samples);
    std::vector<float> luminances;
    luminances.reserve(means.emission.size());
    for (size_t i = 0; i < means.emission.size(); ++i) {
        const float4 sum = means.emission[i] + means.direct[i] + means.indirect[i];
        luminances.push_back(luminance(float3{sum.x, sum.y, sum.z}));
    }
    return luminances;
}

} // namespace

// The floor under a slab standing on it, seen through the slab (decision 0202): a chain inside glass that meets a
// surface other than the glass ends there, as the reference sees it. Falling back to the glass face shaded that seam
// at one path sample a pixel, a line of speckles along the Backrooms' window slab's foot. Fixed: the pixels whose
// refracted ray meets the floor inside the slab against those whose ray leaves by the back face. That floor is lit
// only through the glass, so it stays noisier than the rest. Measured 2026-12-08: ratio 5.99; with the fix removed
// (the chain falling back to the glass face) 13.31.
TEST_CASE("replacement through a slab ends on the floor under it, with no seam of speckles") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_seams");
        const Noise measured = measure(gpu, package, 0, {}, [](const Ray& ray) {
            const std::optional<float3> front = atZ(ray, kSlabLo.z);
            if (!front || ray.direction.z <= 0.0F || !inside(front->x, kSlabLo.x, kSlabHi.x, 0.02F) ||
                !inside(front->y, 0.0F, kSlabHi.y, 0.0F)) {
                return Region::Unmeasured;
            }
            // Snell's law at the front face, whose normal is -z.
            const float3 normal{0.0F, 0.0F, -1.0F};
            const float eta = 1.0F / kSlabIor;
            const float cosIn = -dot(ray.direction, normal);
            const float sin2Out = eta * eta * (1.0F - (cosIn * cosIn));
            const float3 inward = (ray.direction * eta) + (normal * ((eta * cosIn) - std::sqrt(1.0F - sin2Out)));
            const float toBack = (kSlabHi.z - front->z) / inward.z;
            const float toFloor = inward.y < 0.0F ? -front->y / inward.y : 1e30F;
            if (std::abs(toBack - toFloor) * std::abs(inward.y) < 0.004F) {
                return Region::Unmeasured; // the floor's edge at the back face
            }
            return toFloor < toBack ? Region::Fixed : Region::Ordinary;
        });
        MESSAGE(std::format("glass_seams' slab foot: noise {:.4g} on the floor under the slab ({} pixels), {:.4g} "
                            "through the slab ({} pixels), ratio {:.2f}",
                            measured.fixed, measured.fixedPixels, measured.ordinary, measured.ordinaryPixels,
                            measured.fixed / measured.ordinary));
        CHECK(measured.fixedPixels > 200);
        CHECK(measured.ordinaryPixels > 2000);
        CHECK(measured.fixed < 9.0 * measured.ordinary);
    });
}

// A double-sided mirror seen from behind (decision 0202) is a mirror on that side too, as the shading takes it, and is
// replaced from either side. Before, its back showed the path image. Fixed: the mirror's back against the room seen
// directly around it. Measured 2026-12-08: ratio 1.56; with the fix removed 4.19.
TEST_CASE("replacement takes a double-sided mirror from behind") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_seams");
        const Noise measured = measure(gpu, package, 1, {}, [](const Ray& ray) {
            const std::optional<float3> hit = atZ(ray, kMirrorZ);
            const bool mirror =
                hit && inside(hit->x, kMirrorX0, kMirrorX1, 0.0F) && inside(hit->y, kMirrorY0, kMirrorY1, 0.0F);
            return mirror ? Region::Fixed : Region::Ordinary;
        });
        MESSAGE(std::format("glass_seams' mirror from behind: noise {:.4g} in the mirror ({} pixels), {:.4g} in the "
                            "room around it ({} pixels), ratio {:.2f}",
                            measured.fixed, measured.fixedPixels, measured.ordinary, measured.ordinaryPixels,
                            measured.fixed / measured.ordinary));
        CHECK(measured.fixedPixels > 5000);
        CHECK(measured.ordinaryPixels > 5000);
        CHECK(measured.fixed < 2.5 * measured.ordinary);
    });
}

// Glass seen in a mirror (decision 0203) is replaced through, as glass seen directly: before, its face was the
// replacement's record, shaded at one path sample a pixel, a grainy rectangle in a clean mirror. Fixed: the slab in
// the mirror against the room in the mirror; `RealtimeSettings::glassInMirrors` off brings the old behavior back.
// Measured 2026-12-08: ratio 1.43, and 3.25 with it off.
TEST_CASE("replacement crosses glass seen in a mirror") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_seams");
        const auto classify = [](const Ray& ray) {
            const std::optional<float3> hit = atZ(ray, kMirrorZ);
            if (!hit || ray.direction.z >= 0.0F || !inside(hit->x, kMirrorX0, kMirrorX1, 0.0F) ||
                !inside(hit->y, kMirrorY0, kMirrorY1, 0.0F)) {
                return Region::Unmeasured;
            }
            const Ray reflected{.origin = *hit, .direction = {ray.direction.x, ray.direction.y, -ray.direction.z}};
            const std::optional<float3> slab = atZ(reflected, kSlabLo.z);
            const bool onSlab =
                slab && inside(slab->x, kSlabLo.x, kSlabHi.x, 0.03F) && inside(slab->y, 0.0F, kSlabHi.y, 0.03F);
            return onSlab ? Region::Fixed : Region::Ordinary;
        };
        const Noise measured = measure(gpu, package, 2, {}, classify);
        renderer::RealtimeSettings off;
        off.glassInMirrors = false;
        const Noise unreplaced = measure(gpu, package, 2, off, classify);
        MESSAGE(std::format("glass_seams' slab in the mirror: noise {:.4g} on the slab ({} pixels), {:.4g} on the room "
                            "in the mirror ({} pixels), ratio {:.2f}; without glassInMirrors {:.2f}",
                            measured.fixed, measured.fixedPixels, measured.ordinary, measured.ordinaryPixels,
                            measured.fixed / measured.ordinary, unreplaced.fixed / unreplaced.ordinary));
        CHECK(measured.fixedPixels > 1000);
        CHECK(measured.ordinaryPixels > 5000);
        CHECK(measured.fixed < 2.2 * measured.ordinary);
        CHECK(unreplaced.fixed > 2.2 * unreplaced.ordinary); // the check tells the two apart
    });
}

// Glass seen in a mirror past glass the camera sees first (decision 0210): the replacement enters it too, and the
// leftover light takes both objects' reflections. Before, the first object used up decision 0203's rule (no glass
// object before the mirror), so the mirrored glass was the record, shaded at one path sample a pixel: colored static in
// the Backrooms' glass room, where the thin wall's slab stands between the camera and the mirror. Here the camera
// looks through glass_seams' slab at the mirror, which shows the slab again: that image against the room in the
// mirror, both through the slab; `RealtimeSettings::glassInMirrors` off brings the old behavior back for both.
TEST_CASE("replacement crosses glass seen in a mirror past glass seen first") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_seams");
        const renderer::Camera camera{.viewToWorld = makeTranslation({-0.4F, 0.55F, 2.0F}),
                                      .verticalFov = 50.0F * kRadiansPerDegree};
        const auto classify = [](const Ray& ray) {
            const std::optional<float3> front = atZ(ray, kSlabHi.z);
            const std::optional<float3> hit = atZ(ray, kMirrorZ);
            if (!front || !inside(front->x, kSlabLo.x, kSlabHi.x, 0.03F) || !inside(front->y, 0.0F, kSlabHi.y, 0.03F) ||
                !hit || ray.direction.z >= 0.0F || !inside(hit->x, kMirrorX0, kMirrorX1, 0.03F) ||
                !inside(hit->y, kMirrorY0, kMirrorY1, 0.03F)) {
                return Region::Unmeasured;
            }
            const Ray reflected{.origin = *hit, .direction = {ray.direction.x, ray.direction.y, -ray.direction.z}};
            const std::optional<float3> slab = atZ(reflected, kSlabLo.z);
            const bool onSlab =
                slab && inside(slab->x, kSlabLo.x, kSlabHi.x, 0.03F) && inside(slab->y, 0.0F, kSlabHi.y, 0.03F);
            return onSlab ? Region::Fixed : Region::Ordinary;
        };
        const std::vector<Region> mask = regions(camera, classify);
        const Noise measured = noise(frames(gpu, package, camera, {}), mask);
        renderer::RealtimeSettings off;
        off.glassInMirrors = false;
        const Noise unreplaced = noise(frames(gpu, package, camera, off), mask);
        MESSAGE(std::format("glass_seams' slab in the mirror through the slab: noise {:.4g} ({} pixels), {:.4g} on the "
                            "room in the mirror ({} pixels), ratio {:.2f}; without glassInMirrors {:.2f}",
                            measured.fixed, measured.fixedPixels, measured.ordinary, measured.ordinaryPixels,
                            measured.fixed / measured.ordinary, unreplaced.fixed / unreplaced.ordinary));
        CHECK(measured.fixedPixels > 500);
        CHECK(measured.ordinaryPixels > 2000);
        CHECK(measured.fixed < 2.2 * measured.ordinary);
        CHECK(unreplaced.fixed > 2.2 * unreplaced.ordinary); // the check tells the two apart
    });
}

// Glass seen in a mirror past glass seen first, where the chain falls back to the mirrored glass's face (it enters
// mirrored_glass_fallback's box, whose other faces are rough, and can't leave): that face is the record, shaded whole,
// its reflection included, so it isn't the glass's leftover light too. Listed as the second source, its reflection was
// added twice. There the leftover light must be what it is with glassInMirrors off, whose chain stops at the same face,
// within the few percent the two settings' cache cells differ by (the leftover light reads them). Measured 2026-12-10:
// 1.036 of it, and 1.871 with the face's reflection counted twice.
TEST_CASE("a mirrored glass face the chain falls back to adds no leftover light of its own") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("mirrored_glass_fallback");
        const renderer::Camera camera = packageCamera(package);
        // Through the slab (x 0.5 to 0.55; its offset is a centimeter or two), the mirror (x = -2.99) and on to the
        // box's face toward it (x = -1.8), 5 cm in from its edges.
        const std::vector<Region> mask = regions(camera, [](const Ray& ray) {
            if (!(ray.direction.x < 0.0F)) {
                return Region::Unmeasured;
            }
            const float3 slab = ray.origin + (ray.direction * ((0.55F - ray.origin.x) / ray.direction.x));
            const float3 m = ray.origin + (ray.direction * ((-2.99F - ray.origin.x) / ray.direction.x));
            if (!inside(slab.y, 0.3F, 1.8F, 0.05F) || !inside(slab.z, 0.3F, 2.0F, 0.05F) ||
                !inside(m.y, 0.3F, 1.9F, 0.05F) || !inside(m.z, -0.8F, 0.8F, 0.05F)) {
                return Region::Unmeasured;
            }
            const float3 reflected{-ray.direction.x, ray.direction.y, ray.direction.z};
            const float3 face = m + (reflected * ((-1.8F - m.x) / reflected.x));
            return inside(face.y, 0.6F, 1.6F, 0.05F) && inside(face.z, -0.9F, -0.3F, 0.05F) ? Region::Fixed
                                                                                            : Region::Unmeasured;
        });
        renderer::RealtimeSettings off;
        off.glassInMirrors = false;
        const std::vector<float> on = leftoverFrames(gpu, package, camera, {})[0];
        const std::vector<float> without = leftoverFrames(gpu, package, camera, off)[0];
        size_t pixels = 0;
        double onSum = 0.0;
        double offSum = 0.0;
        for (size_t i = 0; i < mask.size(); ++i) {
            if (mask[i] == Region::Fixed) {
                ++pixels;
                onSum += on[i];
                offSum += without[i];
            }
        }
        MESSAGE(std::format("mirrored_glass_fallback's box in the mirror ({} pixels): leftover light {:.4f} of what it "
                            "is without glassInMirrors",
                            pixels, onSum / offSum));
        CHECK(pixels > 200);
        REQUIRE(offSum > 0.0);
        CHECK(std::abs((onSum / offSum) - 1.0) < 0.1);
    });
}

// Dispersion's bands resample the lit view only from neighbors seen through the same glass faces (decision 0200): the
// chain's key names the objects it crossed, and on flat-shaded faces (a gem's facets, which map the screen to unrelated
// places) the triangles too. A face is flat by its corners' normals: tested at the hit's interpolated normal instead,
// a smooth-shaded sphere met its facets' normals near every triangle's center, and keying those spots by their
// triangle cut the bands' view into a disc around each (the Backrooms' lead crystal ball, 2026-12-08). On
// dispersive_glass's smooth-shaded ball lens, the share of its dispersive pixels whose chain holds the commonest key.
// Measured 2026-12-08: 4753 pixels, one key; with the hit's normal deciding, 253 keys, the commonest on 0.876.
TEST_CASE("dispersion's bands key a smooth-shaded glass ball by the object, not its triangles") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("dispersive_glass");
        const renderer::Camera camera = packageCamera(package);
        constexpr VkExtent2D kBallSize{.width = 480, .height = 360};
        RestirRunner runner(gpu, package, kBallSize);
        renderer::RealtimeSettings settings;
        settings.denoise = false;
        settings.resolve = false;
        std::mt19937 random(0);
        LightImages last;
        runner.readDispersion(true);
        runner.render(camera, settings, 2, random, last, false);
        CHECK(runner.finiteReports().empty());
        REQUIRE(last.dispersionWords.size() == size_t{kBallSize.width} * kBallSize.height);
        // The ball lens (tools/scenes/make_test_scenes.py's dispersive_glass): radius 0.1 m at (0.17, 0.101, 0.25),
        // its pixels inside 0.8 of its silhouette's radius (rays that cross it twice).
        const float3 center{0.17F, 0.101F, 0.25F};
        std::map<uint32_t, size_t> keys;
        size_t pixels = 0;
        for (uint32_t y = 0; y < kBallSize.height; ++y) {
            for (uint32_t x = 0; x < kBallSize.width; ++x) {
                const Ray ray =
                    cameraRay(camera.viewToWorld, camera.verticalFov, uint2{kBallSize.width, kBallSize.height},
                              float2{static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
                const float3 toCenter = center - ray.origin;
                const float along = dot(toCenter, ray.direction);
                const float miss = length(toCenter - (ray.direction * along));
                if (along <= 0.0F || miss > 0.08F) {
                    continue;
                }
                const uint32_t word = last.dispersionWords[(size_t{y} * kBallSize.width) + x].w;
                if (word == 0xFFFFFFFFU) {
                    continue; // not seen through dispersive glass
                }
                ++keys[word & 0x0FFFFFFFU];
                ++pixels;
            }
        }
        size_t commonest = 0;
        for (const auto& [key, count] : keys) {
            commonest = std::max(commonest, count);
        }
        const double share = pixels > 0 ? static_cast<double>(commonest) / static_cast<double>(pixels) : 0.0;
        MESSAGE(
            std::format("dispersive_glass's ball lens: {} dispersive pixels, {} chain keys, the commonest on {:.3f}",
                        pixels, keys.size(), share));
        CHECK(pixels > 1000);
        CHECK(share > 0.95);
        CHECK(keys.size() <= 4); // two crossings, and a few more where the ray reflects inside
    });
}

// Dispersion's per-pixel band jitter (decision 0208): with the frame's wavelength jitter shared by every pixel, each
// band's wavelength drifted a third of the band a frame and jumped back as it wrapped, and every fringe followed at
// once: in motion, where the final resolve's clip cuts its history to the frame, the fire slid and skipped. Each pixel
// offset by its own (the R2 sequence), a few pixels hold wavelengths across each band, so a fringe's color over a small
// block no longer slides from frame to frame. Denoised frames of dispersive_glass's ball lens, still (dispersion
// resamples the denoiser's output, so the denoiser averages none of it, only the paths' noise): the change between
// consecutive frames of 4 x 4 blocks' mean chroma (R - G and B - G) relative to its size, over the fringes (the tenth
// of the ball's blocks most colored in the run's mean; elsewhere the paths' noise is most of the change), with the
// offsets and without (the switch is the breakage). Measured 2026-12-08: 0.204 with the offsets, 0.252 without, ratio
// 0.81; the ball's fire is faint, its frames' noise most of either, so the bound sits between the two. On the Backrooms
// diamond, in motion, the fire's frame-to-frame chroma change under the final resolve fell from 2.84 to 2.52 levels.
TEST_CASE("dispersion's fringes hold still with each pixel's own wavelength offset") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("dispersive_glass");
        const renderer::Camera camera = packageCamera(package);
        constexpr VkExtent2D kBallSize{.width = 480, .height = 360};
        constexpr uint32_t kTile = 4;
        const float3 center{0.17F, 0.101F, 0.25F};
        // The blocks wholly inside 0.8 of the ball's silhouette radius.
        std::vector<bool> inside(size_t{kBallSize.width / kTile} * (kBallSize.height / kTile), true);
        for (uint32_t y = 0; y < kBallSize.height; ++y) {
            for (uint32_t x = 0; x < kBallSize.width; ++x) {
                const Ray ray =
                    cameraRay(camera.viewToWorld, camera.verticalFov, uint2{kBallSize.width, kBallSize.height},
                              float2{static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
                const float3 toCenter = center - ray.origin;
                const float along = dot(toCenter, ray.direction);
                if (along <= 0.0F || length(toCenter - (ray.direction * along)) > 0.08F) {
                    inside[(size_t{y / kTile} * (kBallSize.width / kTile)) + (x / kTile)] = false;
                }
            }
        }
        const auto blocks = [&](const std::vector<float4>& radiance) {
            std::vector<float2> means(inside.size(), float2{0.0F, 0.0F});
            for (uint32_t y = 0; y < kBallSize.height; ++y) {
                for (uint32_t x = 0; x < kBallSize.width; ++x) {
                    const float4 light = radiance[(size_t{y} * kBallSize.width) + x];
                    float2& mean = means[(size_t{y / kTile} * (kBallSize.width / kTile)) + (x / kTile)];
                    mean = mean + (float2{light.x - light.y, light.z - light.y} * (1.0F / (kTile * kTile)));
                }
            }
            return means;
        };
        const auto change = [&](bool pixelJitter) {
            RestirRunner runner(gpu, package, kBallSize);
            renderer::RealtimeSettings settings;
            settings.resolve = false;
            settings.dispersionPixelJitter = pixelJitter;
            std::mt19937 random(0);
            LightImages last;
            runner.readImages(false);
            runner.render(camera, settings, 32, random, last, false);
            runner.readImages(true);
            std::vector<std::vector<float2>> frames;
            for (uint32_t frame = 0; frame < 9; ++frame) {
                runner.render(camera, settings, 1, random, last, false, true);
                REQUIRE(last.radiance.size() == size_t{kBallSize.width} * kBallSize.height);
                frames.push_back(blocks(last.radiance));
            }
            CHECK(runner.finiteReports().empty());
            std::vector<std::pair<float, size_t>> colored;
            for (size_t i = 0; i < inside.size(); ++i) {
                if (inside[i]) {
                    float2 mean{0.0F, 0.0F};
                    for (const std::vector<float2>& frame : frames) {
                        mean = mean + (frame[i] * (1.0F / static_cast<float>(frames.size())));
                    }
                    colored.emplace_back(length(mean), i);
                }
            }
            std::ranges::sort(colored, std::greater<>());
            colored.resize(colored.size() / 10);
            double difference = 0.0;
            double size = 0.0;
            for (size_t frame = 1; frame < frames.size(); ++frame) {
                for (const auto& [strength, i] : colored) {
                    difference += static_cast<double>(length(frames[frame][i] - frames[frame - 1][i]));
                    size += static_cast<double>(length(frames[frame][i]));
                }
            }
            REQUIRE(size > 0.0);
            return difference / size;
        };
        const double on = change(true);
        const double off = change(false);
        MESSAGE(std::format("dispersive_glass's ball lens: its 4 x 4 blocks' chroma change frame to frame {:.4g} with "
                            "each pixel's own wavelength offset, {:.4g} with the frame's alone, ratio {:.2f}",
                            on, off, on / off));
        CHECK(on < 0.9 * off);
    });
}

// A chain through glass alone crosses up to 64 interfaces (decision 0207, after 0180's 32): seen end-on, a long glass
// slab is a light guide, the chain reflecting inside along it by total internal reflection, and at 32 it ran out and
// fell back to the end face, shaded by paths (a Backrooms slab's narrow end, grainy and colored under its many
// lights). glass_guide's slab (3 m long, 3 cm thick) seen 41 degrees off its end face's normal: replaced, the end face
// shows the patterned room piped along the guide; fallen back, a smooth shade. Measured by detail, the spread of the
// seeds' mean luminance across the end face against the room's own spread (the region where rays miss the guide).
// Measured 2026-12-08: 0.602; at 32 interfaces 0.278.
TEST_CASE("replacement follows a long glass guide's inner reflections to their end") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_guide");
        const renderer::Camera camera = cameraAt(package, 0);
        const std::vector<Region> mask = regions(camera, [](const Ray& ray) {
            // The ray's point on the end face's plane x = 1.5: atZ with x and z swapped.
            const std::optional<float3> face =
                atZ(Ray{.origin = {ray.origin.z, ray.origin.y, ray.origin.x},
                        .direction = {ray.direction.z, ray.direction.y, ray.direction.x}},
                    kGuideHi.x);
            if (face && ray.direction.x < 0.0F && inside(face->y, kGuideLo.y, kGuideHi.y, 0.02F) &&
                inside(face->x, kGuideLo.z, kGuideHi.z, 0.0F)) {
                return Region::Fixed;
            }
            return hitsBox(ray, kGuideLo, kGuideHi) ? Region::Unmeasured : Region::Ordinary;
        });
        const std::array<std::vector<float>, kSeeds> luminances = frames(gpu, package, camera, {});
        // Each region's coefficient of variation across its pixels, of the seeds' mean.
        std::array<double, 3> sum{};
        std::array<double, 3> squares{};
        std::array<size_t, 3> count{};
        for (size_t i = 0; i < mask.size(); ++i) {
            double mean = 0.0;
            for (const std::vector<float>& image : luminances) {
                mean += image[i];
            }
            mean /= kSeeds;
            const auto region = static_cast<size_t>(mask[i]);
            sum[region] += mean;
            squares[region] += mean * mean;
            ++count[region];
        }
        const auto spread = [&](Region which) {
            const auto region = static_cast<size_t>(which);
            const double mean = sum[region] / static_cast<double>(count[region]);
            return std::sqrt(std::max(squares[region] / static_cast<double>(count[region]) - (mean * mean), 0.0)) /
                   mean;
        };
        const double face = spread(Region::Fixed);
        const double room = spread(Region::Ordinary);
        MESSAGE(
            std::format("glass_guide's end: its luminance's spread {:.4f} on the end face ({} pixels), {:.4f} in the "
                        "room past the glass ({} pixels), ratio {:.3f}",
                        face, count[static_cast<size_t>(Region::Fixed)], room,
                        count[static_cast<size_t>(Region::Ordinary)], face / room));
        CHECK(count[static_cast<size_t>(Region::Fixed)] > 500);
        CHECK(count[static_cast<size_t>(Region::Ordinary)] > 5000);
        CHECK(face > 0.44 * room);
    });
}

// Past kGlassInterfaces inside glass the chain carries no light (decision 0211), as the reference's paths end at their
// 64 vertices: glass_guide's end seen 65 degrees off its normal pipes the view along the guide in about 76 total
// internal reflections. Before, the chain fell back to the end face, shaded at one path sample a pixel, whose paths
// rarely leave the guide: black with sparse speckles in each raw frame (a Backrooms walk past the thin wall's end). Now
// the end face shows its own reflections (the leftover light). The share of the end face's pixels near black in each
// raw frame, under 2% of the room's mean. Measured 2026-12-09: 0.000 now; 0.873 with the fallback.
TEST_CASE("a glass chain past its interface cap ends dark, not shaded by paths") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_guide");
        const renderer::Camera camera{.viewToWorld =
                                          mulAffine(makeTranslation({1.5F + (0.15F * 0.4226F), 0.9F, 0.15F * 0.9063F}),
                                                    makeRotation({0.0F, 1.0F, 0.0F}, 25.0F * kRadiansPerDegree)),
                                      .verticalFov = 50.0F * kRadiansPerDegree};
        const std::vector<Region> mask = regions(camera, [](const Ray& ray) {
            const std::optional<float3> face =
                atZ(Ray{.origin = {ray.origin.z, ray.origin.y, ray.origin.x},
                        .direction = {ray.direction.z, ray.direction.y, ray.direction.x}},
                    kGuideHi.x);
            if (face && ray.direction.x < 0.0F && inside(face->y, kGuideLo.y, kGuideHi.y, 0.02F) &&
                inside(face->x, kGuideLo.z, kGuideHi.z, 0.002F)) {
                return Region::Fixed;
            }
            return hitsBox(ray, kGuideLo, kGuideHi) ? Region::Unmeasured : Region::Ordinary;
        });
        const std::array<std::vector<float>, kSeeds> luminances = frames(gpu, package, camera, {});
        size_t dark = 0;
        size_t face = 0;
        for (const std::vector<float>& image : luminances) {
            double roomSum = 0.0;
            size_t room = 0;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] == Region::Ordinary) {
                    roomSum += image[i];
                    ++room;
                }
            }
            const double threshold = 0.02 * roomSum / static_cast<double>(std::max<size_t>(room, 1));
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] == Region::Fixed) {
                    dark += image[i] < threshold ? 1 : 0;
                    ++face;
                }
            }
        }
        const double share = static_cast<double>(dark) / static_cast<double>(std::max<size_t>(face, 1));
        MESSAGE(std::format("glass_guide's end at 65 degrees: {:.3f} of the end face's pixels near black ({} pixels "
                            "over {} seeds)",
                            share, face, kSeeds));
        CHECK(face > 2000);
        CHECK(share < 0.1);
    });
}

// A chain that leaves the glass and meets nothing (decision 0240) ends dark, like one past its interface cap: what the
// glass reflects is its leftover light, found whole every frame. brilliant_diamond from inside its open room: over a
// third of the diamond looks back out of the room. Before, those facets fell back to the front face, shaded at one path
// sample a pixel: bright grain on black. The raw frames' difference between seeds over the diamond, relative to its
// light, and the room's beside it, which is raw path tracing.
TEST_CASE("a glass chain that leaves the scene ends dark, not shaded by paths") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("brilliant_diamond");
        // The scene's own camera faces +z from z = -0.8; here from 0.48 m nearer, 12 degrees down.
        const renderer::Camera camera{
            .viewToWorld = mulAffine(makeTranslation({0.278F, 0.273F, -0.32F}),
                                     mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 180.0F * kRadiansPerDegree),
                                               makeRotation({1.0F, 0.0F, 0.0F}, -12.0F * kRadiansPerDegree))),
            .verticalFov = cameraAt(package, 0).verticalFov};
        const std::array<std::vector<float>, kSeeds> luminances = frames(gpu, package, camera, {});
        // [diamond, room]: an ellipse on the diamond, and the walls on both sides of it.
        std::array<double, 2> difference{};
        std::array<double, 2> sum{};
        for (uint32_t y = 0; y < kSize.height; ++y) {
            for (uint32_t x = 0; x < kSize.width; ++x) {
                const float u = (((static_cast<float>(x) + 0.5F) / static_cast<float>(kSize.width)) - 0.497F) / 0.18F;
                const float v = (((static_cast<float>(y) + 0.5F) / static_cast<float>(kSize.height)) - 0.523F) / 0.3F;
                const bool diamond = (u * u) + (v * v) < 1.0F;
                if (!diamond && std::abs(u) < 1.2F) {
                    continue;
                }
                const size_t region = diamond ? 0 : 1;
                const size_t i = (size_t{y} * kSize.width) + x;
                for (size_t seed = 0; seed + 1 < kSeeds; seed += 2) {
                    difference[region] += std::abs(luminances[seed][i] - luminances[seed + 1][i]);
                    sum[region] += 0.5 * (luminances[seed][i] + luminances[seed + 1][i]);
                }
            }
        }
        const double diamond = difference[0] / sum[0];
        const double room = difference[1] / sum[1];
        MESSAGE(std::format("raw frames' difference between seeds over the light: the diamond {:.3f}, the room {:.3f}",
                            diamond, room));
        CHECK(diamond < 0.3);
    });
}

// Solid glass that glows: the camera sees its faces' own emission, which the chain through the glass leaves to the
// leftover light. brilliant_diamond's gem given 20 nits: the light the glow adds over the gem, in the real-time frame
// over the reference's.
TEST_CASE("solid glass that glows keeps its glow under replacement") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package plain = loadCooked("brilliant_diamond");
        scene::Package glowing = plain;
        const auto material = std::ranges::find(glowing.materials, "diamond", &scene::Material::name);
        REQUIRE(material != glowing.materials.end());
        material->emissiveFactor = {.x = 1.0F, .y = 1.0F, .z = 1.0F};
        material->emissiveStrength = 20.0F;
        const renderer::Camera camera{
            .viewToWorld = mulAffine(makeTranslation({0.278F, 0.273F, -0.32F}),
                                     mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 180.0F * kRadiansPerDegree),
                                               makeRotation({1.0F, 0.0F, 0.0F}, -12.0F * kRadiansPerDegree))),
            .verticalFov = cameraAt(plain, 0).verticalFov};
        const auto overGem = [](const auto& at) {
            double sum = 0.0;
            for (uint32_t y = 0; y < kSize.height; ++y) {
                for (uint32_t x = 0; x < kSize.width; ++x) {
                    const float u =
                        (((static_cast<float>(x) + 0.5F) / static_cast<float>(kSize.width)) - 0.497F) / 0.15F;
                    const float v =
                        (((static_cast<float>(y) + 0.5F) / static_cast<float>(kSize.height)) - 0.523F) / 0.25F;
                    if ((u * u) + (v * v) < 1.0F) {
                        sum += at((size_t{y} * kSize.width) + x);
                    }
                }
            }
            return sum;
        };
        const auto reference = [&](const scene::Package& package) {
            ReferenceRunner runner(gpu, package, kSize);
            const Means means = runner.render(camera, {.maxBounces = 64}, 256);
            return overGem([&](size_t i) {
                const float4 light = means.emission[i] + means.direct[i] + means.indirect[i];
                return static_cast<double>(luminance(float3{light.x, light.y, light.z}));
            });
        };
        const auto realtime = [&](const scene::Package& package) {
            const std::array<std::vector<float>, kSeeds> luminances = frames(gpu, package, camera, {});
            return overGem([&](size_t i) {
                double mean = 0.0;
                for (const std::vector<float>& seed : luminances) {
                    mean += seed[i] / static_cast<double>(kSeeds);
                }
                return mean;
            });
        };
        const double expected = reference(glowing) - reference(plain);
        const double found = realtime(glowing) - realtime(plain);
        MESSAGE(std::format("the glow's light over the gem: {:.3f} of the reference's", found / expected));
        CHECK(expected > 0.0);
        CHECK(found == doctest::Approx(expected).epsilon(0.05));
    });
}

// The glow stays on the glass's face while the camera moves (decision 0240's second amendment): glowing_glass's checker
// in a strafe of 6 mm a frame, the last frame against the reference at its pose. In the glass layer, whose history is
// read where the front reflection's image was, the pattern smeared.
TEST_CASE("glass that glows in a pattern keeps it sharp in a strafe") {
    runGpuTest([](GpuContext& gpu) {
        constexpr uint32_t kMove = 24;
        const scene::Package package = loadCooked("glowing_glass");
        const renderer::Camera start = test::packageCamera(package);
        const auto moved = [&](uint32_t frame) {
            renderer::Camera camera = start;
            camera.viewToWorld[0][3] += 0.006F * (static_cast<float>(frame) - static_cast<float>(kMove));
            return camera;
        };
        std::vector<float4> reference;
        {
            ReferenceRunner runner(gpu, package, kSize);
            const Means means = runner.render(start, {.maxBounces = 64}, 1024);
            for (size_t i = 0; i < means.emission.size(); ++i) {
                reference.push_back(means.emission[i] + means.direct[i] + means.indirect[i]);
            }
        }
        std::mt19937 random(1);
        LightImages images;
        RestirRunner runner(gpu, package, kSize);
        runner.appJitter(true);
        runner.render(moved(0), {.seed = 7}, 64, random, images);
        for (uint32_t frame = 1; frame <= kMove; ++frame) {
            runner.render(moved(frame), {.seed = 7}, 1, random, images, true, true);
        }
        // The middle of the slab, wholly inside its face.
        double error = 0.0;
        double sum = 0.0;
        for (uint32_t y = (kSize.height * 2) / 5; y < (kSize.height * 3) / 5; ++y) {
            for (uint32_t x = (kSize.width * 2) / 5; x < (kSize.width * 3) / 5; ++x) {
                const size_t i = (size_t{y} * kSize.width) + x;
                const auto level = [&](const std::vector<float4>& image) {
                    return static_cast<double>(luminance(float3{image[i].x, image[i].y, image[i].z}));
                };
                error += std::abs(level(images.radiance) - level(reference));
                sum += level(reference);
            }
        }
        MESSAGE(std::format("the checker's glow in a strafe: mean absolute error {:.4f} of the reference's light",
                            error / sum));
        // Measured 2026-12-21: 0.139, and 0.615 with the glow in the layer. A frame without the resolve reads 0.167,
        // its one sample a pixel at the squares' edges, and a still camera 0.037.
        CHECK(error / sum < 0.2);
    });
}

// The glow of dispersive glass is on its face, not behind it, so the dispersion bands (passes.Dispersion), which move
// what is seen through the glass by wavelength, must leave it alone: glowing_glass's white checker in its gray room,
// with a strong dispersion and seen at 60 degrees, where the bands lie farthest apart, stays without color.
TEST_CASE("dispersive glass that glows keeps its glow white") {
    runGpuTest([](GpuContext& gpu) {
        scene::Package package = loadCooked("glowing_glass");
        const auto material = std::ranges::find(package.materials, "glowing glass", &scene::Material::name);
        REQUIRE(material != package.materials.end());
        material->dispersion = 5.0F;
        const renderer::Camera camera{.viewToWorld =
                                          mulAffine(makeTranslation({-1.4F, 1.0F, 0.2F}),
                                                    makeRotation({0.0F, 1.0F, 0.0F}, 240.3F * kRadiansPerDegree)),
                                      .verticalFov = test::packageCamera(package).verticalFov};
        std::mt19937 random(1);
        LightImages images;
        RestirRunner runner(gpu, package, kSize);
        runner.appJitter(true);
        runner.render(camera, {.seed = 7}, 64, random, images);
        runner.render(camera, {.seed = 7}, 64, random, images, true, true);
        // The middle of the slab, wholly inside its face.
        double color = 0.0;
        double sum = 0.0;
        for (uint32_t y = (kSize.height * 2) / 5; y < (kSize.height * 3) / 5; ++y) {
            for (uint32_t x = (kSize.width * 2) / 5; x < (kSize.width * 3) / 5; ++x) {
                const float4 light = images.litMean[(size_t{y} * kSize.width) + x];
                color += std::abs(light.x - light.z);
                sum += luminance(float3{light.x, light.y, light.z});
            }
        }
        MESSAGE(std::format("red less blue over the glowing dispersive slab: {:.4f} of its light", color / sum));
        // Measured 2026-12-21: 0.0010, and 0.0631 with the glow left in what the bands move.
        CHECK(color / sum < 0.01);
    });
}

// The glass's leftover light through its own history (the design notes, stage 1): the light the replaced
// chain leaves out at glass (the front face's reflection, the reflections inside) was added to each frame as found,
// undenoised; read where its mirror image was last frame and averaged, it changes less from frame to frame. The
// leftover light alone over the slab's flat front face, after the cache has warmed: the mean change between two
// consecutive frames relative to the mean light, with the history (and the layer's filter) against without. Not seed
// to seed: each seed trains its own cache cells, whose error a history of the layer doesn't average. Measured
// 2026-12-08: 0.0053 with the history and the filter, 0.0254 without (the switch is the breakage), ratio 0.21; 0.28
// with the history alone.
TEST_CASE("the glass's leftover light averages over frames in its own history") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_seams");
        const renderer::Camera camera = cameraAt(package, 0);
        const std::vector<Region> mask = slabMask(camera);
        size_t pixels = 0;
        const auto change = [&](const renderer::RealtimeSettings& settings) {
            const std::array<std::vector<float>, 2> light = leftoverFrames(gpu, package, camera, settings);
            double difference = 0.0;
            double sum = 0.0;
            pixels = 0;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] == Region::Fixed) {
                    difference += std::abs(light[0][i] - light[1][i]);
                    sum += light[0][i] + light[1][i];
                    ++pixels;
                }
            }
            return sum > 0.0 ? 2.0 * difference / sum : 0.0;
        };
        renderer::RealtimeSettings without;
        without.glassLayerHistory = false;
        const double on = change({});
        const double off = change(without);
        MESSAGE(std::format("glass_seams' slab: the leftover light's change frame to frame {:.4g} with its history, "
                            "{:.4g} without ({} pixels), ratio {:.2f}",
                            on, off, pixels, on / off));
        CHECK(pixels > 2000);
        CHECK(on < 0.5 * off);
    });
}

// What smooth glass mirrors, lit at the point (decision 0251): read from its radiance cache cell, a wall or a ceiling
// beside a lamp came back in patches with straight edges. glass_seams' lamp moved to 10 cm from the far wall, whose
// light falls off steeply under it, mirrored in the slab (its IOR raised to 2.4, so the reflection carries 17% of its
// light): the denoised frame's mean absolute luminance error over the slab against the reference, with the gathered
// light and with the cache's.
TEST_CASE("glass mirrors a wall beside a lamp with the light it has there") {
    runGpuTest([](GpuContext& gpu) {
        scene::Package package = loadCooked("glass_seams");
        for (scene::Material& material : package.materials) {
            if (material.name == "slab glass") {
                material.ior = 2.4F;
            }
        }
        for (scene::Node& node : package.nodes) {
            if (node.name == "light") {
                node.translation = node.translation + float3{0.0F, -1.2F, -2.1F};
            }
        }
        const renderer::Camera camera = cameraAt(package, 0);
        const std::vector<Region> mask = slabMask(camera);
        const std::vector<float> reference = referenceLuminance(gpu, package, camera, 2048);
        const auto error = [&](bool gather) {
            renderer::RealtimeSettings settings;
            settings.glassGatherCandidates = gather ? settings.glassGatherCandidates : 0;
            const std::array<std::vector<float>, 2> lit = twoFrames(gpu, package, camera, settings);
            double difference = 0.0;
            double sum = 0.0;
            double light = 0.0;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] == Region::Fixed) {
                    light += 0.5 * (lit[0][i] + lit[1][i]);
                    difference += std::abs((0.5F * (lit[0][i] + lit[1][i])) - reference[i]);
                    sum += reference[i];
                }
            }
            MESSAGE(std::format("{:.3f} of the reference's light", light / sum));
            return difference / sum;
        };
        const double with = error(true);
        const double without = error(false);
        MESSAGE(std::format("the slab's error against the reference: {:.4f} with the light gathered, {:.4f} from the "
                            "cache's cells, ratio {:.3f}",
                            with, without, with / without));
        CHECK(with < 0.8 * without);
    });
}

// The bounce that lights what glass mirrors passes thin glass as any path (invariant 3; decision 0251). An
// index-matched, untinted pane laid across glass_seams' room at 1.2 m must leave the wall mirrored in the slab as it
// was: most of that wall's bounced light comes down through the pane. The slab's leftover light with the pane against
// without. The mirror's plate is the pane, turned level and grown to the room.
TEST_CASE("an invisible pane takes no light from what glass mirrors") {
    runGpuTest([](GpuContext& gpu) {
        const auto light = [&](bool pane) {
            scene::Package package = loadCooked("glass_seams");
            for (scene::Material& material : package.materials) {
                if (material.name == "two-sided mirror") {
                    material.metallicFactor = 0.0F;
                    material.ior = 1.0F;
                    material.flags = VCPT_MATERIAL_THIN_GLASS;
                }
            }
            for (scene::Node& node : package.nodes) {
                if (node.name == "mirror") {
                    // A quarter turn about x takes the plate's plane z = -1 to y = 1; its middle, at x = -0.6 and
                    // y = 1, to z = 1.
                    node.rotation = {.x = std::numbers::sqrt2_v<float> / 2.0F,
                                     .y = 0.0F,
                                     .z = 0.0F,
                                     .w = std::numbers::sqrt2_v<float> / 2.0F};
                    node.scale = {.x = 3.7F, .y = 3.7F, .z = 1.0F};
                    node.translation = {.x = 2.22F, .y = pane ? 0.2F : -9.0F, .z = -3.7F};
                }
            }
            const renderer::Camera camera{.viewToWorld =
                                              mulAffine(makeTranslation({0.0F, 0.5F, 0.0F}),
                                                        makeRotation({0.0F, 1.0F, 0.0F}, 180.0F * kRadiansPerDegree)),
                                          .verticalFov = 30.0F * kRadiansPerDegree};
            const std::vector<Region> mask = slabMask(camera);
            const std::array<std::vector<float>, 2> frames = leftoverFrames(gpu, package, camera, {});
            double sum = 0.0;
            size_t pixels = 0;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] == Region::Fixed) {
                    sum += frames[0][i] + frames[1][i];
                    ++pixels;
                }
            }
            CHECK(pixels > 2000);
            return sum;
        };
        const double with = light(true);
        const double without = light(false);
        MESSAGE(std::format("the slab's leftover light with an invisible pane in the room: {:.3f} of that without",
                            with / without));
        CHECK(with > 0.97 * without);
        CHECK(with < 1.03 * without);
    });
}

// A lamp's image in what glass mirrors (decision 0251): a light sample can't find it in a smooth coat, a delta lobe, so
// the bounce brings it. glass_seams' room under a smooth clear coat, the slab at IOR 2.4 seen from low down, so its
// reflection climbs to the far wall and on to the ceiling's lamp: over the lamp's image, the light the coat adds in the
// real-time frame against the reference's. The front face carries 59% of that image (R = 0.17 against (1 - R)^2 R by
// the back one, whose reflection ends in the cache and has no lamp in it). Measured 2026-12-23: 0.519 without the glass
// layer's history and the firefly limit; 0.226 by default, where the history's firefly guard (glassLayerFireflyScale)
// trims the few bounces that take the coat; -0.005 by default with the coat's emission left out of the bounce.
TEST_CASE("glass mirrors a lamp's image in a smooth clear coat") {
    runGpuTest([](GpuContext& gpu) {
        const auto package = [](float coat) {
            scene::Package seams = loadCooked("glass_seams");
            for (scene::Material& material : seams.materials) {
                if (material.name == "slab glass") {
                    material.ior = 2.4F;
                }
                if (material.name == "patterned") {
                    material.coatWeight = coat;
                }
            }
            for (scene::Node& node : seams.nodes) {
                if (node.name == "mirror") {
                    node.translation = {.x = -1.55F, .y = 0.0F, .z = 0.0F}; // out of the reflection's way
                }
            }
            return seams;
        };
        const renderer::Camera camera{
            .viewToWorld = mulAffine(makeTranslation({0.0F, 0.3F, 0.0F}),
                                     mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 180.0F * kRadiansPerDegree),
                                               makeRotation({1.0F, 0.0F, 0.0F}, 19.0F * kRadiansPerDegree))),
            .verticalFov = 20.0F * kRadiansPerDegree};
        const std::vector<float> coated = referenceLuminance(gpu, package(1.0F), camera, 1024);
        const std::vector<float> bare = referenceLuminance(gpu, package(0.0F), camera, 1024);
        const auto added = [&](const renderer::RealtimeSettings& settings) {
            const std::array<std::vector<float>, 2> with = twoFrames(gpu, package(1.0F), camera, settings);
            const std::array<std::vector<float>, 2> without = twoFrames(gpu, package(0.0F), camera, settings);
            std::vector<double> light(with[0].size());
            for (size_t i = 0; i < light.size(); ++i) {
                light[i] = 0.5 * ((with[0][i] + with[1][i]) - (without[0][i] + without[1][i]));
            }
            return light;
        };
        renderer::RealtimeSettings unguarded;
        unguarded.glassReflectionLimit = 0.0F;
        unguarded.glassLayerHistory = false;
        const std::vector<double> guarded = added({});
        const std::vector<double> whole = added(unguarded);
        // The slab's front face at z = 1, the wall at z = -3, and the lamp at y = 2.99, 1.6 m square about the axis.
        const std::vector<Region> mask = regions(camera, [](const Ray& ray) {
            const float rise = ray.direction.y / ray.direction.z;
            const float back = (2.99F - 0.3F - (5.0F * rise)) / rise; // from the wall to the ceiling
            const float across = ray.direction.x / ray.direction.z * (5.0F + back);
            const bool lamp = hitsBox(ray, kSlabLo, kSlabHi) && rise > 0.0F && std::abs(back - 3.0F) < 0.7F &&
                              std::abs(across) < 0.7F;
            return lamp ? Region::Fixed : Region::Unmeasured;
        });
        double light = 0.0;
        double byDefault = 0.0;
        double expected = 0.0;
        size_t pixels = 0;
        for (size_t i = 0; i < mask.size(); ++i) {
            if (mask[i] == Region::Fixed) {
                light += whole[i];
                byDefault += guarded[i];
                expected += coated[i] - bare[i];
                ++pixels;
            }
        }
        MESSAGE(std::format("the lamp in the coat in the slab: {:.3f} of the reference's light, {:.3f} by "
                            "default ({} pixels)",
                            light / expected, byDefault / expected, pixels));
        CHECK(pixels > 200);
        CHECK(light > 0.4 * expected);
        CHECK(light < 0.8 * expected);
        CHECK(byDefault > 0.1 * expected);
    });
}

// The lobe filter through a pane (decision 0251): a blurred mirror's average takes pixels seen in a mirror alone. Every
// pixel behind glass is replaced, and with all of them in the mask a dark metal bar behind a pane took the light of the
// bright wall beside it. glass_seams' mirror as dark metal at roughness 0.2, seen through the slab: the mean light of
// the 12 cm inside its edge against the reference's.
TEST_CASE("a dark metal's edge seen through glass keeps the light beside it out") {
    runGpuTest([](GpuContext& gpu) {
        scene::Package package = loadCooked("glass_seams");
        for (scene::Material& material : package.materials) {
            if (material.name == "two-sided mirror") {
                material.baseColorFactor = {.x = 0.05F, .y = 0.05F, .z = 0.05F, .w = 1.0F};
                material.roughnessFactor = 0.2F;
                material.mirrorMaxRoughness = 0.4F;
            }
        }
        const renderer::Camera camera{.viewToWorld = makeTranslation({-0.1F, 0.55F, 2.0F}),
                                      .verticalFov = 30.0F * kRadiansPerDegree};
        const std::vector<Region> mask = regions(camera, [](const Ray& ray) {
            const std::optional<float3> at = atZ(ray, kMirrorZ);
            const bool edge = at && at->x > kMirrorX1 - 0.12F && at->x < kMirrorX1 - 0.015F &&
                              inside(at->y, kMirrorY0, kMirrorY1, 0.03F) && hitsBox(ray, kSlabLo, kSlabHi);
            return edge ? Region::Fixed : Region::Unmeasured;
        });
        const std::vector<float> reference = referenceLuminance(gpu, package, camera, 1024);
        const std::array<std::vector<float>, 2> lit = twoFrames(gpu, package, camera, {});
        double light = 0.0;
        double expected = 0.0;
        size_t pixels = 0;
        for (size_t i = 0; i < mask.size(); ++i) {
            if (mask[i] == Region::Fixed) {
                light += 0.5 * (lit[0][i] + lit[1][i]);
                expected += reference[i];
                ++pixels;
            }
        }
        MESSAGE(std::format("the dark metal's edge through the slab: {:.3f} of the reference's light ({} pixels)",
                            light / expected, pixels));
        CHECK(pixels > 200);
        CHECK(light < 1.15 * expected);
        CHECK(light > 0.85 * expected);
    });
}

// The glass layer's facet keys (decision 0241): its history and filter blend only pixels whose light crossed the same
// flat faces. brilliant_diamond from inside its room in a strafe of 1 mm a frame, the lit view (denoised and resolved)
// against the reference at the last pose: the mean absolute luminance difference over the diamond, relative to its
// light, with the keys and without. Without them the lamp seen through the facets smears along the front reflection's
// motion, and the filter blends the facets flat.
TEST_CASE("the glass layer keeps a gem's facets apart in a strafe") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kViewSize{.width = 640, .height = 360};
        constexpr uint32_t kStill = 60;
        constexpr uint32_t kMove = 40;
        const scene::Package package = loadCooked("brilliant_diamond");
        const auto pose = [&](uint32_t moves) {
            return renderer::Camera{
                .viewToWorld =
                    mulAffine(makeTranslation({0.278F + (0.001F * static_cast<float>(moves)), 0.273F, -0.32F}),
                              mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, 180.0F * kRadiansPerDegree),
                                        makeRotation({1.0F, 0.0F, 0.0F}, -12.0F * kRadiansPerDegree))),
                .verticalFov = cameraAt(package, 0).verticalFov};
        };
        const auto rgb = [](const float4& pixel) {
            return float3{pixel.x, pixel.y, pixel.z};
        };
        std::vector<float> reference;
        {
            ReferenceRunner runner(gpu, package, kViewSize);
            const Means means = runner.render(pose(kMove), {.maxBounces = 64}, 1024);
            for (size_t i = 0; i < means.emission.size(); ++i) {
                reference.push_back(luminance(rgb(means.emission[i] + means.direct[i] + means.indirect[i])));
            }
        }
        const auto error = [&](bool keys) {
            renderer::RealtimeSettings settings{.seed = 7};
            settings.glassLayerFacetKeys = keys;
            RestirRunner runner(gpu, package, kViewSize);
            runner.appJitter(true);
            std::mt19937 random(7);
            LightImages images;
            runner.readImages(false);
            runner.render(pose(0), settings, kStill, random, images);
            for (uint32_t i = 1; i < kMove; ++i) {
                runner.render(pose(i), settings, 1, random, images, true, true);
            }
            runner.readImages(true);
            runner.render(pose(kMove), settings, 1, random, images, true, true);
            double difference = 0.0;
            double sum = 0.0;
            for (uint32_t y = 0; y < kViewSize.height; ++y) {
                for (uint32_t x = 0; x < kViewSize.width; ++x) {
                    const float u = (((static_cast<float>(x) + 0.5F) / 640.0F) - 0.555F) / 0.17F;
                    const float v = (((static_cast<float>(y) + 0.5F) / 360.0F) - 0.523F) / 0.28F;
                    if ((u * u) + (v * v) < 1.0F) {
                        const size_t i = (size_t{y} * kViewSize.width) + x;
                        difference += std::abs(luminance(rgb(images.radiance[i])) - reference[i]);
                        sum += reference[i];
                    }
                }
            }
            return difference / sum;
        };
        const double with = error(true);
        const double without = error(false);
        MESSAGE(std::format("the diamond in a strafe against the reference, mean absolute luminance over the mean: "
                            "{:.4f} with the facet keys, {:.4f} without, ratio {:.3f}",
                            with, without, with / without));
        CHECK(with <= 0.9 * without);
    });
}

// The glass layer's spatial filter (the design notes, stage 2): after the history, the leftover light's
// remaining error is cache-cell patches, which only an average over cells removes. Its roughness over the slab, the
// mean difference of each pixel from its 3 x 3 neighborhood's mean relative to the mean light, with the filter against
// without (the switch is the breakage). Measured 2026-12-08: 0.0129 with the filter, 0.0223 without, ratio 0.58.
TEST_CASE("the glass layer's spatial filter smooths its leftover light") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_seams");
        const renderer::Camera camera = cameraAt(package, 0);
        const std::vector<Region> mask = slabMask(camera);
        const auto roughness = [&](const renderer::RealtimeSettings& settings) {
            const std::vector<float> light = leftoverFrames(gpu, package, camera, settings)[0];
            double difference = 0.0;
            double sum = 0.0;
            for (uint32_t y = 1; y + 1 < kSize.height; ++y) {
                for (uint32_t x = 1; x + 1 < kSize.width; ++x) {
                    const size_t i = (size_t{y} * kSize.width) + x;
                    if (mask[i] != Region::Fixed) {
                        continue;
                    }
                    double mean = 0.0;
                    bool whole = true;
                    for (uint32_t dy = 0; dy < 3; ++dy) {
                        for (uint32_t dx = 0; dx < 3; ++dx) {
                            const size_t j = (size_t{y + dy - 1} * kSize.width) + (x + dx - 1);
                            whole = whole && mask[j] == Region::Fixed;
                            mean += light[j] / 9.0;
                        }
                    }
                    if (whole) {
                        difference += std::abs(light[i] - mean);
                        sum += light[i];
                    }
                }
            }
            return sum > 0.0 ? difference / sum : 0.0;
        };
        renderer::RealtimeSettings unfiltered;
        unfiltered.glassLayerFilterSteps = 0;
        const double on = roughness({});
        const double off = roughness(unfiltered);
        MESSAGE(std::format("glass_seams' slab: the leftover light's roughness {:.4g} with the layer's filter, {:.4g} "
                            "without, ratio {:.2f}",
                            on, off, on / off));
        CHECK(on < 0.75 * off);
    });
}

// The glass layer's curved steps (decision 0216) take curved faces only. A flat face without a virtual depth (its
// back face seen through its front, glass seen in a mirror, a reflection with no distance) is left as found: until
// 15d27e0 it carried the same depth 0 as a curved face and was capped and blurred. glass_seams holds flat glass only,
// so the leftover light over the whole frame must not change at all with the curved steps against without. The views
// are the glass-in-mirror tests' (the slab in the mirror, and the slab in the mirror through the slab). Both renders
// leave the radiance cache's coarse cells off: in its first frame one can pass the frame cap, which keeps the samples
// whose threads came first (decision 0230's Consequences), so on a loaded GPU two identical runs differ.
TEST_CASE("the glass layer's curved steps leave flat glass as found") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_seams");
        renderer::RealtimeSettings filtered;
        filtered.cacheCoarse = false;
        renderer::RealtimeSettings unfiltered = filtered;
        unfiltered.glassLayerCurvedFirefly = 0.0F;
        const std::array<renderer::Camera, 2> cameras{
            cameraAt(package, 2), renderer::Camera{.viewToWorld = makeTranslation({-0.4F, 0.55F, 2.0F}),
                                                   .verticalFov = 50.0F * kRadiansPerDegree}};
        for (const renderer::Camera& camera : cameras) {
            const std::vector<float> on = leftoverFrames(gpu, package, camera, filtered)[0];
            const std::vector<float> off = leftoverFrames(gpu, package, camera, unfiltered)[0];
            REQUIRE(on.size() == off.size());
            size_t lit = 0;
            size_t changed = 0;
            for (size_t i = 0; i < on.size(); ++i) {
                lit += off[i] > 0.0F ? 1 : 0;
                changed += on[i] != off[i] ? 1 : 0;
            }
            MESSAGE(std::format("glass_seams: {} of {} pixels with leftover light changed by the curved steps", changed,
                                lit));
            CHECK(lit > 2000);
            CHECK(changed == 0);
        }
    });
}

// The glass layer's filter on curved faces (decision 0216): a smooth-shaded ball has no virtual depth for the history
// or the flat faces' filter, so its leftover light reached the screen as found, and in the Backrooms its rare bright
// samples sparkled on the quartz ball. glass_room's sphere filling the view: the leftover light's roughness over it (as
// the flat filter's test measures it), with the curved faces' cap and blur against without (the switch is the
// breakage). The sparkles themselves need the Backrooms' cache cells and light-only lights: here and in
// glass_room_light_only none of the sphere's pixels is 2.5 times its neighbors' mean either way, so this proves the
// filter runs and smooths, and the decision's app frames measure the sparkles. Measured 2026-12-09: 0.0458 with the
// filter, 0.0517 without, ratio 0.89.
TEST_CASE("the glass layer's filter smooths curved glass's leftover light") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_room");
        const float3 sphereCenter{0.6F, 1.2F, 1.0F};
        const float rimSquared = 0.475F * 0.475F; // 95% of the 0.5 m radius: the grazing band left out
        const renderer::Camera camera{.viewToWorld = lookAt({0.6F, 1.3F, -0.4F}, sphereCenter, {0.0F, 1.0F, 0.0F}),
                                      .verticalFov = 50.0F * kRadiansPerDegree};
        const std::vector<Region> mask = regions(camera, [&](const Ray& ray) {
            const float3 offset = ray.origin - sphereCenter;
            const float b = dot(offset, ray.direction);
            const float c = dot(offset, offset) - rimSquared;
            return b * b - c > 0.0F ? Region::Fixed : Region::Unmeasured;
        });
        const auto roughness = [&](const renderer::RealtimeSettings& settings) {
            const std::vector<float> light = leftoverFrames(gpu, package, camera, settings)[0];
            double difference = 0.0;
            double sum = 0.0;
            for (uint32_t y = 1; y + 1 < kSize.height; ++y) {
                for (uint32_t x = 1; x + 1 < kSize.width; ++x) {
                    const size_t i = (size_t{y} * kSize.width) + x;
                    if (mask[i] != Region::Fixed) {
                        continue;
                    }
                    double mean = 0.0;
                    for (uint32_t dy = 0; dy < 3; ++dy) {
                        for (uint32_t dx = 0; dx < 3; ++dx) {
                            mean += light[(size_t{y + dy - 1} * kSize.width) + (x + dx - 1)] / 9.0;
                        }
                    }
                    difference += std::abs(light[i] - mean);
                    sum += light[i];
                }
            }
            return sum > 0.0 ? difference / sum : 0.0;
        };
        renderer::RealtimeSettings unfiltered;
        unfiltered.glassLayerCurvedFirefly = 0.0F;
        const double on = roughness({});
        const double off = roughness(unfiltered);
        MESSAGE(std::format("glass_room's sphere: the leftover light's roughness {:.4g} with the curved faces' filter, "
                            "{:.4g} without, ratio {:.2f}",
                            on, off, on / off));
        CHECK(on < 0.95 * off);
    });
}

// Curved glass faces' leftover light through the layer's history (decision 0224): read where the front reflection's
// paraxial virtual image was and clipped to this frame's neighborhood on the face, it changes less from frame to frame
// than the layer added as found. glass_room's sphere filling the view, the leftover light's mean change between two
// consecutive frames relative to its mean, with the curved history against without (the switch is the breakage).
TEST_CASE("curved glass's leftover light averages over frames in the layer's history") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_room");
        const float3 sphereCenter{0.6F, 1.2F, 1.0F};
        const float rimSquared = 0.475F * 0.475F; // 95% of the 0.5 m radius: the grazing band left out
        const renderer::Camera camera{.viewToWorld = lookAt({0.6F, 1.3F, -0.4F}, sphereCenter, {0.0F, 1.0F, 0.0F}),
                                      .verticalFov = 50.0F * kRadiansPerDegree};
        const std::vector<Region> mask = regions(camera, [&](const Ray& ray) {
            const float3 offset = ray.origin - sphereCenter;
            const float b = dot(offset, ray.direction);
            const float c = dot(offset, offset) - rimSquared;
            return b * b - c > 0.0F ? Region::Fixed : Region::Unmeasured;
        });
        size_t pixels = 0;
        const auto change = [&](const renderer::RealtimeSettings& settings) {
            const std::array<std::vector<float>, 2> light = leftoverFrames(gpu, package, camera, settings);
            double difference = 0.0;
            double sum = 0.0;
            pixels = 0;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] == Region::Fixed) {
                    difference += std::abs(light[0][i] - light[1][i]);
                    sum += light[0][i] + light[1][i];
                    ++pixels;
                }
            }
            return sum > 0.0 ? 2.0 * difference / sum : 0.0;
        };
        renderer::RealtimeSettings without;
        without.glassLayerCurvedHistory = false;
        const double on = change({});
        const double off = change(without);
        MESSAGE(std::format("glass_room's sphere: the leftover light's change frame to frame {:.4g} with the curved "
                            "history, {:.4g} without ({} pixels), ratio {:.2f}",
                            on, off, pixels, on / off));
        CHECK(pixels > 2000);
        CHECK(on < 0.75 * off);
    });
}

// The glass's reflections inside at one wavelength a pixel (decision 0225) keep the leftover light's brightness: the
// wavelength's weight averages 1 in every channel, so over a region the dispersed light matches the light at n_d. On
// dispersive_glass, looking along the ball lens into the gem behind it, both dispersive: the chain on from the ball
// carries the weight into the gem's reflections, which must not take it again (with it twice they read brighter).
// The leftover light's mean over the ball, with the switch on against off.
TEST_CASE("the glass's dispersed reflections inside keep the leftover light's brightness through two objects") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("dispersive_glass");
        const float3 ballCenter{0.17F, 0.101F, 0.25F};
        const float radiusSquared = 0.09F * 0.09F; // the ball's 0.1 m radius, its grazing rim left out
        const renderer::Camera camera{.viewToWorld = lookAt({0.02F, 0.101F, 0.25F}, ballCenter, {0.0F, 1.0F, 0.0F}),
                                      .verticalFov = 70.0F * kRadiansPerDegree};
        const std::vector<Region> mask = regions(camera, [&](const Ray& ray) {
            const float3 offset = ray.origin - ballCenter;
            const float b = dot(offset, ray.direction);
            const float c = dot(offset, offset) - radiusSquared;
            return b * b - c > 0.0F ? Region::Fixed : Region::Unmeasured;
        });
        size_t pixels = 0;
        const auto mean = [&](const renderer::RealtimeSettings& settings) {
            const std::array<std::vector<float>, 2> light = leftoverFrames(gpu, package, camera, settings);
            double sum = 0.0;
            pixels = 0;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] == Region::Fixed) {
                    sum += light[0][i] + light[1][i];
                    ++pixels;
                }
            }
            return pixels > 0 ? sum / (2.0 * static_cast<double>(pixels)) : 0.0;
        };
        renderer::RealtimeSettings dispersed;
        dispersed.leftoverDispersion = true;
        const double on = mean(dispersed);
        const double off = mean({});
        MESSAGE(
            std::format("dispersive_glass, ball into gem: the leftover light's mean {:.5g} dispersed, {:.5g} at n_d "
                        "({} pixels), ratio {:.3f}",
                        on, off, pixels, on / off));
        CHECK(pixels > 2000);
        CHECK(on > 0.0);
        CHECK(std::abs(on / off - 1.0) < 0.05);
    });
}

// Next event estimation through flat mirrors (the design notes): the floor in front of glass_seams' mirror
// takes the light the mirror reflects from the ceiling panel. Without a light sample through the mirror only the
// indirect path's rare bounce into it finds that light, as fireflies the adaptive firefly clamp cuts; with it the
// clamped image keeps that light. The floor's mean lit luminance (denoised, still, accumulated) with the clamp against
// without it, where the clamp cuts almost nothing. Measured 2026-12-08 in the app (640 x 360, 600 frames): 0.994 with
// the sample, 0.948 without (the switch is the breakage).
TEST_CASE("a light sample through a flat mirror keeps the mirror's light on the floor under the firefly clamp") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("glass_seams");
        const renderer::Camera camera{.viewToWorld =
                                          mulAffine(makeTranslation({-0.6F, 2.0F, 1.6F}),
                                                    makeRotation({1.0F, 0.0F, 0.0F}, -55.0F * kRadiansPerDegree)),
                                      .verticalFov = 50.0F * kRadiansPerDegree};
        // The floor between the mirror (z = -1) and the slab, the slab left out.
        const std::vector<Region> mask = regions(camera, [](const Ray& ray) {
            if (!(ray.direction.y < 0.0F) || hitsBox(ray, kSlabLo, kSlabHi)) {
                return Region::Unmeasured;
            }
            const float3 floor = ray.origin + (ray.direction * (-ray.origin.y / ray.direction.y));
            return inside(floor.z, kMirrorZ, kSlabLo.z, 0.05F) && std::abs(floor.x) < 2.9F ? Region::Fixed
                                                                                           : Region::Unmeasured;
        });
        size_t pixels = 0;
        const auto floorLight = [&](const renderer::RealtimeSettings& settings) {
            RestirRunner runner(gpu, package, kSize);
            std::mt19937 random(3);
            LightImages last;
            runner.readImages(false);
            runner.render(camera, settings, 64, random, last, true);
            runner.readImages(true);
            runner.render(camera, settings, 64, random, last, true, true);
            CHECK(runner.finiteReports().empty());
            REQUIRE(!last.litMean.empty());
            double sum = 0.0;
            pixels = 0;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] == Region::Fixed) {
                    sum += luminance(float3{last.litMean[i].x, last.litMean[i].y, last.litMean[i].z});
                    ++pixels;
                }
            }
            return sum;
        };
        renderer::RealtimeSettings unclamped;
        unclamped.fireflyClamp = false;
        renderer::RealtimeSettings without;
        without.mirrorNee = false;
        const double reference = floorLight(unclamped);
        const double on = floorLight({}) / reference;
        const double off = floorLight(without) / reference;
        MESSAGE(std::format("glass_seams' floor before the mirror ({} pixels), clamped against unclamped: {:.4f} with "
                            "the mirror sample, {:.4f} without",
                            pixels, on, off));
        CHECK(pixels > 5000);
        CHECK(on > 0.985);
        CHECK(off < 0.97);
    });
}

namespace {

// The mean lit luminance (denoised, still, accumulated, the firefly clamp off) over the pixels `classify` marks, with
// mirror next event estimation against without: both unbiased, the sample sharing the mirror's light with the bounce
// by MIS (1.0 within the frames' noise). And how many pixels were measured.
std::pair<double, size_t> mirrorSampleRatio(GpuContext& gpu, const scene::Package& package, const auto& classify) {
    const renderer::Camera camera = packageCamera(package);
    const std::vector<Region> mask = regions(camera, classify);
    size_t pixels = 0;
    const auto light = [&](const renderer::RealtimeSettings& settings) {
        RestirRunner runner(gpu, package, kSize);
        std::mt19937 random(3);
        LightImages last;
        runner.readImages(false);
        runner.render(camera, settings, 64, random, last, true);
        runner.readImages(true);
        runner.render(camera, settings, 64, random, last, true, true);
        CHECK(runner.finiteReports().empty());
        REQUIRE(!last.litMean.empty());
        double sum = 0.0;
        pixels = 0;
        for (size_t i = 0; i < mask.size(); ++i) {
            if (mask[i] == Region::Fixed) {
                sum += luminance(float3{last.litMean[i].x, last.litMean[i].y, last.litMean[i].z});
                ++pixels;
            }
        }
        return sum;
    };
    renderer::RealtimeSettings on;
    on.fireflyClamp = false;
    renderer::RealtimeSettings off = on;
    off.mirrorNee = false;
    const double ratio = light(on) / light(off);
    return {ratio, pixels};
}

} // namespace

// Mirror next event estimation tells copies of one mirror mesh apart: they share the mesh's geometry index, and until
// matched by instance too, a bounce off mirror_copies' second copy was weighed against the first copy's plane (weight
// 1) while its own light sample added its share as well, so the floor in front of it came out too bright. The floor
// before the second copy with the sample against without.
TEST_CASE("a light sample through a copy of a mirror mesh shares its light with the bounce") {
    runGpuTest([](GpuContext& gpu) {
        // The floor in front of the second copy (x = 2.99, z within 0.8 of 0), its light from the panel through it.
        const auto [ratio, pixels] = mirrorSampleRatio(gpu, loadCooked("mirror_copies"), [](const Ray& ray) {
            if (!(ray.direction.y < 0.0F)) {
                return Region::Unmeasured;
            }
            const float3 floor = ray.origin + (ray.direction * (-ray.origin.y / ray.direction.y));
            return inside(floor.x, 1.8F, 2.99F, 0.05F) && std::abs(floor.z) < 0.75F ? Region::Fixed
                                                                                    : Region::Unmeasured;
        });
        MESSAGE(std::format("mirror_copies' floor before the second copy ({} pixels): {:.4f} with the mirror sample "
                            "against without",
                            pixels, ratio));
        CHECK(pixels > 5000);
        CHECK(std::abs(ratio - 1.0) < 0.02);
    });
}

// Mirror next event estimation passes thin glass on both legs, dimmed by its transmittance and tint, as the bounce
// does: mirror_pane's tinted pane stands between the floor and the mirror, floor to ceiling, so the panel's light
// crosses it on the way to the mirror and back. The sample traced the first leg by closest hit, so the pane rejected
// it while the bounce still left it the light strategy's share (too dark), and the second leg passed the pane untinted.
// The floor before the pane with the sample against without.
TEST_CASE("a light sample through a flat mirror passes thin glass dimmed on both legs") {
    runGpuTest([](GpuContext& gpu) {
        const auto [ratio, pixels] = mirrorSampleRatio(gpu, loadCooked("mirror_pane"), [](const Ray& ray) {
            if (!(ray.direction.y < 0.0F)) {
                return Region::Unmeasured;
            }
            const float3 floor = ray.origin + (ray.direction * (-ray.origin.y / ray.direction.y));
            return inside(floor.z, -2.4F, -1.0F, 0.0F) && std::abs(floor.x) < 1.0F ? Region::Fixed : Region::Unmeasured;
        });
        MESSAGE(std::format("mirror_pane's floor before the pane ({} pixels): {:.4f} with the mirror sample against "
                            "without",
                            pixels, ratio));
        CHECK(pixels > 5000);
        CHECK(std::abs(ratio - 1.0) < 0.02);
    });
}

// Dispersion's bands that leave glass for a mirror get no landing, and the pixel keeps its light: dispersive_mirror's
// lamp, seen through a dispersive slab and then a mirror turned 45 degrees. Stored as landing elsewhere, each band took
// the pixel's light less the record's emission, and the lamp went dark. The lamp's pixels (cast past the slab's small
// offset, 5 cm in from its edges) with dispersion's bands against without.
TEST_CASE("dispersion's bands keep a lamp seen through glass and a mirror") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("dispersive_mirror");
        const renderer::Camera camera = packageCamera(package);
        const std::vector<Region> mask = regions(camera, [](const Ray& ray) {
            // The mirror's plane x + z = 3, its rectangle 0.8 m wide (0.566 along x) and 0.6 m half tall.
            const float along = ray.direction.x + ray.direction.z;
            if (!(along > 0.0F)) {
                return Region::Unmeasured;
            }
            const float3 m = ray.origin + (ray.direction * ((3.0F - ray.origin.x - ray.origin.z) / along));
            if (std::abs(m.x) > 0.5F || std::abs(m.y - 1.0F) > 0.55F) {
                return Region::Unmeasured;
            }
            const float3 normal{-std::numbers::sqrt2_v<float> / 2.0F, 0.0F, -std::numbers::sqrt2_v<float> / 2.0F};
            const float3 reflected = ray.direction - (normal * (2.0F * dot(ray.direction, normal)));
            if (!(reflected.x < 0.0F)) {
                return Region::Unmeasured;
            }
            const float3 lamp = m + (reflected * ((-2.0F - m.x) / reflected.x));
            return std::abs(lamp.y - 1.0F) < 0.25F && std::abs(lamp.z - 3.0F) < 0.35F ? Region::Fixed
                                                                                      : Region::Unmeasured;
        });
        size_t pixels = 0;
        const auto lampLight = [&](const renderer::RealtimeSettings& settings) {
            RestirRunner runner(gpu, package, kSize);
            std::mt19937 random(3);
            LightImages last;
            runner.readImages(false);
            runner.render(camera, settings, 16, random, last, true);
            runner.readImages(true);
            runner.render(camera, settings, 16, random, last, true, true);
            CHECK(runner.finiteReports().empty());
            REQUIRE(!last.litMean.empty());
            double sum = 0.0;
            pixels = 0;
            for (size_t i = 0; i < mask.size(); ++i) {
                if (mask[i] == Region::Fixed) {
                    sum += luminance(float3{last.litMean[i].x, last.litMean[i].y, last.litMean[i].z});
                    ++pixels;
                }
            }
            return sum;
        };
        renderer::RealtimeSettings bands;
        bands.fireflyClamp = false;
        renderer::RealtimeSettings without = bands;
        without.dispersionBands = false;
        const double ratio = lampLight(bands) / lampLight(without);
        MESSAGE(std::format("dispersive_mirror's lamp through the slab and the mirror ({} pixels): {:.4f} with the "
                            "bands against without",
                            pixels, ratio));
        CHECK(pixels > 1000);
        CHECK(std::abs(ratio - 1.0) < 0.05);
    });
}
