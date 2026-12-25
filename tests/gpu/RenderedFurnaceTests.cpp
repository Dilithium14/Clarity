// The rendered furnace (plan: Testing › Furnace tests; the design notes, step 6): the
// reference path tracer renders flat-faceted spheres in its debug environment of radiance 1. White spheres must
// render as 1 and a lone gray Lambertian sphere as 0.5, at every pixel that sees only the sphere. The numerical
// furnace (StandardBsdfTests.cpp) tests the BSDF alone; this tests the transport around it: throughput, Russian
// roulette, the environment's weight, the shading frame and the bounce loop.

#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "common/Statistics.h"
#include "renderer/BsdfTables.h"
#include "renderer/FiniteCheck.h"
#include "renderer/Reference.h"
#include "renderer/SceneViews.h"
#include "scene/Package.h"
#include "scene/SceneGraph.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::loadCooked;
using vcpt::test::Means;
using vcpt::test::packageCamera;
using vcpt::test::ReferenceRunner;
using vcpt::test::runGpuTest;

namespace {

using Double2 = Vector<double, 2>;
using Double3 = Vector<double, 3>;

// Plan, Testing › Furnace tests: 32 independent replicates, the standard error from the spread of their means.
constexpr uint32_t kReplicates = 32;
// float32 running means and sums; the numerical furnace allows the same.
constexpr double kFloatTolerance = 1e-5;

Double3 toDouble(const float3& v) {
    return {v.x, v.y, v.z};
}

// One facet's plane: points inside the sphere have dot(normal, x) <= offset.
struct Plane {
    Double3 normal;
    double offset = 0.0;
};

// A flat-faceted sphere of a furnace scene, in world space: a convex polyhedron.
struct FurnaceSphere {
    std::string name; // its material's
    Double3 center;
    double radius = 0.0; // circumscribed: no facet reaches farther from the center
    std::vector<Plane> facets;
};

// Every mesh node of a furnace scene, as a sphere.
std::vector<FurnaceSphere> furnaceSpheres(const scene::Package& package) {
    const std::vector<float3x4> world = scene::computeWorldTransforms(package);
    std::vector<FurnaceSphere> spheres;
    for (uint32_t node = 0; node < package.nodes.size(); ++node) {
        if (package.nodes[node].mesh == scene::kNone) {
            continue;
        }
        for (const scene::Primitive& primitive : package.meshes[package.nodes[node].mesh].primitives) {
            const auto vertex = [&](uint32_t index) {
                const uint32_t local = package.indices[primitive.firstIndex + index];
                return toDouble(transformPoint(world[node], package.positions[primitive.firstVertex + local]));
            };
            FurnaceSphere sphere{.name = package.materials[primitive.material].name};
            for (uint32_t i = 0; i < primitive.indexCount; ++i) {
                sphere.center += vertex(i);
            }
            sphere.center /= static_cast<double>(primitive.indexCount);
            for (uint32_t i = 0; i < primitive.indexCount; i += 3) {
                const Double3 a = vertex(i);
                const Double3 normal = cross(vertex(i + 1) - a, vertex(i + 2) - a);
                const Double3 unit = normal / std::sqrt(dot(normal, normal));
                sphere.facets.push_back({.normal = unit, .offset = dot(unit, a)});
                for (uint32_t k = 0; k < 3; ++k) {
                    const Double3 offset = vertex(i + k) - sphere.center;
                    sphere.radius = std::max(sphere.radius, std::sqrt(dot(offset, offset)));
                }
            }
            spheres.push_back(std::move(sphere));
        }
    }
    return spheres;
}

// The cosine between a ray and the facet it enters a convex polyhedron through, or nullopt if it misses: the ray is
// clipped by every facet's half-space, and the last plane it enters is the one it hits. Written out in scalars: it
// runs for hundreds of thousands of rays per scene, in debug builds too.
// Source: Haines, "Fast Ray-Convex Polyhedron Intersection", Graphics Gems II, 1991.
std::optional<double> entryCosine(const FurnaceSphere& sphere, const Double3& origin, const Double3& direction) {
    double enter = 0.0;
    double exit = std::numeric_limits<double>::infinity();
    double cosine = 0.0;
    for (const Plane& facet : sphere.facets) {
        const Double3& n = facet.normal;
        const double approach = (n.x * direction.x) + (n.y * direction.y) + (n.z * direction.z);
        // Positive while the origin is inside the facet's half-space.
        const double room = facet.offset - ((n.x * origin.x) + (n.y * origin.y) + (n.z * origin.z));
        if (approach < 0.0) {
            if (const double t = room / approach; t > enter) {
                enter = t;
                cosine = -approach;
            }
        } else if (approach > 0.0) {
            exit = std::min(exit, room / approach);
        } else if (room < 0.0) {
            return std::nullopt;
        }
    }
    if (enter <= 0.0 || enter > exit) {
        return std::nullopt;
    }
    return cosine;
}

// The pixels whose whole footprint sees one sphere, with each pixel's bound on the BSDF tables' error.
struct SpherePixels {
    std::vector<uint32_t> pixels;
    double tolerance = 0.0; // the mean of the pixels' ε_LUT
};

// A pixel belongs to a sphere when the rays through its four corners hit it: a convex polyhedron's perspective
// projection is convex, so every ray through the pixel does too, and the box filter's jitter never sees the
// background. Every such ray sees exactly the BSDF's directional albedo for its facet's view cosine, which the tables
// give within ε_LUT for that cosine's band; the band is taken at the smallest cosine among the pixel's corners, edge
// midpoints and center (a facet is several pixels wide where the bands change, at μ = 0.05 and 0.2).
std::vector<SpherePixels> coveredPixels(const std::vector<FurnaceSphere>& spheres, const renderer::Camera& camera,
                                        VkExtent2D extent, const renderer::BsdfTables* tables, bool glass) {
    // The sphere and cosine seen along rays on a half-pixel grid.
    const uint32_t columns = (2 * extent.width) + 1;
    const uint32_t rows = (2 * extent.height) + 1;
    constexpr int32_t kBackground = -1;
    std::vector<int32_t> seen(size_t{columns} * rows, kBackground);
    std::vector<double> cosines(seen.size(), 0.0);
    // Each sphere casts only the rays inside its circumscribed cube's projection, with a point of margin.
    const float4x4 projection = renderer::viewProjection(camera, extent);
    for (size_t s = 0; s < spheres.size(); ++s) {
        const FurnaceSphere& sphere = spheres[s];
        Double2 lowest{std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        Double2 highest = -lowest;
        for (uint32_t corner = 0; corner < 8; ++corner) {
            const Double3 offset{(corner & 1U) != 0 ? sphere.radius : -sphere.radius,
                                 (corner & 2U) != 0 ? sphere.radius : -sphere.radius,
                                 (corner & 4U) != 0 ? sphere.radius : -sphere.radius};
            const Double3 point = sphere.center + offset;
            const std::optional<float2> pixel = projectToPixel(
                projection, {extent.width, extent.height},
                float3{static_cast<float>(point.x), static_cast<float>(point.y), static_cast<float>(point.z)});
            if (!pixel.has_value()) {
                FAIL("a furnace sphere is behind the camera");
                return {};
            }
            lowest = min(lowest, Double2{pixel->x, pixel->y});
            highest = max(highest, Double2{pixel->x, pixel->y});
        }
        const auto first = [](double coordinate) {
            return static_cast<uint32_t>(std::max(0.0, std::floor(2.0 * coordinate) - 1.0));
        };
        const auto last = [](double coordinate, uint32_t count) {
            return static_cast<uint32_t>(
                std::clamp(std::ceil(2.0 * coordinate) + 1.0, 0.0, static_cast<double>(count - 1)));
        };
        for (uint32_t j = first(lowest.y); j <= last(highest.y, rows); ++j) {
            for (uint32_t i = first(lowest.x); i <= last(highest.x, columns); ++i) {
                const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, {extent.width, extent.height},
                                          {0.5F * static_cast<float>(i), 0.5F * static_cast<float>(j)});
                if (const std::optional<double> cosine =
                        entryCosine(sphere, toDouble(ray.origin), toDouble(ray.direction))) {
                    seen[(size_t{j} * columns) + i] = static_cast<int32_t>(s);
                    cosines[(size_t{j} * columns) + i] = *cosine;
                }
            }
        }
    }
    std::vector<SpherePixels> covered(spheres.size());
    for (uint32_t y = 0; y < extent.height; ++y) {
        for (uint32_t x = 0; x < extent.width; ++x) {
            const size_t corner = (size_t{2} * y * columns) + (size_t{2} * x);
            const int32_t sphere = seen[corner];
            bool inside = sphere != kBackground;
            double smallest = 1.0;
            for (uint32_t b = 0; b < 3 && inside; ++b) {
                for (uint32_t a = 0; a < 3 && inside; ++a) {
                    const size_t point = corner + (size_t{b} * columns) + a;
                    inside = seen[point] == sphere;
                    smallest = std::min(smallest, cosines[point]);
                }
            }
            if (inside) {
                SpherePixels& pixels = covered[static_cast<size_t>(sphere)];
                pixels.pixels.push_back((y * extent.width) + x);
                pixels.tolerance += tables == nullptr ? 0.0
                                    : glass           ? tables->record().glassToleranceAt(smallest)
                                                      : tables->record().toleranceAt(smallest);
            }
        }
    }
    for (SpherePixels& pixels : covered) {
        pixels.tolerance /= static_cast<double>(std::max<size_t>(pixels.pixels.size(), 1));
    }
    return covered;
}

// One sphere's rendered radiance: the mean of its replicates' pixel means, and its standard error.
struct SphereEstimate {
    std::string name;
    size_t pixels = 0;
    double mean = 0.0;
    double standardError = 0.0;
    double tolerance = 0.0;
};

// One furnace scene and how to render it.
struct FurnaceScene {
    const char* name = nullptr;
    VkExtent2D extent{};
    uint32_t samples = 0;     // per pixel, per replicate
    float environment = 1.0F; // the debug environment's radiance
    bool inside = false;      // the camera is inside the one sphere: every pixel sees it
    bool tablesInvolved = true;
    bool glass = false; // solid glass spheres: the glass tables' ε_LUT (M10 step 2)
    uint32_t maxBounces = renderer::kReferenceMaxBounces;
    renderer::LightSelection lightSelection = renderer::LightSelection::Bvh;
    renderer::TriangleSampling triangleSampling = renderer::TriangleSampling::Area;
};

// Renders `kReplicates` independent replicates of a furnace scene, each `furnace.samples` samples per pixel with its
// own seed, and estimates each sphere's radiance (all three components summed, red channel; the spheres are gray, so
// the other channels must agree).
std::vector<SphereEstimate> renderFurnace(GpuContext& gpu, const FurnaceScene& furnace) {
    const scene::Package package = loadCooked(furnace.name);
    const renderer::Camera camera = packageCamera(package);
    const std::vector<FurnaceSphere> spheres = furnaceSpheres(package);
    const VkExtent2D extent = furnace.extent;
    ReferenceRunner runner(gpu, package, extent);
    std::vector<SpherePixels> covered;
    if (furnace.inside) {
        REQUIRE(spheres.size() == 1);
        covered.resize(1);
        for (uint32_t pixel = 0; pixel < runner.pixels(); ++pixel) {
            covered[0].pixels.push_back(pixel);
        }
    } else {
        covered =
            coveredPixels(spheres, camera, extent, furnace.tablesInvolved ? &runner.tables() : nullptr, furnace.glass);
    }

    std::vector<std::vector<double>> replicateMeans(spheres.size());
    double channelSpread = 0.0;
    for (uint32_t replicate = 0; replicate < kReplicates; ++replicate) {
        renderer::ReferenceSettings settings{
            .environment = {furnace.environment, furnace.environment, furnace.environment},
            .lightSelection = furnace.lightSelection,
            .triangleSampling = furnace.triangleSampling,
            .seed = replicate};
        settings.maxBounces = furnace.maxBounces;
        const Means means = runner.render(camera, settings, furnace.samples);
        for (size_t s = 0; s < spheres.size(); ++s) {
            double sum = 0.0;
            for (const uint32_t pixel : covered[s].pixels) {
                const float4 total = means.emission[pixel] + means.direct[pixel] + means.indirect[pixel];
                sum += total.x;
                channelSpread =
                    std::max({channelSpread, std::abs(double{total.y} - total.x), std::abs(double{total.z} - total.x)});
            }
            replicateMeans[s].push_back(sum / static_cast<double>(std::max<size_t>(covered[s].pixels.size(), 1)));
        }
    }
    // A gray BSDF scales every channel alike, so the channels agree to rounding.
    CHECK(channelSpread <= 1e-5);

    std::vector<SphereEstimate> estimates;
    for (size_t s = 0; s < spheres.size(); ++s) {
        const std::vector<double>& values = replicateMeans[s];
        double mean = 0.0;
        for (const double value : values) {
            mean += value;
        }
        mean /= kReplicates;
        double variance = 0.0;
        for (const double value : values) {
            variance += (value - mean) * (value - mean);
        }
        variance /= kReplicates - 1;
        estimates.push_back({.name = spheres[s].name,
                             .pixels = covered[s].pixels.size(),
                             .mean = mean,
                             .standardError = std::sqrt(variance / kReplicates),
                             .tolerance = covered[s].tolerance});
    }

    const std::vector<renderer::FiniteReport> reports = runner.finiteReports();
    for (const renderer::FiniteReport& report : reports) {
        INFO(std::format("frame {}: {} at ({}, {})", report.frame, report.check, report.x, report.y));
    }
    CHECK(reports.empty());
    return estimates;
}

// The plan's criterion for each sphere: |mean − expected| within the Student t bound for every check of the run at
// once, plus ε_LUT and float rounding.
void checkFurnace(const std::vector<SphereEstimate>& estimates, double expected, size_t minimumPixels) {
    const double quantile = test::furnaceQuantile(1e-3, static_cast<uint32_t>(estimates.size()), kReplicates);
    const SphereEstimate* worst = nullptr;
    for (const SphereEstimate& estimate : estimates) {
        const double bound = (quantile * estimate.standardError) + estimate.tolerance + kFloatTolerance;
        INFO(std::format("{}: {} pixels, mean {:.6f} ± {:.2g} (bound {:.3g}, of which ε_LUT {:.3g})", estimate.name,
                         estimate.pixels, estimate.mean, estimate.standardError, bound, estimate.tolerance));
        CHECK(estimate.pixels >= minimumPixels);
        CHECK(std::abs(estimate.mean - expected) <= bound);
        if (worst == nullptr || std::abs(estimate.mean - expected) > std::abs(worst->mean - expected)) {
            worst = &estimate;
        }
    }
    REQUIRE(worst != nullptr);
    MESSAGE(std::format("{} spheres, t bound {:.2f} standard errors; worst {}: {} pixels, mean {:.6f} ± {:.2g}, "
                        "ε_LUT {:.3g}",
                        estimates.size(), quantile, worst->name, worst->pixels, worst->mean, worst->standardError,
                        worst->tolerance));
}

} // namespace

// Every white sphere renders as 1: white metal and white dielectric-over-diffuse families, roughness 0 to 1.
TEST_CASE("the reference renders the white furnace: every white sphere as 1") {
    runGpuTest([](GpuContext& gpu) {
        // 11:6, the grid's aspect: 48 pixels per meter, so a sphere is about 38 pixels across.
        constexpr VkExtent2D kExtent{.width = 528, .height = 288};
        const std::vector<SphereEstimate> estimates =
            renderFurnace(gpu, {.name = "white_furnace", .extent = kExtent, .samples = 8});
        CHECK(estimates.size() == 66);
        checkFurnace(estimates, 1.0, 800);
    });
}

// Every solid glass sphere renders as 1 (M10 step 2): a lossless dielectric in a uniform environment is invisible, the
// radiance inside η² and every path leaving it 1 again. Water, glass and diamond, smooth (deltas) to roughness 1,
// through bsdf.Glass's compensation where rough. At 1024 bounces: total internal reflection in dense, flat-faceted
// glass holds paths past the reference's 64, which lose 2.2% in smooth diamond and 0.4% in smooth glass at 64
// (measured 2026-12-02; the design notes, "Stage 2"). This tests the glass, not the cap.
TEST_CASE("the reference renders the glass furnace: every solid glass sphere as 1") {
    runGpuTest([](GpuContext& gpu) {
        // 2:1, the grid's aspect, 48 pixels per meter.
        constexpr VkExtent2D kExtent{.width = 288, .height = 144};
        const std::vector<SphereEstimate> estimates = renderFurnace(
            gpu, {.name = "glass_furnace", .extent = kExtent, .samples = 8, .glass = true, .maxBounces = 1024});
        CHECK(estimates.size() == 18);
        for (const SphereEstimate& estimate : estimates) {
            MESSAGE(std::format("{}: mean {:.5f} ± {:.2g}, ε_LUT {:.3g}", estimate.name, estimate.mean,
                                estimate.standardError, estimate.tolerance));
        }
        checkFurnace(estimates, 1.0, 800);
    });
}

// A lone gray Lambertian sphere renders as 0.5: it never sees itself. Every path is one cosine-sampled bounce of
// weight exactly 0.5 and an escape, so this one has no variance at all; the integrating sphere below adds the deep
// paths.
TEST_CASE("the reference renders the gray furnace: a lone 0.5 Lambertian sphere as 0.5") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 128, .height = 128};
        // Lambertian with no specular layer: no tables involved.
        const std::vector<SphereEstimate> estimates =
            renderFurnace(gpu, {.name = "gray_furnace", .extent = kExtent, .samples = 8, .tablesInvolved = false});
        CHECK(estimates.size() == 1);
        checkFurnace(estimates, 0.5, 6000);
    });
}

// Inside a closed sphere whose inside emits radiance 1 and reflects half, radiance is 1 / (1 - 0.5) = 2 in every
// direction: the camera sees 1, light sampling and emission hits bring the first reflection, and the rest needs
// paths that bounce until Russian roulette ends them. A ray leaking through the facets would see nothing, since the
// environment is off. Every component is checked in its sum; MIS splits them (tested in ReferenceTests.cpp).
// With either light selection and either way of picking points: its 320 emitters face inward from every direction, so
// the light BVH's cones and one-sided receivers are all exercised, and any disagreement between a sampler and its PDF
// query shows as energy. Its facets are close to every shading point, where solid-angle sampling differs most from
// area sampling.
TEST_CASE("the reference renders an integrating sphere: an emissive 0.5 Lambertian enclosure as 2") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 64, .height = 64};
        using enum renderer::LightSelection;
        using enum renderer::TriangleSampling;
        for (const auto& [selection, sampling] :
             {std::pair{Alias, Area}, std::pair{Bvh, Area}, std::pair{Bvh, SolidAngle}}) {
            const std::string selectionName = renderer::kLightSelectionNames[static_cast<size_t>(selection)];
            CAPTURE(selectionName);
            const std::string samplingName = renderer::kTriangleSamplingNames[static_cast<size_t>(sampling)];
            CAPTURE(samplingName);
            const std::vector<SphereEstimate> estimates = renderFurnace(gpu, {.name = "integrating_sphere",
                                                                              .extent = kExtent,
                                                                              .samples = 8,
                                                                              .environment = 0.0F,
                                                                              .inside = true,
                                                                              .tablesInvolved = false,
                                                                              .lightSelection = selection,
                                                                              .triangleSampling = sampling});
            CHECK(estimates.size() == 1);
            checkFurnace(estimates, 2.0, size_t{kExtent.width} * kExtent.height);
        }
    });
}

// Smooth shading normals lean away from the facets, most near the silhouette. Without the shading normal adaptation
// (decision 0020) the view direction falls below the shading normal's horizon there, the BSDF reflects nothing, and the
// rim renders black: the dark outlines found on Sponza's arches and columns. In the white furnace the background is 1
// too, so every pixel, rim pixels included, should be close to 1. Smooth normals do lose some energy where the BSDF's
// directions fall below the facets (the plan's furnace runs on flat facets for that reason), so this only asks that no
// pixel goes dark.
TEST_CASE("the reference never renders a smooth-shaded sphere's rim black") {
    runGpuTest([](GpuContext& gpu) {
        constexpr VkExtent2D kExtent{.width = 128, .height = 128};
        constexpr uint32_t kSamples = 256;
        const scene::Package package = loadCooked("smooth_sphere");
        ReferenceRunner runner(gpu, package, kExtent);
        const Means means = runner.render(packageCamera(package), {.environment = {1.0F, 1.0F, 1.0F}}, kSamples);
        double darkest = 1e30;
        uint32_t below = 0;
        for (size_t pixel = 0; pixel < means.emission.size(); ++pixel) {
            const double value = (means.emission[pixel] + means.direct[pixel] + means.indirect[pixel]).x;
            darkest = std::min(darkest, value);
            below += value < 0.75 ? 1U : 0U;
        }
        MESSAGE(std::format("smooth white sphere: darkest pixel {:.4f}, {} pixels below 0.75", darkest, below));
        CHECK(darkest >= 0.75);
        CHECK(runner.finiteReports().empty());
    });
}
