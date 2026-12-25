// Primary rays, the hit record and the debug views, against a brute-force CPU raycaster over the same package; ray
// cones, the alpha test and ray offsets against their formulas. All under core and synchronization validation.

#include "GpuContext.h"
#include "cooker/TextureCooking.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "renderer/SceneViews.h"
#include "rhi/CommandList.h"
#include "rhi/FrameScheduler.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"
#include "scene/SceneGraph.h"
#include "shared/SceneProbe.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <map>
#include <numbers>
#include <span>
#include <string>
#include <vector>

using namespace vcpt;
using graph::Usage;
using renderer::DebugView;
using vcpt::test::GpuContext;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

scene::Package loadCooked(const std::string& name) {
    return requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / (name + ".vcscene")));
}

// A decoded hit record (decision 0011).
struct GpuHit {
    bool hit = false;
    uint32_t instance = 0;
    uint32_t localGeometry = 0;
    uint32_t primitive = 0;
    float2 barycentrics;
    float distance = 0.0F;
};

GpuHit decode(const uint4& record) {
    return GpuHit{
        .hit = record.x != 0xFFFFFFFFU,
        .instance = record.x & 0xFFFFFFU,
        .localGeometry = record.x >> 24U,
        .primitive = record.y,
        .barycentrics = {static_cast<float>(record.z & 0xFFFFU) / 65535.0F,
                         static_cast<float>(record.z >> 16U) / 65535.0F},
        .distance = std::bit_cast<float>(record.w),
    };
}

// The nearest triangle a ray hits, found by testing every triangle of every placed mesh in double precision.
struct ReferenceHit {
    bool hit = false;
    uint32_t instance = 0;
    uint32_t localGeometry = 0;
    uint32_t primitive = 0;
    double u = 0.0; // weight of the second vertex
    double v = 0.0; // weight of the third
    double distance = std::numeric_limits<double>::infinity();
    double secondDistance = std::numeric_limits<double>::infinity(); // the next nearest hit, for ties
    float3 normal;                                                   // geometric, from the winding
    uint32_t material = scene::kNone;

    // Too close to an edge or to another surface for float rounding to agree with this choice.
    bool ambiguous() const {
        const double minWeight = std::min({u, v, 1.0 - u - v});
        return minWeight < 2e-3 || secondDistance - distance < 1e-4 * distance;
    }
};

// Möller and Trumbore, "Fast, Minimum Storage Ray/Triangle Intersection", JGT 2(1), 1997.
ReferenceHit castReference(const scene::Package& package, const Ray& ray) {
    ReferenceHit best;
    const std::vector<scene::MeshInstance> placed = scene::collectMeshInstances(package);
    const auto toDouble = [](const float3& v) {
        return std::array{double{v.x}, double{v.y}, double{v.z}};
    };
    const auto sub = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return std::array{a[0] - b[0], a[1] - b[1], a[2] - b[2]};
    };
    const auto crossD = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return std::array{(a[1] * b[2]) - (a[2] * b[1]), (a[2] * b[0]) - (a[0] * b[2]), (a[0] * b[1]) - (a[1] * b[0])};
    };
    const auto dotD = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return (a[0] * b[0]) + (a[1] * b[1]) + (a[2] * b[2]);
    };
    const std::array<double, 3> origin = toDouble(ray.origin);
    const std::array<double, 3> direction = toDouble(ray.direction);
    for (uint32_t instance = 0; instance < placed.size(); ++instance) {
        const scene::Mesh& mesh = package.meshes[placed[instance].mesh];
        for (uint32_t g = 0; g < mesh.primitives.size(); ++g) {
            const scene::Primitive& primitive = mesh.primitives[g];
            for (uint32_t triangle = 0; triangle < primitive.indexCount / 3; ++triangle) {
                std::array<std::array<double, 3>, 3> corners{};
                for (uint32_t k = 0; k < 3; ++k) {
                    const uint32_t index = package.indices[primitive.firstIndex + (triangle * 3) + k];
                    corners[k] = toDouble(transformPoint(placed[instance].objectToWorld,
                                                         package.positions[primitive.firstVertex + index]));
                }
                const auto edge1 = sub(corners[1], corners[0]);
                const auto edge2 = sub(corners[2], corners[0]);
                const auto p = crossD(direction, edge2);
                const double determinant = dotD(edge1, p);
                if (std::abs(determinant) < 1e-15) {
                    continue;
                }
                const auto s = sub(origin, corners[0]);
                const double u = dotD(s, p) / determinant;
                const auto q = crossD(s, edge1);
                const double v = dotD(direction, q) / determinant;
                const double t = dotD(edge2, q) / determinant;
                if (u < 0.0 || v < 0.0 || u + v > 1.0 || t <= 0.0) {
                    continue;
                }
                if (t < best.distance) {
                    best.secondDistance = best.distance;
                    const auto n = crossD(edge1, edge2);
                    const double length = std::sqrt(dotD(n, n));
                    best = ReferenceHit{
                        .hit = true,
                        .instance = instance,
                        .localGeometry = g,
                        .primitive = triangle,
                        .u = u,
                        .v = v,
                        .distance = t,
                        .secondDistance = best.secondDistance,
                        .normal = {static_cast<float>(n[0] / length), static_cast<float>(n[1] / length),
                                   static_cast<float>(n[2] / length)},
                        .material = primitive.material,
                    };
                } else if (t < best.secondDistance) {
                    best.secondDistance = t;
                }
            }
        }
    }
    return best;
}

// The sRGB transfer function, encoding. Source: IEC 61966-2-1:1999.
float linearToSrgb(float linear) {
    return linear <= 0.0031308F ? linear * 12.92F : (1.055F * std::pow(linear, 1.0F / 2.4F)) - 0.055F;
}

// One frame through the scene's passes, the primary rays and the requested views, everything read back.
struct Rendered {
    std::vector<uint4> hits;
    std::array<std::vector<float4>, renderer::kDebugViewNames.size()> views; // by DebugView; empty if not rendered

    const std::vector<float4>& view(DebugView which) const { return views[static_cast<size_t>(which)]; }
};

Rendered render(GpuContext& gpu, graph::RenderGraph& graph, scene::GpuScene& scene,
                const renderer::SceneViews& sceneViews, const renderer::Camera& camera, VkExtent2D extent,
                std::span<const DebugView> views, const renderer::DebugViewSettings& settings = {}) {
    const uint64_t pixels = uint64_t{extent.width} * extent.height;
    const rhi::BufferHandle hitBuffer = requireOk(gpu.resources->createBuffer(
        {.name = "test hits", .size = pixels * sizeof(uint4), .memory = rhi::MemoryUsage::Readback}));
    std::vector<rhi::ImageHandle> images;
    std::vector<rhi::BufferHandle> readbacks;
    for (size_t i = 0; i < views.size(); ++i) {
        images.push_back(requireOk(gpu.resources->createImage({
            .name = "test view " + std::to_string(i),
            .format = VK_FORMAT_R32G32B32A32_SFLOAT,
            .extent = extent,
            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        })));
        readbacks.push_back(requireOk(gpu.resources->createBuffer({.name = "test view readback " + std::to_string(i),
                                                                   .size = pixels * sizeof(float4),
                                                                   .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                   .memory = rhi::MemoryUsage::Readback})));
    }

    runFrame(gpu, [&](const rhi::Frame& frame) {
        const scene::SceneBindings bindings = requireOk(scene.declareFrame(graph, *frame.transient));
        const graph::BufferRef hits = graph.importBuffer(hitBuffer);
        // A still camera: these tests look at single frames.
        const graph::ImageRef motion = graph.createImage(renderer::SceneViews::motionImageDesc(extent));
        graph.markOutput(motion); // read only when a view asks for it
        sceneViews.declarePrimaryRays(graph, bindings, {.camera = camera, .previousCamera = camera, .extent = extent},
                                      hits, motion);
        for (size_t i = 0; i < views.size(); ++i) {
            const graph::ImageRef image = graph.importImage(images[i]);
            renderer::DebugViewSettings viewSettings = settings;
            viewSettings.view = views[i];
            sceneViews.declareDebugView(graph, bindings, camera, extent, hits, motion, image, viewSettings);
            const graph::BufferRef readback = graph.importBuffer(readbacks[i]);
            graph.addPass("copy view", {use(image, Usage::TransferSrc), use(readback, Usage::TransferDst)},
                          [image, readback](graph::PassContext& context) -> Result<> {
                              context.commands().copyImageToBuffer(context.image(image), context.buffer(readback));
                              return {};
                          });
            graph.addPass("read view", {use(readback, Usage::HostRead)},
                          [](graph::PassContext&) -> Result<> { return {}; });
        }
        graph.addPass("read hits", {use(hits, Usage::HostRead)}, [](graph::PassContext&) -> Result<> { return {}; });
        requireOk(graph.execute(frame));
    });
    requireOk(gpu.frames->waitIdle());

    Rendered rendered;
    const auto read = [&](rhi::BufferHandle handle, auto& values) {
        const rhi::Buffer& buffer = gpu.resources->buffer(handle);
        requireOk(gpu.resources->invalidate(buffer));
        values.resize(pixels);
        std::memcpy(values.data(), buffer.mapped, pixels * sizeof(values[0]));
    };
    read(hitBuffer, rendered.hits);
    for (size_t i = 0; i < views.size(); ++i) {
        read(readbacks[i], rendered.views[static_cast<size_t>(views[i])]);
        gpu.resources->destroy(images[i]);
        gpu.resources->destroy(readbacks[i]);
    }
    gpu.resources->destroy(hitBuffer);
    return rendered;
}

// The package's first camera, placed by its node.
renderer::Camera packageCamera(const scene::Package& package) {
    const std::vector<float3x4> world = scene::computeWorldTransforms(package);
    for (uint32_t node = 0; node < package.nodes.size(); ++node) {
        if (package.nodes[node].camera != scene::kNone) {
            return {.viewToWorld = world[node], .verticalFov = package.cameras[package.nodes[node].camera].verticalFov};
        }
    }
    FAIL("the package has no camera");
    return {};
}

float3 rgb(const float4& value) {
    return {value.x, value.y, value.z};
}

} // namespace

TEST_CASE("Cornell box acceptance: hits and debug views agree with a CPU raycaster") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("cornell_box");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const renderer::SceneViews sceneViews = requireOk(renderer::SceneViews::create(*gpu.pipelines));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        graph.setSyncMode(graph::SyncMode::Precise);

        const renderer::Camera camera = packageCamera(package);
        constexpr VkExtent2D kExtent{.width = 160, .height = 120};
        const std::array views = {DebugView::Albedo,       DebugView::GeometricNormal, DebugView::Depth,
                                  DebugView::Barycentrics, DebugView::InstanceId,      DebugView::MaterialId,
                                  DebugView::PrimitiveId};
        const Rendered rendered =
            render(gpu, graph, *gpuScene, sceneViews, camera, kExtent, views, {.depthMin = 0.0F, .depthMax = 2.0F});

        std::vector<uint2> pixels = {uint2{kExtent.width / 2, kExtent.height / 2}};
        for (uint32_t y = 3; y < kExtent.height; y += 8) {
            for (uint32_t x = 3; x < kExtent.width; x += 8) {
                pixels.push_back(uint2{x, y});
            }
        }
        size_t compared = 0;
        size_t misses = 0;
        std::map<uint32_t, float3> instanceColors;
        std::map<uint32_t, float3> materialColors;
        std::map<std::pair<uint32_t, uint32_t>, float3> surfaceColors;
        for (const uint2 pixel : pixels) {
            CAPTURE(pixel.x);
            CAPTURE(pixel.y);
            const size_t index = (size_t{pixel.y} * kExtent.width) + pixel.x;
            const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, uint2{kExtent.width, kExtent.height},
                                      float2{static_cast<float>(pixel.x) + 0.5F, static_cast<float>(pixel.y) + 0.5F});
            const ReferenceHit reference = castReference(package, ray);
            const GpuHit hit = decode(rendered.hits[index]);
            if (!reference.hit) {
                CHECK_FALSE(hit.hit);
                CHECK(rendered.view(DebugView::GeometricNormal)[index].x == 0.0F);
                ++misses;
                continue;
            }
            if (reference.ambiguous()) {
                continue;
            }
            ++compared;
            REQUIRE(hit.hit);
            CHECK(hit.instance == reference.instance);
            CHECK(hit.localGeometry == reference.localGeometry);
            CHECK(hit.primitive == reference.primitive);
            CHECK(std::abs(hit.barycentrics.x - reference.u) < 5e-4);
            CHECK(std::abs(hit.barycentrics.y - reference.v) < 5e-4);
            CHECK(hit.distance == doctest::Approx(reference.distance).epsilon(1e-4));

            const float3 normal = rgb(rendered.view(DebugView::GeometricNormal)[index]) * 2.0F - float3{1, 1, 1};
            CHECK(dot(normal, reference.normal) > 0.9999F);
            const float4 barycentrics = rendered.view(DebugView::Barycentrics)[index];
            CHECK(barycentrics.x + barycentrics.y + barycentrics.z == doctest::Approx(1.0F).epsilon(1e-5));
            CHECK(rendered.view(DebugView::Depth)[index].x == doctest::Approx(reference.distance / 2.0).epsilon(1e-4));
            if (package.materials[reference.material].name == "white") {
                const float3 albedo = rgb(rendered.view(DebugView::Albedo)[index]);
                CHECK(albedo.x == doctest::Approx(linearToSrgb(0.725F)).epsilon(1e-4));
                CHECK(albedo.y == doctest::Approx(linearToSrgb(0.71F)).epsilon(1e-4));
                CHECK(albedo.z == doctest::Approx(linearToSrgb(0.68F)).epsilon(1e-4));
            }
        }
        INFO(compared, " pixels compared, ", misses, " misses");
        CHECK(compared > 200);
        CHECK(misses > 0); // the box's open front shows the void around it

        // IDs, over every pixel: one color per instance, per material and per triangle, and different IDs look
        // different. The material comes from the hit's geometry, through the package.
        const std::vector<scene::MeshInstance> placed = scene::collectMeshInstances(package);
        const auto consistent = [](auto& seen, const auto& key, const float3& color) {
            const auto [it, inserted] = seen.try_emplace(key, color);
            return it->second == color;
        };
        size_t inconsistent = 0;
        for (size_t index = 0; index < rendered.hits.size(); ++index) {
            const GpuHit hit = decode(rendered.hits[index]);
            if (!hit.hit) {
                continue;
            }
            const uint32_t material = package.meshes[placed[hit.instance].mesh].primitives[hit.localGeometry].material;
            inconsistent +=
                consistent(instanceColors, hit.instance, rgb(rendered.view(DebugView::InstanceId)[index])) ? 0 : 1;
            inconsistent +=
                consistent(materialColors, material, rgb(rendered.view(DebugView::MaterialId)[index])) ? 0 : 1;
            inconsistent +=
                consistent(surfaceColors, std::pair{hit.instance, (hit.localGeometry * 1000) + hit.primitive},
                           rgb(rendered.view(DebugView::PrimitiveId)[index]))
                    ? 0
                    : 1;
        }
        CHECK(inconsistent == 0);
        for (const auto* seen : {&instanceColors, &materialColors}) {
            std::vector<float3> colors;
            for (const auto& [key, color] : *seen) {
                CHECK(std::ranges::find(colors, color) == colors.end());
                colors.push_back(color);
            }
        }
        CHECK(instanceColors.size() == 4); // room, both blocks, light
        CHECK(materialColors.size() == 4);
        CHECK(surfaceColors.size() > 20); // the visible walls, block faces and light, two triangles each
    });
}

namespace {

// The sRGB transfer function, decoding. Source: IEC 61966-2-1:1999.
float srgbToLinear(float encoded) {
    return encoded <= 0.04045F ? encoded / 12.92F : std::pow((encoded + 0.055F) / 1.055F, 2.4F);
}

} // namespace

TEST_CASE("the emission view shows the one emission lookup's radiance, exposed (decision 0012)") {
    runGpuTest([](GpuContext& gpu) {
        const renderer::SceneViews sceneViews = requireOk(renderer::SceneViews::create(*gpu.pipelines));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const std::array views = {DebugView::Emission};

        SUBCASE("the Cornell light") {
            const scene::Package package = loadCooked("cornell_box");
            const auto gpuScene =
                requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
            constexpr VkExtent2D kExtent{.width = 160, .height = 120};
            // An exposure of 5: the light's (17, 12, 4) cd/m^2 is stored as (0.17, 0.12, 0.04) and displays as
            // (0.85, 0.6, 0.2) before sRGB encoding.
            constexpr float kExposure = 5.0F;
            const float ev100 = std::log2(100.0F / (1.2F * kExposure));
            CHECK(renderer::exposureFromEv100(ev100) == doctest::Approx(kExposure).epsilon(1e-5));
            const Rendered rendered =
                render(gpu, graph, *gpuScene, sceneViews, packageCamera(package), kExtent, views, {.ev100 = ev100});
            const std::vector<scene::MeshInstance> placed = scene::collectMeshInstances(package);
            size_t lightPixels = 0;
            size_t darkPixels = 0;
            for (size_t index = 0; index < rendered.hits.size(); ++index) {
                const GpuHit hit = decode(rendered.hits[index]);
                if (!hit.hit) {
                    continue;
                }
                const uint32_t material =
                    package.meshes[placed[hit.instance].mesh].primitives[hit.localGeometry].material;
                const float4 shown = rendered.view(DebugView::Emission)[index];
                if (package.materials[material].name == "light") {
                    ++lightPixels;
                    CHECK(shown.x == doctest::Approx(linearToSrgb(0.85F)).epsilon(1e-4));
                    CHECK(shown.y == doctest::Approx(linearToSrgb(0.6F)).epsilon(1e-4));
                    CHECK(shown.z == doctest::Approx(linearToSrgb(0.2F)).epsilon(1e-4));
                    // Alpha holds the stored luminance, unexposed.
                    CHECK(shown.w ==
                          doctest::Approx((0.2126F * 0.17F) + (0.7152F * 0.12F) + (0.0722F * 0.04F)).epsilon(1e-4));
                } else {
                    ++darkPixels;
                    CHECK(rgb(shown) == float3{0.0F, 0.0F, 0.0F});
                }
            }
            INFO(lightPixels, " light pixels, ", darkPixels, " others");
            CHECK(lightPixels > 20);
            CHECK(darkPixels > 1000);
        }

        SUBCASE("an emission texture") {
            const scene::Package package = loadCooked("textured_quad");
            const auto gpuScene =
                requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
            constexpr VkExtent2D kExtent{.width = 64, .height = 64};
            // 5000 cd/m^2 times the texture's (255, 128, 0): stored as 50 times the decoded texel. An exposure of
            // 0.01 displays it at half the texel.
            constexpr float kExposure = 0.01F;
            const renderer::Camera camera{.viewToWorld = makeTranslation({0.0F, 0.0F, 2.0F}),
                                          .verticalFov = std::numbers::pi_v<float> / 3.0F};
            const Rendered rendered = render(gpu, graph, *gpuScene, sceneViews, camera, kExtent, views,
                                             {.ev100 = std::log2(100.0F / (1.2F * kExposure))});
            const scene::Material& material = package.materials[0];
            REQUIRE(material.emissionTexture != scene::kNone);
            const tools::CookedTexture texture =
                requireOk(tools::readCookedTexture(package.textures[material.emissionTexture].ktx2));
            // A flat color, so every texel and every mip decodes the same.
            const float4 texel = texture.levels[0].texels[0];
            const float3 expected{linearToSrgb(0.5F * srgbToLinear(texel.x)),
                                  linearToSrgb(0.5F * srgbToLinear(texel.y)),
                                  linearToSrgb(0.5F * srgbToLinear(texel.z))};
            size_t checked = 0;
            for (size_t index = 0; index < rendered.hits.size(); ++index) {
                if (!decode(rendered.hits[index]).hit) {
                    continue;
                }
                ++checked;
                const float3 shown = rgb(rendered.view(DebugView::Emission)[index]);
                CHECK(std::abs(shown.x - expected.x) < 2e-3F);
                CHECK(std::abs(shown.y - expected.y) < 2e-3F);
                CHECK(std::abs(shown.z - expected.z) < 2e-3F);
            }
            CHECK(checked > 500);
        }
    });
}

TEST_CASE("the texture LOD follows the ray cone, and a flat normal map leaves the normal alone") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("textured_quad");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const renderer::SceneViews sceneViews = requireOk(renderer::SceneViews::create(*gpu.pipelines));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);

        constexpr VkExtent2D kExtent{.width = 128, .height = 128};
        constexpr float kFov = std::numbers::pi_v<float> / 3.0F;
        const std::array views = {DebugView::TextureLod, DebugView::ShadingNormal};
        for (const float distance : {0.5F, 2.0F, 8.0F}) {
            CAPTURE(distance);
            const renderer::Camera camera{.viewToWorld = makeTranslation({0.0F, 0.0F, distance}), .verticalFov = kFov};
            const Rendered rendered = render(gpu, graph, *gpuScene, sceneViews, camera, kExtent, views);
            // Pixels near the center and toward a corner, where the cosine term matters more.
            for (const uint2 pixel : {uint2{64, 64}, uint2{40, 90}, uint2{70, 30}}) {
                const size_t index = (size_t{pixel.y} * kExtent.width) + pixel.x;
                const Ray ray =
                    cameraRay(camera.viewToWorld, kFov, uint2{kExtent.width, kExtent.height},
                              float2{static_cast<float>(pixel.x) + 0.5F, static_cast<float>(pixel.y) + 0.5F});
                const ReferenceHit reference = castReference(package, ray);
                if (!reference.hit) {
                    continue;
                }
                // Each triangle covers half the UV square (half of 16x16 texels) and half a square meter:
                // delta = 1/2 log2(128 / 0.5) = 4.
                const double cosine = std::abs(dot(ray.direction, reference.normal));
                const double expected =
                    4.0 + std::log2(pixelSpreadAngle(kFov, kExtent.height) * reference.distance) - std::log2(cosine);
                CAPTURE(pixel.x);
                CAPTURE(pixel.y);
                CHECK(rendered.view(DebugView::TextureLod)[index].w == doctest::Approx(expected).epsilon(1e-3));
                // The cooked normal map is flat (128, 128, 255): the shading normal stays the quad's +z.
                const float3 normal = rgb(rendered.view(DebugView::ShadingNormal)[index]) * 2.0F - float3{1, 1, 1};
                CHECK(normal.z > 0.9999F);
            }
        }
    });
}

TEST_CASE("alpha-masked texels let primary rays through, opaque ones stop them") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("alpha_quad");
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const renderer::SceneViews sceneViews = requireOk(renderer::SceneViews::create(*gpu.pipelines));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);

        constexpr VkExtent2D kExtent{.width = 96, .height = 96};
        const renderer::Camera camera{.viewToWorld = makeTranslation({0.0F, 0.0F, 1.5F}),
                                      .verticalFov = std::numbers::pi_v<float> / 3.0F};
        const Rendered rendered = render(gpu, graph, *gpuScene, sceneViews, camera, kExtent, {});
        size_t opaque = 0;
        size_t cutOut = 0;
        for (uint32_t y = 0; y < kExtent.height; ++y) {
            for (uint32_t x = 0; x < kExtent.width; ++x) {
                const Ray ray = cameraRay(camera.viewToWorld, camera.verticalFov, uint2{kExtent.width, kExtent.height},
                                          float2{static_cast<float>(x) + 0.5F, static_cast<float>(y) + 0.5F});
                // Where the ray meets the quad's plane z = 0, and the texel there (UV (0, 0) at the top-left).
                const float t = -ray.origin.z / ray.direction.z;
                const float3 point = ray.origin + ray.direction * t;
                if (std::abs(point.x) >= 0.5F || std::abs(point.y) >= 0.5F) {
                    continue;
                }
                const float texelX = (point.x + 0.5F) * 8.0F;
                const float texelY = (0.5F - point.y) * 8.0F;
                // Skip where bilinear filtering blends a 2x2-texel cell with its neighbor.
                const auto toBoundary = [](float texel) {
                    return std::abs(texel - (2.0F * std::round(texel / 2.0F)));
                };
                if (toBoundary(texelX) < 0.75F || toBoundary(texelY) < 0.75F) {
                    continue;
                }
                const bool expectOpaque = ((static_cast<int>(texelX) / 2) + (static_cast<int>(texelY) / 2)) % 2 == 0;
                CAPTURE(x);
                CAPTURE(y);
                CHECK(decode(rendered.hits[(size_t{y} * kExtent.width) + x]).hit == expectOpaque);
                (expectOpaque ? opaque : cutOut) += 1;
            }
        }
        INFO(opaque, " opaque and ", cutOut, " cut-out pixels checked");
        CHECK(opaque > 100);
        CHECK(cutOut > 100);
    });
}

TEST_CASE("offset ray origins never hit their own triangle, from 1 m to 100 km from the origin") {
    runGpuTest([](GpuContext& gpu) {
        // A 2x2 m quad facing +y, placed at (m, m, m) for each magnitude m.
        scene::Package package;
        package.positions = {float3{-1, 0, -1}, float3{1, 0, -1}, float3{1, 0, 1}, float3{-1, 0, 1}};
        package.attributes.resize(4);
        package.indices = {0, 2, 1, 0, 3, 2}; // counterclockwise seen from +y
        package.materials.push_back(scene::Material{.name = "plain"});
        package.meshes.push_back(scene::Mesh{
            .name = "quad",
            .primitives = {scene::Primitive{.material = 0,
                                            .firstVertex = 0,
                                            .vertexCount = 4,
                                            .firstIndex = 0,
                                            .indexCount = 6,
                                            .opaque = 1,
                                            .bounds = {.min = {-1, 0, -1}, .max = {1, 0, 1}}}},
        });
        const std::array magnitudes = {1.0F, 100.0F, 1e4F, 1e5F};
        for (const float magnitude : magnitudes) {
            package.rootNodes.push_back(static_cast<uint32_t>(package.nodes.size()));
            package.nodes.push_back(
                scene::Node{.name = "quad", .translation = {magnitude, magnitude, magnitude}, .mesh = 0});
        }
        REQUIRE(scene::validate(package).empty());
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const rhi::PipelineHandle pipeline =
            requireOk(gpu.pipelines->createCompute({.name = "ray offset", .shader = {.module = "tests.RayOffset"}}));
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);

        // Per magnitude, 256 rays onto spread points of the quad, from 30 to 89 degrees off the normal, each starting
        // 1 m before its target.
        std::vector<float4> rays;
        constexpr uint32_t kRaysPerQuad = 256;
        for (const float magnitude : magnitudes) {
            for (uint32_t i = 0; i < kRaysPerQuad; ++i) {
                const uint32_t column = i % 16;
                const uint32_t row = i / 16;
                const float fx = (static_cast<float>(column) / 16.0F) - 0.47F;
                const float fz = (static_cast<float>(row) / 16.0F) - 0.47F;
                const float theta =
                    (30.0F + (59.0F * static_cast<float>(i) / kRaysPerQuad)) * std::numbers::pi_v<float> / 180.0F;
                const float phi = static_cast<float>(i) * 2.399963F; // golden angle
                const float3 direction{std::sin(theta) * std::cos(phi), -std::cos(theta),
                                       std::sin(theta) * std::sin(phi)};
                const float3 target{magnitude + fx, magnitude, magnitude + fz};
                const float3 origin = target - direction;
                rays.push_back(float4{origin.x, origin.y, origin.z, 0.0F});
                rays.push_back(float4{direction.x, direction.y, direction.z, 2.0F});
            }
        }
        const auto count = static_cast<uint32_t>(rays.size() / 2);
        const rhi::BufferHandle rayBuffer = requireOk(gpu.resources->createBuffer(
            {.name = "offset rays", .size = rays.size() * sizeof(float4), .memory = rhi::MemoryUsage::Upload}));
        std::memcpy(gpu.resources->buffer(rayBuffer).mapped, rays.data(), rays.size() * sizeof(float4));
        requireOk(gpu.resources->flush(gpu.resources->buffer(rayBuffer)));

        const auto run = [&](uint32_t applyOffset) {
            const rhi::BufferHandle resultBuffer = requireOk(gpu.resources->createBuffer(
                {.name = "offset results", .size = count * sizeof(uint32_t), .memory = rhi::MemoryUsage::Readback}));
            runFrame(gpu, [&](const rhi::Frame& frame) {
                const scene::SceneBindings bindings = requireOk(gpuScene->declareFrame(graph, *frame.transient));
                const graph::BufferRef raysRef = graph.importBuffer(rayBuffer);
                const graph::BufferRef results = graph.importBuffer(resultBuffer);
                std::vector<graph::Access> accesses = bindings.reads;
                accesses.push_back(use(raysRef, Usage::ComputeRead));
                accesses.push_back(use(results, Usage::ComputeWrite));
                graph.addPass("ray offset", std::move(accesses), [&](graph::PassContext& context) -> Result<> {
                    const shared::RayOffsetTestParams params{
                        .tlas = bindings.tlas,
                        .geometries = bindings.geometries,
                        .instances = bindings.instances,
                        .rays = context.buffer(raysRef).address,
                        .results = context.buffer(results).address,
                        .rayCount = count,
                        .applyOffset = applyOffset,
                    };
                    return context.commands().dispatch(pipeline, params, (count + 63) / 64);
                });
                graph.addPass("read results", {use(results, Usage::HostRead)},
                              [](graph::PassContext&) -> Result<> { return {}; });
                requireOk(graph.execute(frame));
            });
            requireOk(gpu.frames->waitIdle());
            const rhi::Buffer& buffer = gpu.resources->buffer(resultBuffer);
            requireOk(gpu.resources->invalidate(buffer));
            std::vector<uint32_t> values(count);
            std::memcpy(values.data(), buffer.mapped, count * sizeof(uint32_t));
            gpu.resources->destroy(resultBuffer);
            return values;
        };

        const std::vector<uint32_t> offset = run(1);
        const std::vector<uint32_t> raw = run(0);
        for (size_t m = 0; m < magnitudes.size(); ++m) {
            CAPTURE(magnitudes[m]);
            const auto first = offset.begin() + static_cast<std::ptrdiff_t>(m * kRaysPerQuad);
            const auto last = first + kRaysPerQuad;
            CHECK(std::count(first, last, 2U) == 0); // every ray found the quad
            CHECK(std::count(first, last, 1U) == 0); // and never hit it again from the offset origin
        }
        // Without the offset, the same rays do hit their own triangle again, so the check above means something.
        const auto selfHits = std::count(raw.begin(), raw.end(), 1U);
        INFO(selfHits, " self-hits without the offset");
        CHECK(selfHits > 0);
    });
}
