// Moving emitters (plan: Emissive triangle lighting › Moving lights; the design notes, step 8): the
// light BVH's GPU refit (passes.LightBvhRefit) against the host's (scene/LightBvh's refitLightBvhBounds) on
// moving_lights.gltf, where an emissive cube rides an animated node and an emissive bar is skinned, with the emitters'
// triangles posed independently on the CPU.

#include "GpuContext.h"
#include "GpuKernels.h"
#include "core/Math.h"
#include "graph/RenderGraph.h"
#include "scene/Animation.h"
#include "scene/EmissionProfile.h"
#include "scene/GpuScene.h"
#include "scene/LightBvh.h"
#include "scene/Package.h"
#include "scene/SceneGraph.h"
#include "shared/Scene.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <random>
#include <span>
#include <vector>

using namespace vcpt;
using graph::Usage;
using shared::GpuLightNode;
using vcpt::test::GpuContext;
using vcpt::test::readBuffer;
using vcpt::test::requireOk;
using vcpt::test::runFrame;
using vcpt::test::runGpuTest;

namespace {

scene::Package loadCooked(const std::string& name) {
    return requireOk(scene::readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / (name + ".vcscene")));
}

// The emitters' triangles at a pose, in the scene's emitter order (ScenePackage's: the placed meshes in
// collectMeshInstances order, their emitting primitives, their triangles), each as its light bounds: rigid instances
// by their node's posed transform, skinned ones by linear blend skinning on the CPU, as the GPU scene tests' reference
// skins. Powers are left at 1; a refit keeps the tree's.
std::vector<scene::LightBounds> posedEmitterBounds(const scene::Package& package, const scene::AnimationState& state) {
    std::vector<scene::NodePose> pose = scene::restPose(package);
    if (state.clip < package.animations.size()) {
        scene::sampleAnimation(package.animations[state.clip], state.time, pose);
    }
    const std::vector<float3x4> world = scene::computeWorldTransforms(package, pose);
    std::vector<scene::LightBounds> bounds;
    for (const scene::MeshInstance& placed : scene::collectMeshInstances(package)) {
        const scene::Mesh& mesh = package.meshes[placed.mesh];
        const uint32_t skin = package.nodes[placed.node].skin;
        const bool skinned = mesh.skinned != 0 && skin != scene::kNone;
        std::vector<float3x4> palette;
        if (skinned) {
            palette = scene::jointPalette(package.skins[skin], world);
        }
        const auto posed = [&](uint32_t vertex) {
            if (!skinned) {
                return transformPoint(world[placed.node], package.positions[vertex]);
            }
            const scene::SkinInfluences& influences = package.skinInfluences[vertex];
            float3 position{};
            for (size_t i = 0; i < 4; ++i) {
                const uint32_t joint = influences.joints[i] < palette.size() ? influences.joints[i] : 0U;
                position += transformPoint(palette[joint], package.positions[vertex]) *
                            (static_cast<float>(influences.weights[i]) / 65535.0F);
            }
            return position;
        };
        for (const scene::Primitive& primitive : mesh.primitives) {
            const scene::Material& material = package.materials[primitive.material];
            if (!(luminance(material.emissiveFactor * material.emissiveStrength) > 0.0F)) {
                continue;
            }
            const float cosThetaE = scene::emissionProfile(material).cosOuter;
            for (uint32_t t = 0; t < primitive.indexCount / 3; ++t) {
                std::array<float3, 3> corners{};
                for (uint32_t k = 0; k < 3; ++k) {
                    corners[k] = posed(primitive.firstVertex + package.indices[primitive.firstIndex + (t * 3) + k]);
                }
                bounds.push_back(scene::triangleLightBounds(corners, 1.0F, material.doubleSided != 0, cosThetaE));
            }
        }
    }
    return bounds;
}

// One frame at the scene's animation state, with the GPU's light BVH nodes copied out after its passes.
std::vector<GpuLightNode> frameNodes(GpuContext& gpu, graph::RenderGraph& graph, scene::GpuScene& scene) {
    const size_t count = scene.lightBvh().nodes.size();
    const uint64_t bytes = count * sizeof(GpuLightNode);
    const rhi::BufferHandle readback = requireOk(gpu.resources->createBuffer({.name = "light nodes readback",
                                                                              .size = bytes,
                                                                              .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                                              .memory = rhi::MemoryUsage::Readback}));
    runFrame(gpu, [&](const rhi::Frame& frame) {
        requireOk(scene.declareFrame(graph, *frame.transient));
        const graph::BufferRef source = graph.importBuffer(scene.lightNodeBuffer());
        const graph::BufferRef target = graph.importBuffer(readback);
        graph.addPass("copy light nodes", {use(source, Usage::TransferSrc), use(target, Usage::TransferDst)},
                      [source, target, bytes](graph::PassContext& context) -> Result<> {
                          context.commands().copyBuffer(context.buffer(source), context.buffer(target), bytes);
                          return {};
                      });
        graph.addPass("read light nodes", {use(target, Usage::HostRead)},
                      [](graph::PassContext&) -> Result<> { return {}; });
        requireOk(graph.execute(frame));
    });
    requireOk(gpu.frames->waitIdle());
    std::vector<GpuLightNode> nodes = readBuffer<GpuLightNode>(gpu, readback, count);
    gpu.resources->destroy(readback);
    return nodes;
}

// The GPU's nodes against the host's refit: the same shape, flags and powers, and boxes and cones to float precision
// (the GPU unions cones in float, the host in double).
void checkNodes(std::span<const GpuLightNode> gpuNodes, std::span<const GpuLightNode> hostNodes) {
    REQUIRE(gpuNodes.size() == hostNodes.size());
    for (size_t i = 0; i < gpuNodes.size(); ++i) {
        const GpuLightNode& g = gpuNodes[i];
        const GpuLightNode& h = hostNodes[i];
        CAPTURE(i);
        CHECK(g.index == h.index);
        CHECK(g.flags == h.flags);
        CHECK(g.power == doctest::Approx(h.power).epsilon(1e-6));
        CHECK(g.cosThetaE == h.cosThetaE);
        for (size_t c = 0; c < 3; ++c) {
            CHECK(std::abs(g.boundsMin[c] - h.boundsMin[c]) <= 1e-5F + (1e-6F * std::abs(h.boundsMin[c])));
            CHECK(std::abs(g.boundsMax[c] - h.boundsMax[c]) <= 1e-5F + (1e-6F * std::abs(h.boundsMax[c])));
        }
        CHECK(std::abs(g.cosThetaO - h.cosThetaO) <= 1e-4F);
        // A cone (nearly) the whole sphere has no meaningful axis.
        if (h.cosThetaO > -0.999F) {
            CHECK(dot(g.axis, h.axis) >= 1.0F - 1e-4F);
        }
    }
}

} // namespace

// The refit follows the pose: at several times of the clip the GPU's nodes match the host's refit of the triangles
// posed on the CPU, the moved ones differ from the rest pose's, and when the clip is cleared the nodes return to the
// rest pose's bounds.
TEST_CASE("the light BVH's GPU refit follows animated and skinned emitters as the host's refit does") {
    runGpuTest([](GpuContext& gpu) {
        const scene::Package package = loadCooked("moving_lights");
        graph::RenderGraph graph(*gpu.resources, *gpu.pipelines, *gpu.bindless);
        const auto gpuScene =
            requireOk(scene::GpuScene::create(gpu.device, *gpu.resources, *gpu.frames, *gpu.pipelines, package));
        const scene::PackageId id = gpuScene->packages().front();
        REQUIRE(gpuScene->stats().emitters == 2 + 12 + 64); // the panel, the cube, the bar
        const scene::LightBvh rest = gpuScene->lightBvh();

        for (const float time : {0.0F, 0.37F, 1.0F}) {
            CAPTURE(time);
            const scene::AnimationState state{.clip = 0, .time = time};
            gpuScene->setAnimation(id, state);
            const std::vector<GpuLightNode> gpuNodes = frameNodes(gpu, graph, *gpuScene);
            scene::LightBvh expected = rest;
            scene::refitLightBvhBounds(expected, posedEmitterBounds(package, state));
            checkNodes(gpuNodes, expected.nodes);
            if (time == 1.0F) {
                // The root's box moved with the cube and the bar.
                CHECK(gpuNodes[0].boundsMax.x != rest.nodes[0].boundsMax.x);
            }

            // Every emitter that faces a point, by a margin, can be chosen there: the refit bounds stay conservative.
            const std::vector<scene::LightBounds> posed = posedEmitterBounds(package, state);
            std::mt19937 random(11);
            std::uniform_real_distribution<float> coordinate(-1.9F, 1.9F);
            size_t missed = 0;
            size_t checked = 0;
            for (int p = 0; p < 64; ++p) {
                const float3 point{coordinate(random), 0.05F + (std::abs(coordinate(random)) * 1.2F),
                                   coordinate(random)};
                for (uint32_t e = 0; e < posed.size(); ++e) {
                    const float3 center = (posed[e].boundsMin + posed[e].boundsMax) * 0.5F;
                    const float3 toPoint = point - center;
                    if (dot(toPoint, posed[e].axis) <= 0.05F * length(toPoint)) {
                        continue;
                    }
                    ++checked;
                    if (!(scene::lightBvhPmf(gpuNodes, rest.trails, point, float3{}, e) > 0.0F)) {
                        ++missed;
                    }
                }
            }
            CHECK(checked > 1000);
            CHECK(missed == 0);
        }

        // Back to the rest pose: one more refit puts the rest bounds back, and then none runs.
        gpuScene->setAnimation(id, {});
        scene::LightBvh expected = rest;
        scene::refitLightBvhBounds(expected, posedEmitterBounds(package, {}));
        checkNodes(frameNodes(gpu, graph, *gpuScene), expected.nodes);
        checkNodes(frameNodes(gpu, graph, *gpuScene), expected.nodes);
    });
}
