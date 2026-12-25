#include "cooker/Cooker.h"
#include "cooker/MeshCooking.h"
#include "cooker/TextureCooking.h"
#include "core/Packing.h"
#include "scene/Animation.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <numbers>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace vcpt;
using namespace vcpt::scene;
using namespace vcpt::tools;

namespace {

const std::filesystem::path kGenerated = std::filesystem::path(VCPT_ASSET_DIR) / "generated";

CookedScene cookFixture(std::string_view name) {
    auto cooked = cookGltf(kGenerated / name);
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? std::string() : cooked.error().message));
    return std::move(*cooked);
}

bool near(const float3& a, const float3& b, float tolerance = 1e-4F) {
    return std::abs(a.x - b.x) <= tolerance && std::abs(a.y - b.y) <= tolerance && std::abs(a.z - b.z) <= tolerance;
}

int weightSum(const SkinInfluences& influences) {
    return std::accumulate(influences.weights.begin(), influences.weights.end(), 0);
}

// A unit quad in the xy plane facing +z, as two triangles over six unshared corners.
SourcePrimitive unweldedQuad() {
    const std::vector<float3> corners = {float3{0, 0, 0}, float3{1, 0, 0}, float3{1, 1, 0},
                                         float3{0, 0, 0}, float3{1, 1, 0}, float3{0, 1, 0}};
    SourcePrimitive quad;
    for (const float3& corner : corners) {
        quad.positions.push_back(corner);
        quad.normals.push_back(float3{0.0F, 0.0F, 1.0F});
        // glTF UVs: v grows down the image, so the top of the quad (y = 1) is v = 0.
        quad.uvs.push_back(float2{corner.x, 1.0F - corner.y});
    }
    quad.indices = {0, 1, 2, 3, 4, 5};
    return quad;
}

// A tensor's quadratic form a · K b from curvatureComponents' (xx, xy, xz, yy, yz, zz).
float curvatureForm(const std::array<float, 6>& k, const float3& a, const float3& b) {
    const float3 kb{k[0] * b.x + k[1] * b.y + k[2] * b.z, k[1] * b.x + k[3] * b.y + k[4] * b.z,
                    k[2] * b.x + k[4] * b.y + k[5] * b.z};
    return dot(a, kb);
}

// A latitude-longitude grid of `rings` by `segments` quads over a surface given by its point and outward normal at
// (u, v) in [0, 1]², with a UV seam: the last column repeats the first at u = 1.
template <typename Surface>
SourcePrimitive gridMesh(uint32_t rings, uint32_t segments, Surface surface) {
    SourcePrimitive mesh;
    for (uint32_t i = 0; i <= rings; ++i) {
        for (uint32_t j = 0; j <= segments; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(segments);
            const float v = static_cast<float>(i) / static_cast<float>(rings);
            const auto [position, normal] = surface(u, v);
            mesh.positions.push_back(position);
            mesh.normals.push_back(normal);
            mesh.uvs.push_back(float2{u, v});
        }
    }
    for (uint32_t i = 0; i < rings; ++i) {
        for (uint32_t j = 0; j < segments; ++j) {
            const uint32_t a = (i * (segments + 1)) + j;
            const uint32_t b = a + segments + 1;
            mesh.indices.insert(mesh.indices.end(), {a, a + 1, b + 1, a, b + 1, b});
        }
    }
    return mesh;
}

constexpr float kPi = std::numbers::pi_v<float>;

} // namespace

TEST_CASE("skin weights quantize to unorm16 summing to exactly 65535") {
    for (const float4& weights :
         {float4{1.0F, 0.0F, 0.0F, 0.0F}, float4{1.0F / 3.0F, 1.0F / 3.0F, 1.0F / 3.0F, 0.0F},
          float4{0.25F, 0.25F, 0.25F, 0.25F}, float4{0.7F, 0.2F, 0.05F, 0.05F}, float4{2.0F, 1.0F, 0.0F, 0.0F}}) {
        const auto quantized = quantizeWeights(weights);
        CHECK(quantized[0] + quantized[1] + quantized[2] + quantized[3] == 65535);
    }
    CHECK(quantizeWeights({2.0F, 1.0F, 0.0F, 0.0F})[0] == 43690); // renormalized: 2/3
    // Negative and non-finite weights count as zero; nothing left gives the first joint everything.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CHECK(quantizeWeights({-1.0F, nan, 0.5F, 0.0F}) == std::array<uint16_t, 4>{0, 0, 65535, 0});
    CHECK(quantizeWeights({0.0F, 0.0F, 0.0F, 0.0F}) == std::array<uint16_t, 4>{65535, 0, 0, 0});
}

TEST_CASE("mesh cooking welds equal corners and keeps the triangles") {
    auto cooked = cookPrimitive(unweldedQuad());
    REQUIRE(cooked.has_value());
    CHECK(cooked->positions.size() == 4);
    CHECK(cooked->attributes.size() == 4);
    CHECK(cooked->indices.size() == 6);
    CHECK(cooked->skinInfluences.empty());
    CHECK(cooked->droppedTriangles == 0);
    CHECK(cooked->bounds.min == float3{0.0F, 0.0F, 0.0F});
    CHECK(cooked->bounds.max == float3{1.0F, 1.0F, 0.0F});
    // Both triangles still face +z through the new indices.
    for (size_t first = 0; first < cooked->indices.size(); first += 3) {
        const float3& a = cooked->positions[cooked->indices[first]];
        const float3& b = cooked->positions[cooked->indices[first + 1]];
        const float3& c = cooked->positions[cooked->indices[first + 2]];
        CHECK(cross(b - a, c - a).z > 0.0F);
    }
}

TEST_CASE("mesh cooking keeps corners apart when any attribute differs") {
    SourcePrimitive quad = unweldedQuad();
    // A UV seam: corner 3 shares corner 0's position but not its UV.
    quad.uvs[3] = float2{0.5F, 0.5F};
    auto cooked = cookPrimitive(quad);
    REQUIRE(cooked.has_value());
    CHECK(cooked->positions.size() == 5);
}

TEST_CASE("mesh cooking drops degenerate triangles and repairs bad normals") {
    SourcePrimitive mesh;
    mesh.positions = {float3{0, 0, 0}, float3{1, 0, 0}, float3{0, 1, 0}, float3{2, 0, 0}};
    mesh.normals = {float3{0, 0, 0}, float3{0, 0, 2}, float3{0, 0, std::numeric_limits<float>::infinity()},
                    float3{0, 0, 1}};
    // The second triangle repeats an index; the third is collinear (zero area).
    mesh.indices = {0, 1, 2, 0, 0, 1, 0, 1, 3};
    auto cooked = cookPrimitive(mesh);
    REQUIRE(cooked.has_value());
    CHECK(cooked->droppedTriangles == 2);
    CHECK(cooked->indices.size() == 3);
    CHECK(cooked->replacedNormals == 2);
    // The zero and infinite normals became the face normal, and the long one was normalized.
    for (const VertexAttributes& attributes : cooked->attributes) {
        CHECK(near(unpackNormal(attributes.normal), {0.0F, 0.0F, 1.0F}));
    }
}

TEST_CASE("mesh cooking fills in flat normals and tangents when attributes are missing") {
    SourcePrimitive mesh;
    mesh.positions = {float3{0, 0, 0}, float3{1, 0, 0}, float3{0, 0, -1}};
    mesh.indices = {0, 1, 2}; // counterclockwise seen from +y: x, then -z
    auto cooked = cookPrimitive(mesh);
    REQUIRE(cooked.has_value());
    for (const VertexAttributes& attributes : cooked->attributes) {
        const float3 normal = unpackNormal(attributes.normal);
        const Tangent tangent = unpackTangent(attributes.tangent);
        CHECK(near(normal, {0.0F, 1.0F, 0.0F}));
        CHECK(std::abs(dot(normal, tangent.direction)) < 1e-3F);
        CHECK(tangent.bitangentSign == 1.0F);
    }
}

// Decision 0158: Rusinkiewicz 2004's per-vertex tensors. A smooth sphere bends by 1/R in every direction and a
// cylinder by 1/R around and 0 along its axis, at every vertex, the seam's and the poles' copies included; their
// normals are exact, so only the halves' rounding and the packed normals' error remain.
TEST_CASE("mesh cooking estimates each vertex's curvature tensor") {
    constexpr float kRadius = 0.5F;
    SUBCASE("a sphere") {
        const SourcePrimitive sphere = gridMesh(16, 32, [](float u, float v) {
            const float theta = (1.0F - v) * kPi; // from the south pole up, so the grid winds outward
            const float phi = u * 2.0F * kPi;
            // The poles exactly on the axis, so their copies meet in one point.
            const bool pole = v == 0.0F || v == 1.0F;
            const float sine = pole ? 0.0F : std::sin(theta);
            const float cosine = pole ? (v == 0.0F ? -1.0F : 1.0F) : std::cos(theta);
            const float3 normal{sine * std::cos(phi), cosine, -sine * std::sin(phi)};
            return std::pair{normal * kRadius, normal};
        });
        auto cooked = cookPrimitive(sphere);
        REQUIRE(cooked.has_value());
        REQUIRE(cooked->curvatures.size() == cooked->positions.size());
        float worst = 0.0F;
        for (size_t i = 0; i < cooked->positions.size(); ++i) {
            const float3 normal = unpackNormal(cooked->attributes[i].normal);
            const float3 t1 = perpendicularUnit(normal);
            const float3 t2 = cross(normal, t1);
            const std::array<float, 6> k = curvatureComponents(cooked->curvatures[i]);
            worst = std::max({worst, std::abs(curvatureForm(k, t1, t1) * kRadius - 1.0F),
                              std::abs(curvatureForm(k, t2, t2) * kRadius - 1.0F),
                              std::abs(curvatureForm(k, t1, t2) * kRadius),
                              std::abs(curvatureForm(k, normal, normal) * kRadius)});
        }
        INFO("worst relative error ", worst);
        CHECK(worst < 0.01F);
    }
    SUBCASE("a cylinder") {
        const SourcePrimitive cylinder = gridMesh(8, 32, [](float u, float v) {
            const float phi = u * 2.0F * kPi;
            const float3 normal{std::cos(phi), 0.0F, -std::sin(phi)};
            return std::pair{(normal * kRadius) + float3{0.0F, v, 0.0F}, normal};
        });
        auto cooked = cookPrimitive(cylinder);
        REQUIRE(cooked.has_value());
        float worst = 0.0F;
        for (size_t i = 0; i < cooked->positions.size(); ++i) {
            const float3 normal = unpackNormal(cooked->attributes[i].normal);
            const float3 axis{0.0F, 1.0F, 0.0F};
            const float3 around = cross(axis, normal);
            const std::array<float, 6> k = curvatureComponents(cooked->curvatures[i]);
            worst = std::max({worst, std::abs(curvatureForm(k, around, around) * kRadius - 1.0F),
                              std::abs(curvatureForm(k, axis, axis) * kRadius),
                              std::abs(curvatureForm(k, axis, around) * kRadius)});
        }
        INFO("worst relative error ", worst);
        CHECK(worst < 0.01F);
    }
    SUBCASE("flat faces and skinned meshes read zero") {
        // A cube's two faces meeting at an edge, flat-shaded (no normals): the split normals keep each face flat.
        SourcePrimitive faces;
        faces.positions = {float3{0, 0, 0}, float3{1, 0, 0},  float3{1, 1, 0},  float3{0, 1, 0},
                           float3{1, 0, 0}, float3{1, 0, -1}, float3{1, 1, -1}, float3{1, 1, 0}};
        faces.indices = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
        auto flat = cookPrimitive(faces);
        REQUIRE(flat.has_value());
        SourcePrimitive skinned = gridMesh(4, 8, [](float u, float v) {
            const float phi = u * 2.0F * kPi;
            const float3 normal{std::cos(phi), 0.0F, -std::sin(phi)};
            return std::pair{normal + float3{0.0F, v, 0.0F}, normal};
        });
        skinned.joints.resize(skinned.positions.size());
        skinned.weights.resize(skinned.positions.size(), float4{1.0F, 0.0F, 0.0F, 0.0F});
        auto rigged = cookPrimitive(skinned);
        REQUIRE(rigged.has_value());
        for (const CookedPrimitive* cooked : {&*flat, &*rigged}) {
            REQUIRE(cooked->curvatures.size() == cooked->positions.size());
            for (const VertexCurvature& curvature : cooked->curvatures) {
                CHECK(curvature.halves == std::array<uint32_t, 3>{});
            }
        }
    }
}

TEST_CASE("mesh cooking rejects broken input") {
    SourcePrimitive mesh = unweldedQuad();
    mesh.indices.back() = 6;
    CHECK_FALSE(cookPrimitive(mesh).has_value());

    mesh = unweldedQuad();
    mesh.positions[2].x = std::numeric_limits<float>::quiet_NaN();
    CHECK_FALSE(cookPrimitive(mesh).has_value());

    mesh = unweldedQuad();
    mesh.uvs.pop_back();
    CHECK_FALSE(cookPrimitive(mesh).has_value());
}

TEST_CASE("the Cornell box cooks with its walls, materials and camera") {
    const CookedScene cooked = cookFixture("cornell_box.gltf");
    const Package& p = cooked.package;
    CHECK(cooked.warnings.empty());
    CHECK(p.cookerVersion == kCookerVersion);
    REQUIRE(p.meshes.size() == 4);
    CHECK(p.materials.size() == 4);
    CHECK(p.nodes.size() == 5);
    CHECK(p.rootNodes.size() == 5);
    CHECK(p.skinInfluences.empty());
    CHECK(cooked.stats.droppedTriangles == 0);

    // The room: floor, ceiling, back, right and left walls, each a quad of 4 welded vertices facing inside. The
    // measured left wall leans by about 0.7 degrees (its x runs from 549.6 to 556 mm), so the check is a cosine.
    const Mesh& room = p.meshes[0];
    REQUIRE(room.primitives.size() == 5);
    const std::array<float3, 5> inward = {float3{0, 1, 0}, float3{0, -1, 0}, float3{0, 0, -1}, float3{1, 0, 0},
                                          float3{-1, 0, 0}};
    for (size_t i = 0; i < 5; ++i) {
        CAPTURE(i);
        const Primitive& wall = room.primitives[i];
        CHECK(wall.vertexCount == 4);
        CHECK(wall.indexCount == 6);
        CHECK(wall.opaque == 1);
        for (uint32_t v = 0; v < wall.vertexCount; ++v) {
            CHECK(dot(unpackNormal(p.attributes[wall.firstVertex + v].normal), inward[i]) > 0.999F);
        }
        // Both triangles' windings face inside too.
        for (uint32_t first = wall.firstIndex; first < wall.firstIndex + wall.indexCount; first += 3) {
            const float3& a = p.positions[wall.firstVertex + p.indices[first]];
            const float3& b = p.positions[wall.firstVertex + p.indices[first + 1]];
            const float3& c = p.positions[wall.firstVertex + p.indices[first + 2]];
            CHECK(dot(normalize(cross(b - a, c - a)), inward[i]) > 0.999F);
        }
    }
    CHECK(p.materials[room.primitives[3].material].name == "green"); // right wall, x = 0
    CHECK(p.materials[room.primitives[4].material].name == "red");   // left wall, x = 0.556
    CHECK(near(room.primitives[0].bounds.max, {0.5528F, 0.0F, 0.5592F}));

    const Material& light = p.materials[3];
    CHECK(light.name == "light");
    CHECK(light.emissiveStrength == 17.0F);
    CHECK(near(light.emissiveFactor, {1.0F, 12.0F / 17.0F, 4.0F / 17.0F}, 1e-6F));
    CHECK(light.metallicFactor == 0.0F);

    REQUIRE(p.cameras.size() == 1);
    CHECK(p.cameras[0].verticalFov == doctest::Approx(2.0 * std::atan(12.5 / 35.0)));
    CHECK(p.cameras[0].near == doctest::Approx(0.01F));
    const Node& camera = p.nodes[4];
    CHECK(camera.camera == 0);
    CHECK(near(camera.translation, {0.278F, 0.273F, -0.8F}, 1e-6F));
    CHECK(camera.rotation == Quaternion{.x = 0.0F, .y = 1.0F, .z = 0.0F, .w = 0.0F});
}

TEST_CASE("tangents follow the normal map's axes: the bitangent points up the image") {
    const CookedScene cooked = cookFixture("textured_quad.gltf");
    const Package& p = cooked.package;
    REQUIRE(p.attributes.size() == 4);
    // The quad faces +z with UV (0, 0) at its top-left corner: u grows along +x, and up the image is +y.
    for (const VertexAttributes& attributes : p.attributes) {
        const float3 normal = unpackNormal(attributes.normal);
        const Tangent tangent = unpackTangent(attributes.tangent);
        CHECK(near(normal, {0.0F, 0.0F, 1.0F}));
        CHECK(near(tangent.direction, {1.0F, 0.0F, 0.0F}));
        CHECK(tangent.bitangentSign == 1.0F);
        CHECK(near(cross(normal, tangent.direction) * tangent.bitangentSign, {0.0F, 1.0F, 0.0F}));
    }
}

TEST_CASE("materials import every first-version parameter, extensions and extras included") {
    const CookedScene cooked = cookFixture("textured_quad.gltf");
    const Package& p = cooked.package;
    REQUIRE(p.materials.size() == 1);
    const Material& m = p.materials[0];
    CHECK(m.name == "every input");
    CHECK(m.baseColorFactor == float4{1.0F, 0.5F, 0.25F, 1.0F});
    CHECK(m.metallicFactor == 0.25F);
    CHECK(m.roughnessFactor == 0.75F);
    CHECK(m.emissiveFactor == float3{1.0F, 1.0F, 1.0F});
    CHECK(m.emissiveStrength == 5000.0F);
    CHECK(m.specularWeight == 0.5F);
    CHECK(m.ior == doctest::Approx(1.45F));
    CHECK(near(m.f82Tint, {0.9F, 0.8F, 0.7F}, 1e-6F));
    CHECK(m.emissionHdr == 0);
    CHECK(m.mirrorMaxRoughness == 0.3F); // decision 0157
    CHECK(m.alphaMode == AlphaMode::Opaque);
    CHECK(m.doubleSided == 0);
    // Four images in five roles (the normal map's image also as its spread): five textures, each referenced by its
    // slot.
    REQUIRE(p.textures.size() == 5);
    CHECK(p.textures[m.baseColorTexture].usage == TextureUsage::BaseColor);
    CHECK(p.textures[m.metallicRoughnessTexture].usage == TextureUsage::MetallicRoughness);
    CHECK(p.textures[m.normalTexture].usage == TextureUsage::Normal);
    CHECK(p.textures[m.emissionTexture].usage == TextureUsage::Emission);
    CHECK(p.textures[m.normalSpreadTexture].usage == TextureUsage::NormalSpread);
    REQUIRE(p.nodes.size() == 1);
    CHECK(p.nodes[0].lightGroup == "lamp");
    CHECK(cooked.warnings.empty());
    CHECK(cooked.stats.texturesCooked == 5);

    const CookedScene cutout = cookFixture("alpha_quad.gltf");
    REQUIRE(cutout.package.materials.size() == 1);
    CHECK(cutout.package.materials[0].alphaMode == AlphaMode::Mask);
    CHECK(cutout.package.materials[0].alphaCutoff == 0.5F);
    CHECK(cutout.package.materials[0].doubleSided == 1);
    CHECK(cutout.package.meshes[0].primitives[0].opaque == 0);
}

TEST_CASE("anisotropic materials import their strength and rotation") {
    const CookedScene cooked = cookFixture("brushed_metal.gltf");
    CHECK(cooked.warnings.empty());
    size_t found = 0;
    for (const Material& material : cooked.package.materials) {
        if (material.name == "brushed plate") {
            CHECK(material.anisotropyStrength == 0.9F);
            CHECK(material.anisotropyRotation == doctest::Approx(std::numbers::pi / 6.0));
            CHECK(material.anisotropyTexture == scene::kNone);
            ++found;
        } else if (material.name == "cap") {
            CHECK(material.anisotropyStrength == 0.0F);
            ++found;
        }
    }
    CHECK(found == 2);
}

TEST_CASE("clear coats import their weight and roughness") {
    const CookedScene cooked = cookFixture("clear_coat.gltf");
    CHECK(cooked.warnings.empty());
    size_t found = 0;
    for (const Material& material : cooked.package.materials) {
        if (material.name == "varnished wood") {
            CHECK(material.coatWeight == 0.7F);
            CHECK(material.coatRoughness == 0.15F);
            CHECK(material.coatTexture == scene::kNone);
            CHECK(material.coatNormalTexture == scene::kNone);
            ++found;
        } else if (material.name == "red paint") {
            CHECK(material.coatWeight == 1.0F);
            CHECK(material.coatRoughness == 0.0F);
            ++found;
        }
    }
    CHECK(found == 2);
}

TEST_CASE("instanced meshes, the node tree and every interpolation mode import") {
    const CookedScene cooked = cookFixture("instancing.gltf");
    const Package& p = cooked.package;
    REQUIRE(p.meshes.size() == 1);
    // A flat-shaded cube: 6 faces of 4 vertices; the 36 corners weld to 24.
    CHECK(p.positions.size() == 24);
    CHECK(p.indices.size() == 36);
    CHECK(cooked.stats.corners == 36);

    REQUIRE(p.nodes.size() == 3);
    CHECK(p.nodes[0].mesh == 0);
    CHECK(p.nodes[1].mesh == 0);
    CHECK(p.nodes[0].parent == 2);
    CHECK(p.nodes[1].parent == 2);
    CHECK(p.nodes[2].parent == kNone);
    CHECK(p.rootNodes == std::vector<uint32_t>{2});
    CHECK(p.nodes[0].translation == float3{-1.0F, 0.0F, 0.0F});

    REQUIRE(p.animations.size() == 1);
    const Animation& move = p.animations[0];
    CHECK(move.name == "move");
    REQUIRE(move.channels.size() == 3);
    CHECK(move.channels[0].node == 1);
    CHECK(move.channels[0].path == AnimationPath::Translation);
    CHECK(move.channels[0].interpolation == Interpolation::Linear);
    CHECK(move.channels[0].times == std::vector<float>{0.0F, 1.0F});
    CHECK(move.channels[0].values == std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F, 2.0F, 0.0F});
    CHECK(move.channels[1].path == AnimationPath::Rotation);
    CHECK(move.channels[1].interpolation == Interpolation::Step);
    REQUIRE(move.channels[1].values.size() == 8);
    CHECK(move.channels[1].values[5] == doctest::Approx(std::sqrt(0.5F))); // a quarter turn about y
    CHECK(move.channels[2].path == AnimationPath::Scale);
    CHECK(move.channels[2].interpolation == Interpolation::CubicSpline);
    CHECK(move.channels[2].values.size() == 18); // in-tangent, value, out-tangent per key
    CHECK(move.channels[2].values[12] == 2.0F);
}

TEST_CASE("named nodes cook without their meshes, and a name no node has is an error") {
    auto cooked = cookGltf(kGenerated / "instancing.gltf", {.dropMeshes = {"moving cube"}});
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? std::string() : cooked.error().message));
    const Package& p = cooked->package;
    REQUIRE(p.nodes.size() == 3);
    CHECK(p.nodes[0].mesh == 0);
    CHECK(p.nodes[1].name == "moving cube");
    CHECK(p.nodes[1].mesh == kNone);
    CHECK(p.nodes[1].parent == 2); // the node itself stays, for the tree and its animation
    CHECK(p.meshes.size() == 1);

    const auto missing = cookGltf(kGenerated / "instancing.gltf", {.dropMeshes = {"no such node"}});
    REQUIRE_FALSE(missing.has_value());
    CHECK(missing.error().message.find("no such node") != std::string::npos);
}

TEST_CASE("skins import joints, inverse bind matrices and normalized influences") {
    const CookedScene cooked = cookFixture("skinned_bar.gltf");
    const Package& p = cooked.package;
    REQUIRE(p.meshes.size() == 1);
    CHECK(p.meshes[0].skinned == 1);
    // 4 sides x 9 rings x 2 edges, none shared: each side has its own normal.
    CHECK(p.positions.size() == 72);
    REQUIRE(p.skinInfluences.size() == p.positions.size());

    REQUIRE(p.skins.size() == 1);
    const Skin& skin = p.skins[0];
    CHECK(skin.joints == std::vector<uint32_t>{0, 1});
    REQUIRE(skin.inverseBindMatrices.size() == 2);
    CHECK(skin.inverseBindMatrices[0] == identity<3, 4>());
    CHECK(skin.inverseBindMatrices[1] == makeTranslation({0.0F, -1.0F, 0.0F}));
    CHECK(p.nodes[2].skin == 0);
    CHECK(p.nodes[1].parent == 0);

    for (size_t v = 0; v < p.positions.size(); ++v) {
        const SkinInfluences& influences = p.skinInfluences[v];
        CHECK(weightSum(influences) == 65535);
        const float y = p.positions[v].y;
        // The tip joint takes over linearly between y = 0.75 and y = 1.25.
        const float tip = std::clamp((y - 0.75F) / 0.5F, 0.0F, 1.0F);
        uint32_t tipWeight = 0;
        for (size_t i = 0; i < 4; ++i) {
            if (influences.joints[i] == 1) {
                tipWeight += influences.weights[i];
            }
        }
        CHECK(static_cast<float>(tipWeight) == doctest::Approx(tip * 65535.0F).epsilon(1e-4));
    }

    REQUIRE(p.animations.size() == 1);
    CHECK(p.animations[0].channels.size() == 1);
    CHECK(p.animations[0].channels[0].node == 1);
}

// A part cooked into a scene under one of its nodes (CookOptions::attachments): the Calabi-Yau surface under the
// instancing scene's animated cube, as the Backrooms takes it under an empty.
TEST_CASE("a part attaches under a scene's node, and both animations loop in one clip") {
    const Package plain = cookFixture("instancing.gltf").package;
    const Package part = cookFixture("calabi_yau_surface.gltf").package;
    const auto parent = static_cast<uint32_t>(plain.nodes.size() - 1);
    const Attachment attachment{.node = plain.nodes[parent].name, .scene = kGenerated / "calabi_yau_surface.gltf"};
    const auto cooked = cookGltf(kGenerated / "instancing.gltf", {.attachments = {attachment}});
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? std::string() : cooked.error().message));
    const Package& p = cooked->package;

    // The scene's own vertices and nodes are as they were, the part's after them, under the node.
    REQUIRE(p.positions.size() == plain.positions.size() + part.positions.size());
    CHECK(p.positions.front() == plain.positions.front());
    CHECK(p.positions[plain.positions.size()] == part.positions.front());
    REQUIRE(p.skinInfluences.size() == p.positions.size());
    CHECK(weightSum(p.skinInfluences.back()) == 65535);
    REQUIRE(p.nodes.size() == plain.nodes.size() + part.nodes.size());
    for (size_t i = 0; i < part.nodes.size(); ++i) {
        const Node& node = p.nodes[plain.nodes.size() + i];
        CHECK(node.name == part.nodes[i].name);
        CHECK(node.parent == (part.nodes[i].parent == kNone ? parent : part.nodes[i].parent + plain.nodes.size()));
    }
    REQUIRE(p.skins.size() == 1);
    CHECK(p.skins[0].name == kCalabiYauSkin);
    CHECK(p.nodes[p.skins[0].joints[0]].name == "left turn");
    const Mesh& mesh = p.meshes.back();
    CHECK(p.materials[mesh.primitives[0].material].name == "brushed metal");

    // One clip: the scene's keys repeated to about the part's 80 seconds, the part's stretched to end with them.
    REQUIRE(p.animations.size() == 1);
    const float duration = animationDuration(plain.animations[0]);
    const float whole = animationDuration(p.animations[0]);
    const float passes = std::round(80.0F / duration);
    CHECK(whole == doctest::Approx(passes * duration));
    CHECK(p.animations[0].channels.back().times.back() == doctest::Approx(whole));
    for (const float time : {0.3F * duration, 0.8F * duration}) {
        std::vector<NodePose> first = restPose(plain);
        std::vector<NodePose> later = restPose(p);
        sampleAnimation(plain.animations[0], time, first);
        sampleAnimation(p.animations[0], time + (3.0F * duration), later);
        for (size_t i = 0; i < first.size(); ++i) {
            CHECK(near(first[i].translation, later[i].translation, 1e-3F));
            CHECK(near(first[i].scale, later[i].scale, 1e-3F));
        }
    }

    const auto missing = cookGltf(kGenerated / "instancing.gltf",
                                  {.attachments = {{.node = "no such node", .scene = attachment.scene}}});
    REQUIRE_FALSE(missing.has_value());
    CHECK(missing.error().message.find("no such node") != std::string::npos);
}

TEST_CASE("an attached part's textures come with it, and its materials keep pointing at them") {
    Package scene;
    scene.textures = {{.name = "scene 0"}, {.name = "scene 1"}};
    scene.materials.resize(1);
    scene.materials[0].normalTexture = 1;
    scene.nodes.resize(1);

    // One material uses every slot, each with a texture of its own; the other uses none.
    Package part;
    part.materials.resize(2);
    for (size_t i = 0; i < kMaterialTextures.size(); ++i) {
        part.textures.push_back({.name = std::format("part {}", i)});
        part.materials[1].*kMaterialTextures[i] = static_cast<uint32_t>(i);
    }
    REQUIRE(attachPart(scene, part, 0).has_value());

    REQUIRE(scene.textures.size() == 2 + part.textures.size());
    REQUIRE(scene.materials.size() == 3);
    CHECK(scene.textures[scene.materials[0].normalTexture].name == "scene 1");
    for (size_t i = 0; i < kMaterialTextures.size(); ++i) {
        CHECK(scene.materials[1].*kMaterialTextures[i] == kNone);
        CHECK(scene.textures[scene.materials[2].*kMaterialTextures[i]].name == std::format("part {}", i));
    }
}

// A scene's clip whose keys start after 0: its second pass started on the first one's last key, which the package
// refuses, and the part's keys ran from 0 rather than beside the clip's.
TEST_CASE("a part's animation joins a clip that starts late") {
    const auto channel = [](std::vector<float> times) {
        const size_t keys = times.size();
        return AnimationChannel{.node = 0,
                                .path = AnimationPath::Translation,
                                .interpolation = Interpolation::Linear,
                                .times = std::move(times),
                                .values = std::vector<float>(keys * 3, 1.0F)};
    };
    Package scene;
    scene.nodes.resize(1);
    scene.animations = {{.name = "late", .channels = {channel({0.5F, 1.5F, 2.5F})}}};
    Package part;
    part.nodes.resize(1);
    part.animations = {{.name = "part", .channels = {channel({0.0F, 6.5F})}}};
    REQUIRE(attachPart(scene, part, 0).has_value());

    REQUIRE(scene.animations[0].channels.size() == 2);
    const std::vector<float>& own = scene.animations[0].channels[0].times;
    REQUIRE(own.size() == 9); // 6.5 seconds take three passes of 2
    CHECK(std::ranges::adjacent_find(own, std::greater_equal{}) == own.end());
    CHECK(own.back() == doctest::Approx(6.5F));
    const std::vector<float>& joined = scene.animations[0].channels[1].times;
    CHECK(joined.front() == doctest::Approx(0.5F));
    CHECK(joined.back() == doctest::Approx(6.5F));
}

TEST_CASE("an attached part wears the scene's material when given one") {
    Package scene;
    scene.textures = {{.name = "scene 0"}};
    scene.materials.resize(2);
    scene.materials[1].normalTexture = 0;
    scene.materials[1].alphaMode = AlphaMode::Mask;
    scene.nodes.resize(1);

    // The part glows by its own texture and is opaque; the scene's material does neither.
    Package part;
    part.textures = {{.name = "part 0"}};
    part.materials.resize(1);
    part.materials[0].normalTexture = 0;
    part.materials[0].emissionTexture = 0;
    part.emissionAverages = {float3{1.0F}};
    part.meshes.resize(1);
    part.meshes[0].primitives.resize(2);
    part.meshes[0].primitives[0].material = 0;
    part.meshes[0].primitives[0].firstEmissionAverage = 0;
    part.meshes[0].primitives[0].opaque = 1;
    REQUIRE(attachPart(scene, part, 0, 1).has_value());

    CHECK(scene.materials.size() == 2);
    CHECK(scene.textures.size() == 1);
    REQUIRE(scene.meshes.size() == 1);
    for (const auto& primitive : scene.meshes[0].primitives) {
        CHECK(primitive.material == 1);
        CHECK(primitive.opaque == 0);
        CHECK(primitive.firstEmissionAverage == kNone);
    }
    CHECK(scene.emissionAverages.empty());

    // The averages of a texture over the part's UVs aren't computed here.
    scene.materials[1].emissionTexture = 0;
    CHECK_FALSE(attachPart(scene, part, 0, 1).has_value());
    CHECK(scene.meshes.size() == 1);
}

TEST_CASE("strips, missing indices and malformed extras import, with warnings") {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "vcpt_cooker_tests";
    std::filesystem::create_directories(directory);
    const std::filesystem::path path = directory / "strip.gltf";
    {
        // Four vertices as a triangle strip without indices: triangles (0, 1, 2) and (1, 3, 2), both facing +z.
        std::ofstream file(path, std::ios::trunc);
        file << R"({
  "asset": {"version": "2.0"},
  "extensionsUsed": ["KHR_lights_punctual"],
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [{"name": "strip", "mesh": 0, "extras": {"lightGroup": 5}}],
  "meshes": [{"primitives": [
    {"attributes": {"POSITION": 0}, "mode": 5, "material": 0},
    {"attributes": {"POSITION": 0}, "mode": 1}]}],
  "materials": [{"name": "bad extras",
                 "extras": {"f82Tint": [1, 2], "emissionHdr": 1, "emissionInnerAngle": 40, "emissionOuterAngle": 30,
                            "mirrorMaxRoughness": 2}}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                 "min": [0, 0, 0], "max": [1, 1, 0]}],
  "bufferViews": [{"buffer": 0, "byteLength": 48}],
  "buffers": [{"byteLength": 48,
               "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAAAACAPwAAgD8AAAAA"}]
})";
    }
    auto cooked = cookGltf(path);
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? std::string() : cooked.error().message));
    const Package& p = cooked->package;
    CHECK(p.indices.size() == 6);
    CHECK(p.positions.size() == 4);
    for (size_t first = 0; first < p.indices.size(); first += 3) {
        const float3 n = cross(p.positions[p.indices[first + 1]] - p.positions[p.indices[first]],
                               p.positions[p.indices[first + 2]] - p.positions[p.indices[first]]);
        CHECK(n.z > 0.0F);
    }
    CHECK(near(unpackNormal(p.attributes[0].normal), {0.0F, 0.0F, 1.0F}));
    CHECK(p.meshes[0].primitives.size() == 1); // the line primitive was skipped
    CHECK(cooked->stats.skippedPrimitives == 1);
    CHECK(p.materials[0].f82Tint == float3{1.0F, 1.0F, 1.0F}); // malformed, so the default
    CHECK(p.materials[0].emissionHdr == 1);                    // 0/1 counts as a boolean
    CHECK(p.materials[0].emissionOuterAngle == 0.0F);          // inner past outer: no profile
    CHECK(p.materials[0].mirrorMaxRoughness == 0.0F);          // past 1: none
    CHECK(p.nodes[0].lightGroup.empty());

    const auto mentions = [&](std::string_view text) {
        return std::ranges::any_of(cooked->warnings,
                                   [&](const std::string& warning) { return warning.find(text) != std::string::npos; });
    };
    CHECK(mentions("extras.f82Tint"));
    CHECK(mentions("extras.lightGroup"));
    CHECK(mentions("extras.emissionInnerAngle and emissionOuterAngle"));
    CHECK(mentions("extras.mirrorMaxRoughness"));
    CHECK(mentions("KHR_lights_punctual"));
    CHECK(mentions("points and lines"));
    std::filesystem::remove_all(directory);
}

// KHR_materials_dispersion is 20 / Abbe number; the export writes it from Blender's Principled BSDF (Abbe 33: lead
// crystal). Only solid glass keeps it. Its volume's attenuation becomes an absorption coefficient, -ln(color) /
// distance per channel (M10 step 7).
TEST_CASE("solid glass keeps its dispersion and absorption, other materials drop dispersion with a warning") {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "vcpt_cooker_dispersion";
    std::filesystem::create_directories(directory);
    const std::filesystem::path path = directory / "dispersion.gltf";
    {
        std::ofstream file(path, std::ios::trunc);
        file << R"({
  "asset": {"version": "2.0"},
  "extensionsUsed": ["KHR_materials_transmission", "KHR_materials_volume", "KHR_materials_ior",
                     "KHR_materials_dispersion"],
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [{"name": "triangles", "mesh": 0}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0},
                             {"attributes": {"POSITION": 0}, "material": 1}]}],
  "materials": [{"name": "crystal",
                 "extensions": {"KHR_materials_transmission": {"transmissionFactor": 1},
                                "KHR_materials_volume": {"thicknessFactor": 1, "attenuationDistance": 2,
                                                         "attenuationColor": [0.5, 0.25, 1]},
                                "KHR_materials_ior": {"ior": 1.65},
                                "KHR_materials_dispersion": {"dispersion": 0.6060606}}},
                {"name": "opaque", "extensions": {"KHR_materials_dispersion": {"dispersion": 0.5}}}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0, 0, 0], "max": [1, 1, 0]}],
  "bufferViews": [{"buffer": 0, "byteLength": 36}],
  "buffers": [{"byteLength": 36,
               "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}]
})";
    }
    auto cooked = cookGltf(path);
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? std::string() : cooked.error().message));
    const Package& p = cooked->package;
    REQUIRE(p.materials.size() == 2);
    CHECK((p.materials[0].flags & VCPT_MATERIAL_GLASS) != 0U);
    CHECK(p.materials[0].ior == doctest::Approx(1.65F));
    CHECK(p.materials[0].dispersion == doctest::Approx(20.0F / 33.0F));
    CHECK(p.materials[1].dispersion == 0.0F);
    CHECK(p.materials[0].absorption.x == doctest::Approx(std::log(2.0F) / 2.0F));
    CHECK(p.materials[0].absorption.y == doctest::Approx(std::log(4.0F) / 2.0F));
    CHECK(p.materials[0].absorption.z == 0.0F);
    CHECK(p.materials[1].absorption.x == 0.0F);
    CHECK(std::ranges::any_of(cooked->warnings, [](const std::string& warning) {
        return warning.find("dispersion without solid glass") != std::string::npos;
    }));
    CHECK(std::ranges::none_of(cooked->warnings, [](const std::string& warning) {
        return warning.find("KHR_materials_dispersion") != std::string::npos;
    }));
    std::filesystem::remove_all(directory);
}

// Thin glass (M10 step 3): full transmission without a volume, glTF's thin-walled rule. A pane emits nothing (path rays
// pass it without a vertex), so emission on one is dropped with a warning; partial transmission stays opaque.
TEST_CASE("full transmission without a volume cooks as thin glass, emitting nothing") {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "vcpt_cooker_thin_glass";
    std::filesystem::create_directories(directory);
    const std::filesystem::path path = directory / "thin_glass.gltf";
    {
        std::ofstream file(path, std::ios::trunc);
        file << R"({
  "asset": {"version": "2.0"},
  "extensionsUsed": ["KHR_materials_transmission", "KHR_materials_ior"],
  "scene": 0,
  "scenes": [{"nodes": [0]}],
  "nodes": [{"name": "triangles", "mesh": 0}],
  "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0},
                             {"attributes": {"POSITION": 0}, "material": 1},
                             {"attributes": {"POSITION": 0}, "material": 2}]}],
  "materials": [{"name": "pane",
                 "extensions": {"KHR_materials_transmission": {"transmissionFactor": 1},
                                "KHR_materials_ior": {"ior": 1.52}}},
                {"name": "glowing pane", "emissiveFactor": [1, 1, 1],
                 "extensions": {"KHR_materials_transmission": {"transmissionFactor": 1}}},
                {"name": "half", "extensions": {"KHR_materials_transmission": {"transmissionFactor": 0.5}}}],
  "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                 "min": [0, 0, 0], "max": [1, 1, 0]}],
  "bufferViews": [{"buffer": 0, "byteLength": 36}],
  "buffers": [{"byteLength": 36,
               "uri": "data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}]
})";
    }
    auto cooked = cookGltf(path);
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? std::string() : cooked.error().message));
    const Package& p = cooked->package;
    REQUIRE(p.materials.size() == 3);
    CHECK((p.materials[0].flags & VCPT_MATERIAL_THIN_GLASS) != 0U);
    CHECK((p.materials[0].flags & VCPT_MATERIAL_GLASS) == 0U);
    CHECK(p.materials[0].ior == doctest::Approx(1.52F));
    CHECK((p.materials[1].flags & VCPT_MATERIAL_THIN_GLASS) != 0U);
    CHECK(p.materials[1].emissiveFactor == float3{0.0F, 0.0F, 0.0F});
    CHECK((p.materials[2].flags & (VCPT_MATERIAL_THIN_GLASS | VCPT_MATERIAL_GLASS)) == 0U);
    const auto warned = [&](std::string_view text) {
        return std::ranges::any_of(cooked->warnings,
                                   [&](const std::string& warning) { return warning.find(text) != std::string::npos; });
    };
    CHECK(warned("thin glass emits nothing"));
    CHECK(warned("it's shaded opaque"));
    std::filesystem::remove_all(directory);
}

// The cooker's per-triangle emission averages on the textured emitter scene, against the image as
// tools/scenes/make_test_scenes.py draws it: 64 x 32 texels, black but for a white block (texels x 12 to 27, y 4 to 19)
// and a red one of (255, 85, 85) (x 44 to 51, y 16 to 27), on a screen of 8 x 4 cells of 8 x 8 texels.
TEST_CASE("textured emitter triangles carry their image's average over their footprint") {
    const CookedScene cooked = cookFixture("textured_emitter.gltf");
    const Package& p = cooked.package;
    CHECK(cooked.warnings.empty());
    const Primitive* screen = nullptr;
    for (const Mesh& mesh : p.meshes) {
        for (const Primitive& primitive : mesh.primitives) {
            if (p.materials[primitive.material].emissionTexture != kNone) {
                screen = &primitive;
            } else {
                CHECK(primitive.firstEmissionAverage == kNone);
            }
        }
    }
    REQUIRE(screen != nullptr);
    REQUIRE(screen->indexCount / 3 == 64);
    REQUIRE(p.emissionAverages.size() == 64);
    REQUIRE(screen->firstEmissionAverage == 0);

    // The image as stored, sRGB-encoded, and decoded to linear (IEC 61966-2-1).
    const auto encoded = [](int x, int y) {
        if (x >= 12 && x < 28 && y >= 4 && y < 20) {
            return float3{1.0F, 1.0F, 1.0F};
        }
        if (x >= 44 && x < 52 && y >= 16 && y < 28) {
            return float3{1.0F, 85.0F / 255.0F, 85.0F / 255.0F};
        }
        return float3{0.0F, 0.0F, 0.0F};
    };
    const auto texel = [&](int x, int y) {
        const auto decode = [](float v) {
            return v <= 0.04045F ? v / 12.92F : std::pow((v + 0.055F) / 1.055F, 2.4F);
        };
        const float3 value = encoded(x, y);
        return float3{decode(value.x), decode(value.y), decode(value.z)};
    };
    int black = 0;
    int partlyLit = 0;
    for (uint32_t t = 0; t < 64; ++t) {
        std::array<float2, 3> uvs{};
        for (uint32_t k = 0; k < 3; ++k) {
            uvs[k] = p.attributes[screen->firstVertex + p.indices[screen->firstIndex + (t * 3) + k]].uv;
        }
        // The image at the centroids of a 512 x 512 barycentric grid's sub-triangles: within 1/512 of the coverage of
        // the blocks' straight edges.
        constexpr int kGrid = 512;
        float3 expected{};
        int count = 0;
        for (int i = 0; i < kGrid; ++i) {
            for (int j = 0; i + j < kGrid; ++j) {
                for (const float offset : {1.0F / 3.0F, 2.0F / 3.0F}) {
                    if (offset > 0.5F && i + j + 1 >= kGrid) {
                        continue;
                    }
                    const float b1 = (static_cast<float>(i) + offset) / kGrid;
                    const float b2 = (static_cast<float>(j) + offset) / kGrid;
                    const float2 uv = uvs[0] + ((uvs[1] - uvs[0]) * b1) + ((uvs[2] - uvs[0]) * b2);
                    expected +=
                        texel(static_cast<int>(std::floor(uv.x * 64.0F)), static_cast<int>(std::floor(uv.y * 32.0F)));
                    ++count;
                }
            }
        }
        expected /= static_cast<float>(count);
        const float3& average = p.emissionAverages[t];
        CAPTURE(t);
        CHECK(near(average, expected, 4e-3F));
        // Wholly black footprints are exactly black, so their power is exactly 0.
        CHECK((average == float3{}) == (expected == float3{}));
        black += average == float3{} ? 1 : 0;
        partlyLit += average.x > 0.01F && average.x < 0.99F ? 1 : 0;
    }
    // Most of the screen is black; the blocks cover some triangles only in part.
    CHECK(black > 32);
    CHECK(partlyLit > 4);

    // BC7 keeps the image exactly, so the engine's texture and Mitsuba's PNG emit the same light.
    auto image = readCookedTexture(p.textures[p.materials[screen->material].emissionTexture].ktx2);
    REQUIRE_MESSAGE(image.has_value(), (image ? std::string() : image.error().message));
    const CookedLevel& level = image->levels[0];
    REQUIRE(level.width == 64);
    REQUIRE(level.height == 32);
    float worst = 0.0F;
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 64; ++x) {
            const float4& stored = level.texels[(static_cast<size_t>(y) * 64) + static_cast<size_t>(x)];
            const float3 source = encoded(x, y);
            for (size_t c = 0; c < 3; ++c) {
                worst = std::max(worst, std::abs(stored[c] - source[c]));
            }
        }
    }
    CHECK(worst <= 1e-6F);
}

TEST_CASE("a material only partly near-mirror metal is marked partly a mirror") {
    // Decision 0235: a fabric's gold thread, replaced texel by texel, showed the replaced and unreplaced methods side
    // by side in texel-sized patches. A fully metallic texel stored as 254 (as JPEG leaves it) still counts as metal.
    const CookedScene cooked = cookFixture("mirror_shares.gltf");
    const Package& p = cooked.package;
    CHECK(cooked.warnings.empty());
    const auto partly = [&p](std::string_view name) {
        const auto material = std::ranges::find(p.materials, name, &Material::name);
        REQUIRE(material != p.materials.end());
        return (material->flags & VCPT_MATERIAL_PARTLY_MIRROR) != 0U;
    };
    CHECK(partly("thread"));           // a quarter of its texels
    CHECK_FALSE(partly("whole"));      // every texel, at 254
    CHECK_FALSE(partly("rough"));      // none
    CHECK_FALSE(partly("own cutoff")); // its own cutoff decides (decision 0157)
}

TEST_CASE("cooking is deterministic, and the build's cooked scenes match") {
    for (const std::string_view name :
         {"cornell_box", "alpha_quad", "textured_quad", "instancing", "skinned_bar", "textured_emitter"}) {
        CAPTURE(name);
        const CookedScene first = cookFixture(std::string(name) + ".gltf");
        const CookedScene second = cookFixture(std::string(name) + ".gltf");
        CHECK(serialize(first.package) == serialize(second.package));

        auto built = readPackageFile(std::filesystem::path(VCPT_COOKED_DIR) / (std::string(name) + ".vcscene"));
        REQUIRE_MESSAGE(built.has_value(), (built ? std::string() : built.error().message));
        CHECK(serialize(*built) == serialize(first.package));
    }
}

TEST_CASE("cooking a missing file names it") {
    auto cooked = cookGltf(kGenerated / "no_such_scene.gltf");
    REQUIRE_FALSE(cooked.has_value());
    CHECK(cooked.error().message.find("no_such_scene.gltf") != std::string::npos);
}
