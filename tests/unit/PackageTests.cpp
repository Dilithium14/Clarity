#include "scene/Package.h"

#include <doctest/doctest.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <vector>

using namespace vcpt;
using namespace vcpt::scene;

namespace {

std::vector<std::byte> fakeKtx2() {
    const std::vector<unsigned char> identifier = {0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB,
                                                   0x0D, 0x0A, 0x1A, 0x0A, 0x01, 0x02, 0x03};
    std::vector<std::byte> bytes;
    bytes.reserve(identifier.size());
    for (const unsigned char value : identifier) {
        bytes.push_back(std::byte{value});
    }
    return bytes;
}

// A small package with at least one of everything.
Package samplePackage() {
    Package package;
    package.cookerVersion = 7;
    package.positions = {float3{0.0F, 0.0F, 0.0F}, float3{1.0F, 0.0F, 0.0F}, float3{0.0F, 1.0F, 0.0F},
                         float3{1.0F, 1.0F, 0.0F}};
    package.attributes.resize(4, VertexAttributes{.normal = 0x12345678U, .tangent = 0x9ABCDEF0U, .uv = {0.5F, 0.25F}});
    package.skinInfluences.resize(4, SkinInfluences{.joints = {0, 1, 0, 0}, .weights = {32768, 32767, 0, 0}});
    package.indices = {0, 1, 2, 2, 1, 3};
    package.meshes.push_back(Mesh{
        .name = "quad",
        .skinned = 1,
        .primitives = {Primitive{.material = 0,
                                 .firstVertex = 0,
                                 .vertexCount = 4,
                                 .firstIndex = 0,
                                 .indexCount = 6,
                                 .opaque = 0,
                                 .bounds = {.min = {0.0F, 0.0F, 0.0F}, .max = {1.0F, 1.0F, 0.0F}},
                                 .firstEmissionAverage = 1}},
    });
    package.emissionAverages = {float3{9.0F, 9.0F, 9.0F}, float3{0.25F, 0.5F, 0.0F}, float3{1.0F, 0.0F, 2.0F}};
    package.materials.push_back(Material{
        .name = "cutout",
        .baseColorFactor = {0.5F, 0.6F, 0.7F, 1.0F},
        .emissiveFactor = {1.0F, 0.5F, 0.0F},
        .emissiveStrength = 1000.0F,
        .ior = 1.45F,
        .f82Tint = {0.9F, 0.8F, 0.7F},
        .alphaMode = AlphaMode::Mask,
        .alphaCutoff = 0.3F,
        .doubleSided = 1,
        .emissionInnerAngle = 15.0F,
        .emissionOuterAngle = 35.0F,
        .flags = VCPT_MATERIAL_DISPLAY_ONLY,
        .baseColorTexture = 0,
        .emissionTexture = 1,
        .anisotropyStrength = 0.6F,
        .anisotropyRotation = 1.2F,
        .anisotropyTexture = 0,
        .coatWeight = 0.8F,
        .coatRoughness = 0.1F,
        .coatNormalScale = 0.5F,
        .coatTexture = 1,
        .coatRoughnessTexture = 0,
        .coatNormalTexture = 1,
    });
    package.textures.push_back(Texture{.name = "checker", .usage = TextureUsage::BaseColor, .ktx2 = fakeKtx2()});
    package.textures.push_back(Texture{.name = "sign", .usage = TextureUsage::Emission, .ktx2 = fakeKtx2()});
    package.nodes.push_back(Node{.name = "root", .mesh = 0, .skin = 0, .lightGroup = "lamp"});
    package.nodes.push_back(Node{.name = "joint",
                                 .parent = 0,
                                 .translation = {0.0F, 1.0F, 0.0F},
                                 .rotation = quaternionFromAxisAngle({0.0F, 0.0F, 1.0F}, 0.5F),
                                 .camera = 0});
    package.skins.push_back(Skin{.name = "skin",
                                 .joints = {0, 1},
                                 .inverseBindMatrices = {identity<3, 4>(), makeTranslation({0.0F, -1.0F, 0.0F})}});
    package.animations.push_back(Animation{
        .name = "bend",
        .channels = {AnimationChannel{.node = 1,
                                      .path = AnimationPath::Rotation,
                                      .interpolation = Interpolation::Linear,
                                      .times = {0.0F, 1.0F},
                                      .values = {0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.7071F, 0.7071F}}},
    });
    package.cameras.push_back(Camera{.name = "camera", .verticalFov = 0.7F, .near = 0.05F});
    package.rootNodes = {0};
    return package;
}

bool mentions(const std::vector<std::string>& problems, const std::string& text) {
    for (const std::string& problem : problems) {
        if (problem.find(text) != std::string::npos) {
            return true;
        }
    }
    return false;
}

} // namespace

TEST_CASE("a package survives serialization unchanged") {
    const Package original = samplePackage();
    CHECK(validate(original).empty());
    const std::vector<std::byte> bytes = serialize(original);
    const auto restored = deserialize(bytes);
    REQUIRE_MESSAGE(restored.has_value(), restored.error().message);

    // Serializing again gives the same bytes, so every field made the round trip.
    CHECK(serialize(*restored) == bytes);
    CHECK(restored->cookerVersion == 7);
    CHECK(restored->meshes[0].primitives[0].bounds.max == float3{1.0F, 1.0F, 0.0F});
    CHECK(restored->meshes[0].primitives[0].firstEmissionAverage == 1);
    CHECK(restored->emissionAverages[2] == float3{1.0F, 0.0F, 2.0F});
    CHECK(restored->materials[0].alphaMode == AlphaMode::Mask);
    CHECK(restored->materials[0].emissionOuterAngle == 35.0F);
    CHECK(restored->materials[0].flags == VCPT_MATERIAL_DISPLAY_ONLY);
    CHECK(restored->materials[0].anisotropyStrength == 0.6F);
    CHECK(restored->materials[0].anisotropyRotation == 1.2F);
    CHECK(restored->materials[0].anisotropyTexture == 0);
    CHECK(restored->materials[0].coatWeight == 0.8F);
    CHECK(restored->materials[0].coatRoughness == 0.1F);
    CHECK(restored->materials[0].coatNormalScale == 0.5F);
    CHECK(restored->materials[0].coatTexture == 1);
    CHECK(restored->materials[0].coatRoughnessTexture == 0);
    CHECK(restored->materials[0].coatNormalTexture == 1);
    CHECK(restored->nodes[0].lightGroup == "lamp");
    CHECK(restored->skins[0].inverseBindMatrices[1] == makeTranslation({0.0F, -1.0F, 0.0F}));
    CHECK(restored->animations[0].channels[0].values.size() == 8);
}

TEST_CASE("an empty package round-trips") {
    const auto restored = deserialize(serialize(Package{}));
    REQUIRE_MESSAGE(restored.has_value(), restored.error().message);
    CHECK(restored->nodes.empty());
}

TEST_CASE("the reader rejects files that aren't intact packages") {
    const std::vector<std::byte> bytes = serialize(samplePackage());

    SUBCASE("too short") {
        CHECK_FALSE(deserialize(std::span(bytes).first(8)).has_value());
    }
    SUBCASE("wrong magic") {
        std::vector<std::byte> copy = bytes;
        copy[0] = std::byte{'X'};
        CHECK(deserialize(copy).error().message.find("VCSC") != std::string::npos);
    }
    SUBCASE("another format version") {
        std::vector<std::byte> copy = bytes;
        copy[4] = std::byte{99};
        CHECK(deserialize(copy).error().message.find("cook the scene again") != std::string::npos);
    }
    SUBCASE("truncated") {
        const auto result = deserialize(std::span(bytes).first(bytes.size() - 1));
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error().message.find("truncated") != std::string::npos);
    }
    SUBCASE("a record count past what its section's bytes hold, its hash made to match") {
        // The Cameras section (kind 7) starts with its record count; the count is bounded by the bytes left, and the
        // records grow only as they're read, so a crafted count costs no more memory than the file.
        std::vector<std::byte> copy = bytes;
        constexpr size_t kTable = 16;
        constexpr size_t kEntry = 32;
        uint64_t offset = 0;
        uint64_t size = 0;
        std::memcpy(&offset, copy.data() + kTable + (7 * kEntry) + 8, sizeof(offset));
        std::memcpy(&size, copy.data() + kTable + (7 * kEntry) + 16, sizeof(size));
        const uint64_t count = size - sizeof(uint64_t);
        std::memcpy(copy.data() + offset, &count, sizeof(count));
        const uint64_t hash = sectionHash(std::span(copy).subspan(offset, size));
        std::memcpy(copy.data() + kTable + (7 * kEntry) + 24, &hash, sizeof(hash));
        const auto result = deserialize(copy);
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error().message.find("section Cameras") != std::string::npos);
        CHECK(result.error().message.find("runs past the end") != std::string::npos);
    }
    SUBCASE("a flipped byte in a section") {
        std::vector<std::byte> copy = bytes;
        copy.back() ^= std::byte{0x40};
        const auto result = deserialize(copy);
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error().message.find("section Scene") != std::string::npos);
        CHECK(result.error().message.find("hash") != std::string::npos);
    }
}

TEST_CASE("validation names every broken reference") {
    SUBCASE("a primitive's material and an index out of range") {
        Package package = samplePackage();
        package.meshes[0].primitives[0].material = 5;
        package.indices[4] = 9;
        const std::vector<std::string> problems = validate(package);
        CHECK(mentions(problems, "material 5 doesn't exist"));
        CHECK(mentions(problems, "an index reaches past its 4 vertices"));
    }
    SUBCASE("a node that is its own ancestor") {
        Package package = samplePackage();
        package.nodes[0].parent = 1;
        package.rootNodes.clear();
        CHECK(mentions(validate(package), "is its own ancestor"));
    }
    SUBCASE("animation values that don't match their keys") {
        Package package = samplePackage();
        package.animations[0].channels[0].values.pop_back();
        CHECK(mentions(validate(package), "7 values for 2 keys of 4 floats each"));
        package.animations[0].channels[0].values.push_back(1.0F);
        package.animations[0].channels[0].times = {1.0F, 1.0F};
        CHECK(mentions(validate(package), "aren't strictly increasing"));
    }
    SUBCASE("a skinned mesh without influences, and a texture that isn't KTX2") {
        Package package = samplePackage();
        package.skinInfluences.clear();
        package.textures[0].ktx2 = {std::byte{1}, std::byte{2}};
        const std::vector<std::string> problems = validate(package);
        CHECK(mentions(problems, "is skinned, but the package has no skin influences"));
        CHECK(mentions(problems, "isn't a KTX2 file"));
    }
    SUBCASE("emission averages missing, out of range, unasked for or negative") {
        Package package = samplePackage();
        package.meshes[0].primitives[0].firstEmissionAverage = kNone;
        CHECK(mentions(validate(package), "emission averages are missing, but its material has an emission texture"));
        package.meshes[0].primitives[0].firstEmissionAverage = 2;
        CHECK(mentions(validate(package), "emission averages 2+2 run past the 3 in the package"));
        package.meshes[0].primitives[0].firstEmissionAverage = 0;
        package.materials[0].emissionTexture = kNone;
        CHECK(mentions(validate(package), "emission averages are given, but its material has no emission texture"));
        package = samplePackage();
        package.emissionAverages[1].y = -0.5F;
        CHECK(mentions(validate(package), "emission average 1 is negative or not finite"));
    }
    SUBCASE("emission profile angles out of order or past 90 degrees") {
        Package package = samplePackage();
        package.materials[0].emissionInnerAngle = 40.0F;
        CHECK(mentions(validate(package), "emission profile angles 40 and 35 aren't 0 <= inner < outer <= 90"));
        package.materials[0].emissionInnerAngle = 15.0F;
        package.materials[0].emissionOuterAngle = 95.0F;
        CHECK(mentions(validate(package), "emission profile angles 15 and 95"));
    }
    SUBCASE("a mesh that mixes light-only materials with others") {
        Package package = samplePackage();
        CHECK_FALSE(lightOnlyMesh(package, package.meshes[0]));
        package.materials[0].flags = VCPT_MATERIAL_LIGHT_ONLY;
        CHECK(validate(package).empty());
        CHECK(lightOnlyMesh(package, package.meshes[0]));
        package.materials.push_back(Material{.name = "plain"});
        package.meshes[0].primitives.push_back(package.meshes[0].primitives[0]);
        package.meshes[0].primitives[1].material = 1;
        package.meshes[0].primitives[1].firstEmissionAverage = kNone;
        CHECK(mentions(validate(package), "mesh 0 ('quad') mixes light-only materials with others"));
        CHECK_FALSE(lightOnlyMesh(package, package.meshes[0]));
    }
    SUBCASE("key times, values and material factors that aren't finite") {
        Package package = samplePackage();
        package.animations[0].channels[0].times[0] = std::numeric_limits<float>::quiet_NaN();
        CHECK(mentions(validate(package), "animation 0 channel 0: a key time or value isn't finite"));
        package = samplePackage();
        package.animations[0].channels[0].values[3] = std::numeric_limits<float>::infinity();
        CHECK(mentions(validate(package), "a key time or value isn't finite"));
        package = samplePackage();
        package.materials[0].roughnessFactor = std::numeric_limits<float>::quiet_NaN();
        CHECK(mentions(validate(package), "material 0 ('cutout'): a factor isn't finite, its IOR isn't positive"));
        package = samplePackage();
        package.materials[0].ior = 0.0F;
        CHECK(mentions(validate(package), "its IOR isn't positive"));
        package = samplePackage();
        package.materials[0].dispersion = -0.5F;
        CHECK(mentions(validate(package), "its dispersion or absorption is negative"));
        package = samplePackage();
        package.materials[0].absorption.y = -1.0F;
        CHECK(mentions(validate(package), "its dispersion or absorption is negative"));
        package = samplePackage();
        package.materials[0].absorption.z = std::numeric_limits<float>::quiet_NaN();
        CHECK(mentions(validate(package), "a factor isn't finite"));
        package = samplePackage();
        package.materials[0].dispersion = std::numeric_limits<float>::infinity();
        CHECK(mentions(validate(package), "a factor isn't finite"));
    }
    SUBCASE("streams of different lengths") {
        Package package = samplePackage();
        package.attributes.pop_back();
        CHECK(mentions(validate(package), "3 vertex attributes for 4 positions"));
    }
}

TEST_CASE("a package file round-trips through the file system") {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "vcpt_tests_package.vcscene";
    REQUIRE(writePackageFile(path, samplePackage()).has_value());
    const auto restored = readPackageFile(path);
    REQUIRE_MESSAGE(restored.has_value(), restored.error().message);
    CHECK(restored->materials[0].name == "cutout");
    std::filesystem::remove(path);

    const auto missing = readPackageFile(path);
    REQUIRE_FALSE(missing.has_value());
    CHECK(missing.error().message.find("couldn't open") != std::string::npos);
}

TEST_CASE("FNV-1a matches its published test vectors") {
    // Source: the FNV reference test suite (draft-eastlake-fnv): "" and "a".
    CHECK(fnv1a64({}) == 0xCBF29CE484222325ULL);
    const std::byte a{'a'};
    CHECK(fnv1a64(std::span(&a, 1)) == 0xAF63DC4C8601EC8CULL);
}

TEST_CASE("the section hash is XXH3's 64-bit hash") {
    // XXH3_64bits of the empty input, seed 0, as xxHash 0.8.4 computes it: a change of hash breaks every package.
    CHECK(sectionHash({}) == 0x2D06800538D394C2ULL);
}
