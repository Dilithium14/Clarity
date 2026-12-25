#include "cooker/Cooker.h"
#include "cooker/TextureCooking.h"
#include "rhi/Formats.h"
#include "scene/Animation.h"
#include "scene/Ktx2.h"
#include "scene/SceneGraph.h"

#include <doctest/doctest.h>
#include <ktx.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <numbers>
#include <string>
#include <vector>

using namespace vcpt;
using namespace vcpt::scene;

namespace {

uint32_t readField32(const std::vector<std::byte>& bytes, size_t offset) {
    uint32_t value = 0;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

Package cookedFixture(const char* name) {
    auto cooked = tools::cookGltf(std::filesystem::path(VCPT_ASSET_DIR) / "generated" / name);
    REQUIRE_MESSAGE(cooked.has_value(), (cooked ? std::string() : cooked.error().message));
    return std::move(cooked->package);
}

bool near(const float3& a, const float3& b) {
    return std::abs(a.x - b.x) < 1e-5F && std::abs(a.y - b.y) < 1e-5F && std::abs(a.z - b.z) < 1e-5F;
}

} // namespace

TEST_CASE("world transforms compose each node's TRS under its parents") {
    Package package;
    package.nodes = {
        Node{.name = "root", .translation = {0.0F, 2.0F, 0.0F}, .scale = {2.0F, 2.0F, 2.0F}},
        // Under the root: a quarter turn about y, then 1 along x in the root's (scaled) space.
        Node{.name = "child",
             .parent = 0,
             .translation = {1.0F, 0.0F, 0.0F},
             .rotation = quaternionFromAxisAngle({0.0F, 1.0F, 0.0F}, 1.5707963F)},
        // Declared before its parent would be visited, to check the order doesn't matter.
        Node{.name = "grandchild", .parent = 1, .translation = {0.0F, 0.0F, 1.0F}},
    };
    package.rootNodes = {0};
    const std::vector<float3x4> world = computeWorldTransforms(package);
    REQUIRE(world.size() == 3);
    CHECK(near(transformPoint(world[0], {0.0F, 0.0F, 0.0F}), {0.0F, 2.0F, 0.0F}));
    CHECK(near(transformPoint(world[1], {0.0F, 0.0F, 0.0F}), {2.0F, 2.0F, 0.0F}));
    // The grandchild's +z offset is turned to +x by the child, then scaled by 2.
    CHECK(near(transformPoint(world[2], {0.0F, 0.0F, 0.0F}), {4.0F, 2.0F, 0.0F}));
}

TEST_CASE("the placed meshes are the default scene's mesh nodes, with world transforms") {
    const Package package = cookedFixture("instancing.gltf");
    const std::vector<MeshInstance> instances = collectMeshInstances(package);
    // Both cubes share mesh 0 under the root node; the root itself has no mesh.
    REQUIRE(instances.size() == 2);
    CHECK(instances[0].node == 0);
    CHECK(instances[1].node == 1);
    CHECK(instances[0].mesh == 0);
    CHECK(instances[1].mesh == 0);
    CHECK(near(transformPoint(instances[0].objectToWorld, {0.0F, 0.0F, 0.0F}), {-1.0F, 0.0F, 0.0F}));
    CHECK(near(transformPoint(instances[1].objectToWorld, {0.0F, 0.0F, 0.0F}), {1.0F, 0.0F, 0.0F}));

    // A mesh node outside the default scene isn't placed.
    Package detached = package;
    detached.rootNodes.clear();
    CHECK(collectMeshInstances(detached).empty());
}

TEST_CASE("the engine's KTX2 reader returns every cooked level, sized by the format") {
    tools::DecodedImage image{.width = 16, .height = 8, .rgba8 = std::vector<uint8_t>(size_t{16} * 8 * 4, 200)};
    const auto ktx2 = tools::cookTexture(image, {.usage = TextureUsage::Normal});
    REQUIRE(ktx2.has_value());
    const auto read = readKtx2(*ktx2);
    REQUIRE_MESSAGE(read.has_value(), (read ? std::string() : read.error().message));
    CHECK(read->format == VK_FORMAT_BC5_UNORM_BLOCK);
    CHECK(read->width == 16);
    CHECK(read->height == 8);
    // 16x8, 8x4, 4x2, 2x1, 1x1.
    REQUIRE(read->levels.size() == 5);
    for (uint32_t level = 0; level < 5; ++level) {
        CAPTURE(level);
        CHECK(read->levels[level].offset % 16 == 0);
        CHECK(read->levels[level].size ==
              rhi::mipLevelBytes(VK_FORMAT_BC5_UNORM_BLOCK, {.width = 16, .height = 8}, level));
        CHECK(read->levels[level].offset + read->levels[level].size <= read->data.size());
    }

    const std::vector<std::byte> garbage(64, std::byte{0x42});
    CHECK_FALSE(readKtx2(garbage).has_value());
}

TEST_CASE("the engine's KTX2 reader inflates every level to libktx's blocks") {
    // Decision 0194: the levels inflate straight from the file. A normal map of varied texels (so its BC5 blocks differ
    // and Zstd has work), with a whole mip chain, against libktx's own inflation of the same file.
    tools::DecodedImage image{.width = 64, .height = 32, .rgba8 = std::vector<uint8_t>(size_t{64} * 32 * 4)};
    for (size_t i = 0; i < image.rgba8.size(); ++i) {
        image.rgba8[i] = static_cast<uint8_t>((i * 2654435761U) >> 24U);
    }
    const auto ktx2 = tools::cookTexture(image, {.usage = TextureUsage::Normal});
    REQUIRE_MESSAGE(ktx2.has_value(), (ktx2 ? std::string() : ktx2.error().message));
    REQUIRE(readField32(*ktx2, 44) == KTX_SS_ZSTD);
    const auto read = readKtx2(*ktx2);
    REQUIRE_MESSAGE(read.has_value(), (read ? std::string() : read.error().message));
    REQUIRE(read->levels.size() == 7); // 64x32 down to 1x1

    ktxTexture2* raw = nullptr;
    REQUIRE(ktxTexture2_CreateFromMemory(reinterpret_cast<const ktx_uint8_t*>(ktx2->data()), ktx2->size(),
                                         KTX_TEXTURE_CREATE_LOAD_IMAGE_DATA_BIT, &raw) == KTX_SUCCESS);
    for (uint32_t level = 0; level < read->levels.size(); ++level) {
        CAPTURE(level);
        ktx_size_t offset = 0;
        REQUIRE(ktxTexture_GetImageOffset(ktxTexture(raw), level, 0, 0, &offset) == KTX_SUCCESS);
        const ktx_size_t size = ktxTexture_GetImageSize(ktxTexture(raw), level);
        REQUIRE(read->levels[level].size == size);
        CHECK(std::memcmp(read->data.data() + read->levels[level].offset, raw->pData + offset, size) == 0);
    }
    ktxTexture2_Destroy(raw);
}

namespace {

// An uncompressed R8 KTX2 file written by libktx, all zeros: `levels` 0 is KTX2's "generate the mips".
std::vector<std::byte> r8Ktx2(uint32_t width, uint32_t height, uint32_t levels) {
    ktxTextureCreateInfo info{
        .vkFormat = VK_FORMAT_R8_UNORM,
        .baseWidth = width,
        .baseHeight = height,
        .baseDepth = 1,
        .numDimensions = 2,
        .numLevels = std::max(levels, 1U),
        .numLayers = 1,
        .numFaces = 1,
        .isArray = KTX_FALSE,
        .generateMipmaps = levels == 0 ? KTX_TRUE : KTX_FALSE,
    };
    ktxTexture2* texture = nullptr;
    REQUIRE(ktxTexture2_Create(&info, KTX_TEXTURE_CREATE_ALLOC_STORAGE, &texture) == KTX_SUCCESS);
    std::memset(texture->pData, 0, texture->dataSize);
    ktx_uint8_t* bytes = nullptr;
    ktx_size_t size = 0;
    const KTX_error_code written = ktxTexture_WriteToMemory(ktxTexture(texture), &bytes, &size);
    ktxTexture2_Destroy(texture);
    REQUIRE(written == KTX_SUCCESS);
    std::vector<std::byte> file(size);
    std::memcpy(file.data(), bytes, size);
    std::free(bytes); // NOLINT(cppcoreguidelines-no-malloc): libktx allocates the output with malloc
    return file;
}

} // namespace

// Its dimensions and levels go to vkCreateImage as they are, so a file with none, or more than the GPU takes, is an
// error at load time instead of a Vulkan call outside the spec.
TEST_CASE("the engine's KTX2 reader refuses dimensions and level counts vkCreateImage can't take") {
    const auto message = [](const std::vector<std::byte>& file) {
        const auto read = readKtx2(file);
        return read ? std::string("(read)") : read.error().message;
    };
    CHECK(readKtx2(r8Ktx2(64, 4, 7)).has_value());
    CHECK(message(r8Ktx2(kMaxKtx2Dimension + 1, 1, 1)).find("outside 1 to 16384") != std::string::npos);
    // A level count of 0 ("generate the mips"): libktx reads it as the one level the file holds.
    const auto generate = readKtx2(r8Ktx2(64, 4, 0));
    REQUIRE(generate.has_value());
    CHECK(generate->levels.size() == 1);
    // More levels than a 64 x 4 image's chain of 7: the header's levelCount (byte 40) rewritten to 9.
    std::vector<std::byte> tooMany = r8Ktx2(64, 4, 7);
    const uint32_t levels = 9;
    std::memcpy(tooMany.data() + 40, &levels, sizeof(levels));
    CHECK_FALSE(readKtx2(tooMany).has_value());
}

// tests/fuzz/Ktx2Fuzzer.cpp's first find: libktx trusts the level index, and a level's byteOffset rewritten past the
// file made its Zstd inflation read from 0xffffffffffffffff. The reader checks every range before libktx sees the file.
TEST_CASE("the engine's KTX2 reader refuses a level index that points outside the file") {
    tools::DecodedImage image{.width = 16, .height = 16, .rgba8 = std::vector<uint8_t>(size_t{16} * 16 * 4, 90)};
    const auto cooked = tools::cookTexture(image, {.usage = TextureUsage::BaseColor});
    REQUIRE(cooked.has_value());
    REQUIRE(readKtx2(*cooked).has_value());
    // The level index starts at byte 80, 24 bytes a level: byteOffset, byteLength, uncompressedByteLength.
    const auto rewritten = [&](size_t field, uint64_t value) {
        std::vector<std::byte> file = *cooked;
        std::memcpy(file.data() + 80 + 24 + field, &value, sizeof(value));
        const auto read = readKtx2(file);
        return read ? std::string("(read)") : read.error().message;
    };
    CHECK(rewritten(0, 0x480000000000015FULL).find("level 1 claims") != std::string::npos);
    CHECK(rewritten(8, 1ULL << 40).find("level 1 claims") != std::string::npos);
    CHECK(rewritten(16, 1ULL << 40).find("level 1 claims") != std::string::npos);
    // Its second: level 1's data moved before the metadata, inside the file: libktx sized its buffer negative.
    CHECK(rewritten(0, 100).find("level 1's data at 100") != std::string::npos);
}

// The fuzzer's third find: a data format descriptor block whose size field is 0 kept libktx walking the descriptor
// forever. And the header's layer count, which libktx loops over, is held to the one layer the reader takes.
TEST_CASE("the engine's KTX2 reader refuses a data format descriptor that doesn't walk, and layered textures") {
    tools::DecodedImage image{.width = 16, .height = 16, .rgba8 = std::vector<uint8_t>(size_t{16} * 16 * 4, 90)};
    const auto cooked = tools::cookTexture(image, {.usage = TextureUsage::BaseColor});
    REQUIRE(cooked.has_value());
    const auto patched = [&](size_t offset, uint32_t value) {
        std::vector<std::byte> file = *cooked;
        std::memcpy(file.data() + offset, &value, sizeof(value));
        const auto read = readKtx2(file);
        return read ? std::string("(read)") : read.error().message;
    };
    uint32_t dfdOffset = 0;
    std::memcpy(&dfdOffset, cooked->data() + 48, sizeof(dfdOffset));
    // The basic block's second word: version in the low 16 bits, the block's size in the high 16.
    uint32_t versionAndSize = 0;
    std::memcpy(&versionAndSize, cooked->data() + dfdOffset + 8, sizeof(versionAndSize));
    CHECK(patched(dfdOffset + 8, versionAndSize & 0xFFFFU).find("isn't whole") != std::string::npos);
    CHECK(patched(32, 4194304000U).find("only single 2D textures") != std::string::npos);
    CHECK(patched(36, 6).find("only single 2D textures") != std::string::npos);
}

TEST_CASE("animation channels interpolate per glTF: linear, step and cubic spline") {
    const Package package = cookedFixture("instancing.gltf");
    REQUIRE(package.animations.size() == 1);
    const Animation& move = package.animations[0];
    CHECK(animationDuration(move) == doctest::Approx(1.0F));
    const auto poseAt = [&](float time) {
        std::vector<NodePose> pose = restPose(package);
        sampleAnimation(move, time, pose);
        return pose[1]; // the moving cube
    };

    // Translation, linear: (1, 0, 0) at t = 0 to (1, 2, 0) at t = 1.
    CHECK(near(poseAt(0.5F).translation, {1.0F, 1.0F, 0.0F}));
    CHECK(near(poseAt(0.25F).translation, {1.0F, 0.5F, 0.0F}));
    // Outside the keys, the end values hold.
    CHECK(near(poseAt(-1.0F).translation, {1.0F, 0.0F, 0.0F}));
    CHECK(near(poseAt(3.0F).translation, {1.0F, 2.0F, 0.0F}));

    // Rotation, step: identity until t = 0.5, then a quarter turn about y.
    const auto rotates = [](const NodePose& pose, const float3& from, const float3& to) {
        return near(transformVector(composeTrs({}, pose.rotation, {1.0F, 1.0F, 1.0F}), from), to);
    };
    CHECK(rotates(poseAt(0.25F), {1.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}));
    CHECK(rotates(poseAt(0.75F), {1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, -1.0F}));

    // Scale, cubic spline with zero tangents: 1 + 3t^2 - 2t^3 per axis.
    for (const float t : {0.0F, 0.25F, 0.5F, 0.8F, 1.0F}) {
        CAPTURE(t);
        const float expected = 1.0F + (3.0F * t * t) - (2.0F * t * t * t);
        CHECK(near(poseAt(t).scale, {expected, expected, expected}));
    }

    // The still cube isn't animated.
    std::vector<NodePose> pose = restPose(package);
    sampleAnimation(move, 0.5F, pose);
    CHECK(near(pose[0].translation, {-1.0F, 0.0F, 0.0F}));
    // And the animated pose moves the cube in world space, under its root.
    const std::vector<float3x4> world = computeWorldTransforms(package, pose);
    CHECK(near(transformPoint(world[1], {0.0F, 0.0F, 0.0F}), {1.0F, 1.0F, 0.0F}));
}

TEST_CASE("a linear rotation slerps, and joint palettes bend the skinned bar") {
    const Package package = cookedFixture("skinned_bar.gltf");
    REQUIRE(package.animations.size() == 1);
    REQUIRE(package.skins.size() == 1);
    const Skin& skin = package.skins[0];

    // Halfway, the tip joint has turned 45 degrees about z.
    std::vector<NodePose> pose = restPose(package);
    sampleAnimation(package.animations[0], 0.5F, pose);
    const float half = std::sqrt(0.5F);
    CHECK(near(transformVector(composeTrs({}, pose[1].rotation, {1, 1, 1}), {1.0F, 0.0F, 0.0F}), {half, half, 0.0F}));

    // At rest the palette is the identity for both joints: the bind pose is the rest pose.
    const std::vector<float3x4> rest = jointPalette(skin, computeWorldTransforms(package, restPose(package)));
    REQUIRE(rest.size() == 2);
    for (const float3x4& joint : rest) {
        CHECK(near(transformPoint(joint, {0.3F, 1.7F, -0.2F}), {0.3F, 1.7F, -0.2F}));
    }

    // At t = 1 the tip has turned a quarter turn: a vertex at (x, 2, z), fully on the tip joint, lands at
    // (-1, 1 + x, z) (the generator's own description of the bend).
    std::vector<NodePose> bent = restPose(package);
    sampleAnimation(package.animations[0], 1.0F, bent);
    const std::vector<float3x4> palette = jointPalette(skin, computeWorldTransforms(package, bent));
    CHECK(near(transformPoint(palette[1], {0.1F, 2.0F, -0.1F}), {-1.0F, 1.1F, -0.1F}));
    // The root joint doesn't move.
    CHECK(near(transformPoint(palette[0], {0.1F, 0.5F, 0.1F}), {0.1F, 0.5F, 0.1F}));
}
