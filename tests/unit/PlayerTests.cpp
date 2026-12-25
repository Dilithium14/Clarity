// The pogo player controller and its collision world (the design notes), in small worlds built from
// packages made here.

#include "player/CollisionWorld.h"
#include "player/PlayerController.h"
#include "shared/Scene.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <numbers>

using namespace vcpt;
using namespace vcpt::player;

namespace {

constexpr float kFrame = 1.0F / 60.0F;
// Yaw that faces +x: forward is (-sin yaw, 0, -cos yaw).
constexpr float kFacePlusX = -std::numbers::pi_v<float> / 2.0F;
constexpr float kFaceMinusX = std::numbers::pi_v<float> / 2.0F;

enum class Surface : uint8_t { OneSided, DoubleSided, Cutout, LightOnly };

// A package of quads, one mesh and one node per surface kind used, everything at the identity.
class SceneBuilder {
public:
    // A quad around `center` spanned by the half extents u and v; its front faces along u × v.
    void quad(const float3& center, const float3& u, const float3& v, Surface surface = Surface::OneSided) {
        Part& part = m_parts[static_cast<size_t>(surface)];
        const auto base = static_cast<uint32_t>(part.positions.size());
        part.positions.push_back(center - u - v);
        part.positions.push_back(center + u - v);
        part.positions.push_back(center + u + v);
        part.positions.push_back(center - u + v);
        for (const uint32_t index : {0U, 1U, 2U, 0U, 2U, 3U}) {
            part.indices.push_back(base + index);
        }
    }

    // A solid box, faces outward.
    void box(const float3& low, const float3& high, Surface surface = Surface::OneSided) {
        const float3 c = (low + high) * 0.5F;
        const float3 h = (high - low) * 0.5F;
        const float3 x{h.x, 0.0F, 0.0F};
        const float3 y{0.0F, h.y, 0.0F};
        const float3 z{0.0F, 0.0F, h.z};
        quad(c + x, y, z, surface);
        quad(c - x, z, y, surface);
        quad(c + y, z, x, surface);
        quad(c - y, x, z, surface);
        quad(c + z, x, y, surface);
        quad(c - z, y, x, surface);
    }

    scene::Package build() const {
        scene::Package package;
        for (size_t kind = 0; kind < m_parts.size(); ++kind) {
            scene::Material material{.name = "surface"};
            material.doubleSided = kind == static_cast<size_t>(Surface::DoubleSided) ? 1U : 0U;
            if (kind == static_cast<size_t>(Surface::Cutout)) {
                material.alphaMode = scene::AlphaMode::Mask;
            }
            if (kind == static_cast<size_t>(Surface::LightOnly)) {
                material.flags = VCPT_MATERIAL_LIGHT_ONLY;
            }
            package.materials.push_back(material);
        }
        for (size_t kind = 0; kind < m_parts.size(); ++kind) {
            const Part& part = m_parts[kind];
            if (part.indices.empty()) {
                continue;
            }
            const scene::Primitive primitive{.material = static_cast<uint32_t>(kind),
                                             .firstVertex = static_cast<uint32_t>(package.positions.size()),
                                             .vertexCount = static_cast<uint32_t>(part.positions.size()),
                                             .firstIndex = static_cast<uint32_t>(package.indices.size()),
                                             .indexCount = static_cast<uint32_t>(part.indices.size())};
            package.positions.insert(package.positions.end(), part.positions.begin(), part.positions.end());
            package.attributes.resize(package.positions.size());
            package.indices.insert(package.indices.end(), part.indices.begin(), part.indices.end());
            package.rootNodes.push_back(static_cast<uint32_t>(package.nodes.size()));
            package.nodes.push_back({.name = "part", .mesh = static_cast<uint32_t>(package.meshes.size())});
            package.meshes.push_back({.name = "part", .primitives = {primitive}});
        }
        return package;
    }

private:
    struct Part {
        std::vector<float3> positions;
        std::vector<uint32_t> indices;
    };
    std::array<Part, 4> m_parts;
};

// A 40 × 40 m floor, its top at y = 0, around the origin.
void addFloor(SceneBuilder& builder) {
    builder.box({-20.0F, -1.0F, -20.0F}, {20.0F, 0.0F, 20.0F});
}

std::unique_ptr<CollisionWorld> makeWorld(const scene::Package& package) {
    auto world = CollisionWorld::create();
    REQUIRE(world.has_value());
    (*world)->addPackage(package);
    return std::move(*world);
}

// Standing on the ground at `feet` (it falls the last few millimeters into its rest).
PlayerController standAt(const CollisionWorld& world, const float3& feet, float yaw) {
    PlayerController player(world, feet + float3{0.0F, PlayerShape::kStandingEye, 0.0F}, yaw, 0.0F);
    for (int frame = 0; frame < 120; ++frame) {
        player.update(kFrame, {});
    }
    return player;
}

PlayerInput forward(bool crouch = false) {
    return {.move = {0.0F, 1.0F}, .crouch = crouch};
}

int frames(float seconds) {
    return static_cast<int>(std::lround(seconds / kFrame));
}

void run(PlayerController& player, float seconds, const PlayerInput& input) {
    for (int frame = 0; frame < frames(seconds); ++frame) {
        player.update(kFrame, input);
    }
}

} // namespace

TEST_CASE("player: settles at its ride height on a floor, then holds the eye bit for bit") {
    SceneBuilder builder;
    addFloor(builder);
    const auto world = makeWorld(builder.build());
    PlayerController player(*world, {0.0F, PlayerShape::kStandingEye + 0.5F, 0.0F}, 0.0F, 0.0F);
    run(player, 3.0F, {});
    CHECK(player.onGround());
    CHECK(std::abs(player.feet().y) < 0.01F);
    CHECK(std::abs(player.eye().y - PlayerShape::kStandingEye) < 0.01F);
    const float3 eye = player.eye();
    for (int frame = 0; frame < 120; ++frame) {
        player.update(kFrame, {});
        REQUIRE(player.eye() == eye);
    }
}

TEST_CASE("player: walks up an 18 cm step without a snap, and onto a 30-degree ramp") {
    SceneBuilder builder;
    addFloor(builder);
    builder.box({2.0F, -1.0F, -20.0F}, {4.0F, 0.18F, 20.0F}); // the step
    // The ramp: from x = 4 at the step's height, up 30 degrees over 4 m, to a platform.
    const float rise = 4.0F * std::tan(std::numbers::pi_v<float> / 6.0F);
    const float3 rampStart{4.0F, 0.18F, 0.0F};
    const float3 rampEnd{8.0F, 0.18F + rise, 0.0F};
    builder.quad((rampStart + rampEnd) * 0.5F, {0.0F, 0.0F, 20.0F}, (rampEnd - rampStart) * 0.5F);
    builder.box({8.0F, -1.0F, -20.0F}, {20.0F, rampEnd.y, 20.0F});
    const auto world = makeWorld(builder.build());
    PlayerController player = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);

    float largestRise = 0.0F;
    float onStep = -1.0F;
    for (int frame = 0; frame < frames(6.0F); ++frame) {
        const float before = player.eye().y;
        player.update(kFrame, forward());
        largestRise = std::max(largestRise, player.eye().y - before);
        if (onStep < 0.0F && player.feet().x > 3.0F) {
            onStep = player.feet().y;
        }
    }
    CHECK(onStep == doctest::Approx(0.18F).epsilon(0.1));
    // A snap would lift the eye by the step's 18 cm in one frame; the spring spreads it out. Walking up the ramp
    // rises 2.5 m/s · sin 30° / 60 ≈ 2.1 cm a frame.
    CHECK(largestRise < 0.05F);
    CHECK(player.feet().x > 9.0F);
    CHECK(player.feet().y == doctest::Approx(rampEnd.y).epsilon(0.02));
    CHECK(player.onGround());
}

TEST_CASE("player: a 50 cm ledge stops it, and a jump gets it up") {
    SceneBuilder builder;
    addFloor(builder);
    builder.box({2.0F, -1.0F, -20.0F}, {20.0F, 0.5F, 20.0F});
    const auto world = makeWorld(builder.build());
    PlayerController player = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    run(player, 2.0F, forward());
    // The bottom sphere (its center 0.65 m up) rests against the ledge's top edge, 0.15 m below it.
    const float sphereLift = PlayerShape::kRideHeight + PlayerShape::kRadius - 0.5F;
    const float stop = 2.0F - std::sqrt((PlayerShape::kRadius * PlayerShape::kRadius) - (sphereLift * sphereLift));
    CHECK(player.feet().x < stop + 0.01F);
    CHECK(std::abs(player.feet().y) < 0.02F);

    PlayerInput jump = forward();
    jump.jump = true;
    player.update(kFrame, jump);
    run(player, 2.0F, forward());
    CHECK(player.feet().x > 3.0F);
    CHECK(player.feet().y == doctest::Approx(0.5F).epsilon(0.04));
}

TEST_CASE("player: a wall stops it, and walking into it at 45 degrees slides along at the wall's share") {
    SceneBuilder builder;
    addFloor(builder);
    builder.box({-20.0F, -1.0F, -21.0F}, {20.0F, 3.0F, -2.0F}); // its face at z = -2, toward +z
    const auto world = makeWorld(builder.build());

    PlayerController straight = standAt(*world, {0.0F, 0.0F, 0.0F}, 0.0F); // facing -z
    run(straight, 2.0F, forward());
    CHECK(straight.feet().z > -2.0F + PlayerShape::kRadius - 0.02F);
    CHECK(straight.feet().z < -2.0F + PlayerShape::kRadius + 0.05F);

    // Facing -z turned 45 degrees left: forward is (-0.71, 0, -0.71).
    PlayerController slanted = standAt(*world, {0.0F, 0.0F, 0.0F}, std::numbers::pi_v<float> / 4.0F);
    run(slanted, 2.0F, forward()); // reaches the wall and gets up to speed along it
    const float x = slanted.feet().x;
    run(slanted, 1.0F, forward());
    const float along = x - slanted.feet().x;
    CHECK(along == doctest::Approx(2.5F * std::numbers::sqrt2_v<float> / 2.0F).epsilon(0.1));
    CHECK(slanted.feet().z > -2.0F + PlayerShape::kRadius - 0.02F);
}

TEST_CASE("player: crouched it passes under a 1.5 m beam, and stays crouched under it") {
    SceneBuilder builder;
    addFloor(builder);
    builder.box({2.0F, 1.5F, -20.0F}, {4.0F, 2.5F, 20.0F});
    const auto world = makeWorld(builder.build());

    PlayerController standing = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    run(standing, 2.0F, forward());
    CHECK(standing.feet().x < 2.0F);

    PlayerController crouching = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    // Crouched, to the middle of the beam (1.2 m/s), then released there.
    for (int frame = 0; frame < 600 && crouching.feet().x < 3.0F; ++frame) {
        crouching.update(kFrame, forward(true));
    }
    REQUIRE(crouching.feet().x >= 3.0F);
    CHECK(crouching.crouched());
    CHECK(crouching.eye().y < 1.5F);
    run(crouching, 0.5F, {});
    CHECK(crouching.crouched());
    run(crouching, 3.0F, forward());
    CHECK(crouching.feet().x > 4.5F);
    CHECK_FALSE(crouching.crouched());
    run(crouching, 0.5F, {});
    CHECK(crouching.eye().y == doctest::Approx(PlayerShape::kStandingEye).epsilon(0.01));
}

TEST_CASE("player: a one-sided wall blocks from its front only, a double-sided one from both sides") {
    // A 4 m high wall across x = 2, its front toward -x (u × v = -x), tested from both sides.
    const auto blocked = [](Surface surface, bool fromFront) {
        SceneBuilder builder;
        addFloor(builder);
        builder.quad({2.0F, 2.0F, 0.0F}, {0.0F, 0.0F, 20.0F}, {0.0F, 2.0F, 0.0F}, surface);
        const auto world = makeWorld(builder.build());
        PlayerController player = fromFront ? standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX)
                                            : standAt(*world, {4.0F, 0.0F, 0.0F}, kFaceMinusX);
        run(player, 2.0F, forward());
        return fromFront ? player.feet().x < 2.0F : player.feet().x > 2.0F;
    };
    CHECK(blocked(Surface::OneSided, true));
    CHECK_FALSE(blocked(Surface::OneSided, false));
    CHECK(blocked(Surface::DoubleSided, true));
    CHECK(blocked(Surface::DoubleSided, false));
}

TEST_CASE("player: cutouts and light-only surfaces don't collide, and unloading a package removes its collision") {
    const auto falls = [](Surface surface) {
        SceneBuilder builder;
        builder.box({-20.0F, -1.0F, -20.0F}, {20.0F, 0.0F, 20.0F}, surface);
        const auto world = makeWorld(builder.build());
        PlayerController player = standAt(*world, {0.0F, 0.0F, 0.0F}, 0.0F);
        return player.feet().y < -1.0F;
    };
    CHECK_FALSE(falls(Surface::OneSided));
    CHECK(falls(Surface::Cutout));
    CHECK(falls(Surface::LightOnly));

    SceneBuilder builder;
    addFloor(builder);
    auto created = CollisionWorld::create();
    REQUIRE(created.has_value());
    CollisionWorld& world = **created;
    const CollisionSetId set = world.addPackage(builder.build());
    CHECK(world.stats().bodies == 1);
    PlayerController player = standAt(world, {0.0F, 0.0F, 0.0F}, 0.0F);
    CHECK(player.onGround());
    CHECK(world.removePackage(set));
    CHECK_FALSE(world.removePackage(set));
    CHECK(world.stats().bodies == 0);
    run(player, 1.0F, {});
    CHECK_FALSE(player.onGround());
    CHECK(player.feet().y < -1.0F);
}

TEST_CASE("player: instances of one mesh share its collision mesh, and rotated and scaled instances collide") {
    SceneBuilder builder;
    builder.box({-0.5F, -0.5F, -0.5F}, {0.5F, 0.5F, 0.5F});
    scene::Package package = builder.build();
    // Three instances of the unit cube: a floor slab scaled to 40 × 1 × 40, a second slab beside it, and a crate
    // turned 45 degrees about y and scaled 2 × 1 × 2, standing on the first slab.
    package.rootNodes.clear();
    package.nodes.clear();
    package.nodes.push_back(
        {.name = "slab", .translation = {0.0F, -0.5F, 0.0F}, .scale = {40.0F, 1.0F, 40.0F}, .mesh = 0});
    package.nodes.push_back(
        {.name = "slab2", .translation = {0.0F, -0.5F, 40.0F}, .scale = {40.0F, 1.0F, 40.0F}, .mesh = 0});
    package.nodes.push_back({.name = "crate",
                             .translation = {3.0F, 0.5F, 0.0F},
                             .rotation = quaternionFromAxisAngle({0.0F, 1.0F, 0.0F}, std::numbers::pi_v<float> / 4.0F),
                             .scale = {2.0F, 1.0F, 2.0F},
                             .mesh = 0});
    package.rootNodes = {0, 1, 2};
    const auto world = makeWorld(package);
    CHECK(world->stats().bodies == 3);
    CHECK(world->stats().meshes == 2); // the slabs share one; the crate's scale differs

    PlayerController player = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    CHECK(player.onGround());
    run(player, 2.0F, forward());
    // The crate's corner points at the player, √2 m from its center: x = 3 - 1.41.
    CHECK(player.feet().x < 3.0F - std::numbers::sqrt2_v<float> + 0.02F);
    CHECK(player.feet().x > 3.0F - std::numbers::sqrt2_v<float> - PlayerShape::kRadius - 0.05F);
}

TEST_CASE("player: the same walk ends at the same place at any frame rate") {
    SceneBuilder builder;
    addFloor(builder);
    const auto world = makeWorld(builder.build());
    PlayerController fine = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    PlayerController coarse = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    REQUIRE(fine.steps() == coarse.steps());
    PlayerInput sprint = forward();
    sprint.sprint = true;
    for (int frame = 0; frame < 15; ++frame) {
        coarse.update(1.0F / 15.0F, sprint);
    }
    while (fine.steps() < coarse.steps()) {
        fine.update(PlayerController::kStepSeconds, sprint);
    }
    REQUIRE(fine.steps() == coarse.steps());
    CHECK(fine.feet() == coarse.feet());
    CHECK(coarse.feet().x > 3.0F);
}

TEST_CASE("player: the head-bob moves the eye while walking and settles to nothing at rest") {
    SceneBuilder builder;
    addFloor(builder);
    const auto world = makeWorld(builder.build());
    PlayerController player = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    float low = 1e9F;
    float high = -1e9F;
    run(player, 1.0F, forward());
    for (int frame = 0; frame < frames(2.0F); ++frame) {
        player.update(kFrame, forward());
        low = std::min(low, player.eye().y - player.feet().y);
        high = std::max(high, player.eye().y - player.feet().y);
    }
    // Twice the walking half amplitude of 1.5 cm, within a few millimeters (the frames sample the cosine).
    CHECK(high - low == doctest::Approx(0.03F).epsilon(0.25));

    run(player, 2.0F, {});
    const float3 eye = player.eye();
    CHECK(eye.y == doctest::Approx(PlayerShape::kStandingEye).epsilon(0.01));
    player.update(kFrame, {});
    CHECK(player.eye() == eye);

    PlayerController still = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    still.settings().headBob = false;
    low = 1e9F;
    high = -1e9F;
    run(still, 1.0F, forward());
    for (int frame = 0; frame < frames(2.0F); ++frame) {
        still.update(kFrame, forward());
        low = std::min(low, still.eye().y - still.feet().y);
        high = std::max(high, still.eye().y - still.feet().y);
    }
    CHECK(high - low < 0.002F);
}

TEST_CASE("player: starts to walking speed in about 0.1 s and stops from it in about 0.2 s") {
    SceneBuilder builder;
    addFloor(builder);
    const auto world = makeWorld(builder.build());
    PlayerController player = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    const float walk = player.settings().walkSpeed;
    int starting = 0;
    while (player.velocity().x < 0.95F * walk && starting < 120) {
        player.update(PlayerController::kStepSeconds, forward());
        ++starting;
    }
    MESSAGE("95% of walking speed after ", starting, " steps of 1/120 s");
    CHECK(starting * PlayerController::kStepSeconds < 0.15F);

    run(player, 1.0F, forward());
    const float from = player.feet().x;
    int stopping = 0;
    while (player.velocity().x > 0.0F && stopping < 240) {
        player.update(PlayerController::kStepSeconds, {});
        ++stopping;
    }
    MESSAGE("stopped after ", stopping, " steps, ", player.feet().x - from, " m");
    CHECK(stopping * PlayerController::kStepSeconds < 0.3F);
    CHECK(player.feet().x - from < 0.3F);
}

TEST_CASE("player: crouched it fits through a 1 m tall passage, standing it doesn't") {
    SceneBuilder builder;
    addFloor(builder);
    builder.box({2.0F, 1.0F, -20.0F}, {5.0F, 3.0F, 20.0F}); // the passage's ceiling, 1 m up, 3 m long
    const auto world = makeWorld(builder.build());

    PlayerController standing = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    run(standing, 2.0F, forward());
    CHECK(standing.feet().x < 2.0F);

    PlayerController crouching = standAt(*world, {0.0F, 0.0F, 0.0F}, kFacePlusX);
    run(crouching, 6.0F, forward(true));
    CHECK(crouching.feet().x > 5.5F);
    CHECK(crouching.onGround());
    // Crouched, the capsule rides lower: its top under the ceiling, the feet still on the floor.
    CHECK(std::abs(crouching.feet().y) < 0.02F);
    CHECK(crouching.eye().y == doctest::Approx(PlayerShape::kCrouchedEye).epsilon(0.03));
}

TEST_CASE("player: Source's FOV is horizontal at 4:3") {
    constexpr float kDegrees = 180.0F / std::numbers::pi_v<float>;
    CHECK(verticalFovFromSource(75.0F) * kDegrees == doctest::Approx(59.9F).epsilon(0.002));
    CHECK(verticalFovFromSource(90.0F) * kDegrees == doctest::Approx(73.74F).epsilon(0.002));
    CHECK(verticalFovFromSource(85.0F) * kDegrees == doctest::Approx(69.0F).epsilon(0.003));
}
