#include "player/PlayerController.h"

#include "core/Assert.h"
#include "player/CollisionWorld.h"

#include <algorithm>
#include <array>
#include <box3d/box3d.h>
#include <box3d/collision.h>
#include <cfloat>
#include <cmath>
#include <numbers>

namespace vcpt::player {

namespace {

constexpr float kPi = std::numbers::pi_v<float>;

// The pogo: the ray starts at the bottom sphere's center, which sits the rest length above the feet at rest, and
// reaches a radius further, so the spring can stretch that far to follow the floor down before the player counts as
// airborne. Crouching shortens the rest length: the spring then lowers the capsule smoothly.
float restLength(bool crouched) {
    return (crouched ? PlayerShape::kCrouchedRideHeight : PlayerShape::kRideHeight) + PlayerShape::kRadius;
}
constexpr float kPogoHertz = 4.0F;
constexpr float kPogoDampingRatio = 0.7F;
// Ground steeper than this (50 degrees) doesn't hold the player up: the spring would climb walls.
constexpr float kMinGroundNormalY = 0.6428F;

constexpr float kGravity = 9.81F;
constexpr float kJumpSpeed = 3.5F; // about 0.6 m high
// The ground model of Box3D's GeometricMover sample, which is Quake's: acceleration toward the wanted speed in units of
// it per second, friction in 1/s above the stop speed and a fixed deceleration below it. Quake's own are 10 and 4 with
// a stop speed of 100 units (about 2.5 m/s); these are snappier: full walking speed in about 0.1 s, and a stop from it
// in about 0.2 s over 20 cm.
constexpr float kAccelerate = 18.0F;
constexpr float kAirControl = 0.1F; // the share of the ground's acceleration in the air
constexpr float kFriction = 8.0F;
constexpr float kStopSpeed = 1.5F;
constexpr float kMinSpeed = 0.01F;

constexpr uint32_t kMoveIterations = 5;
constexpr float kMoveTolerance = 0.01F;
constexpr uint32_t kPlaneCapacity = 8;

// Standing still: a step that moves the player less than this leaves it in place, so the camera is bit for bit still.
constexpr float kRestTolerance = 1e-4F;
constexpr float kMaxCatchUpSeconds = 0.25F;
constexpr float kEyeTimeConstant = 0.05F; // crouching eases the eye over about three of these
constexpr float kStandClearance = 0.01F;

// The head-bob (design note: The head-bob): the eye's vertical half amplitude in meters, and the step length: about
// 2.3 steps a second walking and 2.8 sprinting, a brisk walk's and a run's cadence.
constexpr float kBobWalk = 0.015F;
constexpr float kBobSprint = 0.025F;
constexpr float kBobCrouch = 0.008F;
constexpr float kBobLateral = 0.5F; // of the vertical amplitude, once per stride
constexpr float kStepWalk = 1.2F;
constexpr float kStepSprint = 1.8F;
constexpr float kStepCrouch = 0.6F;
constexpr float kBobTimeConstant = 0.1F;
constexpr float kBobCutoff = 1e-4F;

b3Vec3 toBox3d(const float3& v) {
    return b3Vec3{v.x, v.y, v.z};
}

float3 fromBox3d(const b3Vec3& v) {
    return float3{v.x, v.y, v.z};
}

b3Capsule capsule(bool crouched) {
    const float height = crouched ? PlayerShape::kCrouchedHeight : PlayerShape::kStandingHeight;
    return b3Capsule{.center1 = {0.0F, restLength(crouched), 0.0F},
                     .center2 = {0.0F, height - PlayerShape::kRadius, 0.0F},
                     .radius = PlayerShape::kRadius};
}

struct Planes {
    std::array<b3CollisionPlane, kPlaneCapacity> planes{};
    int count = 0;
};

bool collectPlanes(b3ShapeId /*shape*/, const b3PlaneResult* results, int count, void* context) {
    auto* planes = static_cast<Planes*>(context);
    for (int i = 0; i < count && planes->count < static_cast<int>(kPlaneCapacity); ++i) {
        planes->planes[static_cast<size_t>(planes->count++)] = {
            .plane = results[i].plane, .pushLimit = FLT_MAX, .push = 0.0F, .clipVelocity = true};
    }
    return true;
}

bool anyOverlap(b3ShapeId /*shape*/, void* context) {
    *static_cast<bool*>(context) = true;
    return false;
}

// Moves the capsule from `position` toward `target` without entering the world: up to five rounds of gathering the
// planes it touches, solving for the move closest to the remaining one that stays out of them, and sweeping the
// capsule along that. Returns the planes of the last round, for clipping the velocity. Source: Erin Catto, Box3D's
// samples/geometric_mover.cpp (MIT), GeometricMover::Update.
Planes moveCapsule(b3WorldId world, const b3Capsule& shape, float3& position, const float3& target) {
    const b3QueryFilter filter = b3DefaultQueryFilter();
    Planes planes;
    for (uint32_t iteration = 0; iteration < kMoveIterations; ++iteration) {
        planes.count = 0;
        b3World_CollideMover(world, toBox3d(position), &shape, filter, collectPlanes, &planes);
        const b3PlaneSolverResult solved =
            b3SolvePlanes(toBox3d(target - position), planes.planes.data(), planes.count);
        const float fraction =
            b3World_CastMover(world, toBox3d(position), &shape, solved.delta, filter, nullptr, nullptr);
        const float3 delta = fromBox3d(solved.delta) * fraction;
        position += delta;
        if (dot(delta, delta) < kMoveTolerance * kMoveTolerance) {
            break;
        }
    }
    return planes;
}

float easeFactor(float timeConstant) {
    return 1.0F - std::exp(-PlayerController::kStepSeconds / timeConstant);
}

} // namespace

float verticalFovFromSource(float sourceFovDegrees) {
    constexpr float kFourByThree = 4.0F / 3.0F;
    const float horizontal = std::clamp(sourceFovDegrees, 1.0F, 179.0F) * (kPi / 180.0F);
    return 2.0F * std::atan(std::tan(0.5F * horizontal) / kFourByThree);
}

PlayerController::PlayerController(const CollisionWorld& world, const float3& eye, float yaw, float pitch)
    : m_world(&world)
    , m_yaw(yaw)
    , m_pitch(pitch)
    , m_position(eye - float3{0.0F, PlayerShape::kStandingEye, 0.0F}) {
    m_currentEye = stepEye();
    m_previousEye = m_currentEye;
}

void PlayerController::update(float seconds, const PlayerInput& input) {
    constexpr float kMaxPitch = 89.0F * kPi / 180.0F;
    m_yaw -= input.look.x;
    m_pitch = std::clamp(m_pitch + input.look.y, -kMaxPitch, kMaxPitch);
    m_jumpPending = m_jumpPending || input.jump;

    m_accumulator += std::clamp(seconds, 0.0F, kMaxCatchUpSeconds);
    while (m_accumulator >= kStepSeconds) {
        m_accumulator -= kStepSeconds;
        step(input);
    }
}

bool PlayerController::standingFits() const {
    const b3Capsule standing = capsule(false);
    const std::array<b3Vec3, 2> points{standing.center1, standing.center2};
    const b3ShapeProxy proxy{.points = points.data(), .count = 2, .radius = standing.radius - kStandClearance};
    bool overlap = false;
    b3World_OverlapShape(m_world->world(), toBox3d(m_position), &proxy, b3DefaultQueryFilter(), anyOverlap, &overlap);
    return !overlap;
}

// One fixed step of the ground and air model, the pogo, and the move. Adapted from Box3D's
// GeometricMover sample (Erin Catto, samples/geometric_mover.cpp, MIT), whose ground model is Quake's (id Software,
// pmove.c, PM_Friction and PM_Accelerate). Changed here: friction only on the
// ground, a little air control, a landing's speed carried into the spring, a slope limit, crouching, and the rest rule.
void PlayerController::step(const PlayerInput& input) {
    const float dt = kStepSeconds;
    ++m_steps;
    const float3 forward{-std::sin(m_yaw), 0.0F, -std::cos(m_yaw)};
    const float3 right{std::cos(m_yaw), 0.0F, -std::sin(m_yaw)};

    if (input.crouch) {
        m_crouched = true;
    } else if (m_crouched && standingFits()) {
        m_crouched = false;
    }

    if (m_jumpPending && m_onGround) {
        m_velocity.y = kJumpSpeed;
        m_onGround = false;
    }
    m_jumpPending = false;

    // Friction, on the ground only.
    const float speed = std::hypot(m_velocity.x, m_velocity.z);
    if (m_onGround) {
        if (speed < kMinSpeed) {
            m_velocity.x = 0.0F;
            m_velocity.z = 0.0F;
        } else {
            const float control = std::max(speed, kStopSpeed);
            const float ratio = std::max(speed - (control * kFriction * dt), 0.0F) / speed;
            m_velocity.x *= ratio;
            m_velocity.z *= ratio;
        }
    }

    // Acceleration toward the wanted velocity, capped along its direction.
    const float maxSpeed = m_crouched     ? m_settings.crouchSpeed
                           : input.sprint ? m_settings.sprintSpeed
                                          : m_settings.walkSpeed;
    float2 wish = input.move;
    if (const float wishLength = length(wish); wishLength > 1.0F) {
        wish = wish / wishLength;
    }
    float3 wishVelocity = ((forward * wish.y) + (right * wish.x)) * maxSpeed;
    // Into a wall, only the share along it: Quake's model would otherwise slide faster than walking, since the
    // velocity's clipped part keeps being accelerated back.
    for (uint32_t wall = 0; wall < m_wallCount; ++wall) {
        const float3& normal = m_walls[wall];
        if (const float into = dot(wishVelocity, normal); into < 0.0F) {
            wishVelocity -= normal * into;
            wishVelocity.y = 0.0F;
        }
    }
    const float wishSpeed = length(wishVelocity);
    const bool wasOnGround = m_onGround;
    const float fallSpeed = m_velocity.y;
    if (m_onGround) {
        m_velocity.y = 0.0F;
    }
    if (wishSpeed > 0.0F) {
        const float3 direction = wishVelocity / wishSpeed;
        const float add = wishSpeed - dot(m_velocity, direction);
        if (add > 0.0F) {
            const float accelerate = kAccelerate * wishSpeed * dt * (m_onGround ? 1.0F : kAirControl);
            m_velocity += direction * std::min(accelerate, add);
        }
    }
    m_velocity.y -= kGravity * dt;

    // The pogo. Paused while moving up, so a jump isn't pulled back down.
    const float rest = restLength(m_crouched);
    const float reach = rest + PlayerShape::kRadius;
    const float3 rayOrigin = m_position + float3{0.0F, rest, 0.0F};
    const b3RayResult ray = b3World_CastRayClosest(m_world->world(), toBox3d(rayOrigin), b3Vec3{0.0F, -reach, 0.0F},
                                                   b3DefaultQueryFilter());
    if (!ray.hit || m_velocity.y > 0.0F || ray.normal.y < kMinGroundNormalY) {
        m_onGround = false;
        m_pogoVelocity = 0.0F;
    } else {
        m_onGround = true;
        // Landing: the fall's speed goes into the spring, which compresses and dips the eye like bending knees.
        if (!wasOnGround) {
            m_pogoVelocity = std::min(fallSpeed, 0.0F);
            m_velocity.y = 0.0F;
        }
        const float offset = (ray.fraction * reach) - rest;
        m_pogoVelocity = b3SpringDamper(kPogoHertz, kPogoDampingRatio, offset, m_pogoVelocity, dt);
    }

    const float3 start = m_position;
    const float3 target = m_position + (m_velocity * dt) + float3{0.0F, m_pogoVelocity * dt, 0.0F};
    const Planes planes = moveCapsule(m_world->world(), capsule(m_crouched), m_position, target);
    // Stop pushing into surfaces, so speed can't build up against a wall.
    m_velocity = fromBox3d(b3ClipVector(toBox3d(m_velocity), planes.planes.data(), planes.count));
    m_wallCount = 0;
    for (int plane = 0; plane < planes.count && m_wallCount < kMaxWalls; ++plane) {
        const float3 normal = fromBox3d(planes.planes[static_cast<size_t>(plane)].plane.normal);
        const float horizontal = std::hypot(normal.x, normal.z);
        if (normal.y < kMinGroundNormalY && horizontal > 1e-3F) {
            m_walls[m_wallCount++] = float3{normal.x / horizontal, 0.0F, normal.z / horizontal};
        }
    }

    // At rest, exactly at rest: the renderer's still frames need a camera that doesn't change by a bit.
    const float3 moved = m_position - start;
    if (m_onGround && wishSpeed == 0.0F && m_velocity.x == 0.0F && m_velocity.z == 0.0F &&
        dot(moved, moved) < kRestTolerance * kRestTolerance) {
        m_position = start;
    }
    VCPT_ASSERT(std::isfinite(m_position.x) && std::isfinite(m_position.y) && std::isfinite(m_position.z));

    const float targetEye = m_crouched ? PlayerShape::kCrouchedEye : PlayerShape::kStandingEye;
    m_eyeHeight += (targetEye - m_eyeHeight) * easeFactor(kEyeTimeConstant);
    if (std::abs(targetEye - m_eyeHeight) < 1e-5F) {
        m_eyeHeight = targetEye;
    }

    // The head-bob: the phase advances with the distance actually walked, the amplitude follows the ground speed.
    const float groundSpeed = m_onGround ? std::hypot(m_position.x - start.x, m_position.z - start.z) / dt : 0.0F;
    const float sprintShare = std::clamp((groundSpeed - m_settings.walkSpeed) /
                                             std::max(m_settings.sprintSpeed - m_settings.walkSpeed, 1e-3F),
                                         0.0F, 1.0F);
    const float stepLength = m_crouched ? kStepCrouch : std::lerp(kStepWalk, kStepSprint, sprintShare);
    m_bobSteps = std::fmod(m_bobSteps + (groundSpeed * dt / stepLength), 2.0F);
    float targetAmplitude = 0.0F;
    if (m_settings.headBob && m_onGround) {
        targetAmplitude = m_crouched
                              ? kBobCrouch * std::min(groundSpeed / std::max(m_settings.crouchSpeed, 1e-3F), 1.0F)
                              : std::lerp(kBobWalk, kBobSprint, sprintShare) *
                                    std::min(groundSpeed / std::max(m_settings.walkSpeed, 1e-3F), 1.0F);
        targetAmplitude *= m_settings.headBobScale;
    }
    m_bobAmplitude += (targetAmplitude - m_bobAmplitude) * easeFactor(kBobTimeConstant);
    if (targetAmplitude == 0.0F && m_bobAmplitude < kBobCutoff) {
        m_bobAmplitude = 0.0F;
    }

    m_previousEye = m_currentEye;
    m_currentEye = stepEye();
}

// Lowest at double support (a whole step), highest over the standing foot (half a step), and swaying toward that foot
// once per stride. Source for the shape and the amplitude: Saunders, Inman and Eberhart, "The major determinants in
// normal and pathological gait" (J. Bone Joint Surg. 35-A, 1953); the gaze stays steady, so only the eye moves.
float3 PlayerController::stepEye() const {
    const float3 right{std::cos(m_yaw), 0.0F, -std::sin(m_yaw)};
    const float vertical = m_bobAmplitude == 0.0F ? 0.0F : -m_bobAmplitude * std::cos(2.0F * kPi * m_bobSteps);
    const float lateral = m_bobAmplitude == 0.0F ? 0.0F : kBobLateral * m_bobAmplitude * std::sin(kPi * m_bobSteps);
    return m_position + float3{0.0F, m_eyeHeight + vertical, 0.0F} + (right * lateral);
}

float3 PlayerController::eye() const {
    return lerp(m_previousEye, m_currentEye, m_accumulator / kStepSeconds);
}

float3x4 PlayerController::viewToWorld() const {
    const float3x4 rotation =
        mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, m_yaw), makeRotation({1.0F, 0.0F, 0.0F}, m_pitch));
    return mulAffine(makeTranslation(eye()), rotation);
}

} // namespace vcpt::player
