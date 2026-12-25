#pragma once

// The pogo walking controller (the design notes): a 1.85 m capsule held at ride height by a
// spring-damper over a downward ray, moved through the collision world by Box3D's mover queries, at a fixed 120 Hz step
// with the eye interpolated between steps. Mouse look, walking, sprinting, crouching, jumping, and a head-bob. No input
// library: the app fills a PlayerInput each frame.

#include "core/Math.h"

#include <array>
#include <cstdint>

namespace vcpt::player {

class CollisionWorld;

struct PlayerInput {
    float2 move; // x right, y forward, each in [-1, 1]; longer than 1 is shortened to 1
    float2 look; // radians this frame: x turns right, y looks up
    bool sprint = false;
    bool crouch = false; // held
    bool jump = false;   // pressed this frame: taken by the next step on the ground
};

struct PlayerSettings {
    float walkSpeed = 2.8F;   // m/s
    float sprintSpeed = 5.0F; // m/s
    float crouchSpeed = 1.2F; // m/s
    bool headBob = true;
    float headBobScale = 1.0F; // times the measured amplitudes below
    // Source's convention (Valve's fov_desired): horizontal degrees on a 4:3 screen, the vertical angle held on wider
    // ones. 85 is 69.0 degrees vertical, 101 horizontal at 16:9; Source's own defaults are 75 (Half-Life 2, exactly 60
    // vertical) and 90 (Counter-Strike). Here 80 to 85, no higher in a game that isn't about movement.
    float sourceFov = 85.0F;
};

// The vertical field of view in radians for a Source-style FOV value.
float verticalFovFromSource(float sourceFovDegrees);

// The capsule and the movement model's constants, in meters, seconds and hertz.
struct PlayerShape {
    static constexpr float kRadius = 0.3F;
    static constexpr float kRideHeight = 0.35F; // the capsule's lowest point above the ground at rest: the step height
    // Crouched, the knees bend: the capsule rides lower too, so it fits through a 1 m hole.
    static constexpr float kCrouchedRideHeight = 0.2F;
    static constexpr float kStandingHeight = 1.85F;
    static constexpr float kCrouchedHeight = 0.85F;
    static constexpr float kStandingEye = 1.60F;
    static constexpr float kCrouchedEye = 0.72F;
};

class PlayerController {
public:
    static constexpr float kStepSeconds = 1.0F / 120.0F;

    // Starts with the eye at `eye`, looking along yaw and pitch (radians, as the free camera holds them: yaw about +y,
    // 0 looking down -z; pitch positive up). It falls from there if that's in the air.
    PlayerController(const CollisionWorld& world, const float3& eye, float yaw, float pitch);

    // Applies the frame's look at once, then runs as many fixed steps as `seconds` (at most 0.25 s) covers.
    void update(float seconds, const PlayerInput& input);

    // Where the camera goes: the eye between the last two steps, the head-bob included.
    float3 eye() const;
    float3x4 viewToWorld() const;
    float yaw() const { return m_yaw; }
    float pitch() const { return m_pitch; }

    float3 feet() const { return m_position; }
    float3 velocity() const { return m_velocity; }
    bool onGround() const { return m_onGround; }
    bool crouched() const { return m_crouched; }
    uint64_t steps() const { return m_steps; }

    PlayerSettings& settings() { return m_settings; }
    const PlayerSettings& settings() const { return m_settings; }

private:
    void step(const PlayerInput& input);
    bool standingFits() const;
    float3 stepEye() const;

    const CollisionWorld* m_world;
    PlayerSettings m_settings;
    float m_yaw = 0.0F;
    float m_pitch = 0.0F;

    float3 m_position; // the feet: the ground point under the capsule at rest
    float3 m_velocity;
    float m_pogoVelocity = 0.0F;
    bool m_onGround = false;
    bool m_crouched = false;
    bool m_jumpPending = false;
    float m_eyeHeight = PlayerShape::kStandingEye; // eases between standing and crouched

    float m_bobSteps = 0.0F;     // steps walked, for the head-bob's phase
    float m_bobAmplitude = 0.0F; // its vertical half amplitude now, in meters

    // The walls the capsule touched in the last step (planes steeper than the ground limit), whose normals the wanted
    // velocity is clipped by: sliding along a wall then goes at the wall's share of the speed.
    static constexpr uint32_t kMaxWalls = 8;
    std::array<float3, kMaxWalls> m_walls{};
    uint32_t m_wallCount = 0;

    float m_accumulator = 0.0F;
    float3 m_previousEye;
    float3 m_currentEye;
    uint64_t m_steps = 0;
};

} // namespace vcpt::player
