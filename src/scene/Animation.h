#pragma once

// Animation playback on the CPU: clips sampled into node poses, poses composed into world transforms, and skins'
// joint palettes (the design notes, "Animation and skinning").

#include "core/Math.h"
#include "scene/Package.h"

#include <cstdint>
#include <span>
#include <vector>

namespace vcpt::scene {

// A node's local transform: glTF's T * R * S.
struct NodePose {
    float3 translation;
    Quaternion rotation;
    float3 scale{1.0F, 1.0F, 1.0F};
};

// Every node's local transform as the package stores it (the rest pose).
std::vector<NodePose> restPose(const Package& package);

// The time from the clip's first key to its last, over every channel, in seconds.
float animationDuration(const Animation& animation);

// Overwrites the animated properties of `pose` with the clip sampled at `time` seconds. Before the first key a
// channel holds its first value, after the last its last; looping is the caller's choice.
// Source: glTF 2.0 specification, section 3.11 ("Animations") and appendix C ("Animation Sampler Interpolation
// Modes"): step, linear (spherical linear for rotations) and cubic spline (Hermite, tangents scaled by the key
// interval, rotations normalized after).
void sampleAnimation(const Animation& animation, float time, std::span<NodePose> pose);

// Every node's object-to-world transform for a pose, parents first.
std::vector<float3x4> computeWorldTransforms(const Package& package, std::span<const NodePose> pose);

// A skin's joint matrices: world(joint) * inverseBind(joint). A skinned vertex's world position is the
// weight-blended palette entries applied to its bind-pose position; glTF ignores the skinned mesh node's own
// transform (glTF 2.0, section 3.7.3.3).
std::vector<float3x4> jointPalette(const Skin& skin, std::span<const float3x4> world);

} // namespace vcpt::scene
