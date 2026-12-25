#include "scene/Animation.h"

#include "core/Assert.h"

#include <algorithm>
#include <array>

namespace vcpt::scene {

namespace {

// The key interval holding `time`, and how far into it: (k, t) with keys k and k + 1 and t in [0, 1]. Outside the
// keys, the nearest end key with t = 0.
struct KeyInterval {
    size_t key = 0;
    float t = 0.0F;
    bool single = true; // no interval: hold keys[key]
};

KeyInterval findInterval(const std::vector<float>& times, float time) {
    if (time <= times.front() || times.size() == 1) {
        return {.key = 0, .t = 0.0F, .single = true};
    }
    if (time >= times.back()) {
        return {.key = times.size() - 1, .t = 0.0F, .single = true};
    }
    // The last key at or before `time`.
    const auto after = std::ranges::upper_bound(times, time);
    const auto key = static_cast<size_t>(std::distance(times.begin(), after)) - 1;
    const float span = times[key + 1] - times[key];
    return {.key = key, .t = span > 0.0F ? (time - times[key]) / span : 0.0F, .single = false};
}

template <size_t N>
std::array<float, N> valueAt(const AnimationChannel& channel, size_t key, size_t element) {
    // Cubic splines store (in-tangent, value, out-tangent) per key; element 1 is the value.
    const size_t stride = channel.interpolation == Interpolation::CubicSpline ? 3 * N : N;
    const size_t offset = (key * stride) + (channel.interpolation == Interpolation::CubicSpline ? element * N : 0);
    std::array<float, N> value{};
    std::copy_n(channel.values.begin() + static_cast<std::ptrdiff_t>(offset), N, value.begin());
    return value;
}

// Hermite basis on one interval: p(t) = h00 v_k + h10 d b_k + h01 v_{k+1} + h11 d a_{k+1}, with b the out-tangent,
// a the in-tangent and d the key interval (glTF 2.0, appendix C).
template <size_t N>
std::array<float, N> cubicSpline(const AnimationChannel& channel, size_t key, float t) {
    const float span = channel.times[key + 1] - channel.times[key];
    const float t2 = t * t;
    const float t3 = t2 * t;
    const float h00 = (2.0F * t3) - (3.0F * t2) + 1.0F;
    const float h10 = t3 - (2.0F * t2) + t;
    const float h01 = (-2.0F * t3) + (3.0F * t2);
    const float h11 = t3 - t2;
    const auto value0 = valueAt<N>(channel, key, 1);
    const auto out0 = valueAt<N>(channel, key, 2);
    const auto value1 = valueAt<N>(channel, key + 1, 1);
    const auto in1 = valueAt<N>(channel, key + 1, 0);
    std::array<float, N> result{};
    for (size_t i = 0; i < N; ++i) {
        result[i] = (h00 * value0[i]) + (h10 * span * out0[i]) + (h01 * value1[i]) + (h11 * span * in1[i]);
    }
    return result;
}

template <size_t N>
std::array<float, N> sampleChannel(const AnimationChannel& channel, float time) {
    const KeyInterval interval = findInterval(channel.times, time);
    if (interval.single || channel.interpolation == Interpolation::Step) {
        return valueAt<N>(channel, interval.key, 1);
    }
    if (channel.interpolation == Interpolation::CubicSpline) {
        return cubicSpline<N>(channel, interval.key, interval.t);
    }
    const auto a = valueAt<N>(channel, interval.key, 1);
    const auto b = valueAt<N>(channel, interval.key + 1, 1);
    std::array<float, N> result{};
    for (size_t i = 0; i < N; ++i) {
        result[i] = a[i] + ((b[i] - a[i]) * interval.t);
    }
    return result;
}

Quaternion toQuaternion(const std::array<float, 4>& v) {
    return Quaternion{.x = v[0], .y = v[1], .z = v[2], .w = v[3]};
}

} // namespace

std::vector<NodePose> restPose(const Package& package) {
    std::vector<NodePose> pose;
    pose.reserve(package.nodes.size());
    for (const Node& node : package.nodes) {
        pose.push_back(NodePose{.translation = node.translation, .rotation = node.rotation, .scale = node.scale});
    }
    return pose;
}

float animationDuration(const Animation& animation) {
    float first = 0.0F;
    float last = 0.0F;
    bool any = false;
    for (const AnimationChannel& channel : animation.channels) {
        if (channel.times.empty()) {
            continue;
        }
        first = any ? std::min(first, channel.times.front()) : channel.times.front();
        last = any ? std::max(last, channel.times.back()) : channel.times.back();
        any = true;
    }
    return any ? last - first : 0.0F;
}

void sampleAnimation(const Animation& animation, float time, std::span<NodePose> pose) {
    for (const AnimationChannel& channel : animation.channels) {
        if (channel.node >= pose.size() || channel.times.empty()) {
            continue;
        }
        NodePose& target = pose[channel.node];
        switch (channel.path) {
        case AnimationPath::Translation: {
            const auto value = sampleChannel<3>(channel, time);
            target.translation = float3{value[0], value[1], value[2]};
            break;
        }
        case AnimationPath::Scale: {
            const auto value = sampleChannel<3>(channel, time);
            target.scale = float3{value[0], value[1], value[2]};
            break;
        }
        case AnimationPath::Rotation: {
            const KeyInterval interval = findInterval(channel.times, time);
            if (channel.interpolation == Interpolation::Linear && !interval.single) {
                // Spherical linear interpolation along the shorter arc (glTF 2.0, appendix C).
                target.rotation = slerp(toQuaternion(valueAt<4>(channel, interval.key, 1)),
                                        toQuaternion(valueAt<4>(channel, interval.key + 1, 1)), interval.t);
            } else {
                target.rotation = normalize(toQuaternion(sampleChannel<4>(channel, time)));
            }
            break;
        }
        }
    }
}

std::vector<float3x4> computeWorldTransforms(const Package& package, std::span<const NodePose> pose) {
    VCPT_ASSERT(pose.size() == package.nodes.size());
    const size_t count = package.nodes.size();
    std::vector<float3x4> world(count);
    std::vector<bool> done(count, false);
    std::vector<uint32_t> chain;
    for (uint32_t start = 0; start < count; ++start) {
        chain.clear();
        for (uint32_t node = start; node != kNone && !done[node]; node = package.nodes[node].parent) {
            chain.push_back(node);
            VCPT_ASSERT(chain.size() <= count); // validate() rejects cycles
        }
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            const NodePose& local = pose[*it];
            const float3x4 transform = composeTrs(local.translation, local.rotation, local.scale);
            const uint32_t parent = package.nodes[*it].parent;
            world[*it] = parent == kNone ? transform : mulAffine(world[parent], transform);
            done[*it] = true;
        }
    }
    return world;
}

std::vector<float3x4> jointPalette(const Skin& skin, std::span<const float3x4> world) {
    std::vector<float3x4> palette;
    palette.reserve(skin.joints.size());
    for (size_t i = 0; i < skin.joints.size(); ++i) {
        palette.push_back(mulAffine(world[skin.joints[i]], skin.inverseBindMatrices[i]));
    }
    return palette;
}

} // namespace vcpt::scene
