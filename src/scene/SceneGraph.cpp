#include "scene/SceneGraph.h"

#include "scene/Animation.h"

namespace vcpt::scene {

std::vector<float3x4> computeWorldTransforms(const Package& package) {
    return computeWorldTransforms(package, restPose(package));
}

std::vector<MeshInstance> collectMeshInstances(const Package& package) {
    const std::vector<float3x4> world = computeWorldTransforms(package);
    std::vector<std::vector<uint32_t>> children(package.nodes.size());
    for (uint32_t node = 0; node < package.nodes.size(); ++node) {
        if (const uint32_t parent = package.nodes[node].parent; parent != kNone) {
            children[parent].push_back(node);
        }
    }
    std::vector<MeshInstance> instances;
    std::vector<uint32_t> stack(package.rootNodes.rbegin(), package.rootNodes.rend());
    while (!stack.empty()) {
        const uint32_t node = stack.back();
        stack.pop_back();
        if (const uint32_t mesh = package.nodes[node].mesh; mesh != kNone) {
            instances.push_back(MeshInstance{.node = node, .mesh = mesh, .objectToWorld = world[node]});
        }
        stack.insert(stack.end(), children[node].rbegin(), children[node].rend());
    }
    return instances;
}

} // namespace vcpt::scene
