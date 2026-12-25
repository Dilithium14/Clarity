#pragma once

// The package's node hierarchy, evaluated: world transforms, and the meshes the default scene places.

#include "core/Math.h"
#include "scene/Package.h"

#include <cstdint>
#include <vector>

namespace vcpt::scene {

// Every node's object-to-world transform from its TRS and its parents' (glTF 2.0, section 3.5.3: T * R * S, parent
// first). The package must be valid (no cycles).
std::vector<float3x4> computeWorldTransforms(const Package& package);

struct MeshInstance {
    uint32_t node = kNone;
    uint32_t mesh = kNone;
    float3x4 objectToWorld;
};

// Every node with a mesh that the default scene reaches from its roots, depth first in root and child order.
std::vector<MeshInstance> collectMeshInstances(const Package& package);

} // namespace vcpt::scene
