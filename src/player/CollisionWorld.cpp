#include "player/CollisionWorld.h"

#include "core/Parallel.h"
#include "scene/SceneGraph.h"

#include <array>
#include <bit>
#include <box3d/box3d.h>
#include <box3d/collision.h>
#include <cmath>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

namespace vcpt::player {

namespace {

// Box3D welds vertices closer than this before it finds shared edges, so triangles split at UV seams still slide
// smoothly into each other instead of catching on their internal edges. In the mesh's own units.
constexpr float kWeldTolerance = 1e-4F;

b3Vec3 toBox3d(const float3& v) {
    return b3Vec3{v.x, v.y, v.z};
}

// Nodes that an animation channel moves, and their descendants: they collide nowhere yet, since nothing moves them in
// the collision world.
std::vector<bool> animatedNodes(const scene::Package& package) {
    std::vector<bool> direct(package.nodes.size(), false);
    for (const scene::Animation& animation : package.animations) {
        for (const scene::AnimationChannel& channel : animation.channels) {
            if (channel.node < direct.size()) {
                direct[channel.node] = true;
            }
        }
    }
    std::vector<bool> animated(package.nodes.size(), false);
    for (size_t node = 0; node < package.nodes.size(); ++node) {
        // The package is valid, so the walk up ends at a root.
        for (auto at = static_cast<uint32_t>(node); at != scene::kNone; at = package.nodes[at].parent) {
            if (direct[at]) {
                animated[node] = true;
                break;
            }
        }
    }
    return animated;
}

bool collides(const scene::Package& package, const scene::Primitive& primitive) {
    if (primitive.material >= package.materials.size()) {
        return true;
    }
    return package.materials[primitive.material].alphaMode == scene::AlphaMode::Opaque;
}

bool doubleSided(const scene::Package& package, const scene::Primitive& primitive) {
    return primitive.material < package.materials.size() && package.materials[primitive.material].doubleSided != 0;
}

// An instance's transform as a body can hold it: a rotation, a translation, and a per-axis scale applied to the mesh.
// nullopt when the 3x3 part has shear or a mirror, or a zero axis.
struct Placement {
    b3Quat rotation{};
    float3 translation;
    float3 scale;
};

std::optional<Placement> decompose(const float3x4& m) {
    const std::array<float3, 3> columns{float3{m[0].x, m[1].x, m[2].x}, float3{m[0].y, m[1].y, m[2].y},
                                        float3{m[0].z, m[1].z, m[2].z}};
    const float3 scale{length(columns[0]), length(columns[1]), length(columns[2])};
    constexpr float kMinScale = 1e-8F;
    if (!(scale.x > kMinScale && scale.y > kMinScale && scale.z > kMinScale)) {
        return std::nullopt;
    }
    constexpr float kShearTolerance = 1e-4F;
    const auto orthogonal = [&](uint32_t a, uint32_t b) {
        return std::abs(dot(columns[a], columns[b])) <= kShearTolerance * scale[a] * scale[b];
    };
    if (!orthogonal(0, 1) || !orthogonal(0, 2) || !orthogonal(1, 2) ||
        dot(columns[0], cross(columns[1], columns[2])) <= 0.0F) {
        return std::nullopt;
    }
    const b3Matrix3 rotation{
        .cx = toBox3d(columns[0] / scale.x), .cy = toBox3d(columns[1] / scale.y), .cz = toBox3d(columns[2] / scale.z)};
    return Placement{
        .rotation = b3MakeQuatFromMatrix(&rotation), .translation = {m[0].w, m[1].w, m[2].w}, .scale = scale};
}

// One mesh's colliding triangles, in its own space or baked through `bake`. `back` takes the double-sided triangles
// only, with their winding reversed: Box3D ignores back sides, so a double-sided surface is a second, reversed mesh.
struct BuiltMesh {
    b3MeshData* data = nullptr;
    uint32_t triangles = 0;
};

BuiltMesh buildMesh(const scene::Package& package, const scene::Mesh& mesh, const float3x4* bake, bool back) {
    std::vector<b3Vec3> vertices;
    std::vector<int32_t> indices;
    for (const scene::Primitive& primitive : mesh.primitives) {
        if (!collides(package, primitive) || (back && !doubleSided(package, primitive))) {
            continue;
        }
        const auto base = static_cast<int32_t>(vertices.size());
        for (uint32_t vertex = 0; vertex < primitive.vertexCount; ++vertex) {
            const float3& position = package.positions[primitive.firstVertex + vertex];
            vertices.push_back(toBox3d(bake != nullptr ? transformPoint(*bake, position) : position));
        }
        for (uint32_t index = 0; index < primitive.indexCount; ++index) {
            indices.push_back(base + static_cast<int32_t>(package.indices[primitive.firstIndex + index]));
        }
    }
    const auto triangles = static_cast<uint32_t>(indices.size() / 3);
    if (vertices.size() < 3 || triangles == 0) {
        return {};
    }
    const b3MeshDef def{.vertices = vertices.data(),
                        .stride = 0,
                        .indices = indices.data(),
                        .materialIndices = nullptr,
                        .weldTolerance = kWeldTolerance,
                        .vertexCount = static_cast<int>(vertices.size()),
                        .triangleCount = static_cast<int>(triangles),
                        .weldVertices = true,
                        .useMedianSplit = false,
                        .identifyEdges = true,
                        .clockWiseWinding = back};
    // nullptr when every triangle is degenerate.
    return {.data = b3CreateMesh(&def, nullptr, 0), .triangles = triangles};
}

} // namespace

Result<std::unique_ptr<CollisionWorld>> CollisionWorld::create() {
    const b3WorldDef def = b3DefaultWorldDef();
    const b3WorldId world = b3CreateWorld(&def);
    if (B3_IS_NULL(world)) {
        return makeError("Box3D couldn't create a world");
    }
    return std::unique_ptr<CollisionWorld>(new CollisionWorld(world));
}

CollisionWorld::~CollisionWorld() {
    m_sets.forEach([this](CollisionSetId /*id*/, Set& set) { destroy(set); });
    b3DestroyWorld(m_world);
}

void CollisionWorld::destroy(Set& set) {
    for (const b3BodyId body : set.bodies) {
        b3DestroyBody(body);
    }
    set.bodies.clear();
    for (OwnedMesh& mesh : set.meshes) {
        b3DestroyMesh(mesh.data);
    }
    set.meshes.clear();
}

CollisionSetId CollisionWorld::addPackage(const scene::Package& package) {
    Set set;
    const std::vector<bool> animated = animatedNodes(package);
    const std::vector<scene::MeshInstance> placedInstances = scene::collectMeshInstances(package);

    // Box3D's meshes to build: a mesh's front and back sides, in its own space or baked through an instance's
    // transform. Building them (welding, edges, the tree) is most of the time, and each is independent, so they're
    // listed first, built one per thread, and the bodies made after, in order.
    struct MeshJob {
        uint32_t mesh = 0;
        const float3x4* bake = nullptr;
        bool back = false;
    };
    std::vector<MeshJob> jobs;
    // Each colliding instance: its placement and the jobs of its front and back meshes.
    struct Body {
        b3BodyDef def{};
        float3 scale{1.0F, 1.0F, 1.0F};
        std::array<size_t, 2> jobs{};
    };
    std::vector<Body> bodies;
    // Instances of one mesh at one scale share its Box3D meshes: front and back, as job indices.
    using Key = std::tuple<uint32_t, uint32_t, uint32_t, uint32_t>;
    std::map<Key, std::array<size_t, 2>> shared;
    const auto addJobs = [&jobs](uint32_t mesh, const float3x4* bake) {
        jobs.push_back({.mesh = mesh, .bake = bake, .back = false});
        jobs.push_back({.mesh = mesh, .bake = bake, .back = true});
        return std::array<size_t, 2>{jobs.size() - 2, jobs.size() - 1};
    };
    for (const scene::MeshInstance& placed : placedInstances) {
        const scene::Mesh& mesh = package.meshes[placed.mesh];
        if (mesh.skinned != 0 || package.nodes[placed.node].skin != scene::kNone || animated[placed.node] ||
            scene::lightOnlyMesh(package, mesh)) {
            continue;
        }
        Body body{.def = b3DefaultBodyDef()};
        body.def.type = b3_staticBody;
        if (const std::optional<Placement> placement = decompose(placed.objectToWorld)) {
            const Key key{placed.mesh, std::bit_cast<uint32_t>(placement->scale.x),
                          std::bit_cast<uint32_t>(placement->scale.y), std::bit_cast<uint32_t>(placement->scale.z)};
            auto found = shared.find(key);
            if (found == shared.end()) {
                found = shared.emplace(key, addJobs(placed.mesh, nullptr)).first;
            }
            body.jobs = found->second;
            body.def.position = toBox3d(placement->translation);
            body.def.rotation = placement->rotation;
            body.scale = placement->scale;
        } else {
            // Shear or a mirror: baked into the instance's own meshes, at the identity.
            body.jobs = addJobs(placed.mesh, &placed.objectToWorld);
        }
        bodies.push_back(body);
    }

    std::vector<BuiltMesh> built(jobs.size());
    parallelFor(jobs.size(), hardwareThreads(), [&](size_t index) {
        built[index] = buildMesh(package, package.meshes[jobs[index].mesh], jobs[index].bake, jobs[index].back);
    });
    std::vector<std::optional<size_t>> owned(jobs.size()); // each job's index into set.meshes, if it made a mesh
    for (size_t index = 0; index < jobs.size(); ++index) {
        if (built[index].data != nullptr) {
            set.meshes.push_back({.data = built[index].data, .triangles = built[index].triangles});
            owned[index] = set.meshes.size() - 1;
        }
    }

    for (const Body& body : bodies) {
        if (!owned[body.jobs[0]] && !owned[body.jobs[1]]) {
            continue;
        }
        const b3BodyId id = b3CreateBody(m_world, &body.def);
        const b3ShapeDef shapeDef = b3DefaultShapeDef();
        for (const size_t job : body.jobs) {
            if (owned[job]) {
                b3CreateMeshShape(id, &shapeDef, set.meshes[*owned[job]].data, toBox3d(body.scale));
            }
        }
        set.bodies.push_back(id);
    }
    return m_sets.insert(std::move(set));
}

bool CollisionWorld::removePackage(CollisionSetId id) {
    std::optional<Set> removed = m_sets.remove(id);
    if (!removed) {
        return false;
    }
    destroy(*removed);
    return true;
}

CollisionStats CollisionWorld::stats() const {
    CollisionStats stats;
    m_sets.forEach([&stats](CollisionSetId /*id*/, const Set& set) {
        ++stats.sets;
        stats.bodies += static_cast<uint32_t>(set.bodies.size());
        stats.meshes += static_cast<uint32_t>(set.meshes.size());
        for (const OwnedMesh& mesh : set.meshes) {
            stats.triangles += mesh.triangles;
        }
    });
    return stats;
}

} // namespace vcpt::player
