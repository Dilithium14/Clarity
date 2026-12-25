#pragma once

// The player's collision world: the scene's packages as static Box3D meshes (decision 0114, design note
// the design notes). It mirrors the packages the scene holds, one collision set per package, and is never stepped:
// nothing in it moves, and the controller only queries it.

#include "core/Error.h"
#include "core/Handle.h"
#include "core/Math.h"
#include "scene/Package.h"

#include <box3d/id.h>
#include <box3d/types.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace vcpt::player {

struct CollisionSetTag;
using CollisionSetId = Handle<CollisionSetTag>;

struct CollisionStats {
    uint32_t sets = 0;
    uint32_t bodies = 0;    // placed meshes that collide
    uint32_t meshes = 0;    // distinct Box3D meshes, shared by instances with the same mesh and scale
    uint64_t triangles = 0; // over the distinct meshes, both windings of double-sided triangles counted
};

class CollisionWorld {
public:
    static Result<std::unique_ptr<CollisionWorld>> create();
    ~CollisionWorld();
    CollisionWorld(const CollisionWorld&) = delete;
    CollisionWorld& operator=(const CollisionWorld&) = delete;
    CollisionWorld(CollisionWorld&&) = delete;
    CollisionWorld& operator=(CollisionWorld&&) = delete;

    // Adds the package's placed meshes as it sits at rest. What collides: every primitive of an unskinned mesh on a
    // node no animation moves, except light-only meshes (no ray hits them, decision 0100) and alpha-tested or
    // stochastic primitives. Double-sided materials collide from both sides, others from the front only.
    CollisionSetId addPackage(const scene::Package& package);
    // False for a stale id.
    bool removePackage(CollisionSetId id);
    bool contains(CollisionSetId id) const { return m_sets.contains(id); }

    CollisionStats stats() const;
    b3WorldId world() const { return m_world; }

private:
    struct OwnedMesh {
        b3MeshData* data = nullptr;
        uint32_t triangles = 0;
    };
    struct Set {
        std::vector<b3BodyId> bodies;
        std::vector<OwnedMesh> meshes; // destroyed after the bodies that use them
    };

    explicit CollisionWorld(b3WorldId world) : m_world(world) {}
    void destroy(Set& set);

    b3WorldId m_world{};
    HandlePool<Set, CollisionSetTag> m_sets;
};

} // namespace vcpt::player
