#pragma once

// Turns one imported triangle list into the package's vertex streams
// (the design notes, "Mesh and texture cooking").

#include "core/Error.h"
#include "core/Math.h"
#include "scene/Package.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vcpt::tools {

// One primitive as imported: per-vertex arrays (all as long as positions, or empty) and a triangle list.
struct SourcePrimitive {
    std::vector<float3> positions;
    std::vector<float3> normals; // empty: flat normals, as glTF specifies
    std::vector<float2> uvs;     // glTF convention, origin at the top-left; empty: zero, and tangents from the normal
    std::vector<std::array<uint16_t, 4>> joints; // empty when unskinned
    std::vector<float4> weights;                 // with joints
    std::vector<uint32_t> indices;
};

struct CookedPrimitive {
    std::vector<float3> positions;
    std::vector<scene::VertexAttributes> attributes;
    std::vector<scene::SkinInfluences> skinInfluences; // empty when unskinned
    std::vector<scene::VertexCurvature> curvatures;    // one per vertex; zero when skinned
    std::vector<uint32_t> indices;
    scene::Bounds bounds;
    size_t droppedTriangles = 0; // degenerate: a repeated index, or zero area
    size_t replacedNormals = 0;  // corners whose normal was zero or not finite, given the face normal instead
    size_t replacedTangents = 0; // corners whose MikkTSpace tangent was unusable, given one from the normal instead
};

// The steps, in order:
// 1. Expand to per-corner vertices (MikkTSpace's input), dropping degenerate triangles.
// 2. MikkTSpace tangents.
// 3. Encode each corner as the package stores it, then weld corners whose encoded bytes are equal.
// 4. Vertex-cache, then vertex-fetch ordering.
// 5. Per-vertex curvature tensors (vertexCurvatures), unless skinned.
// Fails on an index past the vertices or a position that isn't finite.
Result<CookedPrimitive> cookPrimitive(const SourcePrimitive& source);

// Each vertex's curvature tensor in object space, from the welded vertices as the GPU reads them (the packed normals),
// by Rusinkiewicz 2004's section 4: each face's second fundamental form, fitted to how its vertex normals turn along
// its edges, rotated into each corner's tangent plane and averaged at the vertex by the corner's mixed Voronoi area.
// Vertices at the same position with the same packed normal (split for their UVs alone) share one tensor; split
// normals (a hard edge) keep their own. Zero where a vertex's faces are all degenerate.
std::vector<scene::VertexCurvature> vertexCurvatures(std::span<const float3> positions,
                                                     std::span<const scene::VertexAttributes> attributes,
                                                     std::span<const uint32_t> indices);

// The tensor's six components (xx, xy, xz, yy, yz, zz), decoded from its halves.
std::array<float, 6> curvatureComponents(const scene::VertexCurvature& curvature);

// Four weights as unorm16 that sum to exactly 65535. Negative or non-finite weights count as zero; all zero gives
// the first joint everything.
std::array<uint16_t, 4> quantizeWeights(const float4& weights);

} // namespace vcpt::tools
