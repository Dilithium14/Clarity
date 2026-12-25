#include "cooker/MeshCooking.h"

#include "core/Packing.h"

#include <meshoptimizer.h>
#include <mikktspace.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>

namespace vcpt::tools {

namespace {

constexpr int32_t kWeightScale = 65535;

// One triangle corner before welding.
struct Corner {
    float3 position;
    float3 normal; // unit length
    float2 uv;
    Tangent tangent;
    std::array<uint16_t, 4> joints{};
    std::array<uint16_t, 4> weights{};
};

// A vertex exactly as the package stores it. Corners weld when these bytes are equal, so welding never merges
// vertices the package could tell apart, and never keeps two it couldn't.
struct PackedVertex {
    float3 position;
    scene::VertexAttributes attributes;
    scene::SkinInfluences influences;
};
static_assert(sizeof(PackedVertex) == 44 && std::is_trivially_copyable_v<PackedVertex>);

// -0 and +0 are the same coordinate but different bytes; welding compares bytes.
float canonicalZero(float value) {
    return value == 0.0F ? 0.0F : value;
}

bool isFinite(const float3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// MikkTSpace reads the corners through these callbacks; faces are consecutive corner triples.
// Source: Mikkelsen, "Simulation of Wrinkled Surfaces Revisited", master's thesis, 2008; mikktspace.h (2020-10-06).
std::vector<Corner>& cornersOf(const SMikkTSpaceContext* context) {
    return *static_cast<std::vector<Corner>*>(context->m_pUserData);
}

int mikkFaceCount(const SMikkTSpaceContext* context) {
    return static_cast<int>(cornersOf(context).size() / 3);
}

int mikkVerticesOfFace(const SMikkTSpaceContext* /*context*/, const int /*face*/) {
    return 3;
}

const Corner& mikkCorner(const SMikkTSpaceContext* context, int face, int vertex) {
    return cornersOf(context)[(static_cast<size_t>(face) * 3) + static_cast<size_t>(vertex)];
}

void mikkPosition(const SMikkTSpaceContext* context, float* out, const int face, const int vertex) {
    const float3& p = mikkCorner(context, face, vertex).position;
    out[0] = p.x;
    out[1] = p.y;
    out[2] = p.z;
}

void mikkNormal(const SMikkTSpaceContext* context, float* out, const int face, const int vertex) {
    const float3& n = mikkCorner(context, face, vertex).normal;
    out[0] = n.x;
    out[1] = n.y;
    out[2] = n.z;
}

// glTF puts the UV origin at the image's top-left, but its normal maps have +Y pointing up the image (glTF 2.0,
// section 3.9.3, "normalTexture"), toward decreasing v. MikkTSpace's bitangent follows increasing v, so it gets
// v' = 1 - v: then the bitangent points up the image, the tangent frame matches the normal map's axes, and the sign
// agrees with Blender's, which computes tangents with v pointing up.
void mikkTexCoord(const SMikkTSpaceContext* context, float* out, const int face, const int vertex) {
    const float2& uv = mikkCorner(context, face, vertex).uv;
    out[0] = uv.x;
    out[1] = 1.0F - uv.y;
}

void mikkSetTangent(const SMikkTSpaceContext* context, const float* tangent, const float sign, const int face,
                    const int vertex) {
    Corner& corner = cornersOf(context)[(static_cast<size_t>(face) * 3) + static_cast<size_t>(vertex)];
    corner.tangent = Tangent{.direction = {tangent[0], tangent[1], tangent[2]}, .bitangentSign = sign};
}

Result<> generateTangents(std::vector<Corner>& corners) {
    SMikkTSpaceInterface callbacks{
        .m_getNumFaces = mikkFaceCount,
        .m_getNumVerticesOfFace = mikkVerticesOfFace,
        .m_getPosition = mikkPosition,
        .m_getNormal = mikkNormal,
        .m_getTexCoord = mikkTexCoord,
        .m_setTSpaceBasic = mikkSetTangent,
        .m_setTSpace = nullptr,
    };
    const SMikkTSpaceContext context{.m_pInterface = &callbacks, .m_pUserData = &corners};
    if (genTangSpaceDefault(&context) == 0) {
        return makeError("MikkTSpace failed to generate tangents (out of memory?)");
    }
    return {};
}

// Double-precision 3-vectors and 3 x 3 matrices for the curvature estimate.
struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

Vec3 toVec3(const float3& v) {
    return {.x = v.x, .y = v.y, .z = v.z};
}

Vec3 operator-(const Vec3& a, const Vec3& b) {
    return {.x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z};
}

double dot(const Vec3& a, const Vec3& b) {
    return (a.x * b.x) + (a.y * b.y) + (a.z * b.z);
}

Vec3 cross(const Vec3& a, const Vec3& b) {
    return {.x = (a.y * b.z) - (a.z * b.y), .y = (a.z * b.x) - (a.x * b.z), .z = (a.x * b.y) - (a.y * b.x)};
}

Vec3 scaled(const Vec3& v, double s) {
    return {.x = v.x * s, .y = v.y * s, .z = v.z * s};
}

using Matrix3 = std::array<std::array<double, 3>, 3>;

std::array<double, 3> components(const Vec3& v) {
    return {v.x, v.y, v.z};
}

// Adds s (a bT + b aT) to m.
void addSymmetricOuter(Matrix3& m, const Vec3& a, const Vec3& b, double s) {
    const std::array<double, 3> ac = components(a);
    const std::array<double, 3> bc = components(b);
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            m[i][j] += s * ((ac[i] * bc[j]) + (bc[i] * ac[j]));
        }
    }
}

Matrix3 multiply(const Matrix3& a, const Matrix3& b) {
    Matrix3 result{};
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            for (size_t k = 0; k < 3; ++k) {
                result[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    return result;
}

Matrix3 transposed(const Matrix3& m) {
    Matrix3 result{};
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            result[i][j] = m[j][i];
        }
    }
    return result;
}

// The rotation taking unit `from` to unit `to` about their common perpendicular (Rodrigues's formula), or nothing when
// they point nearly opposite ways, where no rotation is meaningful.
std::optional<Matrix3> rotationBetween(const Vec3& from, const Vec3& to) {
    const Vec3 axis = cross(from, to);
    const double c = dot(from, to);
    if (!(c > -0.9)) {
        return std::nullopt;
    }
    const Matrix3 k{{{0.0, -axis.z, axis.y}, {axis.z, 0.0, -axis.x}, {-axis.y, axis.x, 0.0}}};
    const Matrix3 k2 = multiply(k, k);
    Matrix3 r{};
    for (size_t i = 0; i < 3; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            r[i][j] = (i == j ? 1.0 : 0.0) + k[i][j] + (k2[i][j] / (1.0 + c));
        }
    }
    return r;
}

// A welded vertex's position and packed normal: vertices equal in both share a curvature tensor.
struct CurvatureKey {
    float3 position;
    uint32_t normal = 0;
};
static_assert(sizeof(CurvatureKey) == 16 && std::is_trivially_copyable_v<CurvatureKey>);

uint32_t packHalves(float low, float high) {
    // Past half's range the radius is under 16 micrometers: clamped, not infinite.
    constexpr float kHalfMax = 65504.0F;
    return uint32_t{floatToHalf(std::clamp(low, -kHalfMax, kHalfMax))} |
           (uint32_t{floatToHalf(std::clamp(high, -kHalfMax, kHalfMax))} << 16U);
}

} // namespace

// Source: Rusinkiewicz, "Estimating Curvatures and Their Derivatives on Triangle Meshes", 3DPVT 2004, sections 3 and
// 4, and his reference implementation, trimesh2's TriMesh_curvature.cc (the per-face fit and the per-vertex
// accumulation) and TriMesh_pointareas.cc; the mixed Voronoi area from Meyer, Desbrun, Schroeder and Barr, "Discrete
// Differential-Geometry Operators for Triangulated 2-Manifolds", VisMath 2002, section 3.3 (A_mixed). The tensors stay
// in 3D object space rather than a per-vertex 2D frame, so the GPU blends a hit's three corners without rebuilding
// their frames.
std::vector<scene::VertexCurvature> vertexCurvatures(std::span<const float3> positions,
                                                     std::span<const scene::VertexAttributes> attributes,
                                                     std::span<const uint32_t> indices) {
    const size_t vertexCount = positions.size();
    std::vector<CurvatureKey> keys(vertexCount);
    std::vector<Vec3> normals(vertexCount);
    for (size_t i = 0; i < vertexCount; ++i) {
        keys[i] = CurvatureKey{.position = positions[i], .normal = attributes[i].normal};
        normals[i] = toVec3(unpackNormal(attributes[i].normal));
    }
    std::vector<uint32_t> group(vertexCount);
    const size_t groupCount =
        meshopt_generateVertexRemap(group.data(), nullptr, vertexCount, keys.data(), vertexCount, sizeof(CurvatureKey));
    std::vector<Matrix3> sums(groupCount, Matrix3{});
    std::vector<double> weights(groupCount, 0.0);

    for (size_t first = 0; first + 2 < indices.size(); first += 3) {
        const std::array<uint32_t, 3> corner = {indices[first], indices[first + 1], indices[first + 2]};
        const std::array<Vec3, 3> p = {toVec3(positions[corner[0]]), toVec3(positions[corner[1]]),
                                       toVec3(positions[corner[2]])};
        const Vec3 faceCross = cross(p[1] - p[0], p[2] - p[0]);
        const double doubleArea = std::sqrt(dot(faceCross, faceCross));
        if (!(doubleArea > 0.0)) {
            continue;
        }
        const Vec3 faceNormal = scaled(faceCross, 1.0 / doubleArea);
        const Vec3 edge01 = p[1] - p[0];
        const Vec3 u = scaled(edge01, 1.0 / std::sqrt(dot(edge01, edge01)));
        const Vec3 v = cross(faceNormal, u);

        // Section 3: per edge (a, b) in the face's (u, v), with the normals' turn (du, dv) along it, e a + f b = du
        // and f a + g b = dv, solved by least squares over the three edges.
        double aa = 0.0;
        double ab = 0.0;
        double bb = 0.0;
        std::array<double, 3> rhs{};
        for (size_t i = 0; i < 3; ++i) {
            const size_t j = (i + 1) % 3;
            const Vec3 edge = p[j] - p[i];
            const Vec3 turn = normals[corner[j]] - normals[corner[i]];
            const double a = dot(edge, u);
            const double b = dot(edge, v);
            const double du = dot(turn, u);
            const double dv = dot(turn, v);
            aa += a * a;
            ab += a * b;
            bb += b * b;
            rhs[0] += a * du;
            rhs[1] += (b * du) + (a * dv);
            rhs[2] += b * dv;
        }
        const double sum = aa + bb;
        const double det = sum * ((aa * bb) - (ab * ab));
        if (!(det > 1e-12 * sum * sum * sum)) {
            continue;
        }
        // Cramer's rule through the symmetric matrix's columns' cross products.
        const Vec3 c0{.x = aa, .y = ab, .z = 0.0};
        const Vec3 c1{.x = ab, .y = sum, .z = ab};
        const Vec3 c2{.x = 0.0, .y = ab, .z = bb};
        const Vec3 r{.x = rhs[0], .y = rhs[1], .z = rhs[2]};
        const double e = dot(cross(c1, c2), r) / det;
        const double f = dot(cross(c2, c0), r) / det;
        const double g = dot(cross(c0, c1), r) / det;
        Matrix3 faceTensor{};
        addSymmetricOuter(faceTensor, u, u, 0.5 * e);
        addSymmetricOuter(faceTensor, u, v, f);
        addSymmetricOuter(faceTensor, v, v, 0.5 * g);

        // Each corner's share of the face: its mixed Voronoi area.
        const double area = 0.5 * doubleArea;
        std::array<double, 3> cosine{}; // each corner's edge dot product: below 0, the corner is obtuse
        for (size_t i = 0; i < 3; ++i) {
            cosine[i] = dot(p[(i + 1) % 3] - p[i], p[(i + 2) % 3] - p[i]);
        }
        std::array<double, 3> cornerArea{};
        if (cosine[0] < 0.0 || cosine[1] < 0.0 || cosine[2] < 0.0) {
            for (size_t i = 0; i < 3; ++i) {
                cornerArea[i] = cosine[i] < 0.0 ? 0.5 * area : 0.25 * area;
            }
        } else {
            for (size_t i = 0; i < 3; ++i) {
                // (|PR|^2 cot Q + |PQ|^2 cot R) / 8, with cot = dot / |cross| = dot / (2 area).
                const size_t q = (i + 1) % 3;
                const size_t rr = (i + 2) % 3;
                const Vec3 pq = p[q] - p[i];
                const Vec3 pr = p[rr] - p[i];
                cornerArea[i] = ((dot(pr, pr) * cosine[q]) + (dot(pq, pq) * cosine[rr])) / (8.0 * doubleArea);
            }
        }

        // Section 4: the face's tensor rotated into each corner's tangent plane, added at the corner's group.
        for (size_t i = 0; i < 3; ++i) {
            const Vec3& normal = normals[corner[i]];
            const std::optional<Matrix3> rotation = rotationBetween(faceNormal, normal);
            if (!rotation || !(cornerArea[i] > 0.0)) {
                continue;
            }
            Matrix3 rotated = multiply(multiply(*rotation, faceTensor), transposed(*rotation));
            // Exactly tangent (K n = 0) against rounding.
            Matrix3 projector{};
            const std::array<double, 3> n = components(normal);
            for (size_t a = 0; a < 3; ++a) {
                for (size_t b = 0; b < 3; ++b) {
                    projector[a][b] = (a == b ? 1.0 : 0.0) - (n[a] * n[b]);
                }
            }
            rotated = multiply(multiply(projector, rotated), projector);
            Matrix3& target = sums[group[corner[i]]];
            for (size_t a = 0; a < 3; ++a) {
                for (size_t b = 0; b < 3; ++b) {
                    target[a][b] += cornerArea[i] * rotated[a][b];
                }
            }
            weights[group[corner[i]]] += cornerArea[i];
        }
    }

    std::vector<scene::VertexCurvature> curvatures(vertexCount);
    for (size_t i = 0; i < vertexCount; ++i) {
        const double weight = weights[group[i]];
        if (!(weight > 0.0)) {
            continue;
        }
        const Matrix3& k = sums[group[i]];
        const auto at = [&](size_t a, size_t b) {
            return static_cast<float>(0.5 * (k[a][b] + k[b][a]) / weight);
        };
        curvatures[i].halves = {packHalves(at(0, 0), at(0, 1)), packHalves(at(0, 2), at(1, 1)),
                                packHalves(at(1, 2), at(2, 2))};
    }
    return curvatures;
}

std::array<float, 6> curvatureComponents(const scene::VertexCurvature& curvature) {
    std::array<float, 6> result{};
    for (size_t i = 0; i < 3; ++i) {
        result[2 * i] = halfToFloat(static_cast<uint16_t>(curvature.halves[i] & 0xFFFFU));
        result[(2 * i) + 1] = halfToFloat(static_cast<uint16_t>(curvature.halves[i] >> 16U));
    }
    return result;
}

std::array<uint16_t, 4> quantizeWeights(const float4& weights) {
    std::array<float, 4> clean{};
    float sum = 0.0F;
    for (size_t i = 0; i < 4; ++i) {
        const float weight = weights[i];
        clean[i] = weight > 0.0F && std::isfinite(weight) ? weight : 0.0F;
        sum += clean[i];
    }
    if (!(sum > 0.0F) || !std::isfinite(sum)) {
        return {static_cast<uint16_t>(kWeightScale), 0, 0, 0};
    }
    std::array<int32_t, 4> quantized{};
    int32_t total = 0;
    for (size_t i = 0; i < 4; ++i) {
        quantized[i] = static_cast<int32_t>(std::lround(clean[i] / sum * static_cast<float>(kWeightScale)));
        total += quantized[i];
    }
    // Rounding leaves the total within a few codes of 65535; the largest weight absorbs the difference, which moves
    // it least in relative terms.
    const auto largest = static_cast<size_t>(std::distance(quantized.begin(), std::ranges::max_element(quantized)));
    quantized[largest] += kWeightScale - total;
    std::array<uint16_t, 4> result{};
    for (size_t i = 0; i < 4; ++i) {
        result[i] = static_cast<uint16_t>(quantized[i]);
    }
    return result;
}

Result<CookedPrimitive> cookPrimitive(const SourcePrimitive& source) {
    const size_t vertexCount = source.positions.size();
    const bool hasNormals = !source.normals.empty();
    const bool hasUvs = !source.uvs.empty();
    const bool skinned = !source.joints.empty();
    if ((hasNormals && source.normals.size() != vertexCount) || (hasUvs && source.uvs.size() != vertexCount) ||
        (skinned && (source.joints.size() != vertexCount || source.weights.size() != vertexCount))) {
        return makeError("vertex attributes have different lengths ({} positions)", vertexCount);
    }
    if (source.indices.size() % 3 != 0) {
        return makeError("{} indices aren't whole triangles", source.indices.size());
    }
    if (vertexCount > std::numeric_limits<uint32_t>::max()) {
        return makeError("{} vertices don't fit 32-bit indices", vertexCount);
    }
    for (const uint32_t index : source.indices) {
        if (index >= vertexCount) {
            return makeError("index {} reaches past the {} vertices", index, vertexCount);
        }
    }
    for (const float3& position : source.positions) {
        if (!isFinite(position)) {
            return makeError("a vertex position isn't finite");
        }
    }

    CookedPrimitive cooked;

    // 1. Per-corner vertices, without degenerate triangles.
    std::vector<Corner> corners;
    corners.reserve(source.indices.size());
    for (size_t first = 0; first < source.indices.size(); first += 3) {
        const std::array<uint32_t, 3> triangle = {source.indices[first], source.indices[first + 1],
                                                  source.indices[first + 2]};
        const float3& p0 = source.positions[triangle[0]];
        const float3& p1 = source.positions[triangle[1]];
        const float3& p2 = source.positions[triangle[2]];
        // In double precision, so huge or tiny coordinates can't overflow or underflow the area test.
        const double ax = double{p1.x} - p0.x;
        const double ay = double{p1.y} - p0.y;
        const double az = double{p1.z} - p0.z;
        const double bx = double{p2.x} - p0.x;
        const double by = double{p2.y} - p0.y;
        const double bz = double{p2.z} - p0.z;
        const double cx = (ay * bz) - (az * by);
        const double cy = (az * bx) - (ax * bz);
        const double cz = (ax * by) - (ay * bx);
        const double area2 = std::sqrt((cx * cx) + (cy * cy) + (cz * cz));
        if (triangle[0] == triangle[1] || triangle[1] == triangle[2] || triangle[0] == triangle[2] || area2 == 0.0) {
            ++cooked.droppedTriangles;
            continue;
        }
        const float3 faceNormal{static_cast<float>(cx / area2), static_cast<float>(cy / area2),
                                static_cast<float>(cz / area2)};
        for (const uint32_t index : triangle) {
            Corner corner;
            corner.position = source.positions[index];
            corner.normal = faceNormal;
            if (hasNormals) {
                const float3 normal = source.normals[index];
                const float normalLength = length(normal);
                if (normalLength > 0.0F && std::isfinite(normalLength)) {
                    corner.normal = normal / normalLength;
                } else {
                    ++cooked.replacedNormals;
                }
            }
            corner.uv = hasUvs ? source.uvs[index] : float2{0.0F, 0.0F};
            if (skinned) {
                corner.weights = quantizeWeights(source.weights[index]);
                for (size_t i = 0; i < 4; ++i) {
                    // A joint without weight is irrelevant; zeroing it lets otherwise equal corners weld.
                    corner.joints[i] = corner.weights[i] != 0 ? source.joints[index][i] : uint16_t{0};
                }
            }
            corners.push_back(corner);
        }
    }

    // 2. Tangents. Without UVs there's no texture space; any frame around the normal will do.
    if (hasUvs) {
        if (auto generated = generateTangents(corners); !generated) {
            return std::unexpected(generated.error());
        }
    }
    for (Corner& corner : corners) {
        float3 tangent = hasUvs ? corner.tangent.direction : float3{};
        tangent = tangent - (corner.normal * dot(corner.normal, tangent));
        const float tangentLength = length(tangent);
        if (tangentLength > 1e-6F && std::isfinite(tangentLength)) {
            corner.tangent.direction = tangent / tangentLength;
            corner.tangent.bitangentSign = corner.tangent.bitangentSign < 0.0F ? -1.0F : 1.0F;
        } else {
            if (hasUvs) {
                ++cooked.replacedTangents;
            }
            corner.tangent = Tangent{.direction = perpendicularUnit(corner.normal), .bitangentSign = 1.0F};
        }
    }

    // 3. Encode, then weld.
    std::vector<PackedVertex> packed(corners.size());
    for (size_t i = 0; i < corners.size(); ++i) {
        const Corner& corner = corners[i];
        packed[i] = PackedVertex{
            .position = {canonicalZero(corner.position.x), canonicalZero(corner.position.y),
                         canonicalZero(corner.position.z)},
            .attributes = {.normal = packNormal(corner.normal),
                           .tangent = packTangent(corner.tangent),
                           .uv = {canonicalZero(corner.uv.x), canonicalZero(corner.uv.y)}},
            .influences = {.joints = corner.joints, .weights = corner.weights},
        };
    }
    std::vector<uint32_t> indices(packed.size());
    size_t welded = meshopt_generateVertexRemap(indices.data(), nullptr, packed.size(), packed.data(), packed.size(),
                                                sizeof(PackedVertex));
    std::vector<PackedVertex> vertices(welded);
    meshopt_remapVertexBuffer(vertices.data(), packed.data(), packed.size(), sizeof(PackedVertex), indices.data());
    // With no index buffer, corner i's remap entry is its index into the welded vertices.

    // 4. Ordering. Vertex-cache order groups triangles that share vertices; vertex-fetch order then lays vertices
    // out in first-use order, which is the locality that BLAS builds and hit shading benefit from.
    // Source: Kapoulkine, meshoptimizer 1.3, "Vertex cache optimization" and "Vertex fetch optimization".
    meshopt_optimizeVertexCache(indices.data(), indices.data(), indices.size(), welded);
    welded = meshopt_optimizeVertexFetch(vertices.data(), indices.data(), indices.size(), vertices.data(), welded,
                                         sizeof(PackedVertex));
    vertices.resize(welded);

    cooked.indices = std::move(indices);
    cooked.positions.reserve(vertices.size());
    cooked.attributes.reserve(vertices.size());
    if (skinned) {
        cooked.skinInfluences.reserve(vertices.size());
    }
    for (const PackedVertex& vertex : vertices) {
        cooked.positions.push_back(vertex.position);
        cooked.attributes.push_back(vertex.attributes);
        if (skinned) {
            cooked.skinInfluences.push_back(vertex.influences);
        }
    }
    cooked.curvatures = skinned ? std::vector<scene::VertexCurvature>(cooked.positions.size())
                                : vertexCurvatures(cooked.positions, cooked.attributes, cooked.indices);
    if (!cooked.positions.empty()) {
        cooked.bounds = {.min = cooked.positions.front(), .max = cooked.positions.front()};
        for (const float3& position : cooked.positions) {
            cooked.bounds.min = min(cooked.bounds.min, position);
            cooked.bounds.max = max(cooked.bounds.max, position);
        }
    }
    return cooked;
}

} // namespace vcpt::tools
