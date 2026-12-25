// The scene as shaders see it: the shared structs (shared/Scene.h is declared here, once), hit reconstruction, texture
// sampling with ray-cone LOD, the alpha decision, and the primary hit record. Follows the plan's "Guarding the math":
// interpolated normals are renormalized, the tangent frame is rebuilt orthonormal, and every division is guarded.

#define VCPT_SCENE_MODULE
#include "shared/Scene.h"

import core.Bindless;
import core.Hash;
import core.Packing;
import core.Spectral;

// The smallest |cos| the ray-cone LOD divides by: grazing hits get a large but finite LOD.
static const float kMinConeCosine = 1e-4;

// The cone width that reads mip 0: the reference mode's, which filters no texture (invariant 9).
static const float kMipZero = 0.0;

float3 transformPoint(float3x4 objectToWorld, float3 position) {
    return mul(objectToWorld, float4(position, 1.0));
}

float3 transformDirection(float3x4 objectToWorld, float3 direction) {
    return mul(objectToWorld, float4(direction, 0.0));
}

// Normals transform with the cofactor matrix of the 3x3 part, the inverse transpose scaled by the determinant: exact
// for non-uniform scale, and no inverse needed. Its columns are the cross products of the transform's columns.
// Source: Lengyel, "Foundations of Game Engine Development, Volume 1: Mathematics" (2016), chapter 3, "Normal
// Vectors" (the adjugate transform).
float3 transformNormal(float3x4 objectToWorld, float3 normal) {
    const float3 c0 = float3(objectToWorld[0][0], objectToWorld[1][0], objectToWorld[2][0]);
    const float3 c1 = float3(objectToWorld[0][1], objectToWorld[1][1], objectToWorld[2][1]);
    const float3 c2 = float3(objectToWorld[0][2], objectToWorld[1][2], objectToWorld[2][2]);
    return cross(c1, c2) * normal.x + cross(c2, c0) * normal.y + cross(c0, c1) * normal.z;
}

// -1 for a transform that mirrors (negative determinant), which flips the tangent frame's handedness.
float transformHandedness(float3x4 objectToWorld) {
    const float3 c0 = float3(objectToWorld[0][0], objectToWorld[1][0], objectToWorld[2][0]);
    const float3 c1 = float3(objectToWorld[0][1], objectToWorld[1][1], objectToWorld[2][1]);
    const float3 c2 = float3(objectToWorld[0][2], objectToWorld[1][2], objectToWorld[2][2]);
    return dot(cross(c0, c1), c2) < 0.0 ? -1.0 : 1.0;
}

float3 safeNormalize(float3 v, float3 fallback) {
    const float lengthSquared = dot(v, v);
    return lengthSquared > 1e-30 && isfinite(lengthSquared) ? v * rsqrt(lengthSquared) : fallback;
}

// A unit vector perpendicular to `normal`.
// Source: Duff, Burgess, Christensen, Hery, Kensler, Liani and Villemin, "Building an Orthonormal Basis, Revisited",
// JCGT 6(1), 2017, listing 3.
float3 perpendicularUnit(float3 normal) {
    const float sign = normal.z >= 0.0 ? 1.0 : -1.0;
    const float a = -1.0 / (sign + normal.z);
    const float b = normal.x * normal.y * a;
    return float3(1.0 + sign * normal.x * normal.x * a, sign * b, -sign * normal.x);
}

// A line's direction in the plane across `normal`, an anisotropic lobe's x axis, as 8 bits of its angle from
// perpendicularUnit (0 to π, both ways alike), and back by the normal as packNormal stores it. The angle is from the
// stored normal's perpendicular too: perpendicularUnit jumps where the normal's z changes sign, as packing can make it.
uint packLineAngle(float3 unpackedNormal, float3 tangent) {
    const float3 normal = unpackNormal(packNormal(unpackedNormal));
    const float3 x = perpendicularUnit(normal);
    const float turns = frac(atan2(dot(tangent, cross(normal, x)), dot(tangent, x)) / 3.14159265);
    return uint(round(turns * 256.0)) & 0xFFu;
}

float3 unpackLineAngle(float3 storedNormal, uint packed) {
    const float angle = float(packed) * (3.14159265 / 256.0);
    const float3 x = perpendicularUnit(storedNormal);
    return cos(angle) * x + sin(angle) * cross(storedNormal, x);
}

// A hit on a triangle, in world space.
struct SurfaceHit {
    float3 position;
    float3 geometricNormal; // from the winding: counterclockwise is the front
    float3 vertexNormal;    // interpolated and renormalized, before any normal map
    float3 tangent;         // orthonormal to vertexNormal
    float bitangentSign;    // bitangent = bitangentSign * cross(vertexNormal, tangent)
    float2 uv;
    float uvArea;    // the triangle's area in UV space
    float worldArea; // and in world space: the two ray cones compare
    uint material;
    // The triangle's corners and their unit vertex normals in world space, and the hit's barycentric weights: the
    // terminator offset's inputs (terminatorOffsetPoint).
    float3 corners[3];
    float3 cornerNormals[3];
    float3 weights;
    float2 uvEdge1; // the triangle's UV edges, corner 0 to 1 and 0 to 2
    float2 uvEdge2;
    // The UV's change to the next pixel in x and in y, for anisotropic filtering at primary hits (setPixelFootprint);
    // both zero elsewhere: textures then take the ray cone's isotropic LOD.
    float2 uvDx;
    float2 uvDy;
};

SurfaceHit reconstructSurface(GpuGeometry geometry, float3x4 objectToWorld, uint primitive, float2 barycentrics) {
    const uint3 corners = uint3(geometry.indices[primitive * 3], geometry.indices[primitive * 3 + 1],
                                geometry.indices[primitive * 3 + 2]);
    const float3 weights = float3(1.0 - barycentrics.x - barycentrics.y, barycentrics.x, barycentrics.y);
    const float3 p0 = transformPoint(objectToWorld, geometry.positions[corners.x]);
    const float3 p1 = transformPoint(objectToWorld, geometry.positions[corners.y]);
    const float3 p2 = transformPoint(objectToWorld, geometry.positions[corners.z]);
    const GpuVertexAttributes a0 = geometry.attributes[corners.x];
    const GpuVertexAttributes a1 = geometry.attributes[corners.y];
    const GpuVertexAttributes a2 = geometry.attributes[corners.z];

    SurfaceHit hit;
    hit.position = weights.x * p0 + weights.y * p1 + weights.z * p2;
    const float3 edgeCross = cross(p1 - p0, p2 - p0);
    hit.worldArea = 0.5 * length(edgeCross);
    hit.geometricNormal = safeNormalize(edgeCross, float3(0.0, 0.0, 1.0));

    hit.uv = weights.x * a0.uv + weights.y * a1.uv + weights.z * a2.uv;
    const float2 uvEdge1 = a1.uv - a0.uv;
    const float2 uvEdge2 = a2.uv - a0.uv;
    hit.uvArea = 0.5 * abs(uvEdge1.x * uvEdge2.y - uvEdge1.y * uvEdge2.x);
    hit.uvEdge1 = uvEdge1;
    hit.uvEdge2 = uvEdge2;
    hit.uvDx = float2(0.0);
    hit.uvDy = float2(0.0);

    const float3 objectNormal = weights.x * unpackNormal(a0.normal) + weights.y * unpackNormal(a1.normal) +
                                weights.z * unpackNormal(a2.normal);
    hit.vertexNormal = safeNormalize(transformNormal(objectToWorld, objectNormal), hit.geometricNormal);

    const float4 t0 = unpackTangent(a0.tangent);
    const float3 objectTangent =
        weights.x * t0.xyz + weights.y * unpackTangent(a1.tangent).xyz + weights.z * unpackTangent(a2.tangent).xyz;
    // Gram-Schmidt against the normal; a tangent that vanishes gets any perpendicular direction.
    const float3 worldTangent = transformDirection(objectToWorld, objectTangent);
    hit.tangent = safeNormalize(worldTangent - hit.vertexNormal * dot(hit.vertexNormal, worldTangent),
                                perpendicularUnit(hit.vertexNormal));
    hit.bitangentSign = t0.w * transformHandedness(objectToWorld);
    hit.material = geometry.material;
    hit.corners[0] = p0;
    hit.corners[1] = p1;
    hit.corners[2] = p2;
    hit.cornerNormals[0] = safeNormalize(transformNormal(objectToWorld, unpackNormal(a0.normal)), hit.geometricNormal);
    hit.cornerNormals[1] = safeNormalize(transformNormal(objectToWorld, unpackNormal(a1.normal)), hit.geometricNormal);
    hit.cornerNormals[2] = safeNormalize(transformNormal(objectToWorld, unpackNormal(a2.normal)), hit.geometricNormal);
    hit.weights = weights;
    return hit;
}

// The surface's curvature at a hit as the quadratic form (e, f, g) of the world tangent frame (u, v): e = u · K u,
// f = u · K v, g = v · K v, with K the normal's change along a step on the surface (dn = K dp), so positive where the
// surface bends away from its normal (convex seen from the front). From the geometry's per-vertex tensors (decision
// 0158), blended by the hit's barycentric `weights`; false where it has none. A tensor in object space reaches world
// space through the cofactor C of the instance's linear part M (transformNormal's matrix): the world normal is C n over
// its length, so a world step u, which is M⁻¹u = Cᵀu / det in object space, turns it by C K Cᵀu / (det · |C n|), and
// |C n| = |det| / |Mᵀ n_w| for the unit world normal n_w. Exact under any affine transform, mirrored ones included.
// Source: the per-vertex tensors of Rusinkiewicz, "Estimating Curvatures and Their Derivatives on Triangle Meshes",
// 3DPVT 2004, section 4; the transform is the chain rule on n_w = C n / |C n|.
bool vertexCurvatureForm(GpuGeometry geometry, float3x4 objectToWorld, uint primitive, float3 weights,
                         float3 worldNormal, float3 u, float3 v, out float3 form) {
    form = float3(0.0);
    if (geometry.curvatures == nullptr) {
        return false;
    }
    // Blended (xx, xy, xz) and (yy, yz, zz).
    float3 upper = float3(0.0);
    float3 lower = float3(0.0);
    [ForceUnroll]
    for (uint i = 0; i < 3; ++i) {
        const GpuVertexCurvature corner = geometry.curvatures[geometry.indices[primitive * 3 + i]];
        const float2 xxXy = unpackTwoHalves(corner.xxXy);
        const float2 xzYy = unpackTwoHalves(corner.xzYy);
        const float2 yzZz = unpackTwoHalves(corner.yzZz);
        upper += weights[i] * float3(xxXy, xzYy.x);
        lower += weights[i] * float3(xzYy.y, yzZz);
    }
    const float3x3 tensor = float3x3(upper.x, upper.y, upper.z, upper.y, lower.x, lower.y, upper.z, lower.y, lower.z);
    const float3 c0 = float3(objectToWorld[0][0], objectToWorld[1][0], objectToWorld[2][0]);
    const float3 c1 = float3(objectToWorld[0][1], objectToWorld[1][1], objectToWorld[2][1]);
    const float3 c2 = float3(objectToWorld[0][2], objectToWorld[1][2], objectToWorld[2][2]);
    const float3 r0 = cross(c1, c2);
    const float3 r1 = cross(c2, c0);
    const float3 r2 = cross(c0, c1);
    const float det = dot(r2, c2);
    if (!(abs(det) > 1e-30)) {
        return false;
    }
    const float3 uObject = float3(dot(r0, u), dot(r1, u), dot(r2, u)); // Cᵀu
    const float3 vObject = float3(dot(r0, v), dot(r1, v), dot(r2, v));
    const float normalScale = length(float3(dot(c0, worldNormal), dot(c1, worldNormal), dot(c2, worldNormal)));
    const float3 ku = mul(tensor, uObject);
    form = float3(dot(uObject, ku), dot(vObject, ku), dot(vObject, mul(tensor, vObject))) *
           (normalScale / (det * abs(det)));
    return true;
}

// The triangle's own second fundamental form (e, f, g) in the face's frame (u, v), fitted to its three edges
// (Rusinkiewicz 2004, section 3); 0 for a degenerate triangle.
float3 triangleCurvatureForm(SurfaceHit surface, float3 u, float3 v) {
    // Per edge, with the edge (a, b) and the normals' turn (du, dv) in the face's (u, v): e a + f b = du and
    // f a + g b = dv. The normal equations' matrix is [[aa, ab, 0], [ab, aa + bb, ab], [0, ab, bb]].
    float aa = 0.0;
    float ab = 0.0;
    float bb = 0.0;
    float3 rhs = float3(0.0);
    [ForceUnroll]
    for (uint i = 0; i < 3; ++i) {
        const uint j = (i + 1) % 3;
        const float3 edge = surface.corners[j] - surface.corners[i];
        const float3 turn = surface.cornerNormals[j] - surface.cornerNormals[i];
        const float a = dot(edge, u);
        const float b = dot(edge, v);
        const float du = dot(turn, u);
        const float dv = dot(turn, v);
        aa += a * a;
        ab += a * b;
        bb += b * b;
        rhs += float3(a * du, b * du + a * dv, b * dv);
    }
    const float sum = aa + bb;
    const float det = sum * (aa * bb - ab * ab);
    if (!(det > 1e-9 * sum * sum * sum)) {
        return float3(0.0); // a degenerate triangle
    }
    // Cramer's rule through the columns' cross products (the matrix is symmetric).
    const float3 c0 = float3(aa, ab, 0.0);
    const float3 c1 = float3(ab, sum, ab);
    const float3 c2 = float3(0.0, ab, bb);
    return float3(dot(cross(c1, c2), rhs), dot(cross(c2, c0), rhs), dot(cross(c0, c1), rhs)) / det;
}

// Where shadow rays leave a hit on a coarse mesh shaded with vertex normals (plan: Shadow terminator, decision 0028):
// the point on the smooth surface those normals imply. P is projected onto each corner's tangent plane where it lies
// below that plane, and the three projections are blended with the barycentrics; concave corners leave it on the
// triangle. `side` is 1 seen from the front and -1 from the back (a double-sided material), which flips the normals.
// The chapter's listing computes P + sum of w_i (P - A_i - min(0, (P - A_i) . n_i) n_i), whose P - A_i terms sum to
// zero: the form below leaves them out, so nothing cancels.
// Source: Hanika, "Hacking the Shadow Terminator", Ray Tracing Gems II (2021), chapter 4, listing 4-1 (after Keller et
// al., "The Iray Light Transport Simulation and Rendering System", 2017, arXiv:1705.01263).
float3 terminatorOffsetPoint(SurfaceHit hit, float side) {
    float3 offset = float3(0.0);
    [ForceUnroll]
    for (uint i = 0; i < 3; ++i) {
        const float3 normal = side * hit.cornerNormals[i];
        offset -= hit.weights[i] * min(0.0, dot(hit.position - hit.corners[i], normal)) * normal;
    }
    return hit.position + offset;
}

// How much of the terminator offset a ray in `direction` (unit, leaving the surface) takes, 0 to 1: all of it at and
// below the geometric surface's horizon, none once the direction is more than `cutoff` (a cosine) above it, with a
// smooth transition. Only rays grazing the triangle can be blocked by its neighbors because of the facets, so the
// offset, which moves shadow boundaries cast by other objects a little, stays away from every other ray. `shading` is
// the interpolated vertex normal and `geometric` the triangle's, both on the side the ray leaves. Cutoff 0: none.
// Source: Blender Cycles, intern/cycles/kernel/light/sample.h, shadow_ray_offset (Apache 2.0; its default cutoff 0.1,
// the "Shadow Terminator Geometry Offset" object setting).
float terminatorOffsetAmount(float3 shading, float3 geometric, float3 direction, float cutoff) {
    if (!(cutoff > 0.0)) {
        return 0.0;
    }
    const float nl = abs(dot(shading, direction));
    const float ngl = dot(geometric, direction);
    return nl < cutoff ? saturate(2.0 - (ngl + nl) / cutoff) : saturate(1.0 - ngl / cutoff);
}

uint2 textureSize(uint slot) {
    uint width;
    uint height;
    uint levels;
    gTextures[NonUniformResourceIndex(slot)].GetDimensions(0, width, height, levels);
    return uint2(width, height);
}

float4 sampleTexture(uint slot, float2 uv, float lod) {
    return gTextures[NonUniformResourceIndex(slot)].SampleLevel(gSamplers[kLinearRepeatSampler], uv, lod);
}

// A primary hit's UV gradients from ray differentials: the rays through the next pixel in x and in y (`directionDx`,
// `directionDy`, from `origin`, any length) meet the hit triangle's plane, and their offsets from the hit, expressed in
// the triangle's edges, give the UV's change per pixel. With them, textures filter anisotropically in hardware
// (SampleGrad): a surface seen at a glancing angle keeps its detail across the footprint's short axis, where the
// isotropic ray cone blurs it to the long axis's mip (decision 0062). A ray parallel to the plane leaves the gradients
// zero (the cone's LOD then).
// Source: Igehy, "Tracing Ray Differentials", SIGGRAPH 1999 (differentials transferred to the hit's plane);
// Akenine-Möller et al., "Improved Shader and Texture Level of Detail Using Ray Cones", JCGT 10(1), 2021 (hardware
// anisotropic filtering from per-pixel gradients in a ray tracer).
void setPixelFootprint(inout SurfaceHit hit, float3 origin, float3 directionDx, float3 directionDy) {
    const float3 e1 = hit.corners[1] - hit.corners[0];
    const float3 e2 = hit.corners[2] - hit.corners[0];
    const float d00 = dot(e1, e1);
    const float d01 = dot(e1, e2);
    const float d11 = dot(e2, e2);
    const float denominator = d00 * d11 - d01 * d01;
    if (!(abs(denominator) > 0.0)) {
        return;
    }
    const float3 directions[2] = {directionDx, directionDy};
    float2 gradients[2] = {float2(0.0), float2(0.0)};
    for (uint i = 0; i < 2; ++i) {
        const float facing = dot(directions[i], hit.geometricNormal);
        if (!(abs(facing) > 1e-8)) {
            return;
        }
        const float t = dot(hit.position - origin, hit.geometricNormal) / facing;
        if (!(t > 0.0) || isinf(t)) {
            return;
        }
        const float3 offset = origin + t * directions[i] - hit.position;
        const float d20 = dot(offset, e1);
        const float d21 = dot(offset, e2);
        const float b1 = (d11 * d20 - d01 * d21) / denominator;
        const float b2 = (d00 * d21 - d01 * d20) / denominator;
        gradients[i] = b1 * hit.uvEdge1 + b2 * hit.uvEdge2;
    }
    if (all(isfinite(gradients[0])) && all(isfinite(gradients[1]))) {
        hit.uvDx = gradients[0];
        hit.uvDy = gradients[1];
    }
}

// A material texture at a hit: anisotropically through the hit's UV gradients when it has them (primary hits),
// otherwise at the ray cone's LOD.
float4 sampleHitTexture(uint slot, SurfaceHit hit, float coneWidth, float3 rayDirection) {
    if (any(hit.uvDx != 0.0) || any(hit.uvDy != 0.0)) {
        return gTextures[NonUniformResourceIndex(slot)].SampleGrad(gSamplers[kAnisotropicRepeatSampler], hit.uv,
                                                                   hit.uvDx, hit.uvDy);
    }
    return sampleTexture(slot, hit.uv, textureLod(slot, hit, coneWidth, rayDirection));
}

// The mip level a ray cone of width `coneWidth` at the hit covers: lambda = delta + log2(W) - log2|n . d|, with
// delta = 1/2 log2(t_a / p_a) comparing the triangle's texel area with its world area.
// Source: Akenine-Möller, Nilsson, Andersson, Barré-Brisebois, Toth and Karras, "Texture Level of Detail Strategies
// for Real-Time Ray Tracing", Ray Tracing Gems (2019), chapter 20, "Ray Cones".
float textureLod(uint slot, SurfaceHit hit, float coneWidth, float3 rayDirection) {
    if (coneWidth <= kMipZero) {
        return 0.0;
    }
    const uint2 size = textureSize(slot);
    const float texelArea = hit.uvArea * float(size.x) * float(size.y);
    const float delta = 0.5 * log2(max(texelArea, 1e-30) / max(hit.worldArea, 1e-30));
    const float cosine = max(abs(dot(rayDirection, hit.geometricNormal)), kMinConeCosine);
    return delta + log2(max(coneWidth, 1e-30)) - log2(cosine);
}

// Whether both sides of a material shade and emit (glTF's doubleSided).
bool isDoubleSided(GpuMaterial material) {
    return (material.flags & VCPT_MATERIAL_DOUBLE_SIDED) != 0;
}

// A material's alpha mode, VCPT_ALPHA_*.
uint alphaMode(GpuMaterial material) {
    return (material.flags >> VCPT_MATERIAL_ALPHA_MODE_SHIFT) & VCPT_MATERIAL_ALPHA_MODE_MASK;
}

// Base color and alpha: the factor times the texture, sampled at the cone's LOD.
float4 baseColor(GpuMaterial material, SurfaceHit hit, float coneWidth, float3 rayDirection) {
    float4 color = material.baseColorFactor;
    if (material.baseColorTexture != 0) {
        color *= sampleHitTexture(material.baseColorTexture, hit, coneWidth, rayDirection);
    }
    return color;
}

// Solid glass's filter at each crossing of its surface (M10 step 7): the square root of the base color factor, so
// light that enters and leaves a closed object is tinted by the base color once, as Cycles' Principled BSDF tints its
// thick (not thin-walled) transmission; reflection stays untinted. Thin glass tints by the base color itself
// (core.Trace's paneCrossing), as Cycles' thin wall does. The cooker warns that a solid glass's base color texture is
// ignored.
// Source: Blender Cycles, kernel/svm/closure.h (the Principled BSDF's transmission tint, sqrt(base_color)).
float3 glassCrossingTint(GpuMaterial material) {
    return sqrt(saturate(material.baseColorFactor.rgb));
}

// A path outside solid glass, where a path tracks the glass material it is inside (passes.Reference, the indirect paths).
static const uint kOutsideGlass = 0xFFFFFFFFu;

// Beer-Lambert's transmittance over `distance` meters inside solid glass: exp(-sigma distance) per channel, sigma
// from KHR_materials_volume's attenuation (GpuMaterial::sheenOrAbsorption, which solid glass holds its sigma in); 1 for
// clear glass.
// Source: Khronos, KHR_materials_volume, "Attenuation".
float3 glassAbsorption(GpuMaterial material, float distance) {
    return exp(-material.sheenOrAbsorption * max(distance, 0.0));
}

// Solid glass's dispersion as KHR_materials_dispersion gives it, 20 / V (GpuMaterial::sheenRoughnessOrDispersion,
// where solid glass holds it); 0 for any other material.
float glassDispersion(GpuMaterial material) {
    return (material.flags & VCPT_MATERIAL_GLASS) != 0 ? material.sheenRoughnessOrDispersion : 0.0;
}

// The IOR a path meets at this material: at its wavelength for dispersive glass (M10 step 7, core.Spectral), else the
// material's own (a path that never met dispersive glass has wavelength 0 and follows the d line's IOR).
float glassIor(GpuMaterial material, float wavelength) {
    return dispersedIor(material.ior, glassDispersion(material), wavelength);
}

// Metallic and roughness: the factors times the texture (cooked as BC5: R metallic, G roughness), at the cone's
// LOD.
float2 metallicRoughness(GpuMaterial material, SurfaceHit hit, float coneWidth, float3 rayDirection) {
    float2 value = float2(material.metallicFactor, material.roughnessFactor);
    if (material.metallicRoughnessTexture != 0) {
        value *= sampleHitTexture(material.metallicRoughnessTexture, hit, coneWidth, rayDirection).rg;
    }
    return value;
}

// The direction a hit's specular lobes stretch along, in the tangent frame (xy, unit), and the strength (z, 0 to 1; 0
// without anisotropy): the factors' rotation applied to the texture's direction, their strength times its length.
// Source: Khronos, KHR_materials_anisotropy, "Anisotropy" (the cooked texture holds its red and green direction times
// its blue strength, which mips average as the vector they stand for).
float3 materialAnisotropy(GpuMaterial material, SurfaceHit hit, float coneWidth, float3 rayDirection) {
    if (material.layers == nullptr) {
        return float3(1.0, 0.0, 0.0);
    }
    const GpuMaterialLayers layers = *material.layers;
    if (layers.anisotropyTexture == 0 || !(layers.anisotropyStrength > 0.0)) {
        return float3(layers.anisotropyDirection, layers.anisotropyStrength);
    }
    const float2 stretch = sampleHitTexture(layers.anisotropyTexture, hit, coneWidth, rayDirection).rg * 2.0 - 1.0;
    const float strength = length(stretch);
    if (!(strength > 1.0 / 255.0)) { // BC5's zero is half a step off
        return float3(layers.anisotropyDirection, 0.0);
    }
    const float2 u = stretch / strength;
    const float2 r = layers.anisotropyDirection;
    return float3(u.x * r.x - u.y * r.y, u.x * r.y + u.y * r.x, saturate(strength) * layers.anisotropyStrength);
}

// GGX's alpha along the direction a lobe of `alpha` stretches: KHR_materials_anisotropy's mix(alpha, 1, strength^2).
float stretchedAlpha(float alpha, float strength) {
    return lerp(alpha, 1.0, strength * strength);
}

// A tangent-frame direction (materialAnisotropy's xy) in world space, for shadingFrame's tangent: the stretched lobe's x.
float3 stretchTangent(SurfaceHit hit, float2 direction) {
    return hit.tangent * direction.x + hit.bitangentSign * cross(hit.vertexNormal, hit.tangent) * direction.y;
}

// The shading normal: the normal map's tangent-space normal, scaled per glTF's normalTexture.scale, through the
// tangent frame. Without a normal map, the interpolated vertex normal.
float3 shadingNormal(GpuMaterial material, SurfaceHit hit, float coneWidth, float3 rayDirection) {
    if (material.normalTexture == 0) {
        return hit.vertexNormal;
    }
    return mappedNormal(material.normalTexture, material.normalScale, hit, coneWidth, rayDirection);
}

// A normal map's normal at the hit, in world space about the vertex normal, on the front's side.
float3 mappedNormal(uint texture, float scale, SurfaceHit hit, float coneWidth, float3 rayDirection) {
    // BC5 holds x and y mapped to [0, 1]; z is reconstructed (M2 design note, texture cooking).
    const float2 xy =
        (sampleHitTexture(texture, hit, coneWidth, rayDirection).xy * 2.0 - 1.0) * scale;
    const float z = sqrt(saturate(1.0 - dot(xy, xy)));
    const float3 bitangent = hit.bitangentSign * cross(hit.vertexNormal, hit.tangent);
    return safeNormalize(hit.tangent * xy.x + bitangent * xy.y + hit.vertexNormal * z, hit.vertexNormal);
}

// Whether some of the material's clear coat may be smooth, without reading its textures.
bool maySmoothCoat(GpuMaterial material) {
    return (material.flags & VCPT_MATERIAL_SMOOTH_COAT) != 0;
}

// A hit's clear coat: its weight (0: none), roughness and normal, the coat's own normal map's or the vertex normal's,
// on the front's side.
// Source: Khronos, KHR_materials_clearcoat, "Clearcoat".
struct CoatLayer {
    float weight;
    float roughness;
    float3 normal;
};

CoatLayer materialCoat(GpuMaterial material, SurfaceHit hit, float coneWidth, float3 rayDirection, SurfaceHit normalHit,
                       float normalCone) {
    CoatLayer coat;
    coat.weight = 0.0;
    coat.roughness = 0.0;
    coat.normal = hit.vertexNormal;
    if (material.layers == nullptr) {
        return coat;
    }
    const GpuMaterialLayers layers = *material.layers;
    coat.weight = layers.coatWeight;
    coat.roughness = layers.coatRoughness;
    if (!(coat.weight > 0.0)) {
        return coat;
    }
    if (layers.coatTexture != 0) {
        coat.weight *= sampleHitTexture(layers.coatTexture, hit, coneWidth, rayDirection).r;
    }
    if (layers.coatRoughnessTexture != 0) {
        coat.roughness *= sampleHitTexture(layers.coatRoughnessTexture, hit, coneWidth, rayDirection).g;
    }
    if (layers.coatNormalTexture != 0) {
        coat.normal = mappedNormal(layers.coatNormalTexture, layers.coatNormalScale, normalHit, normalCone, rayDirection);
    }
    return coat;
}

// How far the normals a normal map's texel averages at the hit's LOD spread: the cooker's s = sqrt(1 - r), r their mean
// length, filtered as the normal map is (the design notes, step 1; StandardBsdf's spreadNormals).
// 0 without a normal map, and at mip 0. The cooker measures the image as stored; glTF's normal scale multiplies the
// normals' x and y, and so, for the small slopes a mip's spread holds, about multiplies s (1 - r grows with the
// slopes' variance, as the square of the scale).
float normalSpread(GpuMaterial material, SurfaceHit hit, float coneWidth, float3 rayDirection) {
    if (material.normalSpreadTexture == 0) {
        return 0.0;
    }
    const float s = sampleHitTexture(material.normalSpreadTexture, hit, coneWidth, rayDirection).r;
    return saturate(s * abs(material.normalScale));
}

// The shading normal bent so the view direction's mirror reflection stays above the geometric surface (decision
// 0020). Interpolated and mapped normals lean away from the geometric normal; near silhouettes the view direction then
// falls below the shading normal's horizon, the BSDF reflects nothing there, and edges render black. If the
// reflection of wo about ns dips below a small threshold over the geometric plane, it's pulled up to the threshold
// along ng, and the normal becomes the halfway vector between wo and that reflection: wo is then above its horizon,
// and the mirror direction above the surface. Normals that already pass are unchanged, so flat geometry is untouched.
// ng must face wo (dot(wo, ng) > 0).
// Source: Keller et al., "The Iray Light Transport Simulation and Rendering System", 2017, arXiv:1705.01263 (bending
// shading normals so the perfect reflection stays above the tangent plane); the threshold, min(0.9 dot(wo, ng), 0.01),
// as Blender Cycles' ensure_valid_specular_reflection.
float3 adaptShadingNormal(float3 shadingNormal, float3 geometricNormal, float3 wo) {
    const float3 reflection = 2.0 * dot(wo, shadingNormal) * shadingNormal - wo;
    const float threshold = min(0.9 * dot(wo, geometricNormal), 0.01);
    const float height = dot(reflection, geometricNormal);
    if (height >= threshold) {
        return shadingNormal;
    }
    const float3 raised = safeNormalize(reflection + (threshold - height) * geometricNormal, geometricNormal);
    return safeNormalize(wo + raised, geometricNormal);
}

// The local shading frame the BSDF works in: z the shading normal, x the tangent made orthogonal to it. The reference
// and the real-time passes build it the same way.
struct ShadingFrame {
    float3 tangent;
    float3 bitangent;
    float3 normal;

    float3 toLocal(float3 v) {
        return float3(dot(v, tangent), dot(v, bitangent), dot(v, normal));
    }

    float3 toWorld(float3 v) {
        return tangent * v.x + bitangent * v.y + normal * v.z;
    }
};

ShadingFrame shadingFrame(float3 normal, float3 tangent) {
    ShadingFrame frame;
    frame.normal = normal;
    frame.tangent = safeNormalize(tangent - normal * dot(normal, tangent), perpendicularUnit(normal));
    frame.bitangent = cross(normal, frame.tangent);
    return frame;
}

// Whether a non-opaque candidate counts as a hit. Mask compares alpha with the cutoff; stochastic opacity treats alpha
// as the probability of a hit, decided with the candidate's hash (invariant 4), so a repeated candidate gets the same
// answer and traversal order can't change the image.
bool candidateIsOpaque(GpuMaterial material, SurfaceHit hit, float coneWidth, float3 rayDirection, uint raySeed,
                       uint instance, uint geometry, uint primitive) {
    if (alphaMode(material) == VCPT_ALPHA_OPAQUE) {
        return true;
    }
    const float alpha = baseColor(material, hit, coneWidth, rayDirection).a;
    if (alphaMode(material) == VCPT_ALPHA_MASK) {
        return alpha >= material.alphaCutoff;
    }
    return alpha > candidateHash(raySeed, instance, geometry, primitive);
}

// The 16-byte primary hit record (decision 0011), one uint4: x = instance (bits 0-23) | geometry within its mesh
// (bits 24-31), or all ones for a miss; y = primitive; z = barycentrics as two unorm16; w = linear view distance, its
// sign bit set where primary surface replacement replaced a mirror with this hit (core.Replacement; the distance is
// then the whole path's through the mirrors).
static const uint kMissRecord = 0xFFFFFFFFu;
static const uint kReplacedBit = 0x80000000u;

struct PrimaryHit {
    bool hit;
    uint instance;
    uint localGeometry;
    uint primitive;
    float2 barycentrics;
    float distance;
    bool replaced; // seen through mirrors (primary surface replacement): its view is in the replacement record
};

uint4 encodePrimaryHit(uint instance, uint localGeometry, uint primitive, float2 barycentrics, float distance) {
    return uint4((instance & 0xFFFFFFu) | (localGeometry << 24), primitive, packTwoUnorm16(barycentrics),
                 asuint(distance));
}

// A hit record marked as replacing a mirror.
uint4 markReplaced(uint4 record) {
    return uint4(record.xyz, record.w | kReplacedBit);
}

uint4 encodePrimaryMiss() {
    return uint4(kMissRecord, 0, 0, asuint(0.0));
}

PrimaryHit decodePrimaryHit(uint4 record) {
    PrimaryHit hit;
    hit.hit = record.x != kMissRecord;
    hit.instance = record.x & 0xFFFFFFu;
    hit.localGeometry = record.x >> 24;
    hit.primitive = record.y;
    hit.barycentrics = unpackTwoUnorm16(record.z);
    hit.distance = asfloat(record.w & ~kReplacedBit);
    hit.replaced = hit.hit && (record.w & kReplacedBit) != 0;
    return hit;
}
