// Lookups into the BSDF tables (shared/BsdfTables.h, decision 0014): linear interpolation in fp32 by hand, clamped at
// the ends of each axis. Hardware filtering would quantize the weights to about 8 bits.

import bsdf.Ggx;

#define VCPT_BSDF_TABLES_MODULE
#include "shared/BsdfTables.h"

// The position of `value` on an axis of `count` nodes from `low` to `high`: the lower node and the weight of the next.
struct AxisPosition {
    uint index;
    float weight;
};

AxisPosition axisPosition(float value, float low, float high, uint count) {
    const float x = saturate((value - low) / (high - low)) * float(count - 1);
    AxisPosition position;
    position.index = min(uint(x), count - 2);
    position.weight = x - float(position.index);
    return position;
}

// The roughness axis runs from r_min = √kMinAlpha to 1, so α = kMinAlpha is row 0 exactly and every row is a distinct
// α (shared/BsdfTables.h).
float minTableRoughness() {
    return sqrt(kMinAlpha);
}

// The table's perceptual-roughness coordinate for α: r = √α.
float roughnessFromAlpha(float alpha) {
    return sqrt(alpha);
}

// Row j's warp constant: c_j = max(α_j, muWarpMin), α_j = r_j² at r_j = r_min + j (1 − r_min) / (roughnessCount − 1).
float rowWarp(GpuBsdfTables tables, uint j) {
    const float rMin = minTableRoughness();
    const float r = rMin + float(j) * (1.0 - rMin) / float(tables.roughnessCount - 1);
    return max(r * r, tables.muWarpMin);
}

// The warped μ axis of a row with warp constant c (shared/BsdfTables.h): x = μ(1 + c) / (μ + c).
float axisFromMu(float mu, float c) {
    mu = saturate(mu);
    return mu * (1.0 + c) / (mu + c);
}

uint energyOffset(GpuBsdfTables tables) {
    return 0;
}

uint energyAverageOffset(GpuBsdfTables tables) {
    return tables.roughnessCount * tables.muCount;
}

uint fresnelAverageOffset(GpuBsdfTables tables) {
    return energyAverageOffset(tables) + tables.roughnessCount;
}

uint specularOffset(GpuBsdfTables tables) {
    return fresnelAverageOffset(tables) + tables.etaCount;
}

uint specularAverageOffset(GpuBsdfTables tables) {
    return specularOffset(tables) + tables.etaCount * tables.roughnessCount * tables.muCount;
}

// The glass tables (M10 step 2; shared/BsdfTables.h): side 0 seen from outside, side 1 from inside.
uint glassOffset(GpuBsdfTables tables, uint side) {
    return specularAverageOffset(tables) + tables.etaCount * tables.roughnessCount +
           side * tables.etaCount * tables.roughnessCount * tables.muCount;
}

uint glassAverageOffset(GpuBsdfTables tables, uint side) {
    return glassOffset(tables, 2) + side * tables.etaCount * tables.roughnessCount;
}

// The anisotropic energy table and its averages (M10 step 6; shared/BsdfTables.h).
uint anisotropyOffset(GpuBsdfTables tables) {
    return glassAverageOffset(tables, 2);
}

uint anisotropyAverageOffset(GpuBsdfTables tables) {
    return anisotropyOffset(tables) +
           VCPT_ANISOTROPY_ROUGHNESS * VCPT_ANISOTROPY_ROUGHNESS * VCPT_ANISOTROPY_PHI * VCPT_ANISOTROPY_MU;
}

// The sheen LTC table (decision 0192), after the generated tables.
uint sheenOffset(GpuBsdfTables tables) {
    return anisotropyAverageOffset(tables) + VCPT_ANISOTROPY_ROUGHNESS * VCPT_ANISOTROPY_ROUGHNESS;
}

// Directional albedo of single-scattering anisotropic GGX with F = 1, at w in the lobe's frame: linear on the table's
// four axes.
float tableEnergyAnisotropic(GpuBsdfTables tables, float3 w, float2 alpha) {
    const AxisPosition rx = axisPosition(roughnessFromAlpha(alpha.x), minTableRoughness(), 1.0, VCPT_ANISOTROPY_ROUGHNESS);
    const AxisPosition ry = axisPosition(roughnessFromAlpha(alpha.y), minTableRoughness(), 1.0, VCPT_ANISOTROPY_ROUGHNESS);
    // √|cos φ|; at the pole every azimuth holds the same value.
    const float sinTheta = length(w.xy);
    const float t = sinTheta > 0.0 ? sqrt(saturate(abs(w.x) / sinTheta)) : 1.0;
    const AxisPosition p = axisPosition(t, 0.0, 1.0, VCPT_ANISOTROPY_PHI);
    const AxisPosition x = axisPosition(sqrt(saturate(w.z)), 0.0, 1.0, VCPT_ANISOTROPY_MU);
    const uint view = p.index * VCPT_ANISOTROPY_MU + x.index;
    float rows[4];
    [ForceUnroll]
    for (uint i = 0; i < 4; ++i) {
        const uint row = (rx.index + (i >> 1)) * VCPT_ANISOTROPY_ROUGHNESS + ry.index + (i & 1u);
        const uint at = anisotropyOffset(tables) + row * VCPT_ANISOTROPY_PHI * VCPT_ANISOTROPY_MU + view;
        const uint next = at + VCPT_ANISOTROPY_MU;
        rows[i] = lerp(lerp(tables.data[at], tables.data[at + 1], x.weight),
                       lerp(tables.data[next], tables.data[next + 1], x.weight), p.weight);
    }
    return lerp(lerp(rows[0], rows[1], ry.weight), lerp(rows[2], rows[3], ry.weight), rx.weight);
}

float tableEnergyAnisotropicAverage(GpuBsdfTables tables, float2 alpha) {
    const AxisPosition rx = axisPosition(roughnessFromAlpha(alpha.x), minTableRoughness(), 1.0, VCPT_ANISOTROPY_ROUGHNESS);
    const AxisPosition ry = axisPosition(roughnessFromAlpha(alpha.y), minTableRoughness(), 1.0, VCPT_ANISOTROPY_ROUGHNESS);
    const uint row0 = anisotropyAverageOffset(tables) + rx.index * VCPT_ANISOTROPY_ROUGHNESS + ry.index;
    const uint row1 = row0 + VCPT_ANISOTROPY_ROUGHNESS;
    return lerp(lerp(tables.data[row0], tables.data[row0 + 1], ry.weight),
                lerp(tables.data[row1], tables.data[row1 + 1], ry.weight), rx.weight);
}

// ltc-sheen's (a, b, R) at cos θo = μ and sheen roughness α, bilinear on its uniform [0, 1] axes (as Cycles'
// lookup_table_read_2D).
float3 tableSheen(GpuBsdfTables tables, float mu, float alpha) {
    const uint count = VCPT_SHEEN_LTC_RESOLUTION;
    const AxisPosition r = axisPosition(alpha, 0.0, 1.0, count);
    const AxisPosition m = axisPosition(mu, 0.0, 1.0, count);
    const uint at = sheenOffset(tables) + 3 * (r.index * count + m.index);
    const uint next = at + 3 * count;
    const float3 v00 = float3(tables.data[at], tables.data[at + 1], tables.data[at + 2]);
    const float3 v01 = float3(tables.data[at + 3], tables.data[at + 4], tables.data[at + 5]);
    const float3 v10 = float3(tables.data[next], tables.data[next + 1], tables.data[next + 2]);
    const float3 v11 = float3(tables.data[next + 3], tables.data[next + 4], tables.data[next + 5]);
    return lerp(lerp(v00, v01, m.weight), lerp(v10, v11, m.weight), r.weight);
}

// Its R alone (the layer's albedo), and whether the table holds a lobe there (a and R at or over `minimum`, as bsdf.Sheen
// cuts it), from the same bilinear weights: what demodulation needs, in four reads of R and four of a.
float tableSheenAlbedo(GpuBsdfTables tables, float mu, float alpha, float minimum) {
    const uint count = VCPT_SHEEN_LTC_RESOLUTION;
    const AxisPosition r = axisPosition(alpha, 0.0, 1.0, count);
    const AxisPosition m = axisPosition(mu, 0.0, 1.0, count);
    const uint at = sheenOffset(tables) + 3 * (r.index * count + m.index);
    const uint next = at + 3 * count;
    const float2 low = lerp(float2(tables.data[at], tables.data[at + 2]), float2(tables.data[at + 3], tables.data[at + 5]),
                            m.weight);
    const float2 high = lerp(float2(tables.data[next], tables.data[next + 2]),
                             float2(tables.data[next + 3], tables.data[next + 5]), m.weight);
    const float2 aAndR = lerp(low, high, r.weight);
    return abs(aAndR.x) >= minimum && aAndR.y >= minimum ? aAndR.y : 0.0;
}

// Row j of an [r][x] block starting at `offset`, at μ: each row places μ on its axis with its own c_j, so the row
// averages stored beside it are exact integrals of what this returns.
float lookupRow(GpuBsdfTables tables, uint offset, uint j, float mu) {
    const AxisPosition x = axisPosition(axisFromMu(mu, rowWarp(tables, j)), 0.0, 1.0, tables.muCount);
    const uint at = offset + j * tables.muCount + x.index;
    return lerp(tables.data[at], tables.data[at + 1], x.weight);
}

// Between the two rows around r, at μ.
float lookup2(GpuBsdfTables tables, uint offset, AxisPosition r, float mu) {
    return lerp(lookupRow(tables, offset, r.index, mu), lookupRow(tables, offset, r.index + 1, mu), r.weight);
}

// Directional albedo of single-scattering GGX with F = 1.
float tableEnergy(GpuBsdfTables tables, float mu, float alpha) {
    return lookup2(tables, energyOffset(tables), axisPosition(roughnessFromAlpha(alpha), minTableRoughness(), 1.0, tables.roughnessCount),
                   mu);
}

float tableEnergyAverage(GpuBsdfTables tables, float alpha) {
    const AxisPosition r = axisPosition(roughnessFromAlpha(alpha), minTableRoughness(), 1.0, tables.roughnessCount);
    const uint at = energyAverageOffset(tables) + r.index;
    return lerp(tables.data[at], tables.data[at + 1], r.weight);
}

float tableFresnelAverage(GpuBsdfTables tables, float eta) {
    const AxisPosition e = axisPosition(eta, tables.etaMin, tables.etaMax, tables.etaCount);
    const uint at = fresnelAverageOffset(tables) + e.index;
    return lerp(tables.data[at], tables.data[at + 1], e.weight);
}

// Directional albedo of the compensated dielectric specular lobe (single scattering with exact Fresnel, plus its
// Kulla-Conty term), before the specular weight.
float tableSpecular(GpuBsdfTables tables, float mu, float alpha, float eta) {
    const AxisPosition r = axisPosition(roughnessFromAlpha(alpha), minTableRoughness(), 1.0, tables.roughnessCount);
    const AxisPosition e = axisPosition(eta, tables.etaMin, tables.etaMax, tables.etaCount);
    const uint slice = tables.roughnessCount * tables.muCount;
    const uint offset = specularOffset(tables) + e.index * slice;
    return lerp(lookup2(tables, offset, r, mu), lookup2(tables, offset + slice, r, mu), e.weight);
}

// The single-scattering rough dielectric's energy albedo (reflection and transmission, bsdf.Dielectric) at |cos θo| =
// μ, seen from outside (side 0, relative IOR η) or from inside (side 1, 1/η).
float tableGlass(GpuBsdfTables tables, float mu, float alpha, float eta, uint side) {
    const AxisPosition r = axisPosition(roughnessFromAlpha(alpha), minTableRoughness(), 1.0, tables.roughnessCount);
    const AxisPosition e = axisPosition(eta, tables.etaMin, tables.etaMax, tables.etaCount);
    const uint slice = tables.roughnessCount * tables.muCount;
    const uint offset = glassOffset(tables, side) + e.index * slice;
    return lerp(lookup2(tables, offset, r, mu), lookup2(tables, offset + slice, r, mu), e.weight);
}

float tableGlassAverage(GpuBsdfTables tables, float alpha, float eta, uint side) {
    const AxisPosition r = axisPosition(roughnessFromAlpha(alpha), minTableRoughness(), 1.0, tables.roughnessCount);
    const AxisPosition e = axisPosition(eta, tables.etaMin, tables.etaMax, tables.etaCount);
    const uint row0 = glassAverageOffset(tables, side) + e.index * tables.roughnessCount + r.index;
    const uint row1 = row0 + tables.roughnessCount;
    return lerp(lerp(tables.data[row0], tables.data[row0 + 1], r.weight),
                lerp(tables.data[row1], tables.data[row1 + 1], r.weight), e.weight);
}

float tableSpecularAverage(GpuBsdfTables tables, float alpha, float eta) {
    const AxisPosition r = axisPosition(roughnessFromAlpha(alpha), minTableRoughness(), 1.0, tables.roughnessCount);
    const AxisPosition e = axisPosition(eta, tables.etaMin, tables.etaMax, tables.etaCount);
    const uint row0 = specularAverageOffset(tables) + e.index * tables.roughnessCount + r.index;
    const uint row1 = row0 + tables.roughnessCount;
    return lerp(lerp(tables.data[row0], tables.data[row0 + 1], r.weight),
                lerp(tables.data[row1], tables.data[row1 + 1], r.weight), e.weight);
}
