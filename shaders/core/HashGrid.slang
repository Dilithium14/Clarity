// The radiance cache's hash grid (plan: Real-time frame pipeline, pass 9; the design notes,
// "The hash grid"; decision 0047): a surface point's cell key, the key's slot and fingerprint, and insert and find over
// a table of 32-bit fingerprints. core/HashGrid.h is the host's copy of every function here, and a GPU test compares
// the two.
//
// A cell is keyed by its quantized position at a level set by the distance to the camera, and by the octant of the
// surface's normal, so cells grow with distance and the two sides of a thin wall never share one. The table stores no
// keys: a second hash of the key, a 32-bit fingerprint, stands for it, with 0 meaning an empty slot. A key takes the
// first slot of its probe window that is empty or holds its fingerprint, by a 32-bit compare-exchange, so no 64-bit
// atomics are needed.
// Sources: Binder, Fricke and Keller, "Massively Parallel Path Space Filtering", MCQMC 2018, arXiv 1902.05942, §3.1 to
// 3.2 (the normal in the key, fingerprints in place of keys, a bounded linear probe that leaves a vertex unfiltered when
// it fails); NVIDIA's SHaRC 1.8.3, HashGridCommon.h (structure only, decision 0030: levels from the distance to the
// camera, cells 1/50 of it at the default scale, 3 normal sign bits in the key).

#include "shared/CacheConstants.h"

public static const uint kCacheProbeWindow = VCPT_CACHE_PROBE_WINDOW;
public static const uint kNoCacheEntry = VCPT_NO_CACHE_ENTRY;
public static const int kCacheMinLevel = VCPT_CACHE_MIN_LEVEL;
public static const int kCacheMaxLevel = VCPT_CACHE_MAX_LEVEL;
static const uint kCacheCoarseFlag = 1u << 16; // in CacheKey::levelAndOctant, above its level and octant
static const uint kCacheCoarseSeesCenterFlag = 1u << 17;
// A fine cell's caustic twin (decision 0176): the light its surface reflects that arrived through two smooth glass
// faces, kept apart from the cell's whole reflected light.
public static const uint kCacheCausticFlag = 1u << 18;
// With kCacheCausticFlag: the twin that holds light-only emitters' share apart (decision 0177), which only the camera's
// hit reads (decision 0175's rule).
public static const uint kCacheLightOnlyCausticFlag = 1u << 19;
public static const float kCacheOctantBias = VCPT_CACHE_OCTANT_BIAS;
// Quantized coordinates stay within ±2^30, so their conversion to int is defined (core/HashGrid.h's as well).
static const float kCacheCellLimit = 1073741824.0;

// A cell's logical key.
public struct CacheKey {
    public int3 cell;            // the position in cells of the key's level
    public uint levelAndOctant;  // (level - kCacheMinLevel) << 3 | the normal's octant
};

// The key's two hashes: its home slot (before masking by the capacity) and its fingerprint, never 0.
public struct CacheHashes {
    public uint slot;
    public uint fingerprint;
};

// floor(log2(distance)), clamped to the level range: read from the float's exponent, so the host copy computes the
// same level at every power of two. NaN takes the lowest level.
public int cacheLevel(float distance) {
    const float lowest = asfloat(uint(127 + kCacheMinLevel) << 23);
    const float highest = asfloat(uint(127 + kCacheMaxLevel) << 23);
    const float clamped = distance >= lowest ? min(distance, highest) : lowest;
    return int((asuint(clamped) >> 23) & 0xFFu) - 127;
}

// Cells per meter at a level: cellsPerDistance · 2^-level, exact in float (shared/CacheConstants.h says where
// cellsPerDistance comes from).
public float cacheCellScale(int level, float cellsPerDistance) {
    return cellsPerDistance * asfloat(uint(127 - level) << 23);
}

// A cell's width at a level, in meters.
public float cacheCellSize(int level, float cellsPerDistance) {
    return asfloat(uint(127 + level) << 23) / cellsPerDistance;
}

// The normal's octant: one bit per component above -kCacheOctantBias (x in bit 0, y in 1, z in 2).
public uint cacheOctant(float3 normal) {
    return (normal.x > -kCacheOctantBias ? 1u : 0u) | (normal.y > -kCacheOctantBias ? 2u : 0u) |
           (normal.z > -kCacheOctantBias ? 4u : 0u);
}

// A coordinate in cells, floored and clamped to ±kCacheCellLimit (NaN to the lower limit) before it becomes an int.
int cacheCellCoordinate(float scaled) {
    const float floored = floor(scaled);
    return int(floored >= -kCacheCellLimit ? min(floored, kCacheCellLimit) : -kCacheCellLimit);
}

// The key of a surface point at `distance` from the camera, with `normal` its geometric normal on the side the ray
// arrived from.
CacheKey cacheKeyAtLevel(float3 position, int level, float3 normal, float cellsPerDistance) {
    const float scale = cacheCellScale(level, cellsPerDistance);
    CacheKey key;
    key.cell = int3(cacheCellCoordinate(position.x * scale), cacheCellCoordinate(position.y * scale),
                    cacheCellCoordinate(position.z * scale));
    key.levelAndOctant = (uint(level - kCacheMinLevel) << 3) | cacheOctant(normal);
    return key;
}

public CacheKey cacheKey(float3 position, float distance, float3 normal, float cellsPerDistance) {
    return cacheKeyAtLevel(position, cacheLevel(distance), normal, cellsPerDistance);
}

// The key of the coarser cell over the same point: VCPT_CACHE_COARSE_LEVELS levels wider along the surface, but as fine
// as the cell across it (the normal's dominant axis), so it merges only points on one plane: a recess in a ceiling
// keeps its own light instead of reading the tiles' beside it. `seesCenter` splits it between the sides of what
// divides that plane (passes.RestirCommon's surfaceCoarseKey). Its own flag keeps it apart from every cell of the
// fine grid (decision 0105).
// Source: the level-of-detail hash of Binder, Fricke and Keller, "Massively Parallel Path Space Filtering", 2019, and
// Gautron, "Real-Time Ray-Traced Ambient Occlusion of Complex Scenes using Spatial Hashing", 2020 (cells keyed by level
// and normal); the anisotropic cell and the visibility bit are this project's.
public CacheKey cacheCoarseKey(float3 position, float distance, float3 normal, float cellsPerDistance, bool seesCenter) {
    const int level = cacheLevel(distance);
    CacheKey key = cacheKeyAtLevel(position, min(level + int(VCPT_CACHE_COARSE_LEVELS), kCacheMaxLevel), normal,
                                   cellsPerDistance);
    const float fineScale = cacheCellScale(level, cellsPerDistance);
    const float3 axis = abs(normal);
    if (axis.x >= axis.y && axis.x >= axis.z) {
        key.cell.x = cacheCellCoordinate(position.x * fineScale);
    } else if (axis.y >= axis.z) {
        key.cell.y = cacheCellCoordinate(position.y * fineScale);
    } else {
        key.cell.z = cacheCellCoordinate(position.z * fineScale);
    }
    key.levelAndOctant |= kCacheCoarseFlag | (seesCenter ? kCacheCoarseSeesCenterFlag : 0u);
    return key;
}

// The center of that coarser cell on the point's plane: along the normal's dominant axis, the point's own coordinate.
public float3 cacheCoarseCenter(float3 position, float distance, float3 normal, float cellsPerDistance) {
    const float scale =
        cacheCellScale(min(cacheLevel(distance) + int(VCPT_CACHE_COARSE_LEVELS), kCacheMaxLevel), cellsPerDistance);
    float3 center = (floor(position * scale) + 0.5) / scale;
    const float3 axis = abs(normal);
    if (axis.x >= axis.y && axis.x >= axis.z) {
        center.x = position.x;
    } else if (axis.y >= axis.z) {
        center.y = position.y;
    } else {
        center.z = position.z;
    }
    return center;
}

// A 4D to 4D hash: every output word depends on every input word.
// Source: Jarzynski and Olano, "Hash Functions for GPU Rendering", JCGT 9(3), 2020, "pcg4d".
public uint4 pcg4d(uint4 v) {
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

// The key's home slot and fingerprint, two words of one 4D hash of it.
public CacheHashes cacheHashes(CacheKey key) {
    const uint4 hash = pcg4d(uint4(uint3(key.cell), key.levelAndOctant));
    CacheHashes result;
    result.slot = hash.x;
    result.fingerprint = hash.y != 0u ? hash.y : 1u;
    return result;
}

// The slot holding the key's fingerprint within its probe window, or kNoCacheEntry. It reads the whole window: an
// evicted entry leaves an empty slot that later keys of the window may lie past.
public uint findCacheEntry(uint* fingerprints, uint capacityMask, CacheHashes hashes) {
    for (uint i = 0; i < kCacheProbeWindow; ++i) {
        const uint slot = (hashes.slot + i) & capacityMask;
        if (fingerprints[slot] == hashes.fingerprint) {
            return slot;
        }
    }
    return kNoCacheEntry;
}

// The key's slot, inserted if it isn't there yet: the first of its window that holds its fingerprint, or else the first
// empty one it claims by compare-exchange. Two threads inserting one key walk the same slots in the same order, so the
// second finds the first's fingerprint where it would have claimed. kNoCacheEntry when the window is full of other
// keys. Insertions and evictions never share a dispatch.
public uint insertCacheEntry(uint* fingerprints, uint capacityMask, CacheHashes hashes) {
    const uint found = findCacheEntry(fingerprints, capacityMask, hashes);
    if (found != kNoCacheEntry) {
        return found;
    }
    for (uint i = 0; i < kCacheProbeWindow; ++i) {
        const uint slot = (hashes.slot + i) & capacityMask;
        uint previous;
        InterlockedCompareExchange(fingerprints[slot], 0u, hashes.fingerprint, previous);
        if (previous == 0u || previous == hashes.fingerprint) {
            return slot;
        }
    }
    return kNoCacheEntry;
}
