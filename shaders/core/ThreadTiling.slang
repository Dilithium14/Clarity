// Thread-group swizzling for L2 locality (M9 phase A1), and one-dimensional dispatches in rows.

#include "shared/Dispatch.h"

// A one-dimensional dispatch of `groups` groups as rows of VCPT_DISPATCH_ROW_GROUPS, so no dimension passes the
// 65,535 groups Vulkan guarantees: for indirect arguments a shader writes. rhi::rowedGroups is the C++ side's.
public uint3 rowedGroups(uint groups) {
    return uint3(min(groups, VCPT_DISPATCH_ROW_GROUPS), (groups + VCPT_DISPATCH_ROW_GROUPS - 1u) / VCPT_DISPATCH_ROW_GROUPS,
                 1u);
}

// A rowed dispatch's thread as its one-dimensional index; `groupSize` is the entry point's [numthreads] x. The last
// row may run past the count, so callers keep their bounds check.
public uint rowedThread(uint3 thread, uint groupSize) {
    return thread.y * (VCPT_DISPATCH_ROW_GROUPS * groupSize) + thread.x;
}

// The thread a dispatch thread stands for when the dispatch's groups run in column tiles `tileWidth` groups wide and
// the grid's full height, one tile after another, instead of row by row: groups that run at the same time then work
// on nearby pixels, so their rays and reads share the L2 cache. A permutation of the dispatch's threads (each group
// moves whole, a narrower last tile takes the columns left over), so a pass that maps every thread to its pixel does
// the same work in a different order. `threads` is the thread grid the dispatch covers and `groupSize` its
// [numthreads].
// Source: Bavoil, "Optimizing Compute Shaders for L2 Locality using Thread-Group ID Swizzling" (NVIDIA, 2020),
// ThreadGroupTilingX in github.com/LouisBavoil/ThreadGroupIDSwizzling (the version with Ukarande's last-tile fix).
public uint2 tiledThread(uint2 thread, uint2 threads, uint2 groupSize, uint tileWidth) {
    const uint2 groups = (threads + groupSize - 1u) / groupSize;
    const uint2 group = thread / groupSize;
    const uint flat = group.y * groups.x + group.x;
    const uint perTile = tileWidth * groups.y;
    const uint tile = flat / perTile;
    const uint within = flat - tile * perTile;
    // Every tile but the last is tileWidth groups wide; the last may be narrower.
    const uint width = tile < groups.x / tileWidth ? tileWidth : max(groups.x - tile * tileWidth, 1u);
    const uint2 local = uint2(within % width, within / width);
    return (uint2(tile * tileWidth, 0u) + local) * groupSize + thread % groupSize;
}
