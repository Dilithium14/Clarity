#pragma once

// Acceleration structure builds: what a BLAS or TLAS is built from, how big it gets, TLAS instances, and the queries
// that size a compacted copy. The structures themselves are ResourceManager objects; builds, updates and copies are
// recorded through CommandList. Every command here touches the structure's storage buffer, which passes declare to the
// render graph (AccelStructBuild, AccelStructUpdate, AccelStructBuildRead, AccelStructRead).
// Reference: Vulkan specification, "Acceleration Structures"; NVIDIA, "Best Practices: Using NVIDIA RTX Ray Tracing"
// (2023) for the build flags and compaction.

#include "core/Error.h"
#include "core/Math.h"
#include "rhi/Vulkan.h"

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vcpt::rhi {

class Device;
class FrameScheduler;

struct AccelerationStructureBuildFlags {
    bool preferFastTrace = false; // static geometry: built once, traced many times
    bool preferFastBuild = false; // rebuilt or refit often (skinned meshes, the TLAS)
    bool allowCompaction = false; // a compacted copy can be made after the build
    bool allowUpdate = false;     // refits are allowed (keeps extra data, so it's larger)
};

// One geometry of a BLAS: an indexed triangle list with float3 positions, 12 bytes apart.
struct TriangleGeometry {
    VkDeviceAddress positions = 0;
    uint32_t vertexCount = 0;
    VkDeviceAddress indices = 0; // uint32
    uint32_t triangleCount = 0;
    // OPAQUE: ray queries commit hits without asking the shader, so alpha-tested geometry must clear it.
    bool opaque = true;
};

struct BottomLevelBuild {
    std::span<const TriangleGeometry> geometries;
    AccelerationStructureBuildFlags flags;
};

struct TopLevelBuild {
    VkDeviceAddress instances = 0; // an array of TlasInstance, 16-byte aligned
    uint32_t instanceCount = 0;
    AccelerationStructureBuildFlags flags;
};

struct BuildSizes {
    uint64_t structure = 0;
    uint64_t buildScratch = 0;
    uint64_t updateScratch = 0;
};

// The sizes for building with these inputs. Only the counts and flags matter, not the addresses.
BuildSizes buildSizes(const Device& device, const BottomLevelBuild& build);
BuildSizes buildSizes(const Device& device, const TopLevelBuild& build);

// One TLAS instance exactly as the build reads it (64 bytes): a 3x4 row-major object-to-world transform, the 24-bit
// custom index ray queries report, the 8-bit visibility mask, flags, and the BLAS's device address.
using TlasInstance = VkAccelerationStructureInstanceKHR;
static_assert(sizeof(TlasInstance) == 64);

// Back-face culling is off: a path tracer hits both sides and decides what a back face means itself.
TlasInstance makeTlasInstance(const float3x4& objectToWorld, uint32_t customIndex, uint8_t mask, VkDeviceAddress blas);

// A query pool that receives compacted sizes (CommandList::writeCompactedSizes). The sizes can be read once the frame
// that wrote them has completed. Destruction is deferred until the frames using the pool retire.
class CompactionQueries {
public:
    static Result<CompactionQueries> create(const Device& device, FrameScheduler& frames, uint32_t capacity,
                                            const std::string& name);

    CompactionQueries(CompactionQueries&& other) noexcept;
    CompactionQueries& operator=(CompactionQueries&& other) noexcept;
    CompactionQueries(const CompactionQueries&) = delete;
    CompactionQueries& operator=(const CompactionQueries&) = delete;
    ~CompactionQueries();

    VkQueryPool pool() const { return m_pool; }

    // The first `count` sizes, in the order the structures were written. Waits for them.
    Result<std::vector<uint64_t>> read(uint32_t count) const;
    // The same without waiting: nullopt while the frame that writes them hasn't completed.
    Result<std::optional<std::vector<uint64_t>>> tryRead(uint32_t count) const;

private:
    CompactionQueries() = default;
    void destroy();

    VkDevice m_device = VK_NULL_HANDLE;
    FrameScheduler* m_frames = nullptr;
    VkQueryPool m_pool = VK_NULL_HANDLE;
    uint32_t m_capacity = 0;
};

} // namespace vcpt::rhi
