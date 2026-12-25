#pragma once

// FAST spatiotemporal blue noise for ReSTIR DI's sampling decisions (M6 step 11; data/noise/README.md): the texture
// sets tools/noise/pack_fast.py packs, read from disk for upload as one buffer.

#include "core/Error.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace vcpt::renderer {

// The packed sets' shape: 128 x 128 texels, 32 frames, RGBA8 as one uint32 per texel.
inline constexpr uint32_t kBlueNoiseSize = 128;
inline constexpr uint32_t kBlueNoiseDepth = 32;
inline constexpr uint32_t kBlueNoiseSets = 2;

struct BlueNoise {
    std::vector<uint32_t> texels; // kBlueNoiseSets sets, each frame by frame, row by row
};

Result<BlueNoise> readBlueNoise(const std::filesystem::path& path);

} // namespace vcpt::renderer
