#include "renderer/BlueNoise.h"

#include <array>
#include <fstream>

namespace vcpt::renderer {

namespace {

// tools/noise/pack_fast.py's header: "VCBN", then the version and the shape, little-endian.
struct FileHeader {
    std::array<char, 4> magic{};
    uint32_t version = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 0;
    uint32_t sets = 0;
};
static_assert(sizeof(FileHeader) == 24);

constexpr std::array<char, 4> kMagic = {'V', 'C', 'B', 'N'};
constexpr uint32_t kFormatVersion = 1;

} // namespace

Result<BlueNoise> readBlueNoise(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return makeError("can't open the blue noise '{}'", path.string());
    }
    FileHeader header;
    if (!file.read(reinterpret_cast<char*>(&header), sizeof(header))) {
        return makeError("'{}' is too short for a blue noise header", path.string());
    }
    if (header.magic != kMagic) {
        return makeError("'{}' isn't a blue noise file", path.string());
    }
    if (header.version != kFormatVersion) {
        return makeError("'{}' has blue noise format version {}, this build reads {}: repack it with "
                         "tools/noise/pack_fast.py",
                         path.string(), header.version, kFormatVersion);
    }
    if (header.width != kBlueNoiseSize || header.height != kBlueNoiseSize || header.depth != kBlueNoiseDepth ||
        header.sets != kBlueNoiseSets) {
        return makeError("'{}' holds {} sets of {}x{}x{}, this build reads {} of {}x{}x{}", path.string(), header.sets,
                         header.width, header.height, header.depth, kBlueNoiseSets, kBlueNoiseSize, kBlueNoiseSize,
                         kBlueNoiseDepth);
    }
    BlueNoise noise;
    noise.texels.resize(size_t{kBlueNoiseSets} * kBlueNoiseDepth * kBlueNoiseSize * kBlueNoiseSize);
    if (!file.read(reinterpret_cast<char*>(noise.texels.data()),
                   static_cast<std::streamsize>(noise.texels.size() * sizeof(uint32_t))) ||
        file.peek() != std::ifstream::traits_type::eof()) {
        return makeError("'{}' doesn't hold exactly {} texels", path.string(), noise.texels.size());
    }
    return noise;
}

} // namespace vcpt::renderer
