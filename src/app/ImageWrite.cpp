#include "app/ImageWrite.h"

// stb_image_write's implementation, compiled once for the app (the cooker compiles stb_image's).
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <limits>
#include <stb_image_write.h>
#include <string>

namespace vcpt::app {

Result<> writePng(const std::filesystem::path& path, uint32_t width, uint32_t height, std::span<const uint8_t> rgba8) {
    constexpr auto kMaxWidth = static_cast<uint32_t>(std::numeric_limits<int>::max() / 4);
    if (rgba8.size() != uint64_t{width} * height * 4 || width > kMaxWidth || height > kMaxWidth) {
        return makeError("writing {}: {} bytes for {}x{} RGBA pixels", path.string(), rgba8.size(), width, height);
    }
    const std::string file = path.string();
    const int stride = static_cast<int>(width) * 4;
    if (stbi_write_png(file.c_str(), static_cast<int>(width), static_cast<int>(height), 4, rgba8.data(), stride) == 0) {
        return makeError("couldn't write {}", file);
    }
    return {};
}

} // namespace vcpt::app
