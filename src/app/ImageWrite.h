#pragma once

#include "core/Error.h"

#include <cstdint>
#include <filesystem>
#include <span>

namespace vcpt::app {

// Writes 8-bit RGBA pixels, row by row from the top, as a PNG (stb_image_write).
Result<> writePng(const std::filesystem::path& path, uint32_t width, uint32_t height, std::span<const uint8_t> rgba8);

} // namespace vcpt::app
