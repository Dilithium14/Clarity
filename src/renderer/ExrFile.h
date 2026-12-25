#pragma once

// OpenEXR files with named RGB layers, through tinyexr: the reference mode's output (one layer per component)
// and what the Mitsuba comparison reads back (the design notes, "EXR output").

#include "core/Error.h"
#include "core/Math.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vcpt::renderer {

// One layer's pixels, row by row from the top; alpha is not written. The name prefixes its channels ("direct" writes
// direct.R, direct.G, direct.B); the empty name is the default layer (R, G, B), which viewers show.
struct ExrLayer {
    std::string name;
    std::span<const float4> pixels;
};

// How a file stores its channels: float32, or half floats (the ghosting suite's references, plan: Ghosting references),
// which tinyexr converts to on write.
enum class ExrPrecision : uint8_t {
    Float,
    Half,
};

// Writes every layer's channels, ZIP-compressed (lossless at the stored precision).
Result<> writeExr(const std::filesystem::path& path, uint32_t width, uint32_t height, std::span<const ExrLayer> layers,
                  ExrPrecision precision = ExrPrecision::Float);

struct ExrImageLayer {
    std::string name; // "" for the default layer
    std::vector<float4> pixels;
};

struct ExrImage {
    uint32_t width = 0;
    uint32_t height = 0;
    // In the file's channel order. A layer's missing channels read as 0, and alpha as 1 when absent.
    std::vector<ExrImageLayer> layers;

    // The layer of that name, or null.
    const std::vector<float4>* layer(std::string_view name) const;
};

// Reads a single-part scanline EXR, every channel converted to float32.
Result<ExrImage> readExr(const std::filesystem::path& path);

} // namespace vcpt::renderer
