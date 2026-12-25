#pragma once

#include "core/Error.h"
#include "rhi/GpuTimer.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace vcpt::app {

// Per-pass GPU times for the debug UI, smoothed so the numbers are readable, beside each pass's declared memory
// traffic in bytes per pixel (plan: Performance > Memory traffic).
class PassTimingsView {
public:
    void update(std::span<const rhi::PassTiming> timings);
    // The table scrolls within the window, its header kept, ending `bottomReserve` above the window's content bottom.
    void draw(float bottomReserve) const;
    // The table's height with every row shown.
    [[nodiscard]] float fittedHeight() const;

private:
    struct Row {
        std::string name;
        double milliseconds = 0.0;
        double bytesPerPixel = 0.0;
    };

    std::vector<Row> m_rows; // in pass order, from the latest frame
};

// Writes every frame's pass timings to a CSV file, one row per pass: frame, pass, gpu_ms, declared_bytes,
// bytes_per_pixel. For scripted runs and the M9 benchmark.
class PassTimingsCsv {
public:
    static Result<PassTimingsCsv> open(const std::filesystem::path& path);

    void write(uint64_t frame, std::span<const rhi::PassTiming> timings);

private:
    PassTimingsCsv() = default;
    std::unique_ptr<std::ofstream> m_file; // behind a pointer so moving the writer can't throw
};

} // namespace vcpt::app
