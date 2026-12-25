#include "app/PassTimings.h"

#include <imgui.h>

#include <algorithm>
#include <format>
#include <string_view>

namespace vcpt::app {

namespace {

// Each new sample moves the shown value this far toward it: about a 10-frame window.
constexpr double kSmoothing = 0.1;

double bytesPerPixel(const rhi::PassTiming& timing) {
    return timing.pixels > 0 ? static_cast<double>(timing.declaredBytes) / static_cast<double>(timing.pixels) : 0.0;
}

void cell(std::string_view text) {
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(text.data(), text.data() + text.size());
}

} // namespace

void PassTimingsView::update(std::span<const rhi::PassTiming> timings) {
    std::vector<Row> rows;
    rows.reserve(timings.size());
    for (const rhi::PassTiming& timing : timings) {
        Row row{.name = timing.name, .milliseconds = timing.milliseconds, .bytesPerPixel = bytesPerPixel(timing)};
        const auto previous = std::ranges::find(m_rows, timing.name, &Row::name);
        if (previous != m_rows.end()) {
            row.milliseconds = previous->milliseconds + kSmoothing * (timing.milliseconds - previous->milliseconds);
        }
        rows.push_back(std::move(row));
    }
    m_rows = std::move(rows);
}

float PassTimingsView::fittedHeight() const {
    // The header, each pass and the total, one text line and the cell padding each, plus the borders.
    const float row = ImGui::GetTextLineHeight() + (2.0F * ImGui::GetStyle().CellPadding.y) + 1.0F;
    return (static_cast<float>(std::max<size_t>(m_rows.size(), 1) + 2) * row) + 2.0F;
}

void PassTimingsView::draw(float bottomReserve) const {
    if (m_rows.empty()) {
        ImGui::TextUnformatted("GPU timings: waiting for the first frames");
        return;
    }
    // The pass names take what's left; the numbers keep their width (the names were cut off in a narrow window).
    if (!ImGui::BeginTable("pass timings", 3,
                           ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_SizingFixedFit |
                               ImGuiTableFlags_ScrollY,
                           ImVec2(0.0F, -bottomReserve))) {
        return;
    }
    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("pass", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("GPU ms");
    ImGui::TableSetupColumn("declared B/px");
    ImGui::TableHeadersRow();
    double totalMilliseconds = 0.0;
    double totalBytesPerPixel = 0.0;
    for (const Row& row : m_rows) {
        ImGui::TableNextRow();
        cell(row.name);
        cell(std::format("{:.3f}", row.milliseconds));
        cell(std::format("{:.1f}", row.bytesPerPixel));
        totalMilliseconds += row.milliseconds;
        totalBytesPerPixel += row.bytesPerPixel;
    }
    ImGui::TableNextRow();
    cell("total");
    cell(std::format("{:.3f}", totalMilliseconds));
    cell(std::format("{:.1f}", totalBytesPerPixel));
    ImGui::EndTable();
}

Result<PassTimingsCsv> PassTimingsCsv::open(const std::filesystem::path& path) {
    PassTimingsCsv csv;
    csv.m_file = std::make_unique<std::ofstream>(path, std::ios::trunc);
    if (!*csv.m_file) {
        return makeError("couldn't open '{}' for the timings CSV", path.string());
    }
    *csv.m_file << "frame,pass,gpu_ms,declared_bytes,bytes_per_pixel\n";
    return csv;
}

void PassTimingsCsv::write(uint64_t frame, std::span<const rhi::PassTiming> timings) {
    for (const rhi::PassTiming& timing : timings) {
        *m_file << std::format("{},\"{}\",{:.6f},{},{:.3f}\n", frame, timing.name, timing.milliseconds,
                               timing.declaredBytes, bytesPerPixel(timing));
    }
    m_file->flush();
}

} // namespace vcpt::app
