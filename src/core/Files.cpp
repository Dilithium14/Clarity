#include "core/Files.h"

#include "core/Parallel.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <ios>
#include <system_error>

namespace vcpt {

namespace {

// Pieces of at least this size get a thread each, up to kMostPieces.
constexpr size_t kPieceSize = size_t{16} << 20U;
constexpr size_t kMostPieces = 8;

// Reads `size` bytes at `offset` into `destination` through a stream of its own, without the stream's buffer (the
// bytes go straight from the file to their place).
bool readPiece(const std::filesystem::path& path, uint64_t offset, std::span<std::byte> destination) {
    std::ifstream file;
    file.rdbuf()->pubsetbuf(nullptr, 0);
    file.open(path, std::ios::binary);
    if (!file) {
        return false;
    }
    file.seekg(static_cast<std::streamoff>(offset));
    const auto size = static_cast<std::streamsize>(destination.size());
    return static_cast<bool>(file.read(reinterpret_cast<char*>(destination.data()), size)) && file.gcount() == size;
}

} // namespace

// NOLINTNEXTLINE(modernize-avoid-c-arrays): see m_data
FileBytes::FileBytes(size_t size) : m_data(std::make_unique_for_overwrite<std::byte[]>(size)), m_size(size) {}

std::optional<FileBytes> readFileBytes(const std::filesystem::path& path) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error)) {
        return std::nullopt;
    }
    const uintmax_t size = std::filesystem::file_size(path, error);
    if (error) {
        return std::nullopt;
    }
    FileBytes result(static_cast<size_t>(size));
    if (size == 0) {
        return result;
    }
    const size_t pieces =
        std::clamp<size_t>(result.size() / kPieceSize, 1, std::min<size_t>(kMostPieces, hardwareThreads()));
    const size_t pieceSize = (result.size() + pieces - 1) / pieces;
    std::atomic<bool> ok = true;
    parallelFor(pieces, static_cast<uint32_t>(pieces), [&](size_t index) {
        const size_t begin = index * pieceSize;
        if (!readPiece(path, begin, result.bytes().subspan(begin, std::min(pieceSize, result.size() - begin)))) {
            ok = false;
        }
    });
    return ok ? std::optional<FileBytes>(std::move(result)) : std::nullopt;
}

std::optional<std::string> readFileText(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        return std::nullopt;
    }
    const std::streamoff size = file.tellg();
    if (size < 0) {
        return std::nullopt;
    }
    file.seekg(0);
    std::string text(static_cast<size_t>(size), '\0');
    if (size > 0 && !file.read(text.data(), size)) {
        return std::nullopt;
    }
    return text;
}

} // namespace vcpt
