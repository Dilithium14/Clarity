#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>

namespace vcpt {

// A file's bytes, in a buffer that isn't zero-filled before the read fills it. Move-only.
class FileBytes {
public:
    FileBytes() = default;
    explicit FileBytes(size_t size);

    [[nodiscard]] std::span<std::byte> bytes() noexcept { return {m_data.get(), m_size}; }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return {m_data.get(), m_size}; }
    [[nodiscard]] size_t size() const noexcept { return m_size; }
    [[nodiscard]] bool empty() const noexcept { return m_size == 0; }

private:
    // NOLINTNEXTLINE(modernize-avoid-c-arrays): an array unique_ptr is the standard way to own bytes left uninitialized
    std::unique_ptr<std::byte[]> m_data;
    size_t m_size = 0;
};

// A whole file. A large one is read in up to 8 pieces at once, each by its own unbuffered stream, into a buffer that
// isn't zero-filled first (decision 0193): the Backrooms' 318 MB package took 300 ms through one stream into a zeroed
// vector and takes about 100 ms this way. nullopt when the file can't be opened or read in full.
std::optional<FileBytes> readFileBytes(const std::filesystem::path& path);
// A whole file, read by one call of its size. std::istreambuf_iterator goes a character at a time: the Backrooms'
// 333 MB package took 1.9 s that way.
std::optional<std::string> readFileText(const std::filesystem::path& path);

} // namespace vcpt
