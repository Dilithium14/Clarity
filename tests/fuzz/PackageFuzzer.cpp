// libFuzzer target for the scene package reader (scene::deserialize; decision 0179): games will load their own packages
// through it. Each input's section hashes are rewritten to match before it's read, so mutations reach the section
// readers and validate() instead of stopping at the hash check. Built and run by tests/fuzz/fuzz.ps1, never in the fast
// tier.

#include "scene/Package.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    std::vector<std::byte> bytes(size);
    if (size > 0) {
        std::memcpy(bytes.data(), data, size);
    }
    // The header is 16 bytes and the table nine entries of 32: kind, reserved, offset, size, hash.
    constexpr size_t kHeader = 16;
    constexpr size_t kEntry = 32;
    constexpr size_t kSections = 9;
    if (size >= kHeader + (kSections * kEntry)) {
        for (size_t index = 0; index < kSections; ++index) {
            std::byte* entry = bytes.data() + kHeader + (index * kEntry);
            uint64_t offset = 0;
            uint64_t length = 0;
            std::memcpy(&offset, entry + 8, sizeof(offset));
            std::memcpy(&length, entry + 16, sizeof(length));
            if (offset <= size && length <= size - offset) {
                const uint64_t hash =
                    vcpt::scene::sectionHash(std::span<const std::byte>(bytes).subspan(offset, length));
                std::memcpy(entry + 24, &hash, sizeof(hash));
            }
        }
    }
    (void)vcpt::scene::deserialize(bytes);
    return 0;
}
