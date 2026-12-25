#include "core/Error.h"
#include "core/Files.h"
#include "core/Parallel.h"
#include "core/Strings.h"

#include <doctest/doctest.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

TEST_CASE("makeError formats its message") {
    const vcpt::Result<int> result = vcpt::makeError("missing {} of {}", 2, "features");
    REQUIRE_FALSE(result.has_value());
    CHECK(result.error().message == "missing 2 of features");
}

TEST_CASE("join places the separator only between parts") {
    CHECK(vcpt::join(std::vector<std::string>{}, ", ").empty());
    CHECK(vcpt::join(std::vector<std::string>{"a"}, ", ") == "a");
    CHECK(vcpt::join(std::vector<std::string_view>{"a", "b", "c"}, ", ") == "a, b, c");
}

TEST_CASE("contains matches whole strings only") {
    const std::vector<std::string> names{"VK_KHR_swapchain", "VK_KHR_ray_query"};
    CHECK(vcpt::contains(names, "VK_KHR_ray_query"));
    CHECK_FALSE(vcpt::contains(names, "VK_KHR_ray"));
}

TEST_CASE("parallelFor calls the function once for every index, on any number of threads") {
    for (const uint32_t threads : {0U, 1U, 3U, 16U}) {
        for (const size_t count : {size_t{0}, size_t{1}, size_t{2}, size_t{1000}}) {
            std::vector<std::atomic<uint32_t>> calls(count);
            vcpt::parallelFor(count, threads, [&](size_t index) { ++calls[index]; });
            for (size_t index = 0; index < count; ++index) {
                CHECK(calls[index].load() == 1);
            }
        }
    }
}

TEST_CASE("readFileBytes and readFileText read whole files, and report a missing one") {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "vcpt_files_test.bin";
    std::string content(70000, ' ');
    for (size_t i = 0; i < content.size(); ++i) {
        content[i] = static_cast<char>((i * 31) & 0xFFU);
    }
    std::ofstream(path, std::ios::binary).write(content.data(), static_cast<std::streamsize>(content.size()));
    const vcpt::FileBytes bytes = vcpt::readFileBytes(path).value_or(vcpt::FileBytes{});
    REQUIRE(bytes.size() == content.size());
    CHECK(std::memcmp(bytes.bytes().data(), content.data(), content.size()) == 0);
    CHECK(vcpt::readFileText(path) == content);
    std::ofstream(path, std::ios::binary | std::ios::trunc).flush();
    CHECK(vcpt::readFileBytes(path).value_or(vcpt::FileBytes(1)).empty());
    std::filesystem::remove(path);
    CHECK_FALSE(vcpt::readFileBytes(path).has_value());
    CHECK_FALSE(vcpt::readFileText(path).has_value());
}

TEST_CASE("readFileBytes puts every piece of a large file in its place") {
    // 50 MiB and an odd tail: three pieces of unequal size are read at once (decision 0193).
    const std::filesystem::path path = std::filesystem::temp_directory_path() / "vcpt_files_pieces_test.bin";
    std::vector<uint32_t> words(((size_t{50} << 20U) + 123) / sizeof(uint32_t));
    for (size_t i = 0; i < words.size(); ++i) {
        words[i] = static_cast<uint32_t>(i * 2654435761U);
    }
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(words.data()),
               static_cast<std::streamsize>(words.size() * sizeof(uint32_t)));
    const vcpt::FileBytes bytes = vcpt::readFileBytes(path).value_or(vcpt::FileBytes{});
    REQUIRE(bytes.size() == words.size() * sizeof(uint32_t));
    CHECK(std::memcmp(bytes.bytes().data(), words.data(), bytes.size()) == 0);
    std::filesystem::remove(path);
}
