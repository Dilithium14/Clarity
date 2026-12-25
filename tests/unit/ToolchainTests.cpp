// Guards the C++23 library features the plan depends on, so a toolchain that silently lacks them fails here
// rather than in some later, unrelated change.

#include <doctest/doctest.h>

#include <expected>
#include <format>
#include <string>
#include <version>

static_assert(__cpp_lib_expected >= 202202L, "std::expected is required");
static_assert(__cpp_lib_print >= 202207L, "std::print is required");

namespace {

std::expected<int, std::string> parsePositive(int value) {
    if (value <= 0) {
        return std::unexpected("not positive");
    }
    return value;
}

} // namespace

TEST_CASE("std::expected carries values and errors") {
    CHECK(parsePositive(3).value() == 3);
    CHECK(parsePositive(-1).error() == "not positive");
}

TEST_CASE("std::format formats floats in shortest round-trip form") {
    CHECK(std::format("{}", 0.1f) == "0.1");
}
