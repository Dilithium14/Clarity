#pragma once

#include <expected>
#include <format>
#include <string>
#include <utility>

namespace vcpt {

// The error half of every fallible operation. Errors are values: functions return Result<T> and never throw across
// frame boundaries.
struct Error {
    std::string message;
};

template <typename T = void>
using Result = std::expected<T, Error>;

// Builds a failed result from a format string: `return makeError("no GPU supports {}", feature);`
template <typename... Args>
[[nodiscard]] std::unexpected<Error> makeError(std::format_string<Args...> format, Args&&... args) {
    return std::unexpected(Error{std::format(format, std::forward<Args>(args)...)});
}

} // namespace vcpt
