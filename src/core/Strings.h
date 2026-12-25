#pragma once

#include <algorithm>
#include <ranges>
#include <span>
#include <string>
#include <string_view>

namespace vcpt {

// Joins the parts with a separator: join(names, ", ") gives "a, b, c".
template <std::ranges::input_range Range>
std::string join(const Range& parts, std::string_view separator) {
    std::string result;
    bool first = true;
    for (const auto& part : parts) {
        if (!first) {
            result += separator;
        }
        result += part;
        first = false;
    }
    return result;
}

inline bool contains(std::span<const std::string> values, std::string_view value) {
    return std::ranges::any_of(values, [value](const std::string& candidate) { return candidate == value; });
}

} // namespace vcpt
