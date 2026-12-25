#pragma once

#include <cstdint>
#include <format>
#include <string_view>
#include <utility>

namespace vcpt::log {

enum class Level : uint8_t { Info, Warning, Error };

// Writes one line to stderr, and to the debugger's output window on Windows.
void write(Level level, std::string_view message);

template <typename... Args>
void info(std::format_string<Args...> format, Args&&... args) {
    write(Level::Info, std::format(format, std::forward<Args>(args)...));
}

template <typename... Args>
void warning(std::format_string<Args...> format, Args&&... args) {
    write(Level::Warning, std::format(format, std::forward<Args>(args)...));
}

template <typename... Args>
void error(std::format_string<Args...> format, Args&&... args) {
    write(Level::Error, std::format(format, std::forward<Args>(args)...));
}

} // namespace vcpt::log
