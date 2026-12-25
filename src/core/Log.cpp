#include "core/Log.h"

#include <cstdio>
#include <print>
#include <string>

#ifdef _WIN32
#include <windows.h>
#endif

namespace vcpt::log {

namespace {

constexpr std::string_view levelTag(Level level) {
    switch (level) {
    case Level::Info:
        return "info";
    case Level::Warning:
        return "warning";
    case Level::Error:
        return "error";
    }
    return "unknown";
}

} // namespace

void write(Level level, std::string_view message) {
    const std::string line = std::format("[{}] {}\n", levelTag(level), message);
    std::print(stderr, "{}", line);
#ifdef _WIN32
    OutputDebugStringA(line.c_str());
#endif
}

} // namespace vcpt::log
