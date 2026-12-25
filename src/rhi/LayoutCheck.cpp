#include "rhi/LayoutCheck.h"

#include "core/Strings.h"

#include <algorithm>
#include <format>
#include <string>

namespace vcpt::rhi {

std::vector<std::string> compareLayouts(const StructLayout& cpp, const ReflectedStruct& slang) {
    std::vector<std::string> mismatches;
    if (cpp.size != slang.size) {
        mismatches.push_back(
            std::format("{}: size is {} bytes in C++ but {} in Slang", cpp.name, cpp.size, slang.size));
    }
    if (cpp.fields.size() != slang.fields.size()) {
        mismatches.push_back(
            std::format("{}: {} fields in C++ but {} in Slang", cpp.name, cpp.fields.size(), slang.fields.size()));
    }
    const size_t common = std::min(cpp.fields.size(), slang.fields.size());
    for (size_t index = 0; index < common; ++index) {
        const FieldLayout& cppField = cpp.fields[index];
        const ReflectedField& slangField = slang.fields[index];
        if (cppField.name != slangField.name) {
            mismatches.push_back(std::format("{}: field {} is '{}' in C++ but '{}' in Slang", cpp.name, index,
                                             cppField.name, slangField.name));
            continue;
        }
        if (cppField.offset != slangField.offset) {
            mismatches.push_back(std::format("{}.{}: offset {} in C++ but {} in Slang", cpp.name, cppField.name,
                                             cppField.offset, slangField.offset));
        }
        if (cppField.size != slangField.size) {
            mismatches.push_back(std::format("{}.{}: {} bytes in C++ but {} in Slang", cpp.name, cppField.name,
                                             cppField.size, slangField.size));
        }
    }
    return mismatches;
}

Result<> checkStructLayouts(ShaderCompiler& compiler, std::span<const StructLayout> layouts) {
    std::vector<std::string> problems;
    for (const StructLayout& layout : layouts) {
        auto reflected = compiler.reflectStruct(std::string(layout.module), std::string(layout.name));
        if (!reflected) {
            problems.push_back(reflected.error().message);
            continue;
        }
        const std::vector<std::string> mismatches = compareLayouts(layout, *reflected);
        problems.insert(problems.end(), mismatches.begin(), mismatches.end());
    }
    if (!problems.empty()) {
        return makeError("shared struct layouts disagree between C++ and Slang:\n{}", join(problems, "\n"));
    }
    return {};
}

} // namespace vcpt::rhi
