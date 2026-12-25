#pragma once

// The startup half of "layout checked twice" (plan: Code soundness rules > Shader side): every struct shared with
// shaders is compared, field by field, against Slang's reflection of the same struct. The C++ half is the
// static_asserts beside each struct in shaders/shared/.

#include "core/Error.h"
#include "core/StructLayout.h"
#include "rhi/ShaderCompiler.h"

#include <span>
#include <string>
#include <vector>

namespace vcpt::rhi {

// Every difference between the C++ layout and Slang's, one line each: field count, names in order, offsets, sizes,
// and the total size. Empty means they agree.
std::vector<std::string> compareLayouts(const StructLayout& cpp, const ReflectedStruct& slang);

// Reflects each struct from its module and compares. The error lists every mismatch in every struct.
Result<> checkStructLayouts(ShaderCompiler& compiler, std::span<const StructLayout> layouts);

} // namespace vcpt::rhi
