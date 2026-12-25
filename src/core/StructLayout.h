#pragma once

// The C++ half of the shared-struct layout check (the design notes, "Shared structs and the
// layout check"). Each struct shared with shaders lists its fields here, with their C++ offsets and sizes; at startup
// the list is compared against Slang's reflection of the same struct, field by field.
//
// Every table is constexpr, so it's constant-initialized: copying one into another table at namespace scope can never
// see it half-built (the static initialization order problem, which bit an earlier std::vector-based version).

#include <cstddef>
#include <span>
#include <string_view>

namespace vcpt {

struct FieldLayout {
    std::string_view name;
    size_t offset = 0;
    size_t size = 0;
};

struct StructLayout {
    std::string_view name;   // the struct's name on both sides
    std::string_view module; // a Slang module that declares it, as an import names it
    size_t size = 0;
    std::span<const FieldLayout> fields;
};

} // namespace vcpt

// One FieldLayout entry: VCPT_FIELD(WriteValuesParams, output).
#define VCPT_FIELD(Type, field)                                                                                        \
    ::vcpt::FieldLayout {                                                                                              \
        #field, offsetof(Type, field), sizeof(Type::field)                                                             \
    }
