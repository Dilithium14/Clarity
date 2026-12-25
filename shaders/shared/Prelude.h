#ifndef VCPT_SHARED_PRELUDE_H
#define VCPT_SHARED_PRELUDE_H

// Included by both C++ and Slang. Every struct shared between them is declared once, in a header under
// shaders/shared/, and checked twice: static_asserts in C++, and at startup against Slang's reflection of the same
// struct (rhi/LayoutCheck.h). Both sides use scalar layout (decisions 0005 and 0006).
//
// Shared structs use only:
// - float, int32_t, uint32_t (Slang has these names too)
// - float2-float4, int2-int4, uint2-uint4, float3x3, float3x4, float4x4 (core/Math.h in C++)
// - VCPT_PTR(T): a device address in C++, a pointer to T in Slang
// - uint64_t: a device address that isn't a pointer (an acceleration structure, built into one in Slang)
// Never bool (4 bytes in Slang, 1 in C++) or 16-bit types, and never implicit padding: padding is a named field.
// Field names avoid Slang and HLSL keywords (matrix, vector, point, in, out).

#ifdef __SLANG__

#define VCPT_PTR(Type) Type*
#define VCPT_SHARED_BEGIN
#define VCPT_SHARED_END

#else

#include "core/Math.h"
#include "core/StructLayout.h"

#include <array>
#include <cstddef>
#include <cstdint>

#define VCPT_PTR(Type) uint64_t
#define VCPT_SHARED_BEGIN namespace vcpt::shared {
#define VCPT_SHARED_END }

#endif

#endif
