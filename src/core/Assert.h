#pragma once

#include <source_location>

namespace vcpt {

// Makes failures report and exit instead of waiting on a dialog: abort(), debug CRT assertions and crashes all write to
// stderr (and the debugger's output) and end the process. Unattended runs, ctest above all, must never hang on a
// message box. Call first thing in every executable's main().
void configureFailureReporting();

} // namespace vcpt

namespace vcpt::detail {

[[noreturn]] void assertFailed(const char* expression, std::source_location location);

} // namespace vcpt::detail

// Checks an invariant in every build configuration. On failure it logs the expression and its location, breaks into
// an attached debugger, then aborts. Use it for programming errors only; anything that can fail at runtime returns a
// Result instead.
#define VCPT_ASSERT(expression)                                                                                        \
    ((expression) ? static_cast<void>(0) : ::vcpt::detail::assertFailed(#expression, std::source_location::current()))
