#include "core/Assert.h"

#include "core/Log.h"

#include <cstdlib>

#ifdef _WIN32
#include <crtdbg.h>
#include <windows.h>
#endif

namespace vcpt {

void configureFailureReporting() {
#ifdef _WIN32
    // abort() writes its message to stderr and skips the "abort() has been called" dialog and Windows Error Reporting.
    _set_abort_behavior(0, _WRITE_ABORT_MSG | _CALL_REPORTFAULT);
#ifdef _DEBUG
    // Debug CRT assertions and errors (iterator debugging, for example) go to stderr instead of a dialog. Only the
    // debug CRT has them; in release builds these functions are macros that expand to nothing.
    for (const int type : {_CRT_WARN, _CRT_ERROR, _CRT_ASSERT}) {
        _CrtSetReportMode(type, _CRTDBG_MODE_FILE | _CRTDBG_MODE_DEBUG);
        _CrtSetReportFile(type, _CRTDBG_FILE_STDERR);
    }
#endif
    // No system dialogs for crashes or missing media; the process just fails.
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX | SEM_NOOPENFILEERRORBOX);
#endif
}

} // namespace vcpt

namespace vcpt::detail {

void assertFailed(const char* expression, std::source_location location) {
    log::error("assertion failed: {} ({}:{} in {})", expression, location.file_name(), location.line(),
               location.function_name());
#ifdef _WIN32
    if (IsDebuggerPresent()) {
        __debugbreak();
    }
#endif
    std::abort();
}

} // namespace vcpt::detail
