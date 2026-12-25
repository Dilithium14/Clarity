// doctest's main, for every test executable, after making failures report instead of opening dialogs.

#define DOCTEST_CONFIG_IMPLEMENT
#include "core/Assert.h"

#include <doctest/doctest.h>

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    vcpt::configureFailureReporting();
    // A standard library exception escaping a test (allocation, formatting) ends the run with a message, not a crash.
    try {
        doctest::Context context(argc, argv);
        const int result = context.run();
        // doctest writes through std::cout, which MSVC flushes last, as its runtime DLL unloads. About 1 in 75
        // starts of vcpt_gpu_tests lost every line that way (still exiting 0 or the failing code), which made
        // scripts/gpu-test-partition.ps1 list entries with no cases, so flush here.
        std::cout.flush();
        return result;
    } catch (const std::exception& exception) {
        std::fputs("[error] unhandled exception: ", stderr);
        std::fputs(exception.what(), stderr);
        std::fputs("\n", stderr);
    } catch (...) {
        std::fputs("[error] unhandled exception of unknown type\n", stderr);
    }
    return EXIT_FAILURE;
}
