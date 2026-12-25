cmake_minimum_required(VERSION 3.28)

project(VulkanClarity
    VERSION 1.0.0
    DESCRIPTION "Interior path tracing renderer"
    LANGUAGES C CXX)

if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
    message(FATAL_ERROR "In-source builds are not supported. Use a preset: cmake --preset windows-msvc-debug")
endif()

option(VCPT_BUILD_TESTS "Build the unit tests" ON)
option(VCPT_ENABLE_ASAN "Build first-party code with AddressSanitizer" OFF)
# What a release download is built with: the app finds its files beside the executable alone, and neither it nor its
# debug directory names a folder of the machine that built it.
option(VCPT_STANDALONE "Build the app for a release download, without the source tree's paths" OFF)
# Source-based coverage for finding code nothing runs (decision 0179; clang-cl only), in a build directory
# of its own: cmake --preset windows-clang-release -B out/build/coverage -DVCPT_COVERAGE=ON
option(VCPT_COVERAGE "Build first-party code with clang's source-based coverage" OFF)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# No C++20 modules in this codebase; skip the per-file dependency scan CMake would otherwise run.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")
include(ProjectOptions)
include(Dependencies)

# Cooked scene packages: the build cooks the generated test scenes here, and tests read them from here.
set(VCPT_COOKED_DIR ${PROJECT_BINARY_DIR}/assets)
# Cooked textures, cached across presets: BC7 and BC6H encoding is slow, and the output doesn't depend on the preset.
set(VCPT_TEXTURE_CACHE ${PROJECT_SOURCE_DIR}/out/cooker-cache)
# Compiled shaders, cached across presets and runs (decision 0031): Slang is most of a cold start.
set(VCPT_SHADER_CACHE ${PROJECT_SOURCE_DIR}/out/shader-cache)

add_subdirectory(third_party)
add_subdirectory(src)
add_subdirectory(shaders)
add_subdirectory(tools)

if(VCPT_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()
