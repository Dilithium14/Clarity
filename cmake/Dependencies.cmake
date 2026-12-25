# Every third-party package from vcpkg.json, found in one place so a missing or renamed port fails at configure time.
# Imported targets are listed beside each package.

# M0: device, window, UI, profiling, tests.
find_package(VulkanHeaders CONFIG REQUIRED)         # Vulkan::Headers
find_package(volk CONFIG REQUIRED)                  # volk::volk
find_package(VulkanMemoryAllocator CONFIG REQUIRED) # GPUOpen::VulkanMemoryAllocator
find_package(SDL3 CONFIG REQUIRED)                  # SDL3::SDL3
find_package(imgui CONFIG REQUIRED)                 # imgui::imgui (core, docking, SDL3 backend)
find_package(Tracy CONFIG REQUIRED)                 # Tracy::TracyClient
find_package(doctest CONFIG REQUIRED)               # doctest::doctest

# M1: shader compilation and reflection.
find_package(slang CONFIG REQUIRED)                 # slang::slang

# M2 and later: asset cooking and image I/O.
find_package(fastgltf CONFIG REQUIRED)              # fastgltf::fastgltf
find_package(simdjson CONFIG REQUIRED)              # simdjson::simdjson (fastgltf's extras callback; decision 0009)
find_package(xxHash CONFIG REQUIRED)                # xxHash::xxhash (the package sections' hashes; decision 0193)
find_package(meshoptimizer CONFIG REQUIRED)         # meshoptimizer::meshoptimizer
find_package(mikktspace CONFIG REQUIRED)            # mikktspace::mikktspace
find_package(Ktx CONFIG REQUIRED)                   # KTX::ktx
find_package(zstd CONFIG REQUIRED)                  # zstd::libzstd (the textures' levels inflated directly; decision 0194)
find_package(tinyexr CONFIG REQUIRED)               # unofficial::tinyexr::tinyexr

# M2 cooker: texture decoding and BC encoding (decision 0007). Used by tools/cooker only, never the engine.
find_package(directxtex CONFIG REQUIRED)            # Microsoft::DirectXTex
find_path(STB_INCLUDE_DIRS "stb_image.h" REQUIRED)  # stb (header-only)
add_library(vcpt_stb INTERFACE)
target_include_directories(vcpt_stb SYSTEM INTERFACE ${STB_INCLUDE_DIRS})

# Slang loads slang-glslang (SPIRV-Tools, for SPIR-V optimization and validation) and slang-glsl-module at run time.
# vcpkg's app-local deployment follows import tables, so it never copies them, and Windows would then find the
# Vulkan SDK's copies on PATH: a different Slang version. Every executable that compiles shaders gets the pinned ones
# copied beside it.
function(vcpt_deploy_slang_modules target)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:slang::slang-glslang>
            $<TARGET_FILE:slang::slang-glsl-module>
            $<TARGET_FILE_DIR:${target}>
        VERBATIM)
endfunction()
