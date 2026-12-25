# Build settings shared by every first-party target. Third-party and vendored code never gets these.

if(MSVC)
    # Debug info embedded in objects (/Z7) in every config: Release stays profilable with symbols, and Ninja's
    # parallel compiles never contend for a shared PDB. Release links with /DEBUG so a PDB is still written.
    set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT Embedded)
    add_link_options($<$<CONFIG:Release>:/DEBUG> $<$<CONFIG:Release>:/OPT:REF> $<$<CONFIG:Release>:/OPT:ICF>)
    if(VCPT_STANDALONE)
        add_link_options(/PDBALTPATH:%_PDB%) # the PDB's name alone, not its folder
    endif()
endif()

if(VCPT_ENABLE_ASAN)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
        message(FATAL_ERROR "VCPT_ENABLE_ASAN is only wired up for MSVC so far.")
    endif()
    # /RTC run-time checks are incompatible with /fsanitize=address.
    foreach(lang C CXX)
        string(REGEX REPLACE "/RTC[1csu]*" "" CMAKE_${lang}_FLAGS_DEBUG "${CMAKE_${lang}_FLAGS_DEBUG}")
    endforeach()
endif()

if(VCPT_COVERAGE)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "VCPT_COVERAGE needs clang-cl (clang's source-based coverage).")
    endif()
    # The profile runtime sits in clang's resource directory; link.exe isn't told where by the compile flags.
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} /clang:-print-resource-dir OUTPUT_VARIABLE vcpt_clang_resource_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(VCPT_PROFILE_RUNTIME "${vcpt_clang_resource_dir}/lib/windows/clang_rt.profile-x86_64.lib")
    if(NOT EXISTS "${VCPT_PROFILE_RUNTIME}")
        message(FATAL_ERROR "VCPT_COVERAGE: ${VCPT_PROFILE_RUNTIME} wasn't found.")
    endif()
endif()

# Applies warnings-as-errors, language settings and sanitizers to one first-party target.
function(vcpt_configure_target target)
    target_compile_features(${target} PUBLIC cxx_std_23)
    set_target_properties(${target} PROPERTIES COMPILE_WARNING_AS_ERROR ON)

    if(MSVC)
        # /W4 on clang-cl means -Wall -Wextra.
        target_compile_options(${target} PRIVATE /W4 /utf-8 /permissive-)
        if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
            target_compile_options(${target} PRIVATE /Zc:__cplusplus /Zc:preprocessor /Zc:inline)
            if(VCPT_STANDALONE) # assertions carry their file's path
                target_compile_options(${target} PRIVATE "/d1trimfile:${PROJECT_SOURCE_DIR}/"
                    "/d1trimfile:${PROJECT_BINARY_DIR}/")
            endif()
        endif()
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    # Vulkan structs are written as designated initializers naming only the fields that differ from zero, for
    # example {.sType = ...}. The language value-initializes the omitted members, so Clang 19's designated variant of
    # -Wmissing-field-initializers flags correct code. Plain positional aggregates keep the warning.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 19)
        target_compile_options(${target} PRIVATE -Wno-missing-designated-field-initializers)
    endif()

    # All Vulkan entry points come from volk, so no header may declare the static prototypes, whichever of
    # vulkan.h, vk_mem_alloc.h or volk.h a file happens to include first.
    target_compile_definitions(${target} PRIVATE VK_NO_PROTOTYPES)

    if(WIN32)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()

    if(VCPT_ENABLE_ASAN)
        target_compile_options(${target} PRIVATE /fsanitize=address)
    endif()

    if(VCPT_COVERAGE)
        target_compile_options(${target} PRIVATE -fprofile-instr-generate -fcoverage-mapping)
        target_link_libraries(${target} PRIVATE "${VCPT_PROFILE_RUNTIME}")
    endif()
endfunction()
