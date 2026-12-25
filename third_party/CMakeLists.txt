# Vendored sources, built without the project's warning settings. Versions are recorded in README.md.

# Dear ImGui's Vulkan backend, compiled against volk instead of the Vulkan prototypes (decision 0003).
add_library(vcpt_imgui_impl_vulkan STATIC imgui_impl_vulkan/imgui_impl_vulkan.cpp)
target_include_directories(vcpt_imgui_impl_vulkan SYSTEM PUBLIC imgui_impl_vulkan)
target_compile_definitions(vcpt_imgui_impl_vulkan PUBLIC IMGUI_IMPL_VULKAN_USE_VOLK)
target_link_libraries(vcpt_imgui_impl_vulkan PUBLIC imgui::imgui volk::volk)

# NVIDIA FLIP, single header, for image tests.
add_library(vcpt_flip INTERFACE)
target_include_directories(vcpt_flip SYSTEM INTERFACE flip)

# Polyphony Digital's GT7 tone mapping sample, unmodified, as the oracle for the Slang port's test (decision 0059).
add_library(vcpt_gt7_sample INTERFACE)
target_include_directories(vcpt_gt7_sample SYSTEM INTERFACE gt7)

# Box3D, the library sources only, for the player controller's collision queries (decision 0114). Built as upstream's
# src/CMakeLists.txt builds it, minus its install and package-config rules: C17, AVX2 for wide8.c under MSVC, and no FMA
# contraction under clang, which keeps its math deterministic. Under clang-cl 19, wide8.c doesn't compile: intrin.h
# declares _xend plainly, then immintrin.h's rtmintrin.h defines it with target("rtm"), which C rejects as
# multiversioning. wide8.c is the 8-wide contact solver and manifolds, which a world that's never stepped doesn't run,
# so clang-cl builds without it (Box3D's own BOX3D_DISABLE_AVX2). Its heavy validation (BOX3D_VALIDATE) stays off; its
# asserts are on in debug builds.
file(GLOB VCPT_BOX3D_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/box3d/src/*.c)
add_library(vcpt_box3d STATIC ${VCPT_BOX3D_SOURCES})
target_include_directories(vcpt_box3d SYSTEM PUBLIC box3d/include)
target_include_directories(vcpt_box3d PRIVATE box3d/src)
set_target_properties(vcpt_box3d PROPERTIES C_STANDARD 17 C_STANDARD_REQUIRED YES C_EXTENSIONS YES)
if(MSVC)
    target_compile_options(vcpt_box3d PRIVATE /W0)
    if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
        set_source_files_properties(box3d/src/wide8.c PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    else()
        target_compile_options(vcpt_box3d PRIVATE /clang:-ffp-contract=off)
        target_compile_definitions(vcpt_box3d PRIVATE BOX3D_DISABLE_AVX2)
    endif()
    if(VCPT_ENABLE_ASAN)
        target_compile_options(vcpt_box3d PRIVATE /fsanitize=address)
    endif()
endif()

# ltc-sheen's fitted table for the sheen lobe (M10 step 5, decision 0192): the unmodified upstream file, included by
# our wrapper, which declares the names it defines.
add_library(vcpt_ltc_sheen STATIC ltc-sheen/vcpt_sheen_ltc_table.cpp)
target_include_directories(vcpt_ltc_sheen SYSTEM PUBLIC ltc-sheen)
target_compile_features(vcpt_ltc_sheen PUBLIC cxx_std_20)
if(MSVC)
    target_compile_options(vcpt_ltc_sheen PRIVATE /W0)
    if(VCPT_ENABLE_ASAN)
        target_compile_options(vcpt_ltc_sheen PRIVATE /fsanitize=address)
    endif()
endif()
