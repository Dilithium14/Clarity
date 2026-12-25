# The ASan preset's vcpkg triplet (decision 0022): the project triplet, plus ASan for the ports vcpkg builds as static
# libraries in spite of the triplet's dynamic linkage. MSVC's STL annotates std::vector and std::string for ASan, and
# records whether it did in every object (#pragma detect_mismatch "annotate_vector" and "annotate_string"), so a static
# library built without ASan can't link into the ASan build. DLLs keep their own STL and don't take part.
include("${CMAKE_CURRENT_LIST_DIR}/x64-windows-vcpt.cmake")

# tinyexr (EXR output, M4) is a static library. Its debug build keeps vcpkg's /MDd and debug info but drops /RTC1,
# which /fsanitize=address can't be combined with.
if(PORT STREQUAL "tinyexr")
    set(VCPKG_C_FLAGS "/fsanitize=address")
    set(VCPKG_CXX_FLAGS "/fsanitize=address")
    set(VCPKG_CMAKE_CONFIGURE_OPTIONS_DEBUG
        "-DCMAKE_CXX_FLAGS_DEBUG=/MDd /Z7 /Od /Ob0"
        "-DCMAKE_C_FLAGS_DEBUG=/MDd /Z7 /Od /Ob0")
endif()
