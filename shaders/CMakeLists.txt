# The structs shared between C++ and Slang (shaders/shared/), as an include path for C++ targets. Shaders themselves
# are compiled at run time (decision 0006), so there's nothing to build here.
add_library(vcpt_shared INTERFACE)
target_include_directories(vcpt_shared INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vcpt_shared INTERFACE vcpt_core)
