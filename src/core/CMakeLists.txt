add_library(vcpt_core STATIC
    Assert.cpp
    Files.cpp
    HashGrid.cpp
    Log.cpp
    Math.cpp
    Packing.cpp
    RadianceCache.cpp
    Reservoir.cpp
    Sobol.cpp)
vcpt_configure_target(vcpt_core)
target_include_directories(vcpt_core PUBLIC ${PROJECT_SOURCE_DIR}/src)
