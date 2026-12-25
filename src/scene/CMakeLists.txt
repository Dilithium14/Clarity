# The cooked scene package format, shared by the offline cooker and the engine. Depends on core only, so the cooker
# needs no GPU code.
add_library(vcpt_package STATIC
    AliasTable.cpp
    Animation.cpp
    EmissionProfile.cpp
    EmitterPieces.cpp
    LightBvh.cpp
    Package.cpp
    SceneGraph.cpp)
vcpt_configure_target(vcpt_package)
target_link_libraries(vcpt_package PUBLIC vcpt_core vcpt_shared PRIVATE xxHash::xxhash)

# The scene on the GPU: buffers, textures, acceleration structures, declared to the render graph each frame.
add_library(vcpt_scene STATIC
    GpuScene.cpp
    ScenePackage.cpp
    Ktx2.cpp)
vcpt_configure_target(vcpt_scene)
target_link_libraries(vcpt_scene PUBLIC vcpt_graph vcpt_package vcpt_shared PRIVATE KTX::ktx zstd::libzstd)
