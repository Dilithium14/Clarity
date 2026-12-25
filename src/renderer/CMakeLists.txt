add_library(vcpt_renderer STATIC
    BlueNoise.cpp
    PairingTexture.cpp
    BsdfTables.cpp
    CameraPath.cpp
    ExrFile.cpp
    FiniteCheck.cpp
    Post.cpp
    PrototypeFrame.cpp
    LayeredPipeline.cpp
    RealtimeFrame.cpp
    Reference.cpp
    Renderer.cpp
    SceneViews.cpp)
vcpt_configure_target(vcpt_renderer)
target_link_libraries(vcpt_renderer PUBLIC vcpt_scene vcpt_shared PRIVATE unofficial::tinyexr::tinyexr vcpt_ltc_sheen)
