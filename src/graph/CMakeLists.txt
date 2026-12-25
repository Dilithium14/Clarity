add_library(vcpt_graph STATIC
    GraphCompiler.cpp
    RenderGraph.cpp
    Usage.cpp)
vcpt_configure_target(vcpt_graph)
target_link_libraries(vcpt_graph PUBLIC vcpt_rhi)
