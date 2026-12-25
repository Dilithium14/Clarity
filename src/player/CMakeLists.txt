# The walking controller and its collision world (Box3D, decision 0114). The app links it; the renderer's libraries
# never do.
add_library(vcpt_player STATIC
    CollisionWorld.cpp
    PlayerController.cpp)
vcpt_configure_target(vcpt_player)
target_link_libraries(vcpt_player PUBLIC vcpt_core vcpt_package vcpt_box3d)
