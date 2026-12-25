# The offline cooker: glTF in, scene package out. The library holds everything, so unit tests can cook in process;
# the executable is a thin command line around it. Neither links any GPU code.
add_library(vcpt_cooker_lib STATIC
    Cooker.cpp
    EmissionAverage.cpp
    MeshCooking.cpp
    StbImage.cpp
    TextureCooking.cpp)
vcpt_configure_target(vcpt_cooker_lib)
target_include_directories(vcpt_cooker_lib PUBLIC ${PROJECT_SOURCE_DIR}/tools)
target_link_libraries(vcpt_cooker_lib
    PUBLIC vcpt_package
    PRIVATE fastgltf::fastgltf simdjson::simdjson meshoptimizer::meshoptimizer mikktspace::mikktspace
        Microsoft::DirectXTex KTX::ktx vcpt_stb Vulkan::Headers)

add_executable(vcpt_cooker
    main.cpp)
vcpt_configure_target(vcpt_cooker)
target_link_libraries(vcpt_cooker PRIVATE vcpt_cooker_lib)

# The generated test scenes (decision 0008) cook as part of the build, into VCPT_COOKED_DIR. Cooked textures are
# cached in VCPT_TEXTURE_CACHE, shared by every preset.
set(cooked_scenes)
foreach(scene IN ITEMS cornell_box alpha_quad textured_quad instancing skinned_bar white_furnace gray_furnace glass_furnace glass_spheres glass_spheres_smooth_shaded
        colored_glass pane_before_glass pane_pair_before_glass glass_slab_floor colored_slab_floor dispersive_glass dispersive_glass_metal dispersive_glass_mirror brilliant_diamond brushed_metal glossy_curves skinned_curves stretched_mirrors clear_coat coat_mirrors coat_parallax coat_views thin_glass thin_glass_invisible
        integrating_sphere smooth_sphere thin_wall grazing_emitter tiny_emitter mirror_corridor many_lights
        textured_emitter light_groups streamed_lamp spotlight moving_lights terminator_sphere grazing_mirror
        sponza_lights light_through_slot thin_pole corner_room glossy_floor bumpy_wall bumpy_floor calabi_yau calabi_yau_surface coat_under_pane glowing_glass glossy_bumps mirror_room
        curved_mirror_room curved_mirror_back glass_room glass_room_light_only glass_seams mirror_copies mirror_pane dispersive_mirror glass_on_emitter mirrored_glass_fallback glass_guide sheer_curtain crossing_object door_rooms spinning_fan swinging_lamp waving_figure light_only
        light_only_twin light_only_glossy
        cycles_calibration lit_crease receive_only receive_only_black receive_only_dark receive_only_dark_twin)
    set(source ${PROJECT_SOURCE_DIR}/assets/generated/${scene}.gltf)
    set(output ${VCPT_COOKED_DIR}/${scene}.vcscene)
    add_custom_command(
        OUTPUT ${output}
        COMMAND vcpt_cooker ${source} ${output} --cache ${VCPT_TEXTURE_CACHE}
        DEPENDS vcpt_cooker ${source}
        COMMENT "Cooking ${scene}.gltf"
        VERBATIM)
    list(APPEND cooked_scenes ${output})
endforeach()
add_custom_target(vcpt_test_scenes ALL DEPENDS ${cooked_scenes})
