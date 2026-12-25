add_executable(vcpt_app
    CameraController.cpp
    DataPaths.cpp
    Gui.cpp
    ImageWrite.cpp
    LoadingScreen.cpp
    main.cpp
    PassTimings.cpp
    ReferenceOutput.cpp
    WalkMode.cpp
    Window.cpp)
if(WIN32)
    target_sources(vcpt_app PRIVATE VulkanClarity.manifest) # narrow paths are UTF-8
endif()
vcpt_configure_target(vcpt_app)
set_target_properties(vcpt_app PROPERTIES OUTPUT_NAME VulkanClarity)
target_link_libraries(vcpt_app PRIVATE vcpt_renderer vcpt_player SDL3::SDL3 imgui::imgui Tracy::TracyClient vcpt_stb)
if(VCPT_STANDALONE)
    target_compile_definitions(vcpt_app PRIVATE VCPT_STANDALONE)
endif()
# Read by DataPaths.cpp alone.
if(VCPT_STANDALONE)
    set_source_files_properties(DataPaths.cpp PROPERTIES COMPILE_DEFINITIONS
        "VCPT_SHADER_DIR=\"\";VCPT_SHADER_CACHE=\"\";VCPT_DATA_DIR=\"\";VCPT_COOKED_DIR=\"\";VCPT_FONT_DIR=\"\"")
else()
    set_source_files_properties(DataPaths.cpp PROPERTIES COMPILE_DEFINITIONS
        "VCPT_SHADER_DIR=\"${PROJECT_SOURCE_DIR}/shaders\";VCPT_SHADER_CACHE=\"${VCPT_SHADER_CACHE}\";VCPT_DATA_DIR=\"${PROJECT_SOURCE_DIR}/data\";VCPT_COOKED_DIR=\"${VCPT_COOKED_DIR}\";VCPT_FONT_DIR=\"${PROJECT_SOURCE_DIR}/third_party/plex-mono\"")
endif()
vcpt_deploy_slang_modules(vcpt_app)

# The commit the build came from, for the reference mode's EXR sidecar: regenerated on every build, so it can't go
# stale the way a configure-time value would after the next commit. A release download names its version
# instead.
set(vcpt_release "")
if(VCPT_STANDALONE)
    set(vcpt_release "release ${PROJECT_VERSION}")
endif()
set(VCPT_GIT_COMMIT_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/GitCommit.h)
add_custom_target(vcpt_git_commit
    COMMAND ${CMAKE_COMMAND} -DSOURCE_DIR=${PROJECT_SOURCE_DIR} -DOUTPUT=${VCPT_GIT_COMMIT_HEADER}
        "-DRELEASE=${vcpt_release}"
        -P ${PROJECT_SOURCE_DIR}/cmake/WriteGitCommit.cmake
    BYPRODUCTS ${VCPT_GIT_COMMIT_HEADER}
    COMMENT "Recording the git commit"
    VERBATIM)
add_dependencies(vcpt_app vcpt_git_commit)
target_include_directories(vcpt_app PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
