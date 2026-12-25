# The BSDF table generator (decision 0014): runs the table kernels on the GPU and writes data/luts/bsdf_tables.bin.
# Run by hand when the BSDF code the tables integrate changes; see data/luts/README.md.
add_executable(vcpt_lutgen
    main.cpp)
vcpt_configure_target(vcpt_lutgen)
target_link_libraries(vcpt_lutgen PRIVATE vcpt_renderer)
target_compile_definitions(vcpt_lutgen PRIVATE VCPT_SHADER_DIR="${PROJECT_SOURCE_DIR}/shaders")
vcpt_deploy_slang_modules(vcpt_lutgen)
