# Test helpers both test executables share: statistics, the independent BSDF reference for the BSDF and furnace
# tests, and random emitters for the light BVH's.
add_library(vcpt_test_common STATIC
    common/BsdfReference.cpp
    common/RandomEmitters.cpp
    common/Statistics.cpp)
vcpt_configure_target(vcpt_test_common)
target_include_directories(vcpt_test_common PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vcpt_test_common PUBLIC vcpt_core vcpt_package)

add_executable(vcpt_tests
    unit/TestMain.cpp
    unit/AliasTableTests.cpp
    unit/PairingTextureTests.cpp
    unit/BsdfReferenceTests.cpp
    unit/ExrFileTests.cpp
    unit/BsdfTablesTests.cpp
    unit/CookerTests.cpp
    unit/CoreTests.cpp
    unit/DeletionQueueTests.cpp
    unit/DeviceRequirementsTests.cpp
    unit/EmissionAverageTests.cpp
    unit/EmissionProfileTests.cpp
    unit/EmitterPiecesTests.cpp
    unit/FormatsTests.cpp
    unit/GraphCompilerTests.cpp
    unit/HashGridTests.cpp
    unit/HandleTests.cpp
    unit/LayoutCheckTests.cpp
    unit/LightBvhTests.cpp
    unit/MathTests.cpp
    unit/PackageTests.cpp
    unit/PackingTests.cpp
    unit/PlayerTests.cpp
    unit/RadianceCacheTests.cpp
    unit/ReservoirTests.cpp
    unit/RendererTests.cpp
    unit/SceneGraphTests.cpp
    unit/ShaderCompilerTests.cpp
    unit/SobolTests.cpp
    unit/StatisticsTests.cpp
    unit/TextureCookingTests.cpp
    unit/ToolchainTests.cpp)
vcpt_configure_target(vcpt_tests)
target_link_libraries(vcpt_tests PRIVATE vcpt_renderer vcpt_scene vcpt_player vcpt_cooker_lib vcpt_shared vcpt_test_common
    doctest::doctest KTX::ktx)
target_compile_definitions(vcpt_tests PRIVATE
    VCPT_SHADER_DIR="${PROJECT_SOURCE_DIR}/shaders"
    VCPT_SHADER_CACHE="${VCPT_SHADER_CACHE}"
    VCPT_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets"
    VCPT_DATA_DIR="${PROJECT_SOURCE_DIR}/data"
    VCPT_COOKED_DIR="${VCPT_COOKED_DIR}")
vcpt_deploy_slang_modules(vcpt_tests)
# The unit tests read the scenes the build cooked.
add_dependencies(vcpt_tests vcpt_test_scenes)

add_test(NAME unit COMMAND vcpt_tests --reporters=console --no-intro)

# GPU tests: each case brings up a headless device with core and synchronization validation and fails on any
# validation message. Label "gpu", so a machine without a suitable GPU can skip them with -LE gpu.
add_executable(vcpt_gpu_tests
    gpu/AccelerationStructureTests.cpp
    gpu/BsdfTests.cpp
    gpu/CacheTrainingTests.cpp
    gpu/DenoiseTests.cpp
    gpu/DeterminismTests.cpp
    gpu/FiniteCheckTests.cpp
    gpu/GpuAssistedValidationTests.cpp
    gpu/HistoryConfidenceTests.cpp
    gpu/GpuContext.cpp
    gpu/GhostingSuite.cpp
    gpu/GhostingTests.cpp
    gpu/GpuSceneTests.cpp
    gpu/LightGroupTests.cpp
    gpu/LightGuideTests.cpp
    gpu/HotReloadTests.cpp
    gpu/IndirectTests.cpp
    gpu/LayoutTests.cpp
    gpu/MitsubaComparisonTests.cpp
    gpu/MotionTests.cpp
    gpu/MovingEmitterTests.cpp
    gpu/PipelineTests.cpp
    gpu/PostTests.cpp
    gpu/PrimaryRayTests.cpp
    gpu/RadianceCacheEntryTests.cpp
    gpu/RadianceCacheTests.cpp
    gpu/RealtimeTests.cpp
    gpu/ReplacementTests.cpp
    gpu/ResolveTests.cpp
    gpu/RestirTests.cpp
    gpu/ReferenceRunner.cpp
    gpu/ReferenceTests.cpp
    gpu/RenderedFurnaceTests.cpp
    gpu/RenderGraphTests.cpp
    gpu/ResourceTests.cpp
    gpu/SamplingTests.cpp
    gpu/StandardBsdfTests.cpp
    gpu/TestPatternTests.cpp
    gpu/TextureFootprintTests.cpp
    gpu/TextureUploadTests.cpp
    unit/TestMain.cpp)
vcpt_configure_target(vcpt_gpu_tests)
target_link_libraries(vcpt_gpu_tests PRIVATE vcpt_renderer vcpt_shared vcpt_cooker_lib vcpt_test_common KTX::ktx
    vcpt_flip vcpt_gt7_sample simdjson::simdjson doctest::doctest)
target_compile_definitions(vcpt_gpu_tests PRIVATE
    VCPT_SHADER_DIR="${PROJECT_SOURCE_DIR}/shaders"
    VCPT_SHADER_CACHE="${VCPT_SHADER_CACHE}"
    VCPT_COOKED_DIR="${VCPT_COOKED_DIR}"
    VCPT_BASELINE_DIR="${PROJECT_SOURCE_DIR}/tests/baselines"
    VCPT_GHOSTING_CACHE_DIR="${PROJECT_SOURCE_DIR}/out/ghosting-cache"
    VCPT_TEST_PIPELINE_CACHE_DIR="${PROJECT_SOURCE_DIR}/out/pipeline-cache/tests"
    VCPT_ASSET_DIR="${PROJECT_SOURCE_DIR}/assets"
    VCPT_DATA_DIR="${PROJECT_SOURCE_DIR}/data")
vcpt_deploy_slang_modules(vcpt_gpu_tests)
# The GPU scene tests load the scenes the build cooked.
add_dependencies(vcpt_gpu_tests vcpt_test_scenes)

# In separate entries, so each stays well inside the hang guard below as the suite grows (it reached 85 s as one entry
# in M5), and so they balance when ctest runs them in parallel (decisions 0031 and 0093: none past about a minute alone in
# release): the BSDF tests, the reference's rendered tests, the light sampling tests, ReSTIR's convergence tests in four
# (no reuse, MCMC mutations, temporal, spatial), its lag tests in two (light groups, moving lights), the indirect path's
# in six (ReSTIR GI's, the dispersed caustics', and the radiance cache's bias, thin wall and light change tests on their
# own), the light guide's (its convergence tests), the shared reprojection's, the denoiser's bias tests (one per scene), normal detail's, and the rest.
add_test(NAME gpu_bsdf COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*BsdfTests.cpp")
add_test(NAME gpu_reference
    COMMAND vcpt_gpu_tests --reporters=console --no-intro
        "-sf=*ReferenceTests.cpp,*RenderedFurnaceTests.cpp,*LightGroupTests.cpp")
add_test(NAME gpu_sampling COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*SamplingTests.cpp")
add_test(NAME gpu_restir COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*RestirTests.cpp"
    "-tce=*temporal*,*spatial*,*lag*,*MCMC*")
add_test(NAME gpu_restir_mcmc
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*RestirTests.cpp" "-tc=*MCMC*")
add_test(NAME gpu_restir_temporal
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*RestirTests.cpp" "-tc=*temporal*"
        "-tce=*spatial*,*lag*")
add_test(NAME gpu_restir_spatial
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*RestirTests.cpp" "-tc=*spatial*" "-tce=*lag*")
add_test(NAME gpu_restir_lag
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*RestirTests.cpp" "-tc=*lag*" "-tce=*moving*")
add_test(NAME gpu_restir_lag_moving
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*RestirTests.cpp" "-tc=*lag behind moving*")
add_test(NAME gpu_indirect
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*IndirectTests.cpp"
        "-tce=ReSTIR GI*,*stays within its measured bias*,*leak through the thin wall*,*follows a light group*,*follows a package of lights*,Dispersed caustics*")
# The dispersed caustics' colors against the reference, 8 x 512 frames a side each: about four minutes.
add_test(NAME gpu_dispersed_caustics
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*IndirectTests.cpp" "-tc=Dispersed caustics*")
add_test(NAME gpu_restir_gi
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*IndirectTests.cpp" "-tc=ReSTIR GI*")
add_test(NAME gpu_indirect_cache_bias
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*IndirectTests.cpp"
        "-tc=*stays within its measured bias*")
add_test(NAME gpu_indirect_cache_leak
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*IndirectTests.cpp"
        "-tc=*leak through the thin wall*")
add_test(NAME gpu_indirect_cache_light
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*IndirectTests.cpp"
        "-tc=*follows a light group*,*follows a package of lights*")
add_test(NAME gpu_light_guide COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*LightGuideTests.cpp")
# The denoiser's bias test (M8 step 4): 72 warmed runs of the real-time frame per scene, on its own so the catch-all
# stays short, and one entry per scene so they run in parallel (as one entry it reached its 600 s guard in debug while
# clang-tidy ran alongside).
foreach(scene IN ITEMS cornell_box light_groups mirror_corridor)
    add_test(NAME gpu_denoise_bias_${scene}
        COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*DenoiseTests.cpp" "-tc=*measured bias*: ${scene}")
    set_tests_properties(gpu_denoise_bias_${scene} PROPERTIES TIMEOUT 600)
endforeach()
# Normal detail through the denoiser (decision 0091: the bumpy wall's reference and two runs a side) and virtual
# motion's confidence (decision 0092: three moves past the glossy bumps), on their own so the catch-all stays inside
# the hang guard (it reached 115 s without them).
add_test(NAME gpu_normal_detail
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*ResolveTests.cpp" "-tc=normal detail*,virtual motion*")
# The rest of the denoiser's and the resolve's tests, out of the catch-all (2026-10-29: 16 of its 42 s alone; it reached
# its 120 s guard on four presets under -AllPresets, and once in the fast tier).
add_test(NAME gpu_resolve_denoise
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*ResolveTests.cpp,*DenoiseTests.cpp"
        "-tce=*denoiser's temporal accumulation stays*,normal detail*,virtual motion*,*smooth clear coat*")
# The clear coat's, on its own for a cold cache: it builds the material layers' pipelines (108 s; 10 s warm).
add_test(NAME gpu_clear_coat
    COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*ResolveTests.cpp" "-tc=*smooth clear coat*")
set_tests_properties(gpu_clear_coat PROPERTIES LABELS gpu TIMEOUT 300)
# The shared reprojection's tests, out of the catch-all (2026-12-18: 28 of its 49 s alone; it reached its 120 s guard on a
# cold shader cache with nothing beside it).
add_test(NAME gpu_realtime COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*RealtimeTests.cpp")
set_tests_properties(gpu_realtime PROPERTIES LABELS gpu TIMEOUT 120)
add_test(NAME gpu
    COMMAND vcpt_gpu_tests --reporters=console --no-intro
        "-sfe=*BsdfTests.cpp,*ReferenceTests.cpp,*RenderedFurnaceTests.cpp,*LightGroupTests.cpp,*SamplingTests.cpp,*RestirTests.cpp,*IndirectTests.cpp,*LightGuideTests.cpp,*ResolveTests.cpp,*DenoiseTests.cpp,*GpuAssistedValidationTests.cpp,*DeterminismTests.cpp,*HistoryConfidenceTests.cpp,*ReplacementTests.cpp,*CacheTrainingTests.cpp,*MotionTests.cpp,*RealtimeTests.cpp")
set_tests_properties(gpu gpu_resolve_denoise gpu_bsdf gpu_reference gpu_sampling gpu_restir gpu_restir_mcmc gpu_restir_gi
    gpu_restir_temporal gpu_restir_spatial
    gpu_denoise_bias_cornell_box gpu_denoise_bias_light_groups gpu_denoise_bias_mirror_corridor gpu_normal_detail
    gpu_restir_lag gpu_restir_lag_moving gpu_indirect gpu_dispersed_caustics gpu_indirect_cache_bias gpu_indirect_cache_leak
    gpu_indirect_cache_light gpu_light_guide PROPERTIES
    LABELS gpu)

# The glass scenes' frames and reference under GPU-assisted validation (decision 0179): 85 s warm, about 10 minutes
# the first time (the driver compiles every instrumented pipeline), so on demand and at milestones, not in the fast
# tier: ctest --preset windows-msvc-release -L gpuav. VCPT_GPU_AV=1 runs any other GPU test under it too.
add_test(NAME gpu_av COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*GpuAssistedValidationTests.cpp")
set_tests_properties(gpu_av PROPERTIES LABELS "gpu;gpuav" TIMEOUT 1200)
# Races inside a dispatch (the same decision): the same frames twice, bit for bit; 19 s warm.
add_test(NAME gpu_determinism COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*DeterminismTests.cpp"
    "-tce=the material layers' lists*")
set_tests_properties(gpu_determinism PROPERTIES LABELS gpu TIMEOUT 120)
# The layer lists (decision 0250), apart: the only case there that builds the layered pipelines, minutes on a cold
# shader cache.
add_test(NAME gpu_layer_lists COMMAND vcpt_gpu_tests --reporters=console --no-intro "-tc=the material layers' lists*")
set_tests_properties(gpu_layer_lists PROPERTIES LABELS gpu TIMEOUT 300)
# History confidence's stage 1 (the design notes): exactly 1 when still, low where a light went off.
add_test(NAME gpu_confidence COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*HistoryConfidenceTests.cpp")
set_tests_properties(gpu_confidence PROPERTIES LABELS gpu TIMEOUT 120)

# The motion vectors' heatmaps (Sponza, the mirror and glass rooms' strafes), out of the catch-all (2026-12-10: with
# the curved double-sided mirror's strafe it passed 60 s alone and reached its 120 s guard in the fast tier).
add_test(NAME gpu_motion COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*MotionTests.cpp")
set_tests_properties(gpu_motion PROPERTIES LABELS gpu TIMEOUT 300)
# Primary surface replacement where decisions 0202 and 0203 fixed it by eye, on glass_seams.
add_test(NAME gpu_replacement COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*ReplacementTests.cpp"
    "-tce=*glass layer*,*leftover light averages*,*leftover light's brightness*")
set_tests_properties(gpu_replacement PROPERTIES LABELS gpu TIMEOUT 300)
# The glass's leftover light as a layer (the design notes; decisions 0216 and 0224), out of gpu_replacement
# (2026-12-12: with the curved faces' history case it passed 176 s alone and reached its 300 s guard beside the scene
# entries).
add_test(NAME gpu_glass_layer COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*ReplacementTests.cpp"
    "-tc=*glass layer*,*leftover light averages*,*leftover light's brightness*")
set_tests_properties(gpu_glass_layer PROPERTIES LABELS gpu TIMEOUT 300)
# The radiance cache's training where decisions 0204 and 0205 fixed it, each against its switch.
add_test(NAME gpu_cache_training COMMAND vcpt_gpu_tests --reporters=console --no-intro "-sf=*CacheTrainingTests.cpp")
set_tests_properties(gpu_cache_training PROPERTIES LABELS gpu TIMEOUT 300)

# Smoke runs: bring up the device and run frames (submission, timeline, and for the windowed run the swapchain, UI
# and a resize), failing on any validation message. The windowed run opens a window for a moment and carries the
# "window" label, so a session without a desktop can skip it with: ctest --preset <preset> -LE window
# Each runs once with the default conservative barriers and once with precise ones. Each builds its pipelines on two
# threads: ctest runs eight at once, and on a cold shader cache eight apps of eight Slang sessions each would need
# about 40 GB. --validation makes a missing layer a failure, not a run without validation.
set(vcpt_smoke_threads --pipeline-threads 2 --validation)
add_test(NAME smoke_headless COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 5)
add_test(NAME smoke_headless_precise
    COMMAND vcpt_app ${vcpt_smoke_threads}
        --headless --frames 5 --sync precise --timings-csv ${CMAKE_CURRENT_BINARY_DIR}/smoke_timings.csv)
add_test(NAME smoke_windowed COMMAND vcpt_app ${vcpt_smoke_threads} --frames 8 --exercise-resize --test-pattern)
add_test(NAME smoke_windowed_precise COMMAND vcpt_app ${vcpt_smoke_threads} --frames 8 --exercise-resize --test-pattern
        --sync precise)
# The same with the Cornell box traced (primary rays and a debug view), which the build cooks.
add_test(NAME smoke_scene_headless
    COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 5 --sync precise --view geometric-normal
        --scene ${VCPT_COOKED_DIR}/cornell_box.vcscene)
# The reference mode past its sample limit (frames that only display the means), with the debug environment on, its
# NaN and Inf checks (debug builds) and its EXR output.
add_test(NAME smoke_reference_headless
    COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 8 --sync precise --reference --spp 5 --environment 0.5
        --scene ${VCPT_COOKED_DIR}/cornell_box.vcscene --reference-exr ${CMAKE_CURRENT_BINARY_DIR}/smoke_reference.exr)
# The timing prototype (M4 step 9): the real frame's eight rays per pixel with dummy shading, validation-clean.
add_test(NAME smoke_prototype_headless
    COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 5 --sync precise --prototype --size 640x360
        --scene ${VCPT_COOKED_DIR}/cornell_box.vcscene)
# Two packages side by side in the reference mode (decision 0019), the skinned one unloaded at frame 2 and loaded again
# at frame 4, with the light BVH rebuilt each time and sampled (M5), validation-clean.
add_test(NAME smoke_packages_headless
    COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 8 --sync precise --reference --spp 8 --exercise-packages
        --scene ${VCPT_COOKED_DIR}/cornell_box.vcscene --scene ${VCPT_COOKED_DIR}/skinned_bar.vcscene)
# Light groups from the command line (M5): one switched off and one tinted, in the reference mode and its EXR sidecar.
add_test(NAME smoke_light_groups_headless
    COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 4 --sync precise --reference --spp 4
        --scene ${VCPT_COOKED_DIR}/light_groups.vcscene --light-group left=0 --light-group right=1,0.5,0.25
        --reference-exr ${CMAKE_CURRENT_BINARY_DIR}/smoke_light_groups.exr)
# Moving emitters (M5): an animated and a skinned emitter in the reference mode, the light BVH refit every frame.
add_test(NAME smoke_moving_lights_headless
    COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 6 --sync precise --reference --spp 6 --animation move
        --scene ${VCPT_COOKED_DIR}/moving_lights.vcscene)
# The real-time frame (M6) over a few frames, validation-clean, in each of its views: the lit view (the default, which
# a first version failed: its reprojection result had no reader) and the reprojection view.
add_test(NAME smoke_realtime_headless
    COMMAND vcpt_app ${vcpt_smoke_threads}
        --headless --frames 4 --sync precise --realtime --scene ${VCPT_COOKED_DIR}/cornell_box.vcscene)
add_test(NAME smoke_realtime_reprojection_headless
    COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 4 --sync precise --realtime --realtime-view reprojection
        --scene ${VCPT_COOKED_DIR}/cornell_box.vcscene)
add_test(NAME smoke_scene_windowed
    COMMAND vcpt_app ${vcpt_smoke_threads} --frames 8 --exercise-resize --scene ${VCPT_COOKED_DIR}/cornell_box.vcscene)
# The real-time frame's samples per pixel (decision 0226): subframes that acquire no image beside the presented one,
# through the window's resizes.
add_test(NAME smoke_realtime_spp_windowed
    COMMAND vcpt_app ${vcpt_smoke_threads} --frames 8 --exercise-resize --sync precise --realtime --realtime-spp 3
        --scene ${VCPT_COOKED_DIR}/cornell_box.vcscene)
set_tests_properties(smoke_windowed smoke_windowed_precise smoke_scene_windowed smoke_realtime_spp_windowed
    PROPERTIES LABELS window)

# The downloaded scenes (decision 0008) must cook cleanly. Label "assets": check.ps1 skips them, visibly, when
# scripts/fetch-assets.ps1 hasn't run. --if-changed re-cooks only when the cooker or the asset's files changed since
# the last cook (decision 0031): the debug cooker takes 28 s on Sponza.
add_test(NAME cook_sponza COMMAND vcpt_cooker
    ${PROJECT_SOURCE_DIR}/assets/external/khronos/Sponza/Sponza.gltf ${VCPT_COOKED_DIR}/sponza.vcscene
    --cache ${VCPT_TEXTURE_CACHE} --if-changed)
add_test(NAME cook_fox COMMAND vcpt_cooker
    ${PROJECT_SOURCE_DIR}/assets/external/khronos/Fox/Fox.gltf ${VCPT_COOKED_DIR}/fox.vcscene
    --cache ${VCPT_TEXTURE_CACHE} --if-changed)
# A cold texture cache means encoding every texture: Sponza's 69 take about a minute with quick BC7 (decision 0010).
set_tests_properties(cook_sponza cook_fox PROPERTIES LABELS assets TIMEOUT 600)
# Sponza on the GPU: the GPU scene at full size, once cook_sponza has written the package.
add_test(NAME gpu_sponza COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip -tc=Sponza*)
set_tests_properties(cook_sponza PROPERTIES FIXTURES_SETUP sponza_package)
set_tests_properties(gpu_sponza PROPERTIES LABELS "gpu;assets" FIXTURES_REQUIRED sponza_package TIMEOUT 300)
# Sponza lit by its overlay (decisions 0018 and 0019): two packages in the reference mode, with its NaN and Inf checks
# (debug builds), validation-clean.
add_test(NAME smoke_sponza_lit_headless
    COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 8 --sync precise --reference --spp 8
        --scene ${VCPT_COOKED_DIR}/sponza.vcscene --scene ${VCPT_COOKED_DIR}/sponza_lights.vcscene)
# And with M4's light sampling, the alias table choosing among its 386 emitters and points picked by area, instead of
# the light BVH and solid angle (the defaults since decisions 0025 and 0026).
add_test(NAME smoke_sponza_lit_alias_headless
    COMMAND vcpt_app ${vcpt_smoke_threads}
        --headless --frames 8 --sync precise --reference --spp 8 --light-selection alias
        --triangle-sampling area
        --scene ${VCPT_COOKED_DIR}/sponza.vcscene --scene ${VCPT_COOKED_DIR}/sponza_lights.vcscene)
set_tests_properties(smoke_sponza_lit_headless smoke_sponza_lit_alias_headless
    PROPERTIES LABELS assets FIXTURES_REQUIRED sponza_package TIMEOUT 300)
# The Fox on the GPU: skinning every clip, checked against the CPU, once cook_fox has written the package.
add_test(NAME gpu_fox COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip -tc=*Fox*)
set_tests_properties(cook_fox PROPERTIES FIXTURES_SETUP fox_package)
set_tests_properties(gpu_fox PROPERTIES LABELS "gpu;assets" FIXTURES_REQUIRED fox_package TIMEOUT 300)
# The Backrooms test scene (the design notes): its export, written by
# tools/blender/export_backrooms.py, cooks cleanly, then runs validation-clean in the real-time mode and the reference,
# its light-only and display-only emitters included (decision 0100). A cold texture cache means encoding its 12 4K
# textures: 502 s with the release cooker. The Calabi-Yau surface hangs at its empty (decision 0245), in the
# scene's CalabiYauMetal where it has one.
add_test(NAME cook_backrooms COMMAND vcpt_cooker
    ${PROJECT_SOURCE_DIR}/assets/backrooms/export/backrooms.gltf ${VCPT_COOKED_DIR}/backrooms.vcscene
    --attach CalabiYauManifold=${PROJECT_SOURCE_DIR}/assets/generated/calabi_yau_surface.gltf
    --attach-material CalabiYauMetal
    --cache ${VCPT_TEXTURE_CACHE} --if-changed)
set_tests_properties(cook_backrooms PROPERTIES LABELS assets TIMEOUT 1800 FIXTURES_SETUP backrooms_package)
# The Backrooms without its glass showcase (the .blend's GlassShowcase collection, named in backrooms_glass_showcase.txt):
# the wood floor tests look at the gymnasium, where the showcase stands in their view and its light falls on the floor.
add_test(NAME cook_backrooms_no_glass COMMAND vcpt_cooker
    ${PROJECT_SOURCE_DIR}/assets/backrooms/export/backrooms.gltf ${VCPT_COOKED_DIR}/backrooms_no_glass.vcscene
    --cache ${VCPT_TEXTURE_CACHE} --drop-meshes ${CMAKE_CURRENT_SOURCE_DIR}/backrooms_glass_showcase.txt --if-changed)
set_tests_properties(cook_backrooms_no_glass PROPERTIES LABELS assets TIMEOUT 1800
    FIXTURES_SETUP backrooms_no_glass_package)
add_test(NAME smoke_backrooms_headless
    COMMAND vcpt_app ${vcpt_smoke_threads}
        --headless --frames 8 --sync precise --realtime --scene ${VCPT_COOKED_DIR}/backrooms.vcscene)
add_test(NAME smoke_backrooms_reference_headless
    COMMAND vcpt_app ${vcpt_smoke_threads} --headless --frames 8 --sync precise --reference --spp 8
        --scene ${VCPT_COOKED_DIR}/backrooms.vcscene)
set_tests_properties(smoke_backrooms_headless smoke_backrooms_reference_headless
    PROPERTIES LABELS assets FIXTURES_REQUIRED backrooms_package TIMEOUT 300)
# The Backrooms on the GPU: ReSTIR GI at the thin wall's base, at 1440p (decision 0101).
add_test(NAME gpu_backrooms COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip "-tc=Backrooms*")
set_tests_properties(gpu_backrooms PROPERTIES LABELS "gpu;assets" FIXTURES_REQUIRED backrooms_package TIMEOUT 600)
# The Backrooms' metal room at 1080p: blobs in the cube's reflection (decision 0124), and with near-mirrors replaced,
# Suzanne's highlights settling on a still view (decision 0130), keeping their history in the moving resolve, and
# settling as soon as a pan stops (decision 0132), and her reflections keeping their highlights in a strafe (decision
# 0133); the lobe filter keeping the cube's edges (decision 0134); the firefly clamp keeping Suzanne's highlights
# through curved mirrors (decision 0217), and its repaid light (fireflyClampRepayFrames). Its own entry: gpu_backrooms already takes most of
# its time limit in the suite.
add_test(NAME gpu_metal_room COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip "-tc=metal room:*")
set_tests_properties(gpu_metal_room PROPERTIES LABELS "gpu;assets" FIXTURES_REQUIRED backrooms_package TIMEOUT 600)
# The Backrooms' gymnasium: ReSTIR GI on the glossy wood floor in motion, no sparkles along the walls (decision 0160).
add_test(NAME gpu_wood_floor COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip "-tc=wood floor:*")
set_tests_properties(gpu_wood_floor PROPERTIES LABELS "gpu;assets" FIXTURES_REQUIRED backrooms_no_glass_package
    TIMEOUT 600)
# The Backrooms' dark room behind the slit: the radiance cache's training holds its light at the reference's, with
# self-training or without (decision 0161).
add_test(NAME gpu_dark_room COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip "-tc=dark room:*")
set_tests_properties(gpu_dark_room PROPERTIES LABELS "gpu;assets" FIXTURES_REQUIRED backrooms_package TIMEOUT 600)
# The Backrooms' diamond bay: the glass layer's firefly guard keeps the gem's sparse reflections (decision 0219), and
# the troffers mirrored in the glass sphere keep their light (decision 0220).
add_test(NAME gpu_diamond_bay COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip "-tc=diamond bay:*")
set_tests_properties(gpu_diamond_bay PROPERTIES LABELS "gpu;assets" FIXTURES_REQUIRED backrooms_package TIMEOUT 600)
# Flicker on still views at native 1440p (M8 step 8c, GPU 8; decision 0094): three lit Sponza views, each its own entry,
# and five validation scenes in one, each view settled for 200 frames and measured over 120 (as one entry, 363 s in the
# fast tier's parallel run).
foreach(view IN ITEMS courtyard gallery roof)
    add_test(NAME gpu_flicker_sponza_${view} COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip
        "-tc=flicker on a still view stays within its measured bounds: sponza ${view}")
    set_tests_properties(gpu_flicker_sponza_${view} PROPERTIES
        LABELS "gpu;assets" FIXTURES_REQUIRED sponza_package TIMEOUT 600)
endforeach()
add_test(NAME gpu_flicker_scenes COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip
    "-tc=flicker on a still view stays within its measured bounds: *" "-tce=*: sponza *")
set_tests_properties(gpu_flicker_scenes PROPERTIES LABELS gpu TIMEOUT 600)
# The app playing the Fox's walk past a skinned BLAS rebuild, showing the motion heatmap (history images and buffers
# carried across frames), validation-clean.
add_test(NAME smoke_fox_headless
    COMMAND vcpt_app ${vcpt_smoke_threads}
        --headless --frames 70 --scene ${VCPT_COOKED_DIR}/fox.vcscene --animation Walk
        --view motion-heatmap)
set_tests_properties(smoke_fox_headless PROPERTIES LABELS assets FIXTURES_REQUIRED fox_package TIMEOUT 300)

# The reference against Mitsuba 3 on the validation scenes (the design notes, step 7): the plan
# runs this cross-validation at milestones, so it carries the label "image", which check.ps1 leaves out. Run it with
# ctest --preset <preset> -L image. The references are in tests/baselines/mitsuba/ (Git LFS), rendered by
# tools/scenes/export_mitsuba.py.
add_test(NAME image_mitsuba COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip "-tc=Mitsuba*")
set_tests_properties(image_mitsuba PROPERTIES LABELS "gpu;image" TIMEOUT 1800)

# The ghosting suite (M8 step 3; plan: Testing › Ghosting suite): scenarios at 1440p against converged references,
# which take hours to render the first time and come from out/ghosting-cache afterwards. Its scenarios skip themselves
# elsewhere; the label "ghosting" keeps it out of check.ps1. Run it in release with ctest --preset <preset> -L ghosting.
# Measurements (named "... (measurement)") run by name only: some need a recorded path or other input.
add_test(NAME ghosting COMMAND vcpt_gpu_tests --reporters=console --no-intro --no-skip "-tc=ghosting:*"
    "-tce=*(measurement)*")
set_tests_properties(ghosting PROPERTIES LABELS "gpu;ghosting" TIMEOUT 14400)

# A failed assertion must report and end the process, never wait on a dialog: under ctest that hangs the run. The
# message must appear, and the timeout catches a hang.
add_test(NAME failure_exits_without_dialog COMMAND vcpt_app --test-abort)
set_tests_properties(failure_exits_without_dialog PROPERTIES
    PASS_REGULAR_EXPRESSION "assertion failed: !options->testAbort"
    TIMEOUT 30)

# Nothing may hang the fast tier: every test has a time limit.
set_tests_properties(unit gpu gpu_resolve_denoise gpu_bsdf gpu_reference gpu_sampling smoke_headless smoke_headless_precise smoke_windowed
    smoke_windowed_precise
    smoke_scene_headless smoke_scene_windowed smoke_packages_headless smoke_prototype_headless smoke_light_groups_headless
    smoke_moving_lights_headless smoke_realtime_headless smoke_realtime_reprojection_headless smoke_realtime_spp_windowed
    PROPERTIES TIMEOUT 120)
# The GPU suite runs several times slower under ASan; its hang guard there is longer (decision 0022). gpu_sponza took
# 244 s of its 300 alone under ASan and timed out under -AllPresets' parallel run (2026-10-29).
if(VCPT_ENABLE_ASAN)
    set_tests_properties(gpu gpu_resolve_denoise gpu_bsdf gpu_reference gpu_sampling gpu_sponza PROPERTIES TIMEOUT 600)
endif()

# GPU entries declare what they share, in ctest resources budgeted by tests/gpu-resources.json (decision 0103).
# vram, in GiB, each entry's measured peak rounded up: eight entries at once could ask for over 20 GiB of the card's 16,
# and the driver then pages to system memory, the GPU busy at a third of its power and every entry several times slower
# until hang guards trip. scene, two slots: whole-scene entries render long 1440p frames, and the catch-all gpu entry,
# hundreds of short submissions queued behind them, takes both slots so it never runs beside one.
get_property(vcpt_all_tests DIRECTORY PROPERTY TESTS)
if(NOT EXISTS ${PROJECT_SOURCE_DIR}/assets/backrooms/export/backrooms.gltf)
    message(STATUS "The Backrooms' source isn't in this tree: its tests are disabled.")
    set(vcpt_no_backrooms ON)
endif()
set(vcpt_test_temp "${CMAKE_CURRENT_BINARY_DIR}/temp")
file(MAKE_DIRECTORY "${vcpt_test_temp}")
foreach(vcpt_test IN LISTS vcpt_all_tests)
    # Without the Backrooms' export (releases hold the scene cooked), the tests that cook it are disabled.
    get_test_property(${vcpt_test} FIXTURES_REQUIRED vcpt_requires)
    get_test_property(${vcpt_test} FIXTURES_SETUP vcpt_provides)
    if(vcpt_no_backrooms AND "${vcpt_requires};${vcpt_provides}" MATCHES "backrooms_")
        set_tests_properties(${vcpt_test} PROPERTIES DISABLED TRUE)
    endif()
    # The app lists the heap blocks still allocated at exit in debug builds (the debug CRT's leak check).
    if(vcpt_test MATCHES "^smoke_")
        set_tests_properties(${vcpt_test} PROPERTIES FAIL_REGULAR_EXPRESSION "Detected memory leaks")
    endif()
    if(vcpt_test MATCHES "^gpu")
        set_tests_properties(${vcpt_test} PROPERTIES RESOURCE_GROUPS "vram:1")
    endif()
    # Each entry of vcpt_gpu_tests keeps its own pipeline cache file (decision 0169).
    if(vcpt_test MATCHES "^(gpu|image_|ghosting)")
        set_property(TEST ${vcpt_test} APPEND PROPERTY ENVIRONMENT "VCPT_PIPELINE_CACHE_NAME=${vcpt_test}")
    endif()
    # Scratch files in this preset's own folder: in the system's, two presets' tests run at once deleted each other's.
    set_property(TEST ${vcpt_test} APPEND PROPERTY ENVIRONMENT "TMP=${vcpt_test_temp}" "TEMP=${vcpt_test_temp}"
        "TMPDIR=${vcpt_test_temp}")
endforeach()
set_tests_properties(gpu gpu_motion PROPERTIES RESOURCE_GROUPS "vram:1,scene:2")
set_tests_properties(gpu_indirect_cache_leak PROPERTIES RESOURCE_GROUPS "vram:3")
set_tests_properties(gpu_sponza PROPERTIES RESOURCE_GROUPS "vram:2,scene:1")
set_tests_properties(gpu_backrooms PROPERTIES RESOURCE_GROUPS "vram:6,scene:1")
set_tests_properties(gpu_metal_room PROPERTIES RESOURCE_GROUPS "vram:4,scene:1")
set_tests_properties(gpu_wood_floor PROPERTIES RESOURCE_GROUPS "vram:4,scene:1")
set_tests_properties(gpu_dark_room PROPERTIES RESOURCE_GROUPS "vram:4,scene:1")
set_tests_properties(gpu_diamond_bay PROPERTIES RESOURCE_GROUPS "vram:4,scene:1")
set_tests_properties(gpu_av PROPERTIES RESOURCE_GROUPS "vram:4,scene:1")
set_tests_properties(gpu_flicker_scenes gpu_flicker_sponza_courtyard gpu_flicker_sponza_gallery gpu_flicker_sponza_roof
    PROPERTIES RESOURCE_GROUPS "vram:4,scene:1")
