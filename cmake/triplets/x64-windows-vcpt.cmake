# The project's vcpkg triplet: vcpkg's built-in x64-windows, plus per-port build options (decision 0004).
set(VCPKG_TARGET_ARCHITECTURE x64)
set(VCPKG_CRT_LINKAGE dynamic)
set(VCPKG_LIBRARY_LINKAGE dynamic)

# Tracy's client listens on localhost only and never announces itself on the LAN; the profiler runs on this machine.
# Callstack support is off: its startup SymInitialize scan of every loaded module races with the GPU driver loading
# DLLs on other threads and intermittently fails, and DbgHelp, which isn't thread-safe, is also used by ASan reports.
if(PORT STREQUAL "tracy")
    list(APPEND VCPKG_CMAKE_CONFIGURE_OPTIONS
        -DTRACY_ONLY_LOCALHOST=ON
        -DTRACY_NO_BROADCAST=ON
        -DTRACY_NO_CALLSTACK=ON)
endif()

# DirectXTex's BC7 and BC6H encoders are tight SIMD loops that run many times slower unoptimized: a cold cook of
# Sponza's textures with the debug presets' cooker was on course for about 20 minutes (33 of 69 textures in the first
# 10). Its debug build is compiled with optimization
# but keeps the debug CRT (/MDd) and its iterator debugging level, so it still links with the debug presets' code.
# The command-line values take precedence over the defaults vcpkg's toolchain would set (/Od /RTC1, and /RTC1 can't be
# combined with /O2).
if(PORT STREQUAL "directxtex")
    set(VCPKG_CMAKE_CONFIGURE_OPTIONS_DEBUG
        "-DCMAKE_CXX_FLAGS_DEBUG=/MDd /Z7 /O2 /Ob2"
        "-DCMAKE_C_FLAGS_DEBUG=/MDd /Z7 /O2 /Ob2")
endif()
