#pragma once

#include <filesystem>

namespace vcpt::app {

// Where the app's files are. A release download carries them beside the executable, so it runs from any folder; a
// development build reads the source tree's and the build's, whose paths CMake compiles in.
struct DataPaths {
    std::filesystem::path shaders;     // the Slang sources, compiled at run time (decision 0006)
    std::filesystem::path shaderCache; // written: compiled SPIR-V
    std::filesystem::path data;        // the BSDF tables and the noise
    std::filesystem::path scenes;      // cooked .vcscene packages
    std::filesystem::path fonts;
};

// The folder beside the executable where it holds the shaders, else the development build's paths, which a build with
// VCPT_STANDALONE leaves empty: a published binary carries no path of the machine that built it.
DataPaths locateData();

// Whether this is a release download's build (VCPT_STANDALONE).
#ifdef VCPT_STANDALONE
inline constexpr bool kStandaloneBuild = true;
#else
inline constexpr bool kStandaloneBuild = false;
#endif

} // namespace vcpt::app
