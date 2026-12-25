#include "app/DataPaths.h"

#include <SDL3/SDL_filesystem.h>

#include <system_error>

namespace vcpt::app {

DataPaths locateData() {
    const char* base = SDL_GetBasePath(); // UTF-8, cached by SDL
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): SDL's UTF-8 bytes as the char8_t path wants
    const std::filesystem::path beside(base != nullptr ? reinterpret_cast<const char8_t*>(base) : u8"");
    std::error_code error;
    // The build's own output folder holds no "shaders", so a development build never takes this branch.
    if (std::filesystem::is_directory(beside / "shaders", error)) {
        return {.shaders = beside / "shaders",
                .shaderCache = beside / "shader-cache",
                .data = beside / "data",
                .scenes = beside / "scenes",
                .fonts = beside / "fonts"};
    }
    return {.shaders = VCPT_SHADER_DIR,
            .shaderCache = VCPT_SHADER_CACHE,
            .data = VCPT_DATA_DIR,
            .scenes = VCPT_COOKED_DIR,
            .fonts = VCPT_FONT_DIR};
}

} // namespace vcpt::app
