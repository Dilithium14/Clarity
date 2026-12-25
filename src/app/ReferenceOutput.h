#pragma once

// The reference mode's output (the design notes, "EXR output"): the means as a float32 EXR, the
// total in the default layer and each component in its own, beside a JSON sidecar that says what was rendered.

#include "core/Error.h"
#include "renderer/Reference.h"
#include "renderer/Renderer.h"
#include "scene/GpuScene.h"

#include <filesystem>
#include <string>
#include <vector>

namespace vcpt::app {

struct ReferenceMetadata {
    std::string scene;  // the packages' paths, as given, joined by " + "
    std::string commit; // the source tree's HEAD at build time, "-dirty" with uncommitted changes
    renderer::Camera camera;
    renderer::ReferenceSettings settings;
    scene::AnimationState animation;
    std::vector<scene::LightGroup> lightGroups; // the named groups and their multipliers
};

// Writes `path` and `path` + ".json".
Result<> writeReferenceOutput(const std::filesystem::path& path, const renderer::Renderer::ReferenceCapture& capture,
                              const ReferenceMetadata& metadata);

// `text` as a JSON string literal, quotes included.
std::string jsonString(std::string_view text);

} // namespace vcpt::app
