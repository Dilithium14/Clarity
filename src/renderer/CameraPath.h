#pragma once

// A recorded camera path (decision 0095): the app records its camera frame by frame, with the frames marked while
// recording, so what shows in motion can be replayed exactly: by the app (--replay-path) and by the ghosting suite,
// against references.

#include "core/Error.h"
#include "renderer/SceneViews.h"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace vcpt::renderer {

// Where the scene's animation stood in a frame: the clip by index, its time in seconds, and how fast it played.
struct CameraPathAnimation {
    uint32_t clip = 0;
    float seconds = 0.0F;
    float speed = 0.0F; // 0: held
};

struct CameraPathFrame {
    Camera camera;
    float seconds = 0.0F;                         // the frame's time as the app measured it (its frame rate)
    float ev100 = 0.0F;                           // the exposure post applied
    bool marked = false;                          // marked while recording as showing the problem
    std::optional<CameraPathAnimation> animation; // none: the rest pose, or a path recorded before 2026-12-22
};

struct CameraPath {
    std::vector<std::string> packages; // the scene's packages by name, in load order
    std::string arguments;             // the app's command line, for the settings it ran with
    std::vector<CameraPathFrame> frames;
};

// A text file: a header line, the packages, the arguments, then one line a frame.
[[nodiscard]] Result<> writeCameraPath(const std::filesystem::path& file, const CameraPath& path);
[[nodiscard]] Result<CameraPath> readCameraPath(const std::filesystem::path& file);

// The camera as --camera takes it: x,y,z in meters, then yaw and pitch in degrees.
std::string cameraArgument(const Camera& camera);

// A summary to paste into a bug report: the file, its length, frame rate and speed, its start and end, and each
// marked frame with its time and camera.
std::string describeCameraPath(const CameraPath& path, const std::filesystem::path& file);

} // namespace vcpt::renderer
