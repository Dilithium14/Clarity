#include "renderer/CameraPath.h"

#include "core/Math.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string_view>

namespace vcpt::renderer {

namespace {

constexpr std::string_view kHeader = "vcpt-camera-path 1";

float3 positionOf(const Camera& camera) {
    return {camera.viewToWorld[0][3], camera.viewToWorld[1][3], camera.viewToWorld[2][3]};
}

std::string animationText(const CameraPathAnimation& animation) {
    return std::format("clip {} at {:.2f} s, {}", animation.clip, animation.seconds,
                       animation.speed != 0.0F ? std::format("{:.2f}x speed", animation.speed) : "held");
}

} // namespace

Result<> writeCameraPath(const std::filesystem::path& file, const CameraPath& path) {
    std::error_code error;
    std::filesystem::create_directories(file.parent_path(), error);
    std::ofstream out(file);
    if (!out) {
        return makeError("can't write the camera path {}", file.string());
    }
    out << kHeader << '\n' << "packages";
    for (const std::string& package : path.packages) {
        out << ' ' << package;
    }
    out << '\n' << "arguments " << path.arguments << '\n';
    // frame <seconds> <ev100> <marked> <vertical fov> <viewToWorld, 12 values row by row>, and with an animation
    // <clip> <its time> <its speed>
    for (const CameraPathFrame& frame : path.frames) {
        out << std::format("frame {:.9g} {:.9g} {} {:.9g}", frame.seconds, frame.ev100, frame.marked ? 1 : 0,
                           frame.camera.verticalFov);
        for (uint32_t row = 0; row < 3; ++row) {
            for (uint32_t column = 0; column < 4; ++column) {
                out << std::format(" {:.9g}", frame.camera.viewToWorld[row][column]);
            }
        }
        if (frame.animation) {
            out << std::format(" {} {:.9g} {:.9g}", frame.animation->clip, frame.animation->seconds,
                               frame.animation->speed);
        }
        out << '\n';
    }
    if (!out) {
        return makeError("writing the camera path {} failed", file.string());
    }
    return {};
}

Result<CameraPath> readCameraPath(const std::filesystem::path& file) {
    std::ifstream in(file);
    if (!in) {
        return makeError("can't open the camera path {}", file.string());
    }
    std::string line;
    if (!std::getline(in, line) || line != kHeader) {
        return makeError("{} isn't a camera path (no '{}' header)", file.string(), kHeader);
    }
    CameraPath path;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string kind;
        fields >> kind;
        if (kind == "packages") {
            std::string package;
            while (fields >> package) {
                path.packages.push_back(package);
            }
        } else if (kind == "arguments") {
            path.arguments = line.size() > kind.size() + 1 ? line.substr(kind.size() + 1) : std::string();
        } else if (kind == "frame") {
            CameraPathFrame frame;
            int marked = 0;
            fields >> frame.seconds >> frame.ev100 >> marked >> frame.camera.verticalFov;
            for (uint32_t row = 0; row < 3; ++row) {
                for (uint32_t column = 0; column < 4; ++column) {
                    fields >> frame.camera.viewToWorld[row][column];
                }
            }
            if (!fields) {
                return makeError("{}: frame {} is malformed", file.string(), path.frames.size());
            }
            frame.marked = marked != 0;
            if (CameraPathAnimation animation; fields >> animation.clip) {
                if (!(fields >> animation.seconds >> animation.speed)) {
                    return makeError("{}: frame {}'s animation is malformed", file.string(), path.frames.size());
                }
                frame.animation = animation;
            }
            path.frames.push_back(frame);
        } else if (!kind.empty()) {
            return makeError("{}: unknown line '{}'", file.string(), kind);
        }
    }
    return path;
}

std::string cameraArgument(const Camera& camera) {
    constexpr float kDegreesPerRadian = 180.0F / std::numbers::pi_v<float>;
    const float3 position = positionOf(camera);
    // The view looks down camera space's -z: yaw 0 looks down world -z, 90 down -x (CameraController's convention).
    const float3 forward{-camera.viewToWorld[0][2], -camera.viewToWorld[1][2], -camera.viewToWorld[2][2]};
    // Yaw in [0, 360) as the UI shows it; adding 0 turns a -0 into 0, so a level camera reads 0.0, not -0.0.
    const float yaw = std::fmod((std::atan2(-forward.x, -forward.z) * kDegreesPerRadian) + 360.0F, 360.0F) + 0.0F;
    const float pitch = (std::asin(std::clamp(forward.y, -1.0F, 1.0F)) * kDegreesPerRadian) + 0.0F;
    return std::format("{:.2f},{:.2f},{:.2f},{:.1f},{:.1f}", position.x, position.y, position.z, yaw, pitch);
}

std::string describeCameraPath(const CameraPath& path, const std::filesystem::path& file) {
    std::string text = std::format("Vulkan Clarity camera path: {}\n", file.string());
    if (path.frames.empty()) {
        return text + "no frames recorded\n";
    }
    double seconds = 0.0;
    double moved = 0.0;
    double movingSeconds = 0.0;
    uint32_t movingFrames = 0;
    for (size_t i = 0; i < path.frames.size(); ++i) {
        seconds += path.frames[i].seconds;
        if (i > 0) {
            const float3 d = positionOf(path.frames[i].camera) - positionOf(path.frames[i - 1].camera);
            const double step = std::sqrt((d.x * d.x) + (d.y * d.y) + (d.z * d.z));
            if (step > 1e-6) {
                moved += step;
                movingSeconds += path.frames[i].seconds;
                ++movingFrames;
            }
        }
    }
    text += std::format("{} frames over {:.2f} s ({:.1f} fps on average); packages:", path.frames.size(), seconds,
                        seconds > 0.0 ? static_cast<double>(path.frames.size()) / seconds : 0.0);
    for (const std::string& package : path.packages) {
        text += " " + package;
    }
    text += std::format("\nstart --camera \"{}\"\nend   --camera \"{}\"\n", cameraArgument(path.frames.front().camera),
                        cameraArgument(path.frames.back().camera));
    text += std::format("moved {:.2f} m in {} frames ({:.2f} m/s while moving, {:.1f} cm a moving frame)\n", moved,
                        movingFrames, movingSeconds > 0.0 ? moved / movingSeconds : 0.0,
                        movingFrames > 0 ? 100.0 * moved / movingFrames : 0.0);
    if (path.frames.front().animation && path.frames.back().animation) {
        text += std::format("animation: from {}, to {}\n", animationText(*path.frames.front().animation),
                            animationText(*path.frames.back().animation));
    }
    double time = 0.0;
    uint32_t marks = 0;
    for (size_t i = 0; i < path.frames.size(); ++i) {
        if (path.frames[i].marked) {
            text += std::format("marked frame {} at {:.2f} s: --camera \"{}\", EV100 {:.2f}{}\n", i, time,
                                cameraArgument(path.frames[i].camera), path.frames[i].ev100,
                                path.frames[i].animation ? ", " + animationText(*path.frames[i].animation) : "");
            ++marks;
        }
        time += path.frames[i].seconds;
    }
    if (marks == 0) {
        text += "no frames marked\n";
    }
    // The replay loads the packages the scene held, which the launch's arguments may not name (packages loaded from the
    // UI).
    std::string scenes;
    for (const std::string& package : path.packages) {
        scenes += std::format("--scene {} ", package);
    }
    text += std::format("launched with: {}\nreplay: {}--replay-path \"{}\"\n", path.arguments, scenes, file.string());
    return text;
}

} // namespace vcpt::renderer
