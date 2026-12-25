#include "app/ReferenceOutput.h"

#include "renderer/ExrFile.h"

#include <array>
#include <format>
#include <fstream>
#include <string_view>
#include <vector>

namespace vcpt::app {

namespace {

constexpr std::array<std::string_view, 3> kStrategyNames = {"mis", "light only", "bsdf only"};

std::string jsonVector(const float3& v) {
    return std::format("[{}, {}, {}]", v.x, v.y, v.z);
}

} // namespace

std::string jsonString(std::string_view text) {
    std::string result = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            result += '\\';
            result += c;
        } else if (static_cast<unsigned char>(c) < 0x20) {
            result += std::format("\\u{:04x}", static_cast<unsigned>(c));
        } else {
            result += c;
        }
    }
    return result + "\"";
}

Result<> writeReferenceOutput(const std::filesystem::path& path, const renderer::Renderer::ReferenceCapture& capture,
                              const ReferenceMetadata& metadata) {
    std::vector<float4> total(capture.emission.size());
    for (size_t i = 0; i < total.size(); ++i) {
        total[i] = capture.emission[i] + capture.direct[i] + capture.indirect[i];
    }
    const std::array<renderer::ExrLayer, 4> layers = {
        renderer::ExrLayer{.name = "", .pixels = total},
        renderer::ExrLayer{.name = "emission", .pixels = capture.emission},
        renderer::ExrLayer{.name = "direct", .pixels = capture.direct},
        renderer::ExrLayer{.name = "indirect", .pixels = capture.indirect},
    };
    if (auto written = renderer::writeExr(path, capture.extent.width, capture.extent.height, layers); !written) {
        return written;
    }

    const float3x4& m = metadata.camera.viewToWorld;
    const auto row = [&](size_t r) {
        return std::format("[{}, {}, {}, {}]", m[r].x, m[r].y, m[r].z, m[r].w);
    };
    const renderer::ReferenceSettings& settings = metadata.settings;
    const std::string clip =
        metadata.animation.clip == scene::kNone ? std::string("null") : std::format("{}", metadata.animation.clip);
    std::string lightGroups;
    for (const scene::LightGroup& group : metadata.lightGroups) {
        lightGroups += std::format("{}\n    {}: {}", lightGroups.empty() ? "" : ",", jsonString(group.name),
                                   jsonVector(group.multiplier));
    }
    const std::string json = std::format(
        R"({{
  "scene": {},
  "commit": {},
  "samplesPerPixel": {},
  "width": {},
  "height": {},
  "units": "stored radiance: 1.0 is 100 cd/m2 (decision 0012), unexposed",
  "layers": {{
    "default": "total: emission + direct + indirect",
    "emission": "emission the camera sees",
    "direct": "light arriving at the primary hit straight from emitters",
    "indirect": "everything else"
  }},
  "camera": {{
    "viewToWorld": [{}, {}, {}],
    "verticalFovRadians": {},
    "convention": "glTF camera space: looking down -z, +y up; pixel (0, 0) at the top left"
  }},
  "reference": {{
    "environment": {},
    "maxBounces": {},
    "strategy": "{}",
    "lightSelection": "{}",
    "triangleSampling": "{}",
    "seed": {},
    "validationBsdf": {}
  }},
  "animation": {{
    "clip": {},
    "timeSeconds": {}
  }},
  "lightGroups": {{{}
  }}
}}
)",
        jsonString(metadata.scene), jsonString(metadata.commit), capture.samples, capture.extent.width,
        capture.extent.height, row(0), row(1), row(2), metadata.camera.verticalFov, jsonVector(settings.environment),
        settings.maxBounces, kStrategyNames.at(static_cast<size_t>(settings.strategy)),
        renderer::kLightSelectionNames.at(static_cast<size_t>(settings.lightSelection)),
        renderer::kTriangleSamplingNames.at(static_cast<size_t>(settings.triangleSampling)), settings.seed,
        settings.validationBsdf ? "true" : "false", clip, metadata.animation.time, lightGroups);
    std::filesystem::path sidecar = path;
    sidecar += ".json";
    std::ofstream file(sidecar, std::ios::binary);
    file << json;
    if (!file) {
        return makeError("couldn't write {}", sidecar.string());
    }
    return {};
}

} // namespace vcpt::app
