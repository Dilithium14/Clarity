// vcpt_cooker: cooks a glTF scene into a scene package.
//
//   vcpt_cooker input.gltf output.vcscene [--cache directory] [--bc7 quick|max] [--drop-meshes names.txt]
//               [--attach node=part.gltf [--attach-material name]] [--if-changed]
//
// --cache keeps cooked textures in that directory between runs (keyed by source bytes, settings and texture cook
// version). --bc7 max searches every BC7 mode DirectXTex offers by default: about 25 times slower than quick, for
// 2-4 dB more PSNR (decision 0010). --if-changed skips the cook when the output exists and nothing that made it has
// changed since (decision 0031): the cooker executable, the options, and every file in the input's folder, by path,
// size and modification time, as make would, and the --drop-meshes list's contents. Those are recorded in output.stamp
// after each cook. --drop-meshes cooks the nodes the file names (one a line) without their meshes, for a test's variant
// of a scene (CookOptions::dropMeshes). --attach cooks another file into the scene under the node of that name
// (CookOptions::attachments), and may repeat; --attach-material after it gives that part the scene's material of that
// name in place of its own, where the scene has one.
// Prints what was cooked and every warning, writes the package, then reads it back to check it loads. Exits nonzero
// on any error.

#include "cooker/Cooker.h"
#include "core/Assert.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace {

// What made a package: the cooker executable, the command line's options, and every file in the input's folder
// (its buffers and images live beside it), each by path, size and modification time.
std::string cookStamp(const std::filesystem::path& cooker, const std::filesystem::path& input,
                      std::span<char* const> options) {
    std::error_code error;
    const auto describe = [&](const std::filesystem::path& file) {
        const auto size = std::filesystem::file_size(file, error);
        const auto time = std::filesystem::last_write_time(file, error);
        return std::format("{} {} {}\n", file.generic_string(), error ? 0 : size,
                           error ? 0 : time.time_since_epoch().count());
    };
    std::string stamp = "cooker " + describe(cooker);
    for (const char* option : options) {
        stamp += std::format("option {}\n", option);
    }
    std::vector<std::filesystem::path> files;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(
             input.parent_path().empty() ? std::filesystem::path(".") : input.parent_path(), error)) {
        if (entry.is_regular_file(error)) {
            files.push_back(entry.path());
        }
    }
    std::ranges::sort(files);
    for (const std::filesystem::path& file : files) {
        stamp += describe(file);
    }
    return stamp;
}

// The names in a --drop-meshes file, one a line, blank lines and trailing spaces left out.
std::vector<std::string> readNames(const std::string& text) {
    std::vector<std::string> names;
    size_t start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        end = end == std::string::npos ? text.size() : end;
        std::string line = text.substr(start, end - start);
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) {
            line.pop_back();
        }
        if (!line.empty()) {
            names.push_back(std::move(line));
        }
        start = end + 1;
    }
    return names;
}

std::string readText(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

// A glTF URI as the file name it stands for: %20 is a space.
// Source: RFC 3986, section 2.1 (percent-encoding).
std::string decodeUri(std::string_view uri) {
    std::string name;
    for (size_t i = 0; i < uri.size(); ++i) {
        unsigned value = 0;
        if (uri[i] == '%' && i + 2 < uri.size() &&
            std::from_chars(uri.data() + i + 1, uri.data() + i + 3, value, 16).ptr == uri.data() + i + 3) {
            name += static_cast<char>(value);
            i += 2;
        } else {
            name += uri[i];
        }
    }
    return name;
}

// An --attach part's stamp: its glTF file and every buffer and image it names, by content, since a folder of generated
// parts changes for other scenes too. An embedded file (a data URI) is part of the text already.
std::string partStamp(const std::filesystem::path& part) {
    const auto describe = [](const std::filesystem::path& file, const std::string& content) {
        return std::format("attach {} {}\n", file.generic_string(),
                           vcpt::scene::fnv1a64(std::as_bytes(std::span(content.data(), content.size()))));
    };
    const std::string text = readText(part);
    std::string stamp = describe(part, text);
    constexpr std::string_view kUri = "\"uri\"";
    for (size_t at = text.find(kUri); at != std::string::npos; at = text.find(kUri, at)) {
        const size_t open = text.find('"', at + kUri.size());
        const size_t close = open == std::string::npos ? open : text.find('"', open + 1);
        if (close == std::string::npos) {
            break;
        }
        const std::string uri = text.substr(open + 1, close - open - 1);
        if (!uri.starts_with("data:")) {
            const std::string name = decodeUri(uri);
            const std::filesystem::path file = part.parent_path() / std::u8string(name.begin(), name.end());
            stamp += describe(file, readText(file));
        }
        at = close;
    }
    return stamp;
}

int runCooker(std::span<char* const> args) {
    vcpt::tools::CookOptions options;
    std::string dropList; // the --drop-meshes file's text, for the stamp too
    std::string parts;    // the --attach files' stamps (partStamp)
    bool ifChanged = false;
    bool valid = args.size() >= 3;
    for (size_t i = 3; valid && i < args.size(); ++i) {
        const std::string_view option = args[i];
        const std::string_view value = i + 1 < args.size() ? std::string_view(args[i + 1]) : std::string_view();
        if (option == "--if-changed") {
            ifChanged = true;
        } else if (option == "--cache" && !value.empty()) {
            options.textureCache = value;
            ++i;
        } else if (option == "--drop-meshes" && !value.empty()) {
            if (!std::filesystem::is_regular_file(value)) {
                std::println(stderr, "vcpt_cooker: the --drop-meshes file '{}' doesn't exist", value);
                return 1;
            }
            dropList = readText(std::filesystem::path(value));
            options.dropMeshes = readNames(dropList);
            ++i;
        } else if (option == "--attach" && value.find('=') != std::string_view::npos) {
            const size_t equals = value.find('=');
            const std::filesystem::path part(value.substr(equals + 1));
            if (!std::filesystem::is_regular_file(part)) {
                std::println(stderr, "vcpt_cooker: the --attach file '{}' doesn't exist", part.string());
                return 1;
            }
            parts += partStamp(part);
            options.attachments.push_back({.node = std::string(value.substr(0, equals)), .scene = part});
            ++i;
        } else if (option == "--attach-material" && !value.empty() && !options.attachments.empty()) {
            options.attachments.back().material = value;
            ++i;
        } else if (option == "--bc7" && (value == "quick" || value == "max")) {
            options.bc7Quality = value == "max" ? vcpt::tools::Bc7Quality::Max : vcpt::tools::Bc7Quality::Quick;
            ++i;
        } else {
            valid = false;
        }
    }
    if (!valid) {
        std::println(stderr, "usage: vcpt_cooker input.gltf output.vcscene [--cache directory] [--bc7 quick|max] "
                             "[--drop-meshes names.txt] [--attach node=part.gltf [--attach-material name]] "
                             "[--if-changed]");
        return 2;
    }
    const std::filesystem::path input = args[1];
    const std::filesystem::path output = args[2];
    std::filesystem::path stampPath = output;
    stampPath += ".stamp";
    std::error_code error;
    const std::filesystem::path cooker = std::filesystem::weakly_canonical(args[0], error);
    const std::string stamp = cookStamp(cooker, input, args.subspan(3)) + parts + "drop-meshes\n" + dropList;
    if (ifChanged && std::filesystem::is_regular_file(output, error) && readText(stampPath) == stamp) {
        std::println("{} -> {}: up to date", input.filename().string(), output.string());
        return 0;
    }

    auto cooked = vcpt::tools::cookGltf(input, options);
    if (!cooked) {
        std::println(stderr, "vcpt_cooker: {}", cooked.error().message);
        return 1;
    }
    for (const std::string& warning : cooked->warnings) {
        std::println(stderr, "vcpt_cooker: warning: {}: {}", input.filename().string(), warning);
    }

    if (output.has_parent_path()) {
        std::filesystem::create_directories(output.parent_path(), error);
    }
    if (auto written = vcpt::scene::writePackageFile(output, cooked->package); !written) {
        std::println(stderr, "vcpt_cooker: {}", written.error().message);
        return 1;
    }
    if (auto reread = vcpt::scene::readPackageFile(output); !reread) {
        std::println(stderr, "vcpt_cooker: the written package doesn't load: {}", reread.error().message);
        return 1;
    }
    // Written last, so a cook that failed partway is never taken for current.
    std::ofstream(stampPath, std::ios::binary | std::ios::trunc) << stamp;

    const vcpt::scene::Package& package = cooked->package;
    const vcpt::tools::CookStats& stats = cooked->stats;
    std::println("{} -> {}", input.filename().string(), output.string());
    std::println("  {} meshes, {} materials, {} nodes, {} skins, {} animations, {} cameras", package.meshes.size(),
                 package.materials.size(), package.nodes.size(), package.skins.size(), package.animations.size(),
                 package.cameras.size());
    std::println("  {} triangles ({} degenerate dropped), {} corners welded to {} vertices", package.indices.size() / 3,
                 stats.droppedTriangles, stats.corners, stats.vertices);
    if (!package.textures.empty()) {
        std::println("  {} textures: {} encoded, {} from the cache", package.textures.size(), stats.texturesCooked,
                     stats.texturesFromCache);
    }
    if (stats.replacedNormals > 0 || stats.replacedTangents > 0 || stats.skippedPrimitives > 0) {
        std::println("  repaired: {} normals, {} tangents; {} primitives skipped", stats.replacedNormals,
                     stats.replacedTangents, stats.skippedPrimitives);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    vcpt::configureFailureReporting();
    // Errors travel as Result values. This catch is only for the standard library's own exceptions (allocation,
    // formatting), so they end the run with a message instead of a crash. The handlers use fputs, which can't throw.
    try {
        return runCooker(std::span<char* const>(argv, static_cast<size_t>(argc)));
    } catch (const std::exception& exception) {
        std::fputs("vcpt_cooker: unhandled exception: ", stderr);
        std::fputs(exception.what(), stderr);
        std::fputs("\n", stderr);
    } catch (...) {
        std::fputs("vcpt_cooker: unhandled exception of unknown type\n", stderr);
    }
    return 1;
}
