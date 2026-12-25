// The reference path tracer against Mitsuba 3 (plan: Reference path tracer › Cross-validation against an offline
// renderer, Testing › Image tests; the design notes, "Step 7 in detail"; decision 0017). The
// references come from tools/scenes/export_mitsuba.py, in tests/baselines/mitsuba/ (Git LFS). The reference renders the
// same scenes with the validation BSDF (Mitsuba's conductor model), then:
// - bias, by statistics: per 4 × 4 block, component and channel, ours minus Mitsuba's block mean against the combined
//   standard error of both sets of replicates (Welch's t), Šidák-corrected over the scene's tests, plus 0.1% for the
//   two renderers' precision;
// - the plan's metrics: mean HDR-FLIP of the total and relative MSE of each component, against per-scene thresholds in
//   tests/baselines/mitsuba/thresholds.json.
// Milestone tier (plan: When tests run): skipped by default, run by the ctest entry image_mitsuba (label "image").

#include "GpuContext.h"
#include "ReferenceRunner.h"
#include "common/Statistics.h"
#include "renderer/ExrFile.h"
#include "renderer/Reference.h"
#include "scene/Package.h"

#include <FLIP.h>
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <simdjson.h>
#include <string>
#include <string_view>
#include <vector>

using namespace vcpt;
using vcpt::test::GpuContext;
using vcpt::test::loadCooked;
using vcpt::test::Means;
using vcpt::test::packageCamera;
using vcpt::test::ReferenceRunner;
using vcpt::test::requireOk;
using vcpt::test::runGpuTest;

namespace {

// The components, in the order the references' block means list them.
constexpr std::array kComponents = {"emission", "direct", "indirect", "total"};
constexpr size_t kComponentCount = kComponents.size();

// Our side: replicates of the reference, each with its own seed.
constexpr uint32_t kReplicates = 32;
constexpr uint32_t kSamplesPerReplicate = 128;

// Two float32 renderers with their own ray offsets and triangle tests agree closely, not exactly: on the Cornell box's
// direct light, which has so little noise that 0.05% is six standard errors, they differ by up to 0.05% per block. The
// block test allows 0.1% of Mitsuba's block mean beyond the statistical bound, so it fails on transport errors, not on
// the renderers' precision.
constexpr double kRelativePrecision = 1e-3;

const std::filesystem::path& baselineDirectory() {
    static const std::filesystem::path kDirectory = std::filesystem::path(VCPT_BASELINE_DIR) / "mitsuba";
    return kDirectory;
}

// FNV-1a over a text file with CRLF read as LF, as export_mitsuba.py hashes the glTF it rendered: a checkout's line
// endings don't make a reference stale.
uint64_t textFileHash(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE_MESSAGE(file, "can't read ", path.string());
    const std::string content{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    std::vector<std::byte> bytes;
    bytes.reserve(content.size());
    for (size_t i = 0; i < content.size(); ++i) {
        if (content[i] == '\r' && i + 1 < content.size() && content[i + 1] == '\n') {
            continue;
        }
        bytes.push_back(static_cast<std::byte>(content[i]));
    }
    return scene::fnv1a64(bytes);
}

// A JSON file, parsed. The file is read here rather than by parser.load(): the DOM keeps its own copy, and simdjson's
// file reader trips clang-tidy's taint and errno checks inside its header, where NOLINT can't reach.
simdjson::dom::element parseJsonFile(simdjson::dom::parser& parser, const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE_MESSAGE(file, "can't read ", path.string(), " (is Git LFS installed and pulled?)");
    const std::string content{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
    simdjson::dom::element root;
    REQUIRE_MESSAGE(parser.parse(simdjson::padded_string(content)).get(root) == simdjson::SUCCESS, "can't parse ",
                    path.string());
    return root;
}

// Per component, replicate, block and channel: [component][replicate][block][channel].
using BlockMeans = std::array<std::vector<std::vector<std::array<double, 3>>>, kComponentCount>;

// One scene's Mitsuba reference: the mean image's layers and each replicate's block means.
struct MitsubaReference {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t blocks = 0;
    uint32_t replicates = 0;
    uint32_t samplesPerReplicate = 0;
    std::array<std::vector<float4>, kComponentCount> layers;
    BlockMeans blockMeans;
};

MitsubaReference readReference(const std::string& scene) {
    const std::filesystem::path json = baselineDirectory() / (scene + ".json");
    simdjson::dom::parser parser;
    const simdjson::dom::element root = parseJsonFile(parser, json);
    MitsubaReference reference;
    const auto number = [&](const char* key) {
        uint64_t value = 0;
        REQUIRE_MESSAGE(root[key].get(value) == simdjson::SUCCESS, json.string(), " has no ", key);
        return static_cast<uint32_t>(value);
    };
    reference.width = number("width");
    reference.height = number("height");
    reference.blocks = number("blocks");
    reference.replicates = number("replicates");
    reference.samplesPerReplicate = number("samplesPerReplicate");

    // The reference must be of the scene as it is now.
    std::string_view recorded;
    REQUIRE(root["gltfHash"].get(recorded) == simdjson::SUCCESS);
    const std::filesystem::path gltf = std::filesystem::path(VCPT_ASSET_DIR) / "generated" / (scene + ".gltf");
    const std::string current = std::format("{:016x}", textFileHash(gltf));
    REQUIRE_MESSAGE(recorded == current, scene,
                    ".gltf changed since its Mitsuba reference was rendered: rerun "
                    "python tools/scenes/export_mitsuba.py ",
                    scene);

    for (size_t c = 0; c < kComponentCount; ++c) {
        simdjson::dom::array replicates;
        REQUIRE(root["blockMeans"][kComponents[c]].get(replicates) == simdjson::SUCCESS);
        for (simdjson::dom::element replicate : replicates) {
            std::vector<std::array<double, 3>>& blocks = reference.blockMeans[c].emplace_back();
            for (simdjson::dom::element block : replicate.get_array()) {
                std::array<double, 3>& channels = blocks.emplace_back();
                size_t k = 0;
                for (simdjson::dom::element value : block.get_array()) {
                    REQUIRE(k < 3);
                    channels[k++] = value.get_double();
                }
            }
            REQUIRE(blocks.size() == size_t{reference.blocks} * reference.blocks);
        }
        REQUIRE(reference.blockMeans[c].size() == reference.replicates);
    }

    const renderer::ExrImage image = requireOk(renderer::readExr(baselineDirectory() / (scene + ".exr")));
    REQUIRE(image.width == reference.width);
    REQUIRE(image.height == reference.height);
    for (size_t c = 0; c < kComponentCount; ++c) {
        const std::vector<float4>* layer = image.layer(c + 1 == kComponentCount ? "" : kComponents[c]);
        REQUIRE_MESSAGE(layer != nullptr, scene, ".exr has no ", kComponents[c], " layer");
        reference.layers[c] = *layer;
    }
    return reference;
}

// The scene's thresholds for the plan's metrics: mean HDR-FLIP of the total, relative MSE of each component.
struct Thresholds {
    double flip = 0.0;
    std::array<double, kComponentCount> relativeMse{};
};

Thresholds readThresholds(const std::string& scene) {
    const std::filesystem::path json = baselineDirectory() / "thresholds.json";
    simdjson::dom::parser parser;
    const simdjson::dom::element root = parseJsonFile(parser, json);
    simdjson::dom::element entry;
    REQUIRE_MESSAGE(root["scenes"][scene].get(entry) == simdjson::SUCCESS, json.string(), " has no ", scene);
    Thresholds thresholds;
    REQUIRE(entry["flip"].get(thresholds.flip) == simdjson::SUCCESS);
    for (size_t c = 0; c < kComponentCount; ++c) {
        REQUIRE(entry["relativeMse"][kComponents[c]].get(thresholds.relativeMse[c]) == simdjson::SUCCESS);
    }
    return thresholds;
}

double luminance(const float4& value) {
    return (0.2126 * value.x) + (0.7152 * value.y) + (0.0722 * value.z);
}

// The mean and sample variance of values.
struct Spread {
    double mean = 0.0;
    double variance = 0.0;
};

Spread spread(const std::vector<double>& values) {
    Spread result;
    for (const double value : values) {
        result.mean += value;
    }
    result.mean /= static_cast<double>(values.size());
    for (const double value : values) {
        result.variance += (value - result.mean) * (value - result.mean);
    }
    result.variance /= static_cast<double>(values.size() - 1);
    return result;
}

// Relative MSE with both images scaled by `scale` (the reference total's mean luminance), so the 0.01 that keeps dark
// pixels from dominating means the same in every scene: mean over pixels and channels of (t − r)² / (r² + 0.01).
double relativeMse(const std::vector<float4>& test, const std::vector<float4>& reference, double scale) {
    double sum = 0.0;
    for (size_t i = 0; i < test.size(); ++i) {
        for (size_t k = 0; k < 3; ++k) {
            const double t = test[i][k] / scale;
            const double r = reference[i][k] / scale;
            sum += (t - r) * (t - r) / ((r * r) + 0.01);
        }
    }
    return sum / static_cast<double>(test.size() * 3);
}

// Mean HDR-FLIP, exposures chosen by FLIP from the reference.
// Source: Andersson, Nilsson, Shirley and Akenine-Möller, "Visualizing Errors in Rendered High Dynamic Range Images",
// Eurographics 2021 (HDR-FLIP); NVlabs/flip, FLIP::evaluate.
double meanHdrFlip(const std::vector<float4>& test, const std::vector<float4>& reference, uint32_t width,
                   uint32_t height) {
    const auto rgb = [](const std::vector<float4>& image) {
        std::vector<float> values;
        values.reserve(image.size() * 3);
        for (const float4& pixel : image) {
            values.insert(values.end(), {pixel.x, pixel.y, pixel.z});
        }
        return values;
    };
    const std::vector<float> testRgb = rgb(test);
    const std::vector<float> referenceRgb = rgb(reference);
    FLIP::Parameters parameters;
    float mean = 0.0F;
    float* errorMap = nullptr;
    FLIP::evaluate(referenceRgb.data(), testRgb.data(), static_cast<int>(width), static_cast<int>(height), true,
                   parameters, false, true, mean, &errorMap);
    delete[] errorMap; // NOLINT(cppcoreguidelines-owning-memory): FLIP's API allocates it with new[]
    return mean;
}

// The validation scenes with a smooth surface (a delta lobe, decision 0096). The reference splits its layers as the
// real-time mode does (invariant 1): emission a delta first bounce finds is indirect, where Mitsuba's two-segment
// render counts it as direct. The two split differently by definition, so for these scenes direct and indirect are
// compared as one, the light the primary hit reflects; emission and the total are compared as everywhere.
constexpr std::array kDeltaScenes = {std::string_view{"mirror_corridor"},
                                     std::string_view{"glass_spheres"},
                                     std::string_view{"glass_spheres_smooth_shaded"},
                                     std::string_view{"thin_glass"},
                                     std::string_view{"colored_glass"},
                                     std::string_view{"dispersive_glass"},
                                     std::string_view{"clear_coat"},
                                     std::string_view{"brilliant_diamond"}};

// Renders one validation scene with the reference, choosing emitters by `selection` and points on them by `sampling`,
// and compares it with its Mitsuba reference.
void compareWithMitsuba(GpuContext& gpu, const std::string& sceneName, renderer::LightSelection selection,
                        renderer::TriangleSampling sampling) {
    const std::string selectionName = renderer::kLightSelectionNames[static_cast<size_t>(selection)];
    CAPTURE(selectionName);
    const std::string samplingName = renderer::kTriangleSamplingNames[static_cast<size_t>(sampling)];
    CAPTURE(samplingName);
    MitsubaReference mitsuba = readReference(sceneName);
    const bool merged = std::ranges::find(kDeltaScenes, sceneName) != kDeltaScenes.end();
    const Thresholds thresholds = readThresholds(sceneName);
    const scene::Package package = loadCooked(sceneName);
    const renderer::Camera camera = packageCamera(package);
    const VkExtent2D extent{.width = mitsuba.width, .height = mitsuba.height};
    ReferenceRunner runner(gpu, package, extent);

    const uint32_t blocks = mitsuba.blocks;
    const uint32_t blockWidth = mitsuba.width / blocks;
    const uint32_t blockHeight = mitsuba.height / blocks;
    BlockMeans ours;
    std::array<std::vector<float4>, kComponentCount> mean;
    for (std::vector<float4>& image : mean) {
        image.assign(runner.pixels(), float4{});
    }
    for (uint32_t replicate = 0; replicate < kReplicates; ++replicate) {
        const Means means = runner.render(
            camera,
            {.lightSelection = selection, .triangleSampling = sampling, .seed = replicate, .validationBsdf = true},
            kSamplesPerReplicate);
        std::array<const std::vector<float4>*, 3> parts = {&means.emission, &means.direct, &means.indirect};
        for (size_t c = 0; c < kComponentCount; ++c) {
            std::vector<std::array<double, 3>>& replicateBlocks = ours[c].emplace_back(size_t{blocks} * blocks);
            for (uint32_t y = 0; y < mitsuba.height; ++y) {
                for (uint32_t x = 0; x < mitsuba.width; ++x) {
                    const size_t pixel = (size_t{y} * mitsuba.width) + x;
                    const float4 value = c < parts.size()
                                             ? (*parts[c])[pixel]
                                             : means.emission[pixel] + means.direct[pixel] + means.indirect[pixel];
                    std::array<double, 3>& block = replicateBlocks[((y / blockHeight) * blocks) + (x / blockWidth)];
                    for (size_t k = 0; k < 3; ++k) {
                        block[k] += value[k] / (static_cast<double>(blockWidth) * blockHeight);
                    }
                    mean[c][pixel] += value * (1.0F / kReplicates);
                }
            }
        }
    }
    // For a scene with a delta lobe, direct and indirect fold into the direct slot on both sides (kDeltaScenes); the
    // indirect slot is then skipped.
    if (merged) {
        const auto fold = [](std::vector<std::vector<std::array<double, 3>>>& direct,
                             const std::vector<std::vector<std::array<double, 3>>>& indirect) {
            for (size_t r = 0; r < direct.size(); ++r) {
                for (size_t b = 0; b < direct[r].size(); ++b) {
                    for (size_t k = 0; k < 3; ++k) {
                        direct[r][b][k] += indirect[r][b][k];
                    }
                }
            }
        };
        fold(ours[1], ours[2]);
        fold(mitsuba.blockMeans[1], mitsuba.blockMeans[2]);
        for (size_t pixel = 0; pixel < mean[1].size(); ++pixel) {
            mean[1][pixel] += mean[2][pixel];
            mitsuba.layers[1][pixel] += mitsuba.layers[2][pixel];
        }
        MESSAGE(sceneName, ": direct and indirect compared as one (a delta lobe, decision 0096)");
    }
    const auto skipped = [&](size_t component) {
        return merged && component == 2;
    };

    // Our mean, beside Mitsuba's, for a look when something fails.
    const std::filesystem::path output = std::filesystem::temp_directory_path() / "vcpt_mitsuba" / (sceneName + ".exr");
    std::filesystem::create_directories(output.parent_path());
    const std::array layers = {renderer::ExrLayer{.name = "", .pixels = mean[3]},
                               renderer::ExrLayer{.name = "emission", .pixels = mean[0]},
                               renderer::ExrLayer{.name = "direct", .pixels = mean[1]},
                               renderer::ExrLayer{.name = "indirect", .pixels = mean[2]}};
    requireOk(renderer::writeExr(output, mitsuba.width, mitsuba.height, layers));
    MESSAGE("ours: ", output.string());
    const std::vector<renderer::FiniteReport> reports = runner.finiteReports();
    CHECK(reports.empty());

    // Bias: Welch's t per block, component and channel.
    const auto tests = static_cast<uint32_t>(kComponentCount * blocks * blocks * 3);
    const double level = test::sidakLevel(1e-3, tests);
    double scale = 0.0;
    for (const float4& pixel : mitsuba.layers.back()) {
        scale += luminance(pixel);
    }
    scale /= static_cast<double>(mitsuba.layers.back().size());
    REQUIRE(scale > 0.0);
    double worst = 0.0;
    std::string worstName;
    for (size_t c = 0; c < kComponentCount; ++c) {
        if (skipped(c)) {
            continue;
        }
        for (uint32_t b = 0; b < blocks * blocks; ++b) {
            for (size_t k = 0; k < 3; ++k) {
                std::vector<double> oursValues;
                std::vector<double> theirs;
                for (const auto& replicate : ours[c]) {
                    oursValues.push_back(replicate[b][k]);
                }
                for (const auto& replicate : mitsuba.blockMeans[c]) {
                    theirs.push_back(replicate[b][k]);
                }
                const Spread a = spread(oursValues);
                const Spread m = spread(theirs);
                const double va = a.variance / static_cast<double>(oursValues.size());
                const double vm = m.variance / static_cast<double>(theirs.size());
                const double error = std::sqrt(va + vm);
                const double difference = a.mean - m.mean;
                // Blocks with no light on either side (no variance) must agree to float rounding.
                double bound = (1e-6 * scale) + (kRelativePrecision * std::abs(m.mean));
                if (error > 0.0) {
                    const double dof = (va + vm) * (va + vm) /
                                       ((va * va / static_cast<double>(oursValues.size() - 1)) +
                                        (vm * vm / static_cast<double>(theirs.size() - 1)));
                    bound += test::studentTQuantile(1.0 - (0.5 * level), dof) * error;
                }
                INFO(std::format("{} {}, block ({}, {}), channel {}: ours {:.6g} ± {:.2g}, Mitsuba {:.6g} ± {:.2g}, "
                                 "difference {:.3g} (bound {:.3g})",
                                 sceneName, kComponents[c], b % blocks, b / blocks, "RGB"[k], a.mean, std::sqrt(va),
                                 m.mean, std::sqrt(vm), difference, bound));
                CHECK(std::abs(difference) <= bound);
                if (error > 0.0 && std::abs(difference) / error > worst) {
                    worst = std::abs(difference) / error;
                    worstName = std::format("{} block ({}, {}) {}: ours {:.6g}, Mitsuba {:.6g}", kComponents[c],
                                            b % blocks, b / blocks, "RGB"[k], a.mean, m.mean);
                }
            }
        }
    }

    // Each component's whole-image mean, ours against Mitsuba's, as a relative difference in standard errors: the
    // summary that shows a small bias's sign, which the per-block worst case doesn't.
    std::string imageMeans;
    for (size_t c = 0; c < kComponentCount; ++c) {
        if (skipped(c)) {
            continue;
        }
        const auto imageMean = [&](const std::vector<std::vector<std::array<double, 3>>>& replicates) {
            std::vector<double> values;
            for (const auto& replicate : replicates) {
                double sum = 0.0;
                for (const auto& block : replicate) {
                    sum += (0.2126 * block[0]) + (0.7152 * block[1]) + (0.0722 * block[2]);
                }
                values.push_back(sum / static_cast<double>(replicate.size()));
            }
            return spread(values);
        };
        const Spread a = imageMean(ours[c]);
        const Spread m = imageMean(mitsuba.blockMeans[c]);
        const double error = std::sqrt((a.variance / static_cast<double>(ours[c].size())) +
                                       (m.variance / static_cast<double>(mitsuba.blockMeans[c].size())));
        imageMeans +=
            std::format(" {} {:+.3g}%{}", kComponents[c], m.mean != 0.0 ? 100.0 * (a.mean - m.mean) / m.mean : 0.0,
                        error > 0.0 ? std::format(" ({:+.1f} se)", (a.mean - m.mean) / error) : "");
    }
    MESSAGE(sceneName, ": image means, ours against Mitsuba's:", imageMeans);

    // The plan's metrics.
    const double flip = meanHdrFlip(mean.back(), mitsuba.layers.back(), mitsuba.width, mitsuba.height);
    CHECK_MESSAGE(flip <= thresholds.flip, sceneName, ": mean HDR-FLIP ", flip, " over its threshold ",
                  thresholds.flip);
    std::array<double, kComponentCount> errors{};
    for (size_t c = 0; c < kComponentCount; ++c) {
        if (skipped(c)) {
            continue;
        }
        errors[c] = relativeMse(mean[c], mitsuba.layers[c], scale);
        // Each slot against its own threshold, the folded direct too (decision 0242): its relative MSE divides by the
        // light without the emission, so it isn't the total's.
        const double threshold = thresholds.relativeMse[c];
        CHECK_MESSAGE(errors[c] <= threshold, sceneName, ": relative MSE of ", std::string(kComponents[c]), " ",
                      errors[c], " over its threshold ", threshold);
    }
    MESSAGE(
        std::format("{}: {} block tests (t at {:.2g} each), worst {:.2f} standard errors ({}); mean HDR-FLIP {:.4f}; "
                    "relative MSE emission {:.3g}, direct {:.3g}, indirect {:.3g}, total {:.3g}; ours {} x {} spp, "
                    "Mitsuba {} x {} spp",
                    sceneName, tests, level, worst, worstName, flip, errors[0], errors[1], errors[2], errors[3],
                    kReplicates, kSamplesPerReplicate, mitsuba.replicates, mitsuba.samplesPerReplicate));
}

// Every light sampling configuration must match Mitsuba: M4's (the alias table, points by area), the light BVH with
// points by area, and the light BVH with points by solid angle (M5).
void compareWithMitsuba(GpuContext& gpu, const std::string& sceneName) {
    using enum renderer::LightSelection;
    using enum renderer::TriangleSampling;
    for (const auto& [selection, sampling] :
         {std::pair{Alias, Area}, std::pair{Bvh, Area}, std::pair{Bvh, SolidAngle}}) {
        compareWithMitsuba(gpu, sceneName, selection, sampling);
    }
}

} // namespace

TEST_CASE("Mitsuba cross-validation: the Cornell box" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "cornell_box"); });
}

TEST_CASE("Mitsuba cross-validation: an emitter behind a thin wall" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "thin_wall"); });
}

TEST_CASE("Mitsuba cross-validation: a grazing emitter across a floor" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "grazing_emitter"); });
}

TEST_CASE("Mitsuba cross-validation: a tiny, very bright emitter" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "tiny_emitter"); });
}

TEST_CASE("Mitsuba cross-validation: the mirror corridor" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "mirror_corridor"); });
}

TEST_CASE("Mitsuba cross-validation: many small emitters in adjacent rooms" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "many_lights"); });
}

TEST_CASE("Mitsuba cross-validation: a textured emitter, a screen" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "textured_emitter"); });
}

// Solid glass (M10 step 2): a smooth and a rough sphere, against Mitsuba's dielectric and roughdielectric, with the
// validation BSDF (separable masking, no compensation).
TEST_CASE("Mitsuba cross-validation: smooth and rough glass spheres" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "glass_spheres"); });
}

// The same spheres smooth-shaded: interpolated vertex normals, which every refraction bends about, as on a
// smooth-shaded model. Mitsuba's dielectrics also shade in the interpolated normal's frame and offset each ray to the
// geometric side it leaves by.
TEST_CASE("Mitsuba cross-validation: smooth-shaded glass spheres" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "glass_spheres_smooth_shaded"); });
}

// Anisotropic metal (M10 step 6): a turned cylinder, a ring curved both ways and a plate brushed at 30 degrees, against
// Mitsuba's roughconductor with alpha_u and alpha_v, its texture coordinates turned to each brush's direction.
TEST_CASE("Mitsuba cross-validation: brushed metal" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "brushed_metal"); });
}

// The clear coat (M10 step 6): a smooth coat over red paint, a glossy one over rough metal and a partial one over a
// varnished plate, against the extension's formulas as a Mitsuba BSDF of its own (export_mitsuba.py).
TEST_CASE("Mitsuba cross-validation: clear coats" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "clear_coat"); });
}

// A round brilliant of diamond (M10, phase C): Tolkowsky's cut, IOR 2.417 and Abbe number 55.3, its table tilted toward
// the camera. Light that enters the crown reflects totally off two pavilion facets or more before it leaves: chains
// that dispersive_glass's round gem lacks. A delta scene, under the spectral variant.
TEST_CASE("Mitsuba cross-validation: a brilliant-cut diamond" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "brilliant_diamond"); });
}

// Thin glass (M10 step 3): a tinted pane under the light and a clear one at a slant before the tall block, against
// Mitsuba's thindielectric under its volpath integrator, which carries shadow rays through the panes by their
// transmittance and counts no crossing as a bounce, as the reference does. A delta scene (the panes' reflections).
TEST_CASE("Mitsuba cross-validation: thin glass panes" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "thin_glass"); });
}

// Colored glass (M10 step 7): glass_spheres' spheres tinted by their base colors and absorbing by their volumes'
// attenuation, against Mitsuba's dielectric and roughdielectric with specular_transmittance the square root of the base
// color at each crossing, and an absorbing homogeneous interior under volpath. A delta scene.
TEST_CASE("Mitsuba cross-validation: tinted and absorbing glass spheres" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "colored_glass"); });
}

// Dispersion (M10 step 7, decision 0199): against Mitsuba's spectral variant, with its sensor's channels the
// reference's RGB response to each wavelength and its glass the exporter's dispersive dielectric
// (tools/scenes/export_mitsuba.py).
TEST_CASE("Mitsuba cross-validation: dispersive glass, spectral" * doctest::skip()) {
    runGpuTest([](GpuContext& gpu) { compareWithMitsuba(gpu, "dispersive_glass"); });
}
