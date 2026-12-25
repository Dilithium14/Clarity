#include "core/StructLayout.h"
#include "renderer/Renderer.h"
#include "rhi/LayoutCheck.h"
#include "rhi/ShaderCompiler.h"
#include "shared/BsdfTables.h"
#include "shared/BsdfTablesGenerator.h"
#include "shared/BsdfTestStructs.h"
#include "shared/RadianceCache.h"
#include "shared/SamplingTestStructs.h"
#include "shared/SceneProbe.h"
#include "shared/TestStructs.h"

#include <doctest/doctest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using vcpt::FieldLayout;
using vcpt::StructLayout;
using vcpt::rhi::ReflectedStruct;
using vcpt::rhi::ShaderCompiler;

namespace {

std::unique_ptr<ShaderCompiler> makeCompiler(const std::filesystem::path& directory) {
    auto compiler = ShaderCompiler::create({.shaderDirectory = directory});
    if (!compiler) {
        FAIL(compiler.error().message);
    }
    return std::move(*compiler);
}

bool mentions(const std::vector<std::string>& lines, const std::string& text) {
    for (const std::string& line : lines) {
        if (line.find(text) != std::string::npos) {
            return true;
        }
    }
    return false;
}

} // namespace

TEST_CASE("the shared test structs agree with Slang's reflection") {
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(VCPT_SHADER_DIR);
    const std::array layouts = {vcpt::shared::kWriteValuesParamsLayout,
                                vcpt::shared::kTerminatorOffsetTestParamsLayout,
                                vcpt::shared::kHashGridTestParamsLayout,
                                vcpt::shared::kToneMappingTestParamsLayout,
                                vcpt::shared::kImageFromBufferParamsLayout,
                                vcpt::shared::kTextureFootprintTestParamsLayout,
                                vcpt::shared::kCacheAccumulateTestParamsLayout,
                                vcpt::shared::kWriteImageParamsLayout,
                                vcpt::shared::kLayoutProbeParamsLayout,
                                vcpt::shared::kRayQueryTestHitLayout,
                                vcpt::shared::kRayQueryTestParamsLayout,
                                vcpt::shared::kReadTextureParamsLayout,
                                vcpt::shared::kSceneProbeHitLayout,
                                vcpt::shared::kSceneProbeParamsLayout,
                                vcpt::shared::kRayOffsetTestParamsLayout,
                                vcpt::shared::kBsdfProbeInputLayout,
                                vcpt::shared::kBsdfProbeOutputLayout,
                                vcpt::shared::kBsdfProbeParamsLayout,
                                vcpt::shared::kBsdfSampleParamsLayout,
                                vcpt::shared::kBsdfPdfGridParamsLayout,
                                vcpt::shared::kBsdfWeakFurnaceParamsLayout,
                                vcpt::shared::kGpuBsdfTablesLayout,
                                vcpt::shared::kBsdfTablesParamsLayout,
                                vcpt::shared::kBsdfFresnelAverageParamsLayout,
                                vcpt::shared::kBsdfTableLookupResultLayout,
                                vcpt::shared::kBsdfTableLookupParamsLayout,
                                vcpt::shared::kBsdfMaterialParamsLayout,
                                vcpt::shared::kBsdfStandardTestParamsLayout,
                                vcpt::shared::kSobolTestParamsLayout,
                                vcpt::shared::kEmitterSelectionParamsLayout,
                                vcpt::shared::kEmitterLookupParamsLayout,
                                vcpt::shared::kLightIrradianceParamsLayout,
                                vcpt::shared::kEmitterGeometryParamsLayout,
                                vcpt::shared::kFiniteInjectParamsLayout,
                                vcpt::shared::kLightBvhSelectionParamsLayout,
                                vcpt::shared::kTriangleSamplingParamsLayout,
                                vcpt::shared::kEmissionProfileParamsLayout,
                                vcpt::shared::kSpectralTestParamsLayout,
                                vcpt::shared::kReservoirTestParamsLayout,
                                vcpt::shared::kAccumulateImageParamsLayout};
    const vcpt::Result<> checked = vcpt::rhi::checkStructLayouts(*compiler, layouts);
    CHECK_MESSAGE(checked.has_value(), checked.error().message);
}

TEST_CASE("the renderer's shared structs agree with Slang's reflection") {
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(VCPT_SHADER_DIR);
    const vcpt::Result<> checked =
        vcpt::rhi::checkStructLayouts(*compiler, vcpt::renderer::Renderer::sharedStructLayouts());
    CHECK_MESSAGE(checked.has_value(), checked.error().message);
}

TEST_CASE("reflection reports scalar layout, not std430") {
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(VCPT_SHADER_DIR);
    auto reflected = compiler->reflectStruct("tests.LayoutProbe", "LayoutProbeParams");
    REQUIRE_MESSAGE(reflected.has_value(), reflected.error().message);
    REQUIRE(reflected->fields.size() >= 3);
    CHECK(reflected->fields[1].name == "vector3");
    CHECK(reflected->fields[1].offset == 4); // std430 would align a float3 to 16
    CHECK(reflected->fields[2].offset == 16);
}

TEST_CASE("compareLayouts names every kind of mismatch") {
    const std::array fields = {FieldLayout{.name = "a", .offset = 0, .size = 4},
                               FieldLayout{.name = "b", .offset = 4, .size = 12},
                               FieldLayout{.name = "c", .offset = 16, .size = 4}};
    const StructLayout cpp{.name = "Example", .module = "unused", .size = 16, .fields = fields};
    CHECK(vcpt::rhi::compareLayouts(cpp, ReflectedStruct{.name = "Example",
                                                         .size = 16,
                                                         .fields = {{.name = "a", .offset = 0, .size = 4},
                                                                    {.name = "b", .offset = 4, .size = 12},
                                                                    {.name = "c", .offset = 16, .size = 4}}})
              .empty());

    const std::vector<std::string> mismatches =
        vcpt::rhi::compareLayouts(cpp, ReflectedStruct{.name = "Example",
                                                       .size = 32,
                                                       .fields = {{.name = "a", .offset = 0, .size = 8},
                                                                  {.name = "b", .offset = 16, .size = 12},
                                                                  {.name = "d", .offset = 28, .size = 4},
                                                                  {.name = "e", .offset = 32, .size = 4}}});
    CAPTURE(mismatches);
    CHECK(mismatches.size() == 5);
    CHECK(mentions(mismatches, "Example: size is 16 bytes in C++ but 32 in Slang"));
    CHECK(mentions(mismatches, "Example: 3 fields in C++ but 4 in Slang"));
    CHECK(mentions(mismatches, "Example.a: 4 bytes in C++ but 8 in Slang"));
    CHECK(mentions(mismatches, "Example.b: offset 4 in C++ but 16 in Slang"));
    CHECK(mentions(mismatches, "Example: field 2 is 'c' in C++ but 'd' in Slang"));
}

TEST_CASE("a struct laid out differently in C++ fails the check") {
    const std::filesystem::path directory = std::filesystem::temp_directory_path() / "vcpt_tests" / "layout";
    std::filesystem::create_directories(directory);
    std::ofstream(directory / "Mismatch.slang", std::ios::trunc) << "struct Mismatch { float a; float3 b; };\n";

    // What std430 would give, which is not what the engine compiles with.
    const std::array fields = {FieldLayout{.name = "a", .offset = 0, .size = 4},
                               FieldLayout{.name = "b", .offset = 16, .size = 12}};
    const std::array layouts = {StructLayout{.name = "Mismatch", .module = "Mismatch", .size = 32, .fields = fields}};
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(directory);
    const vcpt::Result<> checked = vcpt::rhi::checkStructLayouts(*compiler, layouts);
    REQUIRE_FALSE(checked.has_value());
    CHECK(checked.error().message.find("Mismatch.b: offset 16 in C++ but 4 in Slang") != std::string::npos);
    CHECK(checked.error().message.find("Mismatch: size is 32 bytes in C++ but 16 in Slang") != std::string::npos);

    std::error_code error;
    std::filesystem::remove_all(directory, error);
}

TEST_CASE("a struct missing from its module is reported") {
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(VCPT_SHADER_DIR);
    const std::array layouts = {StructLayout{.name = "NotThere", .module = "tests.WriteValues", .size = 4}};
    const vcpt::Result<> checked = vcpt::rhi::checkStructLayouts(*compiler, layouts);
    REQUIRE_FALSE(checked.has_value());
    CHECK(checked.error().message.find("doesn't declare a type named 'NotThere'") != std::string::npos);
}
