#include "rhi/ShaderCompiler.h"

#include <doctest/doctest.h>

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

using vcpt::rhi::ShaderCompiler;

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203;

std::unique_ptr<ShaderCompiler> makeCompiler(const std::filesystem::path& directory) {
    auto compiler = ShaderCompiler::create({.shaderDirectory = directory});
    if (!compiler) {
        FAIL(compiler.error().message);
    }
    return std::move(*compiler);
}

// A fresh directory of shader files for one test, removed when the test ends.
class ScratchShaders {
public:
    explicit ScratchShaders(std::string_view name)
        : m_directory(std::filesystem::temp_directory_path() / "vcpt_tests" / name) {
        std::filesystem::remove_all(m_directory);
        std::filesystem::create_directories(m_directory);
    }
    ScratchShaders(const ScratchShaders&) = delete;
    ScratchShaders& operator=(const ScratchShaders&) = delete;
    ScratchShaders(ScratchShaders&&) = delete;
    ScratchShaders& operator=(ScratchShaders&&) = delete;
    ~ScratchShaders() {
        std::error_code error;
        std::filesystem::remove_all(m_directory, error);
    }

    void write(const std::string& file, std::string_view source) const {
        std::ofstream(m_directory / file, std::ios::trunc) << source;
    }
    const std::filesystem::path& directory() const { return m_directory; }

private:
    std::filesystem::path m_directory;
};

bool containsFile(const std::vector<std::filesystem::path>& paths, std::string_view fileName) {
    return std::ranges::any_of(paths,
                               [fileName](const std::filesystem::path& path) { return path.filename() == fileName; });
}

} // namespace

TEST_CASE("every shader in the repository compiles") {
    // Through the shader cache (decision 0031): an entry counts only while its sources are unchanged, so a hit is a
    // compile of these exact files with these options.
    auto created = ShaderCompiler::create({.shaderDirectory = VCPT_SHADER_DIR, .cacheDirectory = VCPT_SHADER_CACHE});
    REQUIRE_MESSAGE(created.has_value(), (created ? std::string() : created.error().message));
    const std::unique_ptr<ShaderCompiler> compiler = std::move(*created);
    size_t entryPointCount = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(VCPT_SHADER_DIR)) {
        if (entry.path().extension() != ".slang") {
            continue;
        }
        // shaders/tests/WriteValues.slang is the module tests.WriteValues.
        std::string module =
            std::filesystem::relative(entry.path(), VCPT_SHADER_DIR).replace_extension().generic_string();
        std::ranges::replace(module, '/', '.');
        CAPTURE(module);

        auto entryPoints = compiler->entryPoints(module);
        REQUIRE_MESSAGE(entryPoints.has_value(), entryPoints.error().message);
        for (const std::string& name : *entryPoints) {
            CAPTURE(name);
            auto compiled = compiler->compile({.module = module, .entryPoint = name});
            REQUIRE_MESSAGE(compiled.has_value(), compiled.error().message);
            CHECK(compiled->spirv.front() == kSpirvMagic);
            ++entryPointCount;
        }
    }
    CHECK(entryPointCount > 0);
}

TEST_CASE("a compiled shader lists its source files as dependencies") {
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(VCPT_SHADER_DIR);
    auto compiled = compiler->compile({.module = "tests.WriteValues"});
    REQUIRE_MESSAGE(compiled.has_value(), compiled.error().message);
    CHECK(compiled->spirv.size() > 5);
    CHECK(containsFile(compiled->dependencies, "WriteValues.slang"));
}

TEST_CASE("imported modules are dependencies too") {
    const ScratchShaders shaders("imports");
    shaders.write("Helpers.slang", "module Helpers;\npublic uint twice(uint x) { return 2 * x; }\n");
    shaders.write("Main.slang", "import Helpers;\n"
                                "[shader(\"compute\")]\n[numthreads(1, 1, 1)]\n"
                                "void main(uniform uint* output) { output[0] = twice(21); }\n");
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(shaders.directory());
    auto compiled = compiler->compile({.module = "Main"});
    REQUIRE_MESSAGE(compiled.has_value(), compiled.error().message);
    CHECK(containsFile(compiled->dependencies, "Main.slang"));
    CHECK(containsFile(compiled->dependencies, "Helpers.slang"));
}

// Per-scene variants (decision 0198): a link-time constant set to false folds its branch out of the SPIR-V, the default
// keeps it, and the same set compiles again in the same session (its constants module is reused by name).
TEST_CASE("a link-time constant folds the code it turns off") {
    const ScratchShaders shaders("constants");
    shaders.write("Feature.slang", "extern static const bool kFeature = true;\n"
                                   "[shader(\"compute\")]\n[numthreads(1, 1, 1)]\n"
                                   "void main(uniform float* output) {\n"
                                   "    float x = output[0];\n"
                                   "    if (kFeature) {\n"
                                   "        for (int i = 0; i < 16; ++i) { x = sin(x) + cos(x * 1.5); }\n"
                                   "    }\n"
                                   "    output[1] = x;\n"
                                   "}\n");
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(shaders.directory());
    auto full = compiler->compile({.module = "Feature"});
    REQUIRE_MESSAGE(full.has_value(), full.error().message);
    const vcpt::rhi::ShaderDesc lean{.module = "Feature", .constants = {{.name = "kFeature", .value = false}}};
    auto folded = compiler->compile(lean);
    REQUIRE_MESSAGE(folded.has_value(), folded.error().message);
    auto again = compiler->compile(lean);
    REQUIRE_MESSAGE(again.has_value(), again.error().message);
    CHECK(again->spirv == folded->spirv);
    // GLSL.std.450's Sin is extended instruction 13: the loop's sines are there only with the feature on.
    const auto hasSin = [](const std::vector<uint32_t>& spirv) {
        for (size_t i = 5; i < spirv.size();) {
            const uint32_t count = spirv[i] >> 16;
            if ((spirv[i] & 0xFFFFU) == 12 && count >= 5 && spirv[i + 4] == 13) { // OpExtInst
                return true;
            }
            i += std::max<uint32_t>(count, 1);
        }
        return false;
    };
    CHECK(hasSin(full->spirv));
    CHECK_FALSE(hasSin(folded->spirv));
    CHECK(folded->spirv.size() < full->spirv.size());
}

TEST_CASE("compile errors carry Slang's diagnostics, with the file and line") {
    const ScratchShaders shaders("errors");
    shaders.write("Broken.slang",
                  "[shader(\"compute\")]\n[numthreads(1, 1, 1)]\nvoid main() {\n    undeclared = 1;\n}\n");
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(shaders.directory());
    auto compiled = compiler->compile({.module = "Broken"});
    REQUIRE_FALSE(compiled.has_value());
    const std::string& message = compiled.error().message;
    CAPTURE(message);
    CHECK(message.find("Broken.slang") != std::string::npos);
    CHECK(message.find("undeclared") != std::string::npos);
    CHECK(message.find("Broken.slang:4") != std::string::npos); // file:line:column
}

TEST_CASE("warnings are errors") {
    const ScratchShaders shaders("warnings");
    // An implicit narrowing from float to int is a warning in Slang.
    shaders.write("Warns.slang", "[shader(\"compute\")]\n[numthreads(1, 1, 1)]\n"
                                 "void main(uniform int* output) { int x = 1.5; output[0] = x; }\n");
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(shaders.directory());
    auto compiled = compiler->compile({.module = "Warns"});
    REQUIRE_FALSE(compiled.has_value());
    CHECK(compiled.error().message.find("warning") != std::string::npos);
}

TEST_CASE("a missing entry point or module is an error") {
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(VCPT_SHADER_DIR);
    auto noEntry = compiler->compile({.module = "tests.WriteValues", .entryPoint = "nothere"});
    REQUIRE_FALSE(noEntry.has_value());
    CHECK(noEntry.error().message.find("nothere") != std::string::npos);

    auto noModule = compiler->compile({.module = "tests.DoesNotExist"});
    REQUIRE_FALSE(noModule.has_value());
    CHECK(noModule.error().message.find("tests.DoesNotExist") != std::string::npos);
}

#ifdef _WIN32
namespace {

std::filesystem::path loadedModulePath(HMODULE module) {
    std::wstring path(32768, L'\0');
    const DWORD length = GetModuleFileNameW(module, path.data(), static_cast<DWORD>(path.size()));
    path.resize(length);
    return path;
}

} // namespace

TEST_CASE("Slang's libraries load from beside the executable, never from the Vulkan SDK") {
    const std::unique_ptr<ShaderCompiler> compiler = makeCompiler(VCPT_SHADER_DIR);
    auto compiled = compiler->compile({.module = "tests.WriteValues"});
    REQUIRE_MESSAGE(compiled.has_value(), compiled.error().message);

    const std::filesystem::path executableDirectory = loadedModulePath(nullptr).parent_path();
    size_t loadedCount = 0;
    for (const wchar_t* name : {L"slang.dll", L"slang-compiler.dll", L"slang-glslang.dll", L"slang-glsl-module.dll"}) {
        const HMODULE module = GetModuleHandleW(name);
        if (module == nullptr) {
            continue;
        }
        ++loadedCount;
        const std::filesystem::path path = loadedModulePath(module);
        CAPTURE(path.string());
        CHECK(path.parent_path() == executableDirectory);
    }
    CHECK(loadedCount > 0);
}
#endif

// The disk cache (decision 0031): a repeat compile is answered from disk, by this compiler or a new one (another
// process); an edit to any file the module read, an import included, misses; so do other options; and a damaged
// entry is ignored, never trusted.
TEST_CASE("the shader cache answers repeats and misses on any edit to a module's sources") {
    const ScratchShaders shaders("shader_cache");
    const std::filesystem::path cache = shaders.directory() / "cache";
    shaders.write("Value.slang", "module Value;\npublic float value() { return 1.0; }\n");
    shaders.write("Main.slang", R"(import Value;
struct Params { float4* out; uint count; uint pad; };
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID, uniform Params* params) {
    if (id.x < params.count) { params.out[id.x] = float4(value()); }
}
)");
    const auto open = [&](bool debugInfo = false) {
        auto created = ShaderCompiler::create(
            {.shaderDirectory = shaders.directory(), .debugInfo = debugInfo, .cacheDirectory = cache});
        REQUIRE_MESSAGE(created.has_value(), (created ? std::string() : created.error().message));
        return std::move(*created);
    };
    const std::unique_ptr<ShaderCompiler> compiler = open();
    const auto compile = [](ShaderCompiler& c) {
        auto compiled = c.compile({.module = "Main"});
        REQUIRE_MESSAGE(compiled.has_value(), (compiled ? std::string() : compiled.error().message));
        return std::move(*compiled);
    };
    const auto first = compile(*compiler);
    CHECK(compiler->cacheStats().misses == 1);
    const auto again = compile(*compiler);
    CHECK(compiler->cacheStats().hits == 1);
    CHECK(again.spirv == first.spirv);
    CHECK(again.dependencies == first.dependencies);
    CHECK(containsFile(again.dependencies, "Value.slang"));

    // Another compiler, as another process would be.
    const std::unique_ptr<ShaderCompiler> other = open();
    CHECK(compile(*other).spirv == first.spirv);
    CHECK(other->cacheStats().hits == 1);
    // Other options are other entries.
    const std::unique_ptr<ShaderCompiler> debug = open(true);
    CHECK(compile(*debug).spirv != first.spirv);
    CHECK(debug->cacheStats().misses == 1);

    // Reflection and entry point lists are cached the same way.
    REQUIRE(compiler->entryPoints("Main").has_value());
    CHECK(compiler->entryPoints("Main").value() == std::vector<std::string>{"main"});
    const auto reflected = compiler->reflectStruct("Main", "Params");
    REQUIRE(reflected.has_value());
    const auto reflectedAgain = compiler->reflectStruct("Main", "Params");
    REQUIRE(reflectedAgain.has_value());
    CHECK(reflectedAgain->size == reflected->size);
    CHECK(reflectedAgain->fields.size() == 3);
    CHECK(compiler->cacheStats().hits == 3);

    // An edit to the imported module, not the entry point's own file: a miss, and new code.
    shaders.write("Value.slang", "module Value;\npublic float value() { return 2.0; }\n");
    const uint32_t missesBefore = compiler->cacheStats().misses;
    const auto edited = compile(*compiler);
    CHECK(compiler->cacheStats().misses == missesBefore + 1);
    CHECK(edited.spirv != first.spirv);
    CHECK(compile(*compiler).spirv == edited.spirv);

    // A damaged entry is a miss, and the compile still succeeds.
    for (const auto& entry : std::filesystem::directory_iterator(cache)) {
        std::filesystem::resize_file(entry.path(), std::filesystem::file_size(entry.path()) / 2);
    }
    const uint32_t missesBeforeDamage = compiler->cacheStats().misses;
    CHECK(compile(*compiler).spirv == edited.spirv);
    CHECK(compiler->cacheStats().misses == missesBeforeDamage + 1);
}

// A release download carries its shaders with a filled cache: unpacked anywhere, the cache still answers, and its
// entries name no folder of the machine that filled it.
TEST_CASE("a shader cache moved with its shaders still answers, and holds no absolute path") {
    const ScratchShaders packed("shader_cache_packed");
    const ScratchShaders unpacked("shader_cache_unpacked");
    packed.write("Value.slang", "module Value;\npublic float value() { return 1.0; }\n");
    packed.write("Main.slang", R"(import Value;
[shader("compute")]
[numthreads(1, 1, 1)]
void main(uniform float4* out) { out[0] = float4(value()); }
)");
    const auto compileIn = [](const std::filesystem::path& directory) {
        auto compiler = ShaderCompiler::create({.shaderDirectory = directory, .cacheDirectory = directory / "cache"});
        REQUIRE_MESSAGE(compiler.has_value(), (compiler ? std::string() : compiler.error().message));
        auto compiled = (*compiler)->compile({.module = "Main"});
        REQUIRE_MESSAGE(compiled.has_value(), (compiled ? std::string() : compiled.error().message));
        return std::pair((*compiler)->cacheStats(), std::move(*compiled));
    };
    const auto [filled, first] = compileIn(packed.directory());
    CHECK(filled.misses == 1);
    for (const auto& entry : std::filesystem::directory_iterator(packed.directory() / "cache")) {
        std::ifstream file(entry.path(), std::ios::binary);
        const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        CHECK_MESSAGE(bytes.find("vcpt_tests") == std::string::npos, entry.path().filename().string());
    }

    std::filesystem::copy(packed.directory(), unpacked.directory(),
                          std::filesystem::copy_options::recursive | std::filesystem::copy_options::overwrite_existing);
    std::filesystem::remove(packed.directory() / "Value.slang"); // only the copy's own files may answer
    const auto [moved, second] = compileIn(unpacked.directory());
    CHECK(moved.hits == 1);
    CHECK(moved.misses == 0);
    CHECK(second.spirv == first.spirv);
    CHECK(containsFile(second.dependencies, "Value.slang"));
}
