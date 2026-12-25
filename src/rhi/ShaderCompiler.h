#pragma once

#include "core/Error.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace slang {
struct IGlobalSession;
struct ISession;
} // namespace slang

namespace vcpt::rhi {

// A link-time constant (Slang's `extern static const`): the value a pipeline variant gives a feature switch, so the
// feature's code folds away where it's off (per-scene variants, the design notes, step 5).
struct ShaderConstant {
    std::string name;
    bool value = false;

    bool operator==(const ShaderConstant&) const = default;
};

struct ShaderDesc {
    // The module as an `import` names it: "debug.TestPattern" for shaders/debug/TestPattern.slang.
    std::string module;
    std::string entryPoint = "main";
    // Values for the modules' `extern static const bool` switches; the rest keep their defaults.
    std::vector<ShaderConstant> constants;
};

struct CompiledShader {
    std::vector<uint32_t> spirv;
    // Every source file the program read, the module's own imports and includes included: what hot reload watches.
    std::vector<std::filesystem::path> dependencies;
};

// Slang's layout of a struct, as reflection reports it.
struct ReflectedField {
    std::string name;
    size_t offset = 0;
    size_t size = 0;
};

struct ReflectedStruct {
    std::string name;
    size_t size = 0;
    std::vector<ReflectedField> fields;
};

struct ShaderCompilerDesc {
    std::filesystem::path shaderDirectory; // the import search path
    bool debugInfo = false;                // full debug info, for RenderDoc and Nsight source views
    // Where compiled results are kept between runs; empty disables the cache. An entry is used only while every
    // source file it was compiled from is unchanged (decision 0031).
    std::filesystem::path cacheDirectory;
};

// Source files' content hashes, remembered by write time and size. A cache lookup checks every file its shader read,
// and a renderer's pipelines share most of them; an edit changes the write time, so hot reload still sees it.
class FileHashes {
public:
    // nullopt when the file can't be read.
    std::optional<uint64_t> hash(const std::filesystem::path& path);

private:
    struct Entry {
        std::filesystem::file_time_type time;
        uintmax_t size = 0;
        uint64_t hash = 0;
    };
    std::map<std::filesystem::path, Entry> m_entries;
};

// How often the disk cache answered, since the compiler was created.
struct ShaderCacheStats {
    uint32_t hits = 0;
    uint32_t misses = 0;
};

// Compiles Slang to SPIR-V through the Slang API, with every option fixed in one place (decision 0006): SPIR-V 1.6,
// row-major matrix storage (decision 0005), scalar layout for buffers and pointers, and warnings as errors. Each
// compile opens a fresh session, so edited files are always re-read. With a cache directory, compile(),
// entryPoints() and reflectStruct() first look for a result compiled from the same sources with the same options
// (decision 0031): Slang is most of a cold start's time.
class ShaderCompiler {
public:
    // Fails if the loaded slang.dll isn't the version the headers came from: the Vulkan SDK ships its own.
    static Result<std::unique_ptr<ShaderCompiler>> create(const ShaderCompilerDesc& desc);

    // A compiler for another thread, with `from`'s options and disk cache. It opens its Slang global session only when
    // it first misses the cache: a warm start's workers never pay for one.
    static std::unique_ptr<ShaderCompiler> createWorker(const ShaderCompiler& from);

    ShaderCompiler(const ShaderCompiler&) = delete;
    ShaderCompiler& operator=(const ShaderCompiler&) = delete;
    ShaderCompiler(ShaderCompiler&&) = delete;
    ShaderCompiler& operator=(ShaderCompiler&&) = delete;
    ~ShaderCompiler();

    // Compiles one entry point (marked [shader("compute")] in its module). Errors carry Slang's diagnostics.
    Result<CompiledShader> compile(const ShaderDesc& desc);

    // How long the entry point's last compile took, kept beside its cache entry even once that entry is stale; 0 if it
    // was never compiled here. A batch starts its slowest compiles first by it.
    double lastCompileSeconds(const ShaderDesc& desc) const;

    // Loads a module and returns the names of the entry points it defines, without generating code.
    Result<std::vector<std::string>> entryPoints(const std::string& module);

    // The layout of a struct declared in (or included by) `module`, as buffers and pointers lay it out: scalar.
    Result<ReflectedStruct> reflectStruct(const std::string& module, const std::string& typeName);

    const std::filesystem::path& shaderDirectory() const { return m_desc.shaderDirectory; }

    // The loaded Slang library's build tag, for example "2026.18.2".
    std::string_view version() const;

    ShaderCacheStats cacheStats() const { return m_cacheStats; }

    // While on, compiles share one Slang session, so the modules they import are parsed once (a batch of pipelines at
    // startup). Off, the default, each compile opens its own and reads every file as it is now, as hot reload needs.
    // Turning it off drops the shared session.
    void reuseSession(bool reuse);

private:
    explicit ShaderCompiler(ShaderCompilerDesc desc) : m_desc(std::move(desc)) {}

    std::string spirvKey(const ShaderDesc& desc) const;
    // Creates the global session if this compiler has none yet (a worker's first cache miss).
    Result<> openGlobalSession();
    // The session a compile loads its module in: the shared one, or a new one that the compile's SessionCloser closes.
    Result<slang::ISession*> openSession();
    void closeSession();
    class SessionCloser {
    public:
        explicit SessionCloser(ShaderCompiler& compiler) : m_compiler(&compiler) {}
        SessionCloser(const SessionCloser&) = delete;
        SessionCloser& operator=(const SessionCloser&) = delete;
        SessionCloser(SessionCloser&&) = delete;
        SessionCloser& operator=(SessionCloser&&) = delete;
        ~SessionCloser();

    private:
        ShaderCompiler* m_compiler;
    };

    ShaderCompilerDesc m_desc;
    slang::IGlobalSession* m_globalSession = nullptr; // owned: one reference, released in the destructor; a worker's
                                                      // opens on its first cache miss
    std::string m_fingerprint; // Slang's version and every session option's value: part of every cache key
    ShaderCacheStats m_cacheStats;
    FileHashes m_fileHashes;
    slang::ISession* m_session = nullptr; // owned while open: the shared session, or the current compile's
    bool m_reuseSession = false;
};

} // namespace vcpt::rhi
