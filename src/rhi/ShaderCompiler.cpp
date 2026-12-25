#include "rhi/ShaderCompiler.h"

#include "core/Files.h"

#include <slang-com-ptr.h>
#include <slang-tag-version.h>
#include <slang.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstring>
#include <format>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <utility>

namespace vcpt::rhi {

namespace {

std::string toString(slang::IBlob* blob) {
    if (blob == nullptr) {
        return {};
    }
    return {static_cast<const char*>(blob->getBufferPointer()), blob->getBufferSize()};
}

// The failure for a Slang call, with its diagnostics if it produced any.
std::unexpected<Error> slangFailure(std::string_view what, slang::IBlob* diagnostics) {
    std::string text = toString(diagnostics);
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
        text.pop_back();
    }
    return std::unexpected(Error{text.empty() ? std::string(what) : std::format("{}:\n{}", what, text)});
}

// Every option that shapes generated code, in one place (decision 0006). The cache key is built from these same
// values, so changing any of them can never reuse a result compiled without the change.
struct SessionOptions {
    slang::TargetDesc target{};
    std::vector<slang::CompilerOptionEntry> options;
    std::string searchPath;
};

Result<SessionOptions> sessionOptions(slang::IGlobalSession& globalSession, const ShaderCompilerDesc& desc) {
    const SlangProfileID profile = globalSession.findProfile("spirv_1_6");
    if (profile == SLANG_PROFILE_UNKNOWN) {
        return makeError("Slang doesn't know the profile spirv_1_6");
    }
    SessionOptions setup;
    setup.target = slang::TargetDesc{
        .format = SLANG_SPIRV,
        .profile = profile,
        .forceGLSLScalarBufferLayout = true,
    };

    // Capabilities every pipeline may use, declared up front: otherwise Slang warns that it implicitly upgraded the
    // profile when a shader uses them, and warnings are errors (design note M2, research findings and step 8).
    // - spvRayQueryKHR: inline ray queries.
    // - nonuniformqualifier: NonUniformResourceIndex on bindless indices that vary per hit. Without it Slang's warning
    //   lists unrelated texture capabilities; the SPIR-V only gains ShaderNonUniform and
    //   SampledImageArrayNonUniformIndexing, which the device requires.
    const SlangCapabilityID rayQuery = globalSession.findCapability("spvRayQueryKHR");
    const SlangCapabilityID nonUniform = globalSession.findCapability("nonuniformqualifier");
    if (rayQuery == SLANG_CAPABILITY_UNKNOWN || nonUniform == SLANG_CAPABILITY_UNKNOWN) {
        return makeError("Slang doesn't know the capabilities spvRayQueryKHR and nonuniformqualifier");
    }

    using slang::CompilerOptionName;
    using slang::CompilerOptionValueKind;
    setup.options = {
        slang::CompilerOptionEntry{
            .name = CompilerOptionName::Capability,
            .value = {.kind = CompilerOptionValueKind::Int, .intValue0 = static_cast<int32_t>(rayQuery)}},
        slang::CompilerOptionEntry{
            .name = CompilerOptionName::Capability,
            .value = {.kind = CompilerOptionValueKind::Int, .intValue0 = static_cast<int32_t>(nonUniform)}},
        // Row-major storage with column vectors: M[i] is row i of host memory (decision 0005).
        slang::CompilerOptionEntry{.name = CompilerOptionName::MatrixLayoutRow,
                                   .value = {.kind = CompilerOptionValueKind::Int, .intValue0 = 1}},
        // Scalar layout for buffers and pointers (-fvk-use-scalar-layout), matching C++ for every shared struct.
        slang::CompilerOptionEntry{.name = CompilerOptionName::GLSLForceScalarLayout,
                                   .value = {.kind = CompilerOptionValueKind::Int, .intValue0 = 1}},
        // Storage images carry no format qualifier, so one bindless array serves every float format (the device
        // requires shaderStorageImageRead/WriteWithoutFormat).
        slang::CompilerOptionEntry{.name = CompilerOptionName::DefaultImageFormatUnknown,
                                   .value = {.kind = CompilerOptionValueKind::Int, .intValue0 = 1}},
        slang::CompilerOptionEntry{.name = CompilerOptionName::WarningsAsErrors,
                                   .value = {.kind = CompilerOptionValueKind::String, .stringValue0 = "all"}},
        slang::CompilerOptionEntry{
            .name = CompilerOptionName::DebugInformation,
            .value = {.kind = CompilerOptionValueKind::Int,
                      .intValue0 = static_cast<int32_t>(desc.debugInfo ? SLANG_DEBUG_INFO_LEVEL_STANDARD
                                                                       : SLANG_DEBUG_INFO_LEVEL_NONE)}},
    };
    setup.searchPath = desc.shaderDirectory.string();
    return setup;
}

// A Slang session with the compiler's options: one per compile, so every compile reads the files as they are now, or
// one a batch shares (ShaderCompiler::reuseSession).
Result<Slang::ComPtr<slang::ISession>> createSession(slang::IGlobalSession& globalSession,
                                                     const SessionOptions& setup) {
    const char* searchPaths[] = {setup.searchPath.c_str()}; // NOLINT(modernize-avoid-c-arrays): Slang takes a C array
    const slang::SessionDesc sessionDesc{
        .targets = &setup.target,
        .targetCount = 1,
        .defaultMatrixLayoutMode = SLANG_MATRIX_LAYOUT_ROW_MAJOR,
        .searchPaths = searchPaths,
        .searchPathCount = 1,
        .compilerOptionEntries = setup.options.data(),
        .compilerOptionEntryCount = static_cast<uint32_t>(setup.options.size()),
    };
    Slang::ComPtr<slang::ISession> session;
    if (SLANG_FAILED(globalSession.createSession(sessionDesc, session.writeRef()))) {
        return makeError("couldn't create a Slang session");
    }
    return session;
}

// The session's settings as text: Slang's version, the target, the matrix layout and every compiler option's value.
// Part of every cache key. Not the search path: an entry's source files are checked by content, and a cache shipped
// with its shaders must hit wherever they are unpacked.
std::string fingerprintOf(const SessionOptions& setup, std::string_view slangVersion) {
    std::string text =
        std::format("slang {}; target {} {} {}; row-major", slangVersion, static_cast<int>(setup.target.format),
                    static_cast<int>(setup.target.profile), setup.target.forceGLSLScalarBufferLayout);
    for (const slang::CompilerOptionEntry& entry : setup.options) {
        text += std::format("; {} {} {} {} {} {}", static_cast<int>(entry.name), static_cast<int>(entry.value.kind),
                            entry.value.intValue0, entry.value.intValue1,
                            entry.value.stringValue0 != nullptr ? entry.value.stringValue0 : "",
                            entry.value.stringValue1 != nullptr ? entry.value.stringValue1 : "");
    }
    return text;
}

// Slang's `import a.b;` finds a/b.slang, but ISession::loadModule takes its argument as a file name, so the dotted
// module names used everywhere else are turned into paths here.
std::string modulePath(std::string_view module) {
    std::string path(module);
    std::ranges::replace(path, '.', '/');
    return path;
}

// Every file the module read: its own, its imports' (transitively), and their includes. Slang lists them all on the
// module, so a session shared by several modules still gives each only its own: in a fresh session the list equals
// every loaded module's together, checked for all 39 of the renderer's modules on 2026-12-06. Built-in modules have no
// file on disk and are skipped.
std::vector<std::filesystem::path> moduleDependencies(slang::IModule& module) {
    std::set<std::filesystem::path> dependencies;
    for (SlangInt32 file = 0; file < module.getDependencyFileCount(); ++file) {
        const std::filesystem::path path = module.getDependencyFilePath(file);
        std::error_code error;
        if (std::filesystem::is_regular_file(path, error)) {
            dependencies.insert(std::filesystem::weakly_canonical(path, error));
        }
    }
    return {dependencies.begin(), dependencies.end()};
}

// FNV-1a, 64-bit. Source: Fowler, Noll and Vo, "FNV hash" (IETF draft-eastlake-fnv).
uint64_t fnv1a64(std::span<const char> bytes) {
    uint64_t hash = 0xCBF29CE484222325ULL;
    for (const char byte : bytes) {
        hash ^= static_cast<uint8_t>(byte);
        hash *= 0x100000001B3ULL;
    }
    return hash;
}

std::optional<uint64_t> hashFile(const std::filesystem::path& path) {
    const std::optional<std::string> content = readFileText(path);
    if (!content) {
        return std::nullopt;
    }
    return fnv1a64(*content);
}

// The disk cache (decision 0031). An entry is one file named by its key's hash: the key itself (so a hash collision
// is a miss), every source file the result was compiled from with its content hash (its path relative to the shader
// directory, so the two can move together), and the result's bytes. It's
// used only while every one of those files still hashes the same, so an edit anywhere in a module's imports or
// includes recompiles it, as hot reload needs. Writes go to a unique temporary name and are renamed into place, so
// concurrent processes never see half an entry.
constexpr std::array<char, 4> kCacheMagic = {'V', 'C', 'S', 'H'};
constexpr uint32_t kCacheFormat = 2; // 2: source files relative to the shader directory

class EntryWriter {
public:
    template <typename T>
    void value(const T& item) {
        const auto* first = reinterpret_cast<const char*>(&item);
        m_bytes.insert(m_bytes.end(), first, first + sizeof(T));
    }
    void string(std::string_view text) {
        value(static_cast<uint32_t>(text.size()));
        m_bytes.insert(m_bytes.end(), text.begin(), text.end());
    }
    void bytes(std::span<const char> data) {
        value(static_cast<uint64_t>(data.size()));
        m_bytes.insert(m_bytes.end(), data.begin(), data.end());
    }
    const std::string& data() const { return m_bytes; }

private:
    std::string m_bytes;
};

// Reads what EntryWriter wrote; any overrun makes ok() false.
class EntryReader {
public:
    explicit EntryReader(std::string_view bytes) : m_bytes(bytes) {}

    template <typename T>
    T value() {
        T item{};
        if (m_offset + sizeof(T) > m_bytes.size()) {
            m_ok = false;
            return item;
        }
        std::memcpy(&item, m_bytes.data() + m_offset, sizeof(T));
        m_offset += sizeof(T);
        return item;
    }
    std::string string() { return take(value<uint32_t>()); }
    std::string bytes() { return take(value<uint64_t>()); }
    bool ok() const { return m_ok; }
    bool atEnd() const { return m_offset == m_bytes.size(); }

private:
    std::string take(uint64_t size) {
        if (!m_ok || size > m_bytes.size() - m_offset) {
            m_ok = false;
            return {};
        }
        std::string text(m_bytes.substr(m_offset, static_cast<size_t>(size)));
        m_offset += static_cast<size_t>(size);
        return text;
    }

    std::string_view m_bytes;
    size_t m_offset = 0;
    bool m_ok = true;
};

std::string utf8String(const std::filesystem::path& path) {
    const std::u8string text = path.generic_u8string();
    return {text.begin(), text.end()};
}

std::filesystem::path utf8Path(const std::string& text) {
    return std::u8string(text.begin(), text.end());
}

std::filesystem::path entryPath(const std::filesystem::path& directory, const std::string& key) {
    return directory / std::format("{:016x}.vcsh", fnv1a64(key));
}

// How long a compile took, in seconds, beside its entry: kept when the entry goes stale, so a batch after an edit can
// start its slowest compiles first.
std::filesystem::path timePath(const std::filesystem::path& directory, const std::string& key) {
    return directory / std::format("{:016x}.time", fnv1a64(key));
}

struct CachedResult {
    std::string payload;
    std::vector<std::filesystem::path> dependencies;
};

std::optional<CachedResult> cacheLookup(const ShaderCompilerDesc& desc, const std::string& key, FileHashes& hashes) {
    const std::filesystem::path& directory = desc.cacheDirectory;
    if (directory.empty()) {
        return std::nullopt;
    }
    const std::optional<std::string> content = readFileText(entryPath(directory, key));
    if (!content) {
        return std::nullopt;
    }
    EntryReader reader(*content);
    const auto magic = reader.value<std::array<char, 4>>();
    const auto format = reader.value<uint32_t>();
    if (magic != kCacheMagic || format != kCacheFormat || reader.string() != key) {
        return std::nullopt;
    }
    CachedResult result;
    const std::filesystem::path& sourceRoot = desc.shaderDirectory; // resolved by create()
    const auto sources = reader.value<uint32_t>();
    for (uint32_t i = 0; i < sources && reader.ok(); ++i) {
        // As moduleDependencies gives it; an absolute path (a source outside the directory) stays as it is.
        std::filesystem::path path = (sourceRoot / utf8Path(reader.string())).lexically_normal();
        const auto hash = reader.value<uint64_t>();
        if (!reader.ok() || hashes.hash(path) != hash) {
            return std::nullopt; // a source changed (or vanished) since: compile again
        }
        result.dependencies.push_back(std::move(path));
    }
    result.payload = reader.bytes();
    if (!reader.ok() || !reader.atEnd()) {
        return std::nullopt;
    }
    return result;
}

// Failing to store isn't an error: the next run just compiles again.
void cacheStore(const ShaderCompilerDesc& desc, const std::string& key,
                std::span<const std::filesystem::path> dependencies, std::span<const char> payload,
                FileHashes& hashes) {
    const std::filesystem::path& directory = desc.cacheDirectory;
    if (directory.empty()) {
        return;
    }
    std::error_code error;
    const std::filesystem::path& sourceRoot = desc.shaderDirectory; // resolved by create()
    EntryWriter writer;
    writer.value(kCacheMagic);
    writer.value(kCacheFormat);
    writer.string(key);
    writer.value(static_cast<uint32_t>(dependencies.size()));
    for (const std::filesystem::path& path : dependencies) {
        const std::optional<uint64_t> hash = hashes.hash(path);
        if (!hash) {
            return;
        }
        const std::filesystem::path relative = path.lexically_relative(sourceRoot);
        const bool inside = !relative.empty() && *relative.begin() != "..";
        writer.string(utf8String(inside ? relative : path));
        writer.value(*hash);
    }
    writer.bytes(payload);

    std::filesystem::create_directories(directory, error);
    const std::filesystem::path target = entryPath(directory, key);
    std::filesystem::path temporary = target;
    temporary += std::format(".{:016x}.tmp", std::random_device{}() ^ (uint64_t{std::random_device{}()} << 32U));
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        file.write(writer.data().data(), static_cast<std::streamsize>(writer.data().size()));
        if (!file) {
            std::filesystem::remove(temporary, error);
            return;
        }
    }
    std::filesystem::rename(temporary, target, error);
    if (error) {
        std::filesystem::remove(temporary, error);
    }
}

} // namespace

std::optional<uint64_t> FileHashes::hash(const std::filesystem::path& path) {
    std::error_code error;
    const std::filesystem::directory_entry file(path, error); // one query for both the time and the size
    const std::filesystem::file_time_type time = file.last_write_time(error);
    const uintmax_t size = error ? 0 : file.file_size(error);
    if (error) {
        m_entries.erase(path);
        return std::nullopt;
    }
    if (const auto found = m_entries.find(path);
        found != m_entries.end() && found->second.time == time && found->second.size == size) {
        return found->second.hash;
    }
    const std::optional<uint64_t> hashed = hashFile(path);
    if (hashed) {
        m_entries.insert_or_assign(path, Entry{.time = time, .size = size, .hash = *hashed});
    }
    return hashed;
}

Result<std::unique_ptr<ShaderCompiler>> ShaderCompiler::create(const ShaderCompilerDesc& given) {
    // Resolved once: the disk cache names every source relative to it, and resolving a path reads the disk.
    ShaderCompilerDesc desc = given;
    std::error_code error;
    if (auto resolved = std::filesystem::weakly_canonical(given.shaderDirectory, error); !error) {
        desc.shaderDirectory = std::move(resolved);
    }
    std::unique_ptr<ShaderCompiler> compiler(new ShaderCompiler(desc));
    if (SLANG_FAILED(slang::createGlobalSession(&compiler->m_globalSession))) {
        return makeError("couldn't create the Slang global session");
    }
    if (compiler->version() != SLANG_TAG_VERSION) {
        return makeError("the loaded slang.dll is version {}, but the engine was built against Slang {}. Another "
                         "slang.dll (the Vulkan SDK's?) is earlier on the DLL search path.",
                         compiler->version(), SLANG_TAG_VERSION);
    }
    if (!std::filesystem::is_directory(desc.shaderDirectory)) {
        return makeError("the shader directory '{}' doesn't exist", desc.shaderDirectory.string());
    }
    auto setup = sessionOptions(*compiler->m_globalSession, desc);
    if (!setup) {
        return std::unexpected(setup.error());
    }
    compiler->m_fingerprint = fingerprintOf(*setup, compiler->version());
    return compiler;
}

std::unique_ptr<ShaderCompiler> ShaderCompiler::createWorker(const ShaderCompiler& from) {
    std::unique_ptr<ShaderCompiler> worker(new ShaderCompiler(from.m_desc));
    worker->m_fingerprint = from.m_fingerprint;
    return worker;
}

Result<> ShaderCompiler::openGlobalSession() {
    if (m_globalSession == nullptr && SLANG_FAILED(slang::createGlobalSession(&m_globalSession))) {
        m_globalSession = nullptr;
        return makeError("couldn't create a Slang global session");
    }
    return {};
}

Result<slang::ISession*> ShaderCompiler::openSession() {
    if (m_session != nullptr) {
        return m_session;
    }
    if (auto opened = openGlobalSession(); !opened) {
        return std::unexpected(opened.error());
    }
    auto setup = sessionOptions(*m_globalSession, m_desc);
    if (!setup) {
        return std::unexpected(setup.error());
    }
    auto session = createSession(*m_globalSession, *setup);
    if (!session) {
        return std::unexpected(session.error());
    }
    m_session = session->detach();
    return m_session;
}

void ShaderCompiler::closeSession() {
    if (m_session != nullptr) {
        m_session->release();
        m_session = nullptr;
    }
}

ShaderCompiler::SessionCloser::~SessionCloser() {
    if (!m_compiler->m_reuseSession) {
        m_compiler->closeSession();
    }
}

void ShaderCompiler::reuseSession(bool reuse) {
    m_reuseSession = reuse;
    if (!reuse) {
        closeSession();
    }
}

ShaderCompiler::~ShaderCompiler() {
    closeSession();
    if (m_globalSession != nullptr) {
        m_globalSession->release();
    }
}

std::string_view ShaderCompiler::version() const {
    return m_globalSession->getBuildTagString();
}

std::string ShaderCompiler::spirvKey(const ShaderDesc& desc) const {
    std::string constants;
    for (const ShaderConstant& constant : desc.constants) {
        constants += std::format(" {}={}", constant.name, constant.value ? 1 : 0);
    }
    return std::format("spirv {} {}{}; {}", desc.module, desc.entryPoint, constants, m_fingerprint);
}

double ShaderCompiler::lastCompileSeconds(const ShaderDesc& desc) const {
    if (m_desc.cacheDirectory.empty()) {
        return 0.0;
    }
    const std::optional<std::string> text = readFileText(timePath(m_desc.cacheDirectory, spirvKey(desc)));
    double seconds = 0.0;
    if (!text || std::from_chars(text->data(), text->data() + text->size(), seconds).ec != std::errc{}) {
        return 0.0;
    }
    return seconds;
}

Result<CompiledShader> ShaderCompiler::compile(const ShaderDesc& desc) {
    const std::string key = spirvKey(desc);
    if (std::optional<CachedResult> cached = cacheLookup(m_desc, key, m_fileHashes)) {
        if (cached->payload.size() % sizeof(uint32_t) == 0 && !cached->payload.empty()) {
            ++m_cacheStats.hits;
            CompiledShader compiled{.dependencies = std::move(cached->dependencies)};
            compiled.spirv.resize(cached->payload.size() / sizeof(uint32_t));
            std::memcpy(compiled.spirv.data(), cached->payload.data(), cached->payload.size());
            return compiled;
        }
    }
    if (!m_desc.cacheDirectory.empty()) {
        ++m_cacheStats.misses;
    }

    const auto compileStart = std::chrono::steady_clock::now();
    auto session = openSession();
    if (!session) {
        return std::unexpected(session.error());
    }
    const SessionCloser closer(*this);

    Slang::ComPtr<slang::IBlob> diagnostics;
    slang::IModule* module = (*session)->loadModule(modulePath(desc.module).c_str(), diagnostics.writeRef());
    if (module == nullptr) {
        return slangFailure(std::format("shader module '{}' failed to load", desc.module), diagnostics.get());
    }

    Slang::ComPtr<slang::IEntryPoint> entryPoint;
    if (SLANG_FAILED(module->findEntryPointByName(desc.entryPoint.c_str(), entryPoint.writeRef()))) {
        return makeError("shader module '{}' has no entry point '{}' marked with [shader(...)]", desc.module,
                         desc.entryPoint);
    }

    // The link-time constants, as a module of `export static const bool` lines composed ahead of the pass's module (the
    // module providing the values comes first), so the linked program is optimized with them before code generation
    // and the branches they turn off fold away. Its name follows the values, so a session that compiled the same set
    // before reuses it.
    // Source: the Slang user guide, "Link-time specialization".
    std::vector<slang::IComponentType*> components;
    if (!desc.constants.empty()) {
        std::string name = "vcpt_constants";
        std::string source;
        for (const ShaderConstant& constant : desc.constants) {
            name += std::format("_{}{}", constant.name, constant.value ? 1 : 0);
            source +=
                std::format("export static const bool {} = {};\n", constant.name, constant.value ? "true" : "false");
        }
        slang::IModule* values = (*session)->loadModuleFromSourceString(name.c_str(), (name + ".slang").c_str(),
                                                                        source.c_str(), diagnostics.writeRef());
        if (values == nullptr) {
            return slangFailure(std::format("the link-time constants for '{}' failed to load", desc.module),
                                diagnostics.get());
        }
        components.push_back(values);
    }
    components.push_back(module);
    components.push_back(entryPoint.get());
    Slang::ComPtr<slang::IComponentType> program;
    if (SLANG_FAILED((*session)->createCompositeComponentType(components.data(), components.size(), program.writeRef(),
                                                              diagnostics.writeRef()))) {
        return slangFailure(std::format("'{}' in '{}' failed to compose", desc.entryPoint, desc.module),
                            diagnostics.get());
    }
    Slang::ComPtr<slang::IComponentType> linked;
    if (SLANG_FAILED(program->link(linked.writeRef(), diagnostics.writeRef()))) {
        return slangFailure(std::format("'{}' in '{}' failed to link", desc.entryPoint, desc.module),
                            diagnostics.get());
    }
    Slang::ComPtr<slang::IBlob> code;
    if (SLANG_FAILED(linked->getEntryPointCode(0, 0, code.writeRef(), diagnostics.writeRef()))) {
        return slangFailure(std::format("'{}' in '{}' failed to generate SPIR-V", desc.entryPoint, desc.module),
                            diagnostics.get());
    }
    const size_t bytes = code->getBufferSize();
    if (bytes == 0 || bytes % sizeof(uint32_t) != 0) {
        return makeError("'{}' in '{}' produced {} bytes of SPIR-V, which isn't a whole number of words",
                         desc.entryPoint, desc.module, bytes);
    }

    CompiledShader compiled;
    compiled.spirv.resize(bytes / sizeof(uint32_t));
    std::memcpy(compiled.spirv.data(), code->getBufferPointer(), bytes);
    compiled.dependencies = moduleDependencies(*module);
    cacheStore(m_desc, key, compiled.dependencies, std::span(static_cast<const char*>(code->getBufferPointer()), bytes),
               m_fileHashes);
    if (!m_desc.cacheDirectory.empty()) {
        // Failing to write it only loses the order hint.
        std::ofstream(timePath(m_desc.cacheDirectory, key), std::ios::trunc)
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - compileStart).count();
    }
    return compiled;
}

Result<std::vector<std::string>> ShaderCompiler::entryPoints(const std::string& module) {
    const std::string key = std::format("entry points {}; {}", module, m_fingerprint);
    if (std::optional<CachedResult> cached = cacheLookup(m_desc, key, m_fileHashes)) {
        EntryReader reader(cached->payload);
        const auto count = reader.value<uint32_t>();
        std::vector<std::string> names(std::min<size_t>(count, cached->payload.size())); // a corrupt count can't
        for (std::string& name : names) {                                                // allocate past the entry
            name = reader.string();
        }
        if (reader.ok() && reader.atEnd() && names.size() == count) {
            ++m_cacheStats.hits;
            return names;
        }
    }
    if (!m_desc.cacheDirectory.empty()) {
        ++m_cacheStats.misses;
    }

    auto session = openSession();
    if (!session) {
        return std::unexpected(session.error());
    }
    const SessionCloser closer(*this);
    Slang::ComPtr<slang::IBlob> diagnostics;
    slang::IModule* loaded = (*session)->loadModule(modulePath(module).c_str(), diagnostics.writeRef());
    if (loaded == nullptr) {
        return slangFailure(std::format("shader module '{}' failed to load", module), diagnostics.get());
    }
    std::vector<std::string> names;
    for (SlangInt32 index = 0; index < loaded->getDefinedEntryPointCount(); ++index) {
        Slang::ComPtr<slang::IEntryPoint> entryPoint;
        if (SLANG_SUCCEEDED(loaded->getDefinedEntryPoint(index, entryPoint.writeRef()))) {
            names.emplace_back(entryPoint->getFunctionReflection()->getName());
        }
    }
    EntryWriter payload;
    payload.value(static_cast<uint32_t>(names.size()));
    for (const std::string& name : names) {
        payload.string(name);
    }
    cacheStore(m_desc, key, moduleDependencies(*loaded), payload.data(), m_fileHashes);
    return names;
}

Result<ReflectedStruct> ShaderCompiler::reflectStruct(const std::string& module, const std::string& typeName) {
    const std::string key = std::format("struct {} {}; {}", module, typeName, m_fingerprint);
    if (std::optional<CachedResult> cached = cacheLookup(m_desc, key, m_fileHashes)) {
        EntryReader reader(cached->payload);
        ReflectedStruct reflected{.name = reader.string(), .size = reader.value<uint64_t>()};
        const auto count = reader.value<uint32_t>();
        reflected.fields.resize(std::min<size_t>(count, cached->payload.size())); // as for entry point names
        for (ReflectedField& field : reflected.fields) {
            field.name = reader.string();
            field.offset = reader.value<uint64_t>();
            field.size = reader.value<uint64_t>();
        }
        if (reader.ok() && reader.atEnd() && reflected.fields.size() == count) {
            ++m_cacheStats.hits;
            return reflected;
        }
    }
    if (!m_desc.cacheDirectory.empty()) {
        ++m_cacheStats.misses;
    }

    auto session = openSession();
    if (!session) {
        return std::unexpected(session.error());
    }
    const SessionCloser closer(*this);
    Slang::ComPtr<slang::IBlob> diagnostics;
    slang::IModule* loaded = (*session)->loadModule(modulePath(module).c_str(), diagnostics.writeRef());
    if (loaded == nullptr) {
        return slangFailure(std::format("shader module '{}' failed to load", module), diagnostics.get());
    }
    slang::ProgramLayout* program = loaded->getLayout(0, diagnostics.writeRef());
    if (program == nullptr) {
        return slangFailure(std::format("shader module '{}' has no layout", module), diagnostics.get());
    }
    slang::TypeReflection* type = program->findTypeByName(typeName.c_str());
    if (type == nullptr) {
        return makeError("shader module '{}' doesn't declare a type named '{}'", module, typeName);
    }
    // Structured-buffer rules: the layout the scalar-layout option applies to buffer and pointer data.
    slang::TypeLayoutReflection* layout = program->getTypeLayout(type, slang::LayoutRules::DefaultStructuredBuffer);
    if (layout == nullptr || layout->getKind() != slang::TypeReflection::Kind::Struct) {
        return makeError("'{}' in shader module '{}' isn't a struct", typeName, module);
    }

    ReflectedStruct reflected{.name = typeName, .size = layout->getSize()};
    for (unsigned int index = 0; index < layout->getFieldCount(); ++index) {
        slang::VariableLayoutReflection* field = layout->getFieldByIndex(index);
        reflected.fields.push_back(ReflectedField{
            .name = field->getName(),
            .offset = field->getOffset(),
            .size = field->getTypeLayout()->getSize(),
        });
    }
    EntryWriter payload;
    payload.string(reflected.name);
    payload.value(static_cast<uint64_t>(reflected.size));
    payload.value(static_cast<uint32_t>(reflected.fields.size()));
    for (const ReflectedField& field : reflected.fields) {
        payload.string(field.name);
        payload.value(static_cast<uint64_t>(field.offset));
        payload.value(static_cast<uint64_t>(field.size));
    }
    cacheStore(m_desc, key, moduleDependencies(*loaded), payload.data(), m_fileHashes);
    return reflected;
}

} // namespace vcpt::rhi
