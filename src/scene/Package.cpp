#include "scene/Package.h"

#include "core/Files.h"
#include "core/Strings.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <iterator>
#include <string_view>
#include <type_traits>
#include <utility>
#include <xxhash.h>

namespace vcpt::scene {

static_assert(std::endian::native == std::endian::little, "the package format is little-endian");
static_assert(std::is_trivially_copyable_v<Primitive> && sizeof(Primitive) == 52);

namespace {

constexpr std::array<char, 4> kMagic = {'V', 'C', 'S', 'C'};
constexpr size_t kAlignment = 16;

enum class SectionKind : uint8_t { Geometry, Meshes, Materials, Textures, Nodes, Skins, Animations, Cameras, Scene };
constexpr std::array<std::string_view, 9> kSectionNames = {"Geometry", "Meshes",     "Materials", "Textures", "Nodes",
                                                           "Skins",    "Animations", "Cameras",   "Scene"};
constexpr uint32_t kSectionCount = static_cast<uint32_t>(kSectionNames.size());

struct Header {
    std::array<char, 4> magic = kMagic;
    uint32_t version = kPackageVersion;
    uint32_t cookerVersion = 0;
    uint32_t sectionCount = kSectionCount;
};
static_assert(sizeof(Header) == 16);

struct SectionEntry {
    uint32_t kind = 0;
    uint32_t reserved = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint64_t hash = 0;
};
static_assert(sizeof(SectionEntry) == 32);

// The KTX2 file identifier. Source: Khronos, "KTX File Format Specification, Version 2.0", section 3.1.
constexpr std::array<unsigned char, 12> kKtx2Identifier = {0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32,
                                                           0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A};

// Appends values to a byte buffer. With Reader it implements the same methods, so one visit function per record type
// defines both directions and they can't drift apart.
class Writer {
public:
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void value(const T& item) {
        append(&item, sizeof(T));
    }

    void string(const std::string& text) {
        value(static_cast<uint32_t>(text.size()));
        append(text.data(), text.size());
    }

    // A count, padding to 16 bytes, then the elements as raw bytes, so bulk data stays uploadable as is.
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void array(const std::vector<T>& items) {
        value(static_cast<uint64_t>(items.size()));
        align();
        append(items.data(), items.size() * sizeof(T));
    }

    template <typename T, typename Visit>
    void records(const std::vector<T>& items, Visit&& visit) {
        value(static_cast<uint64_t>(items.size()));
        for (const T& item : items) {
            visit(*this, item);
        }
    }

    void align() {
        while (m_bytes.size() % kAlignment != 0) {
            m_bytes.push_back(std::byte{0});
        }
    }

    std::vector<std::byte> take() { return std::move(m_bytes); }

private:
    void append(const void* data, size_t size) {
        const auto* first = static_cast<const std::byte*>(data);
        m_bytes.insert(m_bytes.end(), first, first + size);
    }

    std::vector<std::byte> m_bytes;
};

// Reads what Writer wrote, never past the end: the first failure is recorded, and every later read yields zeros.
class Reader {
public:
    Reader(std::span<const std::byte> bytes, std::string_view section) : m_bytes(bytes), m_section(section) {}

    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void value(T& item) {
        if (!take(&item, sizeof(T))) {
            item = T{};
        }
    }

    void string(std::string& text) {
        uint32_t size = 0;
        value(size);
        if (size > remaining()) {
            fail(std::format("a string of {} bytes runs past the end", size));
            return;
        }
        text.assign(reinterpret_cast<const char*>(m_bytes.data() + m_offset), size);
        m_offset += size;
    }

    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void array(std::vector<T>& items) {
        uint64_t count = 0;
        value(count);
        align();
        if (count > remaining() / sizeof(T)) {
            fail(std::format("an array of {} elements runs past the end", count));
            return;
        }
        items.resize(static_cast<size_t>(count));
        take(items.data(), items.size() * sizeof(T));
    }

    template <typename T, typename Visit>
    void records(std::vector<T>& items, Visit&& visit) {
        uint64_t count = 0;
        value(count);
        // Every record takes at least one byte, which bounds the count. The records still grow one at a time as their
        // bytes are read, never all at once from the count: a record holds far more memory than the bytes it's read
        // from (its strings and vectors), so a crafted count would allocate tens of times the file's size.
        if (count > remaining()) {
            fail(std::format("{} records can't fit in the {} bytes left", count, remaining()));
            return;
        }
        items.clear();
        for (uint64_t index = 0; index < count && ok(); ++index) {
            visit(*this, items.emplace_back());
        }
    }

    void align() {
        const size_t aligned = (m_offset + kAlignment - 1) / kAlignment * kAlignment;
        if (aligned > m_bytes.size()) {
            fail("padding runs past the end");
            return;
        }
        m_offset = aligned;
    }

    bool ok() const { return m_error.empty(); }
    bool atEnd() const { return m_offset == m_bytes.size(); }
    const std::string& error() const { return m_error; }

private:
    size_t remaining() const { return m_bytes.size() - m_offset; }

    bool take(void* destination, size_t size) {
        if (size > remaining()) {
            fail(std::format("reading {} bytes runs past the end", size));
            return false;
        }
        if (size > 0) {
            std::memcpy(destination, m_bytes.data() + m_offset, size);
        }
        m_offset += size;
        return true;
    }

    void fail(std::string_view what) {
        if (m_error.empty()) {
            m_error = std::format("section {}: {} (at byte {})", m_section, what, m_offset);
        }
        m_offset = m_bytes.size();
    }

    std::span<const std::byte> m_bytes;
    std::string_view m_section;
    size_t m_offset = 0;
    std::string m_error;
};

// The visit functions: one per record type, used by both Writer (with const records) and Reader.

template <typename Archive, typename MeshType>
void visitMesh(Archive& archive, MeshType& mesh) {
    archive.string(mesh.name);
    archive.value(mesh.skinned);
    archive.array(mesh.primitives);
}

template <typename Archive, typename MaterialType>
void visitMaterial(Archive& archive, MaterialType& material) {
    archive.string(material.name);
    archive.value(material.baseColorFactor);
    archive.value(material.metallicFactor);
    archive.value(material.roughnessFactor);
    archive.value(material.emissiveFactor);
    archive.value(material.emissiveStrength);
    archive.value(material.ior);
    archive.value(material.specularWeight);
    archive.value(material.f82Tint);
    archive.value(material.normalScale);
    archive.value(material.alphaMode);
    archive.value(material.alphaCutoff);
    archive.value(material.doubleSided);
    archive.value(material.emissionHdr);
    archive.value(material.emissionInnerAngle);
    archive.value(material.emissionOuterAngle);
    archive.value(material.flags);
    archive.value(material.baseColorTexture);
    archive.value(material.metallicRoughnessTexture);
    archive.value(material.normalTexture);
    archive.value(material.emissionTexture);
    archive.value(material.normalSpreadTexture);
    archive.value(material.mirrorMaxRoughness);
    archive.value(material.dispersion);
    archive.value(material.absorption);
    archive.value(material.sheenColor);
    archive.value(material.sheenRoughness);
    archive.value(material.anisotropyStrength);
    archive.value(material.anisotropyRotation);
    archive.value(material.anisotropyTexture);
    archive.value(material.coatWeight);
    archive.value(material.coatRoughness);
    archive.value(material.coatNormalScale);
    archive.value(material.coatTexture);
    archive.value(material.coatRoughnessTexture);
    archive.value(material.coatNormalTexture);
}

template <typename Archive, typename TextureType>
void visitTexture(Archive& archive, TextureType& texture) {
    archive.string(texture.name);
    archive.value(texture.usage);
    archive.array(texture.ktx2);
}

template <typename Archive, typename NodeType>
void visitNode(Archive& archive, NodeType& node) {
    archive.string(node.name);
    archive.value(node.parent);
    archive.value(node.translation);
    archive.value(node.rotation);
    archive.value(node.scale);
    archive.value(node.mesh);
    archive.value(node.skin);
    archive.value(node.camera);
    archive.string(node.lightGroup);
}

template <typename Archive, typename SkinType>
void visitSkin(Archive& archive, SkinType& skin) {
    archive.string(skin.name);
    archive.array(skin.joints);
    archive.array(skin.inverseBindMatrices);
}

template <typename Archive, typename ChannelType>
void visitChannel(Archive& archive, ChannelType& channel) {
    archive.value(channel.node);
    archive.value(channel.path);
    archive.value(channel.interpolation);
    archive.array(channel.times);
    archive.array(channel.values);
}

template <typename Archive, typename AnimationType>
void visitAnimation(Archive& archive, AnimationType& animation) {
    archive.string(animation.name);
    archive.records(animation.channels, [](auto& inner, auto& channel) { visitChannel(inner, channel); });
}

template <typename Archive, typename CameraType>
void visitCamera(Archive& archive, CameraType& camera) {
    archive.string(camera.name);
    archive.value(camera.verticalFov);
    archive.value(camera.near);
}

template <typename Archive, typename PackageType>
void visitSection(Archive& archive, PackageType& package, SectionKind kind) {
    switch (kind) {
    case SectionKind::Geometry:
        archive.array(package.positions);
        archive.array(package.attributes);
        archive.array(package.skinInfluences);
        archive.array(package.curvatures);
        archive.array(package.indices);
        break;
    case SectionKind::Meshes:
        archive.records(package.meshes, [](auto& inner, auto& mesh) { visitMesh(inner, mesh); });
        archive.array(package.emissionAverages);
        break;
    case SectionKind::Materials:
        archive.records(package.materials, [](auto& inner, auto& material) { visitMaterial(inner, material); });
        break;
    case SectionKind::Textures:
        archive.records(package.textures, [](auto& inner, auto& texture) { visitTexture(inner, texture); });
        break;
    case SectionKind::Nodes:
        archive.records(package.nodes, [](auto& inner, auto& node) { visitNode(inner, node); });
        break;
    case SectionKind::Skins:
        archive.records(package.skins, [](auto& inner, auto& skin) { visitSkin(inner, skin); });
        break;
    case SectionKind::Animations:
        archive.records(package.animations, [](auto& inner, auto& animation) { visitAnimation(inner, animation); });
        break;
    case SectionKind::Cameras:
        archive.records(package.cameras, [](auto& inner, auto& camera) { visitCamera(inner, camera); });
        break;
    case SectionKind::Scene:
        archive.array(package.rootNodes);
        break;
    }
}

bool isReference(uint32_t index, size_t count) {
    return index == kNone || index < count;
}

} // namespace

uint64_t fnv1a64(std::span<const std::byte> bytes) {
    uint64_t hash = 0xCBF29CE484222325ULL;
    for (const std::byte byte : bytes) {
        hash ^= static_cast<uint64_t>(byte);
        hash *= 0x100000001B3ULL;
    }
    return hash;
}

uint64_t sectionHash(std::span<const std::byte> bytes) {
    return XXH3_64bits(bytes.data(), bytes.size());
}

std::vector<std::byte> serialize(const Package& package) {
    std::array<std::vector<std::byte>, kSectionCount> sections;
    for (uint32_t kind = 0; kind < kSectionCount; ++kind) {
        Writer writer;
        visitSection(writer, package, static_cast<SectionKind>(kind));
        sections[kind] = writer.take();
    }

    Writer file;
    file.value(Header{.cookerVersion = package.cookerVersion});
    uint64_t offset = sizeof(Header) + kSectionCount * sizeof(SectionEntry);
    for (uint32_t kind = 0; kind < kSectionCount; ++kind) {
        offset = (offset + kAlignment - 1) / kAlignment * kAlignment;
        file.value(SectionEntry{
            .kind = kind,
            .offset = offset,
            .size = sections[kind].size(),
            .hash = sectionHash(sections[kind]),
        });
        offset += sections[kind].size();
    }
    std::vector<std::byte> bytes = file.take();
    for (const std::vector<std::byte>& section : sections) {
        bytes.resize((bytes.size() + kAlignment - 1) / kAlignment * kAlignment, std::byte{0});
        bytes.insert(bytes.end(), section.begin(), section.end());
    }
    return bytes;
}

Result<Package> deserialize(std::span<const std::byte> bytes) {
    Header header{};
    if (bytes.size() < sizeof(Header)) {
        return makeError("not a scene package: {} bytes is shorter than the header", bytes.size());
    }
    std::memcpy(&header, bytes.data(), sizeof(Header));
    if (header.magic != kMagic) {
        return makeError("not a scene package: the file doesn't start with VCSC");
    }
    if (header.version != kPackageVersion) {
        return makeError("the package is format version {}, but this build reads version {}; cook the scene again",
                         header.version, kPackageVersion);
    }
    if (header.sectionCount != kSectionCount) {
        return makeError("the package has {} sections, but version {} has {}", header.sectionCount, kPackageVersion,
                         kSectionCount);
    }
    const size_t tableEnd = sizeof(Header) + kSectionCount * sizeof(SectionEntry);
    if (bytes.size() < tableEnd) {
        return makeError("the package is truncated inside its section table");
    }

    Package package;
    package.cookerVersion = header.cookerVersion;
    std::array<bool, kSectionCount> seen{};
    for (uint32_t index = 0; index < kSectionCount; ++index) {
        SectionEntry entry{};
        std::memcpy(&entry, bytes.data() + sizeof(Header) + index * sizeof(SectionEntry), sizeof(SectionEntry));
        if (entry.kind >= kSectionCount || seen[entry.kind]) {
            return makeError("section table entry {} has an unknown or repeated kind {}", index, entry.kind);
        }
        seen[entry.kind] = true;
        const std::string_view name = kSectionNames[entry.kind];
        if (entry.offset < tableEnd || entry.offset > bytes.size() || entry.size > bytes.size() - entry.offset) {
            return makeError("section {}: {} bytes at offset {} lie outside the {}-byte file (truncated?)", name,
                             entry.size, entry.offset, bytes.size());
        }
        const std::span<const std::byte> section =
            bytes.subspan(static_cast<size_t>(entry.offset), static_cast<size_t>(entry.size));
        if (sectionHash(section) != entry.hash) {
            return makeError("section {}: its contents don't match their hash (the file is corrupt)", name);
        }
        Reader reader(section, name);
        visitSection(reader, package, static_cast<SectionKind>(entry.kind));
        if (!reader.ok()) {
            return makeError("{}", reader.error());
        }
        if (!reader.atEnd()) {
            return makeError("section {}: unread bytes after the last record", name);
        }
    }

    if (const std::vector<std::string> problems = validate(package); !problems.empty()) {
        return makeError("the package is inconsistent:\n{}", join(problems, "\n"));
    }
    return package;
}

std::vector<std::string> validate(const Package& p) {
    std::vector<std::string> problems;
    const auto problem = [&problems]<typename... Args>(std::format_string<Args...> format, Args&&... args) {
        problems.push_back(std::format(format, std::forward<Args>(args)...));
    };

    if (p.attributes.size() != p.positions.size()) {
        problem("{} vertex attributes for {} positions", p.attributes.size(), p.positions.size());
    }
    if (!p.skinInfluences.empty() && p.skinInfluences.size() != p.positions.size()) {
        problem("{} skin influences for {} positions", p.skinInfluences.size(), p.positions.size());
    }
    if (!p.curvatures.empty() && p.curvatures.size() != p.positions.size()) {
        problem("{} vertex curvatures for {} positions", p.curvatures.size(), p.positions.size());
    }

    for (size_t m = 0; m < p.meshes.size(); ++m) {
        const Mesh& mesh = p.meshes[m];
        if (mesh.skinned != 0 && p.skinInfluences.empty()) {
            problem("mesh {} ('{}') is skinned, but the package has no skin influences", m, mesh.name);
        }
        const auto lightOnly = [&](const Primitive& primitive) {
            return primitive.material < p.materials.size() &&
                   (p.materials[primitive.material].flags & VCPT_MATERIAL_LIGHT_ONLY) != 0;
        };
        if (std::ranges::any_of(mesh.primitives, lightOnly) && !std::ranges::all_of(mesh.primitives, lightOnly)) {
            problem(
                "mesh {} ('{}') mixes light-only materials with others; a light-only emitter needs a mesh of its own",
                m, mesh.name);
        }
        for (size_t i = 0; i < mesh.primitives.size(); ++i) {
            const Primitive& primitive = mesh.primitives[i];
            if (primitive.material >= p.materials.size()) {
                problem("mesh {} primitive {}: material {} doesn't exist", m, i, primitive.material);
            }
            if (uint64_t{primitive.firstVertex} + primitive.vertexCount > p.positions.size()) {
                problem("mesh {} primitive {}: vertices {}+{} run past the {} in the package", m, i,
                        primitive.firstVertex, primitive.vertexCount, p.positions.size());
                continue;
            }
            if (uint64_t{primitive.firstIndex} + primitive.indexCount > p.indices.size() ||
                primitive.indexCount % 3 != 0) {
                problem("mesh {} primitive {}: indices {}+{} aren't whole triangles within the {} in the package", m, i,
                        primitive.firstIndex, primitive.indexCount, p.indices.size());
                continue;
            }
            const auto first = p.indices.begin() + primitive.firstIndex;
            const auto last = first + primitive.indexCount;
            if (std::any_of(first, last, [&](uint32_t index) { return index >= primitive.vertexCount; })) {
                problem("mesh {} primitive {}: an index reaches past its {} vertices", m, i, primitive.vertexCount);
            }
            const bool textured =
                primitive.material < p.materials.size() && p.materials[primitive.material].emissionTexture != kNone;
            if (textured != (primitive.firstEmissionAverage != kNone)) {
                problem("mesh {} primitive {}: {}", m, i,
                        textured ? "emission averages are missing, but its material has an emission texture"
                                 : "emission averages are given, but its material has no emission texture");
            } else if (textured && uint64_t{primitive.firstEmissionAverage} + (primitive.indexCount / 3) >
                                       p.emissionAverages.size()) {
                problem("mesh {} primitive {}: emission averages {}+{} run past the {} in the package", m, i,
                        primitive.firstEmissionAverage, primitive.indexCount / 3, p.emissionAverages.size());
            }
        }
    }

    const auto badAverage = [](const float3& average) {
        return !(std::isfinite(average.x) && std::isfinite(average.y) && std::isfinite(average.z) &&
                 average.x >= 0.0F && average.y >= 0.0F && average.z >= 0.0F);
    };
    if (const auto bad = std::ranges::find_if(p.emissionAverages, badAverage); bad != p.emissionAverages.end()) {
        problem("emission average {} is negative or not finite", std::distance(p.emissionAverages.begin(), bad));
    }

    for (size_t i = 0; i < p.materials.size(); ++i) {
        const Material& material = p.materials[i];
        const std::array factors{material.baseColorFactor.x,  material.baseColorFactor.y,  material.baseColorFactor.z,
                                 material.baseColorFactor.w,  material.metallicFactor,     material.roughnessFactor,
                                 material.emissiveFactor.x,   material.emissiveFactor.y,   material.emissiveFactor.z,
                                 material.emissiveStrength,   material.specularWeight,     material.f82Tint.x,
                                 material.f82Tint.y,          material.f82Tint.z,          material.normalScale,
                                 material.alphaCutoff,        material.mirrorMaxRoughness, material.dispersion,
                                 material.absorption.x,       material.absorption.y,       material.absorption.z,
                                 material.anisotropyStrength, material.anisotropyRotation, material.coatWeight,
                                 material.coatRoughness,      material.coatNormalScale};
        if (!std::ranges::all_of(factors, [](float value) { return std::isfinite(value); }) ||
            !(material.ior > 0.0F && std::isfinite(material.ior)) || material.dispersion < 0.0F ||
            material.absorption.x < 0.0F || material.absorption.y < 0.0F || material.absorption.z < 0.0F) {
            problem("material {} ('{}'): a factor isn't finite, its IOR isn't positive, or its dispersion or "
                    "absorption is negative",
                    i, material.name);
        }
        if (material.alphaMode > AlphaMode::Stochastic) {
            problem("material {} ('{}'): unknown alpha mode {}", i, material.name,
                    static_cast<uint32_t>(material.alphaMode));
        }
        if (material.emissionOuterAngle != 0.0F &&
            !(material.emissionInnerAngle >= 0.0F && material.emissionInnerAngle < material.emissionOuterAngle &&
              material.emissionOuterAngle <= 90.0F)) {
            problem("material {} ('{}'): emission profile angles {} and {} aren't 0 <= inner < outer <= 90", i,
                    material.name, material.emissionInnerAngle, material.emissionOuterAngle);
        }
        for (const auto slot : kMaterialTextures) {
            const uint32_t texture = material.*slot;
            if (!isReference(texture, p.textures.size())) {
                problem("material {} ('{}'): texture {} doesn't exist", i, material.name, texture);
            }
        }
    }

    for (size_t i = 0; i < p.textures.size(); ++i) {
        const Texture& texture = p.textures[i];
        if (texture.usage > TextureUsage::Coat) {
            problem("texture {} ('{}'): unknown usage {}", i, texture.name, static_cast<uint32_t>(texture.usage));
        }
        if (texture.ktx2.size() < kKtx2Identifier.size() ||
            !std::equal(kKtx2Identifier.begin(), kKtx2Identifier.end(), texture.ktx2.begin(),
                        [](unsigned char expected, std::byte actual) { return std::byte{expected} == actual; })) {
            problem("texture {} ('{}') isn't a KTX2 file", i, texture.name);
        }
    }

    for (size_t i = 0; i < p.nodes.size(); ++i) {
        const Node& node = p.nodes[i];
        if (!isReference(node.parent, p.nodes.size()) || !isReference(node.mesh, p.meshes.size()) ||
            !isReference(node.skin, p.skins.size()) || !isReference(node.camera, p.cameras.size())) {
            problem("node {} ('{}'): a parent, mesh, skin or camera reference is out of range", i, node.name);
            continue;
        }
        // Walking up the parents must reach a root within as many steps as there are nodes.
        uint32_t ancestor = node.parent;
        size_t steps = 0;
        while (ancestor != kNone && ancestor < p.nodes.size() && steps <= p.nodes.size()) {
            ancestor = p.nodes[ancestor].parent;
            ++steps;
        }
        if (steps > p.nodes.size()) {
            problem("node {} ('{}') is its own ancestor", i, node.name);
        }
    }

    for (size_t i = 0; i < p.skins.size(); ++i) {
        const Skin& skin = p.skins[i];
        if (skin.inverseBindMatrices.size() != skin.joints.size()) {
            problem("skin {} ('{}'): {} inverse bind matrices for {} joints", i, skin.name,
                    skin.inverseBindMatrices.size(), skin.joints.size());
        }
        if (std::ranges::any_of(skin.joints, [&](uint32_t joint) { return joint >= p.nodes.size(); })) {
            problem("skin {} ('{}'): a joint node doesn't exist", i, skin.name);
        }
    }

    for (size_t a = 0; a < p.animations.size(); ++a) {
        const Animation& animation = p.animations[a];
        for (size_t c = 0; c < animation.channels.size(); ++c) {
            const AnimationChannel& channel = animation.channels[c];
            if (channel.node >= p.nodes.size() || channel.path > AnimationPath::Scale ||
                channel.interpolation > Interpolation::CubicSpline) {
                problem("animation {} channel {}: bad node, path or interpolation", a, c);
                continue;
            }
            const size_t components = channel.path == AnimationPath::Rotation ? 4 : 3;
            const size_t perKey = channel.interpolation == Interpolation::CubicSpline ? 3 * components : components;
            const auto notFinite = [](float value) {
                return !std::isfinite(value);
            };
            if (std::ranges::any_of(channel.times, notFinite) || std::ranges::any_of(channel.values, notFinite)) {
                problem("animation {} channel {}: a key time or value isn't finite", a, c);
                continue;
            }
            if (channel.times.empty() || channel.values.size() != channel.times.size() * perKey) {
                problem("animation {} channel {}: {} values for {} keys of {} floats each", a, c, channel.values.size(),
                        channel.times.size(), perKey);
            }
            if (std::ranges::adjacent_find(channel.times, std::ranges::greater_equal{}) != channel.times.end()) {
                problem("animation {} channel {}: key times aren't strictly increasing", a, c);
            }
        }
    }

    for (const uint32_t root : p.rootNodes) {
        if (root >= p.nodes.size() || p.nodes[root].parent != kNone) {
            problem("root node {} doesn't exist or has a parent", root);
        }
    }
    return problems;
}

bool lightOnlyMesh(const Package& package, const Mesh& mesh) {
    return !mesh.primitives.empty() && std::ranges::all_of(mesh.primitives, [&](const Primitive& primitive) {
        return primitive.material < package.materials.size() &&
               (package.materials[primitive.material].flags & VCPT_MATERIAL_LIGHT_ONLY) != 0;
    });
}

Result<> writePackageFile(const std::filesystem::path& path, const Package& package) {
    const std::vector<std::byte> bytes = serialize(package);
    std::filesystem::path temporary = path;
    temporary += ".tmp";
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!file) {
            return makeError("couldn't write '{}'", temporary.string());
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
        return makeError("couldn't replace '{}': {}", path.string(), error.message());
    }
    return {};
}

Result<Package> readPackageFile(const std::filesystem::path& path) {
    const std::optional<FileBytes> bytes = readFileBytes(path);
    if (!bytes) {
        return makeError("couldn't open or read the scene package '{}'", path.string());
    }
    auto package = deserialize(bytes->bytes());
    if (!package) {
        return makeError("{}: {}", path.string(), package.error().message);
    }
    return package;
}

} // namespace vcpt::scene
