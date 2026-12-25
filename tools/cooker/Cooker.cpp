#include "cooker/Cooker.h"

#include "cooker/EmissionAverage.h"
#include "cooker/MeshCooking.h"
#include "cooker/TextureCooking.h"
#include "core/Strings.h"
#include "scene/Animation.h"

#include <fastgltf/core.hpp>
#include <fastgltf/tools.hpp>
#include <fastgltf/types.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <execution>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <simdjson.h>
#include <span>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>

namespace vcpt::tools {

namespace {

using scene::kNone;

// The extensions the cooker reads. fastgltf ignores any other used extension (the cooker warns about each) and
// refuses a file that requires one.
constexpr fastgltf::Extensions kSupportedExtensions =
    fastgltf::Extensions::KHR_materials_emissive_strength | fastgltf::Extensions::KHR_materials_specular |
    fastgltf::Extensions::KHR_materials_ior | fastgltf::Extensions::KHR_texture_transform |
    fastgltf::Extensions::KHR_mesh_quantization | fastgltf::Extensions::KHR_materials_transmission |
    fastgltf::Extensions::KHR_materials_volume | fastgltf::Extensions::KHR_materials_dispersion |
    fastgltf::Extensions::KHR_materials_sheen | fastgltf::Extensions::KHR_materials_anisotropy |
    fastgltf::Extensions::KHR_materials_clearcoat;
constexpr std::array<std::string_view, 11> kSupportedExtensionNames = {"KHR_materials_emissive_strength",
                                                                       "KHR_materials_specular",
                                                                       "KHR_materials_ior",
                                                                       "KHR_texture_transform",
                                                                       "KHR_mesh_quantization",
                                                                       "KHR_materials_transmission",
                                                                       "KHR_materials_volume",
                                                                       "KHR_materials_dispersion",
                                                                       "KHR_materials_sheen",
                                                                       "KHR_materials_anisotropy",
                                                                       "KHR_materials_clearcoat"};

// glTF extras the Blender export add-on writes (plan: Scene, assets, and acceleration structures > Asset pipeline),
// collected by fastgltf's extras callback while it parses.
struct Extras {
    std::map<size_t, float3> f82Tint;                          // material index -> tint
    std::map<size_t, bool> emissionHdr;                        // material index -> needs BC6H
    std::map<size_t, std::pair<float, float>> emissionProfile; // material index -> inner and outer angles, degrees
    std::map<size_t, uint32_t> materialFlags;                  // material index -> VCPT_MATERIAL_* (decision 0100)
    std::map<size_t, float> mirrorMaxRoughness;                // material index -> its own mirror cutoff (0157)
    std::map<size_t, std::string> lightGroup;                  // node index -> group name
    std::vector<std::string> warnings;
};

std::string_view categoryName(fastgltf::Category category) {
    return category == fastgltf::Category::Materials ? "material" : "node";
}

void readExtras(simdjson::dom::object* object, std::size_t index, fastgltf::Category category, void* user) {
    auto& extras = *static_cast<Extras*>(user);
    const auto warn = [&](std::string_view key, std::string_view expected) {
        extras.warnings.push_back(
            std::format("{} {}: extras.{} isn't {}; ignored", categoryName(category), index, key, expected));
    };
    if (category == fastgltf::Category::Materials) {
        simdjson::dom::element tint;
        if (object->at_key("f82Tint").get(tint) == simdjson::SUCCESS) {
            simdjson::dom::array components;
            std::array<double, 3> values{};
            size_t count = 0;
            bool numeric = tint.get(components) == simdjson::SUCCESS;
            if (numeric) {
                for (const simdjson::dom::element component : components) {
                    if (count >= values.size() || component.get(values[count]) != simdjson::SUCCESS) {
                        numeric = false;
                        break;
                    }
                    ++count;
                }
            }
            if (numeric && count == 3) {
                extras.f82Tint[index] =
                    float3{static_cast<float>(values[0]), static_cast<float>(values[1]), static_cast<float>(values[2])};
            } else {
                warn("f82Tint", "an array of three numbers");
            }
        }
        // An emission profile (plan: Emission profiles): both angles, in degrees, with 0 <= inner < outer <= 90.
        simdjson::dom::element inner;
        simdjson::dom::element outer;
        const bool hasInner = object->at_key("emissionInnerAngle").get(inner) == simdjson::SUCCESS;
        const bool hasOuter = object->at_key("emissionOuterAngle").get(outer) == simdjson::SUCCESS;
        if (hasInner || hasOuter) {
            double innerDegrees = 0.0;
            double outerDegrees = 0.0;
            if (hasInner && hasOuter && inner.get(innerDegrees) == simdjson::SUCCESS &&
                outer.get(outerDegrees) == simdjson::SUCCESS && innerDegrees >= 0.0 && innerDegrees < outerDegrees &&
                outerDegrees <= 90.0) {
                extras.emissionProfile[index] = {static_cast<float>(innerDegrees), static_cast<float>(outerDegrees)};
            } else {
                warn("emissionInnerAngle and emissionOuterAngle",
                     "both given, in degrees, with 0 <= inner < outer <= 90");
            }
        }
        // Blender writes boolean custom properties as true/false, older versions as 0/1.
        const auto readFlag = [&](std::string_view key) -> std::optional<bool> {
            simdjson::dom::element element;
            if (object->at_key(key).get(element) != simdjson::SUCCESS) {
                return std::nullopt;
            }
            bool flag = false;
            double number = 0.0;
            if (element.get(flag) == simdjson::SUCCESS) {
                return flag;
            }
            if (element.get(number) == simdjson::SUCCESS) {
                return number != 0.0;
            }
            warn(key, "a boolean");
            return std::nullopt;
        };
        if (const std::optional<bool> hdr = readFlag("emissionHdr")) {
            extras.emissionHdr[index] = *hdr;
        }
        // Light-only and display-only emitters (decision 0100).
        uint32_t flags = 0;
        if (readFlag("lightOnly").value_or(false)) {
            flags |= VCPT_MATERIAL_LIGHT_ONLY;
        }
        if (readFlag("displayOnly").value_or(false)) {
            flags |= VCPT_MATERIAL_DISPLAY_ONLY;
        }
        // Receive-only surfaces (decision 0127).
        if (readFlag("receiveOnly").value_or(false)) {
            flags |= VCPT_MATERIAL_RECEIVE_ONLY;
        }
        if (flags != 0) {
            extras.materialFlags[index] = flags;
        }
        // The material's own mirror cutoff for the real-time frame's replacement (decision 0157), a roughness.
        simdjson::dom::element mirror;
        if (object->at_key("mirrorMaxRoughness").get(mirror) == simdjson::SUCCESS) {
            double roughness = 0.0;
            if (mirror.get(roughness) == simdjson::SUCCESS && roughness >= 0.0 && roughness <= 1.0) {
                extras.mirrorMaxRoughness[index] = static_cast<float>(roughness);
            } else {
                warn("mirrorMaxRoughness", "a roughness from 0 to 1");
            }
        }
    } else if (category == fastgltf::Category::Nodes) {
        simdjson::dom::element group;
        if (object->at_key("lightGroup").get(group) == simdjson::SUCCESS) {
            std::string_view name;
            if (group.get(name) == simdjson::SUCCESS) {
                extras.lightGroup[index] = std::string(name);
            } else {
                warn("lightGroup", "a string");
            }
        }
    }
}

std::string toString(std::string_view text) {
    return std::string(text);
}

float3 toFloat3(const fastgltf::math::fvec3& v) {
    return {v[0], v[1], v[2]};
}

// KHR_materials_volume's attenuation as an absorption coefficient: light that travels the attenuation distance inside
// keeps the attenuation color, so sigma = -ln(color) / distance per channel (the extension's Beer-Lambert law). An
// infinite distance (the default) or a white color absorbs nothing; a channel of 0 is held at a transmittance of 1e-6
// over the distance, so sigma stays finite.
// Source: Khronos, KHR_materials_volume, "Attenuation".
float3 volumeAbsorption(const fastgltf::MaterialVolume& volume) {
    const float distance = volume.attenuationDistance;
    if (!(distance > 0.0F) || !std::isfinite(distance)) {
        return {};
    }
    const auto sigma = [&](float color) {
        return -std::log(std::clamp(color, 1e-6F, 1.0F)) / distance;
    };
    return {sigma(volume.attenuationColor[0]), sigma(volume.attenuationColor[1]), sigma(volume.attenuationColor[2])};
}

// Reads every element of an accessor (sparse, normalized and quantized ones included) converted to Element.
template <typename Element>
Result<std::vector<Element>> readAccessor(const fastgltf::Asset& asset, size_t index, fastgltf::AccessorType type,
                                          std::string_view what) {
    if (index >= asset.accessors.size()) {
        return makeError("{}: accessor {} doesn't exist", what, index);
    }
    const fastgltf::Accessor& accessor = asset.accessors[index];
    if (accessor.type != type) {
        return makeError("{}: accessor {} has type {}, expected {}", what, index,
                         fastgltf::getAccessorTypeName(accessor.type), fastgltf::getAccessorTypeName(type));
    }
    std::vector<Element> values(accessor.count);
    fastgltf::iterateAccessorWithIndex<Element>(asset, accessor,
                                                [&](Element value, size_t element) { values[element] = value; });
    return values;
}

// The triangle list of a primitive's index stream, from a list, a strip or a fan.
// Source: glTF 2.0 specification, section 3.7.2.1 ("Topology types").
std::vector<uint32_t> toTriangleList(fastgltf::PrimitiveType type, const std::vector<uint32_t>& indices) {
    if (type == fastgltf::PrimitiveType::Triangles) {
        return indices;
    }
    std::vector<uint32_t> list;
    for (size_t i = 0; i + 2 < indices.size(); ++i) {
        if (type == fastgltf::PrimitiveType::TriangleStrip) {
            // Every other triangle swaps its first two vertices, keeping a consistent winding.
            const size_t odd = i % 2;
            list.insert(list.end(), {indices[i], indices[i + 1 + odd], indices[i + 2 - odd]});
        } else {
            list.insert(list.end(), {indices[i + 1], indices[i + 2], indices[0]});
        }
    }
    return list;
}

class Importer {
public:
    Importer(const fastgltf::Asset& asset, Extras& extras, const CookOptions& options, CookedScene& out)
        : m_asset(asset)
        , m_extras(extras)
        , m_cache(options.textureCache)
        , m_bc7Quality(options.bc7Quality)
        , m_dropMeshes(options.dropMeshes)
        , m_out(out)
        , m_package(out.package) {}

    Result<> run() {
        warnAboutExtensions();
        if (auto materials = importMaterials(); !materials) {
            return materials;
        }
        if (auto meshes = importMeshes(); !meshes) {
            return meshes;
        }
        importCameras();
        if (auto nodes = importNodes(); !nodes) {
            return nodes;
        }
        if (auto skins = importSkins(); !skins) {
            return skins;
        }
        if (auto animations = importAnimations(); !animations) {
            return animations;
        }
        if (auto averages = averageEmission(); !averages) {
            return averages;
        }
        if (auto mirrors = markPartlyMirrors(); !mirrors) {
            return mirrors;
        }
        return cookTextures();
    }

private:
    template <typename... Args>
    void warn(std::format_string<Args...> format, Args&&... args) {
        m_out.warnings.push_back(std::format(format, std::forward<Args>(args)...));
    }

    void warnAboutExtensions() {
        for (const auto& extension : m_asset.extensionsUsed) {
            const std::string_view name = extension;
            if (std::ranges::find(kSupportedExtensionNames, name) == kSupportedExtensionNames.end()) {
                warn("extension {} is ignored", name);
            }
        }
    }

    Result<> importMaterials() {
        for (size_t i = 0; i < m_asset.materials.size(); ++i) {
            const fastgltf::Material& source = m_asset.materials[i];
            const auto& pbr = source.pbrData;
            scene::Material material{
                .name = toString(source.name),
                .baseColorFactor = {pbr.baseColorFactor[0], pbr.baseColorFactor[1], pbr.baseColorFactor[2],
                                    pbr.baseColorFactor[3]},
                .metallicFactor = pbr.metallicFactor,
                .roughnessFactor = pbr.roughnessFactor,
                .emissiveFactor = toFloat3(source.emissiveFactor),
                .emissiveStrength = source.emissiveStrength,
                .ior = source.ior,
                .specularWeight = source.specular ? source.specular->specularFactor : 1.0F,
                .normalScale = source.normalTexture ? source.normalTexture->scale : 1.0F,
                .alphaCutoff = source.alphaCutoff,
                .doubleSided = source.doubleSided ? 1U : 0U,
            };
            switch (source.alphaMode) {
            case fastgltf::AlphaMode::Opaque:
                material.alphaMode = scene::AlphaMode::Opaque;
                break;
            case fastgltf::AlphaMode::Mask:
                material.alphaMode = scene::AlphaMode::Mask;
                break;
            case fastgltf::AlphaMode::Blend:
                // Partial alpha is a hit probability in this renderer (plan: Materials > Transparency).
                material.alphaMode = scene::AlphaMode::Stochastic;
                break;
            }
            if (const auto tint = m_extras.f82Tint.find(i); tint != m_extras.f82Tint.end()) {
                material.f82Tint = tint->second;
            }
            // Sheen (M10 step 5, decision 0192): its factors; its textures aren't read yet.
            if (source.sheen) {
                material.sheenColor = toFloat3(source.sheen->sheenColorFactor);
                material.sheenRoughness =
                    std::clamp(static_cast<float>(source.sheen->sheenRoughnessFactor), 0.0F, 1.0F);
                if (source.sheen->sheenColorTexture.has_value() || source.sheen->sheenRoughnessTexture.has_value()) {
                    warn("material {} ('{}'): its sheen textures are ignored; the factors are used", i, material.name);
                }
            }
            // Anisotropy (M10 step 6).
            if (source.anisotropy) {
                material.anisotropyStrength =
                    std::clamp(static_cast<float>(source.anisotropy->anisotropyStrength), 0.0F, 1.0F);
                material.anisotropyRotation = static_cast<float>(source.anisotropy->anisotropyRotation);
            }
            // The clear coat (M10 step 6).
            if (source.clearcoat) {
                material.coatWeight = std::clamp(static_cast<float>(source.clearcoat->clearcoatFactor), 0.0F, 1.0F);
                material.coatRoughness =
                    std::clamp(static_cast<float>(source.clearcoat->clearcoatRoughnessFactor), 0.0F, 1.0F);
                if (const auto& coatNormal = source.clearcoat->clearcoatNormalTexture) {
                    material.coatNormalScale = coatNormal->scale;
                }
                if (material.coatWeight > 0.0F && material.emissiveFactor != float3{0.0F, 0.0F, 0.0F}) {
                    warn("material {} ('{}'): its clear coat doesn't dim its emission", i, material.name);
                }
            }
            if (const auto hdr = m_extras.emissionHdr.find(i); hdr != m_extras.emissionHdr.end()) {
                material.emissionHdr = hdr->second ? 1U : 0U;
            }
            if (const auto flags = m_extras.materialFlags.find(i); flags != m_extras.materialFlags.end()) {
                material.flags = flags->second;
                if (material.flags == (VCPT_MATERIAL_LIGHT_ONLY | VCPT_MATERIAL_DISPLAY_ONLY)) {
                    return makeError("material {} ('{}') is both light-only and display-only", i, material.name);
                }
            }
            if (const auto mirror = m_extras.mirrorMaxRoughness.find(i); mirror != m_extras.mirrorMaxRoughness.end()) {
                material.mirrorMaxRoughness = mirror->second;
            }
            if (const auto profile = m_extras.emissionProfile.find(i); profile != m_extras.emissionProfile.end()) {
                material.emissionInnerAngle = profile->second.first;
                material.emissionOuterAngle = profile->second.second;
            }
            if (source.unlit) {
                warn("material {} ('{}') is unlit; it's shaded as a regular material", i, material.name);
            }
            // Solid glass (M10 step 2): full transmission through a volume. Thin glass (M10 step 3): full transmission
            // without one and without a transmission texture (a texture makes a pane partly opaque, which isn't
            // modeled). Partial transmission stays opaque.
            if (source.transmission && source.transmission->transmissionFactor > 0.0F) {
                const bool solid = source.volume && source.volume->thicknessFactor > 0.0F;
                const bool textured = source.transmission->transmissionTexture.has_value();
                if (!solid && !textured && source.transmission->transmissionFactor >= 0.999F) {
                    material.flags |= VCPT_MATERIAL_THIN_GLASS;
                    // A pane passes straight through without a path vertex, so nothing would count its emission.
                    if (material.emissiveFactor != float3{0.0F, 0.0F, 0.0F}) {
                        warn("material {} ('{}'): thin glass emits nothing; its emission is dropped", i, material.name);
                        material.emissiveFactor = float3{0.0F, 0.0F, 0.0F};
                    }
                } else if (solid && source.transmission->transmissionFactor >= 0.999F) {
                    material.flags |= VCPT_MATERIAL_GLASS;
                    material.absorption = volumeAbsorption(*source.volume);
                    // The glass BSDF has no sheen layer, and the GPU material holds glass's absorption in its place.
                    if (material.sheenColor != float3{0.0F, 0.0F, 0.0F}) {
                        warn("material {} ('{}'): solid glass has no sheen layer; its sheen is dropped", i,
                             material.name);
                        material.sheenColor = float3{0.0F, 0.0F, 0.0F};
                        material.sheenRoughness = 0.0F;
                    }
                    if (source.volume->thicknessTexture.has_value()) {
                        warn("material {} ('{}'): its thickness texture is ignored (solid glass's thickness is the "
                             "path's length inside)",
                             i, material.name);
                    }
                    if (pbr.baseColorTexture.has_value()) {
                        warn("material {} ('{}'): solid glass tints by its base color factor alone; its base color "
                             "texture is ignored",
                             i, material.name);
                    }
                    if (std::isfinite(source.dispersion) && source.dispersion >= 0.0F) {
                        material.dispersion = source.dispersion;
                    } else {
                        warn("material {} ('{}'): its dispersion {} isn't 0 or more; none", i, material.name,
                             source.dispersion);
                    }
                    if (source.transmission->transmissionTexture.has_value()) {
                        warn("material {} ('{}'): its transmission texture is ignored (solid glass transmits "
                             "everywhere)",
                             i, material.name);
                    }
                } else {
                    warn("material {} ('{}') transmits {} {}: only full transmission through a volume (solid glass) "
                         "or full, untextured transmission without one (thin glass) is rendered; it's shaded opaque",
                         i, material.name, source.transmission->transmissionFactor,
                         solid ? "through a volume"
                               : (textured ? "without a volume, by a texture" : "without a volume"));
                }
            }
            if (material.anisotropyStrength > 0.0F &&
                (material.flags & (VCPT_MATERIAL_GLASS | VCPT_MATERIAL_THIN_GLASS)) != 0U) {
                warn("material {} ('{}'): glass has no anisotropy; its is dropped", i, material.name);
                material.anisotropyStrength = 0.0F;
            }
            if (material.coatWeight > 0.0F &&
                (material.flags & (VCPT_MATERIAL_GLASS | VCPT_MATERIAL_THIN_GLASS)) != 0U) {
                warn("material {} ('{}'): glass has no clear coat; its is dropped", i, material.name);
                material.coatWeight = 0.0F;
            }
            if (source.dispersion != 0.0F && (material.flags & VCPT_MATERIAL_GLASS) == 0U) {
                warn("material {} ('{}'): dispersion without solid glass is ignored", i, material.name);
            }
            const std::string what = std::format("material {} ('{}')", i, material.name);
            material.baseColorTexture =
                requestTexture(pbr.baseColorTexture.has_value() ? &*pbr.baseColorTexture : nullptr,
                               {.usage = scene::TextureUsage::BaseColor,
                                .alphaCoverageCutoff = material.alphaMode == scene::AlphaMode::Mask
                                                           ? std::optional<float>(material.alphaCutoff)
                                                           : std::nullopt},
                               what + " base color");
            material.metallicRoughnessTexture =
                requestTexture(pbr.metallicRoughnessTexture.has_value() ? &*pbr.metallicRoughnessTexture : nullptr,
                               {.usage = scene::TextureUsage::MetallicRoughness}, what + " metallic-roughness");
            material.normalTexture = requestTexture(source.normalTexture.has_value() ? &*source.normalTexture : nullptr,
                                                    {.usage = scene::TextureUsage::Normal}, what + " normal");
            // The same image again, as its mips' spread (the design notes, step 1).
            material.normalSpreadTexture =
                requestTexture(source.normalTexture.has_value() ? &*source.normalTexture : nullptr,
                               {.usage = scene::TextureUsage::NormalSpread}, what + " normal spread");
            material.emissionTexture = requestTexture(
                source.emissiveTexture.has_value() ? &*source.emissiveTexture : nullptr,
                {.usage = scene::TextureUsage::Emission, .hdr = material.emissionHdr != 0}, what + " emission");
            if (material.anisotropyStrength > 0.0F && source.anisotropy->anisotropyTexture.has_value()) {
                material.anisotropyTexture =
                    requestTexture(&*source.anisotropy->anisotropyTexture, {.usage = scene::TextureUsage::Anisotropy},
                                   what + " anisotropy");
            }
            if (material.coatWeight > 0.0F) {
                const fastgltf::MaterialClearcoat& coat = *source.clearcoat;
                const auto coatTexture = [&](const auto& info, scene::TextureUsage usage, const char* role) {
                    return requestTexture(info.has_value() ? &*info : nullptr, {.usage = usage}, what + role);
                };
                material.coatTexture = coatTexture(coat.clearcoatTexture, scene::TextureUsage::Coat, " clear coat");
                material.coatRoughnessTexture =
                    coatTexture(coat.clearcoatRoughnessTexture, scene::TextureUsage::Coat, " clear coat roughness");
                material.coatNormalTexture =
                    coatTexture(coat.clearcoatNormalTexture, scene::TextureUsage::Normal, " clear coat normal");
            }
            m_package.materials.push_back(std::move(material));
        }
        return {};
    }

    // The package texture for one material slot: an image in one role. Requests for the same image and settings share
    // a texture; the same image in another role is another texture. Cooking happens later, in cookTextures().
    uint32_t requestTexture(const fastgltf::TextureInfo* info, const TextureSettings& settings,
                            const std::string& what) {
        if (info == nullptr) {
            return kNone;
        }
        if (info->textureIndex >= m_asset.textures.size()) {
            warn("{}: texture {} doesn't exist; ignored", what, info->textureIndex);
            return kNone;
        }
        const fastgltf::Texture& texture = m_asset.textures[info->textureIndex];
        if (!texture.imageIndex || *texture.imageIndex >= m_asset.images.size()) {
            warn("{}: texture {} has no PNG or JPEG image; ignored", what, info->textureIndex);
            return kNone;
        }
        if (info->texCoordIndex != 0) {
            warn("{}: uses TEXCOORD_{}, but only TEXCOORD_0 is imported", what, info->texCoordIndex);
        }
        if (info->transform) {
            warn("{}: KHR_texture_transform is ignored", what);
        }
        if (texture.samplerIndex && *texture.samplerIndex < m_asset.samplers.size()) {
            const fastgltf::Sampler& sampler = m_asset.samplers[*texture.samplerIndex];
            if (sampler.wrapS != fastgltf::Wrap::Repeat || sampler.wrapT != fastgltf::Wrap::Repeat) {
                warn("{}: its sampler clamps or mirrors, but the engine always samples with repeat", what);
            }
        }
        const size_t image = *texture.imageIndex;
        TextureSettings cooked = settings;
        cooked.bc7Quality = m_bc7Quality;
        const auto key = std::make_pair(image, cooked.key());
        if (const auto found = m_textureIndex.find(key); found != m_textureIndex.end()) {
            return found->second;
        }
        const auto index = static_cast<uint32_t>(m_requests.size());
        m_requests.push_back(TextureRequest{.image = image, .settings = cooked});
        m_textureIndex.emplace(key, index);
        const std::string_view name = m_asset.images[image].name;
        m_package.textures.push_back(scene::Texture{
            .name = name.empty() ? std::format("image {}", image) : std::string(name),
            .usage = settings.usage,
        });
        return index;
    }

    Result<std::span<const std::byte>> imageBytes(size_t index) const {
        const auto bytesOf = [](const fastgltf::DataSource& source) -> std::optional<std::span<const std::byte>> {
            if (const auto* array = std::get_if<fastgltf::sources::Array>(&source)) {
                return std::span<const std::byte>(array->bytes.data(), array->bytes.size());
            }
            if (const auto* vector = std::get_if<fastgltf::sources::Vector>(&source)) {
                return std::span<const std::byte>(vector->bytes.data(), vector->bytes.size());
            }
            if (const auto* view = std::get_if<fastgltf::sources::ByteView>(&source)) {
                return std::span<const std::byte>(view->bytes.data(), view->bytes.size());
            }
            return std::nullopt;
        };
        const fastgltf::Image& image = m_asset.images[index];
        if (const auto bytes = bytesOf(image.data)) {
            return *bytes;
        }
        if (const auto* view = std::get_if<fastgltf::sources::BufferView>(&image.data)) {
            if (view->bufferViewIndex < m_asset.bufferViews.size()) {
                const fastgltf::BufferView& bufferView = m_asset.bufferViews[view->bufferViewIndex];
                if (bufferView.bufferIndex < m_asset.buffers.size()) {
                    if (const auto buffer = bytesOf(m_asset.buffers[bufferView.bufferIndex].data);
                        buffer && bufferView.byteOffset + bufferView.byteLength <= buffer->size()) {
                        return buffer->subspan(bufferView.byteOffset, bufferView.byteLength);
                    }
                }
            }
        }
        return makeError("image {}: its data wasn't loaded (a missing file or an unsupported source)", index);
    }

    struct TextureRequest {
        size_t image = 0;
        TextureSettings settings;
    };

    Result<std::vector<std::byte>> cookRequest(const TextureRequest& request, std::atomic<size_t>& cacheHits) const {
        auto bytes = imageBytes(request.image);
        if (!bytes) {
            return std::unexpected(bytes.error());
        }
        const uint64_t key = TextureCache::key(*bytes, request.settings);
        if (auto cached = m_cache.find(key)) {
            ++cacheHits;
            return std::move(*cached);
        }
        auto image = decodeImage(*bytes);
        if (!image) {
            return makeError("image {}: {}", request.image, image.error().message);
        }
        auto cooked = cookTexture(*image, request.settings);
        if (!cooked) {
            return makeError("image {}: {}", request.image, cooked.error().message);
        }
        m_cache.store(key, *cooked);
        return cooked;
    }

    // Every requested texture, in parallel: BC7 and BC6H encoding is the cooker's slowest work by far.
    Result<> cookTextures() {
        std::vector<Result<std::vector<std::byte>>> results(m_requests.size());
        std::vector<size_t> order(m_requests.size());
        std::ranges::iota(order, size_t{0});
        std::atomic<size_t> cacheHits{0};
        std::for_each(std::execution::par, order.begin(), order.end(),
                      [&](size_t i) { results[i] = cookRequest(m_requests[i], cacheHits); });
        for (size_t i = 0; i < results.size(); ++i) {
            if (!results[i]) {
                return makeError("texture {} ('{}'): {}", i, m_package.textures[i].name, results[i].error().message);
            }
            m_package.textures[i].ktx2 = std::move(*results[i]);
        }
        m_out.stats.texturesFromCache = cacheHits.load();
        m_out.stats.texturesCooked = m_requests.size() - m_out.stats.texturesFromCache;
        return {};
    }

    // Each textured emitter triangle's average emission over its UV footprint (plan: Emitter records, the power
    // estimate), from the decoded source image at mip 0, before compression. Every primitive whose material has an
    // emission texture gets them, whatever its emissive factor: the power multiplies them by it at load.
    Result<> averageEmission() {
        std::map<uint32_t, LinearImage> images; // by package texture
        for (const scene::Mesh& mesh : m_package.meshes) {
            for (const scene::Primitive& primitive : mesh.primitives) {
                const uint32_t texture = m_package.materials[primitive.material].emissionTexture;
                if (texture == kNone || images.contains(texture)) {
                    continue;
                }
                auto bytes = imageBytes(m_requests[texture].image);
                if (!bytes) {
                    return std::unexpected(bytes.error());
                }
                auto decoded = decodeImage(*bytes);
                if (!decoded) {
                    return makeError("image {}: {}", m_requests[texture].image, decoded.error().message);
                }
                images.emplace(texture, linearEmission(*decoded));
            }
        }
        for (scene::Mesh& mesh : m_package.meshes) {
            for (scene::Primitive& primitive : mesh.primitives) {
                const auto image = images.find(m_package.materials[primitive.material].emissionTexture);
                if (image == images.end()) {
                    continue;
                }
                primitive.firstEmissionAverage = static_cast<uint32_t>(m_package.emissionAverages.size());
                for (uint32_t t = 0; t < primitive.indexCount / 3; ++t) {
                    std::array<float2, 3> uvs{};
                    for (uint32_t k = 0; k < 3; ++k) {
                        const uint32_t index = m_package.indices[primitive.firstIndex + (t * 3) + k];
                        uvs[k] = m_package.attributes[primitive.firstVertex + index].uv;
                    }
                    m_package.emissionAverages.push_back(averageOverUvTriangle(image->second, uvs));
                }
            }
        }
        return {};
    }

    // Each material with a metallic-roughness texture and no cutoff of its own: the share of its texels at mip 0 that
    // are near-mirror metal (metallic from VCPT_MIRROR_MIN_METALLIC, GGX α below VCPT_NEAR_MIRROR_ALPHA, the factors
    // applied). Above 0 and below VCPT_MIRROR_MATERIAL_SHARE it is marked VCPT_MATERIAL_PARTLY_MIRROR (decision 0235):
    // the real-time frame then replaces it past delta mirrors only, not texel by texel past near-mirrors.
    Result<> markPartlyMirrors() {
        std::map<uint32_t, std::optional<DecodedImage>> images; // by package texture
        for (scene::Material& material : m_package.materials) {
            const uint32_t texture = material.metallicRoughnessTexture;
            if (texture == kNone || material.mirrorMaxRoughness > 0.0F ||
                (material.flags & (VCPT_MATERIAL_GLASS | VCPT_MATERIAL_THIN_GLASS)) != 0U ||
                material.metallicFactor < static_cast<float>(VCPT_MIRROR_MIN_METALLIC)) {
                continue;
            }
            auto image = images.find(texture);
            if (image == images.end()) {
                auto bytes = imageBytes(m_requests[texture].image);
                if (!bytes) {
                    return std::unexpected(bytes.error());
                }
                auto decoded = decodeImage(*bytes);
                if (!decoded) {
                    return makeError("image {}: {}", m_requests[texture].image, decoded.error().message);
                }
                image = images.emplace(texture, std::move(*decoded)).first;
            }
            const DecodedImage& decoded = *image->second;
            const size_t texels = static_cast<size_t>(decoded.width) * decoded.height;
            size_t mirrors = 0;
            for (size_t t = 0; t < texels; ++t) {
                // glTF's metallic-roughness texture: roughness in green, metallic in blue, linear.
                const float green = decoded.isHdr() ? decoded.rgba32f[(t * 4) + 1]
                                                    : static_cast<float>(decoded.rgba8[(t * 4) + 1]) / 255.0F;
                const float blue = decoded.isHdr() ? decoded.rgba32f[(t * 4) + 2]
                                                   : static_cast<float>(decoded.rgba8[(t * 4) + 2]) / 255.0F;
                const float roughness = std::clamp(material.roughnessFactor * green, 0.0F, 1.0F);
                const float metallic = material.metallicFactor * blue;
                if (metallic >= static_cast<float>(VCPT_MIRROR_MIN_METALLIC) &&
                    roughness * roughness < static_cast<float>(VCPT_NEAR_MIRROR_ALPHA)) {
                    ++mirrors;
                }
            }
            const double share = texels == 0 ? 0.0 : static_cast<double>(mirrors) / static_cast<double>(texels);
            if (share > 0.0 && share < VCPT_MIRROR_MATERIAL_SHARE) {
                material.flags |= VCPT_MATERIAL_PARTLY_MIRROR;
            }
        }
        return {};
    }

    // glTF's default material, for primitives that name none (glTF 2.0, section 3.9.6): added once, when needed.
    uint32_t defaultMaterial() {
        if (m_defaultMaterial == kNone) {
            m_defaultMaterial = static_cast<uint32_t>(m_package.materials.size());
            m_package.materials.push_back(scene::Material{.name = "glTF default"});
        }
        return m_defaultMaterial;
    }

    Result<> importMeshes() {
        for (size_t m = 0; m < m_asset.meshes.size(); ++m) {
            const fastgltf::Mesh& source = m_asset.meshes[m];
            scene::Mesh mesh{.name = toString(source.name)};
            for (size_t p = 0; p < source.primitives.size(); ++p) {
                const std::string what = std::format("mesh {} ('{}') primitive {}", m, mesh.name, p);
                auto primitive = importPrimitive(source.primitives[p], what, mesh);
                if (!primitive) {
                    return std::unexpected(primitive.error());
                }
            }
            m_package.meshes.push_back(std::move(mesh));
        }
        // Skinned and rigid meshes share the vertex streams, so once any mesh is skinned, every vertex needs an
        // influence entry; otherwise the package carries none.
        if (std::ranges::any_of(m_package.meshes, [](const scene::Mesh& mesh) { return mesh.skinned != 0; })) {
            m_package.skinInfluences = std::move(m_influences);
        }
        return {};
    }

    Result<> importPrimitive(const fastgltf::Primitive& source, const std::string& what, scene::Mesh& mesh) {
        using fastgltf::AccessorType;
        if (source.type == fastgltf::PrimitiveType::Points || source.type == fastgltf::PrimitiveType::Lines ||
            source.type == fastgltf::PrimitiveType::LineLoop || source.type == fastgltf::PrimitiveType::LineStrip) {
            warn("{}: points and lines aren't ray traced; skipped", what);
            ++m_out.stats.skippedPrimitives;
            return {};
        }
        const auto* position = source.findAttribute("POSITION");
        if (position == source.attributes.end()) {
            warn("{}: no POSITION attribute; skipped", what);
            ++m_out.stats.skippedPrimitives;
            return {};
        }
        if (!source.targets.empty()) {
            warn("{}: morph targets are ignored", what);
        }

        SourcePrimitive primitive;
        auto positions = readAccessor<fastgltf::math::fvec3>(m_asset, position->accessorIndex, AccessorType::Vec3,
                                                             what + " POSITION");
        if (!positions) {
            return std::unexpected(positions.error());
        }
        primitive.positions.reserve(positions->size());
        for (const auto& p : *positions) {
            primitive.positions.push_back(toFloat3(p));
        }
        if (const auto* normal = source.findAttribute("NORMAL"); normal != source.attributes.end()) {
            auto normals = readAccessor<fastgltf::math::fvec3>(m_asset, normal->accessorIndex, AccessorType::Vec3,
                                                               what + " NORMAL");
            if (!normals) {
                return std::unexpected(normals.error());
            }
            for (const auto& n : *normals) {
                primitive.normals.push_back(toFloat3(n));
            }
        }
        if (const auto* uv = source.findAttribute("TEXCOORD_0"); uv != source.attributes.end()) {
            auto uvs = readAccessor<fastgltf::math::fvec2>(m_asset, uv->accessorIndex, AccessorType::Vec2,
                                                           what + " TEXCOORD_0");
            if (!uvs) {
                return std::unexpected(uvs.error());
            }
            for (const auto& t : *uvs) {
                primitive.uvs.push_back(float2{t[0], t[1]});
            }
        }
        if (auto influences = importInfluences(source, what, primitive); !influences) {
            return influences;
        }

        std::vector<uint32_t> indices;
        if (source.indicesAccessor) {
            auto read =
                readAccessor<uint32_t>(m_asset, *source.indicesAccessor, AccessorType::Scalar, what + " indices");
            if (!read) {
                return std::unexpected(read.error());
            }
            indices = std::move(*read);
        } else {
            indices.resize(primitive.positions.size());
            for (size_t i = 0; i < indices.size(); ++i) {
                indices[i] = static_cast<uint32_t>(i);
            }
        }
        primitive.indices = toTriangleList(source.type, indices);
        m_out.stats.sourceTriangles += primitive.indices.size() / 3;

        auto cooked = cookPrimitive(primitive);
        if (!cooked) {
            return makeError("{}: {}", what, cooked.error().message);
        }
        m_out.stats.droppedTriangles += cooked->droppedTriangles;
        m_out.stats.corners += (primitive.indices.size() / 3 - cooked->droppedTriangles) * 3;
        m_out.stats.vertices += cooked->positions.size();
        m_out.stats.replacedNormals += cooked->replacedNormals;
        m_out.stats.replacedTangents += cooked->replacedTangents;
        if (cooked->indices.empty()) {
            warn("{}: every triangle is degenerate; skipped", what);
            ++m_out.stats.skippedPrimitives;
            return {};
        }

        uint32_t material = kNone;
        if (source.materialIndex) {
            if (*source.materialIndex >= m_asset.materials.size()) {
                return makeError("{}: material {} doesn't exist", what, *source.materialIndex);
            }
            material = static_cast<uint32_t>(*source.materialIndex);
        } else {
            material = defaultMaterial();
        }
        if (!cooked->skinInfluences.empty()) {
            mesh.skinned = 1;
            m_influences.insert(m_influences.end(), cooked->skinInfluences.begin(), cooked->skinInfluences.end());
        } else {
            // Rigid vertices get the first joint at full weight, which nothing reads.
            m_influences.resize(m_influences.size() + cooked->positions.size(),
                                scene::SkinInfluences{.joints = {0, 0, 0, 0}, .weights = {65535, 0, 0, 0}});
        }
        mesh.primitives.push_back(scene::Primitive{
            .material = material,
            .firstVertex = static_cast<uint32_t>(m_package.positions.size()),
            .vertexCount = static_cast<uint32_t>(cooked->positions.size()),
            .firstIndex = static_cast<uint32_t>(m_package.indices.size()),
            .indexCount = static_cast<uint32_t>(cooked->indices.size()),
            .opaque = m_package.materials[material].alphaMode == scene::AlphaMode::Opaque ? 1U : 0U,
            .bounds = cooked->bounds,
        });
        m_package.positions.insert(m_package.positions.end(), cooked->positions.begin(), cooked->positions.end());
        m_package.attributes.insert(m_package.attributes.end(), cooked->attributes.begin(), cooked->attributes.end());
        m_package.curvatures.insert(m_package.curvatures.end(), cooked->curvatures.begin(), cooked->curvatures.end());
        m_package.indices.insert(m_package.indices.end(), cooked->indices.begin(), cooked->indices.end());
        return {};
    }

    // JOINTS_0/WEIGHTS_0, plus JOINTS_1/WEIGHTS_1 when present: the four largest weights are kept.
    Result<> importInfluences(const fastgltf::Primitive& source, const std::string& what, SourcePrimitive& primitive) {
        using fastgltf::AccessorType;
        std::vector<std::array<uint16_t, 8>> joints;
        std::vector<std::array<float, 8>> weights;
        size_t sets = 0;
        for (size_t set = 0; set < 2; ++set) {
            const auto* jointAttribute = source.findAttribute(std::format("JOINTS_{}", set));
            const auto* weightAttribute = source.findAttribute(std::format("WEIGHTS_{}", set));
            const bool hasJoints = jointAttribute != source.attributes.end();
            const bool hasWeights = weightAttribute != source.attributes.end();
            if (!hasJoints && !hasWeights) {
                break;
            }
            if (hasJoints != hasWeights) {
                return makeError("{}: JOINTS_{} and WEIGHTS_{} must come together", what, set, set);
            }
            auto setJoints = readAccessor<fastgltf::math::u16vec4>(m_asset, jointAttribute->accessorIndex,
                                                                   AccessorType::Vec4, what + " JOINTS");
            if (!setJoints) {
                return std::unexpected(setJoints.error());
            }
            auto setWeights = readAccessor<fastgltf::math::fvec4>(m_asset, weightAttribute->accessorIndex,
                                                                  AccessorType::Vec4, what + " WEIGHTS");
            if (!setWeights) {
                return std::unexpected(setWeights.error());
            }
            if (setJoints->size() != primitive.positions.size() || setWeights->size() != primitive.positions.size()) {
                return makeError("{}: skin attributes don't match the {} positions", what, primitive.positions.size());
            }
            joints.resize(primitive.positions.size());
            weights.resize(primitive.positions.size());
            for (size_t v = 0; v < primitive.positions.size(); ++v) {
                for (size_t i = 0; i < 4; ++i) {
                    joints[v][(set * 4) + i] = (*setJoints)[v][i];
                    weights[v][(set * 4) + i] = (*setWeights)[v][i];
                }
            }
            ++sets;
        }
        if (sets == 0) {
            return {};
        }
        if (source.findAttribute("JOINTS_2") != source.attributes.end()) {
            warn("{}: influences past JOINTS_1 are ignored", what);
        }
        if (sets > 1) {
            warn("{}: more than four joint influences; the four largest are kept", what);
        }
        primitive.joints.resize(joints.size());
        primitive.weights.resize(weights.size());
        for (size_t v = 0; v < joints.size(); ++v) {
            std::array<size_t, 8> order{0, 1, 2, 3, 4, 5, 6, 7};
            const size_t count = sets * 4;
            std::stable_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count),
                             [&](size_t a, size_t b) { return weights[v][a] > weights[v][b]; });
            for (size_t i = 0; i < 4; ++i) {
                primitive.joints[v][i] = joints[v][order[i]];
                primitive.weights[v][i] = weights[v][order[i]];
            }
        }
        return {};
    }

    void importCameras() {
        m_cameraIndex.assign(m_asset.cameras.size(), kNone);
        for (size_t i = 0; i < m_asset.cameras.size(); ++i) {
            const fastgltf::Camera& source = m_asset.cameras[i];
            const auto* perspective = std::get_if<fastgltf::Camera::Perspective>(&source.camera);
            if (perspective == nullptr) {
                warn("camera {} ('{}') is orthographic; skipped", i, std::string_view(source.name));
                continue;
            }
            m_cameraIndex[i] = static_cast<uint32_t>(m_package.cameras.size());
            m_package.cameras.push_back(scene::Camera{
                .name = toString(source.name),
                .verticalFov = perspective->yfov,
                .near = perspective->znear,
            });
        }
    }

    Result<> importNodes() {
        const size_t count = m_asset.nodes.size();
        m_package.nodes.resize(count);
        std::vector<std::string> dropped;
        for (size_t i = 0; i < count; ++i) {
            const fastgltf::Node& source = m_asset.nodes[i];
            scene::Node& node = m_package.nodes[i];
            node.name = toString(source.name);
            const auto* trs = std::get_if<fastgltf::TRS>(&source.transform);
            if (trs == nullptr) {
                return makeError("node {} ('{}'): its matrix wasn't decomposed into TRS", i, node.name);
            }
            node.translation = toFloat3(trs->translation);
            node.rotation = normalize(
                Quaternion{.x = trs->rotation[0], .y = trs->rotation[1], .z = trs->rotation[2], .w = trs->rotation[3]});
            node.scale = toFloat3(trs->scale);
            node.mesh = source.meshIndex ? static_cast<uint32_t>(*source.meshIndex) : kNone;
            node.skin = source.skinIndex ? static_cast<uint32_t>(*source.skinIndex) : kNone;
            node.camera = source.cameraIndex && *source.cameraIndex < m_cameraIndex.size()
                              ? m_cameraIndex[*source.cameraIndex]
                              : kNone;
            if (const auto group = m_extras.lightGroup.find(i); group != m_extras.lightGroup.end()) {
                node.lightGroup = group->second;
            }
            if (source.lightIndex) {
                warn("node {} ('{}') holds a punctual light; ignored (only emissive triangles emit)", i, node.name);
            }
            if (std::ranges::find(m_dropMeshes, node.name) != m_dropMeshes.end()) {
                node.mesh = kNone; // CookOptions::dropMeshes
                dropped.push_back(node.name);
            }
        }
        for (const std::string& name : m_dropMeshes) {
            if (std::ranges::find(dropped, name) == dropped.end()) {
                return makeError("no node is named '{}' to cook without its mesh", name);
            }
        }
        for (size_t i = 0; i < count; ++i) {
            for (const size_t child : m_asset.nodes[i].children) {
                if (child >= count) {
                    return makeError("node {} ('{}'): child {} doesn't exist", i, m_package.nodes[i].name, child);
                }
                if (m_package.nodes[child].parent != kNone) {
                    return makeError("node {} ('{}') has two parents, {} and {}; glTF needs a tree", child,
                                     m_package.nodes[child].name, m_package.nodes[child].parent, i);
                }
                m_package.nodes[child].parent = static_cast<uint32_t>(i);
            }
        }

        if (m_asset.scenes.empty()) {
            for (size_t i = 0; i < count; ++i) {
                if (m_package.nodes[i].parent == kNone) {
                    m_package.rootNodes.push_back(static_cast<uint32_t>(i));
                }
            }
            return {};
        }
        const size_t sceneIndex = m_asset.defaultScene.value_or(0);
        if (sceneIndex >= m_asset.scenes.size()) {
            return makeError("the default scene {} doesn't exist", sceneIndex);
        }
        if (m_asset.scenes.size() > 1) {
            warn("the file has {} scenes; only scene {} is cooked", m_asset.scenes.size(), sceneIndex);
        }
        for (const size_t root : m_asset.scenes[sceneIndex].nodeIndices) {
            m_package.rootNodes.push_back(static_cast<uint32_t>(root));
        }
        return {};
    }

    Result<> importSkins() {
        for (size_t i = 0; i < m_asset.skins.size(); ++i) {
            const fastgltf::Skin& source = m_asset.skins[i];
            scene::Skin skin{.name = toString(source.name)};
            for (const size_t joint : source.joints) {
                skin.joints.push_back(static_cast<uint32_t>(joint));
            }
            if (!source.inverseBindMatrices) {
                // glTF: without inverse bind matrices, each one is the identity.
                skin.inverseBindMatrices.assign(skin.joints.size(), identity<3, 4>());
            } else {
                auto matrices = readAccessor<fastgltf::math::fmat4x4>(
                    m_asset, *source.inverseBindMatrices, fastgltf::AccessorType::Mat4,
                    std::format("skin {} ('{}') inverse bind matrices", i, skin.name));
                if (!matrices) {
                    return std::unexpected(matrices.error());
                }
                bool affine = true;
                for (const fastgltf::math::fmat4x4& m : *matrices) {
                    // fastgltf stores columns: m[column][row]. The package stores rows.
                    float3x4 rows;
                    for (size_t row = 0; row < 3; ++row) {
                        for (size_t column = 0; column < 4; ++column) {
                            rows[row][column] = m[column][row];
                        }
                    }
                    constexpr float kTolerance = 1e-5F;
                    affine = affine && std::abs(m[0][3]) < kTolerance && std::abs(m[1][3]) < kTolerance &&
                             std::abs(m[2][3]) < kTolerance && std::abs(m[3][3] - 1.0F) < kTolerance;
                    skin.inverseBindMatrices.push_back(rows);
                }
                if (!affine) {
                    warn("skin {} ('{}'): an inverse bind matrix isn't affine; its last row is dropped", i, skin.name);
                }
            }
            m_package.skins.push_back(std::move(skin));
        }
        return {};
    }

    Result<> importAnimations() {
        using fastgltf::AccessorType;
        for (size_t a = 0; a < m_asset.animations.size(); ++a) {
            const fastgltf::Animation& source = m_asset.animations[a];
            scene::Animation animation{.name = toString(source.name)};
            for (size_t c = 0; c < source.channels.size(); ++c) {
                const fastgltf::AnimationChannel& channel = source.channels[c];
                const std::string what = std::format("animation {} ('{}') channel {}", a, animation.name, c);
                if (!channel.nodeIndex) {
                    continue; // glTF: a channel without a target node is ignored
                }
                if (channel.path == fastgltf::AnimationPath::Weights) {
                    warn("{}: morph target weights are ignored", what);
                    continue;
                }
                if (channel.samplerIndex >= source.samplers.size()) {
                    return makeError("{}: sampler {} doesn't exist", what, channel.samplerIndex);
                }
                const fastgltf::AnimationSampler& sampler = source.samplers[channel.samplerIndex];
                scene::AnimationChannel out{.node = static_cast<uint32_t>(*channel.nodeIndex)};
                switch (sampler.interpolation) {
                case fastgltf::AnimationInterpolation::Step:
                    out.interpolation = scene::Interpolation::Step;
                    break;
                case fastgltf::AnimationInterpolation::Linear:
                    out.interpolation = scene::Interpolation::Linear;
                    break;
                case fastgltf::AnimationInterpolation::CubicSpline:
                    out.interpolation = scene::Interpolation::CubicSpline;
                    break;
                }
                auto times = readAccessor<float>(m_asset, sampler.inputAccessor, AccessorType::Scalar, what + " input");
                if (!times) {
                    return std::unexpected(times.error());
                }
                out.times = std::move(*times);
                if (channel.path == fastgltf::AnimationPath::Rotation) {
                    out.path = scene::AnimationPath::Rotation;
                    auto values = readAccessor<fastgltf::math::fvec4>(m_asset, sampler.outputAccessor,
                                                                      AccessorType::Vec4, what + " output");
                    if (!values) {
                        return std::unexpected(values.error());
                    }
                    for (size_t k = 0; k < values->size(); ++k) {
                        Quaternion q{
                            .x = (*values)[k][0], .y = (*values)[k][1], .z = (*values)[k][2], .w = (*values)[k][3]};
                        // Keys must be unit quaternions for slerp; cubic-spline tangents (every first and third
                        // of each triple) aren't rotations and stay as they are.
                        const bool tangent = out.interpolation == scene::Interpolation::CubicSpline && k % 3 != 1;
                        if (!tangent) {
                            q = normalize(q);
                        }
                        out.values.insert(out.values.end(), {q.x, q.y, q.z, q.w});
                    }
                } else {
                    out.path = channel.path == fastgltf::AnimationPath::Translation ? scene::AnimationPath::Translation
                                                                                    : scene::AnimationPath::Scale;
                    auto values = readAccessor<fastgltf::math::fvec3>(m_asset, sampler.outputAccessor,
                                                                      AccessorType::Vec3, what + " output");
                    if (!values) {
                        return std::unexpected(values.error());
                    }
                    for (const auto& v : *values) {
                        out.values.insert(out.values.end(), {v[0], v[1], v[2]});
                    }
                }
                animation.channels.push_back(std::move(out));
            }
            m_package.animations.push_back(std::move(animation));
        }
        return {};
    }

    const fastgltf::Asset& m_asset;
    const Extras& m_extras;
    TextureCache m_cache;
    Bc7Quality m_bc7Quality = Bc7Quality::Quick;
    std::vector<std::string> m_dropMeshes;
    std::vector<TextureRequest> m_requests; // parallel to the package's textures
    std::map<std::pair<size_t, std::string>, uint32_t> m_textureIndex;
    CookedScene& m_out;
    scene::Package& m_package;
    std::vector<scene::SkinInfluences> m_influences; // parallel to the package's positions
    std::vector<uint32_t> m_cameraIndex;
    uint32_t m_defaultMaterial = kNone;
};

// The clip's keys `count` times over, `duration` seconds apart. Where a pass would start on or before the last key of
// the pass before, it starts a ten-thousandth of a second after it, since a channel's times must increase.
void repeatKeys(scene::Animation& animation, uint32_t count, float duration) {
    constexpr float kSeam = 1e-4F;
    for (scene::AnimationChannel& channel : animation.channels) {
        const std::vector<float> times = channel.times;
        const std::vector<float> values = channel.values;
        for (uint32_t pass = 1; pass < count; ++pass) {
            const float start = static_cast<float>(pass) * duration;
            for (size_t k = 0; k < times.size(); ++k) {
                const float time = start + times[k];
                channel.times.push_back(k == 0 ? std::max(time, channel.times.back() + kSeam) : time);
            }
            channel.values.insert(channel.values.end(), values.begin(), values.end());
        }
    }
}

// The clip's first key, which needn't be at 0; animationDuration() counts from it.
float firstKeyTime(const scene::Animation& animation) {
    float first = std::numeric_limits<float>::max();
    for (const scene::AnimationChannel& channel : animation.channels) {
        if (!channel.times.empty()) {
            first = std::min(first, channel.times.front());
        }
    }
    return first == std::numeric_limits<float>::max() ? 0.0F : first;
}

template <typename T>
void append(std::vector<T>& to, const std::vector<T>& from) {
    to.insert(to.end(), from.begin(), from.end());
}

// Joins a stream that is empty or as long as the positions: a missing side is filled with zeros.
template <typename T>
void appendOptional(std::vector<T>& to, size_t toVertices, const std::vector<T>& from, size_t fromVertices) {
    if (to.empty() && from.empty()) {
        return;
    }
    to.resize(toVertices);
    append(to, from);
    to.resize(toVertices + fromVertices);
}

} // namespace

Result<> attachPart(scene::Package& scene, const scene::Package& part, uint32_t node, uint32_t material) {
    if (!part.cameras.empty() || part.animations.size() > 1) {
        return makeError("an attached part can't have cameras or more than one animation: it has {} and {}",
                         part.cameras.size(), part.animations.size());
    }
    const bool ownMaterials = material == kNone;
    // The averages are baked from the texture over the part's own UVs, at import.
    if (!ownMaterials && scene.materials.at(material).emissionTexture != kNone) {
        return makeError("an attached part can't wear '{}': a scene material with an emission texture isn't supported",
                         scene.materials[material].name);
    }
    const auto count = [](const auto& items) {
        return static_cast<uint32_t>(items.size());
    };
    const auto moved = [](uint32_t index, uint32_t by) {
        return index == kNone ? kNone : index + by;
    };
    const uint32_t vertices = count(scene.positions);
    const uint32_t indices = count(scene.indices);
    const uint32_t meshes = count(scene.meshes);
    const uint32_t materials = count(scene.materials);
    const uint32_t textures = count(scene.textures);
    const uint32_t averages = count(scene.emissionAverages);
    const uint32_t nodes = count(scene.nodes);
    const uint32_t skins = count(scene.skins);

    appendOptional(scene.skinInfluences, vertices, part.skinInfluences, part.positions.size());
    appendOptional(scene.curvatures, vertices, part.curvatures, part.positions.size());
    append(scene.positions, part.positions);
    append(scene.attributes, part.attributes);
    append(scene.indices, part.indices);
    if (ownMaterials) {
        append(scene.emissionAverages, part.emissionAverages);
        append(scene.textures, part.textures);
        for (scene::Material own : part.materials) {
            for (const auto texture : scene::kMaterialTextures) {
                own.*texture = moved(own.*texture, textures);
            }
            scene.materials.push_back(std::move(own));
        }
    }
    for (scene::Mesh mesh : part.meshes) {
        for (scene::Primitive& primitive : mesh.primitives) {
            primitive.material = ownMaterials ? moved(primitive.material, materials) : material;
            primitive.firstVertex += vertices;
            primitive.firstIndex += indices;
            if (ownMaterials) {
                primitive.firstEmissionAverage = moved(primitive.firstEmissionAverage, averages);
            } else {
                primitive.firstEmissionAverage = kNone;
                primitive.opaque = scene.materials[material].alphaMode == scene::AlphaMode::Opaque ? 1U : 0U;
            }
        }
        scene.meshes.push_back(std::move(mesh));
    }
    for (scene::Node child : part.nodes) {
        child.parent = child.parent == kNone ? node : child.parent + nodes;
        child.mesh = moved(child.mesh, meshes);
        child.skin = moved(child.skin, skins);
        scene.nodes.push_back(std::move(child));
    }
    for (scene::Skin skin : part.skins) {
        for (uint32_t& joint : skin.joints) {
            joint += nodes;
        }
        scene.skins.push_back(std::move(skin));
    }

    if (part.animations.empty()) {
        return {};
    }
    scene::Animation turn = part.animations.front();
    for (scene::AnimationChannel& channel : turn.channels) {
        channel.node += nodes;
    }
    if (scene.animations.empty()) {
        scene.animations.push_back(std::move(turn));
        return {};
    }
    const float length = scene::animationDuration(turn);
    const float partStart = firstKeyTime(turn);
    for (scene::Animation& animation : scene.animations) {
        const float duration = scene::animationDuration(animation);
        const float start = firstKeyTime(animation);
        float stretch = 1.0F;
        if (duration > 0.0F && length > 0.0F) {
            const uint32_t passes = std::max(1U, static_cast<uint32_t>(std::lround(length / duration)));
            repeatKeys(animation, passes, duration);
            stretch = static_cast<float>(passes) * duration / length;
        }
        for (scene::AnimationChannel channel : turn.channels) {
            for (float& time : channel.times) {
                time = start + ((time - partStart) * stretch);
            }
            // Cubic splines' tangents are per second.
            if (channel.interpolation == scene::Interpolation::CubicSpline) {
                const size_t width = channel.path == scene::AnimationPath::Rotation ? 4 : 3;
                for (size_t i = 0; i < channel.values.size(); ++i) {
                    channel.values[i] /= (i / width) % 3 == 1 ? 1.0F : stretch;
                }
            }
            animation.channels.push_back(std::move(channel));
        }
    }
    return {};
}

Result<CookedScene> cookGltf(const std::filesystem::path& path, const CookOptions& options) {
    if (std::error_code error; !std::filesystem::exists(path, error)) {
        return makeError("'{}' doesn't exist (scripts/fetch-assets.ps1 downloads what belongs in assets/external)",
                         path.string());
    }
    auto data = fastgltf::GltfDataBuffer::FromPath(path);
    if (data.error() != fastgltf::Error::None) {
        return makeError("couldn't read '{}': {}", path.string(), fastgltf::getErrorMessage(data.error()));
    }

    Extras extras;
    fastgltf::Parser parser(kSupportedExtensions);
    parser.setUserPointer(&extras);
    parser.setExtrasParseCallback(&readExtras);
    constexpr auto kOptions = fastgltf::Options::LoadExternalBuffers | fastgltf::Options::LoadExternalImages |
                              fastgltf::Options::DecomposeNodeMatrices;
    auto asset = parser.loadGltf(data.get(), path.parent_path(), kOptions);
    if (asset.error() != fastgltf::Error::None) {
        return makeError("couldn't import '{}': {}", path.string(), fastgltf::getErrorMessage(asset.error()));
    }
    if (const fastgltf::Error error = fastgltf::validate(asset.get()); error != fastgltf::Error::None) {
        return makeError("'{}' isn't valid glTF: {}", path.string(), fastgltf::getErrorMessage(error));
    }

    CookedScene cooked;
    cooked.package.cookerVersion = kCookerVersion;
    cooked.warnings = std::move(extras.warnings);
    Importer importer(asset.get(), extras, options, cooked);
    if (auto imported = importer.run(); !imported) {
        return makeError("{}: {}", path.string(), imported.error().message);
    }
    for (const Attachment& attachment : options.attachments) {
        std::vector<scene::Node>& nodes = cooked.package.nodes;
        const auto found = std::ranges::find(nodes, attachment.node, &scene::Node::name);
        if (std::ranges::count(nodes, attachment.node, &scene::Node::name) != 1) {
            return makeError("{}: '{}' attaches to a node named '{}', and {} have that name", path.string(),
                             attachment.scene.string(), attachment.node,
                             std::ranges::count(nodes, attachment.node, &scene::Node::name));
        }
        CookOptions partOptions{.textureCache = options.textureCache, .bc7Quality = options.bc7Quality};
        auto part = cookGltf(attachment.scene, partOptions);
        if (!part) {
            return std::unexpected(part.error());
        }
        cooked.warnings.insert(cooked.warnings.end(), part->warnings.begin(), part->warnings.end());
        cooked.stats.corners += part->stats.corners;
        cooked.stats.vertices += part->stats.vertices;
        const auto node = static_cast<uint32_t>(found - nodes.begin());
        uint32_t material = kNone;
        if (!attachment.material.empty()) {
            const auto& materials = cooked.package.materials;
            const auto named = std::ranges::find(materials, attachment.material, &scene::Material::name);
            if (named != materials.end()) {
                material = static_cast<uint32_t>(named - materials.begin());
            }
        }
        if (auto attached = attachPart(cooked.package, part->package, node, material); !attached) {
            return makeError("{}: {}", attachment.scene.string(), attached.error().message);
        }
    }
    if (const std::vector<std::string> problems = scene::validate(cooked.package); !problems.empty()) {
        return makeError("{}: the cooked package is inconsistent:\n{}", path.string(), join(problems, "\n"));
    }
    return cooked;
}

} // namespace vcpt::tools
