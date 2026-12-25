#include "renderer/ExrFile.h"

#include <tinyexr.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <string_view>
#include <utility>

namespace vcpt::renderer {

namespace {

// tinyexr's error message, freed.
std::string takeMessage(const char* message) {
    std::string text = message != nullptr ? message : "unknown error";
    FreeEXRErrorMessage(message);
    return text;
}

// RAII for tinyexr's header and image.
class HeaderGuard {
public:
    explicit HeaderGuard(EXRHeader& header) : m_header(header) {}
    HeaderGuard(const HeaderGuard&) = delete;
    HeaderGuard& operator=(const HeaderGuard&) = delete;
    HeaderGuard(HeaderGuard&&) = delete;
    HeaderGuard& operator=(HeaderGuard&&) = delete;
    ~HeaderGuard() { FreeEXRHeader(&m_header); }

private:
    EXRHeader& m_header;
};

class ImageGuard {
public:
    explicit ImageGuard(EXRImage& image) : m_image(image) {}
    ImageGuard(const ImageGuard&) = delete;
    ImageGuard& operator=(const ImageGuard&) = delete;
    ImageGuard(ImageGuard&&) = delete;
    ImageGuard& operator=(ImageGuard&&) = delete;
    ~ImageGuard() { FreeEXRImage(&m_image); }

private:
    EXRImage& m_image;
};

} // namespace

const std::vector<float4>* ExrImage::layer(std::string_view name) const {
    const auto found = std::ranges::find(layers, name, &ExrImageLayer::name);
    return found != layers.end() ? &found->pixels : nullptr;
}

Result<> writeExr(const std::filesystem::path& path, uint32_t width, uint32_t height, std::span<const ExrLayer> layers,
                  ExrPrecision precision) {
    const size_t pixels = size_t{width} * height;
    // One plane per channel. OpenEXR keeps channels sorted by name, and some readers rely on it.
    struct Channel {
        std::string name;
        std::vector<float> plane;
    };
    std::vector<Channel> channels;
    for (const ExrLayer& layer : layers) {
        if (layer.pixels.size() != pixels) {
            return makeError("{}: layer '{}' has {} pixels, the image {}", path.string(), layer.name,
                             layer.pixels.size(), pixels);
        }
        const std::string prefix = layer.name.empty() ? std::string() : layer.name + ".";
        for (size_t c = 0; c < 3; ++c) {
            Channel channel{.name = prefix + std::array{"R", "G", "B"}[c], .plane = std::vector<float>(pixels)};
            for (size_t i = 0; i < pixels; ++i) {
                channel.plane[i] = c == 0 ? layer.pixels[i].x : (c == 1 ? layer.pixels[i].y : layer.pixels[i].z);
            }
            channels.push_back(std::move(channel));
        }
    }
    std::ranges::sort(channels, {}, &Channel::name);

    std::vector<EXRChannelInfo> infos(channels.size());
    std::vector<int> pixelTypes(channels.size(), TINYEXR_PIXELTYPE_FLOAT); // what the planes hold
    std::vector<int> storedTypes(channels.size(),
                                 precision == ExrPrecision::Half ? TINYEXR_PIXELTYPE_HALF : TINYEXR_PIXELTYPE_FLOAT);
    std::vector<unsigned char*> planes(channels.size());
    for (size_t c = 0; c < channels.size(); ++c) {
        if (channels[c].name.size() >= sizeof(infos[c].name)) {
            return makeError("{}: channel name '{}' is too long", path.string(), channels[c].name);
        }
        std::memcpy(infos[c].name, channels[c].name.c_str(), channels[c].name.size() + 1);
        infos[c].pixel_type = storedTypes[c];
        planes[c] = reinterpret_cast<unsigned char*>(channels[c].plane.data());
    }

    EXRHeader header;
    InitEXRHeader(&header);
    header.num_channels = static_cast<int>(channels.size());
    header.channels = infos.data();
    header.pixel_types = pixelTypes.data();
    header.requested_pixel_types = storedTypes.data();
    header.compression_type = TINYEXR_COMPRESSIONTYPE_ZIP;
    EXRImage image;
    InitEXRImage(&image);
    image.num_channels = static_cast<int>(channels.size());
    image.images = planes.data();
    image.width = static_cast<int>(width);
    image.height = static_cast<int>(height);
    // The header and image point at vectors here, so tinyexr's Free functions must not run on them.
    const char* message = nullptr;
    if (SaveEXRImageToFile(&image, &header, path.string().c_str(), &message) != TINYEXR_SUCCESS) {
        return makeError("{}: {}", path.string(), takeMessage(message));
    }
    return {};
}

Result<ExrImage> readExr(const std::filesystem::path& path) {
    const std::string file = path.string();
    EXRVersion version;
    if (ParseEXRVersionFromFile(&version, file.c_str()) != TINYEXR_SUCCESS) {
        return makeError("{}: not an EXR file", file);
    }
    if (version.multipart != 0 || version.tiled != 0) {
        return makeError("{}: only single-part scanline EXR files are read", file);
    }
    EXRHeader header;
    InitEXRHeader(&header);
    const char* message = nullptr;
    if (ParseEXRHeaderFromFile(&header, &version, file.c_str(), &message) != TINYEXR_SUCCESS) {
        return makeError("{}: {}", file, takeMessage(message));
    }
    const HeaderGuard headerGuard(header);
    for (int c = 0; c < header.num_channels; ++c) {
        header.requested_pixel_types[c] = TINYEXR_PIXELTYPE_FLOAT; // half and uint convert to float
    }
    EXRImage image;
    InitEXRImage(&image);
    if (LoadEXRImageFromFile(&image, &header, file.c_str(), &message) != TINYEXR_SUCCESS) {
        return makeError("{}: {}", file, takeMessage(message));
    }
    const ImageGuard imageGuard(image);

    ExrImage result{.width = static_cast<uint32_t>(image.width), .height = static_cast<uint32_t>(image.height)};
    const size_t pixels = size_t{result.width} * result.height;
    for (int c = 0; c < header.num_channels; ++c) {
        const std::string_view name = header.channels[c].name;
        const size_t dot = name.rfind('.');
        const std::string layer(dot == std::string_view::npos ? std::string_view() : name.substr(0, dot));
        const std::string_view channel = dot == std::string_view::npos ? name : name.substr(dot + 1);
        auto entry = std::ranges::find(result.layers, layer, &ExrImageLayer::name);
        if (entry == result.layers.end()) {
            result.layers.push_back(
                {.name = layer, .pixels = std::vector<float4>(pixels, float4{0.0F, 0.0F, 0.0F, 1.0F})});
            entry = std::prev(result.layers.end());
        }
        const auto* plane = reinterpret_cast<const float*>(image.images[c]);
        std::vector<float4>& target = entry->pixels;
        for (size_t i = 0; i < pixels; ++i) {
            if (channel == "R") {
                target[i].x = plane[i];
            } else if (channel == "G") {
                target[i].y = plane[i];
            } else if (channel == "B") {
                target[i].z = plane[i];
            } else if (channel == "A") {
                target[i].w = plane[i];
            }
        }
    }
    return result;
}

} // namespace vcpt::renderer
