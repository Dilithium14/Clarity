// stb_image's implementation, compiled once for the cooker: the decoders glTF images need (PNG and JPEG), plus
// Radiance .hdr for HDR emission. Images come from memory only.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_HDR
#define STBI_NO_STDIO
#include <stb_image.h>
