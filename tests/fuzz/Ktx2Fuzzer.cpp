// libFuzzer target for the engine's KTX2 reader (scene::readKtx2, through libktx; decision 0179). Built and run by
// tests/fuzz/fuzz.ps1, never in the fast tier.

#include "scene/Ktx2.h"

#include <cstddef>
#include <cstdint>
#include <span>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    (void)vcpt::scene::readKtx2(std::span(reinterpret_cast<const std::byte*>(data), size));
    return 0;
}
