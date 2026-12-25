#pragma once

#include <imgui.h>

namespace vcpt::app::palette {

// The UI's only colors besides its greys (Dilithium's choice): purple the most used, lavender for what's hovered or
// dragged, red for markers (recording, a frame over budget, the selected tab, what is being pressed).
inline constexpr ImVec4 kPurple{0x7C / 255.0F, 0x34 / 255.0F, 0xBC / 255.0F, 1.0F};
inline constexpr ImVec4 kLavender{0xA1 / 255.0F, 0x65 / 255.0F, 0xDF / 255.0F, 1.0F};
inline constexpr ImVec4 kRed{0xC4 / 255.0F, 0x30 / 255.0F, 0x2C / 255.0F, 1.0F};

} // namespace vcpt::app::palette
