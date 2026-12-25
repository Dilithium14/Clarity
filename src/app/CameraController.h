#pragma once

// The free-fly camera: hold the right mouse button to look around (the cursor hides and holds still, so looking never
// stops at the window's edge), WASD to move at the same speed in any direction, Q and E for down and up, Shift for
// four times the speed, and the mouse wheel to change the speed: a notch steps along round speeds (1, 1.5, 2, 3, 4, 5,
// 6, 8 in each decade), Ctrl and a notch by a tenth of the decade for fine control. Yaw and pitch only; a starting
// roll is dropped.

#include "core/Math.h"
#include "renderer/SceneViews.h"

union SDL_Event;

namespace vcpt::app {

class CameraController {
public:
    CameraController(const float3x4& viewToWorld, float verticalFov, float speed);

    // Mouse look and wheel speed. `uiWantsMouse`: ImGui is using the mouse, so the camera ignores it.
    void processEvent(const SDL_Event& event, bool uiWantsMouse);
    // Keyboard movement over `seconds`. `uiWantsKeyboard`: ImGui is using the keyboard.
    void update(float seconds, bool uiWantsKeyboard);

    renderer::Camera camera() const;
    float3 position() const { return m_position; }
    float speed() const { return m_speed; }
    // Yaw and pitch in degrees, as --camera takes them.
    float yawDegrees() const;
    float pitchDegrees() const;
    // In radians, as the walking controller takes and gives them.
    float yaw() const { return m_yaw; }
    float pitch() const { return m_pitch; }
    // Puts the camera at `position` looking along yaw and pitch (radians), as walking left it.
    void setPose(const float3& position, float yaw, float pitch);
    // Ends a mouse look in progress, as releasing the right button would: called when walking takes over, since the
    // button's release then never reaches this controller.
    void stopLooking(uint32_t windowId) { endLook(windowId); } // an SDL_WindowID

private:
    float3 forward() const;
    // Stops looking: leaves relative mouse mode and puts the cursor back where the look started.
    void endLook(uint32_t windowId); // an SDL_WindowID

    float3 m_position;
    float2 m_lookStart{};
    float m_yaw = 0.0F;   // about +y; 0 looks down -z
    float m_pitch = 0.0F; // about the camera's x; positive looks up
    float m_verticalFov = 1.0F;
    float m_speed = 1.0F; // meters per second
    float m_wheel = 0.0F; // wheel movement not yet a whole notch (smooth-scrolling wheels and touchpads)
    bool m_looking = false;
};

} // namespace vcpt::app
