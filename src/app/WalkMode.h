#pragma once

// Walking: the pogo player controller in the app (the design notes). V toggles between it and the free
// camera, keeping the view. While walking the mouse is locked and looks around with no button held; Esc frees it for
// the status window, and a click in the scene locks it again. The collision world mirrors the scene's packages.

#include "core/Error.h"
#include "player/CollisionWorld.h"
#include "player/PlayerController.h"
#include "renderer/SceneViews.h"
#include "scene/GpuScene.h"

#include <memory>
#include <optional>
#include <utility>
#include <vector>

union SDL_Event;
struct SDL_Window;

namespace vcpt::app {

class CameraController;

class WalkMode {
public:
    static Result<WalkMode> create(bool headBob);

    // The scene gained or lost a package: its collision follows.
    void addPackage(scene::PackageId id, const scene::Package& package);
    void removePackage(scene::PackageId id);

    // V, Esc, clicks, mouse motion, Space, focus. `free` is the camera V switches from and back to.
    void processEvent(const SDL_Event& event, bool uiWantsMouse, bool uiWantsKeyboard, CameraController& free);
    // Switches on from the free camera's view, locking the mouse in `window`.
    void enter(SDL_Window* window, CameraController& free);
    void update(float seconds, bool uiWantsKeyboard);

    bool active() const { return m_player.has_value(); }
    // While locked, mouse events belong to the look, not the UI.
    bool mouseLocked() const { return m_locked; }
    // While walking: the eye, and its yaw and pitch in radians as CameraController counts them. Otherwise empty.
    struct Pose {
        float3 eye;
        float yaw = 0.0F;
        float pitch = 0.0F;
    };
    std::optional<Pose> pose() const {
        return m_player
                   ? std::optional<Pose>{{.eye = m_player->eye(), .yaw = m_player->yaw(), .pitch = m_player->pitch()}}
                   : std::nullopt;
    }
    // While walking: the eye's view, at the walking field of view (PlayerSettings::sourceFov). Otherwise the identity
    // at `verticalFov`.
    renderer::Camera camera(float verticalFov) const;

    // The status window's lines: what the keys do, the player's state, and the head-bob's settings.
    void drawControls();

private:
    explicit WalkMode(std::unique_ptr<player::CollisionWorld> world, bool headBob)
        : m_world(std::move(world))
        , m_settings{.headBob = headBob} {}
    void leave(SDL_Window* window, CameraController& free);
    void lock(SDL_Window* window, bool locked);

    std::unique_ptr<player::CollisionWorld> m_world;
    std::vector<std::pair<scene::PackageId, player::CollisionSetId>> m_sets;
    player::PlayerSettings m_settings; // kept across walks
    std::optional<player::PlayerController> m_player;
    bool m_locked = false;
    float2 m_look;
    bool m_jump = false;
};

} // namespace vcpt::app
