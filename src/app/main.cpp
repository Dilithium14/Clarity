// Vulkan Clarity's entry point: parses options, brings up the window, Vulkan instance and device, and runs the frame
// loop. Exits nonzero if startup fails or any validation message was reported, so scripted runs double as tests.

#include "app/CameraController.h"
#include "app/DataPaths.h"
#include "app/Gui.h"
#include "app/ImageWrite.h"
#include "app/LoadingScreen.h"
#include "app/Palette.h"
#include "app/PassTimings.h"
#include "app/ReferenceOutput.h"
#include "app/WalkMode.h"
#include "app/Window.h"
#include "core/Assert.h"
#include "core/Error.h"
#include "core/Log.h"
#include "graph/GraphCompiler.h"
#include "renderer/BsdfTables.h"
#include "renderer/CameraPath.h"
#include "renderer/Renderer.h"
#include "rhi/BindlessSet.h"
#include "rhi/Device.h"
#include "rhi/FrameScheduler.h"
#include "rhi/Instance.h"
#include "rhi/LayoutCheck.h"
#include "rhi/PipelineLibrary.h"
#include "rhi/ResourceManager.h"
#include "rhi/ShaderCompiler.h"
#include "rhi/Surface.h"
#include "rhi/Swapchain.h"
#include "rhi/UiPass.h"
#include "scene/Animation.h"
#include "scene/GpuScene.h"
#include "scene/Package.h"
#include "scene/SceneGraph.h"

#include <SDL3/SDL_events.h>
#include <SDL3/SDL_filesystem.h>
#include <SDL3/SDL_init.h>
#include <imgui.h>
#include <tracy/Tracy.hpp>

#include <GitCommit.h>

#ifdef _DEBUG
#include <crtdbg.h>
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cfloat>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <format>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <numbers>
#include <optional>
#include <print>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace vcpt::app {

namespace {

constexpr uint32_t kSelfTrainingDepthMin = 1;
constexpr uint32_t kSelfTrainingDepthMax = 8;
// The real-time frame's samples per pixel, as subframes a displayed frame (decision 0226): the UI slider's reach, and
// the most that typing into it or the flag accept.
constexpr uint32_t kSliderRealtimeSamplesPerPixel = 4;
constexpr uint32_t kMaxRealtimeSamplesPerPixel = 16;

constexpr std::string_view kUsage =
    R"(Usage: VulkanClarity [options]
  --headless          Run without a window (runs 1 frame unless --frames is given)
  --scene <f>         Load the cooked scene package f (.vcscene) and trace it; repeat to load several side by
                      side (decision 0019). A bare name (sponza) means that package in the build's cooked
                      directory. Without one, a window opens the Backrooms (the Cornell box where that isn't
                      cooked) in the real-time mode, and a headless run renders the test pattern
  --test-pattern      Without a --scene, show the test pattern in a window too
  --seed <n>          Mix n into the random numbers, the real-time mode's and the reference's, to tell a fixed
                      feature from noise (two reference seeds give the reference's own noise)
  --screenshot <f>    Save the last frame as the PNG file f
  --screenshot-frames <n>
                      Save the last n frames instead, as f with the frame's index before the extension
                      (shot.png: shot_0058.png, shot_0059.png), to look at flicker frame by frame
  --replay-path <f>   Drive the camera by the recorded camera path f (the UI's "record camera path", F8), one
                      recorded frame a frame, the animation at its recorded time where the path has one; headless, it
                      runs the path's length unless --frames is given
  --camera <x,y,z,yaw,pitch>
                      Start the camera at (x, y, z) meters, turned yaw degrees about +y (0 looks down -z, 90 down -x)
                      and pitch degrees up
  --camera-motion <dx,dy,dz,dyaw>
                      Move the --camera start by (dx, dy, dz) meters and dyaw degrees every frame, for repeatable
                      timings in motion (the reuse-error measurements' path: 0,0,0.02,0.25 in the courtyard)
  --camera-motion-frames <n>
                      Stop the --camera-motion after n frames and hold the camera there (default: never), to watch
                      what a move leaves behind once the camera is still
  --camera-motion-start <n>
                      Hold the --camera still for n frames before the --camera-motion starts (default 0), so the
                      move starts from a settled image
  --view <name>       Start with this debug view: albedo, shading-normal, geometric-normal, depth, instance-id,
                      primitive-id, material-id, barycentrics, texture-lod, emission, motion-vectors or
                      motion-heatmap
  --ev100 <value>     Manual exposure in EV100 (6.38 exposes 100 cd/m² to 1.0); without it the lit and reference
                      views use auto-exposure (decision 0058). The radiance debug views always use it (default 6.38)
  --exposure-compensation <stops>
                      Auto-exposure's target this many stops brighter, or darker if negative (default -0.75,
                      decision 0059)
  --exposure-key <camera|krawczyk>
                      Where auto-exposure puts the scene's average luminance: where a camera's reflected-light meter
                      would, or that shifted by Krawczyk et al.'s adaptive key, brighter in bright scenes and darker
                      in dim ones (the default: decision 0059)
  --tone-mapper <gt7|agx|pbr-neutral|clamp>
                      The display's tone mapper: GT7 (default), or AgX, Khronos PBR Neutral or a plain clamp at paper
                      white for comparison; the UI has the same switch
  --reference         Start in the reference path tracer instead of a debug view
  --preset <quality|balanced|performance>
                      A named set of decision 0143's trades (decision 0144), applied before the other flags, which
                      override it: balanced is the default; quality keeps the spatial neighbor counts from before
                      (ReSTIR DI's 5 and 3, ReSTIR GI's 3), about 5 ms a sample slower at 1440p, and takes 2 samples;
                      performance adds half-resolution indirect light and 6 light candidates (decision 0145);
                      performance also runs checkerboard ReSTIR DI while the camera moves (decision 0148),
                      quality and balanced never (decision 0228); the UI has the same switch
  --realtime          Start in the real-time frame: ReSTIR DI, ReSTIR GI, the radiance cache, and the denoiser;
                      --realtime-view
                      lit|reprojection|samples|cache-cells|cache-light|cache-occupancy|indirect-ends|guide|confidence
                      picks its view (confidence: with --history-confidence, red diffuse, green specular)
                      (indirect-ends: how each pixel's indirect path ended, green in the cache at once; samples:
                      ReSTIR's selected sample per pixel as a hashed color, so samples copied through reuse show as
                      patches; cache-cells: the radiance cache's cell at each pixel as a hashed color; cache-light:
                      the light the cache holds there; cache-occupancy: where each cell's entry sits in its probe
                      window, and a bar of the table's occupancy)
  --light-candidates <n>
                      ReSTIR DI's light candidates per pixel, 0 to 32 (default 8, decision 0030); the UI's slider
  --no-bsdf-candidate ReSTIR DI without its BSDF candidate (light candidates only)
  --near-mirror-bsdf-candidates <n>
                      BSDF candidates on near-mirrors (GGX alpha below 0.05), 1 to 4 (decision 0049); the UI's slider
  --no-near-mirror-temporal-reuse
                      Keep near-mirrors out of ReSTIR DI's temporal reuse (on by default, decision 0049)
  --no-light-grid     ReSTIR DI's light candidates from a light BVH walk each instead of the light grid
  --no-light-guide    Don't let each light grid cell learn which emitters its surfaces see and draw some of its
                      light candidates from them (on by default, decision 0065)
  --light-guide-share <fraction>
                      The share of each cell's light samples drawn from the light guide, 0 to 1 (default 0.5;
                      at least one stays with the light BVH); the UI's slider
  --history-confidence
                      History confidence from ReSTIR DI's temporal gradients (off by default while it's measured;
                      no pass uses it yet: --realtime-view confidence shows it)
  --no-light-guide-target
                      Resample ReSTIR DI's candidates by their unshadowed contribution alone, not times the light
                      guide's visibility estimate (with a share of 0 too, the guide learns without sampling)
  --emitter-piece-size <meters>
                      Divide every package's emissive triangles into pieces no longer than this, each its own
                      emitter, so light selection tells the parts of a large light apart (default 1, decision
                      0065; 0 keeps them whole)
  --restir-triangle-sampling <area|solid-angle>
                      How ReSTIR DI's light candidates pick a point on a triangle: by area (default, decision
                      0032) or by solid angle; the UI has the same switch
  --no-restir-gi      The indirect path's own light without ReSTIR GI (on by default, decision 0077)
  --no-restir-gi-temporal      ReSTIR GI without temporal reuse
  --no-restir-gi-half-res-reuse
                      At half-resolution indirect, ReSTIR GI's fresh sample passes through, without temporal or
                      spatial reuse between blocks; the UI's checkbox
  --restir-gi-neighbors <n>    ReSTIR GI's spatial reuse neighbors (default 2; 0: off)
  --restir-gi-history <n>      ReSTIR GI's history cap in multiples of the fresh sample's M (default 10)
  --restir-gi-motion-history <n>
                      The same cap on frames where the camera moved (default 2; 0: the cap above): the denoiser's
                      short motion history needs new samples, not copies (decision 0227)
  --restir-gi-boiling-filter <strength>
                      RTXDI's boiling filter on ReSTIR GI's temporal reservoirs, strength in (0, 1] (default 0:
                      off; a bias): empties a reservoir far brighter than its 16 x 16 neighborhood's
  --restir-gi-rough-alpha <a>  GGX α from which ReSTIR GI shares a sample point across receivers (default 0.3,
                      decision 0070; above 1: never, reuse within each pixel only)
  --restir-gi-jacobian <limit> ReSTIR GI moves a sample between receivers only where the reconnection Jacobian is
                      within [1 / limit, limit] (default 0: no limit; RTXDI's is 10)
  --restir-gi-reconnection-distance <m>
                      ReSTIR GI moves a sample between receivers only where its point is at least this far from
                      both, in meters (default 0.01, decision 0101; 0: no limit)
  --no-restir-gi-rough-receivers
                      ReSTIR GI moves samples between glossy receivers too (below --restir-gi-rough-alpha; by
                      default only between rough ones, decision 0160): sparkles on a glossy floor in motion
)"
    R"(  --restir-gi-mutations <n>    MCMC mutations of each pixel's final ReSTIR GI sample whose light is the radiance
                      cache's, 0 (off, the default) to 4
  --restir-mutations <n>
                      Metropolis-Hastings mutations of each pixel's final ReSTIR DI sample per frame, 0 (off) to 8
                      (default 1, decision 0067); they decorrelate neighbors' copies of one sample; the UI's slider
  --light-grid-slots <n>
                      Light samples per light grid cell, 1 to 256 (default 256, decision 0036)
  --light-grid-jitter <cells>
                      How far each pixel's light grid lookup is jittered, 0 to 4 cells (default 4, decision 0036;
                      0 shows the cells as flickering blotches)
  --no-coherent-slot-picks
                      Each pixel picks its light grid slots on its own, not a warp's lanes neighboring slots from
                      one random base (both unbiased; M9 Phase D, stage 1c)
  --no-temporal-reuse ReSTIR DI without temporal reuse
  --light-change-history <n>
                      Temporal reuse's history limit, in multiples of the candidates' M, within the influence of a
                      light group that changed this frame, 0 to 64 (default 0: no history there, decision 0040); the
                      UI's slider
  --moving-light-history <n>
                      The same near emitters that moved this frame, 0 to 64 (default 1, decision 0040)
  --bias-correction <none|unshadowed|ray-traced>
                      How ReSTIR DI's reuse weighs other surfaces' reservoirs: 1/M, MIS with unshadowed targets,
                      or MIS with visibility traced at the other surface (the default, decision 0034: unbiased while
                      nothing moves), for temporal reuse
  --no-spatial-reuse  ReSTIR DI without spatial reuse
  --spatial-neighbors <n>
                      Neighbors spatial reuse tries where temporal reuse kept a short history, 1 to 8 (default
                      3, decision 0144)
  --spatial-neighbors-long-history <n>
                      Neighbors it tries where temporal reuse kept a long history, 0 to 8 (default 2; 0 keeps the
                      pixel's own reservoir)
  --spatial-neighbors-settled <n>
                      The same where the camera and the pixel also haven't moved since last frame, 0 to 8 (default 1)
  --spatial-long-history <frames>
                      Frames of history that count as long, 1 to 64 (default 20)
  --spatial-bias-correction <none|unshadowed|ray-traced>
                      The same choice for spatial reuse's pairwise MIS (default ray-traced: visibility traced from
                      each neighbor)
  --sampling <sobol|fast-product|fast-separate>
                      Where ReSTIR DI's sampling decisions come from: hashed Owen-scrambled Sobol (default) or FAST
                      spatiotemporal blue noise (product or separate filters; M6 step 11); the UI has the same switch
  --history-selection <stochastic|nearest>
                      Which of last frame's pixels ReSTIR DI's temporal reuse reads: one of the four nearest the
                      reprojected point, drawn with bilinear weights per pixel and frame (default, decision 0046), or
                      the one it lands in (a grid of rigid blocks moving forward)
  --no-visibility-reuse
                      ReSTIR DI keeps occluded samples in its reservoirs; only the shading's shadow ray tests them
                      (for measuring the cheaper bias corrections; on by default)
  --checkerboard <off|moving|always>
                      ReSTIR DI on half the pixels each frame, a checkerboard that alternates, the other half filled
                      from their neighbors' light: never (default, decisions 0044 and 0228), while the camera moves
                      (the performance preset's, decision 0148), or always
  --no-terminator-offset
                      ReSTIR DI's rays from the flat triangles, light above the geometric surface only: coarse
                      smooth-shaded meshes show triangle-shaped shadows at their terminators (decision 0028)
  --no-primary-surface-replacement
                      Mirrors (smooth metals: roughness under about 0.032, a delta lobe; decision 0096) are shaded as
                      themselves instead of replaced by what they reflect, up to four deep (M8 step 9, decision 0159;
                      on by default); the UI's checkbox
  --replace-max-alpha <α>
                      Replace metals whose raw GGX α (roughness²) is below α, from 0 to 1 (default 0.05, decision
                      0136; 0.001 is the delta cutoff, exact). Above 0.001 near-mirrors are replaced too, their lobe's
                      blur put back by the lobe filter and their light-only highlights by the glow (decision 0130); the
                      UI's slider
  --no-lobe-filter    Past near-mirrors, the replaced image stays a perfect mirror's (decision 0130); the UI's checkbox
  --no-lobe-filter-facets
                      The lobe filter blurs across a flat-shaded mirror's edges, as across a curved one (on by
                      default: it stops at them, decision 0134); the UI's checkbox
  --no-lobe-filter-fold-bound
                      The lobe filter takes each lobe to first order even where a curved mirror focuses (on by
                      default: held to a fold's second-order reach, decision 0158); the UI's checkbox
  --no-vertex-curvature
                      Mirrors bend by each triangle's own curvature fit, not the mesh's per-vertex tensors (decision
                      0158); the UI's checkbox
  --no-scene-variants Every scene runs the full pipelines, not the variants built without the code for material
                      features no loaded material has (decision 0198), for timing the difference
  --layer-list-limit <share>
                      The most of the view that shows anisotropic or clear-coated materials for which only the pixels
                      that meet one run their code; past it every pixel does. The image is the same; 0 never lists,
                      1 always does (decision 0250)
  --no-dispersion-bands
                      Dispersive glass refracts at its d line's IOR in the real-time view, not in three wavelength
                      bands resampled from the lit view (decision 0200); the reference always disperses
  --cache-training-dispersion
                      Cache training's paths take wavelengths at dispersive glass, not n_d (decision 0205)
  --no-path-dispersion Indirect paths and manifold caustic samples refract at dispersive glass's d line IOR, not at a
                      wavelength of their own (decision 0201); the camera's view keeps its bands
  --glossy-path-dispersion
                      Paths from surfaces that aren't diffuse-dominant (metal, glossy views) take wavelengths too
                      (decision 0212)
  --broad-path-dispersion
                      A path's wavelength colors all the light it carries, not only the emission its glass chain
                      finds (decision 0214)
  --leftover-dispersion
                      The glass's reflections inside dispersive glass at a wavelength a pixel, the reference's
                      rainbows, instead of at n_d, white (decision 0225; off by default: colored specks)
  --no-dispersion-slabs
                      Paths and manifold samples keep their wavelength through dispersive glass they leave along
                      the direction they entered by, not drop it (decision 0202)
  --no-mirror-nee      The light flat mirrors reflect onto surfaces from emitters found by the indirect path alone,
                      not also by a light sample through each mirror
  --no-dispersion-pixel-jitter
                      Every pixel's dispersion bands take the frame's wavelengths, not offset by its own; in motion the
                      fire slides and skips (decision 0208)
  --no-glass-replacement
                      Smooth glass is the hit, its light the indirect path's at one sample a pixel, not replaced
                      through to the surface behind it (M10 step 2, stage 3 part 3); the UI's checkbox
  --no-glass-in-mirrors
                      Glass seen through mirrors is the hit, not replaced through (decision 0203)
  --no-glass-reflections
                      Through replaced glass, the front face's reflection is left out (M10 step 2, stage 3 part
                      3); the UI's checkbox
  --no-glass-inner-reflections
                      Through replaced glass, the reflections inside it are left out (about 4% of its light; decision
                      0173); the UI's checkbox
  --no-glass-layer-history
                      Through replaced glass, the glass's reflections added as each frame finds them, not averaged
                      over frames where their mirror image was; the UI's
                      checkbox
  --no-glass-layer-facet-keys
                      The glass reflections' history and filter blend across a gem's facets (decision 0241), and
                      a clear coat's across the objects it mirrors, which leave trails (decision 0255); the UI's
                      checkbox
  --no-glass-layer-curved-history
                      Curved glass faces' reflections without that history (decision 0224: read where the front
                      reflection's paraxial virtual image was); the UI's checkbox
  --no-coat-reflections
                      A smooth clear coat's reflection is one of the indirect path's samples, not traced at every
                      pixel (decision 0238); the UI's checkbox
  --glass-layer-firefly <x>
                      With the glass reflections' history, a frame's brighter than x times the history and the
                      history brighter than x times the frame's are scaled down to it (default 8; 0: off); the UI's
                      slider
  --glass-layer-firefly-history <n>
                      The glass reflections' firefly guard cuts the history against the frame only while the history
                      is shorter than n frames (default 4; 0: never; 17 or more: always, before decision 0219); the
                      UI's slider
  --no-glass-tree-receive-only
                      The glass's leftover light reads the radiance cache where it meets a receive-only surface (a
                      light fixture's model) instead of taking a light sample there (decision 0220)
  --glass-gather-candidates <n>
                      What glass, panes, and smooth clear coats mirror is lit at the point, by a light sample resampled
                      from n candidate lights (half as many in a coat) and one bounce (default 8; decisions 0251 and
                      0252); 0 reads glass's from its radiance cache cell, whose edges show as patches beside mirrored
                      lamps, and follows a coat's as a path, which dims the lamps in it; the UI's slider
  --glass-tree-candidates <n>
                      The light sample at a light fixture seen in glass resampled from n candidate lights (default
                      8; decision 0221); the UI's slider
  --glass-layer-curved <x>
                      On curved glass, the reflections' filter caps a pixel's at x times its brightest neighbor's and
                      blurs them 3 pixels within the face (default 2; 0: off, as found; decision 0216); the UI's slider
  --di-reuse-order <n> Where ReSTIR DI's temporal and spatial reuse run among the indirect chain's passes: 0 after
                      it (default), 1 before the cache's training, 2 before the indirect path (the
                      same image, only what --sync precise lets overlap differs)
  --glass-layer-filter <n>
                      With the glass reflections' history, n steps of its spatial filter over flat faces (default
                      6; 0: off); the UI's slider
  --glass-front-path  Through replaced glass, the front face's reflection as a path instead of followed into the
                      radiance cache (decision 0173); the UI's checkbox
  --no-caustics-mnee  Caustics at the camera's hit by the paths alone, not also by manifold next event estimation's
                      light samples walked through smooth glass (on in the quality and balanced presets, decision
                      0174); the UI's checkbox
  --caustics-mnee     The manifold samples on in the performance preset too
  --caustics-cache, --no-caustics-cache
                      Caustics at the camera's hit from the radiance cache's caustic cells, where the manifold
                      samples are off (on in the performance preset, decision 0176); the UI's checkbox
  --no-caustics-cache-paths
                      Paths that end in the radiance cache read its ordinary cells alone, which then hold the light
                      BSDF rays find through smooth glass (on by default: its caustic cells too, decision 0177); the
                      UI's checkbox
  --no-caustics-light-only
                      Light-only emitters' light (decision 0100) stays out of the caustics, in both renderers
                      (decision 0175); the UI's checkbox
  --glass-reflection-limit <x>
                      The clamp on each glass reflection path's exposed luminance past the lights it mirrors (default
                      1; 0: off; M10 step 2, stage 3 part 3); the UI's slider
  --caustic-reach <x> Manifold samples only at surfaces within (1 + x) radii of a glass object's bounding sphere
                      (default 2; 0: everywhere; decision 0182); the UI's slider
  --no-material-mirrors
                      Materials with their own mirror cutoff (extras.mirrorMaxRoughness) take the global one and the
                      metallic test like any other (decision 0157); the UI's checkbox
  --no-stored-metal-mirrors
                      A mirror's metallic test from 0.999, not 0.99 (an 8-bit map's stored 1.0, decision 0235); the
                      UI's checkbox
  --replace-partly-mirrors
                      Materials only partly a mirror (a fabric's gold thread) are replaced past near-mirrors texel by
                      texel, not past delta mirrors only (decision 0235); the UI's checkbox
  --no-replacement-glow
                      Past near-mirrors, the light-only emitters' light is left out of the replaced image (decision
                      0130); the UI's checkbox
  --glow-max-side <n> The glow's rays: 2 x 2 a pixel, up to n x n where curved mirrors spread the pixel's reflection
                      (2 to 32, default 6, decision 0249; metal seen in metal flickers less)
  --no-specular-aa    Past near-mirrors, one glow ray a pixel and flat mirrors' texture LOD: no specular antialiasing
                      (decision 0130); the UI's checkbox
  --no-curved-mirror-motion
                      Replaced pixels' motion through curved mirrors as if each were flat (the metal plan's stage 4);
                      the UI's checkbox
  --curved-mirror-search
                      Refine replaced pixels' motion through curved mirrors by searching last frame for the pixel that
                      saw the same reflected point (experimental); the UI's checkbox
  --no-primary-texture-filtering
                      The real-time primary hit reads its textures at mip 0, as the reference does, instead of at its
                      ray cone's LOD (M7 step 9: the filtering is a bias against the reference); the UI's checkbox
  --no-primary-normal-map-filtering
                      The primary hit reads its normal map at mip 0, its other textures still filtered: mips flatten
                      a normal map's bumps, so a bumpy surface shades smoother and brighter with distance than the
                      reference; the UI's checkbox
)"
    R"(  --no-normal-map-grazing-mip0
                      Filtered normal maps at grazing views too (by default mip 0 there, decision 0244: bumps that
                      tilt past the eye shade dark, and their mean normal doesn't); the UI's checkbox
  --normal-map-spread The primary hit's filtered normal map with its mips' spread: the BSDF convolved with each
                      texel's normals, so a distant bumpy surface shades as its bumps do instead of smoother and
                      brighter (off by default, decision 0155); the UI's
                      checkbox
  --no-motion-adaptive-lod-bias
                      Keep the full texture LOD bias in motion too (by default it scales in over 16 frames from 0
                      when the camera moves: textures shimmer in a band a few feet out otherwise; decision 0141); the
                      UI's checkbox
  --no-path-texture-cones
                      Path vertices read their metallic-roughness texture at mip 0, as the reference does, instead
                      of at the LOD of a tenth of the path's footprint (decision 0142); the UI's checkbox
  --terminator-cutoff <cosine>
                      How far above a triangle's horizon (a cosine, 0.01 to 1) shadow rays still take the terminator
                      offset (default 0.3, decision 0038; Cycles uses 0.1); the UI's slider
  --prototype         Start in the timing prototype: the real frame's rays (8 per pixel) with dummy shading, for
                      GPU timings (M4 step 9)
  --half-res-indirect Trace the indirect light at half resolution, one pixel per 2 x 2 block (the budget knob;
                      full resolution is the default, decision 0058); the UI has the same switch
  --full-res-indirect Trace the indirect light at full resolution (the default)
  --no-denoise        The lit view without the denoiser: ReSTIR's and the indirect path's light as is (M8 step 4)
)"
    R"(  --no-temporal-accumulation
                      The denoiser's input alone, without its histories
  --no-firefly-clamp  The denoiser without its firefly clamp (a bias, measured)
  --no-firefly-clamp-block-ring
                      At half-resolution indirect light, the adaptive clamp's ring of neighbors 2 pixels away, as at
                      full resolution, instead of 4
  --firefly-clamp-repay <frames>
                      The adaptive firefly clamp repays the light it cuts over about this many later frames instead of
                      dropping it (default 0: dropped; experimental)
  --denoise-curved-still-history
                      On still frames, pixels seen through curved mirrors whose reprojection failed keep their
                      denoiser history in place (experimental: steadier, but darker highlights)
  --no-firefly-clamp-curved-max
                      Through curved mirrors, the adaptive clamp compares with its ring's mean, as elsewhere, instead
                      of the ring's brightest pixel
  --firefly-limit <x> The fixed firefly clamp's limit on each signal's exposed luminance, with --adaptive-firefly 0
                      (default 64; decision 0081)
  --adaptive-firefly <k>
                      The adaptive firefly clamp: each signal at most k times the larger of its pixel's history and
                      its neighbors this frame (default 0: the fixed limit; 16 measured best; decision 0082)
  --no-firefly-clamp-near-mirrors
                      The adaptive firefly clamp leaves near-mirror specular uncut (their reflections of lights are
                      rare and bright under jitter, and real: decision 0085; cut by default since decision 0122's
                      amendment, for the fireflies on glossy metal; --firefly-clamp-near-mirrors is still accepted)
  --no-specular-virtual-motion
                      The denoiser's specular history by surface motion alone (virtual motion on by default: it
                      follows a reflection's virtual image; decision 0084)
  --no-specular-curved-virtual-motion
                      Virtual motion on curved surfaces as in a plane mirror (by default by their curvature: decision
                      0237)
  --no-specular-virtual-confidence
                      Virtual motion without its confidence test (on by default: a virtual tap counts by last
                      frame's shading normal and roughness there against the pixel's; decision 0092)
  --virtual-roughness <ratio|strict|off>
                      Virtual motion's roughness test where both texels are near-mirrors: the ratio of their alpha
                      (default; decision 0129), the stop rougher surfaces take (decision 0092), or none (0128)
  --no-footprint-quality
                      Temporal histories without the footprint quality (on by default: where a surface now covers
                      more pixels than last frame, as a face turning from edge-on, its histories are shortened)
  --no-denoise-normal-detail
                      The denoiser's spatial filter blends neighbors' diffuse light as it is (on by default: it
                      evaluates each neighbor's light at the pixel's own normal, by the light's irradiance vector,
                      so normal-mapped shading survives the blur; decision 0091)
  --no-still-accumulation
                      The denoiser without still-scene accumulation (on by default: its histories grow past their
                      caps while the camera and the scene hold still; decision 0080)
  --still-accumulation-delay <frames>
                      Still frames in a row before the denoiser's still-scene accumulation starts, so the frames a
                      view takes to warm up leave its history (default 96, decision 0104)
  --no-resolve-still-accumulation
                      The final resolve without still-scene accumulation (on by default: on still frames its cap
                      grows and it skips clipping and the Karis weights; decisions 0088 and 0094)
  --resolve-still-delay <frames>
                      Frames since the scene last changed (or the history last restarted) before the resolve's
                      still-scene accumulation may start (default 96; decisions 0094 and 0132: the frames after a
                      change blend as moving ones while the image converges; a camera that stops starts it at once)
  --resolve-still-clip-delay <frames>
                      Frames since the scene last changed before still frames skip the resolve's clipping (default 16;
                      decision 0162: the clip only has to follow a sudden change)
  --no-resolve-replaced-search
                      The final resolve without its wider history search for pixels seen through curved mirrors (on
                      by default: one with no valid pixel in its 3 x 3 neighborhood takes the nearest within 3 pixels;
                      decisions 0132 and 0137)
  --no-resolve-replaced-box
                      The final resolve clips pixels seen through curved mirrors to the 3 x 3 neighborhood (on by
                      default: to the 5 x 5's; decisions 0132 and 0137)
  --no-resolve-curved-correction
                      The final resolve trusts the history of pixels seen through curved mirrors as any other's (on by
                      default: less as the curved mirrors' correction to their motion grows; decision 0133)
  --no-resolve-clip
                      The final resolve keeps its history unclipped by the neighborhood's color box (the UI's
                      "Variance clipping")
  --no-resolve-karis-weights
                      The final resolve blends moving frames without Karis's 1 / (1 + luminance) weights (on by
                      default; still frames go without them either way)
  --no-resolve-reactive
                      The final resolve treats the reactive mask's pixels (the camera's ray met a surface of
                      stochastic opacity) as any other's (on by default: they blend without the Karis weights,
                      which pulled a sheer curtain's layers toward the darker; decision 0191)
  --resolve-reactive-own-motion
                      The reactive mask's pixels take their history along their own motion, not the 3 x 3's nearest
                      surface's (off by default; M10 step 4, stage 2)
  --no-jitter         Primary rays through the pixel centers (on by default: jittered within their pixels, Halton
                      (2, 3) over 16 frames; M8 step 8)
  --no-resolve        Without the final resolve, the lit view's temporal antialiasing (on by default; M8 step 8c);
                      the UI switches its parts. --jitter and --resolve are still accepted, as the defaults
  --specular-lobe <fraction>
                      The spatial filter's specular lobe weight: each tap counts by its reflection's place in the
                      pixel's GGX lobe narrowed to this fraction of its alpha (default 0.2; 0: off; decision 0122)
  --spatial-filter-normal-power <p>
                      The spatial filter's normal stop: each tap counts by its shading normal's agreement with the
                      pixel's raised to p (default 128; 0: off); the UI's slider
  --spatial-filter-luminance-sigma <s>
                      The spatial filter's luminance stop: taps count less as their light differs from the pixel's
                      by more than s standard deviations (default 1, decision 0248; larger is looser); the
                      UI's slider
  --history-fix-frames <n>
                      The denoiser's history fix for histories shorter than n frames (default 4; 0: off; decision
                      0078)
  --no-history-fix-minification
                      The history fix's stride unchanged through convex mirrors (on by default: shrunk by how much
                      they minify the reflection, so it doesn't copy reflected highlights into a lattice; decision
                      0138)
  --anti-lag <sigmas> The denoiser's anti-lag box, in standard errors (default 0: off; decision 0079)
  --denoise-half-res-disk-scale <s>
                      At half-resolution indirect light, the spatial filter's disk reaches s times farther, its
                      smallest radius too (default 2: decisions 0146 and 0148)
  --denoise-disk-scale <s>
                      The same at full resolution (default 2; 1: as before decision 0248)
  --denoise-disk-scale-frames <n>
                      Frames of a pixel's history over which that scale grows from 1 (default 3; 0: whole at once)
  --history-fix-stride <pixels>
                      How far apart the history fix's taps are at a pixel without history, less with each frame it
                      gathers (default 3.5; 7 before decision 0248)
  --texture-lod-bias <mips>
                      With --jitter, the primary hit's texture LOD bias, 0 or less (sharper; default -1;
                      decisions 0090 and 0091)
  --denoise-motion-history <frames>
                      The denoiser's history cap while the camera moves, reached at 8 pixels of parallax a frame
                      (default 8; 0: off; decisions 0089 and 0167). Fixes the frames, in place of the seconds below
  --denoise-motion-seconds <s>
                      The same cap as a span of time, so the lag holds as the frame rate rises (default 0.4,
                      decisions 0106 and 0167): frames from the frame time in a window, from the recorded frame times
                      with --replay-path; headless without a path, the frames above
  --no-spatial-filter-symmetric-stop
                      The spatial filter's luminance stop from the center's variance alone (on by default, the
                      wider of the center's and the tap's; decision 0081)
  --no-spatial-filter-history-deviation
                      The spatial filter's luminance stop from this frame's variance alone (on by default: at least
                      the square of the pixel's history's distance from this frame's light around it, so a bright
                      sample a short history holds is blurred instead of kept as a lone bright pixel; decision 0156);
                      the UI's checkbox
)"
    R"(  --no-specular-lobe-history
                      The spatial filter's specular lobe weight at --specular-lobe's fraction whatever the history (on
                      by default: it widens toward 75% of the lobe as a pixel's specular history shortens; decision
                      0164); the UI's checkbox
  --no-specular-confidence-caps
                      Specular history shortened by the virtual read's trust every frame, under the roughness cap (on
                      by default: each read's frames capped by its confidence, the history following the read holding
                      more; decision 0165); the UI's checkbox
  --no-specular-history-clip
                      A virtual tap failing the normal test drops out (on by default, with the confidence caps: it
                      counts, and its share of the history is clipped to this frame's neighborhood box; decision
                      0166); the UI's checkbox
  --spatial-filter-iterations <n>
                      The denoiser's spatial filter's a-trous iterations, 0 (off) to 5 (default 3, the plan's);
                      the UI's slider
  --spatial-filter-kernel <atrous|disk>
                      The spatial filter's taps: 8 on a disk rotated each frame, its radius shrinking with each
                      pixel's history (default, decision 0145), or the a-trous
                      5 x 5; the UI's combo
  --fp32-direction-history
                      Keep the denoiser's direction history (normal detail's) in fp32 instead of half precision
                      (the default, decision 0149)
  --spatial-filter-feedback
                      Feed the spatial filter's first iteration back into the denoiser's histories (SVGF's; off by
                      default, decision 0058)
  --realtime-spp <n>  The real-time frame's samples per pixel, 1 (default) to 16: each displayed frame renders n
                      subframes at its camera and time, one path a pixel each through every estimator, and presents
                      the last (decision 0226); the frame costs about n times as much
  --indirect-bounces <n>
                      The real-time indirect path's bounce limit, 0 (no indirect light) to 63 (default 2, the plan's)
  --indirect-fixed-pixel
                      At half resolution, trace each 2 x 2 block's top-left pixel instead of one moving around the
                      block each frame (decision 0047)
  --no-radiance-cache The indirect path without the radiance cache (M7, decisions 0053 and 0054): with
                      --indirect-bounces 63 the unbiased mode; the cache-light and cache-occupancy views run it anyway
  --no-cache-termination
                      Train the cache but don't end the indirect path in it (decision 0054)
  --no-cache-jitter   Cache reads at each point's own cell, without the tent filter's jitter (cells then show as
                      squares in glossy reflections)
  --no-cache-jitter-geometric
                      The jitter in the shading frame's plane, not the geometric normal's (decision 0121): slower
                      (the bounce hits' normal maps are read), and 0.5% brighter in the Backrooms
  --no-cache-sharp-reflections
                      Let indirect paths end in the cache at surfaces seen in near-mirrors (on by default since
                      decision 0128: no path ends there; about 3 ms where metal fills a 1440p view)
  --no-cache-light-change-cut
                      Keep the cache's history near a light change instead of cutting it (decision 0055)
  --cache-termination-alpha <a>
                      End the indirect path in the cache early only at vertices at least this rough (GGX alpha, 0 to
                      1; default 0.3, decision 0054; 0 ends anywhere but at a near-mirror); the UI's slider
  --light-only-mis-alpha <a>
                      Path vertices glossier than this (GGX alpha, 0 to 1; decision 0126) find light-only
                      emitters with their BSDF ray too, MIS-weighted; 0, the default, leaves them to light samples
  --light-only-candidate-alpha <a>
                      Primary hits glossier than this (GGX alpha, 0 to 1) find light-only emitters with ReSTIR DI's
                      BSDF candidates too, MIS-weighted (default 0.2, decision 0232); 0 leaves them to light
                      candidates
  --lobe-pixel-footprint <k>
                      Past near-mirrors, each mirror's lobe widens by k times the reflected direction's range across
                      the pixel (geometric specular antialiasing, 0 to 4; default 1, decision 0233; 0: off), so the lobe filter
                      averages a crease's reflection over the pixel's footprint; moving frames only
  --cache-self-training <share>
                      The share of cache training paths that end in the cache, 0 to 1 (default 1, decision
                      0104; 0 traces every path in full, decision 0053); the UI's slider
  --cache-self-training-depth <d>
                      They end at a vertex drawn from 1 to d, 1 to 8 (default 2, decision 0104)
  --no-cache-coarse   The cache's reads without a coarser cell behind a noisy one (on by default, decision 0105);
                      the UI's checkbox
  --no-cache-coarse-thinning
                      The coarse cell keeps its training samples in the order they land up to the frame cap,
                      instead of a random subset (on by default, decision 0230)
  --cache-pixels-per-cell <p>
                      The cache's cell width as this many pixels' footprint at its distance (default 25, decision
                      0054); the UI's slider
  --cache-training-roulette <path|vertex|off>
                      Cache training's Russian roulette: on the throughput since the last vertex that writes a
                      cell (vertex, the default), the whole path's (path, pbrt-v4's), or none (decision 0204)
  --cache-training-tile <n>
                      One cache training path per n x n pixel tile, 2 to 8 (default 5, decision 0053); the UI's slider
  --cache-clamp       The cache with its per-sample clamp at 1024 times display white (off by default: it follows the
                      exposure, so in a dark view it cut the light from bright areas; decision 0072)
  --no-cache-training-boost
                      No second training path per tile where the reprojection found no history (decision 0053)
  --no-cache-training-random-view
                      Training paths leave their primary hit toward the camera, not a cosine-distributed direction
                      (decision 0161)
  --size <WxH>        Render headless frames at this size (default 1280x720); windows use their own size
  --render-height <n> In a window, render frames n pixels tall (the width from the window's aspect ratio) and scale
                      them to the window, linearly filtered: no upscaler (decision 0213); 0, the default, is native
  --spp <n>           Stop the reference's accumulation at n samples per pixel (default and most 65536)
  --reference-exr <f> Save the reference's means after the last frame as the float32 EXR file f (the total, and
                      emission, direct and indirect layers), with a sidecar f.json; needs --reference and --frames
  --environment <v>   Light the reference with a uniform gray debug environment of v (stored units, 1.0 is
                      100 cd/m²) reached by escaping rays (default: off)
  --light-selection <alias|bvh>
                      How the reference's light sampling chooses an emitter: the light BVH (default, M5) or the
                      power alias table (M4), for comparisons; the UI has the same switch
  --triangle-sampling <area|solid-angle>
                      How the reference's light sampling picks a point on the chosen triangle: uniform in solid
                      angle (default, M5) or in area (M4), for comparisons; the UI has the same switch
  --light-group <name=r,g,b>
                      Set the light group `name` (the lightGroup property of its lamps' Blender objects) to the
                      multiplier (r, g, b), or to v for name=v: 0 switches it off; repeat for several groups. The UI
                      has a dimmer and a color per group
  --validation-bsdf   Render the reference with Mitsuba 3's conductor model (separable masking, no energy
                      compensation), for cross-validation only (decision 0017)
  --animation <clip>  Play this animation clip of the scene, by name or index (default: none, the rest pose)
  --time <seconds>    Hold the animation at this time instead of playing it (for repeatable screenshots)
  --time-step <seconds>
                      Advance the animation by this much each frame, whatever the frame took, from --time or 0 (for
                      repeatable frames in motion)
  --frames <n>        Exit after n frames
  --pipeline-threads <n>
                      Build the pipelines at startup on n threads (default 0: one per hardware thread, up to 8)
  --no-validation     Disable the Vulkan validation layers (on by default when the Vulkan SDK's layer is
                      installed; without it the run goes on without validation and says so; a release download has
                      them off without --validation)
  --validation        Require the validation layers: fail if they aren't installed (tests, bug reports)
  --gpu-av            Add the validation layer's GPU-assisted validation (buffer device address and descriptor
                      bounds, shared memory races); several times slower, for audits
  --poison-unwritten  Fill every resource that holds nothing this frame with NaN before its first use, so a pass
                      reading pixels nothing wrote fails the NaN checks on any GPU (debug, decision 0229)
  --shader-debug-info Compile the shaders with debug info, for RenderDoc's and Nsight's source views and the source
                      lines of validation reports; a cold start then takes many minutes
  --check-addresses   With --sync precise, read every dispatch's params for device addresses of buffers its pass
                      doesn't declare, and log each one no barrier orders against the frame's declared writes of
                      that buffer, for checking against the pass's shader (a debug audit)
  --no-memory-check   Skip the video memory check before each real-time frame, and so its step-down when the
                      frame wouldn't fit the GPU's memory budget (decision 0231)
  --memory-budget <MiB>
                      Treat the GPU's memory budget as at most this many MiB, to try a smaller card's step-down
                      (debug, decision 0231)
  --exercise-resize   Resize the window during the run, so swapchain recreation runs under validation (tests)
  --fullscreen        Start fullscreen, exclusive where the driver grants it; F12 or the status window toggles it
  --walk              Start walking (the pogo player controller) instead of with the free camera; V toggles them
  --no-head-bob       Walk without the head-bob (the status window toggles it)
  --exercise-packages Unload the last --scene package during the run and load it again (tests)
  --exercise-every <n>
                      Repeat --exercise-resize (between two sizes) and --exercise-packages every n frames, for leak
                      and growth runs: memory sampled over a long run should settle
  --sync <mode>       Render graph barriers: conservative (the default) or precise
  --timings-csv <f>   Write every frame's per-pass GPU times and declared bytes to the CSV file f
  --pipeline-stats <f>
                      Write what the driver reports of each pipeline (registers, instructions) to the text file f
  --test-abort        Fail an assertion at startup (tests that failures exit instead of opening a dialog)
  --help              Show this message

The exit code is nonzero if startup fails, any validation message is reported, or (in debug builds) a lighting
pass produces a NaN or Inf pixel.)";

// 1080p, so a windowed run is an easy benchmark there; the target stays native 1440p at 60 fps.
constexpr int kWindowWidth = 1920;
constexpr int kWindowHeight = 1080;
constexpr uint32_t kResizeFrame = 2;
// --exercise-packages: the last package leaves at the first frame and comes back at the second.
constexpr uint32_t kUnloadFrame = 2;
constexpr uint32_t kReloadFrame = 4;
// --exercise-every's shortest period: the frames above, and a couple to render the package back in.
constexpr uint32_t kExerciseMinimumPeriod = 8;
constexpr int kResizedWidth = 1280;
constexpr int kResizedHeight = 720;
// The most temporal reuse's history limits take, in multiples of the candidates' M.
constexpr uint32_t kMaxHistoryLimit = 64;
// How many shader files hot reload checks a frame (rhi::PipelineLibrary::pollChanged), in turn: the Backrooms' variants
// share 98, so an edit is seen within 25 frames, for about 0.3 ms of CPU a frame that overlaps the GPU's work.
constexpr uint32_t kShaderPollFiles = 4;

// Ordered by alignment, largest first (clang-analyzer's padding check).
struct Options {
    std::vector<std::filesystem::path> scenes;               // packages, in the order they join the scene
    bool testPattern = false;                                // no scene in a window: the test pattern
    std::vector<std::pair<std::string, float3>> lightGroups; // --light-group, in order
    std::optional<std::filesystem::path> timingsCsv;
    std::optional<std::filesystem::path> pipelineStats;
    std::optional<std::filesystem::path> screenshot;
    uint32_t screenshotFrames = 1;                   // the last n frames go to --screenshot, numbered when n > 1
    uint32_t seed = 0;                               // mixed into the real-time mode's random numbers
    std::optional<std::filesystem::path> replayPath; // a recorded camera path to drive the camera by (decision 0095)
    bool replayLength = false;                       // run the replayed path's length (no --frames given)
    std::string commandLine;                         // recorded with a camera path, for its settings
    std::optional<std::filesystem::path> referenceExr;
    std::optional<std::string> animation; // a clip name or index, resolved once the scene is loaded
    uint32_t frameLimit = 0;              // 0 runs until the window closes
    uint32_t pipelineThreads = 0;         // threads building the pipelines at startup; 0: the renderer's default
    float ev100 = renderer::kNeutralEv100;
    float exposureCompensation = renderer::PostSettings{}.compensation;
    uint32_t lightCandidates = renderer::RealtimeSettings{}.lightCandidates;
    uint32_t lightGridSlots = 256;
    float lightGridJitter = 4.0F;
    bool lightGridCoherentPicks = true;
    bool bsdfCandidate = true;
    uint32_t lightChangeHistoryLimit = 0;
    uint32_t movingLightHistoryLimit = 1;
    uint32_t spatialNeighbors = renderer::RealtimeSettings{}.spatialNeighbors;
    uint32_t spatialNeighborsLongHistory = renderer::RealtimeSettings{}.spatialNeighborsLongHistory;
    uint32_t spatialNeighborsSettled = 1;
    uint32_t spatialLongHistory = 20;
    float terminatorCutoff = 0.3F;
    float emitterPieceSize = 1.0F; // meters; 0 keeps emissive triangles whole (decision 0065)
    uint32_t indirectBounces = 2;
    uint32_t samplesPerPixel = 1; // the real-time frame's, as subframes (decision 0226)
    uint32_t sampleLimit = renderer::kReferenceMaxSamples;
    float environment = 0.0F;
    VkExtent2D headlessSize{.width = 1280, .height = 720};
    uint32_t renderHeight = 0; // --render-height: the window's frame at this height, scaled to the window (0: native)
    std::optional<float> time;
    std::optional<float> timeStep;
    std::optional<std::array<float, 4>> cameraMotion; // per frame: x, y, z in meters and yaw in degrees
    std::optional<uint32_t> cameraMotionFrames;       // frames the motion lasts before the camera holds still
    uint32_t cameraMotionStart = 0;                   // still frames before the motion starts
    std::optional<std::array<float, 5>> camera;       // x, y, z, yaw and pitch in degrees
    graph::SyncMode syncMode = graph::SyncMode::Conservative;
    renderer::DebugView view = renderer::DebugView::Albedo;
    renderer::RealtimeView realtimeView = renderer::RealtimeView::Lit;
    renderer::TriangleSampling restirTriangleSampling = renderer::TriangleSampling::Area;
    uint32_t restirMutations = renderer::RealtimeSettings{}.restirMutations;
    uint32_t restirGiNeighbors = renderer::RealtimeSettings{}.restirGiSpatialNeighbors;
    uint32_t restirGiHistory = renderer::RealtimeSettings{}.restirGiHistoryLimit;
    uint32_t restirGiMotionHistory = renderer::RealtimeSettings{}.restirGiMotionHistoryLimit;
    float restirGiBoilingFilter = renderer::RealtimeSettings{}.restirGiBoilingFilter;
    float replaceMaxAlpha = renderer::RealtimeSettings{}.replaceMaxAlpha;
    uint32_t restirGiMutations = renderer::RealtimeSettings{}.restirGiMutations;
    float restirGiRoughAlpha = renderer::RealtimeSettings{}.restirGiRoughAlpha;
    float restirGiJacobianLimit = renderer::RealtimeSettings{}.restirGiJacobianLimit;
    float restirGiReconnectionDistance = renderer::RealtimeSettings{}.restirGiReconnectionDistance;
    float layerListLimit = renderer::RealtimeSettings{}.layerListLimit;
    bool restirGiRoughReceivers = renderer::RealtimeSettings{}.restirGiRoughReceivers;
    bool restirGi = renderer::RealtimeSettings{}.restirGi;
    bool restirGiTemporal = true;
    renderer::BiasCorrection biasCorrection = renderer::BiasCorrection::RayTraced;
    renderer::BiasCorrection spatialBiasCorrection = renderer::BiasCorrection::RayTraced;
    renderer::Checkerboard checkerboard = renderer::RealtimeSettings{}.checkerboard;
    renderer::Sampling sampling = renderer::Sampling::Sobol;
    renderer::LightSelection lightSelection = renderer::LightSelection::Bvh;
    renderer::TriangleSampling triangleSampling = renderer::TriangleSampling::SolidAngle;
    renderer::ToneMapper toneMapper = renderer::ToneMapper::Gt7;
    renderer::ExposureKey exposureKey = renderer::PostSettings{}.key;
    bool manualExposure = false; // --ev100 given
    bool headless = false;
    bool validation = !kStandaloneBuild; // a release download runs at full speed on a PC with the SDK
    bool validationRequired = false;     // --validation: fail without the layer instead of running without it
    bool gpuAssistedValidation = false;
    bool poisonUnwritten = false; // --poison-unwritten: graph::RenderGraph::setPoison
    bool shaderDebugInfo = false; // --shader-debug-info
    bool checkAddresses = false;  // --check-addresses: graph::RenderGraph::setCheckAddresses
    bool memoryCheck = true;      // --no-memory-check: renderer::Renderer::setMemoryGuard
    uint32_t memoryBudgetMiB = 0; // --memory-budget: renderer::MemoryGuard::budgetLimit; 0 is the driver's
    bool exerciseResize = false;
    bool exercisePackages = false;
    uint32_t exerciseEvery = 0; // repeat the exercises with this period in frames; 0 runs them once
    bool showHelp = false;
    bool reference = false;
    bool prototype = false;
    bool realtime = false;
    uint32_t nearMirrorBsdfCandidates = renderer::RealtimeSettings{}.nearMirrorBsdfCandidates;
    bool nearMirrorTemporalReuse = true;
    bool lightGrid = true;
    bool lightGuide = true;
    bool lightGuideTarget = true;
    float lightGuideShare = renderer::RealtimeSettings{}.lightGuideShare;
    bool temporalReuse = true;
    bool spatialReuse = true;
    bool visibilityReuse = true;
    renderer::HistorySelection historySelection = renderer::HistorySelection::Stochastic;
    renderer::TrainingRoulette trainingRoulette = renderer::RealtimeSettings{}.trainingRoulette;
    bool terminatorOffset = true;
    bool primaryTextureFiltering = true;
    bool primarySurfaceReplacement = renderer::RealtimeSettings{}.primarySurfaceReplacement;
    bool lobeFilter = renderer::RealtimeSettings{}.lobeFilter;
    bool lobeFilterFacets = renderer::RealtimeSettings{}.lobeFilterFacets;
    bool materialMirrors = renderer::RealtimeSettings{}.materialMirrors;
    bool storedMetalMirrors = renderer::RealtimeSettings{}.storedMetalMirrors;
    bool partlyMirrorReplacement = renderer::RealtimeSettings{}.partlyMirrorReplacement;
    bool vertexCurvature = renderer::RealtimeSettings{}.vertexCurvature;
    bool lobeFilterFoldBound = renderer::RealtimeSettings{}.lobeFilterFoldBound;
    bool glassReplacement = renderer::RealtimeSettings{}.glassReplacement;
    bool glassInMirrors = renderer::RealtimeSettings{}.glassInMirrors;
    bool glassReflections = renderer::RealtimeSettings{}.glassReflections;
    bool glassInnerReflections = renderer::RealtimeSettings{}.glassInnerReflections;
    bool glassLayerHistory = renderer::RealtimeSettings{}.glassLayerHistory;
    bool glassLayerFacetKeys = renderer::RealtimeSettings{}.glassLayerFacetKeys; // decision 0241
    bool glassLayerCurvedHistory = renderer::RealtimeSettings{}.glassLayerCurvedHistory;
    bool coatReflections = renderer::RealtimeSettings{}.coatReflections; // decision 0238
    bool glassFrontPath = renderer::RealtimeSettings{}.glassFrontPath;
    bool glassTreeReceiveOnly = renderer::RealtimeSettings{}.glassTreeReceiveOnly;
    int glassGatherCandidates = static_cast<int>(renderer::RealtimeSettings{}.glassGatherCandidates);
    bool sceneVariants = renderer::RealtimeSettings{}.sceneVariants;
    bool dispersionBands = renderer::RealtimeSettings{}.dispersionBands;
    bool dispersionSlabs = renderer::RealtimeSettings{}.dispersionSlabs;
    bool dispersionPixelJitter = renderer::RealtimeSettings{}.dispersionPixelJitter;
    bool mirrorNee = renderer::RealtimeSettings{}.mirrorNee;
    bool curvedMirrorSearch = renderer::RealtimeSettings{}.curvedMirrorSearch;
    uint32_t diReuseOrder = static_cast<uint32_t>(renderer::RealtimeSettings{}.diReuseOrder);
    bool cacheTrainingDispersion = renderer::RealtimeSettings{}.cacheTrainingDispersion;
    bool pathDispersion = renderer::RealtimeSettings{}.pathDispersion;
    bool glossyPathDispersion = renderer::RealtimeSettings{}.glossyPathDispersion;
    bool broadPathDispersion = renderer::RealtimeSettings{}.broadPathDispersion;
    bool leftoverDispersion = renderer::RealtimeSettings{}.leftoverDispersion;
    bool causticMnee = renderer::RealtimeSettings{}.causticMnee;
    bool causticLightOnly = renderer::RealtimeSettings{}.causticLightOnly;
    bool causticCache = renderer::RealtimeSettings{}.causticCache;
    bool causticCachePaths = renderer::RealtimeSettings{}.causticCachePaths;
    bool cacheJitter = true;          // --no-cache-jitter clears it
    bool cacheJitterGeometric = true; // --no-cache-jitter-geometric clears it (decision 0121)
    float glassReflectionLimit = renderer::RealtimeSettings{}.glassReflectionLimit;
    float glassLayerFireflyScale = renderer::RealtimeSettings{}.glassLayerFireflyScale;
    float glassLayerCurvedFirefly = renderer::RealtimeSettings{}.glassLayerCurvedFirefly;
    uint32_t glassLayerFilterSteps = renderer::RealtimeSettings{}.glassLayerFilterSteps;
    int glassLayerFireflyHistoryFrames = static_cast<int>(renderer::RealtimeSettings{}.glassLayerFireflyHistoryFrames);
    int glassTreeCandidates = static_cast<int>(renderer::RealtimeSettings{}.glassTreeCandidates);
    float causticReach = renderer::RealtimeSettings{}.causticReach;
    bool historyFixMinification = renderer::RealtimeSettings{}.historyFixMinification;
    bool replacementGlow = renderer::RealtimeSettings{}.replacementGlow;
    bool specularAntialiasing = renderer::RealtimeSettings{}.specularAntialiasing;
    bool curvedMirrorMotion = renderer::RealtimeSettings{}.curvedMirrorMotion;
    float primaryTextureLodBias = renderer::RealtimeSettings{}.primaryTextureLodBias;
    bool fullResolutionIndirect = true; // decision 0058
    bool indirectFixedPixel = false;
    bool denoise = true; // M8 step 4
    bool temporalAccumulation = true;
    bool fireflyClamp = true;
    bool fireflyClampNearMirrors = renderer::RealtimeSettings{}.fireflyClampNearMirrors;
    bool fireflyClampBlockRing = renderer::RealtimeSettings{}.fireflyClampBlockRing;
    bool fireflyClampCurvedMax = renderer::RealtimeSettings{}.fireflyClampCurvedMax;
    bool denoiseCurvedStillHistory = renderer::RealtimeSettings{}.denoiseCurvedStillHistory;
    float fireflyClampRepayFrames = renderer::RealtimeSettings{}.fireflyClampRepayFrames;
    float denoiseSpecularLobe = renderer::RealtimeSettings{}.denoiseSpecularLobe; // decision 0122
    float fireflyLimit = renderer::RealtimeSettings{}.fireflyLimit;
    float adaptiveFireflyScale = renderer::RealtimeSettings{}.adaptiveFireflyScale;
    uint32_t spatialFilterIterations = renderer::RealtimeSettings{}.spatialFilterIterations;
    float spatialFilterNormalPower = renderer::RealtimeSettings{}.spatialFilterNormalPower;
    float spatialFilterLuminanceSigma = renderer::RealtimeSettings{}.spatialFilterLuminanceSigma;
    bool spatialFilterFeedback = false;
    bool spatialFilterSymmetricStop = renderer::RealtimeSettings{}.spatialFilterSymmetricStop;
    bool spatialFilterHistoryDeviation = renderer::RealtimeSettings{}.spatialFilterHistoryDeviation; // decision 0156
    bool denoiseSpecularLobeHistory = renderer::RealtimeSettings{}.denoiseSpecularLobeHistory;       // decision 0164
    bool specularConfidenceCaps = renderer::RealtimeSettings{}.specularConfidenceCaps;               // decision 0165
    bool specularHistoryClip = renderer::RealtimeSettings{}.specularHistoryClip;                     // decision 0166
    bool historyConfidence = renderer::RealtimeSettings{}.historyConfidence;
    uint32_t historyFixFrames = renderer::RealtimeSettings{}.historyFixFrames;
    float antiLagSigmas = renderer::RealtimeSettings{}.antiLagSigmas;
    float denoiseHalfResDiskScale = renderer::RealtimeSettings{}.denoiseHalfResDiskScale;
    float denoiseDiskScale = renderer::RealtimeSettings{}.denoiseDiskScale;
    float denoiseDiskScaleFrames = renderer::RealtimeSettings{}.denoiseDiskScaleFrames;
    float historyFixStride = renderer::RealtimeSettings{}.historyFixStride;
    int denoiseMotionHistory = static_cast<int>(renderer::RealtimeSettings{}.denoiseMotionHistory);
    float denoiseMotionSeconds = 0.4F; // decision 0167 (0.2 in decision 0106); 0 keeps the frames above
    // The delays together and the switches after them, so no switch leaves a hole before a delay.
    uint32_t stillAccumulationDelay = renderer::RealtimeSettings{}.stillAccumulationDelay;
    uint32_t resolveStillDelay = renderer::RealtimeSettings{}.resolveStillDelay;
    uint32_t resolveStillClipDelay = renderer::RealtimeSettings{}.resolveStillClipDelay; // decision 0162
    bool stillAccumulation = renderer::RealtimeSettings{}.stillAccumulation;
    bool resolveStillAccumulation = renderer::RealtimeSettings{}.resolveStillAccumulation;
    bool resolveReplacedSearch = renderer::RealtimeSettings{}.resolveReplacedSearch;     // decision 0132
    bool resolveReplacedBox = renderer::RealtimeSettings{}.resolveReplacedBox;           // decision 0132
    bool resolveCurvedCorrection = renderer::RealtimeSettings{}.resolveCurvedCorrection; // decision 0133
    bool resolveClip = renderer::RealtimeSettings{}.resolveClip;
    bool resolveKarisWeights = renderer::RealtimeSettings{}.resolveKarisWeights;
    bool resolveReactive = renderer::RealtimeSettings{}.resolveReactive; // decision 0191
    bool resolveReactiveOwnMotion = renderer::RealtimeSettings{}.resolveReactiveOwnMotion;
    bool jitter = renderer::RealtimeSettings{}.jitter;
    bool primaryNormalMapFiltering = renderer::RealtimeSettings{}.primaryNormalMapFiltering;
    bool normalMapSpread = renderer::RealtimeSettings{}.normalMapSpread;
    bool motionAdaptiveLodBias = renderer::RealtimeSettings{}.motionAdaptiveLodBias;
    bool pathTextureCones = renderer::RealtimeSettings{}.pathTextureCones;
    bool resolve = renderer::RealtimeSettings{}.resolve;
    bool specularVirtualMotion = renderer::RealtimeSettings{}.specularVirtualMotion;
    bool specularCurvedVirtualMotion = renderer::RealtimeSettings{}.specularCurvedVirtualMotion;
    bool specularVirtualConfidence = renderer::RealtimeSettings{}.specularVirtualConfidence;
    renderer::VirtualRoughness specularVirtualRoughness = renderer::RealtimeSettings{}.specularVirtualRoughness;
    bool footprintQuality = renderer::RealtimeSettings{}.footprintQuality;
    bool denoiseNormalDetail = renderer::RealtimeSettings{}.denoiseNormalDetail;
    bool denoiseHalfDirectionHistory = renderer::RealtimeSettings{}.denoiseHalfDirectionHistory;
    bool radianceCache = renderer::RealtimeSettings{}.radianceCache;
    bool cacheClamp = renderer::RealtimeSettings{}.cacheClamp;
    bool cacheTrainingBoost = true;
    bool cacheTrainingRandomView = renderer::RealtimeSettings{}.cacheTrainingRandomView; // decision 0161
    bool cacheTermination = true;
    bool cacheSharpReflections = renderer::RealtimeSettings{}.cacheSharpReflections; // decisions 0115 and 0128
    float cacheTerminationAlpha = renderer::RealtimeSettings{}.cacheTerminationAlpha;
    float lightOnlyMisAlpha = renderer::RealtimeSettings{}.lightOnlyMisAlpha; // decision 0126
    float lightOnlyCandidateAlpha = renderer::RealtimeSettings{}.lightOnlyCandidateAlpha;
    float lobePixelFootprint = renderer::RealtimeSettings{}.lobePixelFootprint;
    uint32_t glowMaxSide = renderer::RealtimeSettings{}.glowMaxSide;
    float cacheSelfTraining = renderer::RealtimeSettings{}.cacheSelfTraining;
    uint32_t cacheSelfTrainingDepth = renderer::RealtimeSettings{}.cacheSelfTrainingDepth;
    bool cacheCoarse = renderer::RealtimeSettings{}.cacheCoarse;
    bool cacheCoarseThinning = renderer::RealtimeSettings{}.cacheCoarseThinning; // decision 0230
    bool cacheLightChangeCut = true;
    bool normalMapGrazingMip0 = renderer::RealtimeSettings{}.normalMapGrazingMip0; // here for the padding
    float cachePixelsPerCell = renderer::RealtimeSettings{}.cachePixelsPerCell;
    uint32_t cacheTrainingTile = renderer::RealtimeSettings{}.cacheTrainingTile;
    bool validationBsdf = false;
    bool testAbort = false;
    bool walk = false;       // --walk
    bool headBob = true;     // --no-head-bob clears it
    bool fullscreen = false; // --fullscreen
    // Last, where the struct's tail padding has room.
    bool restirGiHalfResolutionReuse = renderer::RealtimeSettings{}.restirGiHalfResolutionReuse;
    renderer::FilterKernel spatialFilterKernel = renderer::RealtimeSettings{}.spatialFilterKernel;
};

// The frame within the exercises' cycle: the run's frame, or its place in each --exercise-every period.
uint32_t exercisePhase(const Options& options, uint32_t iteration) {
    return options.exerciseEvery == 0 ? iteration : iteration % options.exerciseEvery;
}

// Which clip plays, where, and how fast; the UI and the command line change it, and every frame passes it to the
// scene as an AnimationState.
struct Playback {
    uint32_t clip = scene::kNone;
    float time = 0.0F;
    float speed = 1.0F;
    bool playing = true;

    // Advances by a frame and loops at the clip's end.
    void advance(float seconds, std::span<const scene::Animation> clips) {
        if (clip >= clips.size() || !playing) {
            return;
        }
        const float duration = scene::animationDuration(clips[clip]);
        time = duration > 0.0F ? std::fmod(time + (seconds * speed), duration) : 0.0F;
        if (time < 0.0F) {
            time += duration;
        }
    }
};

// A package path as the user gave it, or a bare name ("sponza", "sponza.vcscene") for a package the build cooked.
std::filesystem::path resolvePackagePath(const std::filesystem::path& given) {
    if (std::filesystem::exists(given) || given.has_parent_path()) {
        return given;
    }
    std::filesystem::path cooked = locateData().scenes / given;
    if (!cooked.has_extension()) {
        cooked += ".vcscene";
    }
    return cooked;
}

// The packages the build cooked, by name, for the scene panel's list.
std::vector<std::string> cookedPackageNames() {
    std::vector<std::string> names;
    std::error_code error;
    for (const auto& entry : std::filesystem::directory_iterator(locateData().scenes, error)) {
        if (entry.path().extension() == ".vcscene") {
            names.push_back(entry.path().stem().string());
        }
    }
    std::ranges::sort(names);
    return names;
}

// The scene's packages in the UI, and what the user asked to change: applied between frames.
struct PackageControls {
    std::optional<std::string> load; // a .vcscene path to add
    std::optional<scene::PackageId> unload;
    std::string error;             // the last request's failure, shown under the list
    scene::PackageId animated;     // the package playback drives
    float emitterPieceSize = 0.0F; // every package's, from --emitter-piece-size
};

// The light groups' dimmers and colors in the UI (plan: Light groups): a group's multiplier is its color times its
// dimmer. What the user changes applies between frames.
struct LightGroupControls {
    struct Group {
        float3 color{1.0F, 1.0F, 1.0F};
        float dimmer = 1.0F;
    };
    std::map<std::string, Group, std::less<>> groups; // by name, filled from the scene's multipliers when first shown
    std::vector<std::pair<std::string, float3>> requests;
};

void applyLightGroupRequests(scene::GpuScene& scene, LightGroupControls& controls) {
    for (const auto& [name, multiplier] : controls.requests) {
        if (auto set = scene.setLightGroup(name, multiplier); !set) {
            log::warning("{}", set.error().message);
        }
    }
    controls.requests.clear();
}

// Adds or removes what `controls` asks for. A failed load is reported in the UI, never fatal.
void applyPackageRequests(scene::GpuScene& scene, PackageControls& controls, Playback& playback, WalkMode* walk) {
    if (controls.unload) {
        const std::string name = scene.contains(*controls.unload) ? scene.name(*controls.unload) : std::string();
        if (scene.removePackage(*controls.unload)) {
            log::info("unloaded package {}", name);
            if (walk != nullptr) {
                walk->removePackage(*controls.unload);
            }
        }
        controls.unload.reset();
    }
    if (controls.load) {
        const std::filesystem::path path = resolvePackagePath(*controls.load);
        controls.load.reset();
        auto package = scene::readPackageFile(path);
        auto added = package ? scene.addPackage(*package, {.name = path.stem().string(),
                                                           .emitterPieceSize = controls.emitterPieceSize})
                             : Result<scene::PackageId>(std::unexpected(package.error()));
        if (added) {
            controls.error.clear();
            log::info("loaded package {}", path.string());
            if (walk != nullptr) {
                walk->addPackage(*added, *package);
            }
            if (!scene.contains(controls.animated) && !package->animations.empty()) {
                controls.animated = *added;
            }
        } else {
            controls.error = std::format("{}: {}", path.string(), added.error().message);
            log::warning("{}", controls.error);
        }
    }
    if (!scene.contains(controls.animated)) {
        controls.animated = {};
        playback = {};
    }
}

// The packages' paths for the reference's sidecar.
std::string joinPaths(std::span<const std::filesystem::path> paths) {
    std::string joined;
    for (const std::filesystem::path& path : paths) {
        joined += (joined.empty() ? "" : " + ") + path.string();
    }
    return joined;
}

// The reference mode's controls.
struct ReferenceControls {
    bool enabled = false;
    bool prototype = false; // the timing prototype instead of a debug view (when the reference is off)
    bool realtime = false;  // the real-time frame instead of a debug view (when the others are off)
    renderer::RealtimeView realtimeView = renderer::RealtimeView::Lit;
    int lightCandidates = static_cast<int>(renderer::RealtimeSettings{}.lightCandidates); // decision 0030
    bool bsdfCandidate = true;
    // decisions 0128 and 0129; beside bsdfCandidate, in the gap before the next int
    renderer::VirtualRoughness specularVirtualRoughness = renderer::RealtimeSettings{}.specularVirtualRoughness;
    int nearMirrorBsdfCandidates = 3; // decision 0049
    bool nearMirrorTemporalReuse = true;
    bool lightGrid = true;  // light candidates from the light grid
    bool lightGuide = true; // the light grid's cells learn which emitters they see
    // Decision 0224, in the gap before the float (the struct's padding: clang-analyzer's Padding check).
    bool glassLayerCurvedHistory = renderer::RealtimeSettings{}.glassLayerCurvedHistory;
    float lightGuideShare = 0.5F; // of each cell's slots, drawn from the guide
    bool lightGuideTarget = true; // 7a resamples by the guide's visibility too
    bool restirGi = true;         // decision 0077
    bool restirGiTemporal = true;
    int lightGridSlots = 256;           // decision 0036
    float lightGridJitter = 4.0F;       // cells (decision 0036)
    bool lightGridCoherentPicks = true; // a warp's lanes take neighboring slots (M9 Phase D, stage 1c)
    renderer::TriangleSampling restirTriangleSampling = renderer::TriangleSampling::Area;
    bool temporalReuse = true;
    // Decision 0225, in the gap before the int (the struct's padding).
    bool leftoverDispersion = renderer::RealtimeSettings{}.leftoverDispersion;
    int historyLimit = 20;           // times the candidates' M (Bitterli et al. 2020)
    int lightChangeHistoryLimit = 0; // decision 0040
    int movingLightHistoryLimit = 1;
    int restirMutations = 1; // MCMC mutations of the final sample (decision 0067)
    int restirGiNeighbors = static_cast<int>(renderer::RealtimeSettings{}.restirGiSpatialNeighbors); // 0: off
    int restirGiHistory = static_cast<int>(renderer::RealtimeSettings{}.restirGiHistoryLimit);       // decision 0073
    int restirGiMotionHistory = static_cast<int>(renderer::RealtimeSettings{}.restirGiMotionHistoryLimit); // 0227
    float restirGiBoilingFilter = 0.0F; // RTXDI's boiling filter on GI (0: off)
    int restirGiMutations = 0;          // MCMC mutations of cache-ended GI samples
    float restirGiRoughAlpha = 0.3F;    // decision 0070
    float restirGiJacobianLimit = renderer::RealtimeSettings{}.restirGiJacobianLimit;
    float restirGiReconnectionDistance = renderer::RealtimeSettings{}.restirGiReconnectionDistance;
    bool restirGiRoughReceivers = renderer::RealtimeSettings{}.restirGiRoughReceivers;
    bool coatReflections = renderer::RealtimeSettings{}.coatReflections; // decision 0238
    int spatialFilterIterations = static_cast<int>(renderer::RealtimeSettings{}.spatialFilterIterations); // M8 step 5
    float spatialFilterNormalPower = renderer::RealtimeSettings{}.spatialFilterNormalPower;
    float spatialFilterLuminanceSigma = renderer::RealtimeSettings{}.spatialFilterLuminanceSigma;
    renderer::BiasCorrection biasCorrection = renderer::BiasCorrection::RayTraced; // decision 0034
    bool spatialReuse = true;
    int spatialNeighbors = static_cast<int>(renderer::RealtimeSettings{}.spatialNeighbors); // short history
    int spatialNeighborsLongHistory = static_cast<int>(renderer::RealtimeSettings{}.spatialNeighborsLongHistory);
    int spatialNeighborsSettled = 1;
    int spatialLongHistory = 20; // frames
    float spatialRadius = 30.0F; // pixels
    renderer::BiasCorrection spatialBiasCorrection = renderer::BiasCorrection::RayTraced;
    renderer::Checkerboard checkerboard = renderer::RealtimeSettings{}.checkerboard;      // decision 0148
    bool visibilityReuse = true;                                                          // Bitterli et al. 2020, §5
    renderer::Sampling sampling = renderer::Sampling::Sobol;                              // M6 step 11
    renderer::HistorySelection historySelection = renderer::HistorySelection::Stochastic; // M6 step 12
    renderer::TrainingRoulette trainingRoulette = renderer::RealtimeSettings{}.trainingRoulette; // decision 0204
    bool terminatorOffset = true;                                                                // decision 0028
    // In terminatorOffset's padding.
    bool primaryNormalMapFiltering = renderer::RealtimeSettings{}.primaryNormalMapFiltering; // M9 phase D
    bool normalMapSpread = renderer::RealtimeSettings{}.normalMapSpread;                     // M10 step 1
    bool normalMapGrazingMip0 = renderer::RealtimeSettings{}.normalMapGrazingMip0;           // decision 0244
    bool motionAdaptiveLodBias = renderer::RealtimeSettings{}.motionAdaptiveLodBias;         // decision 0141
    bool pathTextureCones = renderer::RealtimeSettings{}.pathTextureCones;                   // decision 0142
    float terminatorCutoff = 0.3F;                                                           // decision 0038
    float primaryTextureLodBias = renderer::RealtimeSettings{}.primaryTextureLodBias;        // decision 0090
    float replaceMaxAlpha = renderer::RealtimeSettings{}.replaceMaxAlpha;                    // the metal plan's stage 1
    bool primaryTextureFiltering = true;                                                     // M7 step 9
    bool primarySurfaceReplacement = renderer::RealtimeSettings{}.primarySurfaceReplacement; // M8 step 9
    bool lobeFilter = renderer::RealtimeSettings{}.lobeFilter;                               // decision 0130
    bool replacementGlow = renderer::RealtimeSettings{}.replacementGlow;                     // decision 0130
    bool specularAntialiasing = renderer::RealtimeSettings{}.specularAntialiasing;           // decision 0130
    bool curvedMirrorMotion = renderer::RealtimeSettings{}.curvedMirrorMotion;               // metal plan, stage 4
    bool curvedMirrorSearch = renderer::RealtimeSettings{}.curvedMirrorSearch;
    bool fullResolutionIndirect = true; // decision 0058: full resolution by default
    bool indirectFixedPixel = false;    // decision 0047: the traced pixel moves around its block
    int indirectBounces = 2;            // the plan's
    int samplesPerPixel = 1;            // decision 0226: subframes a displayed frame
    bool radianceCache = true;          // decisions 0053 and 0054
    bool cacheTermination = true;       // decision 0054
    bool cacheSharpReflections = renderer::RealtimeSettings{}.cacheSharpReflections; // decisions 0115 and 0128
    bool cacheJitter = true;
    bool cacheJitterGeometric = true;                                                 // decision 0121
    float cacheTerminationAlpha = renderer::RealtimeSettings{}.cacheTerminationAlpha; // decision 0054
    float lightOnlyMisAlpha = renderer::RealtimeSettings{}.lightOnlyMisAlpha;         // decision 0126
    float lightOnlyCandidateAlpha = renderer::RealtimeSettings{}.lightOnlyCandidateAlpha;
    float lobePixelFootprint = renderer::RealtimeSettings{}.lobePixelFootprint;
    int glowMaxSide = static_cast<int>(renderer::RealtimeSettings{}.glowMaxSide);
    float cacheSelfTraining = renderer::RealtimeSettings{}.cacheSelfTraining; // decision 0104
    uint32_t cacheSelfTrainingDepth = renderer::RealtimeSettings{}.cacheSelfTrainingDepth;
    bool cacheCoarse = renderer::RealtimeSettings{}.cacheCoarse;                              // decision 0105
    bool cacheCoarseThinning = renderer::RealtimeSettings{}.cacheCoarseThinning;              // decision 0230
    bool cacheLightChangeCut = true;                                                          // decision 0055
    bool cacheClamp = false;                                                                  // decision 0072
    bool cacheTrainingBoost = true;                                                           // decision 0053
    bool cacheTrainingRandomView = renderer::RealtimeSettings{}.cacheTrainingRandomView;      // decision 0161
    float cachePixelsPerCell = renderer::RealtimeSettings{}.cachePixelsPerCell;               // decision 0054
    int cacheTrainingTile = static_cast<int>(renderer::RealtimeSettings{}.cacheTrainingTile); // decision 0053
    renderer::ReferenceComponent component = renderer::ReferenceComponent::Total;
    renderer::LightSelection lightSelection = renderer::LightSelection::Bvh;
    renderer::TriangleSampling triangleSampling = renderer::TriangleSampling::SolidAngle;
    float environment = 0.0F; // gray, stored units; zero is off
    int sampleLimit = static_cast<int>(renderer::kReferenceMaxSamples);
    bool denoise = true; // M8 step 4
    bool temporalAccumulation = true;
    bool fireflyClamp = true;
    bool fireflyClampNearMirrors = renderer::RealtimeSettings{}.fireflyClampNearMirrors;
    float denoiseSpecularLobe = renderer::RealtimeSettings{}.denoiseSpecularLobe; // decision 0122
    bool spatialFilterFeedback = false;
    bool fireflyClampBlockRing = renderer::RealtimeSettings{}.fireflyClampBlockRing; // decision 0147
    bool fireflyClampCurvedMax = renderer::RealtimeSettings{}.fireflyClampCurvedMax;
    bool denoiseCurvedStillHistory = renderer::RealtimeSettings{}.denoiseCurvedStillHistory;
    float fireflyClampRepayFrames = renderer::RealtimeSettings{}.fireflyClampRepayFrames;
    float fireflyLimit = renderer::RealtimeSettings{}.fireflyLimit;
    float adaptiveFireflyScale = renderer::RealtimeSettings{}.adaptiveFireflyScale;
    bool spatialFilterSymmetricStop = renderer::RealtimeSettings{}.spatialFilterSymmetricStop;
    bool spatialFilterHistoryDeviation = renderer::RealtimeSettings{}.spatialFilterHistoryDeviation; // decision 0156
    bool denoiseSpecularLobeHistory = renderer::RealtimeSettings{}.denoiseSpecularLobeHistory;       // decision 0164
    bool specularConfidenceCaps = renderer::RealtimeSettings{}.specularConfidenceCaps;               // decision 0165
    bool specularHistoryClip = renderer::RealtimeSettings{}.specularHistoryClip;                     // decision 0166
    bool historyConfidence = renderer::RealtimeSettings{}.historyConfidence;
    int historyFixFrames = static_cast<int>(renderer::RealtimeSettings{}.historyFixFrames);
    float occluderInfluence = renderer::RealtimeSettings{}.occluderInfluence; // decision 0097
    float antiLagSigmas = renderer::RealtimeSettings{}.antiLagSigmas;
    float denoiseHalfResDiskScale = renderer::RealtimeSettings{}.denoiseHalfResDiskScale;
    float denoiseDiskScale = renderer::RealtimeSettings{}.denoiseDiskScale;
    float denoiseDiskScaleFrames = renderer::RealtimeSettings{}.denoiseDiskScaleFrames;
    float historyFixStride = renderer::RealtimeSettings{}.historyFixStride;
    int denoiseMotionHistory = static_cast<int>(renderer::RealtimeSettings{}.denoiseMotionHistory);
    float denoiseMotionSeconds = 0.4F; // decision 0167 (0.2 in decision 0106); 0 keeps the frames above
    bool stillAccumulation = renderer::RealtimeSettings{}.stillAccumulation;
    int stillAccumulationDelay = static_cast<int>(renderer::RealtimeSettings{}.stillAccumulationDelay);
    bool jitter = renderer::RealtimeSettings{}.jitter;
    bool resolve = renderer::RealtimeSettings{}.resolve;
    bool resolveClip = renderer::RealtimeSettings{}.resolveClip;
    bool resolveKarisWeights = renderer::RealtimeSettings{}.resolveKarisWeights;
    bool resolveClosestDepth = renderer::RealtimeSettings{}.resolveClosestDepth;
    bool resolveCatmullRom = renderer::RealtimeSettings{}.resolveCatmullRom;
    bool resolveEdgeHistory = renderer::RealtimeSettings{}.resolveEdgeHistory;
    bool resolveStillAccumulation = renderer::RealtimeSettings{}.resolveStillAccumulation;
    int resolveStillDelay = static_cast<int>(renderer::RealtimeSettings{}.resolveStillDelay);
    int resolveStillClipDelay = static_cast<int>(renderer::RealtimeSettings{}.resolveStillClipDelay); // decision 0162
    bool resolveReplacedSearch = renderer::RealtimeSettings{}.resolveReplacedSearch;                  // decision 0132
    bool resolveReplacedBox = renderer::RealtimeSettings{}.resolveReplacedBox;                        // decision 0132
    bool resolveCurvedCorrection = renderer::RealtimeSettings{}.resolveCurvedCorrection;              // decision 0133
    bool resolveReactive = renderer::RealtimeSettings{}.resolveReactive;                              // decision 0191
    bool resolveReactiveOwnMotion = renderer::RealtimeSettings{}.resolveReactiveOwnMotion;
    bool lobeFilterFacets = renderer::RealtimeSettings{}.lobeFilterFacets;               // decision 0134
    bool materialMirrors = renderer::RealtimeSettings{}.materialMirrors;                 // decision 0157
    bool storedMetalMirrors = renderer::RealtimeSettings{}.storedMetalMirrors;           // decision 0235
    bool partlyMirrorReplacement = renderer::RealtimeSettings{}.partlyMirrorReplacement; // decision 0235
    bool vertexCurvature = renderer::RealtimeSettings{}.vertexCurvature;                 // decision 0158
    bool lobeFilterFoldBound = renderer::RealtimeSettings{}.lobeFilterFoldBound;         // decision 0158
    bool glassReplacement = renderer::RealtimeSettings{}.glassReplacement;               // M10 step 2
    bool glassInMirrors = renderer::RealtimeSettings{}.glassInMirrors;                   // decision 0203
    bool glassReflections = renderer::RealtimeSettings{}.glassReflections;               // M10 step 2
    bool glassInnerReflections = renderer::RealtimeSettings{}.glassInnerReflections;     // M10 step 2
    bool glassLayerHistory = renderer::RealtimeSettings{}.glassLayerHistory;             // the design notes
    bool glassLayerFacetKeys = renderer::RealtimeSettings{}.glassLayerFacetKeys;         // decision 0241
    bool glassFrontPath = renderer::RealtimeSettings{}.glassFrontPath;                   // M10 step 2
    bool sceneVariants = renderer::RealtimeSettings{}.sceneVariants;                     // decision 0198
    float layerListLimit = renderer::RealtimeSettings{}.layerListLimit;                  // decision 0250
    bool dispersionBands = renderer::RealtimeSettings{}.dispersionBands;                 // decision 0200
    bool dispersionSlabs = renderer::RealtimeSettings{}.dispersionSlabs;                 // decision 0202
    bool dispersionPixelJitter = renderer::RealtimeSettings{}.dispersionPixelJitter;     // decision 0208
    bool mirrorNee = renderer::RealtimeSettings{}.mirrorNee;                             // the design notes
    int diReuseOrder = static_cast<int>(renderer::RealtimeSettings{}.diReuseOrder);      // M9 A7
    bool cacheTrainingDispersion = renderer::RealtimeSettings{}.cacheTrainingDispersion; // decision 0205
    bool pathDispersion = renderer::RealtimeSettings{}.pathDispersion;                   // decision 0201
    bool glossyPathDispersion = renderer::RealtimeSettings{}.glossyPathDispersion;       // decision 0212
    bool broadPathDispersion = renderer::RealtimeSettings{}.broadPathDispersion;         // decision 0214
    bool causticMnee = renderer::RealtimeSettings{}.causticMnee;                         // M10 step 2
    bool causticLightOnly = renderer::RealtimeSettings{}.causticLightOnly;               // M10 step 2
    bool causticCache = renderer::RealtimeSettings{}.causticCache;                       // decision 0176
    bool causticCachePaths = renderer::RealtimeSettings{}.causticCachePaths;             // decision 0177
    float glassReflectionLimit = renderer::RealtimeSettings{}.glassReflectionLimit;      // M10 step 2
    float glassLayerFireflyScale = renderer::RealtimeSettings{}.glassLayerFireflyScale;  // the design notes
    float glassLayerCurvedFirefly = renderer::RealtimeSettings{}.glassLayerCurvedFirefly;
    int glassLayerFilterSteps = static_cast<int>(renderer::RealtimeSettings{}.glassLayerFilterSteps);
    int glassLayerFireflyHistoryFrames = static_cast<int>(renderer::RealtimeSettings{}.glassLayerFireflyHistoryFrames);
    int glassTreeCandidates = static_cast<int>(renderer::RealtimeSettings{}.glassTreeCandidates);     // decision 0221
    int glassGatherCandidates = static_cast<int>(renderer::RealtimeSettings{}.glassGatherCandidates); // decision 0251
    float causticReach = renderer::RealtimeSettings{}.causticReach;                                   // decision 0182
    bool historyFixMinification = renderer::RealtimeSettings{}.historyFixMinification;                // decision 0138
    bool specularVirtualMotion = renderer::RealtimeSettings{}.specularVirtualMotion;
    bool specularCurvedVirtualMotion = renderer::RealtimeSettings{}.specularCurvedVirtualMotion;
    bool footprintQuality = renderer::RealtimeSettings{}.footprintQuality;
    bool denoiseNormalDetail = renderer::RealtimeSettings{}.denoiseNormalDetail;
    bool denoiseHalfDirectionHistory = renderer::RealtimeSettings{}.denoiseHalfDirectionHistory;
    bool specularVirtualConfidence = renderer::RealtimeSettings{}.specularVirtualConfidence;
    bool restirGiHalfResolutionReuse = renderer::RealtimeSettings{}.restirGiHalfResolutionReuse; // in the tail padding
    renderer::FilterKernel spatialFilterKernel = renderer::RealtimeSettings{}.spatialFilterKernel;
    uint32_t renderHeight = 0; // the render resolution's height, 0 for the window's own (FrameSettings::renderHeight)
};

// A clip by name, or else by index.
std::optional<uint32_t> findClip(std::span<const scene::Animation> clips, std::string_view spelled) {
    for (uint32_t i = 0; i < clips.size(); ++i) {
        if (clips[i].name == spelled) {
            return i;
        }
    }
    uint32_t index = 0;
    const auto [last, error] = std::from_chars(spelled.data(), spelled.data() + spelled.size(), index);
    if (error == std::errc{} && last == spelled.data() + spelled.size() && index < clips.size()) {
        return index;
    }
    return std::nullopt;
}

// "shading-normal" for "shading normal": the command line spells view names with hyphens.
std::optional<renderer::DebugView> parseView(std::string_view name) {
    for (size_t i = 0; i < renderer::kDebugViewNames.size(); ++i) {
        std::string spelled(renderer::kDebugViewNames[i]);
        std::ranges::replace(spelled, ' ', '-');
        std::ranges::transform(spelled, spelled.begin(),
                               [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); });
        if (spelled == name) {
            return static_cast<renderer::DebugView>(i);
        }
    }
    return std::nullopt;
}

// The plain on/off switches: one table, read before parseOptions's else-if chain, which passed MSVC's nesting
// limit (C1061) three times as it grew.
struct Switch {
    std::string_view name;
    bool Options::* member;
    bool value;
};

constexpr std::array kSwitches{
    Switch{.name = "--no-validation", .member = &Options::validation, .value = false},
    Switch{.name = "--validation", .member = &Options::validationRequired, .value = true},
    Switch{.name = "--gpu-av", .member = &Options::gpuAssistedValidation, .value = true},
    Switch{.name = "--poison-unwritten", .member = &Options::poisonUnwritten, .value = true},
    Switch{.name = "--no-memory-check", .member = &Options::memoryCheck, .value = false},
    Switch{.name = "--shader-debug-info", .member = &Options::shaderDebugInfo, .value = true},
    Switch{.name = "--check-addresses", .member = &Options::checkAddresses, .value = true},
    Switch{.name = "--reference", .member = &Options::reference, .value = true},
    Switch{.name = "--prototype", .member = &Options::prototype, .value = true},
    Switch{.name = "--realtime", .member = &Options::realtime, .value = true},
    Switch{.name = "--no-bsdf-candidate", .member = &Options::bsdfCandidate, .value = false},
    Switch{.name = "--no-near-mirror-temporal-reuse", .member = &Options::nearMirrorTemporalReuse, .value = false},
    Switch{.name = "--no-light-grid", .member = &Options::lightGrid, .value = false},
    Switch{.name = "--no-light-guide", .member = &Options::lightGuide, .value = false},
    Switch{.name = "--history-confidence", .member = &Options::historyConfidence, .value = true},
    Switch{.name = "--no-light-guide-target", .member = &Options::lightGuideTarget, .value = false},
    Switch{.name = "--no-coherent-slot-picks", .member = &Options::lightGridCoherentPicks, .value = false},
    Switch{.name = "--no-restir-gi", .member = &Options::restirGi, .value = false},
    Switch{.name = "--no-restir-gi-temporal", .member = &Options::restirGiTemporal, .value = false},
    Switch{.name = "--no-restir-gi-rough-receivers", .member = &Options::restirGiRoughReceivers, .value = false},
    Switch{.name = "--no-restir-gi-half-res-reuse", .member = &Options::restirGiHalfResolutionReuse, .value = false},
    Switch{.name = "--no-temporal-reuse", .member = &Options::temporalReuse, .value = false},
    Switch{.name = "--no-spatial-reuse", .member = &Options::spatialReuse, .value = false},
    Switch{.name = "--no-visibility-reuse", .member = &Options::visibilityReuse, .value = false},
    Switch{.name = "--no-terminator-offset", .member = &Options::terminatorOffset, .value = false},
    Switch{.name = "--no-primary-texture-filtering", .member = &Options::primaryTextureFiltering, .value = false},
    Switch{.name = "--no-primary-normal-map-filtering", .member = &Options::primaryNormalMapFiltering, .value = false},
    Switch{.name = "--no-normal-map-grazing-mip0", .member = &Options::normalMapGrazingMip0, .value = false},
    Switch{.name = "--normal-map-spread", .member = &Options::normalMapSpread, .value = true},
    Switch{.name = "--no-motion-adaptive-lod-bias", .member = &Options::motionAdaptiveLodBias, .value = false},
    Switch{.name = "--no-path-texture-cones", .member = &Options::pathTextureCones, .value = false},
    Switch{.name = "--no-primary-surface-replacement", .member = &Options::primarySurfaceReplacement, .value = false},
    Switch{.name = "--no-lobe-filter", .member = &Options::lobeFilter, .value = false},
    Switch{.name = "--no-lobe-filter-facets", .member = &Options::lobeFilterFacets, .value = false},
    Switch{.name = "--no-material-mirrors", .member = &Options::materialMirrors, .value = false},
    Switch{.name = "--no-stored-metal-mirrors", .member = &Options::storedMetalMirrors, .value = false},
    Switch{.name = "--replace-partly-mirrors", .member = &Options::partlyMirrorReplacement, .value = true},
    Switch{.name = "--no-vertex-curvature", .member = &Options::vertexCurvature, .value = false},
    Switch{.name = "--no-lobe-filter-fold-bound", .member = &Options::lobeFilterFoldBound, .value = false},
    Switch{.name = "--no-glass-replacement", .member = &Options::glassReplacement, .value = false},
    Switch{.name = "--no-glass-in-mirrors", .member = &Options::glassInMirrors, .value = false},
    Switch{.name = "--no-scene-variants", .member = &Options::sceneVariants, .value = false},
    Switch{.name = "--no-dispersion-bands", .member = &Options::dispersionBands, .value = false},
    Switch{.name = "--no-dispersion-slabs", .member = &Options::dispersionSlabs, .value = false},
    Switch{.name = "--no-dispersion-pixel-jitter", .member = &Options::dispersionPixelJitter, .value = false},
    Switch{.name = "--no-mirror-nee", .member = &Options::mirrorNee, .value = false},
    Switch{.name = "--cache-training-dispersion", .member = &Options::cacheTrainingDispersion, .value = true},
    Switch{.name = "--no-path-dispersion", .member = &Options::pathDispersion, .value = false},
    Switch{.name = "--glossy-path-dispersion", .member = &Options::glossyPathDispersion, .value = true},
    Switch{.name = "--broad-path-dispersion", .member = &Options::broadPathDispersion, .value = true},
    Switch{.name = "--leftover-dispersion", .member = &Options::leftoverDispersion, .value = true},
    Switch{.name = "--no-glass-reflections", .member = &Options::glassReflections, .value = false},
    Switch{.name = "--no-glass-inner-reflections", .member = &Options::glassInnerReflections, .value = false},
    Switch{.name = "--no-glass-tree-receive-only", .member = &Options::glassTreeReceiveOnly, .value = false},
    Switch{.name = "--no-glass-layer-history", .member = &Options::glassLayerHistory, .value = false},
    Switch{.name = "--no-glass-layer-facet-keys", .member = &Options::glassLayerFacetKeys, .value = false},
    Switch{.name = "--no-glass-layer-curved-history", .member = &Options::glassLayerCurvedHistory, .value = false},
    Switch{.name = "--no-coat-reflections", .member = &Options::coatReflections, .value = false},
    Switch{.name = "--glass-front-path", .member = &Options::glassFrontPath, .value = true},
    Switch{.name = "--no-caustics-mnee", .member = &Options::causticMnee, .value = false},
    Switch{.name = "--caustics-mnee", .member = &Options::causticMnee, .value = true},
    Switch{.name = "--no-caustics-light-only", .member = &Options::causticLightOnly, .value = false},
    Switch{.name = "--caustics-cache", .member = &Options::causticCache, .value = true},
    Switch{.name = "--no-caustics-cache", .member = &Options::causticCache, .value = false},
    Switch{.name = "--no-caustics-cache-paths", .member = &Options::causticCachePaths, .value = false},
    Switch{.name = "--no-history-fix-minification", .member = &Options::historyFixMinification, .value = false},
    Switch{.name = "--no-replacement-glow", .member = &Options::replacementGlow, .value = false},
    Switch{.name = "--no-specular-aa", .member = &Options::specularAntialiasing, .value = false},
    Switch{.name = "--no-curved-mirror-motion", .member = &Options::curvedMirrorMotion, .value = false},
    Switch{.name = "--curved-mirror-search", .member = &Options::curvedMirrorSearch, .value = true},
    Switch{.name = "--full-res-indirect", .member = &Options::fullResolutionIndirect, .value = true},
    Switch{.name = "--half-res-indirect", .member = &Options::fullResolutionIndirect, .value = false},
    Switch{.name = "--no-denoise", .member = &Options::denoise, .value = false},
    Switch{.name = "--no-temporal-accumulation", .member = &Options::temporalAccumulation, .value = false},
    Switch{.name = "--no-firefly-clamp", .member = &Options::fireflyClamp, .value = false},
    Switch{.name = "--no-firefly-clamp-block-ring", .member = &Options::fireflyClampBlockRing, .value = false},
    Switch{.name = "--no-firefly-clamp-curved-max", .member = &Options::fireflyClampCurvedMax, .value = false},
    Switch{.name = "--denoise-curved-still-history", .member = &Options::denoiseCurvedStillHistory, .value = true},
    Switch{.name = "--spatial-filter-feedback", .member = &Options::spatialFilterFeedback, .value = true},
    Switch{.name = "--fp32-direction-history", .member = &Options::denoiseHalfDirectionHistory, .value = false},
    Switch{
        .name = "--no-spatial-filter-symmetric-stop", .member = &Options::spatialFilterSymmetricStop, .value = false},
    Switch{.name = "--no-spatial-filter-history-deviation",
           .member = &Options::spatialFilterHistoryDeviation,
           .value = false},
    Switch{.name = "--no-specular-lobe-history", .member = &Options::denoiseSpecularLobeHistory, .value = false},
    Switch{.name = "--no-specular-confidence-caps", .member = &Options::specularConfidenceCaps, .value = false},
    Switch{.name = "--no-specular-history-clip", .member = &Options::specularHistoryClip, .value = false},
    Switch{.name = "--no-still-accumulation", .member = &Options::stillAccumulation, .value = false},
    Switch{.name = "--no-resolve-still-accumulation", .member = &Options::resolveStillAccumulation, .value = false},
    Switch{.name = "--no-resolve-replaced-search", .member = &Options::resolveReplacedSearch, .value = false},
    Switch{.name = "--no-resolve-replaced-box", .member = &Options::resolveReplacedBox, .value = false},
    Switch{.name = "--no-resolve-curved-correction", .member = &Options::resolveCurvedCorrection, .value = false},
    Switch{.name = "--no-resolve-clip", .member = &Options::resolveClip, .value = false},
    Switch{.name = "--no-resolve-karis-weights", .member = &Options::resolveKarisWeights, .value = false},
    Switch{.name = "--no-resolve-reactive", .member = &Options::resolveReactive, .value = false},
    Switch{.name = "--resolve-reactive-own-motion", .member = &Options::resolveReactiveOwnMotion, .value = true},
    Switch{.name = "--no-resolve-reactive-own-motion", .member = &Options::resolveReactiveOwnMotion, .value = false},
    Switch{.name = "--jitter", .member = &Options::jitter, .value = true},
    Switch{.name = "--no-jitter", .member = &Options::jitter, .value = false},
    Switch{.name = "--resolve", .member = &Options::resolve, .value = true},
    Switch{.name = "--no-resolve", .member = &Options::resolve, .value = false},
    Switch{.name = "--no-specular-virtual-motion", .member = &Options::specularVirtualMotion, .value = false},
    Switch{
        .name = "--no-specular-curved-virtual-motion", .member = &Options::specularCurvedVirtualMotion, .value = false},
    Switch{.name = "--no-specular-virtual-confidence", .member = &Options::specularVirtualConfidence, .value = false},
    Switch{.name = "--no-footprint-quality", .member = &Options::footprintQuality, .value = false},
    Switch{.name = "--no-denoise-normal-detail", .member = &Options::denoiseNormalDetail, .value = false},
    Switch{.name = "--indirect-fixed-pixel", .member = &Options::indirectFixedPixel, .value = true},
    Switch{.name = "--no-radiance-cache", .member = &Options::radianceCache, .value = false},
    Switch{.name = "--no-cache-coarse", .member = &Options::cacheCoarse, .value = false},
    Switch{.name = "--no-cache-coarse-thinning", .member = &Options::cacheCoarseThinning, .value = false},
    // Sharp reflections are the default since decision 0128; --cache-sharp-reflections is still accepted.
    Switch{.name = "--cache-sharp-reflections", .member = &Options::cacheSharpReflections, .value = true},
    Switch{.name = "--no-cache-sharp-reflections", .member = &Options::cacheSharpReflections, .value = false},
    // The jitter in the geometric plane is the default since 2026-11-10; --cache-jitter-geometric is still accepted.
    Switch{.name = "--no-cache-jitter", .member = &Options::cacheJitter, .value = false},
    Switch{.name = "--no-cache-jitter-geometric", .member = &Options::cacheJitterGeometric, .value = false},
    Switch{.name = "--cache-jitter-geometric", .member = &Options::cacheJitterGeometric, .value = true},
    Switch{.name = "--no-cache-termination", .member = &Options::cacheTermination, .value = false},
    Switch{.name = "--no-cache-light-change-cut", .member = &Options::cacheLightChangeCut, .value = false},
    Switch{.name = "--cache-clamp", .member = &Options::cacheClamp, .value = true},
    Switch{.name = "--no-cache-training-boost", .member = &Options::cacheTrainingBoost, .value = false},
    Switch{.name = "--no-cache-training-random-view", .member = &Options::cacheTrainingRandomView, .value = false},
    Switch{.name = "--validation-bsdf", .member = &Options::validationBsdf, .value = true},
    Switch{.name = "--test-abort", .member = &Options::testAbort, .value = true},
    Switch{.name = "--exercise-resize", .member = &Options::exerciseResize, .value = true},
    Switch{.name = "--fullscreen", .member = &Options::fullscreen, .value = true},
    Switch{.name = "--walk", .member = &Options::walk, .value = true},
    Switch{.name = "--no-head-bob", .member = &Options::headBob, .value = false},
    Switch{.name = "--exercise-packages", .member = &Options::exercisePackages, .value = true},
};

// A preset's fields (decision 0144) in the app's options or the UI's controls, whose members carry the renderer's
// names except ReSTIR GI's neighbors.
template <typename Controls>
void applyPreset(Controls& controls, renderer::Preset preset) {
    const renderer::PresetValues values = renderer::presetValues(preset);
    controls.spatialNeighbors = static_cast<decltype(controls.spatialNeighbors)>(values.spatialNeighbors);
    controls.spatialNeighborsLongHistory =
        static_cast<decltype(controls.spatialNeighborsLongHistory)>(values.spatialNeighborsLongHistory);
    controls.restirGiNeighbors = static_cast<decltype(controls.restirGiNeighbors)>(values.restirGiSpatialNeighbors);
    controls.lightCandidates = static_cast<decltype(controls.lightCandidates)>(values.lightCandidates);
    controls.spatialFilterIterations =
        static_cast<decltype(controls.spatialFilterIterations)>(values.spatialFilterIterations);
    controls.spatialFilterKernel = values.spatialFilterKernel;
    controls.fullResolutionIndirect = values.fullResolutionIndirect;
    controls.indirectFixedPixel = false;
    controls.denoiseHalfResDiskScale = values.halfResDiskScale;
    controls.checkerboard = values.checkerboard;
    controls.causticMnee = values.causticMnee;
    controls.causticCache = values.causticCache;
    controls.samplesPerPixel = static_cast<decltype(controls.samplesPerPixel)>(values.samplesPerPixel);
}

// The preset the controls match, if any.
template <typename Controls>
std::optional<renderer::Preset> matchingPreset(const Controls& controls) {
    for (size_t i = 0; i < renderer::kPresetNames.size(); ++i) {
        const auto preset = static_cast<renderer::Preset>(i);
        const renderer::PresetValues values = renderer::presetValues(preset);
        if (std::cmp_equal(controls.spatialNeighbors, values.spatialNeighbors) &&
            std::cmp_equal(controls.spatialNeighborsLongHistory, values.spatialNeighborsLongHistory) &&
            std::cmp_equal(controls.restirGiNeighbors, values.restirGiSpatialNeighbors) &&
            std::cmp_equal(controls.lightCandidates, values.lightCandidates) &&
            std::cmp_equal(controls.spatialFilterIterations, values.spatialFilterIterations) &&
            controls.spatialFilterKernel == values.spatialFilterKernel &&
            controls.fullResolutionIndirect == values.fullResolutionIndirect &&
            controls.denoiseHalfResDiskScale == values.halfResDiskScale &&
            controls.checkerboard == values.checkerboard && controls.causticMnee == values.causticMnee &&
            controls.causticCache == values.causticCache &&
            std::cmp_equal(controls.samplesPerPixel, values.samplesPerPixel)) {
            return preset;
        }
    }
    return std::nullopt;
}

Result<Options> parseOptions(std::span<char* const> args) {
    Options options;
    for (const char* arg : args) {
        options.commandLine += (options.commandLine.empty() ? "" : " ") + std::string(arg);
    }
    // --preset first, wherever it stands, so any other flag overrides the fields it sets (decision 0144).
    for (size_t i = 0; i < args.size(); ++i) {
        if (std::string_view(args[i]) == "--preset") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[i + 1]) : std::string_view();
            const auto found = std::ranges::find(renderer::kPresetNames, value);
            if (found == renderer::kPresetNames.end()) {
                return makeError("--preset needs quality, balanced or performance, got '{}'", value);
            }
            applyPreset(options, static_cast<renderer::Preset>(found - renderer::kPresetNames.begin()));
        }
    }
    std::optional<uint32_t> frames;
    bool viewGiven = false;
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string_view arg = args[i];
        if (const auto found = std::ranges::find(kSwitches, arg, &Switch::name); found != kSwitches.end()) {
            options.*(found->member) = found->value;
            continue;
        }
        if (arg == "--headless") {
            options.headless = true;
        } else if (arg == "--preset") {
            ++i; // applied before the loop
        } else if (arg == "--pipeline-stats") {
            if (i + 1 == args.size()) {
                return makeError("--pipeline-stats needs a file path");
            }
            options.pipelineStats = std::filesystem::path(args[++i]);
        } else if (arg == "--timings-csv") {
            if (i + 1 == args.size()) {
                return makeError("--timings-csv needs a file path");
            }
            options.timingsCsv = std::filesystem::path(args[++i]);
        } else if (arg == "--scene") {
            if (i + 1 == args.size()) {
                return makeError("--scene needs a .vcscene file");
            }
            options.scenes.push_back(resolvePackagePath(args[++i]));
        } else if (arg == "--test-pattern") {
            options.testPattern = true;
        } else if (arg == "--camera" || arg == "--camera-motion") {
            const bool motion = arg == "--camera-motion";
            if (i + 1 == args.size()) {
                return motion ? makeError("--camera-motion needs dx,dy,dz,dyaw")
                              : makeError("--camera needs x,y,z,yaw,pitch");
            }
            const std::string_view value = args[++i];
            std::array<float, 5> numbers{};
            const size_t count = motion ? 4 : 5;
            size_t start = 0;
            for (size_t n = 0; n < count; ++n) {
                const size_t end = n + 1 < count ? value.find(',', start) : value.size();
                if (end == std::string_view::npos) {
                    return makeError("{} needs {} comma-separated numbers, got '{}'", arg, count, value);
                }
                const std::string_view part = value.substr(start, end - start);
                const auto [last, error] = std::from_chars(part.data(), part.data() + part.size(), numbers[n]);
                if (error != std::errc{} || last != part.data() + part.size()) {
                    return makeError("{}: '{}' isn't a number", arg, part);
                }
                start = end + 1;
            }
            if (motion) {
                options.cameraMotion = std::array<float, 4>{numbers[0], numbers[1], numbers[2], numbers[3]};
            } else {
                options.camera = numbers;
            }
        } else if (arg == "--ev100") {
            if (i + 1 == args.size()) {
                return makeError("--ev100 needs a number");
            }
            const std::string_view value = args[++i];
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), options.ev100);
            if (error != std::errc{} || last != value.data() + value.size() || !std::isfinite(options.ev100)) {
                return makeError("--ev100 needs a number, got '{}'", value);
            }
            options.manualExposure = true;
        } else if (arg == "--exposure-compensation") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.exposureCompensation);
            if (error != std::errc{} || last != value.data() + value.size() ||
                !std::isfinite(options.exposureCompensation)) {
                return makeError("--exposure-compensation needs a number of stops, got '{}'", value);
            }
        } else if (arg == "--exposure-key") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kExposureKeyNames, value);
            if (found == renderer::kExposureKeyNames.end()) {
                return makeError("--exposure-key needs camera or krawczyk, got '{}'", value);
            }
            options.exposureKey = static_cast<renderer::ExposureKey>(found - renderer::kExposureKeyNames.begin());
        } else if (arg == "--virtual-roughness") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kVirtualRoughnessNames, value);
            if (found == renderer::kVirtualRoughnessNames.end()) {
                return makeError("--virtual-roughness needs ratio, strict or off, got '{}'", value);
            }
            options.specularVirtualRoughness =
                static_cast<renderer::VirtualRoughness>(found - renderer::kVirtualRoughnessNames.begin());
        } else if (arg == "--tone-mapper") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kToneMapperNames, value);
            if (found == renderer::kToneMapperNames.end()) {
                return makeError("--tone-mapper needs gt7, agx, pbr-neutral or clamp, got '{}'", value);
            }
            options.toneMapper = static_cast<renderer::ToneMapper>(found - renderer::kToneMapperNames.begin());
        } else if (arg == "--realtime-view") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kRealtimeViewNames, value);
            if (found == renderer::kRealtimeViewNames.end()) {
                return makeError("--realtime-view needs lit, reprojection, samples, cache-cells, cache-light, "
                                 "cache-occupancy, indirect-ends, guide, or confidence, got '{}'",
                                 value);
            }
            options.realtimeView = static_cast<renderer::RealtimeView>(found - renderer::kRealtimeViewNames.begin());
        } else if (arg == "--light-candidates") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.lightCandidates);
            if (error != std::errc{} || last != value.data() + value.size() ||
                options.lightCandidates > renderer::kMaxLightCandidates) {
                return makeError("--light-candidates needs a number from 0 to {}, got '{}'",
                                 renderer::kMaxLightCandidates, value);
            }
        } else if (arg == "--near-mirror-bsdf-candidates") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.nearMirrorBsdfCandidates);
            if (error != std::errc{} || last != value.data() + value.size() || options.nearMirrorBsdfCandidates < 1 ||
                options.nearMirrorBsdfCandidates > renderer::kMaxBsdfCandidates) {
                return makeError("--near-mirror-bsdf-candidates needs 1 to {}, got '{}'", renderer::kMaxBsdfCandidates,
                                 value);
            }
        } else if (arg == "--light-guide-share") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.lightGuideShare);
            if (error != std::errc{} || last != value.data() + value.size() || !(options.lightGuideShare >= 0.0F) ||
                options.lightGuideShare > 1.0F) {
                return makeError("--light-guide-share needs a fraction from 0 to 1, got '{}'", value);
            }
        } else if (arg == "--emitter-piece-size") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            float size = 0.0F;
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), size);
            if (error != std::errc{} || last != value.data() + value.size() || !(size >= 0.0F)) {
                return makeError("--emitter-piece-size needs a length in meters of 0 or more, got '{}'", value);
            }
            options.emitterPieceSize = size;
        } else if (arg == "--restir-gi-neighbors") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.restirGiNeighbors);
            if (error != std::errc{} || last != value.data() + value.size() ||
                options.restirGiNeighbors > renderer::kMaxGiSpatialNeighbors) {
                return makeError("--restir-gi-neighbors needs a number from 0 to {}, got '{}'",
                                 renderer::kMaxGiSpatialNeighbors, value);
            }
        } else if (arg == "--restir-gi-history") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.restirGiHistory);
            if (error != std::errc{} || last != value.data() + value.size() || options.restirGiHistory < 1 ||
                options.restirGiHistory > kMaxHistoryLimit) {
                return makeError("--restir-gi-history needs a number from 1 to {}, got '{}'", kMaxHistoryLimit, value);
            }
        } else if (arg == "--restir-gi-motion-history") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.restirGiMotionHistory);
            if (error != std::errc{} || last != value.data() + value.size() ||
                options.restirGiMotionHistory > kMaxHistoryLimit) {
                return makeError("--restir-gi-motion-history needs a number from 0 to {}, got '{}'", kMaxHistoryLimit,
                                 value);
            }
        } else if (arg == "--restir-gi-rough-alpha") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.restirGiRoughAlpha);
            if (error != std::errc{} || last != value.data() + value.size() || !(options.restirGiRoughAlpha >= 0.0F)) {
                return makeError("--restir-gi-rough-alpha needs a GGX α of 0 or more, got '{}'", value);
            }
        } else if (arg == "--restir-gi-jacobian") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.restirGiJacobianLimit);
            if (error != std::errc{} || last != value.data() + value.size() ||
                !(options.restirGiJacobianLimit == 0.0F || options.restirGiJacobianLimit >= 1.0F)) {
                return makeError("--restir-gi-jacobian needs 0 or a limit of 1 or more, got '{}'", value);
            }
        } else if (arg == "--restir-gi-reconnection-distance") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.restirGiReconnectionDistance);
            if (error != std::errc{} || last != value.data() + value.size() ||
                !(options.restirGiReconnectionDistance >= 0.0F)) {
                return makeError("--restir-gi-reconnection-distance needs a distance of 0 or more, got '{}'", value);
            }
        } else if (arg == "--restir-gi-mutations") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.restirGiMutations);
            if (error != std::errc{} || last != value.data() + value.size() ||
                options.restirGiMutations > renderer::kMaxRestirGiMutations) {
                return makeError("--restir-gi-mutations needs a number from 0 to {}, got '{}'",
                                 renderer::kMaxRestirGiMutations, value);
            }
        } else if (arg == "--restir-gi-boiling-filter") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.restirGiBoilingFilter);
            if (error != std::errc{} || last != value.data() + value.size() ||
                !(options.restirGiBoilingFilter >= 0.0F && options.restirGiBoilingFilter <= 1.0F)) {
                return makeError("--restir-gi-boiling-filter needs a strength from 0 (off) to 1, got '{}'", value);
            }
        } else if (arg == "--replace-max-alpha") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.replaceMaxAlpha);
            if (error != std::errc{} || last != value.data() + value.size() ||
                !(options.replaceMaxAlpha >= 0.0F && options.replaceMaxAlpha <= 1.0F)) {
                return makeError("--replace-max-alpha needs a GGX α from 0 to 1, got '{}'", value);
            }
        } else if (arg == "--restir-mutations") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.restirMutations);
            if (error != std::errc{} || last != value.data() + value.size() ||
                options.restirMutations > renderer::kMaxRestirMutations) {
                return makeError("--restir-mutations needs a number from 0 to {}, got '{}'",
                                 renderer::kMaxRestirMutations, value);
            }
        } else if (arg == "--restir-triangle-sampling") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kTriangleSamplingNames, value);
            if (found == renderer::kTriangleSamplingNames.end()) {
                return makeError("--restir-triangle-sampling needs area or solid-angle, got '{}'", value);
            }
            options.restirTriangleSampling =
                static_cast<renderer::TriangleSampling>(found - renderer::kTriangleSamplingNames.begin());
        } else if (arg == "--light-grid-slots") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.lightGridSlots);
            if (error != std::errc{} || last != value.data() + value.size() || options.lightGridSlots == 0 ||
                options.lightGridSlots > renderer::kMaxLightGridSlots) {
                return makeError("--light-grid-slots needs a number from 1 to {}, got '{}'",
                                 renderer::kMaxLightGridSlots, value);
            }
        } else if (arg == "--light-grid-jitter") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.lightGridJitter);
            if (error != std::errc{} || last != value.data() + value.size() || !(options.lightGridJitter >= 0.0F) ||
                options.lightGridJitter > renderer::kMaxLightGridJitter) {
                return makeError("--light-grid-jitter needs a number of cells from 0 to {}, got '{}'",
                                 renderer::kMaxLightGridJitter, value);
            }
        } else if (arg == "--light-change-history" || arg == "--moving-light-history") {
            uint32_t& limit =
                arg == "--light-change-history" ? options.lightChangeHistoryLimit : options.movingLightHistoryLimit;
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), limit);
            if (error != std::errc{} || last != value.data() + value.size() || limit > kMaxHistoryLimit) {
                return makeError("{} needs a number from 0 to {}, got '{}'", arg, kMaxHistoryLimit, value);
            }
        } else if (arg == "--bias-correction") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kBiasCorrectionNames, value);
            if (found == renderer::kBiasCorrectionNames.end()) {
                return makeError("--bias-correction needs none, unshadowed or ray-traced, got '{}'", value);
            }
            options.biasCorrection =
                static_cast<renderer::BiasCorrection>(found - renderer::kBiasCorrectionNames.begin());
        } else if (arg == "--spatial-neighbors") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.spatialNeighbors);
            if (error != std::errc{} || last != value.data() + value.size() || options.spatialNeighbors == 0 ||
                options.spatialNeighbors > renderer::kMaxSpatialNeighbors) {
                return makeError("--spatial-neighbors needs a number from 1 to {}, got '{}'",
                                 renderer::kMaxSpatialNeighbors, value);
            }
        } else if (arg == "--spatial-neighbors-long-history" || arg == "--spatial-neighbors-settled" ||
                   arg == "--spatial-long-history") {
            const bool neighbors = arg != "--spatial-long-history";
            uint32_t& target = arg == "--spatial-neighbors-long-history" ? options.spatialNeighborsLongHistory
                               : arg == "--spatial-neighbors-settled"    ? options.spatialNeighborsSettled
                                                                         : options.spatialLongHistory;
            const uint32_t low = neighbors ? 0 : 1;
            const uint32_t high = neighbors ? renderer::kMaxSpatialNeighbors : kMaxHistoryLimit;
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), target);
            if (error != std::errc{} || last != value.data() + value.size() || target < low || target > high) {
                return makeError("{} needs a number from {} to {}, got '{}'", arg, low, high, value);
            }
        } else if (arg == "--spatial-bias-correction") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kBiasCorrectionNames, value);
            if (found == renderer::kBiasCorrectionNames.end()) {
                return makeError("--spatial-bias-correction needs none, unshadowed or ray-traced, got '{}'", value);
            }
            options.spatialBiasCorrection =
                static_cast<renderer::BiasCorrection>(found - renderer::kBiasCorrectionNames.begin());
        } else if (arg == "--sampling") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kSamplingNames, value);
            if (found == renderer::kSamplingNames.end()) {
                return makeError("--sampling needs sobol, fast-product or fast-separate, got '{}'", value);
            }
            options.sampling = static_cast<renderer::Sampling>(found - renderer::kSamplingNames.begin());
        } else if (arg == "--cache-training-roulette") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kTrainingRouletteNames, value);
            if (found == renderer::kTrainingRouletteNames.end()) {
                return makeError("--cache-training-roulette needs path, vertex or off, got '{}'", value);
            }
            options.trainingRoulette =
                static_cast<renderer::TrainingRoulette>(found - renderer::kTrainingRouletteNames.begin());
        } else if (arg == "--history-selection") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kHistorySelectionNames, value);
            if (found == renderer::kHistorySelectionNames.end()) {
                return makeError("--history-selection needs stochastic or nearest, got '{}'", value);
            }
            options.historySelection =
                static_cast<renderer::HistorySelection>(found - renderer::kHistorySelectionNames.begin());
        } else if (arg == "--spatial-filter-kernel") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kFilterKernelNames, value);
            if (found == renderer::kFilterKernelNames.end()) {
                return makeError("--spatial-filter-kernel needs atrous or disk, got '{}'", value);
            }
            options.spatialFilterKernel =
                static_cast<renderer::FilterKernel>(found - renderer::kFilterKernelNames.begin());
        } else if (arg == "--checkerboard") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto found = std::ranges::find(renderer::kCheckerboardNames, value);
            if (found == renderer::kCheckerboardNames.end()) {
                return makeError("--checkerboard needs off, moving or always, got '{}'", value);
            }
            options.checkerboard = static_cast<renderer::Checkerboard>(found - renderer::kCheckerboardNames.begin());
        } else if (arg == "--terminator-cutoff") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.terminatorCutoff);
            if (error != std::errc{} || last != value.data() + value.size() || !(options.terminatorCutoff >= 0.01F) ||
                options.terminatorCutoff > 1.0F) {
                return makeError("--terminator-cutoff needs a cosine from 0.01 to 1, got '{}'", value);
            }
        } else if (arg == "--spatial-filter-iterations") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.spatialFilterIterations);
            if (error != std::errc{} || last != value.data() + value.size() ||
                options.spatialFilterIterations > renderer::kMaxSpatialFilterIterations) {
                return makeError("--spatial-filter-iterations needs a number from 0 to {}, got '{}'",
                                 renderer::kMaxSpatialFilterIterations, value);
            }
        } else if (arg == "--still-accumulation-delay") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.stillAccumulationDelay);
            if (error != std::errc{} || last != value.data() + value.size() || options.stillAccumulationDelay > 1024) {
                return makeError("--still-accumulation-delay needs a number of frames from 0 to 1024, got '{}'", value);
            }
        } else if (arg == "--resolve-still-delay") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.resolveStillDelay);
            if (error != std::errc{} || last != value.data() + value.size() || options.resolveStillDelay > 1024) {
                return makeError("--resolve-still-delay needs a number of frames from 0 to 1024, got '{}'", value);
            }
        } else if (arg == "--resolve-still-clip-delay") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.resolveStillClipDelay);
            if (error != std::errc{} || last != value.data() + value.size() || options.resolveStillClipDelay > 1024) {
                return makeError("--resolve-still-clip-delay needs a number of frames from 0 to 1024, got '{}'", value);
            }
        } else if (arg == "--firefly-clamp-near-mirrors" || arg == "--no-firefly-clamp-near-mirrors") {
            options.fireflyClampNearMirrors = arg == "--firefly-clamp-near-mirrors";
        } else if (arg == "--firefly-limit" || arg == "--anti-lag" || arg == "--adaptive-firefly" ||
                   arg == "--denoise-half-res-disk-scale" || arg == "--denoise-disk-scale" ||
                   arg == "--denoise-disk-scale-frames" || arg == "--history-fix-stride" ||
                   arg == "--glass-reflection-limit" || arg == "--caustic-reach" || arg == "--glass-layer-firefly" ||
                   arg == "--glass-layer-curved" || arg == "--firefly-clamp-repay" || arg == "--layer-list-limit") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            float number = 0.0F;
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), number);
            if (error != std::errc{} || last != value.data() + value.size() || !(number >= 0.0F)) {
                return makeError("{} needs a number of 0 or more, got '{}'", arg, value);
            }
            (arg == "--firefly-limit"               ? options.fireflyLimit
             : arg == "--anti-lag"                  ? options.antiLagSigmas
             : arg == "--adaptive-firefly"          ? options.adaptiveFireflyScale
             : arg == "--glass-reflection-limit"    ? options.glassReflectionLimit
             : arg == "--caustic-reach"             ? options.causticReach
             : arg == "--glass-layer-firefly"       ? options.glassLayerFireflyScale
             : arg == "--glass-layer-curved"        ? options.glassLayerCurvedFirefly
             : arg == "--firefly-clamp-repay"       ? options.fireflyClampRepayFrames
             : arg == "--denoise-disk-scale"        ? options.denoiseDiskScale
             : arg == "--denoise-disk-scale-frames" ? options.denoiseDiskScaleFrames
             : arg == "--history-fix-stride"        ? options.historyFixStride
             : arg == "--layer-list-limit"          ? options.layerListLimit
                                                    : options.denoiseHalfResDiskScale) = number;
        } else if (arg == "--texture-lod-bias") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            float number = 0.0F;
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), number);
            if (error != std::errc{} || last != value.data() + value.size() || !(number <= 0.0F)) {
                return makeError("--texture-lod-bias needs a number of 0 or less, got '{}'", value);
            }
            options.primaryTextureLodBias = number;
        } else if (arg == "--denoise-motion-history") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.denoiseMotionHistory);
            if (error != std::errc{} || last != value.data() + value.size() || options.denoiseMotionHistory < 0) {
                return makeError("--denoise-motion-history needs a number of 0 or more, got '{}'", value);
            }
            options.denoiseMotionSeconds = 0.0F;
        } else if (arg == "--denoise-motion-seconds") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.denoiseMotionSeconds);
            if (error != std::errc{} || last != value.data() + value.size() ||
                !(options.denoiseMotionSeconds >= 0.0F)) {
                return makeError("--denoise-motion-seconds needs a number of 0 or more, got '{}'", value);
            }
        } else if (arg == "--di-reuse-order") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), options.diReuseOrder);
            if (error != std::errc{} || last != value.data() + value.size() || options.diReuseOrder > 2) {
                return makeError("--di-reuse-order needs a number from 0 to 2, got '{}'", value);
            }
        } else if (arg == "--glass-gather-candidates") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.glassGatherCandidates);
            if (error != std::errc{} || last != value.data() + value.size() || options.glassGatherCandidates < 0 ||
                options.glassGatherCandidates > 64) {
                return makeError("--glass-gather-candidates needs a number from 0 to 64, got '{}'", value);
            }
        } else if (arg == "--glass-tree-candidates") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.glassTreeCandidates);
            if (error != std::errc{} || last != value.data() + value.size() || options.glassTreeCandidates < 1 ||
                options.glassTreeCandidates > 64) {
                return makeError("--glass-tree-candidates needs a number from 1 to 64, got '{}'", value);
            }
        } else if (arg == "--glass-layer-firefly-history") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.glassLayerFireflyHistoryFrames);
            if (error != std::errc{} || last != value.data() + value.size() ||
                options.glassLayerFireflyHistoryFrames < 0 || options.glassLayerFireflyHistoryFrames > 65535) {
                return makeError("--glass-layer-firefly-history needs a number from 0 to 65535, got '{}'", value);
            }
        } else if (arg == "--glass-layer-filter") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.glassLayerFilterSteps);
            if (error != std::errc{} || last != value.data() + value.size() || options.glassLayerFilterSteps > 6) {
                return makeError("--glass-layer-filter needs a number from 0 to 6, got '{}'", value);
            }
        } else if (arg == "--history-fix-frames" || arg == "--glow-max-side") {
            const bool glow = arg == "--glow-max-side";
            uint32_t& target = glow ? options.glowMaxSide : options.historyFixFrames;
            const uint32_t least = glow ? 2 : 0;
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), target);
            if (error != std::errc{} || last != value.data() + value.size() || target < least || target > 32) {
                return makeError("{} needs a number from {} to 32, got '{}'", arg, least, value);
            }
        } else if (arg == "--cache-termination-alpha" || arg == "--specular-lobe" || arg == "--light-only-mis-alpha" ||
                   arg == "--light-only-candidate-alpha" || arg == "--spatial-filter-normal-power" ||
                   arg == "--spatial-filter-luminance-sigma" || arg == "--lobe-pixel-footprint") {
            // One branch for the seven: another else-if passes MSVC's nesting limit (C1061).
            const bool lobe = arg == "--specular-lobe" || arg == "--lobe-pixel-footprint";
            const bool normalPower = arg == "--spatial-filter-normal-power";
            const bool luminanceSigma = arg == "--spatial-filter-luminance-sigma";
            float& target = arg == "--lobe-pixel-footprint"         ? options.lobePixelFootprint
                            : lobe                                  ? options.denoiseSpecularLobe
                            : normalPower                           ? options.spatialFilterNormalPower
                            : luminanceSigma                        ? options.spatialFilterLuminanceSigma
                            : arg == "--light-only-mis-alpha"       ? options.lightOnlyMisAlpha
                            : arg == "--light-only-candidate-alpha" ? options.lightOnlyCandidateAlpha
                                                                    : options.cacheTerminationAlpha;
            const float least = luminanceSigma ? 0.25F : 0.0F;
            const float most = lobe ? 4.0F : (normalPower ? 1024.0F : (luminanceSigma ? 1000.0F : 1.0F));
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), target);
            if (error != std::errc{} || last != value.data() + value.size() || !(target >= least) || target > most) {
                return makeError("{} needs a number from {} to {}, got '{}'", arg, least, most, value);
            }
        } else if (arg == "--cache-self-training") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.cacheSelfTraining);
            if (error != std::errc{} || last != value.data() + value.size() || !(options.cacheSelfTraining >= 0.0F) ||
                options.cacheSelfTraining > 1.0F) {
                return makeError("--cache-self-training needs a share from 0 to 1, got '{}'", value);
            }
        } else if (arg == "--cache-self-training-depth") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.cacheSelfTrainingDepth);
            if (error != std::errc{} || last != value.data() + value.size() || options.cacheSelfTrainingDepth < 1 ||
                options.cacheSelfTrainingDepth > 8) {
                return makeError("--cache-self-training-depth needs a vertex from 1 to 8, got '{}'", value);
            }
        } else if (arg == "--cache-pixels-per-cell") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.cachePixelsPerCell);
            if (error != std::errc{} || last != value.data() + value.size() || !(options.cachePixelsPerCell >= 1.0F) ||
                options.cachePixelsPerCell > 256.0F) {
                return makeError("--cache-pixels-per-cell needs a number of pixels from 1 to 256, got '{}'", value);
            }
        } else if (arg == "--cache-training-tile") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.cacheTrainingTile);
            if (error != std::errc{} || last != value.data() + value.size() ||
                options.cacheTrainingTile < renderer::kMinCacheTrainingTile ||
                options.cacheTrainingTile > renderer::kMaxCacheTrainingTile) {
                return makeError("--cache-training-tile needs a tile side from {} to {} pixels, got '{}'",
                                 renderer::kMinCacheTrainingTile, renderer::kMaxCacheTrainingTile, value);
            }
        } else if (arg == "--realtime-spp") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.samplesPerPixel);
            if (error != std::errc{} || last != value.data() + value.size() || options.samplesPerPixel < 1 ||
                options.samplesPerPixel > kMaxRealtimeSamplesPerPixel) {
                return makeError("--realtime-spp needs 1 to {}, got '{}'", kMaxRealtimeSamplesPerPixel, value);
            }
        } else if (arg == "--indirect-bounces") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.indirectBounces);
            if (error != std::errc{} || last != value.data() + value.size() ||
                options.indirectBounces > renderer::kMaxIndirectBounces) {
                return makeError("--indirect-bounces needs 0 to {}, got '{}'", renderer::kMaxIndirectBounces, value);
            }
        } else if (arg == "--size") {
            if (i + 1 == args.size()) {
                return makeError("--size needs WxH, such as 2560x1440");
            }
            const std::string_view value = args[++i];
            const size_t x = value.find('x');
            const std::string_view widthText = value.substr(0, x);
            const std::string_view heightText = x == std::string_view::npos ? std::string_view() : value.substr(x + 1);
            uint32_t width = 0;
            uint32_t height = 0;
            const bool parsed =
                !heightText.empty() &&
                std::from_chars(widthText.data(), widthText.data() + widthText.size(), width).ec == std::errc{} &&
                std::from_chars(heightText.data(), heightText.data() + heightText.size(), height).ec == std::errc{};
            if (!parsed || width == 0 || height == 0 || width > 16384 || height > 16384) {
                return makeError("--size needs WxH with sides from 1 to 16384, got '{}'", value);
            }
            options.headlessSize = {.width = width, .height = height};
        } else if (arg == "--render-height") {
            if (i + 1 == args.size()) {
                return makeError("--render-height needs a height in pixels");
            }
            const std::string_view value = args[++i];
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), options.renderHeight);
            if (error != std::errc{} || last != value.data() + value.size() || options.renderHeight > 8192) {
                return makeError("--render-height needs a height from 0 (native) to 8192, got '{}'", value);
            }
        } else if (arg == "--spp") {
            if (i + 1 == args.size()) {
                return makeError("--spp needs a number of samples");
            }
            const std::string_view value = args[++i];
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), options.sampleLimit);
            if (error != std::errc{} || last != value.data() + value.size() || options.sampleLimit == 0 ||
                options.sampleLimit > renderer::kReferenceMaxSamples) {
                return makeError("--spp needs a number from 1 to {}, got '{}'", renderer::kReferenceMaxSamples, value);
            }
        } else if (arg == "--environment") {
            if (i + 1 == args.size()) {
                return makeError("--environment needs a radiance");
            }
            const std::string_view value = args[++i];
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), options.environment);
            if (error != std::errc{} || last != value.data() + value.size() || !std::isfinite(options.environment) ||
                options.environment < 0.0F) {
                return makeError("--environment needs a radiance of 0 or more, got '{}'", value);
            }
        } else if (arg == "--light-selection") {
            if (i + 1 == args.size()) {
                return makeError("--light-selection needs alias or bvh");
            }
            const std::string_view value = args[++i];
            const auto found = std::ranges::find(renderer::kLightSelectionNames, value);
            if (found == renderer::kLightSelectionNames.end()) {
                return makeError("--light-selection needs alias or bvh, got '{}'", value);
            }
            options.lightSelection =
                static_cast<renderer::LightSelection>(found - renderer::kLightSelectionNames.begin());
        } else if (arg == "--triangle-sampling") {
            if (i + 1 == args.size()) {
                return makeError("--triangle-sampling needs area or solid-angle");
            }
            const std::string_view value = args[++i];
            const auto found = std::ranges::find(renderer::kTriangleSamplingNames, value);
            if (found == renderer::kTriangleSamplingNames.end()) {
                return makeError("--triangle-sampling needs area or solid-angle, got '{}'", value);
            }
            options.triangleSampling =
                static_cast<renderer::TriangleSampling>(found - renderer::kTriangleSamplingNames.begin());
        } else if (arg == "--light-group") {
            if (i + 1 == args.size()) {
                return makeError("--light-group needs name=r,g,b");
            }
            const std::string_view value = args[++i];
            const size_t equals = value.find('=');
            if (equals == std::string_view::npos || equals == 0) {
                return makeError("--light-group needs name=r,g,b or name=v, got '{}'", value);
            }
            std::vector<float> numbers;
            for (size_t start = equals + 1; start <= value.size();) {
                const size_t end = std::min(value.find(',', start), value.size());
                const std::string_view part = value.substr(start, end - start);
                float number = 0.0F;
                const auto [last, error] = std::from_chars(part.data(), part.data() + part.size(), number);
                if (error != std::errc{} || last != part.data() + part.size() || !std::isfinite(number) ||
                    number < 0.0F) {
                    return makeError("--light-group: '{}' isn't a number of 0 or more", part);
                }
                numbers.push_back(number);
                start = end + 1;
            }
            if (numbers.size() != 1 && numbers.size() != 3) {
                return makeError("--light-group needs one or three numbers after the name, got '{}'", value);
            }
            options.lightGroups.emplace_back(std::string(value.substr(0, equals)),
                                             numbers.size() == 1 ? float3{numbers[0], numbers[0], numbers[0]}
                                                                 : float3{numbers[0], numbers[1], numbers[2]});
        } else if (arg == "--animation") {
            if (i + 1 == args.size()) {
                return makeError("--animation needs a clip name or index");
            }
            options.animation = std::string(args[++i]);
        } else if (arg == "--time" || arg == "--time-step") {
            if (i + 1 == args.size()) {
                return makeError("{} needs a number of seconds", arg);
            }
            const std::string_view value = args[++i];
            float time = 0.0F;
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), time);
            if (error != std::errc{} || last != value.data() + value.size() || !std::isfinite(time)) {
                return makeError("{} needs a number of seconds, got '{}'", arg, value);
            }
            (arg == "--time" ? options.time : options.timeStep) = time;
        } else if (arg == "--reference-exr") {
            if (i + 1 == args.size()) {
                return makeError("--reference-exr needs an .exr file");
            }
            options.referenceExr = std::filesystem::path(args[++i]);
        } else if (arg == "--seed") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] = std::from_chars(value.data(), value.data() + value.size(), options.seed);
            if (error != std::errc{} || last != value.data() + value.size()) {
                return makeError("--seed needs a whole number, got '{}'", value);
            }
        } else if (arg == "--screenshot") {
            if (i + 1 == args.size()) {
                return makeError("--screenshot needs a .png file");
            }
            options.screenshot = std::filesystem::path(args[++i]);
        } else if (arg == "--screenshot-frames") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [last, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.screenshotFrames);
            if (error != std::errc{} || last != value.data() + value.size() || options.screenshotFrames == 0) {
                return makeError("--screenshot-frames needs a positive whole number, got '{}'", value);
            }
        } else if (arg == "--replay-path" && i + 1 < args.size()) {
            options.replayPath = std::filesystem::path(args[++i]);
        } else if (arg == "--view") {
            if (i + 1 == args.size()) {
                return makeError("--view needs a view name");
            }
            const std::string_view name = args[++i];
            const std::optional<renderer::DebugView> view = parseView(name);
            if (!view) {
                return makeError("unknown view '{}' (see --help)", name);
            }
            options.view = *view;
            viewGiven = true;
        } else if (arg == "--sync") {
            if (i + 1 == args.size()) {
                return makeError("--sync needs a mode: conservative or precise");
            }
            const std::string_view mode = args[++i];
            if (mode == "conservative") {
                options.syncMode = graph::SyncMode::Conservative;
            } else if (mode == "precise") {
                options.syncMode = graph::SyncMode::Precise;
            } else {
                return makeError("--sync needs conservative or precise, got '{}'", mode);
            }
        } else if (arg == "--help" || arg == "-h") {
            options.showHelp = true;
        } else if (arg == "--camera-motion-frames") {
            if (i + 1 == args.size()) {
                return makeError("--camera-motion-frames needs a number");
            }
            const std::string_view value = args[++i];
            uint32_t parsed = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
            if (error != std::errc{} || end != value.data() + value.size()) {
                return makeError("--camera-motion-frames needs a number, got '{}'", value);
            }
            options.cameraMotionFrames = parsed;
        } else if (arg == "--camera-motion-start") {
            if (i + 1 == args.size()) {
                return makeError("--camera-motion-start needs a number");
            }
            const std::string_view value = args[++i];
            uint32_t parsed = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
            if (error != std::errc{} || end != value.data() + value.size()) {
                return makeError("--camera-motion-start needs a number, got '{}'", value);
            }
            options.cameraMotionStart = parsed;
        } else if (arg == "--frames") {
            if (i + 1 == args.size()) {
                return makeError("--frames needs a number");
            }
            const std::string_view value = args[++i];
            uint32_t parsed = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
            if (error != std::errc{} || end != value.data() + value.size() || parsed == 0) {
                return makeError("--frames needs a positive number, got '{}'", value);
            }
            frames = parsed;
        } else if (arg == "--pipeline-threads") {
            if (i + 1 == args.size()) {
                return makeError("--pipeline-threads needs a number");
            }
            const std::string_view value = args[++i];
            uint32_t parsed = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
            if (error != std::errc{} || end != value.data() + value.size()) {
                return makeError("--pipeline-threads needs a number, got '{}'", value);
            }
            options.pipelineThreads = parsed;
        } else if (arg == "--exercise-every") {
            if (i + 1 == args.size()) {
                return makeError("--exercise-every needs a number");
            }
            const std::string_view value = args[++i];
            uint32_t parsed = 0;
            const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
            if (error != std::errc{} || end != value.data() + value.size() || parsed < kExerciseMinimumPeriod) {
                return makeError("--exercise-every needs a number of frames from {}, got '{}'", kExerciseMinimumPeriod,
                                 value);
            }
            options.exerciseEvery = parsed;
        } else if (arg == "--memory-budget") {
            const std::string_view value = i + 1 < args.size() ? std::string_view(args[++i]) : std::string_view();
            const auto [end, error] =
                std::from_chars(value.data(), value.data() + value.size(), options.memoryBudgetMiB);
            if (error != std::errc{} || end != value.data() + value.size() || options.memoryBudgetMiB == 0) {
                return makeError("--memory-budget needs a number of MiB above 0, got '{}'", value);
            }
        } else {
            return makeError("unknown option '{}'", arg);
        }
    }
    if (int{options.reference} + int{options.prototype} + int{options.realtime} > 1) {
        return makeError("--reference, --prototype and --realtime are different modes: pick one");
    }
    if (options.headless && options.exerciseResize) {
        return makeError("--exercise-resize needs a window");
    }
    if (options.headless && options.fullscreen) {
        return makeError("--fullscreen needs a window");
    }
    if (options.headless && options.walk) {
        return makeError("--walk needs a window");
    }
    if (options.exerciseEvery != 0 && !options.exerciseResize && !options.exercisePackages) {
        return makeError("--exercise-every needs --exercise-resize or --exercise-packages");
    }
    if (options.exercisePackages && options.scenes.empty()) {
        return makeError("--exercise-packages needs a --scene");
    }
    if (!options.lightGroups.empty() && options.scenes.empty()) {
        return makeError("--light-group needs a --scene");
    }
    if (options.referenceExr && (!frames || !options.reference)) {
        return makeError("--reference-exr needs --reference and --frames: it saves the last frame's means");
    }
    if (options.screenshot && !frames) {
        return makeError("--screenshot needs --frames: it saves the last one");
    }
    if (options.screenshotFrames > 1 && !options.screenshot) {
        return makeError("--screenshot-frames needs --screenshot: it names the files");
    }
    if (options.cameraMotion && !options.camera) {
        return makeError("--camera-motion needs --camera: it moves from that start");
    }
    if ((options.cameraMotionFrames || options.cameraMotionStart > 0) && !options.cameraMotion) {
        return makeError("--camera-motion-frames and --camera-motion-start need --camera-motion");
    }
    if (options.testPattern && !options.scenes.empty()) {
        return makeError("--test-pattern shows without a --scene: pick one");
    }
    if (options.scenes.empty() && !options.headless && !options.testPattern) {
        std::filesystem::path scene = resolvePackagePath("backrooms");
        if (!std::filesystem::exists(scene)) {
            log::warning(
                "the Backrooms isn't at {}: put backrooms.vcscene from the release download there, or name another "
                "package with --scene; opening the Cornell box",
                scene.string());
            scene = resolvePackagePath("cornell_box");
        }
        options.scenes.push_back(std::move(scene));
        options.realtime = options.realtime || (!options.reference && !options.prototype && !viewGiven);
    }
    options.frameLimit = frames.value_or(options.headless ? 1 : 0);
    options.replayLength = options.replayPath && options.headless && !frames;
    return options;
}

template <typename... Args>
void text(std::format_string<Args...> format, Args&&... args) {
    const std::string line = std::format(format, std::forward<Args>(args)...);
    ImGui::TextUnformatted(line.c_str(), line.c_str() + line.size());
}

// Where the camera starts: the package's first camera, or one framing everything the scene places.
struct StartingView {
    float3x4 viewToWorld = identity<3, 4>();
    float verticalFov = std::numbers::pi_v<float> / 3.0F;
    float speed = 1.0F;     // meters per second: about a quarter of the scene's size per second
    float depthMax = 10.0F; // for the depth view
};

StartingView startingView(const scene::Package& package) {
    float3 low{1e30F, 1e30F, 1e30F};
    float3 high{-1e30F, -1e30F, -1e30F};
    for (const scene::MeshInstance& placed : scene::collectMeshInstances(package)) {
        for (const scene::Primitive& primitive : package.meshes[placed.mesh].primitives) {
            for (uint32_t corner = 0; corner < 8; ++corner) {
                const float3 point{(corner & 1U) != 0 ? primitive.bounds.max.x : primitive.bounds.min.x,
                                   (corner & 2U) != 0 ? primitive.bounds.max.y : primitive.bounds.min.y,
                                   (corner & 4U) != 0 ? primitive.bounds.max.z : primitive.bounds.min.z};
                const float3 world = transformPoint(placed.objectToWorld, point);
                low = min(low, world);
                high = max(high, world);
            }
        }
    }
    const float3 center = (low + high) * 0.5F;
    const float radius = std::max(length(high - low) * 0.5F, 0.01F);
    StartingView view{.speed = std::max(radius * 0.25F, 0.1F)};
    const std::vector<float3x4> world = scene::computeWorldTransforms(package);
    for (uint32_t node = 0; node < package.nodes.size(); ++node) {
        if (package.nodes[node].camera != scene::kNone) {
            view.viewToWorld = world[node];
            view.verticalFov = package.cameras[package.nodes[node].camera].verticalFov;
            const float3 position{world[node][0].w, world[node][1].w, world[node][2].w};
            view.depthMax = length(position - center) + radius;
            return view;
        }
    }
    // No camera: back off along +z until the bounding sphere fits the vertical field of view.
    const float distance = radius / std::sin(0.5F * view.verticalFov);
    view.viewToWorld = makeTranslation(center + float3{0.0F, 0.0F, distance});
    view.depthMax = distance + radius;
    return view;
}

// --- The panel's building blocks ---

// A section title in the panel: Plex Mono SemiBold where it loaded, over the palette's red rule.
void sectionTitle(const char* label) {
    ImFont* font = Gui::sectionFont();
    if (font != nullptr) {
        ImGui::PushFont(font, 0.0F);
    }
    ImGui::SeparatorText(label);
    if (font != nullptr) {
        ImGui::PopFont();
    }
}

// A group of settings that folds away; `open` is its state on the first frame.
bool collapsible(const char* label, bool open = false) {
    return ImGui::CollapsingHeader(label, open ? ImGuiTreeNodeFlags_DefaultOpen : 0);
}

// Finer settings inside a group, folded by default.
bool advanced(const char* id) {
    return ImGui::TreeNodeEx(id, ImGuiTreeNodeFlags_SpanAvailWidth, "Advanced");
}

// A two-column readout: labels on the left, values on the right.
constexpr float kReadoutLabelEms = 8.0F;

bool beginReadout(const char* id) {
    if (!ImGui::BeginTable(id, 2, ImGuiTableFlags_SizingFixedFit)) {
        return false;
    }
    // A fixed label width: the panel wraps text, and an auto-fit column wrapped its labels a letter to a line.
    ImGui::TableSetupColumn("label", ImGuiTableColumnFlags_WidthFixed, ImGui::GetFontSize() * kReadoutLabelEms);
    ImGui::TableSetupColumn("value", ImGuiTableColumnFlags_WidthStretch);
    return true;
}

template <typename... Args>
void readout(const char* label, std::format_string<Args...> format, Args&&... args) {
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TextDisabled("%s", label);
    ImGui::TableNextColumn();
    text(format, std::forward<Args>(args)...);
}

// A renderer name as the UI shows it: the command line's lowercase, hyphenated names in sentence case, and the few
// proper names as they're written.
std::string displayName(std::string_view name) {
    static constexpr std::array<std::pair<std::string_view, std::string_view>, 5> kProper = {{
        {"gt7", "GT7"},
        {"agx", "AgX"},
        {"pbr-neutral", "PBR Neutral"},
        {"atrous", "A-trous"},
        {"bvh", "BVH"},
    }};
    for (const auto& [from, to] : kProper) {
        if (name == from) {
            return std::string(to);
        }
    }
    std::string shown(name);
    std::ranges::replace(shown, '-', ' ');
    if (!shown.empty() && shown[0] >= 'a' && shown[0] <= 'z') {
        shown[0] = static_cast<char>(shown[0] - 'a' + 'A');
    }
    return shown;
}

// A combo over one of the renderer's name tables, for an enum stored as its index.
template <typename Enum, size_t N>
void enumCombo(const char* label, Enum& value, const std::array<const char*, N>& names) {
    auto index = static_cast<size_t>(value);
    if (ImGui::BeginCombo(label, displayName(names[index]).c_str())) {
        for (size_t i = 0; i < names.size(); ++i) {
            ImGui::PushID(static_cast<int>(i));
            const bool picked = ImGui::Selectable(displayName(names[i]).c_str(), index == i);
            ImGui::PopID();
            if (picked) {
                index = i;
            }
        }
        ImGui::EndCombo();
    }
    value = static_cast<Enum>(index);
}

// The real-time tabs' settings exist in the real-time frame only, and not in its reprojection view.
bool realtimeControls(const ReferenceControls& reference) {
    if (reference.enabled || !reference.realtime) {
        ImGui::TextDisabled("Available in the real-time path tracer (View tab, Mode).");
        return false;
    }
    if (reference.realtimeView == renderer::RealtimeView::Reprojection) {
        ImGui::TextDisabled("The reprojection output has no lighting to set.");
        return false;
    }
    return true;
}

// --- The camera path recorder (decision 0095) ---

// F8 or the button starts and stops a recording, F9 or the button marks the frame on screen as showing the problem.
// Stopping writes the path under out/recordings and offers its summary for the clipboard, to paste into a
// bug report; --replay-path and the ghosting suite replay it.
struct PathRecorder {
    std::string arguments;
    bool recording = false;
    renderer::CameraPath path;
    std::filesystem::path saved;
    std::string summary;
    std::string error;
};

// The scene's packages now, by name in load order: the ones the UI loaded included, not only the command line's.
std::vector<std::string> packageNames(const scene::GpuScene& scene) {
    std::vector<std::string> names;
    for (const scene::PackageId id : scene.packages()) {
        names.push_back(scene.name(id));
    }
    return names;
}

void startRecording(PathRecorder& recorder, const scene::GpuScene& scene) {
    recorder.recording = true;
    recorder.path = {.packages = packageNames(scene), .arguments = recorder.arguments, .frames = {}};
}

void stopRecording(PathRecorder& recorder, const scene::GpuScene& scene) {
    recorder.recording = false;
    const auto now = std::chrono::floor<std::chrono::seconds>(std::chrono::system_clock::now());
    recorder.saved =
        std::filesystem::current_path() / "out" / "recordings" / std::format("camera-path-{:%Y%m%d-%H%M%S}.txt", now);
    if (auto written = renderer::writeCameraPath(recorder.saved, recorder.path); !written) {
        recorder.error = written.error().message;
        recorder.saved.clear();
        return;
    }
    recorder.error = packageNames(scene) == recorder.path.packages
                         ? std::string()
                         : "The scene's packages changed while recording; the path lists those at its start.";
    recorder.summary = renderer::describeCameraPath(recorder.path, recorder.saved);
}

void markFrame(PathRecorder& recorder) {
    if (recorder.recording && !recorder.path.frames.empty()) {
        recorder.path.frames.back().marked = true; // the frame on screen when it was pressed
    }
}

// The recorder's hotkeys, every frame, whatever tab is open and with the UI hidden.
void updateRecorderKeys(PathRecorder& recorder, const scene::GpuScene& scene) {
    if (ImGui::IsKeyPressed(ImGuiKey_F8, false)) {
        if (recorder.recording) {
            stopRecording(recorder, scene);
        } else {
            startRecording(recorder, scene);
        }
    }
    if (ImGui::IsKeyPressed(ImGuiKey_F9, false)) {
        markFrame(recorder);
    }
}

int64_t markedFrames(const PathRecorder& recorder) {
    return std::ranges::count_if(recorder.path.frames,
                                 [](const renderer::CameraPathFrame& frame) { return frame.marked; });
}

void drawRecorderControls(PathRecorder& recorder, const scene::GpuScene& scene) {
    if (!recorder.recording) {
        if (ImGui::Button("Record (F8)")) {
            startRecording(recorder, scene);
        }
    } else {
        ImGui::PushStyleColor(ImGuiCol_Button, palette::kRed);
        const bool stop = ImGui::Button("Stop (F8)");
        ImGui::PopStyleColor();
        ImGui::SameLine();
        if (ImGui::Button("Mark frame (F9)")) {
            markFrame(recorder);
        }
        if (stop) {
            stopRecording(recorder, scene);
        }
    }
    if (recorder.recording && beginReadout("recording")) {
        readout("Frames", "{} ({} marked)", recorder.path.frames.size(), markedFrames(recorder));
        ImGui::EndTable();
    }
    if (!recorder.saved.empty() && !recorder.recording) {
        if (ImGui::Button("Copy summary")) {
            ImGui::SetClipboardText(recorder.summary.c_str());
        }
        ImGui::SameLine();
        ImGui::TextDisabled("%s", recorder.saved.filename().string().c_str());
    }
    if (!recorder.error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette::kRed);
        text("{}", recorder.error);
        ImGui::PopStyleColor();
    }
}

// --- Scene tab ---

void drawAnimationControls(Playback& playback, std::span<const scene::Animation> clips) {
    const auto clipName = [&](uint32_t clip) -> std::string {
        return clip < clips.size() ? std::format("{}: {}", clip, clips[clip].name) : std::string("None (rest pose)");
    };
    if (ImGui::BeginCombo("Clip", clipName(playback.clip).c_str())) {
        if (ImGui::Selectable(clipName(scene::kNone).c_str(), playback.clip == scene::kNone)) {
            playback.clip = scene::kNone;
        }
        for (uint32_t clip = 0; clip < clips.size(); ++clip) {
            if (ImGui::Selectable(clipName(clip).c_str(), playback.clip == clip)) {
                playback.clip = clip;
                playback.time = 0.0F;
            }
        }
        ImGui::EndCombo();
    }
    if (playback.clip < clips.size()) {
        ImGui::Checkbox("Play", &playback.playing);
        ImGui::SliderFloat("Speed##animation", &playback.speed, -2.0F, 2.0F, "%.2fx");
        ImGui::SliderFloat("Time (s)", &playback.time, 0.0F, scene::animationDuration(clips[playback.clip]), "%.3f");
    }
}

void drawPackageControls(const scene::GpuScene& scene, PackageControls& packages) {
    for (const scene::PackageId id : scene.packages()) {
        ImGui::PushID(static_cast<int>(id.index()));
        text("{}", scene.name(id));
        ImGui::SameLine();
        if (ImGui::SmallButton("Unload")) {
            packages.unload = id;
        }
        ImGui::PopID();
    }
    // The build's cooked packages, listed when the list opens (cooking can add some while the app runs).
    if (ImGui::BeginCombo("Add package", "Choose...")) {
        for (const std::string& name : cookedPackageNames()) {
            if (ImGui::Selectable(name.c_str())) {
                packages.load = name;
            }
        }
        ImGui::EndCombo();
    }
    if (!packages.error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette::kRed);
        text("{}", packages.error);
        ImGui::PopStyleColor();
    }
}

// A swatch and a dimmer per named group; the default group (always 1) isn't listed.
void drawLightGroupControls(const scene::GpuScene& scene, LightGroupControls& controls) {
    const std::span<const scene::LightGroup> groups = scene.lightGroups();
    if (groups.size() <= 1) {
        return;
    }
    sectionTitle("Light groups");
    for (size_t i = 1; i < groups.size(); ++i) {
        const scene::LightGroup& lightGroup = groups[i];
        const auto [entry, added] = controls.groups.try_emplace(lightGroup.name);
        LightGroupControls::Group& state = entry->second;
        if (added) {
            const float peak = std::max({lightGroup.multiplier.x, lightGroup.multiplier.y, lightGroup.multiplier.z});
            state = peak > 0.0F ? LightGroupControls::Group{.color = lightGroup.multiplier / peak, .dimmer = peak}
                                : LightGroupControls::Group{.dimmer = 0.0F};
        }
        ImGui::PushID(static_cast<int>(i));
        bool changed = ImGui::ColorEdit3("##color", &state.color.x, ImGuiColorEditFlags_NoInputs);
        ImGui::SameLine();
        changed |= ImGui::DragFloat(lightGroup.name.c_str(), &state.dimmer, 0.01F, 0.0F, 1000.0F, "%.3f");
        ImGui::PopID();
        if (changed) {
            controls.requests.emplace_back(lightGroup.name, state.color * std::max(state.dimmer, 0.0F));
        }
    }
}

// A value rounded to the tenth it shows, so a small negative reads 0.0 rather than -0.0 (+ 0 clears the sign).
float tenths(float value) {
    return (std::round(value * 10.0F) / 10.0F) + 0.0F;
}

// The camera speed as the wheel leaves it: round steps, a tenth of the decade with Ctrl (CameraController).
std::string speedText(float speed) {
    return speed >= 10.0F  ? std::format("{:.0f} m/s", speed)
           : speed >= 1.0F ? std::format("{:.1f} m/s", speed)
                           : std::format("{:.2f} m/s", speed);
}

// The keys, as a reference table, folded by default.
void drawControlsHelp() {
    if (!collapsible("Controls")) {
        return;
    }
    if (beginReadout("keys")) {
        readout("Look", "Right mouse button");
        readout("Move", "W A S D, Q E");
        readout("Move faster", "Shift");
        readout("Camera speed", "Mouse wheel (Ctrl: fine)");
        readout("Walk / fly", "V");
        readout("Record path", "F8 (F9 marks a frame)");
        readout("Fullscreen", "F12");
        readout("Hide the UI", "Tab");
        readout("Quit", "Escape (walking: twice)");
        ImGui::EndTable();
    }
}

// The device, the display and the checks the build runs, in three lines.
void drawSystemSection(const rhi::Device& device, const rhi::FrameScheduler& frames, renderer::Renderer& renderer,
                       bool validation, bool& fullscreen) {
    sectionTitle("System");
    if (!beginReadout("system")) {
        return;
    }
    readout("GPU", "{}", device.name());
    if (const rhi::Swapchain* swapchain = frames.swapchain(); swapchain != nullptr) {
        readout("Display", "{} x {}, FIFO", swapchain->extent().width, swapchain->extent().height);
        ImGui::SameLine(0.0F, ImGui::GetFontSize() * 2.0F);
        ImGui::Checkbox("Fullscreen", &fullscreen);
        ImGui::SetItemTooltip("%s", !fullscreen              ? "F12 toggles it."
                                    : swapchain->exclusive() ? "Exclusive fullscreen. F12 toggles it."
                                    : swapchain->supportsExclusive()
                                        ? "Borderless: exclusive was refused. F12 toggles it."
                                        : "Borderless. F12 toggles it.");
    }
    const rhi::Device::VideoMemory memory = device.videoMemory();
    constexpr double kGigabyte = 1024.0 * 1024.0 * 1024.0;
    readout("Video memory", "{:.2f} of {:.2f} GB", static_cast<double>(memory.usage) / kGigabyte,
            static_cast<double>(memory.budget) / kGigabyte);
    ImGui::SetItemTooltip("%s", "This process's use of the GPU's own memory, against the budget the driver gives it.");
    if (const renderer::MemoryStepDown& steps = renderer.memoryStepDown(); steps.steppedDown() || !steps.fits) {
        readout("Stepped down", "{}{}", renderer::describeMemorySteps(steps), steps.fits ? "" : " (still over)");
        ImGui::SetItemTooltip("%s", "The real-time frame didn't fit the video memory budget less a 10% margin, so it "
                                    "renders with less, in a fixed order: half-resolution indirect light, the "
                                    "half-precision direction history, then a lower render height (decision 0231).");
    }
    readout("Validation", "{}", validation ? "Core + sync" : "Off");
    ImGui::SameLine(0.0F, ImGui::GetFontSize() * 2.0F);
    ImGui::TextDisabled("NaN checks");
    ImGui::SameLine();
    text("{}", renderer.finiteChecks() ? "On" : "Off");
    ImGui::EndTable();
}

// The camera: its pose as a readout (one decimal) with the view's arguments for the clipboard (each loaded package's
// --scene, by the name a cooked package is loaded by, and --camera at full precision), then walking and the movement
// settings, with the keys beside them.
void drawCameraSection(const scene::GpuScene& scene, const CameraController& camera, WalkMode* walk) {
    sectionTitle("Camera");
    // While walking, the walker's eye: the free camera holds the pose it had when the walk began.
    const std::optional<WalkMode::Pose> walking = walk != nullptr ? walk->pose() : std::nullopt;
    constexpr float kDegrees = 180.0F / std::numbers::pi_v<float>;
    const float3 position = walking ? walking->eye : camera.position();
    const float yaw = walking ? walking->yaw * kDegrees : camera.yawDegrees();
    const float pitch = walking ? walking->pitch * kDegrees : camera.pitchDegrees();
    if (beginReadout("camera")) {
        readout("Position", "{:.1f}, {:.1f}, {:.1f}", tenths(position.x), tenths(position.y), tenths(position.z));
        readout("Yaw, pitch", "{:.1f}°, {:.1f}°", tenths(yaw), tenths(pitch));
        readout("Speed", "{}", speedText(camera.speed()));
        ImGui::EndTable();
    }
    if (ImGui::Button("Copy view")) {
        std::string arguments;
        for (const scene::PackageId id : scene.packages()) {
            arguments += std::format("--scene {} ", scene.name(id));
        }
        arguments += std::format("--camera \"{:.4f},{:.4f},{:.4f},{:.3f},{:.3f}\"", position.x, position.y, position.z,
                                 yaw, pitch);
        ImGui::SetClipboardText(arguments.c_str());
    }
    ImGui::SetItemTooltip("Copies the scene and camera as command-line arguments, the camera at full precision "
                          "(walking: the walker's eye).");
    if (walk != nullptr) {
        walk->drawControls();
    }
    drawControlsHelp();
}

void drawGeneralTab(const rhi::Device& device, const rhi::FrameScheduler& frames, renderer::Renderer& renderer,
                    bool validation, bool& fullscreen, const CameraController* camera, const scene::GpuScene* scene,
                    PackageControls& packages, LightGroupControls& lightGroups, Playback& playback, WalkMode* walk,
                    PathRecorder& recorder) {
    drawSystemSection(device, frames, renderer, validation, fullscreen);
    if (scene == nullptr || camera == nullptr) {
        return;
    }
    drawCameraSection(*scene, *camera, walk);
    sectionTitle("Camera path");
    drawRecorderControls(recorder, *scene);
    sectionTitle("Scene");
    const scene::GpuSceneStats stats = scene->stats();
    if (beginReadout("scene")) {
        readout("Meshes", "{} ({} instances, {} skinned)", stats.meshes, stats.instances, stats.skinnedInstances);
        readout("Materials", "{} ({} textures)", stats.materials, stats.textures);
        readout("BLAS", "{:.2f} MB{}", static_cast<double>(stats.blasBytes) / (1024.0 * 1024.0),
                stats.compacted ? " (compacted)" : "");
        ImGui::EndTable();
    }
    drawPackageControls(*scene, packages);
    drawLightGroupControls(*scene, lightGroups);
    if (scene->contains(packages.animated) && !scene->animations(packages.animated).empty()) {
        sectionTitle("Animation");
        drawAnimationControls(playback, scene->animations(packages.animated));
    }
}

// --- View tab ---

void drawReferenceControls(ReferenceControls& reference, uint32_t samples) {
    if (beginReadout("reference")) {
        readout("Samples", "{} of {} per pixel", samples, reference.sampleLimit);
        ImGui::EndTable();
    }
    enumCombo("Component", reference.component, renderer::kReferenceComponentNames);
    enumCombo("Light selection", reference.lightSelection, renderer::kLightSelectionNames);
    enumCombo("Triangle sampling", reference.triangleSampling, renderer::kTriangleSamplingNames);
    ImGui::DragInt("Sample limit", &reference.sampleLimit, 16.0F, 1, static_cast<int>(renderer::kReferenceMaxSamples));
    ImGui::DragFloat("Debug environment", &reference.environment, 0.01F, 0.0F, 100.0F, "%.3f");
    ImGui::SetItemTooltip("A uniform gray environment for escaping rays, in stored units (1 is 100 cd/m²); 0 is off.");
}

// Exposure and tone mapping for the lit and reference views (decisions 0058 and 0059).
void drawPostControls(renderer::PostSettings& post, const std::optional<renderer::ExposureReading>& reading) {
    enumCombo("Tone mapper", post.toneMapper, renderer::kToneMapperNames);
    ImGui::Checkbox("Auto exposure", &post.autoExposure);
    if (post.autoExposure) {
        ImGui::SliderFloat("Compensation (stops)", &post.compensation, -4.0F, 4.0F, "%.2f");
        if (reading && beginReadout("metering")) {
            readout("Metered", "{:.3g} cd/m²", reading->meteredLuminance);
            readout("EV100", "{:.2f} (target {:.2f})", reading->ev100, reading->targetEv100);
            ImGui::EndTable();
        }
        if (advanced("exposure advanced")) {
            enumCombo("Exposure key", post.key, renderer::kExposureKeyNames);
            ImGui::SliderFloat("Dark adaptation (1/s)", &post.darkAdaptationRate, 0.1F, 20.0F, "%.2f",
                               ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Light adaptation (1/s)", &post.lightAdaptationRate, 0.1F, 20.0F, "%.2f",
                               ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Lowest adaptation (cd/m²)", &post.minAdaptationLuminance, 0.01F, 100.0F, "%.2f",
                               ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Highest adaptation (cd/m²)", &post.maxAdaptationLuminance, 10.0F, 100000.0F, "%.0f",
                               ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Center weight", &post.centerWeight, 0.0F, 32.0F, "%.1f");
            ImGui::TreePop();
        }
    } else {
        ImGui::SliderFloat("EV100", &post.ev100, -2.0F, 20.0F, "%.2f");
    }
}

// The trades' presets (decision 0144): choosing one sets its sliders; a slider moved off every preset shows Custom.
void drawPresetCombo(ReferenceControls& reference) {
    const std::optional<renderer::Preset> current = matchingPreset(reference);
    const std::string shown = current ? displayName(renderer::kPresetNames[static_cast<size_t>(*current)]) : "Custom";
    if (ImGui::BeginCombo("Preset", shown.c_str())) {
        for (size_t i = 0; i < renderer::kPresetNames.size(); ++i) {
            const auto preset = static_cast<renderer::Preset>(i);
            if (ImGui::Selectable(displayName(renderer::kPresetNames[i]).c_str(), current == preset)) {
                applyPreset(reference, preset);
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("Balanced is the default. Quality: more spatial neighbors and filter taps, about 8 ms slower "
                          "at 1440p, and 2 samples per pixel (about twice the frame). Performance: half-resolution "
                          "indirect light and fewer light candidates. All but Quality run ReSTIR DI as a checkerboard "
                          "while moving.");
}

// The render resolution, apart from the window's (the presentation resolution): the frame renders at the chosen height,
// its width from the window's aspect ratio, and the present blit scales it to the window, linearly filtered. No
// upscaler: decision 0213 admits only a vendor-neutral, high-quality one.
void drawResolutionCombo(ReferenceControls& reference, VkExtent2D window) {
    static constexpr std::array<uint32_t, 6> kHeights = {0, 2160, 1440, 1080, 900, 720};
    const auto label = [&](uint32_t height) {
        const VkExtent2D size = renderer::renderExtent(window, height);
        return height == 0 ? std::format("Native ({} x {})", size.width, size.height)
                           : std::format("{}p ({} x {})", height, size.width, size.height);
    };
    if (ImGui::BeginCombo("Render resolution", label(reference.renderHeight).c_str())) {
        for (const uint32_t height : kHeights) {
            if (ImGui::Selectable(label(height).c_str(), reference.renderHeight == height)) {
                reference.renderHeight = height;
            }
        }
        ImGui::EndCombo();
    }
    ImGui::SetItemTooltip("The size the frame renders at; the window shows it scaled, linearly filtered (no upscaler "
                          "yet). Native renders at the window's own size.");
}

// The render mode as one choice: the real-time frame, the reference path tracer, or a debug view of the surfaces.
enum class Mode : uint8_t { Realtime, Reference, Debug, Prototype };

Mode currentMode(const ReferenceControls& reference) {
    if (reference.enabled) {
        return Mode::Reference;
    }
    if (reference.realtime) {
        return Mode::Realtime;
    }
    return reference.prototype ? Mode::Prototype : Mode::Debug;
}

void drawViewTab(renderer::DebugViewSettings& view, renderer::PostSettings& post,
                 const std::optional<renderer::ExposureReading>& reading, ReferenceControls& reference,
                 uint32_t referenceSamples, VkExtent2D window) {
    sectionTitle("Mode");
    // The timing prototype (M4) is reached from the command line only (--prototype); it shows here while it runs.
    static constexpr std::array kModeNames = {"Real-time path tracer", "Reference path tracer", "Debug views",
                                              "Timing prototype"};
    const Mode mode = currentMode(reference);
    if (ImGui::BeginCombo("Mode", kModeNames[static_cast<size_t>(mode)])) {
        for (size_t i = 0; i < 3; ++i) {
            if (ImGui::Selectable(kModeNames[i], static_cast<size_t>(mode) == i)) {
                const auto picked = static_cast<Mode>(i);
                reference.enabled = picked == Mode::Reference;
                reference.realtime = picked == Mode::Realtime;
                reference.prototype = false;
            }
        }
        ImGui::EndCombo();
    }
    switch (currentMode(reference)) {
    case Mode::Realtime:
        enumCombo("Output", reference.realtimeView, renderer::kRealtimeViewNames);
        drawPresetCombo(reference);
        break;
    case Mode::Reference:
        drawReferenceControls(reference, referenceSamples);
        break;
    case Mode::Debug:
        enumCombo("Visualization", view.view, renderer::kDebugViewNames);
        if (view.view == renderer::DebugView::Depth) {
            ImGui::DragFloatRange2("Depth range (m)", &view.depthMin, &view.depthMax, 0.01F, 0.0F, 10000.0F);
        }
        break;
    case Mode::Prototype:
        ImGui::Checkbox("Full-resolution indirect", &reference.fullResolutionIndirect);
        break;
    }
    // Every mode renders at it: in the real-time mode, right under the preset.
    drawResolutionCombo(reference, window);
    sectionTitle("Exposure");
    if (reference.enabled || (reference.realtime && reference.realtimeView == renderer::RealtimeView::Lit)) {
        drawPostControls(post, reading);
    } else {
        ImGui::SliderFloat("EV100", &view.ev100, -2.0F, 20.0F, "%.2f");
    }
}

// --- Lighting tab: ReSTIR DI, the indirect path, ReSTIR GI and the radiance cache ---

void drawDirectGroup(ReferenceControls& reference) {
    if (!collapsible("Direct light (ReSTIR DI)", true)) {
        return;
    }
    ImGui::SliderInt("Light candidates", &reference.lightCandidates, 0,
                     static_cast<int>(renderer::kMaxLightCandidates));
    ImGui::Checkbox("BSDF candidate", &reference.bsdfCandidate);
    ImGui::Checkbox("Temporal reuse", &reference.temporalReuse);
    ImGui::Checkbox("Spatial reuse", &reference.spatialReuse);
    if (reference.spatialReuse) {
        ImGui::SliderInt("Spatial neighbors", &reference.spatialNeighbors, 1,
                         static_cast<int>(renderer::kMaxSpatialNeighbors));
    }
    ImGui::Checkbox("Visibility reuse", &reference.visibilityReuse);
    enumCombo("Checkerboard", reference.checkerboard, renderer::kCheckerboardNames);
    ImGui::Checkbox("Light grid", &reference.lightGrid);
    if (reference.lightGrid) {
        ImGui::Checkbox("Light guide", &reference.lightGuide);
    }
    if (!advanced("direct advanced")) {
        return;
    }
    if (reference.bsdfCandidate) {
        ImGui::SliderInt("Near-mirror BSDF candidates", &reference.nearMirrorBsdfCandidates, 1,
                         static_cast<int>(renderer::kMaxBsdfCandidates));
        ImGui::SliderFloat("Light-only BSDF candidates below GGX alpha", &reference.lightOnlyCandidateAlpha, 0.0F,
                           1.0F);
        ImGui::SetItemTooltip("Glossier primary hits find light-only emitters with the BSDF candidates too; 0 leaves "
                              "them to light candidates alone.");
    }
    enumCombo("Candidate points", reference.restirTriangleSampling, renderer::kTriangleSamplingNames);
    enumCombo("Sampling", reference.sampling, renderer::kSamplingNames);
    ImGui::SliderInt("Mutations", &reference.restirMutations, 0, static_cast<int>(renderer::kMaxRestirMutations));
    if (reference.temporalReuse) {
        ImGui::SliderInt("History limit (x M)", &reference.historyLimit, 1, static_cast<int>(kMaxHistoryLimit));
        ImGui::SliderInt("Near a light change (x M)", &reference.lightChangeHistoryLimit, 0,
                         static_cast<int>(kMaxHistoryLimit));
        ImGui::SliderInt("Near moving lights (x M)", &reference.movingLightHistoryLimit, 0,
                         static_cast<int>(kMaxHistoryLimit));
        enumCombo("Bias correction", reference.biasCorrection, renderer::kBiasCorrectionNames);
    }
    ImGui::Checkbox("Temporal reuse on near-mirrors", &reference.nearMirrorTemporalReuse);
    enumCombo("History selection", reference.historySelection, renderer::kHistorySelectionNames);
    enumCombo("Training roulette", reference.trainingRoulette, renderer::kTrainingRouletteNames);
    if (reference.spatialReuse) {
        ImGui::SliderInt("Long-history neighbors", &reference.spatialNeighborsLongHistory, 0,
                         static_cast<int>(renderer::kMaxSpatialNeighbors));
        ImGui::SliderInt("Settled neighbors", &reference.spatialNeighborsSettled, 0,
                         static_cast<int>(renderer::kMaxSpatialNeighbors));
        ImGui::SetItemTooltip("Spatial neighbors once a pixel has a long history and the camera is still.");
        ImGui::SliderInt("Long history (frames)", &reference.spatialLongHistory, 1, static_cast<int>(kMaxHistoryLimit));
        ImGui::SliderFloat("Spatial radius (pixels)", &reference.spatialRadius, 3.0F, 64.0F);
        enumCombo("Spatial bias correction", reference.spatialBiasCorrection, renderer::kBiasCorrectionNames);
    }
    if (reference.lightGrid) {
        ImGui::SliderInt("Light grid slots", &reference.lightGridSlots, 1,
                         static_cast<int>(renderer::kMaxLightGridSlots));
        ImGui::SliderFloat("Light grid jitter (cells)", &reference.lightGridJitter, 0.0F,
                           renderer::kMaxLightGridJitter);
        ImGui::Checkbox("Coherent slot picks", &reference.lightGridCoherentPicks);
        if (reference.lightGuide) {
            ImGui::SliderFloat("Light guide share", &reference.lightGuideShare, 0.0F, 1.0F);
            ImGui::Checkbox("Light guide target", &reference.lightGuideTarget);
        }
    }
    ImGui::TreePop();
}

void drawIndirectGroup(ReferenceControls& reference) {
    if (!collapsible("Indirect light", true)) {
        return;
    }
    ImGui::SliderInt("Bounces", &reference.indirectBounces, 0, static_cast<int>(renderer::kMaxIndirectBounces));
    if (reference.indirectBounces > 0) {
        ImGui::Checkbox("Full resolution", &reference.fullResolutionIndirect);
        if (!reference.fullResolutionIndirect) {
            ImGui::Checkbox("Fixed pixel per block", &reference.indirectFixedPixel);
            ImGui::SetItemTooltip("At half resolution, trace each 2 x 2 block's top-left pixel only.");
        }
    }
    sectionTitle("ReSTIR GI");
    ImGui::Checkbox("Enabled##restir gi", &reference.restirGi);
    if (reference.restirGi) {
        ImGui::Checkbox("Temporal reuse##gi", &reference.restirGiTemporal);
        ImGui::SliderInt("Spatial neighbors##gi", &reference.restirGiNeighbors, 0,
                         static_cast<int>(renderer::kMaxGiSpatialNeighbors));
        ImGui::Checkbox("Reuse between rough surfaces only", &reference.restirGiRoughReceivers);
        ImGui::SetItemTooltip("Glossy surfaces keep their own samples.");
        if (advanced("gi advanced")) {
            if (!reference.fullResolutionIndirect) {
                ImGui::Checkbox("Reuse at half resolution", &reference.restirGiHalfResolutionReuse);
            }
            ImGui::SliderInt("History limit (x M)##gi", &reference.restirGiHistory, 1,
                             static_cast<int>(kMaxHistoryLimit));
            ImGui::SliderInt("History limit moving (x M, 0: same)##gi", &reference.restirGiMotionHistory, 0,
                             static_cast<int>(kMaxHistoryLimit));
            ImGui::SetItemTooltip("While the camera moves, fewer frames of reuse: the denoiser's short history needs "
                                  "new samples, not copies of one.");
            ImGui::SliderFloat("Boiling filter", &reference.restirGiBoilingFilter, 0.0F, 1.0F);
            ImGui::SliderFloat("Shared from GGX alpha", &reference.restirGiRoughAlpha, 0.0F, 1.01F);
            ImGui::SliderFloat("Jacobian limit (0: off)", &reference.restirGiJacobianLimit, 0.0F, 100.0F, "%.1f",
                               ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Reconnection distance (m)", &reference.restirGiReconnectionDistance, 0.0F, 0.1F, "%.4f",
                               ImGuiSliderFlags_Logarithmic);
            ImGui::SliderInt("Mutations##gi", &reference.restirGiMutations, 0,
                             static_cast<int>(renderer::kMaxRestirGiMutations));
            ImGui::TreePop();
        }
    }
}

void drawCacheGroup(ReferenceControls& reference) {
    if (!collapsible("Radiance cache", true)) {
        return;
    }
    ImGui::Checkbox("Enabled##radiance cache", &reference.radianceCache);
    if (!reference.radianceCache && !renderer::viewNeedsCache(reference.realtimeView)) {
        return;
    }
    ImGui::Checkbox("Paths end in the cache", &reference.cacheTermination);
    bool selfTraining = reference.cacheSelfTraining > 0.0F;
    if (ImGui::Checkbox("Self-training", &selfTraining)) {
        reference.cacheSelfTraining = selfTraining ? 1.0F : 0.0F;
    }
    ImGui::SetItemTooltip("Training paths end in the cache a bounce or two on; off, they run in full.");
    ImGui::Checkbox("Coarse cell", &reference.cacheCoarse);
    ImGui::SetItemTooltip("A coarser cell behind cells with few samples while the camera moves.");
    ImGui::Checkbox("Coarse cell thinning", &reference.cacheCoarseThinning);
    ImGui::SetItemTooltip("The coarse cell keeps a random subset of its training samples where they pass the frame "
                          "cap; off, the first to land.");
    ImGui::SliderFloat("Pixels per cell", &reference.cachePixelsPerCell, 4.0F, 100.0F, "%.0f");
    if (!advanced("cache advanced")) {
        return;
    }
    if (reference.cacheTermination) {
        ImGui::SliderFloat("End at GGX alpha at least", &reference.cacheTerminationAlpha, 0.0F, 1.0F);
        ImGui::SliderFloat("Light-only MIS below GGX alpha", &reference.lightOnlyMisAlpha, 0.0F, 1.0F);
        ImGui::SetItemTooltip("Glossier path vertices find light-only emitters with their BSDF ray too; 0 leaves them "
                              "to light samples alone.");
        ImGui::Checkbox("Sharp reflections", &reference.cacheSharpReflections);
        ImGui::SetItemTooltip("No path ends in the cache at surfaces seen through near-mirrors.");
        ImGui::Checkbox("Jittered reads", &reference.cacheJitter);
        ImGui::SetItemTooltip("Reads jittered by a tent across cells, so no cell shows as a square.");
        if (reference.cacheJitter) {
            ImGui::Checkbox("Jitter in the geometric plane", &reference.cacheJitterGeometric);
            ImGui::SetItemTooltip("Faster, and 0.5%% darker in the Backrooms.");
        }
    }
    if (selfTraining) {
        ImGui::SliderFloat("Self-training share", &reference.cacheSelfTraining, 0.0F, 1.0F);
        ImGui::SliderScalar("Self-training depth", ImGuiDataType_U32, &reference.cacheSelfTrainingDepth,
                            &kSelfTrainingDepthMin, &kSelfTrainingDepthMax);
    }
    ImGui::Checkbox("Per-sample clamp", &reference.cacheClamp);
    ImGui::SliderInt("Training tile", &reference.cacheTrainingTile, static_cast<int>(renderer::kMinCacheTrainingTile),
                     static_cast<int>(renderer::kMaxCacheTrainingTile));
    ImGui::Checkbox("Training boost at reveals", &reference.cacheTrainingBoost);
    ImGui::Checkbox("Training paths start from a random view", &reference.cacheTrainingRandomView);
    ImGui::SetItemTooltip(
        "Each training path leaves its primary hit toward a random direction, not the camera's, so the cache holds "
        "the light other surfaces receive. Off, grazing views fill the cells the camera sees with too much light.");
    ImGui::Checkbox("Cut history at light changes", &reference.cacheLightChangeCut);
    ImGui::TreePop();
}

void drawLightingTab(ReferenceControls& reference) {
    if (!realtimeControls(reference)) {
        return;
    }
    // Samples per pixel (decision 0226): the slider reaches 4; Ctrl+click it to type up to 16 (ImGui leaves a typed
    // value unclamped by default; the clamp below holds 16).
    sectionTitle("Sampling");
    ImGui::SliderInt("Samples per pixel", &reference.samplesPerPixel, 1,
                     static_cast<int>(kSliderRealtimeSamplesPerPixel));
    reference.samplesPerPixel = std::clamp(reference.samplesPerPixel, 1, static_cast<int>(kMaxRealtimeSamplesPerPixel));
    ImGui::SetItemTooltip("Subframes a displayed frame, at its camera and time, each one path a pixel through every "
                          "estimator; the frame costs about this many times as much. The slider reaches 4; Ctrl+click "
                          "to type up to 16. Timings show one subframe.");
    drawDirectGroup(reference);
    drawIndirectGroup(reference);
    drawCacheGroup(reference);
}

// --- Surfaces tab: shading, textures, mirrors ---

void drawSurfacesTab(ReferenceControls& reference) {
    if (!realtimeControls(reference)) {
        return;
    }
    sectionTitle("Shading");
    ImGui::Checkbox("Shadow terminator offset", &reference.terminatorOffset);
    if (reference.terminatorOffset) {
        ImGui::SliderFloat("Terminator cutoff (cosine)", &reference.terminatorCutoff, 0.01F, 1.0F);
    }
    sectionTitle("Textures");
    ImGui::Checkbox("Filter textures", &reference.primaryTextureFiltering);
    ImGui::SetItemTooltip("The camera's hits read filtered mips; off, mip 0.");
    ImGui::Checkbox("Filter normal maps", &reference.primaryNormalMapFiltering);
    if (reference.primaryNormalMapFiltering) {
        ImGui::Checkbox("Normal map spread", &reference.normalMapSpread);
        ImGui::SetItemTooltip("The filtered normal map's bumps widen the BSDF and soften grazing light.");
        if (!reference.normalMapSpread) {
            ImGui::Checkbox("Unfiltered at grazing views", &reference.normalMapGrazingMip0);
            ImGui::SetItemTooltip("Keeps bumpy floors from brightening with distance.");
        }
    }
    ImGui::SliderFloat("LOD bias (mips)", &reference.primaryTextureLodBias, -3.0F, 0.0F, "%.2f");
    ImGui::Checkbox("LOD bias only when still", &reference.motionAdaptiveLodBias);
    ImGui::Checkbox("Path roughness at the path's LOD", &reference.pathTextureCones);
    sectionTitle("Mirrors");
    ImGui::Checkbox("Primary surface replacement", &reference.primarySurfaceReplacement);
    ImGui::SetItemTooltip("Through mirrors, denoise the reflected surface as if seen directly.");
    if (!reference.primarySurfaceReplacement) {
        return;
    }
    // New against old metal rendering at a click (decision 0136): near-mirrors replaced and lobe-filtered, or only
    // deltas replaced and near-mirrors left to the denoiser's specular path. The slider below sets any α.
    bool nearMirrors = reference.replaceMaxAlpha > renderer::kReplacementMaxAlpha;
    if (ImGui::Checkbox("Replace near-mirrors", &nearMirrors)) {
        reference.replaceMaxAlpha =
            nearMirrors ? renderer::kNearMirrorReplacementMaxAlpha : renderer::kReplacementMaxAlpha;
    }
    ImGui::SetItemTooltip("On: metals up to GGX alpha 0.05 are replaced and their lobe filtered. Off: only perfect "
                          "mirrors, near-mirrors through the denoiser.");
    ImGui::Checkbox("Materials' own mirror cutoff", &reference.materialMirrors);
    ImGui::SetItemTooltip("Materials with mirrorMaxRoughness are replaced up to it.");
    ImGui::Checkbox("Mirrors from metallic 0.99", &reference.storedMetalMirrors);
    ImGui::SetItemTooltip("On: an 8-bit map's stored 1.0 (JPEG's 254 and 255) is a mirror's metal. Off: from 0.999.");
    ImGui::Checkbox("Partly mirror materials replaced", &reference.partlyMirrorReplacement);
    ImGui::SetItemTooltip(
        "On: materials only partly a mirror (a fabric's gold thread) are replaced texel by texel past "
        "near-mirrors. Off: past delta mirrors only.");
    ImGui::Checkbox("Lobe filter", &reference.lobeFilter);
    ImGui::SetItemTooltip("Blur the replaced image by the mirror's GGX lobe.");
    if (!advanced("mirror advanced")) {
        return;
    }
    ImGui::SliderFloat("Replace below GGX alpha", &reference.replaceMaxAlpha, 0.0F, 0.1F, "%.4f",
                       ImGuiSliderFlags_Logarithmic);
    ImGui::Checkbox("Stop at mirror edges", &reference.lobeFilterFacets);
    ImGui::SetItemTooltip("The lobe filter keeps to each face of a flat-shaded mirror.");
    ImGui::Checkbox("Per-vertex curvature", &reference.vertexCurvature);
    ImGui::SetItemTooltip("Mirrors bend by the mesh's per-vertex curvature.");
    ImGui::Checkbox("Lobe filter fold bound", &reference.lobeFilterFoldBound);
    ImGui::SetItemTooltip("Where a curved mirror focuses, hold the blur to the fold's reach.");
    ImGui::Checkbox("Replace through glass", &reference.glassReplacement);
    ImGui::SetItemTooltip("See through smooth glass to the surface behind it.");
    ImGui::Checkbox("Glass reflections", &reference.glassReflections);
    ImGui::SetItemTooltip("Add the reflection off the front of glass seen through.");
    ImGui::Checkbox("Inner glass reflections", &reference.glassInnerReflections);
    ImGui::SetItemTooltip("Add the reflections inside glass seen through.");
    ImGui::SliderInt("Light fixtures in glass: candidates", &reference.glassTreeCandidates, 0, 16);
    ImGui::SetItemTooltip("Light fixtures seen in glass take a light sample resampled from this many candidate lights; "
                          "0 reads the radiance cache.");
    ImGui::SliderInt("Light in glass and coat reflections: candidates", &reference.glassGatherCandidates, 0, 16);
    ImGui::SetItemTooltip(
        "What glass mirrors is lit by a light sample resampled from this many candidate lights and one "
        "bounce; 0 reads the radiance cache.");
    ImGui::Checkbox("Glass reflections' history", &reference.glassLayerHistory);
    ImGui::SetItemTooltip("Average the glass's reflections over frames, read where their mirror image was.");
    ImGui::Checkbox("Glass reflections by facet", &reference.glassLayerFacetKeys);
    ImGui::SetItemTooltip(
        "Average and filter the glass's reflections only where they crossed the same flat faces, so a "
        "cut gem's facets stay sharp.");
    ImGui::Checkbox("Curved glass reflections' history", &reference.glassLayerCurvedHistory);
    ImGui::SetItemTooltip("Average curved glass's reflections over frames too, read at a curved mirror's image.");
    ImGui::Checkbox("Clear coat reflections", &reference.coatReflections);
    ImGui::SetItemTooltip("Trace a smooth clear coat's reflection at every pixel.");
    ImGui::SliderFloat("Glass history firefly guard", &reference.glassLayerFireflyScale, 0.0F, 16.0F, "%.1f");
    ImGui::SetItemTooltip("Scale a frame's glass reflections down to this many times their history; 0 is off.");
    ImGui::SliderInt("Glass guard on short histories", &reference.glassLayerFireflyHistoryFrames, 0, 17);
    ImGui::SetItemTooltip("Cut the history against the frame while it is shorter than this; 17 is always.");
    ImGui::SliderInt("Glass reflections' filter steps", &reference.glassLayerFilterSteps, 0, 6);
    ImGui::SetItemTooltip("Blur the glass's reflections over flat faces, stopped at edges and lights; 0 is off.");
    ImGui::SliderFloat("Curved glass firefly cap", &reference.glassLayerCurvedFirefly, 0.0F, 8.0F, "%.1f");
    ImGui::SetItemTooltip("Cap curved glass's reflections at this many times their brightest neighbor's; 0 is off.");
    ImGui::Checkbox("Glass front reflection as a path", &reference.glassFrontPath);
    ImGui::SetItemTooltip("Trace the front reflection as a path instead of reading the radiance cache.");
    ImGui::Checkbox("Caustics (manifold next event estimation)", &reference.causticMnee);
    ImGui::SetItemTooltip("Find light through smooth glass from each light sample, not by chance rays alone.");
    ImGui::Checkbox("Caustics from light-only emitters", &reference.causticLightOnly);
    ImGui::SetItemTooltip("Let caustics come from emitters no ray can hit, too.");
    ImGui::Checkbox("Caustics from the radiance cache", &reference.causticCache);
    ImGui::SetItemTooltip("Read caustics from the cache's caustic cells where manifold samples are off.");
    ImGui::Checkbox("Caustic cells at path ends", &reference.causticCachePaths);
    ImGui::SetItemTooltip("Paths that end in the radiance cache read its caustic cells too.");
    ImGui::SliderFloat("Caustic reach", &reference.causticReach, 0.0F, 16.0F, "%.1f");
    ImGui::SetItemTooltip("Caustic light samples only near glass, in its bounding spheres' radii; 0 is everywhere.");
    ImGui::SliderFloat("Glass reflection limit", &reference.glassReflectionLimit, 0.0F, 4.0F, "%.2f");
    ImGui::SetItemTooltip("Clamp each glass reflection path's exposed luminance; 0 is off.");
    ImGui::Checkbox("Replacement glow", &reference.replacementGlow);
    ImGui::SetItemTooltip("Add the light-only emitters a mirror shows.");
    ImGui::SliderInt("Glow rays a side", &reference.glowMaxSide, 2, 8);
    ImGui::SetItemTooltip("At most, where curved mirrors spread a pixel's reflection; steadier metal seen in metal.");
    ImGui::Checkbox("Specular antialiasing", &reference.specularAntialiasing);
    ImGui::SetItemTooltip("Filter highlights and textures over the pixel's reflected footprint.");
    ImGui::SliderFloat("Lobe pixel footprint", &reference.lobePixelFootprint, 0.0F, 4.0F);
    ImGui::SetItemTooltip("Widen near-mirrors' lobes by the reflected direction's range across the pixel; 0 is off.");
    ImGui::Checkbox("Curved mirror motion", &reference.curvedMirrorMotion);
    ImGui::SetItemTooltip("Reproject through curved mirrors by their virtual image; off, as if each were flat.");
    ImGui::Checkbox("Curved mirror search", &reference.curvedMirrorSearch);
    ImGui::SetItemTooltip("Find last frame's pixel that saw the same reflected point, around the virtual image's.");
    ImGui::TreePop();
}

// --- Denoiser tab: the denoiser, its spatial filter, the jitter and the final resolve ---

void drawDenoiserTab(ReferenceControls& reference) {
    if (!realtimeControls(reference)) {
        return;
    }
    sectionTitle("Denoiser");
    ImGui::Checkbox("Enabled##denoiser", &reference.denoise);
    if (reference.denoise) {
        ImGui::Checkbox("Temporal accumulation", &reference.temporalAccumulation);
        ImGui::Checkbox("Curved mirrors keep history when still", &reference.denoiseCurvedStillHistory);
        ImGui::SetItemTooltip("On still frames, pixels seen through curved mirrors keep their history in place.");
        ImGui::Checkbox("Still-scene accumulation", &reference.stillAccumulation);
        ImGui::Checkbox("Firefly clamp", &reference.fireflyClamp);
        ImGui::Checkbox("Normal detail", &reference.denoiseNormalDetail);
        ImGui::SetItemTooltip("Neighbors' light evaluated at each pixel's own normal.");
        ImGui::SliderInt("Filter iterations", &reference.spatialFilterIterations, 0,
                         static_cast<int>(renderer::kMaxSpatialFilterIterations));
        if (advanced("denoiser advanced")) {
            if (reference.fireflyClamp) {
                ImGui::SliderFloat("Adaptive firefly limit", &reference.adaptiveFireflyScale, 0.0F, 64.0F, "%.1f");
                ImGui::SetItemTooltip("Each signal at most this many times its local level; 0 uses the fixed limit.");
                ImGui::SliderFloat("Fixed firefly limit", &reference.fireflyLimit, 1.0F, 1024.0F, "%.0f",
                                   ImGuiSliderFlags_Logarithmic);
                ImGui::Checkbox("Clamp near-mirrors", &reference.fireflyClampNearMirrors);
                ImGui::Checkbox("Clamp ring past the fill", &reference.fireflyClampBlockRing);
                ImGui::SetItemTooltip("At half-resolution indirect light, compare with neighbors 4 pixels away.");
                ImGui::Checkbox("Clamp curved mirrors by the brightest neighbor", &reference.fireflyClampCurvedMax);
                ImGui::SetItemTooltip("Through curved mirrors, compare with the ring's brightest pixel, not its mean.");
                ImGui::SliderFloat("Clamp repays its light over", &reference.fireflyClampRepayFrames, 0.0F, 128.0F,
                                   "%.0f frames");
                ImGui::SetItemTooltip("The light the clamp cuts, repaid over this many frames; 0 drops it.");
            }
            if (reference.stillAccumulation) {
                ImGui::SliderInt("Still frames before accumulating", &reference.stillAccumulationDelay, 0, 128);
            }
            ImGui::SliderFloat("Specular lobe", &reference.denoiseSpecularLobe, 0.0F, 2.0F, "%.2f");
            ImGui::SetItemTooltip("The filter blurs glossy reflections within this fraction of each pixel's lobe.");
            ImGui::Checkbox("Wider lobe for short histories", &reference.denoiseSpecularLobeHistory);
            ImGui::SetItemTooltip("Widen that fraction toward most of the lobe where a pixel's history is short.");
            ImGui::SliderFloat("Moving geometry reach", &reference.occluderInfluence, 0.0F, 16.0F, "%.1f");
            ImGui::SetItemTooltip("How far moving geometry shortens histories, in multiples of its size (0: off).");
            ImGui::Checkbox("Specular virtual motion", &reference.specularVirtualMotion);
            ImGui::Checkbox("Curved surfaces by their curvature", &reference.specularCurvedVirtualMotion);
            ImGui::Checkbox("Virtual motion confidence", &reference.specularVirtualConfidence);
            ImGui::Checkbox("Confidence caps specular history", &reference.specularConfidenceCaps);
            ImGui::SetItemTooltip("Each read keeps frames up to its confidence; off, they shorten every frame.");
            if (reference.specularConfidenceCaps) {
                ImGui::Checkbox("Clip bumpy history", &reference.specularHistoryClip);
                ImGui::SetItemTooltip("History past a failed normal test is clipped to the neighborhood, not dropped.");
            }
            enumCombo("Near-mirror roughness test", reference.specularVirtualRoughness,
                      renderer::kVirtualRoughnessNames);
            ImGui::Checkbox("Footprint quality", &reference.footprintQuality);
            ImGui::SetItemTooltip("Shorten histories where a surface stretches over more pixels than last frame.");
            if (reference.denoiseNormalDetail) {
                ImGui::Checkbox("Half-precision direction history", &reference.denoiseHalfDirectionHistory);
            }
            ImGui::SliderInt("History fix frames", &reference.historyFixFrames, 0, 32);
            ImGui::Checkbox("History fix: shorter reach through convex mirrors", &reference.historyFixMinification);
            ImGui::SliderFloat("Anti-lag (sigmas)", &reference.antiLagSigmas, 0.0F, 8.0F);
            ImGui::SliderFloat("History fix stride", &reference.historyFixStride, 1.0F, 14.0F, "%.1f");
            ImGui::SliderFloat("Disk scale", &reference.denoiseDiskScale, 1.0F, 4.0F, "%.2f");
            ImGui::SliderFloat("Disk scale frames", &reference.denoiseDiskScaleFrames, 0.0F, 32.0F, "%.0f");
            ImGui::SetItemTooltip("How far the spatial filter's disk reaches; the slider below at half resolution.");
            ImGui::SliderFloat("Half-resolution disk scale", &reference.denoiseHalfResDiskScale, 1.0F, 4.0F, "%.2f");
            ImGui::Checkbox("History confidence", &reference.historyConfidence);
            ImGui::SetItemTooltip(
                "ReSTIR DI's temporal gradients; the confidence view shows them (no pass uses them yet).");
            ImGui::SliderFloat("Moving history (s)", &reference.denoiseMotionSeconds, 0.0F, 1.0F);
            ImGui::SetItemTooltip("History length while moving, in seconds; 0 uses the frame count below.");
            ImGui::SliderInt("Moving history (frames)", &reference.denoiseMotionHistory, 0, 32);
            if (reference.spatialFilterIterations > 0) {
                ImGui::Checkbox("Filter feedback", &reference.spatialFilterFeedback);
                ImGui::Checkbox("Symmetric luminance stop", &reference.spatialFilterSymmetricStop);
                ImGui::Checkbox("History deviation", &reference.spatialFilterHistoryDeviation);
                ImGui::SetItemTooltip("Widen the luminance stop where a pixel's history strays from its neighbors.");
                ImGui::SliderFloat("Normal stop power", &reference.spatialFilterNormalPower, 0.0F, 1024.0F, "%.0f",
                                   ImGuiSliderFlags_Logarithmic);
                ImGui::SliderFloat("Luminance stop sigma", &reference.spatialFilterLuminanceSigma, 0.25F, 1000.0F,
                                   "%.2f", ImGuiSliderFlags_Logarithmic);
                enumCombo("Filter kernel", reference.spatialFilterKernel, renderer::kFilterKernelNames);
            }
            ImGui::TreePop();
        }
    }
    sectionTitle("Antialiasing");
    ImGui::Checkbox("Jitter", &reference.jitter);
    ImGui::SetItemTooltip("Primary rays jittered within their pixels (Halton 2, 3).");
    ImGui::Checkbox("Final resolve", &reference.resolve);
    if (!reference.resolve) {
        return;
    }
    ImGui::Checkbox("Accumulate while still", &reference.resolveStillAccumulation);
    ImGui::SetItemTooltip("The resolve averages frames while nothing moves.");
    if (!advanced("resolve advanced")) {
        return;
    }
    ImGui::Checkbox("Variance clipping", &reference.resolveClip);
    ImGui::Checkbox("Karis weights", &reference.resolveKarisWeights);
    ImGui::Checkbox("Nearest surface's motion", &reference.resolveClosestDepth);
    ImGui::Checkbox("Catmull-Rom history", &reference.resolveCatmullRom);
    ImGui::Checkbox("Edge history in motion", &reference.resolveEdgeHistory);
    if (reference.resolveStillAccumulation) {
        ImGui::SliderInt("Frames after a scene change##resolve", &reference.resolveStillDelay, 0, 128);
        ImGui::SliderInt("Clipping frames after a scene change##resolve", &reference.resolveStillClipDelay, 0, 128);
        ImGui::SetItemTooltip(
            "Still frames this long after a scene change still clip the history to the neighborhood, so "
            "it follows a sudden change; after them, normal-map detail stays sharp.");
    }
    ImGui::Checkbox("Wider history search through curved mirrors", &reference.resolveReplacedSearch);
    ImGui::Checkbox("5 x 5 clip box through curved mirrors", &reference.resolveReplacedBox);
    ImGui::Checkbox("Doubt curved mirror motion", &reference.resolveCurvedCorrection);
    ImGui::Checkbox("Reactive mask without Karis weights", &reference.resolveReactive);
    ImGui::SetItemTooltip("Pixels whose camera ray met a surface of stochastic opacity see one layer or the other from "
                          "frame to frame; the Karis weights pulled their mean toward the darker layer.");
    ImGui::Checkbox("Reactive mask along its own motion", &reference.resolveReactiveOwnMotion);
    ImGui::TreePop();
}

// --- The panel ---

// The panel's state across frames: the open tab, an arrow's pick for the next frame, and the timings window.
struct PanelState {
    int tab = 0;
    int pendingTab = -1;      // an arrow's pick, selected on the next frame
    bool showTimings = false; // the pass timings window, hidden by default: the frame time is usually enough
    bool quit = false;        // the header's button: the app ends before its next frame
};

// The frame time, red past the 30 fps budget (33.3 ms, decision 0139), a red marker while a path records, and the
// quit button.
void drawPanelHeader(const rhi::FrameScheduler& frames, const PathRecorder& recorder, PanelState& panel) {
    const ImGuiIO& io = ImGui::GetIO();
    const float milliseconds = io.Framerate > 0.0F ? 1000.0F / io.Framerate : 0.0F;
    const bool overBudget = milliseconds > 1000.0F / 30.0F;
    if (overBudget) {
        ImGui::PushStyleColor(ImGuiCol_Text, palette::kRed);
    }
    text("{:.2f} ms ({:.0f} fps)", milliseconds, io.Framerate);
    if (overBudget) {
        ImGui::PopStyleColor();
    }
    ImGui::SameLine();
    const std::string frame = std::format("frame {}", frames.frameNumber());
    ImGui::TextDisabled("%s", frame.c_str());
    if (recorder.recording) {
        ImGui::SameLine();
        ImGui::PushStyleColor(ImGuiCol_Text, palette::kRed);
        text("REC {}", recorder.path.frames.size());
        ImGui::PopStyleColor();
    }
    ImGui::SameLine();
    const ImGuiStyle& style = ImGui::GetStyle();
    const float quitWidth = ImGui::CalcTextSize("Quit").x + (2.0F * style.FramePadding.x);
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), ImGui::GetContentRegionMax().x - quitWidth -
                                                              style.ItemSpacing.x - ImGui::CalcTextSize("Timings").x -
                                                              ImGui::GetFrameHeight() - style.ItemInnerSpacing.x));
    ImGui::Checkbox("Timings", &panel.showTimings);
    ImGui::SameLine();
    panel.quit = ImGui::Button("Quit");
    ImGui::SetItemTooltip("Escape quits too (while walking, twice).");
}

// The panel: a resizable window of tabs, the pass timings in their own closable window, Tab hides both. The tab row is
// a table: the tabs shrink to fit its first column, so ImGui's scroll arrows (which jiggled as tabs changed) never
// show, and two arrows of our own sit fixed in its second column. Items take 45% of the width, so their labels fit.
// Nothing is saved between runs (Gui: no imgui.ini). The recorder's hotkeys act whatever is shown.
void drawStatusWindow(const rhi::Device& device, const rhi::FrameScheduler& frames, renderer::Renderer& renderer,
                      const PassTimingsView& timings, bool validation, renderer::DebugViewSettings& view,
                      renderer::PostSettings& post, ReferenceControls& reference, Playback& playback,
                      const CameraController* camera, const scene::GpuScene* scene, PackageControls& packages,
                      LightGroupControls& lightGroups, PathRecorder& recorder, bool& fullscreen, WalkMode* walk,
                      bool visible, PanelState& panel) {
    if (scene != nullptr) {
        updateRecorderKeys(recorder, *scene);
    }
    if (!visible) {
        return;
    }
    const ImGuiIO& io = ImGui::GetIO();
    ImGui::SetNextWindowPos(ImVec2(16.0F, 16.0F), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(500.0F, io.DisplaySize.y * 0.75F), ImGuiCond_FirstUseEver);
    ImGui::Begin("Vulkan Clarity");
    drawPanelHeader(frames, recorder, panel);

    static constexpr std::array kTabs = {"General", "View", "Lighting", "Surfaces", "Denoiser"};
    const auto tabCount = static_cast<int>(kTabs.size());
    panel.tab = std::clamp(panel.tab, 0, tabCount - 1);
    const float arrowsWidth = (2.0F * ImGui::GetFrameHeight()) + ImGui::GetStyle().ItemSpacing.x;
    if (ImGui::BeginTable("tab row", 2, ImGuiTableFlags_None)) {
        ImGui::TableSetupColumn("tabs", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("arrows", ImGuiTableColumnFlags_WidthFixed, arrowsWidth);
        ImGui::TableNextRow();
        ImGui::TableNextColumn();
        if (ImGui::BeginTabBar("panel", ImGuiTabBarFlags_FittingPolicyShrink)) {
            for (int i = 0; i < tabCount; ++i) {
                const ImGuiTabItemFlags flags = panel.pendingTab == i ? ImGuiTabItemFlags_SetSelected : 0;
                if (ImGui::BeginTabItem(kTabs[static_cast<size_t>(i)], nullptr, flags)) {
                    panel.tab = i;
                    ImGui::EndTabItem();
                }
            }
            ImGui::EndTabBar();
        }
        panel.pendingTab = -1;
        ImGui::TableNextColumn();
        if (ImGui::ArrowButton("##previous tab", ImGuiDir_Left)) {
            panel.pendingTab = (panel.tab + tabCount - 1) % tabCount;
        }
        ImGui::SameLine();
        if (ImGui::ArrowButton("##next tab", ImGuiDir_Right)) {
            panel.pendingTab = (panel.tab + 1) % tabCount;
        }
        ImGui::EndTable();
    }

    if (ImGui::BeginChild("tab content", ImVec2(0.0F, -Gui::resizeGripReserve()))) {
        ImGui::PushItemWidth(ImGui::GetContentRegionAvail().x * 0.45F);
        ImGui::PushTextWrapPos(0.0F); // text wraps at the panel's edge instead of running off it
        switch (panel.tab) {
        case 0:
            drawGeneralTab(device, frames, renderer, validation, fullscreen, camera, scene, packages, lightGroups,
                           playback, walk, recorder);
            break;
        case 1:
            drawViewTab(view, post, renderer.exposureReading(), reference, renderer.referenceSamples(),
                        frames.swapchain() != nullptr ? frames.swapchain()->extent() : VkExtent2D{});
            break;
        case 2:
            drawLightingTab(reference);
            break;
        case 3:
            drawSurfacesTab(reference);
            break;
        default:
            drawDenoiserTab(reference);
            break;
        }
        ImGui::PopTextWrapPos();
        ImGui::PopItemWidth();
    }
    ImGui::EndChild();
    ImGui::End();

    if (panel.showTimings) {
        ImGui::SetNextWindowPos(ImVec2(io.DisplaySize.x - 476.0F, 16.0F), ImGuiCond_FirstUseEver);
        // It first opens fitted to every pass, at most the display's height; the table scrolls inside it.
        const ImGuiStyle& style = ImGui::GetStyle();
        const float fitted = ImGui::GetFrameHeight() + (2.0F * style.WindowPadding.y) + timings.fittedHeight() +
                             Gui::resizeGripReserve();
        ImGui::SetNextWindowSize(ImVec2(460.0F, fitted), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSizeConstraints(ImVec2(240.0F, 120.0F), ImVec2(FLT_MAX, io.DisplaySize.y - 32.0F));
        if (ImGui::Begin("Frame timings", &panel.showTimings, ImGuiWindowFlags_NoScrollbar)) {
            timings.draw(Gui::resizeGripReserve());
        }
        ImGui::End();
    }
}

// Shown while any shader fails to compile; the old pipelines keep running meanwhile.
void drawShaderErrors(const std::vector<std::string>& errors) {
    if (errors.empty()) {
        return;
    }
    ImGui::SetNextWindowPos(ImVec2(16.0F, 400.0F), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(900.0F, 300.0F), ImGuiCond_FirstUseEver);
    ImGui::Begin("Shader errors");
    for (const std::string& error : errors) {
        ImGui::TextUnformatted(error.c_str(), error.c_str() + error.size());
        ImGui::Separator();
    }
    ImGui::End();
}

// How many frames with NaN or Inf pixels are logged in full. A NaN stays in a running mean, so one bad sample is
// reported again every frame until the accumulation resets; the count still covers them all.
constexpr uint32_t kLoggedNonFiniteFrames = 3;

// Logs the frames that produced NaN or Inf pixels and adds them to `count`.
void reportNonFinite(const std::vector<renderer::FiniteReport>& reports, uint32_t& count) {
    for (const renderer::FiniteReport& report : reports) {
        if (count < kLoggedNonFiniteFrames) {
            log::error(
                "frame {}: {} wrote a non-finite pixel at ({}, {}): ({}, {}, {}, {}); {} such pixels in the frame",
                report.frame, report.check, report.x, report.y, report.value.x, report.value.y, report.value.z,
                report.value.w, report.badPixels);
        } else if (count == kLoggedNonFiniteFrames) {
            log::error("more frames with NaN or Inf pixels follow; only their number is reported");
        }
        ++count;
    }
}

// The shader compiler, with the shared structs' layouts checked against Slang's reflection (they're checked twice:
// static_asserts at compile time, and here) and the source hash the BSDF tables must match.
struct ShaderSetup {
    std::unique_ptr<rhi::ShaderCompiler> compiler;
    Result<> layouts;
    std::optional<uint64_t> tableSourceHash; // nullopt if the generator's sources didn't compile
};

Result<ShaderSetup> setUpShaders(bool debugInfo) {
    const DataPaths paths = locateData();
    auto compiler = rhi::ShaderCompiler::create(
        {.shaderDirectory = paths.shaders, .debugInfo = debugInfo, .cacheDirectory = paths.shaderCache});
    if (!compiler) {
        return std::unexpected(compiler.error());
    }
    ShaderSetup setup{.compiler = std::move(*compiler)};
    // The reflections and the tables' compile share one Slang session: each loads modules the others import.
    setup.compiler->reuseSession(true);
    setup.layouts = rhi::checkStructLayouts(*setup.compiler, renderer::Renderer::sharedStructLayouts());
    if (auto hash = renderer::bsdfTableSourceHash(*setup.compiler, paths.shaders)) {
        setup.tableSourceHash = *hash;
    }
    setup.compiler->reuseSession(false);
    return setup;
}

// How long each startup phase took, logged as one line once the first frame's GPU work is known done (the frame that
// reuses its slot has begun): what a launch costs and where it goes.
class StartupClock {
public:
    void mark(std::string_view phase) {
        if (m_reported) {
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        m_phases += std::format("{} {:.0f}, ", phase, std::chrono::duration<double, std::milli>(now - m_last).count());
        m_last = now;
    }
    void report() {
        if (m_reported) {
            return;
        }
        m_reported = true;
        log::info("startup (ms): {}total {:.0f}", m_phases,
                  std::chrono::duration<double, std::milli>(m_last - m_start).count());
    }

private:
    std::chrono::steady_clock::time_point m_start = std::chrono::steady_clock::now();
    std::chrono::steady_clock::time_point m_last = m_start;
    std::string m_phases;
    bool m_reported = false;
};

// Returns the process exit code.
Result<int> run(const Options& options) {
    StartupClock startup;
    // The scene packages are read on threads of their own while the window, the device and the pipelines come up: a
    // read is mostly the file and its hash check, and needs nothing of theirs. (An early return waits for them.)
    std::vector<std::future<Result<scene::Package>>> packageReads;
    packageReads.reserve(options.scenes.size());
    for (const std::filesystem::path& path : options.scenes) {
        packageReads.push_back(std::async(std::launch::async, scene::readPackageFile, path));
    }
    // The shader compiler and its checks need neither the window nor the device, so they come up beside them.
    std::future<Result<ShaderSetup>> shaderSetup =
        std::async(std::launch::async, setUpShaders, options.shaderDebugInfo);
    rhi::ValidationStats validationStats;
    uint32_t nonFiniteFrames = 0;
    {
        // Destruction runs in reverse declaration order: the renderer, pipelines, shader compiler, resources, bindless
        // set (which waits for the GPU and runs deferred destruction), UI pass, GUI, frame scheduler, device, surface,
        // instance, then window.
        std::optional<Window> window;
        if (!options.headless) {
            auto created = Window::create("Vulkan Clarity", kWindowWidth, kWindowHeight);
            if (!created) {
                return std::unexpected(created.error());
            }
            window = std::move(*created);
        }
        startup.mark("window");

        auto instance = rhi::Instance::create({
            .applicationName = "Vulkan Clarity",
            .windowExtensions = window ? window->vulkanInstanceExtensions() : std::span<const char* const>{},
            .enableValidation = options.validation || options.validationRequired || options.gpuAssistedValidation,
            .validationOptional = !options.validationRequired && !options.gpuAssistedValidation,
            .gpuAssistedValidation = options.gpuAssistedValidation,
            .validationStats = &validationStats,
        });
        if (!instance) {
            return std::unexpected(instance.error());
        }
        const bool validation = instance->validation(); // off when the layer was optional and missing
        startup.mark("instance");

        std::optional<rhi::Surface> surface;
        if (window) {
            auto created = window->createSurface(*instance);
            if (!created) {
                return std::unexpected(created.error());
            }
            surface = std::move(*created);
        }

        auto device = rhi::Device::create(*instance, surface ? &*surface : nullptr);
        if (!device) {
            return std::unexpected(device.error());
        }
        startup.mark("device");

        auto scheduler = rhi::FrameScheduler::create(*device, surface ? &*surface : nullptr,
                                                     window ? window->pixelExtent() : VkExtent2D{});
        if (!scheduler) {
            return std::unexpected(scheduler.error());
        }
        rhi::FrameScheduler& frames = **scheduler;

        std::unique_ptr<Gui> gui;
        std::unique_ptr<rhi::UiPass> uiPass;
        if (window) {
            auto createdGui = Gui::create(*window);
            if (!createdGui) {
                return std::unexpected(createdGui.error());
            }
            gui = std::move(*createdGui);
            auto createdPass = rhi::UiPass::create(*instance, *device, *frames.swapchain());
            if (!createdPass) {
                return std::unexpected(createdPass.error());
            }
            uiPass = std::move(*createdPass);
        }
        startup.mark("swapchain and UI");

        auto bindless = rhi::BindlessSet::create(*device, frames);
        if (!bindless) {
            return std::unexpected(bindless.error());
        }
        auto resources = rhi::ResourceManager::create(*device, frames, **bindless);
        if (!resources) {
            return std::unexpected(resources.error());
        }
        startup.mark("bindless and resources");
        auto shaders = shaderSetup.get();
        if (!shaders) {
            return std::unexpected(shaders.error());
        }
        // The plan makes a layout mismatch abort in debug builds; a release build refuses to start.
        if (!shaders->layouts) {
            log::error("{}", shaders->layouts.error().message);
#ifndef NDEBUG
            VCPT_ASSERT(shaders->layouts.has_value());
#endif
            return std::unexpected(shaders->layouts.error());
        }
        const std::unique_ptr<rhi::ShaderCompiler> compiler = std::move(shaders->compiler);
        startup.mark("Slang and layout check (the rest of it)");

        // GPU-assisted validation's instrumented pipelines are cached apart, so they neither bloat the ordinary cache
        // nor recompile on every audit run.
        const char* basePath = SDL_GetBasePath();
        const std::filesystem::path cacheFile =
            std::filesystem::path(basePath != nullptr ? basePath : "") /
            (options.gpuAssistedValidation ? "pipeline_cache_gpu_av.bin" : "pipeline_cache.bin");
        auto pipelines = rhi::PipelineLibrary::create(*device, frames, **bindless, *compiler, cacheFile);
        if (!pipelines) {
            return std::unexpected(pipelines.error());
        }
        if (options.pipelineStats && !(*pipelines)->captureStatistics(*options.pipelineStats)) {
            log::warning("--pipeline-stats: this device lacks VK_KHR_pipeline_executable_properties");
        }
        if (options.headless && !options.pipelineStats) {
            (*pipelines)->deferFrom(rhi::PipelineNeed::Rare);
        }
        startup.mark("pipeline cache");

        // The BSDF tables (decision 0014). Tables generated from other shader sources than these are stale: the
        // unit tests fail on that, and the app says so.
        const std::filesystem::path data = locateData().data;
        auto tables = renderer::readBsdfTables(data / "luts" / "bsdf_tables.bin");
        if (!tables) {
            return std::unexpected(tables.error());
        }
        if (shaders->tableSourceHash != tables->record().sourceHash) {
            log::warning("the BSDF tables are stale: regenerate them with lutgen (data/luts/README.md)");
        }

        // FAST blue noise for ReSTIR's sampling (M6 step 11; data/noise/README.md).
        auto blueNoise = renderer::readBlueNoise(data / "noise" / "fast_noise.bin");
        if (!blueNoise) {
            return std::unexpected(blueNoise.error());
        }
        startup.mark("tables and noise");

        const auto compileStart = std::chrono::steady_clock::now();
        // The window keeps answering while the pipelines build (seconds warm, tens cold after a shader change), and
        // shows how far they are: a close or Escape then ends the app once they're done.
        bool quitWhileStarting = false;
        std::optional<LoadingScreen> loading;
        Result<> loadingDrawn;
        if (window) {
            loading.emplace(*window, frames, *gui, *uiPass, **resources, **pipelines, **bindless);
            (*pipelines)->setWaitHook([&](size_t built, size_t total) {
                // No walking or UI yet: Escape quits.
                const auto escapeQuits = [](const SDL_Event& event) {
                    return event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE;
                };
                if (!window->pumpEvents(escapeQuits)) {
                    quitWhileStarting = true;
                }
                if (loadingDrawn) {
                    loadingDrawn = loading->draw(quitWhileStarting ? "Closing" : "Building shaders", built, total);
                }
            });
        }
        auto frameRenderer = renderer::Renderer::create(**resources, **pipelines, **bindless, *tables, *blueNoise,
                                                        uiPass.get(), options.pipelineThreads);
        (*pipelines)->setWaitHook({});
        if (!frameRenderer) {
            return std::unexpected(frameRenderer.error());
        }
        if (quitWhileStarting) {
            return EXIT_SUCCESS;
        }
        if (loading && loadingDrawn) {
            loadingDrawn = loading->draw("Loading the scene", 0, 0); // on screen until the first frame
        }
        if (!loadingDrawn) {
            return std::unexpected(loadingDrawn.error());
        }
        loading.reset();
        const uint64_t firstFrame = frames.frameNumber(); // the ones before it were the loading screen's
        const std::chrono::duration<double, std::milli> compileTime = std::chrono::steady_clock::now() - compileStart;
        const rhi::PipelineBuildTimes buildTimes = (*pipelines)->buildTimes();
        log::info("renderer ready in {:.0f} ms: {} pipelines ({} shaders from the shader cache), over all threads "
                  "Slang {:.0f} ms and the driver {:.0f} ms ({} pipeline cache); the slowest, {}, {:.0f} ms",
                  compileTime.count(), buildTimes.pipelines, buildTimes.cachedShaders,
                  buildTimes.compileSeconds * 1000.0, buildTimes.buildSeconds * 1000.0,
                  (*pipelines)->loadedCache() ? "warm" : "cold", buildTimes.slowest,
                  buildTimes.slowestSeconds * 1000.0);
        startup.mark("renderer");
        renderer::Renderer& renderer = **frameRenderer;
        renderer.graph().setSyncMode(options.syncMode);
        renderer.graph().setPoison(options.poisonUnwritten);
        renderer.graph().setCheckAddresses(options.checkAddresses);
        if (options.memoryCheck) {
            renderer.setMemoryGuard({
                .query =
                    [&device = *device] {
                        const rhi::Device::VideoMemory memory = device.videoMemory();
                        return renderer::MemoryGuard::Reading{.usage = memory.usage, .budget = memory.budget};
                    },
                .waitIdle = [&frames] { return frames.waitIdle(); },
                .budgetLimit = uint64_t{options.memoryBudgetMiB} << 20U,
            });
        }

        // The scene, if any package was given: destroyed before the resources it lives in (declared after them),
        // and the renderer only points at it.
        std::unique_ptr<scene::GpuScene> gpuScene;
        PackageControls packageControls{.emitterPieceSize = options.emitterPieceSize};
        LightGroupControls lightGroupControls;
        std::optional<CameraController> cameraController;
        // Walking, in a window with a scene: its collision world mirrors the scene's packages.
        std::optional<WalkMode> walk;
        renderer::DebugViewSettings debugView{.view = options.view, .ev100 = options.ev100};
        renderer::PostSettings post{.toneMapper = options.toneMapper,
                                    .autoExposure = !options.manualExposure,
                                    .ev100 = options.ev100,
                                    .compensation = options.exposureCompensation,
                                    .key = options.exposureKey};
        ReferenceControls reference{
            .enabled = options.reference,
            .prototype = options.prototype,
            .realtime = options.realtime,
            .realtimeView = options.realtimeView,
            .lightCandidates = static_cast<int>(options.lightCandidates),
            .bsdfCandidate = options.bsdfCandidate,
            .specularVirtualRoughness = options.specularVirtualRoughness,
            .nearMirrorBsdfCandidates = static_cast<int>(options.nearMirrorBsdfCandidates),
            .nearMirrorTemporalReuse = options.nearMirrorTemporalReuse,
            .lightGrid = options.lightGrid,
            .lightGuide = options.lightGuide,
            .glassLayerCurvedHistory = options.glassLayerCurvedHistory,
            .lightGuideShare = options.lightGuideShare,
            .lightGuideTarget = options.lightGuideTarget,
            .restirGi = options.restirGi,
            .restirGiTemporal = options.restirGiTemporal,
            .lightGridSlots = static_cast<int>(options.lightGridSlots),
            .lightGridJitter = options.lightGridJitter,
            .lightGridCoherentPicks = options.lightGridCoherentPicks,
            .restirTriangleSampling = options.restirTriangleSampling,
            .temporalReuse = options.temporalReuse,
            .leftoverDispersion = options.leftoverDispersion,
            .lightChangeHistoryLimit = static_cast<int>(options.lightChangeHistoryLimit),
            .movingLightHistoryLimit = static_cast<int>(options.movingLightHistoryLimit),
            .restirMutations = static_cast<int>(options.restirMutations),
            .restirGiNeighbors = static_cast<int>(options.restirGiNeighbors),
            .restirGiHistory = static_cast<int>(options.restirGiHistory),
            .restirGiMotionHistory = static_cast<int>(options.restirGiMotionHistory),
            .restirGiBoilingFilter = options.restirGiBoilingFilter,
            .restirGiMutations = static_cast<int>(options.restirGiMutations),
            .restirGiRoughAlpha = options.restirGiRoughAlpha,
            .restirGiJacobianLimit = options.restirGiJacobianLimit,
            .restirGiReconnectionDistance = options.restirGiReconnectionDistance,
            .restirGiRoughReceivers = options.restirGiRoughReceivers,
            .coatReflections = options.coatReflections,
            .spatialFilterIterations = static_cast<int>(options.spatialFilterIterations),
            .spatialFilterNormalPower = options.spatialFilterNormalPower,
            .spatialFilterLuminanceSigma = options.spatialFilterLuminanceSigma,
            .biasCorrection = options.biasCorrection,
            .spatialReuse = options.spatialReuse,
            .spatialNeighbors = static_cast<int>(options.spatialNeighbors),
            .spatialNeighborsLongHistory = static_cast<int>(options.spatialNeighborsLongHistory),
            .spatialNeighborsSettled = static_cast<int>(options.spatialNeighborsSettled),
            .spatialLongHistory = static_cast<int>(options.spatialLongHistory),
            .spatialBiasCorrection = options.spatialBiasCorrection,
            .checkerboard = options.checkerboard,
            .visibilityReuse = options.visibilityReuse,
            .sampling = options.sampling,
            .historySelection = options.historySelection,
            .trainingRoulette = options.trainingRoulette,
            .terminatorOffset = options.terminatorOffset,
            .primaryNormalMapFiltering = options.primaryNormalMapFiltering,
            .normalMapSpread = options.normalMapSpread,
            .normalMapGrazingMip0 = options.normalMapGrazingMip0,
            .motionAdaptiveLodBias = options.motionAdaptiveLodBias,
            .pathTextureCones = options.pathTextureCones,
            .terminatorCutoff = options.terminatorCutoff,
            .primaryTextureLodBias = options.primaryTextureLodBias,
            .replaceMaxAlpha = options.replaceMaxAlpha,
            .primaryTextureFiltering = options.primaryTextureFiltering,
            .primarySurfaceReplacement = options.primarySurfaceReplacement,
            .lobeFilter = options.lobeFilter,
            .replacementGlow = options.replacementGlow,
            .specularAntialiasing = options.specularAntialiasing,
            .curvedMirrorMotion = options.curvedMirrorMotion,
            .curvedMirrorSearch = options.curvedMirrorSearch,
            .fullResolutionIndirect = options.fullResolutionIndirect,
            .indirectFixedPixel = options.indirectFixedPixel,
            .indirectBounces = static_cast<int>(options.indirectBounces),
            .samplesPerPixel = static_cast<int>(options.samplesPerPixel),
            .radianceCache = options.radianceCache,
            .cacheTermination = options.cacheTermination,
            .cacheSharpReflections = options.cacheSharpReflections,
            .cacheJitter = options.cacheJitter,
            .cacheJitterGeometric = options.cacheJitterGeometric,
            .cacheTerminationAlpha = options.cacheTerminationAlpha,
            .lightOnlyMisAlpha = options.lightOnlyMisAlpha,
            .lightOnlyCandidateAlpha = options.lightOnlyCandidateAlpha,
            .lobePixelFootprint = options.lobePixelFootprint,
            .glowMaxSide = static_cast<int>(options.glowMaxSide),
            .cacheSelfTraining = options.cacheSelfTraining,
            .cacheSelfTrainingDepth = options.cacheSelfTrainingDepth,
            .cacheCoarse = options.cacheCoarse,
            .cacheCoarseThinning = options.cacheCoarseThinning,
            .cacheLightChangeCut = options.cacheLightChangeCut,
            .cacheClamp = options.cacheClamp,
            .cacheTrainingBoost = options.cacheTrainingBoost,
            .cacheTrainingRandomView = options.cacheTrainingRandomView,
            .cachePixelsPerCell = options.cachePixelsPerCell,
            .cacheTrainingTile = static_cast<int>(options.cacheTrainingTile),
            .lightSelection = options.lightSelection,
            .triangleSampling = options.triangleSampling,
            .environment = options.environment,
            .sampleLimit = static_cast<int>(options.sampleLimit),
            .denoise = options.denoise,
            .temporalAccumulation = options.temporalAccumulation,
            .fireflyClamp = options.fireflyClamp,
            .fireflyClampNearMirrors = options.fireflyClampNearMirrors,
            .denoiseSpecularLobe = options.denoiseSpecularLobe,
            .spatialFilterFeedback = options.spatialFilterFeedback,
            .fireflyClampBlockRing = options.fireflyClampBlockRing,
            .fireflyClampCurvedMax = options.fireflyClampCurvedMax,
            .denoiseCurvedStillHistory = options.denoiseCurvedStillHistory,
            .fireflyClampRepayFrames = options.fireflyClampRepayFrames,
            .fireflyLimit = options.fireflyLimit,
            .adaptiveFireflyScale = options.adaptiveFireflyScale,
            .spatialFilterSymmetricStop = options.spatialFilterSymmetricStop,
            .spatialFilterHistoryDeviation = options.spatialFilterHistoryDeviation,
            .denoiseSpecularLobeHistory = options.denoiseSpecularLobeHistory,
            .specularConfidenceCaps = options.specularConfidenceCaps,
            .specularHistoryClip = options.specularHistoryClip,
            .historyConfidence = options.historyConfidence,
            .historyFixFrames = static_cast<int>(options.historyFixFrames),
            .antiLagSigmas = options.antiLagSigmas,
            .denoiseHalfResDiskScale = options.denoiseHalfResDiskScale,
            .denoiseDiskScale = options.denoiseDiskScale,
            .denoiseDiskScaleFrames = options.denoiseDiskScaleFrames,
            .historyFixStride = options.historyFixStride,
            .denoiseMotionHistory = options.denoiseMotionHistory,
            .denoiseMotionSeconds = options.denoiseMotionSeconds,
            .stillAccumulation = options.stillAccumulation,
            .stillAccumulationDelay = static_cast<int>(options.stillAccumulationDelay),
            .jitter = options.jitter,
            .resolve = options.resolve,
            .resolveClip = options.resolveClip,
            .resolveKarisWeights = options.resolveKarisWeights,
            .resolveStillAccumulation = options.resolveStillAccumulation,
            .resolveStillDelay = static_cast<int>(options.resolveStillDelay),
            .resolveStillClipDelay = static_cast<int>(options.resolveStillClipDelay),
            .resolveReplacedSearch = options.resolveReplacedSearch,
            .resolveReplacedBox = options.resolveReplacedBox,
            .resolveCurvedCorrection = options.resolveCurvedCorrection,
            .resolveReactive = options.resolveReactive,
            .resolveReactiveOwnMotion = options.resolveReactiveOwnMotion,
            .lobeFilterFacets = options.lobeFilterFacets,
            .materialMirrors = options.materialMirrors,
            .storedMetalMirrors = options.storedMetalMirrors,
            .partlyMirrorReplacement = options.partlyMirrorReplacement,
            .vertexCurvature = options.vertexCurvature,
            .lobeFilterFoldBound = options.lobeFilterFoldBound,
            .glassReplacement = options.glassReplacement,
            .glassInMirrors = options.glassInMirrors,
            .glassReflections = options.glassReflections,
            .glassInnerReflections = options.glassInnerReflections,
            .glassLayerHistory = options.glassLayerHistory,
            .glassLayerFacetKeys = options.glassLayerFacetKeys,
            .glassFrontPath = options.glassFrontPath,
            .sceneVariants = options.sceneVariants,
            .layerListLimit = options.layerListLimit,
            .dispersionBands = options.dispersionBands,
            .dispersionSlabs = options.dispersionSlabs,
            .dispersionPixelJitter = options.dispersionPixelJitter,
            .mirrorNee = options.mirrorNee,
            .diReuseOrder = static_cast<int>(options.diReuseOrder),
            .cacheTrainingDispersion = options.cacheTrainingDispersion,
            .pathDispersion = options.pathDispersion,
            .glossyPathDispersion = options.glossyPathDispersion,
            .broadPathDispersion = options.broadPathDispersion,
            .causticMnee = options.causticMnee,
            .causticLightOnly = options.causticLightOnly,
            .causticCache = options.causticCache,
            .causticCachePaths = options.causticCachePaths,
            .glassReflectionLimit = options.glassReflectionLimit,
            .glassLayerFireflyScale = options.glassLayerFireflyScale,
            .glassLayerCurvedFirefly = options.glassLayerCurvedFirefly,
            .glassLayerFilterSteps = static_cast<int>(options.glassLayerFilterSteps),
            .glassLayerFireflyHistoryFrames = options.glassLayerFireflyHistoryFrames,
            .glassTreeCandidates = options.glassTreeReceiveOnly ? options.glassTreeCandidates : 0,
            .glassGatherCandidates = options.glassGatherCandidates,
            .causticReach = options.causticReach,
            .historyFixMinification = options.historyFixMinification,
            .specularVirtualMotion = options.specularVirtualMotion,
            .specularCurvedVirtualMotion = options.specularCurvedVirtualMotion,
            .footprintQuality = options.footprintQuality,
            .denoiseNormalDetail = options.denoiseNormalDetail,
            .denoiseHalfDirectionHistory = options.denoiseHalfDirectionHistory,
            .specularVirtualConfidence = options.specularVirtualConfidence,
            .restirGiHalfResolutionReuse = options.restirGiHalfResolutionReuse,
            .spatialFilterKernel = options.spatialFilterKernel,
            .renderHeight = options.renderHeight};
        Playback playback;
        if (!options.scenes.empty()) {
            auto created = scene::GpuScene::create(*device, **resources, frames, **pipelines);
            if (!created) {
                return std::unexpected(created.error());
            }
            gpuScene = std::move(*created);
            if (window) {
                auto walking = WalkMode::create(options.headBob);
                if (!walking) {
                    return std::unexpected(walking.error());
                }
                walk = std::move(*walking);
            }
            std::optional<scene::Package> first;
            for (size_t read = 0; read < options.scenes.size(); ++read) {
                const std::filesystem::path& path = options.scenes[read];
                auto package = packageReads[read].get();
                if (!package) {
                    return std::unexpected(package.error()); // its message names the file
                }
                startup.mark(std::format("read {} (the rest of it)", path.stem().string()));
                auto added = gpuScene->addPackage(
                    *package, {.name = path.stem().string(), .emitterPieceSize = options.emitterPieceSize});
                if (!added) {
                    return makeError("{}: {}", path.string(), added.error().message);
                }
                startup.mark(std::format("upload {}", path.stem().string()));
                if (walk) {
                    walk->addPackage(*added, *package);
                    startup.mark(std::format("collision {}", path.stem().string()));
                }
                // Playback drives the first package with clips.
                if (packageControls.animated.isNull() && !package->animations.empty()) {
                    packageControls.animated = *added;
                }
                if (!first) {
                    first = std::move(*package);
                }
            }
            for (const auto& [name, multiplier] : options.lightGroups) {
                if (auto set = gpuScene->setLightGroup(name, multiplier); !set) {
                    return makeError("--light-group: {}", set.error().message);
                }
                if (!gpuScene->findLightGroup(name)) {
                    return makeError("--light-group: no package has a light group '{}'", name);
                }
            }
            renderer.setScene(gpuScene.get());
            if (options.animation) {
                if (packageControls.animated.isNull()) {
                    return makeError("no --scene package has an animation '{}'", *options.animation);
                }
                const std::span<const scene::Animation> clips = gpuScene->animations(packageControls.animated);
                const std::optional<uint32_t> clip = findClip(clips, *options.animation);
                if (!clip) {
                    return makeError("{} has no animation '{}' ({} clips)", gpuScene->name(packageControls.animated),
                                     *options.animation, clips.size());
                }
                playback.clip = *clip;
            }
            if (options.time) {
                playback.time = *options.time;
                playback.playing = options.timeStep.has_value();
            }
            StartingView start = startingView(*first);
            if (options.camera) {
                constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
                const auto& [x, y, z, yaw, pitch] = *options.camera;
                start.viewToWorld = mulAffine(makeTranslation({x, y, z}),
                                              mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, yaw * kRadiansPerDegree),
                                                        makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree)));
            }
            cameraController.emplace(start.viewToWorld, start.verticalFov, start.speed);
            if (walk && options.walk) {
                walk->enter(window->handle(), *cameraController);
            }
            debugView.depthMax = start.depthMax;
            const scene::GpuSceneStats stats = gpuScene->stats();
            log::info("scene of {} packages: {} meshes, {} instances, {} materials, {} textures, {} emitters",
                      stats.packages, stats.meshes, stats.instances, stats.materials, stats.textures, stats.emitters);
        }

        std::optional<PassTimingsCsv> timingsCsv;
        if (options.timingsCsv) {
            auto opened = PassTimingsCsv::open(*options.timingsCsv);
            if (!opened) {
                return std::unexpected(opened.error());
            }
            timingsCsv = std::move(*opened);
        }
        PassTimingsView timingsView;
        std::optional<uint64_t> shownTimingsFrame;

        PathRecorder recorder{.arguments = options.commandLine};
        std::optional<renderer::CameraPath> replay;
        if (options.replayPath) {
            auto read = renderer::readCameraPath(*options.replayPath);
            if (!read) {
                return std::unexpected(read.error());
            }
            if (read->frames.empty()) {
                return makeError("the camera path {} has no frames", options.replayPath->string());
            }
            replay = std::move(*read);
            log::info("replaying {} ({} frames)", options.replayPath->string(), replay->frames.size());
        }
        const uint32_t frameLimit =
            options.replayLength ? static_cast<uint32_t>(replay->frames.size()) : options.frameLimit;

        std::vector<std::string> shaderErrors;

        const auto startTime = std::chrono::steady_clock::now();
        // F12 or the status window's checkbox: fullscreen, exclusive where the driver grants it.
        bool fullscreen = options.fullscreen;
        bool retryExclusive = false;
        // Tab hides and shows the UI. ImGui moves its keyboard focus with Tab, so the key reaches it only while a text
        // field is being typed into, where Tab still moves between fields and hides nothing.
        bool uiVisible = true;
        PanelState panel;
        const Window::EventObserver forwardToGui = [&gui, &cameraController, &walk, &fullscreen, &retryExclusive,
                                                    &uiVisible](const SDL_Event& event) {
            if (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_F12 && !event.key.repeat) {
                fullscreen = !fullscreen;
            }
            // Escape quits unless the mouse is locked to walking, where it frees the mouse (WalkMode) and a second
            // Escape quits, so fullscreen walking has a way out; while a UI field is being typed into or an item is
            // held it belongs to ImGui. Read before the event reaches either, so a key that changes their state is
            // judged by the state it was pressed in.
            const bool quit = event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE && !event.key.repeat &&
                              !(walk && walk->mouseLocked()) && !ImGui::GetIO().WantTextInput &&
                              !ImGui::IsAnyItemActive();
            const bool tabKey =
                (event.type == SDL_EVENT_KEY_DOWN || event.type == SDL_EVENT_KEY_UP) && event.key.key == SDLK_TAB;
            if (tabKey && !ImGui::GetIO().WantTextInput) {
                if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
                    uiVisible = !uiVisible;
                }
                return false;
            }
            // Exclusive mode is lost when the window loses focus; take it again on return.
            if (event.type == SDL_EVENT_WINDOW_FOCUS_GAINED) {
                retryExclusive = true;
            }
            // While walking with the mouse locked, the mouse looks around and the UI doesn't see it.
            const bool mouseEvent = event.type == SDL_EVENT_MOUSE_MOTION || event.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
                                    event.type == SDL_EVENT_MOUSE_BUTTON_UP || event.type == SDL_EVENT_MOUSE_WHEEL;
            if (!(walk && walk->mouseLocked() && mouseEvent)) {
                gui->processEvent(event);
            }
            const ImGuiIO& io = ImGui::GetIO();
            if (walk && cameraController) {
                walk->processEvent(event, io.WantCaptureMouse, io.WantCaptureKeyboard, *cameraController);
            }
            if (cameraController && !(walk && walk->active())) {
                cameraController->processEvent(event, io.WantCaptureMouse);
            }
            return quit;
        };
        // Saves a captured frame as a picture: some debug views put data in the display's alpha (the texture LOD, the
        // stored luminance), so it's made opaque.
        const auto saveCapture = [&renderer](const std::filesystem::path& path) -> Result<> {
            std::optional<renderer::Renderer::Capture> capture = renderer.takeCapture();
            if (!capture) {
                return makeError("no frame was captured for {}", path.string());
            }
            for (size_t alpha = 3; alpha < capture->rgba8.size(); alpha += 4) {
                capture->rgba8[alpha] = 255;
            }
            if (auto written = writePng(path, capture->extent.width, capture->extent.height, capture->rgba8);
                !written) {
                return std::unexpected(written.error());
            }
            log::info("saved {} ({}x{})", path.string(), capture->extent.width, capture->extent.height);
            return {};
        };
        // With --screenshot-frames, each of the last frames is saved as soon as it completes (the capture buffer holds
        // one frame), numbered by its index.
        const bool screenshotSequence = options.screenshot && options.screenshotFrames > 1;
        const auto sequencePath = [&options](uint32_t index) {
            std::filesystem::path path = *options.screenshot;
            path.replace_filename(std::format("{}_{:04}{}", options.screenshot->stem().string(), index,
                                              options.screenshot->extension().string()));
            return path;
        };

        VkExtent2D memoryLogExtent{};
        uint64_t memoryLogFrame = 0;
        auto lastFrameTime = std::chrono::steady_clock::now();
        float smoothedFrameSeconds = 0.0F; // for the denoiser's history while moving
        std::optional<renderer::FrameSettings> lastSettings;
        uint64_t peakAllocated = 0; // the exercises' largest allocation total since their last log
        for (uint32_t iteration = 0; frameLimit == 0 || iteration < frameLimit; ++iteration) {
            ZoneScopedN("Frame");
            if (window) {
                if (!window->pumpEvents(forwardToGui) || panel.quit) {
                    break;
                }
                if (options.exerciseResize && exercisePhase(options, iteration) == kResizeFrame) {
                    const bool resized = options.exerciseEvery == 0 || (iteration / options.exerciseEvery) % 2 == 0;
                    window->setSize(resized ? kResizedWidth : kWindowWidth, resized ? kResizedHeight : kWindowHeight);
                    if (options.exerciseEvery != 0) {
                        log::info("exercise at frame {}: {:.1f} MiB allocated, at most {:.1f} MiB since the last",
                                  iteration, static_cast<double>(device->allocatedBytes()) / (1024.0 * 1024.0),
                                  static_cast<double>(peakAllocated) / (1024.0 * 1024.0));
                        peakAllocated = 0;
                    }
                }
                const rhi::Swapchain* swapchain = frames.swapchain();
                if (fullscreen != window->fullscreen()) {
                    window->setFullscreen(fullscreen);
                    frames.setExclusiveFullscreen(fullscreen ? window->monitorHandle() : nullptr);
                } else if (retryExclusive && fullscreen && swapchain != nullptr && swapchain->supportsExclusive() &&
                           !swapchain->exclusive()) {
                    frames.setExclusiveFullscreen(window->monitorHandle());
                }
                retryExclusive = false;
            }

            // Hot reload, at the frame boundary: no command buffer is being recorded, and a replaced pipeline is
            // destroyed only once the frames that used it retire.
            if (const rhi::ReloadReport report = (*pipelines)->pollChanged(kShaderPollFiles);
                report.reloaded + report.failed > 0) {
                shaderErrors = (*pipelines)->errors();
            }

            // The real-time frame's samples per pixel (decision 0226): that many subframes at this frame's camera and
            // time, the last presented. The first begins here, without an image when more follow.
            const uint32_t subframes =
                reference.realtime && !reference.enabled
                    ? static_cast<uint32_t>(
                          std::clamp(reference.samplesPerPixel, 1, static_cast<int>(kMaxRealtimeSamplesPerPixel)))
                    : 1U;
            auto begun = frames.beginFrame(window ? window->pixelExtent() : VkExtent2D{}, subframes == 1);
            if (!begun) {
                return std::unexpected(begun.error());
            }
            if (!begun->has_value()) {
                // Minimized or out of date: nothing to render into. Wait for the window instead of spinning.
                std::this_thread::sleep_for(std::chrono::milliseconds(16));
                continue;
            }
            const rhi::Frame& frame = **begun;
            if (iteration == rhi::kFramesInFlight) {
                startup.mark("first frame's GPU work");
                startup.report();
            }
            // Video memory against the driver's budget once a new size's resources exist (decision 0231): at startup
            // and a few frames after every resize, when the old size's resources have retired.
            const VkExtent2D memoryExtent =
                frame.targetImage != VK_NULL_HANDLE ? frame.targetExtent : options.headlessSize;
            if (memoryExtent.width != memoryLogExtent.width || memoryExtent.height != memoryLogExtent.height) {
                memoryLogExtent = memoryExtent;
                memoryLogFrame = frame.number + (uint64_t{2} * rhi::kFramesInFlight) + 1;
            }
            if (frame.number == memoryLogFrame) {
                const rhi::Device::VideoMemory memory = device->videoMemory();
                const renderer::MemoryStepDown& steps = renderer.memoryStepDown();
                log::info("video memory at {} x {}: {:.0f} MiB of a {:.0f} MiB budget{}", memoryExtent.width,
                          memoryExtent.height, static_cast<double>(memory.usage) / (1024.0 * 1024.0),
                          static_cast<double>(memory.budget) / (1024.0 * 1024.0),
                          steps.steppedDown() ? std::format(" (stepped down: {})", renderer::describeMemorySteps(steps))
                                              : std::string());
            }

            // Timings arrive kFramesInFlight frames late, once their frame slot comes around again.
            if (!frames.lastTimings().empty() && frames.lastTimingsFrame() >= firstFrame &&
                shownTimingsFrame != frames.lastTimingsFrame()) {
                shownTimingsFrame = frames.lastTimingsFrame();
                timingsView.update(frames.lastTimings());
                if (timingsCsv) {
                    timingsCsv->write(*shownTimingsFrame, frames.lastTimings());
                }
            }

            if (uiPass) {
                uiPass->newFrame();
                gui->newFrame();
                drawStatusWindow(*device, frames, renderer, timingsView, validation, debugView, post, reference,
                                 playback, cameraController ? &*cameraController : nullptr, gpuScene.get(),
                                 packageControls, lightGroupControls, recorder, fullscreen, walk ? &*walk : nullptr,
                                 uiVisible, panel);
                drawShaderErrors(shaderErrors);
                ImGui::Render();
            }
            const auto now = std::chrono::steady_clock::now();
            const std::chrono::duration<float> elapsed = now - startTime;
            const std::chrono::duration<float> frameTime = now - lastFrameTime;
            lastFrameTime = now;
            // Frames of history while moving, from seconds (decision 0106). A replay takes its recorded frame times and
            // a window its own, smoothed so a hitch doesn't swing it; headless frames take the fixed count, so they
            // repeat.
            const float measuredSeconds = std::min(frameTime.count(), 0.25F);
            smoothedFrameSeconds =
                smoothedFrameSeconds > 0.0F ? std::lerp(smoothedFrameSeconds, measuredSeconds, 0.05F) : measuredSeconds;
            const float historyFrameSeconds =
                replay ? replay->frames[std::min<size_t>(iteration, replay->frames.size() - 1)].seconds
                       : (window ? smoothedFrameSeconds : 0.0F);
            // With subframes, each lasts its share of the displayed frame: the history keeps its seconds, and a
            // fixed count its displayed frames.
            const uint32_t motionHistory =
                reference.denoiseMotionSeconds > 0.0F && reference.denoiseMotionHistory > 0 &&
                        historyFrameSeconds > 0.0F
                    ? renderer::motionHistoryFrames(reference.denoiseMotionSeconds,
                                                    historyFrameSeconds / static_cast<float>(subframes))
                    : static_cast<uint32_t>(std::max(reference.denoiseMotionHistory, 0)) * subframes;
            renderer::FrameSettings settings{
                .timeSeconds = elapsed.count(),
                .headlessExtent = options.headlessSize,
                .renderHeight = reference.renderHeight,
                .mode = reference.enabled     ? renderer::RenderMode::Reference
                        : reference.realtime  ? renderer::RenderMode::Realtime
                        : reference.prototype ? renderer::RenderMode::Prototype
                                              : renderer::RenderMode::DebugView,
                .debugView = debugView,
                .reference = {.environment =
                                  float3{reference.environment, reference.environment, reference.environment},
                              .lightSelection = reference.lightSelection,
                              .triangleSampling = reference.triangleSampling,
                              .seed = options.seed,
                              .validationBsdf = options.validationBsdf,
                              .causticLightOnly = reference.causticLightOnly},
                .referenceView = {.component = reference.component},
                .referenceSampleLimit = static_cast<uint32_t>(std::max(reference.sampleLimit, 1)),
                .fullResolutionIndirect = reference.fullResolutionIndirect,
                .realtime =
                    {.view = reference.realtimeView,
                     .lightCandidates = static_cast<uint32_t>(std::max(reference.lightCandidates, 0)),
                     .bsdfCandidate = reference.bsdfCandidate,
                     .nearMirrorBsdfCandidates = static_cast<uint32_t>(std::clamp(
                         reference.nearMirrorBsdfCandidates, 1, static_cast<int>(renderer::kMaxBsdfCandidates))),
                     .nearMirrorTemporalReuse = reference.nearMirrorTemporalReuse,
                     .triangleSampling = reference.restirTriangleSampling,
                     .restirMutations = static_cast<uint32_t>(
                         std::clamp(reference.restirMutations, 0, static_cast<int>(renderer::kMaxRestirMutations))),
                     .restirGiSpatialNeighbors = static_cast<uint32_t>(std::clamp(
                         reference.restirGiNeighbors, 0, static_cast<int>(renderer::kMaxGiSpatialNeighbors))),
                     .seed = options.seed,
                     .lightGrid = reference.lightGrid,
                     .restirGi = reference.restirGi,
                     .restirGiTemporalReuse = reference.restirGiTemporal,
                     .restirGiHalfResolutionReuse = reference.restirGiHalfResolutionReuse,
                     .spatialFilterKernel = reference.spatialFilterKernel,
                     .restirGiHistoryLimit = static_cast<uint32_t>(
                         std::clamp(reference.restirGiHistory, 1, static_cast<int>(kMaxHistoryLimit))),
                     .restirGiMotionHistoryLimit = static_cast<uint32_t>(
                         std::clamp(reference.restirGiMotionHistory, 0, static_cast<int>(kMaxHistoryLimit))),
                     .restirGiBoilingFilter = std::clamp(reference.restirGiBoilingFilter, 0.0F, 1.0F),
                     .restirGiMutations = static_cast<uint32_t>(
                         std::clamp(reference.restirGiMutations, 0, static_cast<int>(renderer::kMaxRestirGiMutations))),
                     .restirGiRoughAlpha = std::max(reference.restirGiRoughAlpha, 0.0F),
                     .restirGiJacobianLimit = reference.restirGiJacobianLimit,
                     .restirGiReconnectionDistance = std::max(reference.restirGiReconnectionDistance, 0.0F),
                     .layerListLimit = reference.layerListLimit,
                     .restirGiRoughReceivers = reference.restirGiRoughReceivers,
                     .lightGridSlots = static_cast<uint32_t>(std::max(reference.lightGridSlots, 1)),
                     .lightGridJitter = reference.lightGridJitter,
                     .lightGridCoherentPicks = reference.lightGridCoherentPicks,
                     .lightGuide = reference.lightGuide,
                     .lightGuideShare = std::clamp(reference.lightGuideShare, 0.0F, 1.0F),
                     .lightGuideTarget = reference.lightGuideTarget,
                     .temporalReuse = reference.temporalReuse,
                     .historyLimit = static_cast<uint32_t>(std::max(reference.historyLimit, 1)),
                     .lightChangeHistoryLimit = static_cast<uint32_t>(std::max(reference.lightChangeHistoryLimit, 0)),
                     .movingLightHistoryLimit = static_cast<uint32_t>(std::max(reference.movingLightHistoryLimit, 0)),
                     .biasCorrection = reference.biasCorrection,
                     .spatialReuse = reference.spatialReuse,
                     .spatialNeighbors = static_cast<uint32_t>(std::max(reference.spatialNeighbors, 1)),
                     .spatialNeighborsLongHistory =
                         static_cast<uint32_t>(std::max(reference.spatialNeighborsLongHistory, 0)),
                     .spatialNeighborsSettled = static_cast<uint32_t>(std::max(reference.spatialNeighborsSettled, 0)),
                     .spatialLongHistory = static_cast<uint32_t>(std::max(reference.spatialLongHistory, 1)),
                     .checkerboard = reference.checkerboard,
                     .visibilityReuse = reference.visibilityReuse,
                     .sampling = reference.sampling,
                     .historySelection = reference.historySelection,
                     .spatialRadius = reference.spatialRadius,
                     .spatialBiasCorrection = reference.spatialBiasCorrection,
                     .terminatorOffset = reference.terminatorOffset,
                     .primaryTextureFiltering = reference.primaryTextureFiltering,
                     .primarySurfaceReplacement = reference.primarySurfaceReplacement,
                     .lobeFilter = reference.lobeFilter,
                     .replacementGlow = reference.replacementGlow,
                     .specularAntialiasing = reference.specularAntialiasing,
                     .curvedMirrorMotion = reference.curvedMirrorMotion,
                     .lobePixelFootprint = std::clamp(reference.lobePixelFootprint, 0.0F, 4.0F),
                     .glowMaxSide = static_cast<uint32_t>(std::clamp(reference.glowMaxSide, 2, 32)),
                     .terminatorCutoff = reference.terminatorCutoff,
                     .replaceMaxAlpha = std::clamp(reference.replaceMaxAlpha, 0.0F, 1.0F),
                     .primaryTextureLodBias = std::min(reference.primaryTextureLodBias, 0.0F),
                     .indirectBounces = static_cast<uint32_t>(
                         std::clamp(reference.indirectBounces, 0, static_cast<int>(renderer::kMaxIndirectBounces))),
                     .indirectResolution = reference.fullResolutionIndirect ? renderer::IndirectResolution::Full
                                           : reference.indirectFixedPixel   ? renderer::IndirectResolution::HalfFixed
                                                                          : renderer::IndirectResolution::HalfRotating,
                     .radianceCache = reference.radianceCache,
                     .cacheTermination = reference.cacheTermination,
                     .cacheClamp = reference.cacheClamp,
                     .cacheTrainingBoost = reference.cacheTrainingBoost,
                     .cacheTrainingRandomView = reference.cacheTrainingRandomView,
                     .cachePixelsPerCell = std::clamp(reference.cachePixelsPerCell, 1.0F, 256.0F),
                     .cacheTrainingTile = static_cast<uint32_t>(
                         std::clamp(reference.cacheTrainingTile, static_cast<int>(renderer::kMinCacheTrainingTile),
                                    static_cast<int>(renderer::kMaxCacheTrainingTile))),
                     .cacheTerminationAlpha = reference.cacheTerminationAlpha,
                     .lightOnlyMisAlpha = reference.lightOnlyMisAlpha,
                     .lightOnlyCandidateAlpha = std::clamp(reference.lightOnlyCandidateAlpha, 0.0F, 1.0F),
                     .cacheSelfTraining = reference.cacheSelfTraining,
                     .cacheSelfTrainingDepth = reference.cacheSelfTrainingDepth,
                     .cacheCoarse = reference.cacheCoarse,
                     .cacheCoarseThinning = reference.cacheCoarseThinning,
                     .cacheSharpReflections = reference.cacheSharpReflections,
                     .cacheJitter = reference.cacheJitter,
                     .cacheJitterGeometric = reference.cacheJitterGeometric,
                     .trainingRoulette = reference.trainingRoulette,
                     .cacheLightChangeCut = reference.cacheLightChangeCut,
                     .denoise = reference.denoise,
                     .temporalAccumulation = reference.temporalAccumulation,
                     .fireflyClamp = reference.fireflyClamp,
                     .fireflyClampNearMirrors = reference.fireflyClampNearMirrors,
                     .fireflyClampBlockRing = reference.fireflyClampBlockRing,
                     .fireflyClampCurvedMax = reference.fireflyClampCurvedMax,
                     .denoiseCurvedStillHistory = reference.denoiseCurvedStillHistory,
                     .fireflyClampRepayFrames = std::max(reference.fireflyClampRepayFrames, 0.0F),
                     .denoiseSpecularLobe = reference.denoiseSpecularLobe,
                     .fireflyLimit = std::max(reference.fireflyLimit, 1.0F),
                     .glassReflectionLimit = reference.glassReflectionLimit,
                     .causticReach = reference.causticReach,
                     .adaptiveFireflyScale = std::max(reference.adaptiveFireflyScale, 0.0F),
                     .denoiseMotionHistory = motionHistory,
                     .occluderInfluence = std::max(reference.occluderInfluence, 0.0F),
                     .spatialFilterIterations =
                         static_cast<uint32_t>(std::clamp(reference.spatialFilterIterations, 0,
                                                          static_cast<int>(renderer::kMaxSpatialFilterIterations))),
                     .spatialFilterFeedback = reference.spatialFilterFeedback,
                     .spatialFilterSymmetricStop = reference.spatialFilterSymmetricStop,
                     .spatialFilterHistoryDeviation = reference.spatialFilterHistoryDeviation,
                     .denoiseSpecularLobeHistory = reference.denoiseSpecularLobeHistory,
                     .specularConfidenceCaps = reference.specularConfidenceCaps,
                     .specularHistoryClip = reference.specularHistoryClip,
                     .historyConfidence = reference.historyConfidence,
                     .denoiseNormalDetail = reference.denoiseNormalDetail,
                     .denoiseHalfDirectionHistory = reference.denoiseHalfDirectionHistory,
                     .normalMapSpread = reference.normalMapSpread,
                     .normalMapGrazingMip0 = reference.normalMapGrazingMip0,
                     .stillAccumulation = reference.stillAccumulation,
                     .stillAccumulationDelay = static_cast<uint32_t>(std::max(reference.stillAccumulationDelay, 0)),
                     .jitter = reference.jitter,
                     .primaryNormalMapFiltering = reference.primaryNormalMapFiltering,
                     .motionAdaptiveLodBias = reference.motionAdaptiveLodBias,
                     .pathTextureCones = reference.pathTextureCones,
                     .resolve = reference.resolve,
                     .resolveClip = reference.resolveClip,
                     .resolveKarisWeights = reference.resolveKarisWeights,
                     .resolveClosestDepth = reference.resolveClosestDepth,
                     .resolveCatmullRom = reference.resolveCatmullRom,
                     .resolveEdgeHistory = reference.resolveEdgeHistory,
                     .resolveStillAccumulation = reference.resolveStillAccumulation,
                     .resolveStillDelay = static_cast<uint32_t>(std::max(reference.resolveStillDelay, 0)),
                     .resolveStillClipDelay = static_cast<uint32_t>(std::max(reference.resolveStillClipDelay, 0)),
                     .resolveReplacedSearch = reference.resolveReplacedSearch,
                     .resolveReplacedBox = reference.resolveReplacedBox,
                     .resolveCurvedCorrection = reference.resolveCurvedCorrection,
                     .resolveReactive = reference.resolveReactive,
                     .resolveReactiveOwnMotion = reference.resolveReactiveOwnMotion,
                     .lobeFilterFacets = reference.lobeFilterFacets,
                     .materialMirrors = reference.materialMirrors,
                     .storedMetalMirrors = reference.storedMetalMirrors,
                     .partlyMirrorReplacement = reference.partlyMirrorReplacement,
                     .vertexCurvature = reference.vertexCurvature,
                     .lobeFilterFoldBound = reference.lobeFilterFoldBound,
                     .glassReplacement = reference.glassReplacement,
                     .glassInMirrors = reference.glassInMirrors,
                     .glassReflections = reference.glassReflections,
                     .glassInnerReflections = reference.glassInnerReflections,
                     .glassLayerHistory = reference.glassLayerHistory,
                     .glassLayerCurvedHistory = reference.glassLayerCurvedHistory,
                     .glassLayerFacetKeys = reference.glassLayerFacetKeys,
                     .coatReflections = reference.coatReflections,
                     .glassFrontPath = reference.glassFrontPath,
                     .glassTreeReceiveOnly = reference.glassTreeCandidates > 0,
                     .sceneVariants = reference.sceneVariants,
                     .dispersionBands = reference.dispersionBands,
                     .dispersionSlabs = reference.dispersionSlabs,
                     .dispersionPixelJitter = reference.dispersionPixelJitter,
                     .mirrorNee = reference.mirrorNee,
                     .diReuseOrder = static_cast<renderer::DiReuseOrder>(std::clamp(reference.diReuseOrder, 0, 2)),
                     .cacheTrainingDispersion = reference.cacheTrainingDispersion,
                     .pathDispersion = reference.pathDispersion,
                     .glossyPathDispersion = reference.glossyPathDispersion,
                     .broadPathDispersion = reference.broadPathDispersion,
                     .leftoverDispersion = reference.leftoverDispersion,
                     .curvedMirrorSearch = reference.curvedMirrorSearch,
                     .causticMnee = reference.causticMnee,
                     .causticLightOnly = reference.causticLightOnly,
                     .causticCache = reference.causticCache,
                     .causticCachePaths = reference.causticCachePaths,
                     .historyFixMinification = reference.historyFixMinification,
                     .footprintQuality = reference.footprintQuality,
                     .specularVirtualMotion = reference.specularVirtualMotion,
                     .specularCurvedVirtualMotion = reference.specularCurvedVirtualMotion,
                     .specularVirtualConfidence = reference.specularVirtualConfidence,
                     .specularVirtualRoughness = reference.specularVirtualRoughness,
                     .spatialFilterLuminanceSigma = std::max(reference.spatialFilterLuminanceSigma, 0.25F),
                     .spatialFilterNormalPower = std::max(reference.spatialFilterNormalPower, 0.0F),
                     .historyFixFrames = static_cast<uint32_t>(std::clamp(reference.historyFixFrames, 0, 32)),
                     .glassLayerFireflyScale = std::max(reference.glassLayerFireflyScale, 0.0F),
                     .glassLayerFireflyHistoryFrames =
                         static_cast<uint32_t>(std::max(reference.glassLayerFireflyHistoryFrames, 0)),
                     .glassTreeCandidates = static_cast<uint32_t>(std::clamp(reference.glassTreeCandidates, 1, 64)),
                     .glassGatherCandidates = static_cast<uint32_t>(std::clamp(reference.glassGatherCandidates, 0, 64)),
                     .glassLayerFilterSteps = static_cast<uint32_t>(std::clamp(reference.glassLayerFilterSteps, 0, 6)),
                     .glassLayerCurvedFirefly = std::max(reference.glassLayerCurvedFirefly, 0.0F),
                     .historyFixStride = reference.historyFixStride,
                     .antiLagSigmas = std::max(reference.antiLagSigmas, 0.0F),
                     .denoiseHalfResDiskScale = std::max(reference.denoiseHalfResDiskScale, 1.0F),
                     .denoiseDiskScale = std::max(reference.denoiseDiskScale, 1.0F),
                     .denoiseDiskScaleFrames = std::max(reference.denoiseDiskScaleFrames, 0.0F)},
                .post = post,
            };
            if (gpuScene) {
                // Packages join and leave here, between the UI and the frame that traces them (decision 0019).
                if (options.exercisePackages && exercisePhase(options, iteration) == kUnloadFrame) {
                    packageControls.unload = gpuScene->packages().back();
                } else if (options.exercisePackages && exercisePhase(options, iteration) == kReloadFrame) {
                    packageControls.load = options.scenes.back().string();
                }
                applyPackageRequests(*gpuScene, packageControls, playback, walk ? &*walk : nullptr);
                applyLightGroupRequests(*gpuScene, lightGroupControls);
                if (gpuScene->contains(packageControls.animated)) {
                    // A replayed path poses the scene as it was recorded.
                    const std::optional<renderer::CameraPathAnimation> recorded =
                        replay ? replay->frames[std::min<size_t>(iteration, replay->frames.size() - 1)].animation
                               : std::nullopt;
                    if (recorded && recorded->clip < gpuScene->animations(packageControls.animated).size()) {
                        playback = {.clip = recorded->clip,
                                    .time = recorded->seconds,
                                    .speed = recorded->speed,
                                    .playing = recorded->speed != 0.0F};
                    } else {
                        playback.advance(options.timeStep.value_or(frameTime.count()),
                                         gpuScene->animations(packageControls.animated));
                    }
                    gpuScene->setAnimation(packageControls.animated, {.clip = playback.clip, .time = playback.time});
                }
            }
            if (walk && walk->active()) {
                walk->update(frameTime.count(), uiPass && ImGui::GetIO().WantCaptureKeyboard);
                settings.camera = walk->camera(cameraController->camera().verticalFov);
            } else if (cameraController) {
                cameraController->update(frameTime.count(), uiPass && ImGui::GetIO().WantCaptureKeyboard);
                settings.camera = cameraController->camera();
                if (options.camera && options.cameraMotion) {
                    constexpr float kRadiansPerDegree = std::numbers::pi_v<float> / 180.0F;
                    const auto& [x, y, z, yaw, pitch] = *options.camera;
                    const auto& [dx, dy, dz, dyaw] = *options.cameraMotion;
                    const uint32_t moving =
                        iteration > options.cameraMotionStart ? iteration - options.cameraMotionStart : 0U;
                    const auto t = static_cast<float>(std::min(moving, options.cameraMotionFrames.value_or(moving)));
                    settings.camera.viewToWorld =
                        mulAffine(makeTranslation({x + (t * dx), y + (t * dy), z + (t * dz)}),
                                  mulAffine(makeRotation({0.0F, 1.0F, 0.0F}, (yaw + (t * dyaw)) * kRadiansPerDegree),
                                            makeRotation({1.0F, 0.0F, 0.0F}, pitch * kRadiansPerDegree)));
                }
            }
            if (replay) {
                settings.camera = replay->frames[std::min<size_t>(iteration, replay->frames.size() - 1)].camera;
            }
            if (recorder.recording) {
                const std::optional<renderer::ExposureReading> reading = renderer.exposureReading();
                recorder.path.frames.push_back(
                    {.camera = settings.camera,
                     .seconds = frameTime.count(),
                     .ev100 = reading ? reading->ev100 : post.ev100,
                     .animation = playback.clip != scene::kNone
                                      ? std::optional(renderer::CameraPathAnimation{
                                            .clip = playback.clip,
                                            .seconds = playback.time,
                                            .speed = playback.playing ? playback.speed : 0.0F})
                                      : std::nullopt});
            }
            const bool sequenceFrame = screenshotSequence && iteration + options.screenshotFrames >= frameLimit;
            std::optional<rhi::Frame> next;
            const rhi::Frame* rendering = &frame;
            for (uint32_t sample = 0; sample < subframes; ++sample) {
                const bool last = sample + 1 == subframes;
                if (sample > 0) {
                    auto begunNext = frames.beginFrame(window ? window->pixelExtent() : VkExtent2D{}, last);
                    if (!begunNext) {
                        return std::unexpected(begunNext.error());
                    }
                    if (!begunNext->has_value()) {
                        break; // minimized or out of date: the displayed frame ends with the subframes it has
                    }
                    next = **begunNext;
                    rendering = &*next;
                }
                renderer::FrameSettings sampleSettings = settings;
                sampleSettings.subframe = sample > 0;
                sampleSettings.cameraCut = settings.cameraCut && sample == 0;
                if (rendering->targetImage == VK_NULL_HANDLE && frames.swapchain() != nullptr) {
                    sampleSettings.windowExtent = frames.swapchain()->extent();
                }
                if (last && options.screenshot && (sequenceFrame || iteration + 1 == frameLimit)) {
                    renderer.requestCapture();
                }
                if (last && options.referenceExr && iteration + 1 == frameLimit) {
                    renderer.requestReferenceCapture();
                }
                if (auto rendered = renderer.render(*rendering, sampleSettings); !rendered) {
                    return std::unexpected(rendered.error());
                }
                reportNonFinite(renderer.takeFiniteReports(), nonFiniteFrames);
                if (auto ended = frames.endFrame(*rendering); !ended) {
                    return std::unexpected(ended.error());
                }
            }
            lastSettings = settings;
            if (options.exerciseEvery != 0) {
                peakAllocated = std::max(peakAllocated, device->allocatedBytes());
            }
            if (iteration == 0) {
                startup.mark("first frame recorded");
            }
            if (sequenceFrame) {
                if (auto idle = frames.waitIdle(); !idle) {
                    return std::unexpected(idle.error());
                }
                if (auto saved = saveCapture(sequencePath(iteration)); !saved) {
                    return std::unexpected(saved.error());
                }
            }
            FrameMark;
        }

        if (auto idle = frames.waitIdle(); !idle) {
            return std::unexpected(idle.error());
        }
        reportNonFinite(renderer.drainFiniteReports(), nonFiniteFrames);
        if (options.referenceExr) {
            std::optional<renderer::Renderer::ReferenceCapture> capture = renderer.takeReferenceCapture();
            if (!capture || !lastSettings) {
                return makeError("no reference frame was captured for {}", options.referenceExr->string());
            }
            const ReferenceMetadata metadata{
                .scene = joinPaths(options.scenes),
                .commit = VCPT_GIT_COMMIT,
                .camera = lastSettings->camera,
                .settings = lastSettings->reference,
                .animation = gpuScene && gpuScene->contains(packageControls.animated)
                                 ? gpuScene->animation(packageControls.animated)
                                 : scene::AnimationState{},
                .lightGroups = gpuScene ? std::vector<scene::LightGroup>(gpuScene->lightGroups().begin() + 1,
                                                                         gpuScene->lightGroups().end())
                                        : std::vector<scene::LightGroup>{},
            };
            if (auto written = writeReferenceOutput(*options.referenceExr, *capture, metadata); !written) {
                return std::unexpected(written.error());
            }
            log::info("saved {} ({}x{}, {} samples per pixel) and its sidecar", options.referenceExr->string(),
                      capture->extent.width, capture->extent.height, capture->samples);
        }
        if (options.screenshot && !screenshotSequence) {
            if (auto saved = saveCapture(*options.screenshot); !saved) {
                return std::unexpected(saved.error());
            }
        }
        if (const std::optional<renderer::ExposureReading> reading = renderer.exposureReading(); reading) {
            log::info("auto-exposure: metered {:.3g} cd/m², EV100 {:.2f} (target {:.2f})", reading->meteredLuminance,
                      reading->ev100, reading->targetEv100);
        }
        if (auto saved = (*pipelines)->saveCache(); !saved) {
            log::warning("{}", saved.error().message);
        }
    }

    if (nonFiniteFrames > 0) {
        log::error("{} frame(s) produced NaN or Inf pixels", nonFiniteFrames);
        return EXIT_FAILURE;
    }
    if (const uint32_t messages = validationStats.total(); messages > 0) {
        log::error("{} validation message(s) were reported ({} errors, {} warnings)", messages,
                   validationStats.errors.load(), validationStats.warnings.load());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

} // namespace

} // namespace vcpt::app

namespace {

int runMain(std::span<char* const> args) {
    using namespace vcpt;

    const auto options = app::parseOptions(args.empty() ? args : args.subspan(1));
    if (!options) {
        log::error("{}", options.error().message);
        std::println(stderr, "{}", app::kUsage);
        return EXIT_FAILURE;
    }
    VCPT_ASSERT(!options->testAbort);
    if (options->showHelp) {
        std::println("{}", app::kUsage);
        return EXIT_SUCCESS;
    }

    const auto exitCode = app::run(*options);
    if (!exitCode) {
        log::error("{}", exitCode.error().message);
        return EXIT_FAILURE;
    }
    return *exitCode;
}

} // namespace

int main(int argc, char** argv) {
    vcpt::configureFailureReporting();
    // SDL keeps state past its subsystems (the base path SDL_GetBasePath caches, for one) until SDL_Quit: the debug
    // CRT's leak dump at exit found it. Last, after runMain has destroyed everything else.
    struct SdlQuit {
        SdlQuit() = default;
        SdlQuit(const SdlQuit&) = delete;
        SdlQuit& operator=(const SdlQuit&) = delete;
        SdlQuit(SdlQuit&&) = delete;
        SdlQuit& operator=(SdlQuit&&) = delete;
        ~SdlQuit() { SDL_Quit(); }
    } const sdlQuit;
#ifdef _DEBUG
    // The debug CRT lists every heap block still allocated at exit on stderr ("Detected memory leaks!"); the smoke
    // runs fail on it (tests/CMakeLists.txt). Not in the test executables, whose static containers (doctest's
    // registry) are still alive when the CRT checks.
    _CrtSetDbgFlag(_CrtSetDbgFlag(_CRTDBG_REPORT_FLAG) | _CRTDBG_LEAK_CHECK_DF);
#endif
    // Errors travel as Result values. This catch is only for the standard library's own exceptions (allocation,
    // formatting), so they end the run with a message instead of a crash. The handlers use fputs, which can't throw.
    try {
        return runMain(std::span<char* const>(argv, static_cast<size_t>(argc)));
    } catch (const std::exception& exception) {
        std::fputs("[error] unhandled exception: ", stderr);
        std::fputs(exception.what(), stderr);
        std::fputs("\n", stderr);
    } catch (...) {
        std::fputs("[error] unhandled exception of unknown type\n", stderr);
    }
    return EXIT_FAILURE;
}
