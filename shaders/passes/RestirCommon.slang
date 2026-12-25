// What ReSTIR DI's passes share (plan: Real-time frame pipeline, pass 7; the design notes): the pixel's
// surface rebuilt from its primary hit record, a light sample's unshadowed contribution there (the target function p̂),
// and the two candidate strategies' densities in area measure (invariant 2). Every pass evaluates samples through
// these, so the candidates, temporal reuse and the shading can't disagree.

import bsdf.Dielectric;
import bsdf.Ggx;
import bsdf.Glass;
import bsdf.StandardBsdf;
import core.Bindless;
import core.Color;
import core.Constants;
import core.Emission;
import core.Hash;
import core.HashGrid;
import core.LightBvh;
import core.LightGrid;
import core.LightGuide;
import core.LightOnlyTrace;
import core.Lights;
import core.Packing;
import core.RayOffset;
import core.Replacement;
import core.Reprojection;
import core.Reservoir;
import core.Scene;
import core.Spectral;
import core.Sobol;
import core.ThreadTiling;
import core.Trace;

#include "shared/Realtime.h"

// The ray segments of one pixel's frame, for their hashed alpha decisions (invariant 4). The shadow ray of the selected
// sample uses the same seed in pass 7a's visibility test and pass 7d's shading, so with stochastic opacity the two
// agree on the same segment instead of multiplying two independent decisions.
static const uint kBsdfCandidateSegment = 0;
static const uint kShadowSegment = 1;
static const uint kTemporalVisibilitySegment = 2; // temporal reuse's ray from last frame's surface (7b)
static const uint kSpatialVisibilitySegment = 3;  // spatial reuse's rays from neighbor i's surface: 3 + i (7c)

// shared/Realtime.h's VCPT_BIAS_CORRECTION_*, for the passes that import this module (macros don't travel through an
// import, and including the header there would declare RestirParams twice).
static const uint kBiasCorrectionNone = VCPT_BIAS_CORRECTION_NONE;
static const uint kBiasCorrectionUnshadowed = VCPT_BIAS_CORRECTION_UNSHADOWED;
static const uint kBiasCorrectionRayTraced = VCPT_BIAS_CORRECTION_RAY_TRACED;

// What 7d writes to the output image (RealtimeView): the lit view or the samples view.
static const uint kRealtimeViewLit = VCPT_REALTIME_VIEW_LIT;
static const uint kRealtimeViewSamples = VCPT_REALTIME_VIEW_SAMPLES;
static const uint kRealtimeViewCacheCells = VCPT_REALTIME_VIEW_CACHE_CELLS;
static const uint kRealtimeViewCacheLight = VCPT_REALTIME_VIEW_CACHE_LIGHT;
static const uint kRealtimeViewCacheOccupancy = VCPT_REALTIME_VIEW_CACHE_OCCUPANCY;
static const uint kRealtimeViewIndirectEnds = VCPT_REALTIME_VIEW_INDIRECT_ENDS;

// RestirParams::indirectTerms (macros don't travel through an import).
static const uint kIndirectTermFirstLight = VCPT_INDIRECT_TERM_FIRST_LIGHT;
static const uint kIndirectTermLaterLight = VCPT_INDIRECT_TERM_LATER_LIGHT;
static const uint kIndirectTermFirstCache = VCPT_INDIRECT_TERM_FIRST_CACHE;
static const uint kIndirectTermLaterCache = VCPT_INDIRECT_TERM_LATER_CACHE;
static const uint kIndirectTermEmission = VCPT_INDIRECT_TERM_EMISSION;
static const uint kRealtimeViewGuide = VCPT_REALTIME_VIEW_GUIDE;
static const uint kRealtimeViewConfidence = VCPT_REALTIME_VIEW_CONFIDENCE;
// The largest luminance history confidence keeps (a half's largest finite value).
static const float kHistoryLuminanceMax = 65504.0;
static const uint kHistoryNearest = VCPT_HISTORY_NEAREST;
static const uint kIndirectHalfRotating = VCPT_INDIRECT_HALF_ROTATING;
static const uint kMaxBsdfCandidates = VCPT_MAX_BSDF_CANDIDATES;

// Below this GGX α a surface is a near-mirror (decisions 0035, 0049 and 0050): it takes no part in spatial reuse, draws
// RestirParams::nearMirrorBsdfCandidates BSDF candidates, takes no terminator offset, and with
// RestirParams::nearMirrorTemporalReuse off takes no part in temporal reuse either. The plan's near-mirror constant for the indirect path starts
// at the same value (plan: pass 8). It depends on materials alone, so the rules that key off it bias nothing.
static const float kNearMirrorAlpha = VCPT_NEAR_MIRROR_ALPHA;
// The denoiser treats specular light from this roughness (GGX α) up like diffuse: 10b's full history cap and 10e's full
// spatial kernel; below it, both shrink toward a near-mirror's (roughnessRamp).
static const float kRoughSpecularAlpha = 0.3;

// 0 at a near-mirror (kNearMirrorAlpha and below) to 1 from kRoughSpecularAlpha up: how far a specular signal is from a
// mirror's, whose light is a reflected image that neither time nor neighbors may average.
float roughnessRamp(float alpha) {
    return saturate((alpha - kNearMirrorAlpha) / (kRoughSpecularAlpha - kNearMirrorAlpha));
}
static const uint kIndirectFull = VCPT_INDIRECT_FULL;
// RestirParams::causticMnee's modes (VCPT_CAUSTICS_*).
static const uint kCausticsMneeAlone = VCPT_CAUSTICS_MNEE_ALONE;
static const uint kCausticsMnee = VCPT_CAUSTICS_MNEE;
static const uint kCausticsCache = VCPT_CAUSTICS_CACHE;

// --- Path tracing in the real-time frame: the indirect path (8c) and the cache's training paths (8a) ---

// Plain next event estimation samples by solid angle where it can, as the reference's default (decision 0032 took
// area sampling for ReSTIR's candidates only, where resampling makes up for it).
static const uint kPathTriangleSampling = VCPT_TRIANGLE_SAMPLING_SOLID_ANGLE;

// A hit found by a path ray, in the primary hit record's terms (the geometry within its instance).
PrimaryHit pathHit(RestirParams* params, PathHit hit) {
    PrimaryHit result;
    result.hit = hit.hit;
    result.instance = hit.instance;
    result.localGeometry = hit.hit ? hit.geometry - params.instances[hit.instance].firstGeometry : 0;
    result.primitive = hit.primitive;
    result.barycentrics = hit.barycentrics;
    result.distance = hit.distance;
    result.replaced = false;
    return result;
}

// A path's previous vertex, for the MIS weight of the emission the next ray finds: where the light strategy would have
// sampled from, with which normal, the BSDF's solid-angle density for the direction, and whether the BSDF strategy
// covers it at all (bsdfAreaPdf's rule: not where the terminator offset moves the origin, decision 0038).
struct PathVertexMis {
    float3 position;
    float3 horizonNormal;
    float bsdfPdf;
    bool covered;
    bool delta; // the direction was a delta sample (decision 0096): no light strategy produces it
    // Every direction from the camera to here was a delta sample: what the next hit shows, the camera sees (a
    // display-only emitter's emission counts only then; decision 0100).
    bool cameraChain;
    // The vertex's BSDF ray finds light-only emitters too (decision 0126: pathFindsLightOnly, and not a delta
    // sample), from `rayOrigin`.
    bool findsLightOnly;
    float3 rayOrigin;
    // A glass vertex (M10 step 2): its light sampling reaches both sides, so emission its BSDF ray finds below its
    // horizon is weighed against light sampling too, instead of counting whole.
    bool twoSided;
};

PathVertexMis noPathVertex() {
    PathVertexMis vertex;
    vertex.position = float3(0.0);
    vertex.horizonNormal = float3(0.0);
    vertex.bsdfPdf = 0.0;
    vertex.covered = false;
    vertex.delta = false;
    vertex.cameraChain = false;
    vertex.findsLightOnly = false;
    vertex.rayOrigin = float3(0.0);
    vertex.twoSided = false;
    return vertex;
}

// The vertex at `surface` once its BSDF chose `direction` with solid-angle density `bsdfPdf`, or as a delta sample.
PathVertexMis pathVertex(RestirSurface surface, float3 direction, float bsdfPdf, bool delta) {
    PathVertexMis vertex;
    vertex.position = surface.position;
    vertex.horizonNormal = surface.horizonNormal;
    vertex.bsdfPdf = bsdfPdf;
    vertex.covered = terminatorOffsetAmount(surface, direction) <= 0.0;
    vertex.delta = delta;
    vertex.cameraChain = false;
    vertex.findsLightOnly = false;
    vertex.rayOrigin = surface.rayOrigin;
    vertex.twoSided = false;
    return vertex;
}

// Whether a geometry's emission is seen by the camera alone (decision 0100). Here, since an importing module doesn't get
// the shared headers' macros.
bool displayOnlyGeometry(RestirParams* params, uint geometry) {
    return (params.materials[params.geometries[geometry].material].flags & VCPT_MATERIAL_DISPLAY_ONLY) != 0;
}

// The MIS weight of emission a BSDF ray from `previous` found at `hit` (at `position`, along `direction`): the power
// heuristic against light sampling from the previous vertex, which can reach it only above that vertex's horizon.
// A display-only emitter's emission counts only where the camera sees it (decision 0100): 1 along a camera chain,
// else 0.
float pathEmissionWeight(RestirParams* params, LightSelection selection, PathVertexMis previous, PrimaryHit hit,
                         float3 position, float3 direction) {
    const GpuInstance instance = params.instances[hit.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + hit.localGeometry];
    if ((params.materials[geometry.material].flags & VCPT_MATERIAL_DISPLAY_ONLY) != 0) {
        return previous.cameraChain ? 1.0 : 0.0;
    }
    // After a delta sample no light strategy could have found this emission (decision 0096; pbrt-v4's
    // specularBounce, Mitsuba 3's bsdf_delta): it counts whole.
    if (previous.delta) {
        return 1.0;
    }
    if (!previous.covered) {
        return 0.0;
    }
    const uint emitter = emitterOfHit(instance, geometry, hit.primitive, hit.barycentrics);
    if (emitter == VCPT_NO_EMITTER || params.emitterCount == 0 ||
        (!previous.twoSided && dot(direction, previous.horizonNormal) <= 0.0)) {
        return 1.0;
    }
    const float selectionPmf =
        chosenEmitterPmf(selection, previous.position, previous.horizonNormal, emitter);
    const float lightPdf =
        emitterPdf(restirEmitter(params, emitter), selectionPmf, previous.position, position, kPathTriangleSampling);
    return powerHeuristic(previous.bsdfPdf, lightPdf);
}

// Whether a path vertex's BSDF ray finds light-only emitters too (decision 0126): a vertex glossier than
// RestirParams::lightOnlyMisAlpha. A light-only emitter is otherwise sampled by light sampling alone, at MIS weight 1
// (decision 0100), which at a glossy vertex leaves its highlight to single samples of the GGX peak: in the Backrooms'
// metal room, single light samples of 10 000 units against a mean of 0.9, from the metal (α 0.004 to 0.03) and from
// an α 0.16 fixture part centimeters from its emitter. A rule of the vertex alone, so both strategies' weights agree
// on it. Only where the specular lobe carries the vertex's light (more than VCPT_CACHE_TERMINATION_SPECULAR of its
// albedo, the cache's own test of a glossy vertex): at a dielectric wall of α 0.25 the light sample is already close
// to ideal, and sharing its weight with rare BSDF hits of the emitter added variance (the Backrooms' moving-camera
// blob test read a third more hot pixels). Rough vertices keep weight 1 too.
bool pathFindsLightOnly(RestirParams* params, RestirSurface surface) {
    return findsLightOnlyBelow(surface, params.lightOnlyMisAlpha);
}

// The rule above at a threshold: GGX α below `alpha`, and the specular lobe carrying the surface's light.
bool findsLightOnlyBelow(RestirSurface surface, float alpha) {
    if (!(surface.bsdf.alpha < alpha)) {
        return false;
    }
    const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
    const float specular = luminance(albedos.specular);
    return specular > VCPT_CACHE_TERMINATION_SPECULAR * (luminance(albedos.diffuse) + specular);
}

// The light a BSDF ray from `previous` along `direction` finds on light-only emitters before its hit at `maxDistance`
// (decision 0126), MIS-weighted against light sampling from that vertex: the other half of pathLightSample's weight
// there. No ray query under the scene's mask sees these emitters (decision 0100), so this traces the segment against
// them alone, and only from a vertex that finds them (PathVertexMis::findsLightOnly). It counts light only where the
// vertex's light sample could have found it too (above its horizon, where the BSDF strategy covers the direction), so
// the two strategies split the light that weight-1 light sampling brings, and the integral stays the reference's:
// nothing after a delta sample, nothing a light sample can't reach. Emission at mip 0 with the group multiplier
// (invariants 5 and 8), through the light sample's own lookup (emitterRadiance).
// Source: Veach and Guibas, "Optimally Combining Sampling Techniques for Monte Carlo Rendering", SIGGRAPH 1995 (the
// power heuristic over a light sample and a BSDF sample); pbrt-v4's PathIntegrator::Li (a BSDF ray's emission hit).
float3 pathLightOnlyEmission(RestirParams* params, SceneTables scene, LightSelection selection, PathVertexMis previous,
                             float3 direction, float maxDistance) {
    if (!previous.findsLightOnly || !previous.covered || params.emitterCount == 0 ||
        dot(direction, previous.horizonNormal) <= 0.0) {
        return float3(0.0);
    }
    float3 light = float3(0.0);
    float tMin = 0.0;
    // Emitters one behind another along the segment are rare (a fixture's quad is alone below its lens); a few steps
    // bound the loop.
    for (uint step = 0; step < 4; ++step) {
        const PathHit hit = traceLightOnly(scene, previous.rayOrigin, direction, tMin, maxDistance);
        if (!hit.hit) {
            break;
        }
        const GpuGeometry geometry = scene.geometries[hit.geometry];
        const uint emitter = emitterOfHit(scene.instances[hit.instance], geometry, hit.primitive, hit.barycentrics);
        if (emitter != VCPT_NO_EMITTER) {
            const EmitterTriangle triangle = restirEmitter(params, emitter);
            const float2 b = emitterBarycentricsOfHit(geometry, hit.barycentrics);
            const float3 weights = float3(1.0 - b.x - b.y, b.x, b.y);
            const float3 point = weights.x * triangle.p0 + weights.y * triangle.p1 + weights.z * triangle.p2;
            const float3 radiance = emitterRadiance(triangle, weights, previous.position, point);
            if (any(radiance > 0.0)) {
                const float selectionPmf =
                    chosenEmitterPmf(selection, previous.position, previous.horizonNormal, emitter);
                const float lightPdf =
                    emitterPdf(triangle, selectionPmf, previous.position, point, kPathTriangleSampling);
                light += radiance * powerHeuristic(previous.bsdfPdf, lightPdf);
            }
        }
        tMin = hit.distance * (1.0 + 1e-5) + 1e-6;
        if (!(tMin < maxDistance)) {
            break; // a ray query's TMin must not exceed its TMax (VUID-RuntimeSpirv-OpRayQueryInitializeKHR-06350)
        }
    }
    return light;
}

// One light sample at a path vertex (the light BVH's: chooseEmitter), from uniforms u
// (selection, then the point), MIS-weighted against the BSDF strategy's density for its point (both in area measure,
// invariant 2), through ReSTIR's evaluation: the same horizon, terminator offset and shadow ray rules as its
// candidates. The light it brings, f cos L_e / p. `alone`: no BSDF ray leaves the vertex to share the light by MIS, so
// the sample counts whole.
float3 pathLightSample(RestirParams* params, SceneTables scene, LightSelection selection, RestirSurface surface,
                       float3 u, uint shadowSeed, bool alone = false) {
    if (params.emitterCount == 0) {
        return float3(0.0);
    }
    const EmitterChoice choice = chooseEmitter(selection, surface.position, surface.horizonNormal, u.x);
    if (!(choice.pmf > 0.0)) {
        return float3(0.0);
    }
    const EmitterTriangle triangle = restirEmitter(params, choice.emitter);
    const LightSample sample = sampleEmitterPoint(triangle, choice.pmf, surface.position, u.yz, kPathTriangleSampling);
    if (!sample.valid) {
        return float3(0.0);
    }
    const LightContribution contribution = evaluateLightSample(surface, triangle, sample.weights.yz, true);
    if (!contribution.valid) {
        return float3(0.0);
    }
    const float lightPdf =
        lightAreaPdf(surface, triangle, choice.pmf, contribution.point, kPathTriangleSampling, sample.solidAngle);
    if (!(lightPdf > 0.0 && isfinite(lightPdf))) {
        return float3(0.0);
    }
    const SegmentTransmittance shadow =
        lightTransmittance(scene, surface, contribution.point, contribution.lightNormal, shadowSeed);
    const bool visible = any(shadow.value > 0.0);
    if (!visible) {
        return float3(0.0);
    }
    // Past panes, the path's BSDF ray reaches the light only through their transmit choices (decision 0187).
    const float weight =
        alone ? 1.0
              : powerHeuristic(lightPdf,
                               bsdfAreaPdf(surface, contribution, pathFindsLightOnly(params, surface)) * shadow.chance);
    return (contribution.diffuse + contribution.specular) * shadow.value * (weight / lightPdf);
}

// The light at a vertex no ray leaves (its whole light, MIS weight 1), from `candidates` light samples resampled by
// their unshadowed light (the target ReSTIR DI's candidates use, in area measure) and one shadow ray for the one chosen.
// Where one emitter of many lights the vertex (a light fixture's lens beside its quad: decision 0221), a single sample
// mostly picked another and brought nothing, an all-or-nothing grain the frames took seconds to average.
// `diffuseOnly`: the diffuse lobe's light alone, where a BSDF ray brings the specular lobe's (gatheredLight).
// Source: Talbot, Cline and Egbert 2005, "Importance Resampling for Global Illumination" (resampled importance
// sampling: x chosen among M source samples with weight p̂(x) / p(x); estimate f(x) / p̂(x) times the weights' mean).
float3 pathLightResampled(RestirParams* params, SceneTables scene, LightSelection selection, RestirSurface surface,
                          uint seed, uint frameIndex, uint candidates, uint shadowSeed,
                          bool diffuseOnly = false) {
    if (params.emitterCount == 0 || candidates == 0) {
        return float3(0.0);
    }
    float weightSum = 0.0;
    float chosenTarget = 0.0;
    LightContribution chosen;
    chosen.valid = false;
    EmitterTriangle chosenTriangle;
    for (uint k = 0; k < candidates; ++k) {
        const float3 u = restirSample(seed, 0x7E1Du + k, frameIndex).xyz;
        const EmitterChoice choice = chooseEmitter(selection, surface.position, surface.horizonNormal, u.x);
        if (!(choice.pmf > 0.0)) {
            continue;
        }
        const EmitterTriangle triangle = restirEmitter(params, choice.emitter);
        const LightSample sample = sampleEmitterPoint(triangle, choice.pmf, surface.position, u.yz, kPathTriangleSampling);
        if (!sample.valid) {
            continue;
        }
        const LightContribution contribution = evaluateLightSample(surface, triangle, sample.weights.yz, true);
        if (!contribution.valid) {
            continue;
        }
        const float sourcePdf =
            lightAreaPdf(surface, triangle, choice.pmf, contribution.point, kPathTriangleSampling, sample.solidAngle);
        if (!(sourcePdf > 0.0 && isfinite(sourcePdf))) {
            continue;
        }
        const float target = diffuseOnly ? luminance(contribution.diffuse) : contribution.targetPdf;
        const float weight = target / sourcePdf;
        weightSum += weight;
        // The reservoir's pick: replace the chosen sample with probability weight / weightSum.
        const float pick = restirSample(seed ^ 0x2F6A9C13u, 0x7E1Du + k, frameIndex).w;
        if (pick * weightSum < weight) {
            chosen = contribution;
            chosenTriangle = triangle;
            chosenTarget = target;
        }
    }
    if (!chosen.valid || !(chosenTarget > 0.0) || !(weightSum > 0.0)) {
        return float3(0.0);
    }
    const SegmentTransmittance shadow =
        lightTransmittance(scene, surface, chosen.point, chosen.lightNormal, shadowSeed);
    if (!any(shadow.value > 0.0)) {
        return float3(0.0);
    }
    const float3 light = diffuseOnly ? chosen.diffuse : chosen.diffuse + chosen.specular;
    return light * shadow.value * (weightSum / (float(candidates) * chosenTarget));
}

// One glass path vertex's work (M10 step 2, stage 3 part 1): its light sample and its next direction, by the
// reference's rules (decision 0170), shared by the indirect path and the cache's training paths.
struct GlassStep {
    float3 light;      // the light sample's f |cos| L w / p, the path's throughput 1 at the vertex
    bool valid;        // the BSDF gave a next direction
    float3 direction;
    float3 rayOrigin;  // offset to the side `direction` leaves by
    float3 weight;     // f |cos| / p of `direction`, a crossing's tint included
    float pdf;         // its solid-angle density; 0 for a delta sample
    bool delta;
    float etaScale;    // a crossing's (η_i / η_o)², which Russian roulette undoes (pbrt-v4's etaScale); 1 otherwise
    PathVertexMis vertex; // the MIS record of the vertex once it chose `direction`
};

// RestirParams::dispersionFlags' bits, shared/CacheConstants.h's VCPT_DISPERSION_* (a macro doesn't reach the
// modules that import this one).
static const uint kDispersionSlabs = VCPT_DISPERSION_SLABS;
static const uint kDispersionTraining = VCPT_DISPERSION_TRAINING;
static const uint kDispersionPaths = VCPT_DISPERSION_PATHS;
static const uint kDispersionGlossy = VCPT_DISPERSION_GLOSSY;
static const uint kDispersionBroad = VCPT_DISPERSION_BROAD;

// The noise group a path's or a manifold sample's wavelength draws from (decision 0202), past the indirect path's.
static const uint kWavelengthNoiseGroup = 330;

// A path that leaves dispersive glass within this cosine of the direction it entered by (parallel faces: a slab, a
// window) went through a wavelength-independent turn, so its wavelength changed nothing but a sideways shift, and with
// RestirParams::dispersionFlags' VCPT_DISPERSION_SLABS it drops the wavelength and its weight, which there were only color noise
// (decision 0202).
static const float kSlabExitCosine = 1.0 - 1e-5;

// Dispersion along a real-time path (decision 0201), as the reference's (decision 0199): at dispersive glass a path
// that has no wavelength yet (0) draws one with `u` (blue noise where the caller has it) by the summed response
// (core.Spectral's sampleResponseWavelength, decision 0202) and returns its weight, the RGB response over its density,
// which the caller multiplies its throughput by (1 otherwise); the glass then refracts at the path's wavelength.
float3 disperseAtGlass(RestirParams* params, inout RestirSurface surface, inout float wavelength, float u) {
    const GpuMaterial material = params.materials[surface.glassMaterial];
    if (!(glassDispersion(material) > 0.0)) {
        return float3(1.0);
    }
    float3 weight = float3(1.0);
    if (wavelength == 0.0) {
        float pdf;
        wavelength = sampleResponseWavelength(u, pdf);
        weight = wavelengthWeight(wavelength, pdf);
    }
    surface.glassIor = glassIor(material, wavelength);
    return weight;
}

// The weight core.Spectral's sampleResponseWavelength gave `wavelength`: its response over its density, the density
// read back from the sampling table's cell (decision 0214: a path recomputes it instead of carrying it).
float3 responseWavelengthWeight(float wavelength) {
    const uint cell = min(uint(max(wavelength - kWavelengthMin, 0.0) * 0.5), kSpectrumCells - 1u);
    return wavelengthWeight(wavelength, (kSpectrumCdf[cell + 1u] - kSpectrumCdf[cell]) * 0.5);
}

// A glass surface's BSDF.
RoughGlass surfaceGlass(RestirParams* params, RestirSurface surface) {
    RoughGlass glass = RoughGlass::create(params.tables, surface.glassRoughness, surface.glassIor);
    glass.tint = glassCrossingTint(params.materials[surface.glassMaterial]);
    return glass;
}

// Beer-Lambert's transmittance of the segment a path arrived at glass by (M10 step 7): it ran through the glass's body
// when it meets the glass from inside (closed meshes, nothing nested: decision 0170), `previous` its start; 1 from
// outside.
float3 glassArrival(RestirParams* params, RestirSurface surface, float3 previous) {
    if (surface.glassOutside) {
        return float3(1.0);
    }
    return glassAbsorption(params.materials[surface.glassMaterial], length(surface.position - previous));
}

// Whether a direction from a glass surface goes into its body (closed meshes, nothing nested: decision 0170).
bool leavesInside(RestirSurface surface, float3 direction) {
    const float3 outward = surface.glassOutside ? surface.geometricNormal : -surface.geometricNormal;
    return dot(direction, outward) < 0.0;
}

// The next direction at glass by RoughGlass::sample, on either side, its origin offset to the side it leaves, with a
// crossing's factor for Russian roulette and the vertex's MIS record; `light` 0. glassPathStep's second half, and at
// the camera's hit on glass (M10 step 2, stage 3 part 2) the shared BSDF ray (passes.RestirCandidates) and the indirect
// path's first direction (passes.Indirect), so both passes draw the same one.
GlassStep glassDirection(RestirParams* params, RestirSurface surface, float3 bsdfU) {
    GlassStep step;
    step.light = float3(0.0);
    step.valid = false;
    step.direction = float3(0.0, 0.0, 1.0);
    step.rayOrigin = surface.position;
    step.weight = 0.0;
    step.pdf = 0.0;
    step.delta = false;
    step.etaScale = 1.0;
    step.vertex = noPathVertex();
    RoughGlass glass = surfaceGlass(params, surface);
    const float3 outward = surface.glassOutside ? surface.geometricNormal : -surface.geometricNormal;
    const DielectricSample next = glass.sample(surface.woLocal, bsdfU);
    if (!next.valid) {
        return step;
    }
    step.valid = true;
    step.direction = surface.frame.toWorld(next.wi);
    step.weight = next.weight * glass.filter(next.wi, surface.woLocal);
    step.pdf = next.pdf;
    step.delta = next.delta;
    const bool leavesOutside = dot(step.direction, outward) > 0.0;
    if (leavesOutside != surface.glassOutside) {
        const float etaIn = leavesOutside ? 1.0 : glass.lobe.eta;
        const float etaOut = surface.glassOutside ? 1.0 : glass.lobe.eta;
        step.etaScale = (etaIn * etaIn) / (etaOut * etaOut);
    }
    step.rayOrigin = offsetRayOrigin(surface.position, leavesOutside ? outward : -outward);
    step.vertex.position = surface.position;
    step.vertex.horizonNormal = surface.geometricNormal;
    step.vertex.bsdfPdf = next.pdf;
    step.vertex.covered = true;
    step.vertex.delta = next.delta;
    step.vertex.rayOrigin = step.rayOrigin;
    step.vertex.twoSided = true;
    return step;
}

// One light sample from either side, MIS-weighted against the glass's density, its shadow ray leaving from the side it
// goes (a light seen through the glass's own body meets the far face: a caustic, found by BSDF sampling alone); then
// the next direction (glassDirection). The emitter is chosen by chooseEmitter from the side facing the ray, which
// pathEmissionWeight asks with too (the record's horizon normal), so both strategies' densities agree. A light-only
// emitter takes weight 1: no ray finds it. Both the light and the weight carry the absorption of the segment the path
// arrived by from `previous` (glassArrival), so the caller's throughput is the one before it.
// Source: the reference's glass vertex (passes.Reference, decision 0170); Veach and Guibas 1995 (the power heuristic).
GlassStep glassPathStep(RestirParams* params, SceneTables scene, LightSelection selection, RestirSurface surface,
                        float3 previous, float3 lightU, uint shadowSeed, float3 bsdfU) {
    float3 light = float3(0.0);
    RoughGlass glass = surfaceGlass(params, surface);
    const float3 outward = surface.glassOutside ? surface.geometricNormal : -surface.geometricNormal;
    // Smooth glass is a delta lobe: its eval is 0 for every light direction, so a light sample there adds nothing.
    // Skipping its light pick and point changes no value (each draw keeps its own dimension) and took the Backrooms'
    // glass room's `indirect continue` from 57.9 to 41.0 ms at 1440p (decision 0183).
    if (params.emitterCount > 0 && !glass.lobe.smooth) {
        const EmitterChoice choice = chooseEmitter(selection, surface.position, surface.geometricNormal, lightU.x);
        if (choice.pmf > 0.0) {
            const EmitterTriangle triangle = restirEmitter(params, choice.emitter);
            const LightSample sample =
                sampleEmitter(triangle, choice.pmf, surface.position, lightU.yz, kPathTriangleSampling);
            if (sample.valid) {
                const float3 wiLocal = surface.frame.toLocal(sample.direction);
                const float f = glass.eval(wiLocal, surface.woLocal);
                if (f > 0.0) {
                    const float bsdfPdf = triangle.lightOnly ? 0.0 : glass.pdf(wiLocal, surface.woLocal);
                    const float3 lightNormal =
                        dot(triangle.normal, surface.position - sample.point) > 0.0 ? triangle.normal : -triangle.normal;
                    const float3 start =
                        offsetRayOrigin(surface.position, dot(sample.direction, outward) > 0.0 ? outward : -outward);
                    const SegmentTransmittance shadow =
                        segmentLight(scene, start, offsetRayOrigin(sample.point, lightNormal), kMipZero, shadowSeed);
                    light = glass.filter(wiLocal, surface.woLocal) * f * abs(wiLocal.z) * sample.radiance * shadow.value *
                            (powerHeuristic(sample.pdf, bsdfPdf * shadow.chance) / sample.pdf);
                }
            }
        }
    }
    GlassStep step = glassDirection(params, surface, bsdfU);
    const float3 arrival = glassArrival(params, surface, previous);
    step.light = light * arrival;
    step.weight *= arrival;
    return step;
}

// The cache cells view's color for a surface (RealtimeView::CacheCells): its radiance cache key's fingerprint as a
// color, shaded by the cosine to the camera so the geometry stays readable; black where nothing reflects. Cells step
// in size where the distance crosses a power of two, and a surface's two sides and its normal octants differ.
float3 cacheCellColor(RestirSurface surface, float3 cameraPosition, float cellsPerDistance) {
    if (!surface.reflects) {
        return float3(0.0);
    }
    const CacheKey key = cacheKey(surface.position, length(surface.position - cameraPosition), surface.geometricNormal,
                                  cellsPerDistance);
    const uint hash = cacheHashes(key).fingerprint;
    const float3 color = float3(float(hash & 0xFFu), float((hash >> 8) & 0xFFu), float((hash >> 16) & 0xFFu)) / 255.0;
    return (0.2 + 0.8 * color) * (0.35 + 0.65 * abs(surface.woLocal.z));
}

// The radiance cache's key hashes for a surface's cell, as training and queries make them.
CacheHashes surfaceCacheHashes(RestirParams* params, RestirSurface surface) {
    const float distance = length(surface.position - cameraPositionOf(params.viewToWorld));
    return cacheHashes(cacheKey(surface.position, distance, surface.geometricNormal, params.cacheCellsPerDistance));
}

// A surface's cache cell width: its level's, from its distance to the camera.
float surfaceCacheCellSize(RestirParams* params, RestirSurface surface) {
    return cacheCellSize(cacheLevel(length(surface.position - cameraPositionOf(params.viewToWorld))),
                         params.cacheCellsPerDistance);
}

// Which kinds of light change (VCPT_LIGHT_CHANGE_*) reach `position` (decision 0040): the flags of every change at
// most `maxAge` frames old whose influence holds it. A change's influence is its emitters' box grown by the distance
// at which their power, as a point source, gives an irradiance a white Lambertian surface would show below
// kLightChangeThreshold of display white at this exposure (plan: Light groups, "Temporal events": the influence
// bounds), and anywhere for a skinned instance's emitters. An occluder record's (decision 0097: geometry that moved)
// is its swept box's half diagonal times occluderInfluence. Temporal reuse caps its history there (this frame's
// changes), and the cache's training marks entries whose last sample predates a change (M7 step 7).
static const float kLightChangeThreshold = 1.0 / 1024.0;

uint lightChangesAt(RestirParams* params, float3 position, uint maxAge) {
    // Irradiance E shows as E / pi on a white Lambertian surface, times the exposure: E < pi * threshold / exposure
    // beyond r = sqrt(power / (4 pi E)).
    const float scale = params.exposure / (4.0 * kPi * kPi * kLightChangeThreshold);
    uint changes = 0u;
    for (uint i = 0; i < params.lightChangeCount; ++i) {
        const GpuLightChange change = params.lightChanges[i];
        if (change.age > maxAge) {
            break; // the list runs youngest first, so the rest are older still
        }
        if ((change.flags & ~changes) == 0u) {
            continue; // nothing new to find
        }
        const float radius = change.flags == VCPT_LIGHT_CHANGE_OCCLUDER
                                 ? change.halfDiagonal * params.occluderInfluence
                                 : change.halfDiagonal + sqrt(max(change.power, 0.0) * scale);
        const float3 offset = position - change.center;
        if (change.halfDiagonal < 0.0 || dot(offset, offset) < radius * radius) {
            changes |= change.flags;
        }
    }
    return changes;
}

// Whether an occluder record (decision 0097) of the last occluderFrames frames holds `position`: geometry that moved
// near it, whose change to the light the denoiser, the radiance cache and ReSTIR GI's history still lag.
bool occluderAt(RestirParams* params, float3 position) {
    for (uint i = 0; i < params.lightChangeCount; ++i) {
        const GpuLightChange change = params.lightChanges[i];
        if (change.age >= params.occluderFrames) {
            break; // youngest first
        }
        const float radius = change.halfDiagonal * params.occluderInfluence;
        const float3 offset = position - change.center;
        if (change.flags == VCPT_LIGHT_CHANGE_OCCLUDER && dot(offset, offset) < radius * radius) {
            return true;
        }
    }
    return false;
}

// Whether a path may end in the radiance cache at `surface` by its material (decision 0054): GGX α at least
// cacheTerminationAlpha (a stretched lobe's narrower one, decision 0236), or a specular albedo at most VCPT_CACHE_TERMINATION_SPECULAR of its whole albedo (a
// dielectric's coat over its diffuse base).
bool cacheRoughEnough(RestirParams* params, RestirSurface surface) {
    if (surface.bsdf.narrowAlpha() >= params.cacheTerminationAlpha) {
        return true;
    }
    const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
    const float specular = luminance(albedos.specular);
    return specular <= VCPT_CACHE_TERMINATION_SPECULAR * (luminance(albedos.diffuse) + specular);
}

// Whether the paths and the manifold sample at this camera surface take wavelengths at dispersive glass (decision 0201),
// or refract at n_d. Only a diffuse-dominant surface takes them (its specular albedo at most
// VCPT_CACHE_TERMINATION_SPECULAR of the total, cacheRoughEnough's second test, whatever its roughness): there the
// denoiser averages the wavelengths into the caustics' colored fringes. A metal or a glossy view shows its paths' light
// nearly as sharply as it arrives and is filtered little, so one wavelength's saturated color stayed a single colored
// pixel that changed every frame (the Backrooms' metal letters); there the paths refract at n_d unless
// RestirParams::dispersionFlags has VCPT_DISPERSION_GLOSSY (decision 0212). The paths and the manifold sample ask at the
// same surface, so their MIS weights walk at the same wavelength.
bool surfaceDisperses(RestirParams* params, RestirSurface surface) {
    if ((params.dispersionFlags & kDispersionPaths) == 0) {
        return false;
    }
    if ((params.dispersionFlags & kDispersionGlossy) != 0) {
        return true;
    }
    const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
    const float specular = luminance(albedos.specular);
    return specular <= VCPT_CACHE_TERMINATION_SPECULAR * (luminance(albedos.diffuse) + specular);
}

// Whether deciding a path's end at a vertex of GGX α `alpha` reads more of its material than α (decision 0121):
// cacheRoughEnough's albedo test. Nothing more with the cache or its termination off, where no path ends in the cache.
bool cacheEndReadsMaterial(RestirParams* params, float alpha) {
    return params.cacheOn != 0 && params.cacheTermination != 0 && alpha < params.cacheTerminationAlpha;
}

// The coarser cell over a surface point. A plane runs on past what divides its light (a room's wall on up behind the drop
// ceiling), so points that can't see the cell's center along the plane keep to a cell of their own: the side of an
// occluder a point is on, from one ray. The ray runs a fine cell's width off the plane, clear of small relief such as
// the ceiling's grid.
CacheKey surfaceCoarseKey(RestirParams* params, RestirSurface surface) {
    const float distance = length(surface.position - cameraPositionOf(params.viewToWorld));
    const float3 lift = surface.geometricNormal * surfaceCacheCellSize(params, surface);
    const float3 center =
        cacheCoarseCenter(surface.position, distance, surface.geometricNormal, params.cacheCellsPerDistance);
    return cacheCoarseKey(surface.position, distance, surface.geometricNormal, params.cacheCellsPerDistance,
                          segmentVisible(sceneTables(params), surface.position + lift, center + lift, kMipZero, 0x53494445u));
}

// An entry's light and samples, if a path may read it (samples 0 if not).
float4 readableCacheEntry(RestirParams* params, RestirSurface surface, uint entry) {
    return readableCacheEntryAt(params, surface.position, entry);
}

float4 readableCacheEntryAt(RestirParams* params, float3 position, uint entry) {
    if (entry == kNoCacheEntry) {
        return float4(0.0);
    }
    const float4 resolved = params.cache.resolved[entry];
    if (!(resolved.w >= VCPT_CACHE_MIN_SAMPLES)) {
        return float4(0.0);
    }
    // After this frame's resolve, the frames since the entry's last sample: 0 if it took samples this frame (and was
    // cut then if they were its first since a change). Otherwise its last sample came `stale` frames ago, before
    // every change of age below that.
    const uint stale = params.cache.moments[entry].y & 0xFFu; // bits 0 to 7 (shared/CacheConstants.h)
    if (stale > 0u && params.cacheLightChangeCut != 0 &&
        (lightChangesAt(params, position, stale - 1u) & VCPT_LIGHT_CHANGE_GROUP) != 0u) {
        return float4(0.0);
    }
    return resolved;
}

// The reflected light a path ending at `surface` reads: the cell's, or with `spread` the footprint of a path that
// makes the image (decision 0105), blended with the coarser cell's while the cell holds few samples. Training paths
// pass kNoCoarseCell: a cold cell has to send them on, so what they bring back is the whole path's light. Stopped at a
// cold coarse cell they filled the cache with truncated light, and with a bounce gained per history that read 5 to
// 12% dark hundreds of frames on. False if the path should go on instead.
static const float kNoCoarseCell = -1.0;

// Where a cache read looks (RestirParams::cacheJitter): the surface's point moved in its tangent plane by a tent
// distribution one cell wide either way, drawn per point and frame, so over frames a read reconstructs the cache with
// a tent filter across cells instead of a cell's constant. Without it, where a glossy reflection maps a few pixels onto
// one cell, the cell showed as a square, and as cells trained their squares flashed (the Backrooms'
// metal cube's reflections; gone with the cache's termination off, untouched by the light guide or the light grid).
// The plane is the shading frame's (VCPT_CACHE_JITTER_SHADING_PLANE, the default), which tilts with a normal map, or
// the geometric normal's (VCPT_CACHE_JITTER_GEOMETRIC_PLANE; decision 0121), the cells' own (cacheKey), which needs no
// normal map: an end-only vertex then skips that read too, for an image 0.5% darker in the Backrooms.
// Source: Pharr, Wronski, Salvi and Fajardo, "Filtering After Shading with Stochastic Texture Filtering", I3D 2024 (a
// filter's weights as a lookup position's distribution); the tent as the sum of two uniforms.
float3 cacheReadPosition(RestirParams* params, RestirSurface surface, float cellsWide = 1.0) {
    if (params.cacheJitter == 0) {
        return surface.position;
    }
    const uint seed = pcgHash(asuint(surface.position.x) ^
                              pcgHash(asuint(surface.position.y) ^
                                      pcgHash(asuint(surface.position.z) ^ pcgHash(params.frameIndex))));
    const float2 tent = float2(hashToUnitFloat(pcgHash(seed)) + hashToUnitFloat(pcgHash(seed + 1u)),
                               hashToUnitFloat(pcgHash(seed + 2u)) + hashToUnitFloat(pcgHash(seed + 3u))) -
                        1.0;
    const float cell = surfaceCacheCellSize(params, surface) * cellsWide;
    if (params.cacheJitter == VCPT_CACHE_JITTER_GEOMETRIC_PLANE) {
        const float3 tangent = perpendicularUnit(surface.geometricNormal);
        return surface.position + (tangent * tent.x + cross(surface.geometricNormal, tangent) * tent.y) * cell;
    }
    return surface.position + (surface.frame.tangent * tent.x + surface.frame.bitangent * tent.y) * cell;
}

// The light the radiance cache holds for a path vertex's cell, as the indirect path reads it at a termination vertex
// (decision 0054): all the light the vertex reflects back along the path but its own emission (invariant 1).
// False where the path can't end here: the cache or its termination is off, the vertex is a near-mirror (whose reflection a cell can't hold), its entry is missing or holds fewer than
// VCPT_CACHE_MIN_SAMPLES samples, or its last sample predates a light group change that reaches it (decision 0055:
// training cuts such an entry only when a path next reaches it, which in a large scene takes frames; until then, the
// path continues).
bool pathCacheLight(RestirParams* params, RestirSurface surface, float spread, out float3 light) {
    light = float3(0.0);
    if (params.cacheOn == 0 || params.cacheTermination == 0 || surface.bsdf.alpha < kNearMirrorAlpha) {
        return false;
    }
    RestirSurface read = surface;
    read.position = cacheReadPosition(params, surface);
    float4 fine = readableCacheEntry(
        params, surface,
        findCacheEntry(params.cache.fingerprints, params.cache.capacityMask, surfaceCacheHashes(params, read)));
    if (fine.w == 0.0 && params.cacheJitter != 0) {
        // The jittered cell can't be read yet (off the surface's edge, or cold): the point's own cell, as without it.
        fine = readableCacheEntry(
            params, surface,
            findCacheEntry(params.cache.fingerprints, params.cache.capacityMask, surfaceCacheHashes(params, surface)));
    }
    // The coarser cell is for a moving camera, and fades as it holds still: a settled view's cells hold few samples too,
    // but a small room's coarse cell spans its real gradients (a thin room read 5% dark and a bumpy wall lost two thirds
    // of its detail), and a still image already has its own cells' light.
    const float coarseFade =
        spread == kNoCoarseCell ? 0.0
                                : float(max(params.cacheCoarse & 0xFFu, 1u) - 1u) / float(VCPT_CACHE_COARSE_SETTLE_FRAMES);
    // A path may read a cell only once its footprint covers it (decision 0054), the coarse cell as much as the fine one:
    // a narrower footprint shows the cell itself, as blocks in a glossy reflection.
    const float coarseWidth = surfaceCacheCellSize(params, surface) * float(1u << VCPT_CACHE_COARSE_LEVELS);
    // The coarse cell jittered as the fine one, by its own width: its cells are the squares a moving camera saw flash
    // in glossy reflections (2026-11-09: gone with --no-cache-coarse; the fine cell's jitter alone left them).
    RestirSurface coarseRead = surface;
    coarseRead.position = cacheReadPosition(params, surface, float(1u << VCPT_CACHE_COARSE_LEVELS));
    const uint coarseEntry =
        coarseFade == 0.0 || spread < coarseWidth
            ? kNoCacheEntry
            : findCacheEntry(params.cache.fingerprints, params.cache.capacityMask,
                             cacheHashes(surfaceCoarseKey(params, coarseRead)));
    const float4 coarse = readableCacheEntry(params, surface, coarseEntry);
    if (fine.w == 0.0 && coarse.w == 0.0) {
        return false;
    }
    // Too narrow for the coarser cell, and this one too sparse to stand alone: a vertex on, the footprint will be wide
    // enough. This is what clears the spots at the base of a wall, where paths arrive over a few centimeters.
    if (coarseFade > 0.0 && spread < coarseWidth && fine.w < VCPT_CACHE_COARSE_MIN_SAMPLES) {
        return false;
    }
    float share = 1.0;
    if (coarse.w > 0.0) {
        // The samples a cell needs before its mean stands out from the coarse cell's: the region's squared coefficient
        // of variation over the contrast allowed. Never the cell's own variance: in these rooms a rare bright sample
        // carries the light, so a cell's noise rises with its mean, and trusting noisy cells less darkened the image
        // by 20 to 30%. The coarse cell's says how hard the region is, whatever this cell happened to draw.
        const float coarseLuminance = luminance(coarse.xyz);
        const float spread = max(asfloat(params.cache.moments[coarseEntry].x) - coarseLuminance * coarseLuminance, 0.0);
        const float contrast = VCPT_CACHE_COARSE_CONTRAST * coarseLuminance;
        const float handover = spread / max(contrast * contrast, 1e-20);
        share = lerp(1.0, fine.w / max(fine.w + handover, 1e-20), coarseFade);
    }
    light = lerp(coarse.xyz, fine.xyz, share);
    return true;
}

// The caustic twin of the fine cell at `position` (decision 0176): its key with core.HashGrid's caustic flag; with
// `lightOnly`, the twin that holds light-only emitters' share (decision 0177).
CacheHashes causticCacheHashes(RestirParams* params, float3 position, float3 geometricNormal, bool lightOnly = false) {
    CacheKey key = cacheKey(position, length(position - cameraPositionOf(params.viewToWorld)), geometricNormal,
                            params.cacheCellsPerDistance);
    key.levelAndOctant |= kCacheCausticFlag | (lightOnly ? kCacheLightOnlyCausticFlag : 0u);
    return cacheHashes(key);
}

// A caustic twin's light (divided by the albedo) and samples, if it can be read (samples 0 if not).
float4 causticCell(RestirParams* params, float3 position, float3 geometricNormal, bool lightOnly) {
    return readableCacheEntryAt(params, position,
                                findCacheEntry(params.cache.fingerprints, params.cache.capacityMask,
                                               causticCacheHashes(params, position, geometricNormal, lightOnly)));
}

// Whether training writes light-only emitters' caustic light into twins of their own (decision 0177): where the
// camera's hit reads the caustic cells. Path ends never read them (decision 0175: through glass, light-only emitters
// reach the first rough vertex the camera sees alone), so the ordinary twin never holds that light.
bool lightOnlyCausticCells(RestirParams* params) {
    return params.causticMnee == kCausticsCache && params.causticLightOnly != 0;
}

// The radiance cache's caustic light at the camera's rough hit (RestirParams::causticMnee kCausticsCache; decision
// 0176): the light the surface reflects that arrived from emitters through two smooth glass faces of one object, as
// training's manifold samples and BSDF rays found it at the cell's points, times the surface's albedo (the cell holds
// it divided out: causticCellAlbedo).
// The cache owns that light where the point's own caustic cell is readable, and only there (causticCacheOwns: the
// indirect path's first bounce asks the same), so a cold cell leaves it to the paths for no frame dark. The read is
// jittered as a path's (cacheReadPosition), falling back to the point's own cell.
// Sources: Binder, Fricke and Keller, "Massively Parallel Path Space Filtering", MCQMC 2018 (a cell's mean read at the
// primary hit, jittered); Hanika, Droske and Fascione 2015 (the estimate training writes).
// What a caustic cell's samples are divided by, and its reads multiplied by: the surface's albedo.
// The camera sees a caustic cell's light directly, so a mean over points of different albedo would show as a haze over
// the texture.
float3 causticCellAlbedo(RestirSurface surface) {
    const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
    return max(albedos.diffuse + albedos.specular, float3(VCPT_CACHE_MIN_ALBEDO));
}

bool causticCacheOwns(RestirParams* params, RestirSurface surface) {
    if (params.cacheOn == 0 || !surface.reflects || surface.glass) {
        return false;
    }
    const uint entry = findCacheEntry(params.cache.fingerprints, params.cache.capacityMask,
                                      causticCacheHashes(params, surface.position, surface.geometricNormal));
    return readableCacheEntry(params, surface, entry).w > 0.0;
}

// One twin's light at the camera's hit, read as causticCacheLight says.
float3 causticCellRead(RestirParams* params, RestirSurface surface, bool lightOnly) {
    float4 cell = float4(0.0);
    if (params.cacheJitter != 0) {
        cell = causticCell(params, cacheReadPosition(params, surface), surface.geometricNormal, lightOnly);
    }
    if (cell.w == 0.0) {
        cell = causticCell(params, surface.position, surface.geometricNormal, lightOnly);
    }
    return cell.xyz;
}

float3 causticCacheLight(RestirParams* params, RestirSurface surface) {
    if (!causticCacheOwns(params, surface)) {
        return float3(0.0);
    }
    float3 light = causticCellRead(params, surface, false);
    // Light-only emitters' twin (decision 0177): no path finds that light, so it has no owner to share with.
    if (lightOnlyCausticCells(params)) {
        light += causticCellRead(params, surface, true);
    }
    return light * causticCellAlbedo(surface);
}

// The cache light view's color (RealtimeView::CacheLight): the light the cache holds for the surface's cell, as a
// query would read it, exposed and sRGB-encoded; dark blue where the cell has no entry yet, black where nothing reflects.
float3 cacheLightColor(RestirParams* params, RestirSurface surface) {
    if (!surface.reflects || params.cacheOn == 0) {
        return float3(0.0);
    }
    const uint entry = findCacheEntry(params.cache.fingerprints, params.cache.capacityMask,
                                      surfaceCacheHashes(params, surface));
    const float4 resolved = entry != kNoCacheEntry ? params.cache.resolved[entry] : float4(0.0);
    if (!(resolved.w > 0.0)) {
        return float3(0.0, 0.0, 0.12);
    }
    return linearToSrgb(saturate(resolved.xyz * params.exposure));
}

// The cache occupancy view's color (RealtimeView::CacheOccupancy): along the top, a bar of the live entries' share of
// the table (green, red past half; a white tick at half); below, each surface's cell by where its entry sits in its
// probe window, green at its home slot to red at the last, magenta where the window is full of other keys, dark gray
// where it has no entry and room for one.
float3 cacheOccupancyColor(RestirParams* params, RestirSurface surface, uint2 pixel) {
    if (params.cacheOn == 0) {
        return float3(0.0);
    }
    const uint barHeight = max(params.size.y / 90u, 4u);
    if (pixel.y < barHeight) {
        const float share = float(params.cache.stats[VCPT_CACHE_STAT_LIVE]) / float(params.cache.capacityMask + 1u);
        const float x = (float(pixel.x) + 0.5) / float(params.size.x);
        if (abs(x - 0.5) * float(params.size.x) < 1.0) {
            return float3(1.0);
        }
        return x < share ? (share > 0.5 ? float3(1.0, 0.1, 0.1) : float3(0.1, 0.9, 0.2)) : float3(0.08);
    }
    if (!surface.reflects) {
        return float3(0.0);
    }
    const CacheHashes hashes = surfaceCacheHashes(params, surface);
    uint occupied = 0;
    for (uint i = 0; i < kCacheProbeWindow; ++i) {
        const uint fingerprint = params.cache.fingerprints[(hashes.slot + i) & params.cache.capacityMask];
        if (fingerprint == hashes.fingerprint) {
            const float t = float(i) / float(kCacheProbeWindow - 1);
            return lerp(float3(0.1, 0.9, 0.2), float3(1.0, 0.15, 0.1), t);
        }
        occupied += fingerprint != 0u ? 1u : 0u;
    }
    return occupied == kCacheProbeWindow ? float3(1.0, 0.0, 1.0) : float3(0.15);
}

// Pass 8c's demodulated light at a pixel. At full resolution it's the pixel's own. At half resolution each 2 x 2 block
// traced one pixel this frame (indirectThreadPixel), and the pixel takes a joint bilateral fill from the traced pixels
// of the four blocks around it: bilinear weights by distance, kept only where the traced pixel's surface lies on this
// pixel's plane by the shared reprojection's tests (core.Reprojection's samePlane), so no light crosses an edge.
// Demodulated light carries no texture, so a neighbor's is this pixel's estimate too. With no neighbor on its plane the
// pixel takes its own block's. The denoiser's input (passes.DenoiseInput) and the lit view without the denoiser read
// the same fill (the design notes, step 1).
// Source: Kopf, Cohen, Lischinski and Uyttendaele, "Joint Bilateral Upsampling", SIGGRAPH 2007 (a full-resolution
// guide weighting a low-resolution signal's samples).
struct IndirectLight {
    float3 diffuse;
    float3 specular;
    float hitDistance;
    float3 diffuseDirection; // the diffuse light's irradiance vector, with normal detail (decision 0091)
};

IndirectLight indirectAt(RestirParams* params, uint2 block) {
    const float4 specular = gStorageImages[params.indirectSpecular][block];
    IndirectLight light;
    light.diffuse = gStorageImages[params.indirectDiffuse][block].rgb;
    light.specular = specular.rgb;
    light.hitDistance = specular.w;
    light.diffuseDirection = params.denoise.normalDetail != 0
                                 ? gStorageImages[params.denoise.indirectDirection][block].rgb
                                 : float3(0.0);
    return light;
}

IndirectLight filledIndirect(RestirParams* params, uint2 pixel) {
    const uint2 blocks = (params.size + 1u) / 2u;
    const uint2 own = pixel / 2u;
    const float3 eye = pixelView(params, pixel.y * params.size.x + pixel.x).eye; // through mirrors, the virtual eye
    const RestirSurface surface = loadReuseSurface(params, params.surfaces, pixel.y * params.size.x + pixel.x, eye);
    if (!surface.reflects) {
        return indirectAt(params, own);
    }
    const float viewDistance = length(surface.position - eye);
    // The traced pixel sits at the same offset in every block (decision 0047's rotation, or the top-left), so the four
    // traced pixels nearest this one belong to the blocks around (pixel - offset) / 2.
    uint2 traced;
    indirectThreadPixel(params, own, traced);
    const int2 offset = int2(traced) - 2 * int2(own);
    const float2 position = (float2(int2(pixel) - offset)) / 2.0;
    const int2 first = int2(floor(position));
    const float2 fraction = position - float2(first);
    IndirectLight sum;
    sum.diffuse = float3(0.0);
    sum.specular = float3(0.0);
    sum.hitDistance = 0.0;
    sum.diffuseDirection = float3(0.0);
    float weight = 0.0;
    for (int j = 0; j < 2; ++j) {
        for (int i = 0; i < 2; ++i) {
            const int2 block = first + int2(i, j);
            if (any(block < 0) || any(block >= int2(blocks))) {
                continue;
            }
            uint2 source;
            if (!indirectThreadPixel(params, uint2(block), source)) {
                continue;
            }
            const uint sourceIndex = source.y * params.size.x + source.x;
            const RestirSurface other =
                loadReuseSurface(params, params.surfaces, sourceIndex, pixelView(params, sourceIndex).eye);
            if (!other.reflects ||
                !samePlane(surface.position, surface.geometricNormal, viewDistance, other.position,
                           other.geometricNormal)) {
                continue;
            }
            const float w = (i == 0 ? 1.0 - fraction.x : fraction.x) * (j == 0 ? 1.0 - fraction.y : fraction.y);
            if (!(w > 0.0)) {
                continue;
            }
            const IndirectLight light = indirectAt(params, uint2(block));
            sum.diffuse += w * light.diffuse;
            sum.specular += w * light.specular;
            sum.hitDistance += w * light.hitDistance;
            sum.diffuseDirection += w * light.diffuseDirection;
            weight += w;
        }
    }
    if (!(weight > 0.0)) {
        return indirectAt(params, own);
    }
    sum.diffuse /= weight;
    sum.specular /= weight;
    sum.hitDistance /= weight;
    sum.diffuseDirection /= weight;
    return sum;
}

// The indirect light at a pixel for the lit view without the denoiser: filledIndirect's demodulated light remodulated by
// the pixel's own albedos, so texture detail keeps full resolution; none without the indirect path, or with the
// denoiser, whose pass writes the lit view (and reads what only it declares).
float3 indirectLight(RestirParams* params, uint2 pixel, BsdfAlbedos albedos) {
    if (params.indirectBounces == 0 || params.denoise.on != 0) {
        return float3(0.0);
    }
    const IndirectLight light =
        params.indirectResolution == kIndirectFull ? indirectAt(params, pixel) : filledIndirect(params, pixel);
    return light.diffuse * albedos.diffuse + light.specular * albedos.specular;
}

// A lobe's light divided by its albedo (zero where the albedo is): what M8's remodulation multiplies back.
float3 demodulate(float3 light, float3 albedo) {
    return select(albedo > 1e-6, light / max(albedo, 1e-6), float3(0.0));
}

SceneTables sceneTables(RestirParams* params) {
    SceneTables scene;
    scene.tlas = params.tlas;
    scene.geometries = params.geometries;
    scene.instances = params.instances;
    scene.materials = params.materials;
    scene.thinGlass = params.thinGlass;
    return scene;
}

// An emitter's triangle in the packed form passes.RestirEmitters writes once per frame, and back: the same values
// loadEmitter builds, so ReSTIR evaluates exactly the triangle the reference would.
GpuPackedEmitter packEmitter(EmitterTriangle triangle) {
    GpuPackedEmitter packed;
    packed.p0 = triangle.p0;
    packed.emissionTexture = triangle.emissionTexture;
    packed.p1 = triangle.p1;
    packed.area = triangle.area;
    packed.p2 = triangle.p2;
    packed.flags = (triangle.twoSided ? VCPT_PACKED_EMITTER_TWO_SIDED : 0u) |
                   (triangle.lightOnly ? VCPT_PACKED_EMITTER_LIGHT_ONLY : 0u) |
                   (any(triangle.groupMultiplier != 1.0) ? VCPT_PACKED_EMITTER_GROUP : 0u);
    packed.normal = triangle.normal;
    packed.emissionCosInner = triangle.emissionCosInner;
    packed.emission = triangle.emission;
    packed.emissionCosOuter = triangle.emissionCosOuter;
    packed.groupMultiplier = triangle.groupMultiplier;
    packed.pad0 = 0.0;
    packed.uv0 = triangle.uv0;
    packed.uv1 = triangle.uv1;
    packed.uv2 = triangle.uv2;
    packed.pad1 = float2(0.0);
    return packed;
}

// Reads a record through its pointer, field by field: every candidate's read diverges across a warp, so the fields most
// emitters don't use are worth skipping. The uvs matter only with an emission texture, and a multiplier of 1 changes
// nothing, so those stay unread and the values are the same (decision 0111).
EmitterTriangle unpackEmitter(GpuPackedEmitter* packed) {
    EmitterTriangle triangle;
    triangle.p0 = packed.p0;
    triangle.p1 = packed.p1;
    triangle.p2 = packed.p2;
    triangle.normal = packed.normal;
    triangle.area = packed.area;
    const uint flags = packed.flags;
    triangle.twoSided = (flags & VCPT_PACKED_EMITTER_TWO_SIDED) != 0;
    triangle.lightOnly = (flags & VCPT_PACKED_EMITTER_LIGHT_ONLY) != 0;
    triangle.emission = packed.emission;
    triangle.emissionTexture = packed.emissionTexture;
    triangle.emissionCosInner = packed.emissionCosInner;
    triangle.emissionCosOuter = packed.emissionCosOuter;
    triangle.groupMultiplier = float3(1.0);
    if ((flags & VCPT_PACKED_EMITTER_GROUP) != 0) {
        triangle.groupMultiplier = packed.groupMultiplier;
    }
    triangle.uv0 = float2(0.0);
    triangle.uv1 = float2(0.0);
    triangle.uv2 = float2(0.0);
    if (triangle.emissionTexture != 0) {
        triangle.uv0 = packed.uv0;
        triangle.uv1 = packed.uv1;
        triangle.uv2 = packed.uv2;
    }
    return triangle;
}

// This frame's emitter, from the packed table. A piece reads its whole triangle's record, at the triangle's first piece,
// and its cell code (passes.RestirEmitters): the pieces of one large light then share one record, where a record each
// made every light candidate's read diverge across a warp (2 m pieces on lit Sponza's skylight: the candidates pass
// 6.4 to 14.4 ms at 1440p, the same instructions, the L1's global load wavefronts about four times as many).
EmitterTriangle restirEmitter(RestirParams* params, uint emitter) {
    const uint code = params.emitterCodes[emitter];
    const uint n = (code >> VCPT_EMITTER_CODE_DIVISIONS_SHIFT) + 1;
    if (n == 1) {
        return unpackEmitter(params.packedEmitters + emitter);
    }
    const uint i = (code >> VCPT_EMITTER_CELL_I_SHIFT) & VCPT_EMITTER_CELL_MASK;
    const uint j = (code >> VCPT_EMITTER_CELL_J_SHIFT) & VCPT_EMITTER_CELL_MASK;
    const uint first = emitter - emitterPieceIndex(n, i, j, (code & VCPT_EMITTER_INVERTED) != 0);
    EmitterTriangle triangle = unpackEmitter(params.packedEmitters + first);
    emitterPieceOfTriangle(n, code, triangle);
    return triangle;
}

// --- The light guide (the design notes) ---

// The light grid cell a pixel's surface reads this frame, marked or not: its jittered lookup, as 7a draws it. The
// guide learns per cell, so every record and lookup goes through here.
uint guideCell(RestirParams* params, uint pixelIndex, float3 position) {
    if (params.grid.slotsPerCell == 0) {
        return kNoLightGridCell;
    }
    return lightGridCell(params.grid.camera, params.grid.cellSize, params.grid.dims, params.grid.cascades, position,
                         lightGridJitter(pixelIndex, params.frameIndex, params.seed, params.grid.jitter));
}

// Records a shadow ray from the pixel's surface toward a sample on `emitter` in the guide, if it runs.
void recordShadowRay(RestirParams* params, uint pixelIndex, float3 position, uint emitter, bool visible) {
    if (params.guide.on == 0) {
        return;
    }
    const uint cell = guideCell(params, pixelIndex, position);
    if (cell != kNoLightGridCell) {
        observeLightGuide(params.guide.fingerprints, params.guide.emitters, params.guide.counts, params.guide.history,
                          params.guide.unlistedCounts,
                          lightGuideKey(params.grid.camera, params.grid.cellSize, params.grid.dims, cell), emitter,
                          visible);
    }
}

// The guide view's color (RealtimeView::Guide): red, the share of VCPT_GUIDE_ENTRIES the pixel's cell lists; green, the
// best listed emitter's estimated visibility; dark blue for a cell without a key; black outside the grid or with the
// guide off. The history it reads is last frame's, folded at the start of this one.
float3 guideColor(RestirParams* params, uint pixelIndex, float3 position) {
    const uint cell = params.guide.on != 0 ? guideCell(params, pixelIndex, position) : kNoLightGridCell;
    if (cell == kNoLightGridCell) {
        return float3(0.0);
    }
    const uint slot =
        findCacheEntry(params.guide.fingerprints, VCPT_GUIDE_CAPACITY - 1,
                       lightGuideKey(params.grid.camera, params.grid.cellSize, params.grid.dims, cell));
    if (slot == kNoCacheEntry) {
        return float3(0.0, 0.0, 0.2);
    }
    uint listed = 0;
    float best = 0.0;
    for (uint k = 0; k < VCPT_GUIDE_ENTRIES; ++k) {
        const uint index = slot * VCPT_GUIDE_ENTRIES + k;
        if (params.guide.emitters[index] != 0) {
            ++listed;
            best = max(best, lightGuideVisibility(params.guide.history[index]));
        }
    }
    return float3(float(listed) / float(VCPT_GUIDE_ENTRIES), best, 0.0);
}

// ReSTIR's candidates come from the light BVH (decision 0025's selection; the light grid replaces it in step 5).
LightSelection lightSelection(RestirParams* params) {
    LightSelection selection;
    selection.mode = VCPT_LIGHT_SELECTION_BVH;
    selection.emitterCount = params.emitterCount;
    selection.aliasTable = nullptr;
    selection.nodes = params.lightNodes;
    selection.trails = params.lightTrails;
    return selection;
}

uint restirPixelSeed(RestirParams* params, uint2 pixel) {
    return pcgHash((pixel.y * params.size.x + pixel.x) ^ pcgHash(params.seed));
}

// The hashed Owen-scrambled Sobol point (Burley 2020, as M4's reference) for one group of a pixel's decisions in this
// frame: the frame is the Sobol index, so a still pixel's frames stratify. Group 0 rotates the light candidates
// (lightCandidateSample); group 1 is the BSDF candidate (lobe, direction u and v, its reservoir decision). Burley's
// sequence repeats after 2^16 points: the index wraps and the seed takes the wraps.
float4 restirSample(uint pixelSeed, uint group, uint frameIndex) {
    return sobol4d(frameIndex & 0xFFFFu, pcgHash(pixelSeed ^ pcgHash(group ^ pcgHash(frameIndex >> 16))));
}

// FAST spatiotemporal blue noise (M6 step 11; data/noise/README.md): data/noise/fast_noise.bin's sets of 128 x 128 x 32
// uniform 3-vectors. Group g reads the pixel's texel at an R2 offset (FAST's design notes: offsets "simulate having N
// independent noise textures"), frame f the slice f mod 32. Two things keep each value exactly uniform, so the
// estimators stay unbiased whatever the texture's histogram: a hashed jitter within its 1/256 quantization step, and
// a toroidal shift, the same for every pixel, drawn anew every 32 frames with the R2 offsets (FAST's "temporal
// discontinuity" past the texture's depth). A shared shift keeps the spatial pattern within each block.
// Source: Donnelly, Wolfe, Butepage and Valdes, "Filter-Adapted Spatio-Temporal Sampling for Real-Time Rendering",
// I3D 2024, and electronicarts/fastnoise's FastNoiseDesign.md (indexing); Roberts 2018 (R2).
static const uint kBlueNoiseSize = 128;
static const uint kBlueNoiseDepth = 32;

float3 blueNoise3(RestirParams* params, uint pixelSeed, uint2 pixel, uint group, uint frameIndex) {
    const uint block = frameIndex / kBlueNoiseDepth;
    const uint blockSeed = pcgHash(pcgHash(params.seed ^ 0x424E4F49u) ^ block);
    const float2 kR2 = float2(0.7548776662, 0.5698402910); // 1 / g, 1 / g^2 for the plastic number g
    const float2 offset = frac(float2(group) * kR2 + float2(blockSeed & 0xFFFFu, blockSeed >> 16) / 65536.0);
    const uint2 texel = (pixel + uint2(offset * float(kBlueNoiseSize))) % kBlueNoiseSize;
    const uint set = params.sampling == VCPT_SAMPLING_FAST_SEPARATE ? 1u : 0u;
    const uint slice = set * kBlueNoiseDepth + frameIndex % kBlueNoiseDepth;
    const uint word = params.blueNoise[(slice * kBlueNoiseSize + texel.y) * kBlueNoiseSize + texel.x];
    const float3 quantized = float3(word & 0xFFu, (word >> 8) & 0xFFu, (word >> 16) & 0xFFu);
    const uint jitterSeed = pcgHash(pixelSeed ^ pcgHash(frameIndex ^ pcgHash(group ^ 0x4A495454u)));
    const float3 jitter = float3(jitterSeed & 0x3FFu, (jitterSeed >> 10) & 0x3FFu, (jitterSeed >> 20) & 0x3FFu) / 1024.0;
    const uint shiftSeed = pcgHash(blockSeed ^ pcgHash(group ^ 0x53484654u));
    const float3 shift = float3(shiftSeed & 0x3FFu, (shiftSeed >> 10) & 0x3FFu, (shiftSeed >> 20) & 0x3FFu) / 1024.0;
    return min(frac((quantized + jitter) / 256.0 + shift), float3(asfloat(0x3F7FFFFFu)));
}

// The pixel's uniform 3-vector for a group of its decisions this frame: Sobol (restirSample) or FAST blue noise, as
// RestirParams::sampling says. Only the decisions whose patterns neighboring pixels share use it (7a's light candidate
// rotation and BSDF candidate, 7c's neighbor points, 8c's light samples and BSDF directions); the reservoirs' streaming
// decisions and Russian roulette stay hashed, since they must be independent.
float3 restirNoise3(RestirParams* params, uint pixelSeed, uint2 pixel, uint group, uint frameIndex) {
    if (params.sampling == VCPT_SAMPLING_SOBOL || params.blueNoise == nullptr) {
        return restirSample(pixelSeed, group, frameIndex).xyz;
    }
    return blueNoise3(params, pixelSeed, pixel, group, frameIndex);
}

// Light candidate k's uniforms (selection, point u and v): the pixel's one Sobol point for the frame, rotated by the
// kth point of Roberts' R3 sequence. Each candidate is still uniform (a rotation of a uniform point), so its
// distribution is the light strategy's, while the pixel's candidates spread over the unit cube instead of clumping:
// stratified, and one Sobol point per pixel instead of one per candidate. Their reservoir decisions take independent
// hashes, which Chao's streaming needs.
// Source: Cranley and Patterson, "Randomization of Number Theoretic Methods for Multiple Integration", SIAM J. Numer.
// Anal. 13(6), 1976 (the random rotation); Roberts, "The Unreasonable Effectiveness of Quasirandom Sequences", 2018
// (R3, the additive sequence from the plastic number's three-dimensional generalization, g = 1.2207440846).
float3 lightCandidateSample(float3 rotation, uint candidate) {
    const float3 kR3 = float3(0.8191725134, 0.6710436067, 0.5497004779); // 1 / g, 1 / g², 1 / g³
    return min(frac(rotation + float(candidate) * kR3), float3(asfloat(0x3F7FFFFFu))); // below 1
}

float candidateDecision(uint pixelSeed, uint frameIndex, uint candidate) {
    return hashToUnitFloat(pcgHash(pixelSeed ^ pcgHash(frameIndex ^ pcgHash(candidate ^ 0x44454349u))));
}

uint restirRaySeed(uint pixelSeed, uint frameIndex, uint segment) {
    return pcgHash(pixelSeed ^ pcgHash(frameIndex ^ pcgHash(segment ^ 0x52535452u)));
}

// The pixel's primary surface, as the BSDF sees it.
struct RestirSurface {
    bool reflects;          // a hit seen from a side that reflects: the front, or either side when double-sided
    bool hasLayers;         // its material has a layer: anisotropy, a clear coat
    float3 position;
    float3 geometricNormal; // facing the camera
    float3 rayOrigin; // offset off the surface point on the camera's side
    // The terminator offset (decision 0028): from the surface point to the smooth surface's point (core.Scene's
    // terminatorOffsetPoint), which a ray takes the share terminatorOffsetAmount gives its direction; zero when off.
    float3 smoothOffset;
    float terminatorCutoff; // 0 when off
    // The normal whose hemisphere light must arrive in: the geometric normal, or with the terminator offset the
    // interpolated vertex normal (camera side), whatever the normal map (plan: Shadow terminator, "Light hemisphere").
    float3 horizonNormal;
    ShadingFrame frame;
    float3 woLocal;
    StandardBsdf bsdf;
    BsdfOutgoing view; // the BSDF's terms for woLocal, computed once for every candidate
    float3 emission; // the radiance it emits toward the camera (stored units), at the cone's texture LOD
    // The share of the footprint its normal map is filtered over (normalMapFootprint); 1 where it has none.
    float normalShare;
    bool receiveOnly; // VCPT_MATERIAL_RECEIVE_ONLY (decision 0127): reflects toward the camera only
    // Solid glass (VCPT_MATERIAL_GLASS; M10 step 2, stage 3): shaded by bsdf.Glass (surfaceGlass), not `bsdf`, which
    // at the camera's hit is ReSTIR DI's resampling target and the denoiser's albedos (buildSurface). Its frame's z
    // points out of the glass, as the reference's, so woLocal below the horizon is inside; geometricNormal faces the ray
    // as everywhere. A reuse surface (loadReuseSurface) carries the flag alone.
    bool glass;
    bool glassOutside; // the ray arrived from outside the glass
    uint glassPlane;   // a flat face's plane, hashed, for the glass layer's facet key; 0 on a curved one (glassPlaneOf)
    float glassRoughness;
    float glassIor;
    uint glassMaterial; // its GpuMaterial: the crossings' tint and the body's absorption (M10 step 7)

    // Whether it has a layer this pipeline has no code for (kSceneLayers off): the caller stops before it writes
    // anything and lists its thread, to run again in a pipeline with the code (decision 0250).
    bool needsLayers() {
        return !kSceneLayers && hasLayers;
    }
};

// How close to a pixel center, in pixels, a reprojected point counts as on it (a few float steps at 2560 pixels).
static const float kHistoryCenterSnap = 1.0 / 1024.0;

// Stochastic history selection's pixel (RealtimeSettings::historySelection, decision 0046): the point the shared
// reprojection computed (passes.Reprojection: the pixel's center plus its motion vector) picks one of the four pixels
// whose centers surround it, each with its bilinear weight as probability, by comparing an offset u in [0, 1)² drawn
// per pixel and frame with the point's fraction past the upper-left center: the history read follows the motion on
// average instead of stepping by whole pixels along fixed lines. The choice depends on hashes and geometry only, never
// on the samples, so it biases nothing; the caller tests the pixel chosen with the shared validity function (invariant
// 7). False for the nearest selection.
// Source: Pharr, Wronski, Salvi and Fajardo, "Filtering After Shading With Stochastic Texture Filtering" (I3D 2024):
// stochastic bilinear filtering, one texel drawn with the filter's weights as probabilities.
bool roundedHistoryPixel(RestirParams* params, uint2 pixel, out int2 rounded) {
    rounded = int2(0);
    if (params.historySelection == kHistoryNearest) {
        return false;
    }
    const float2 point = float2(pixel) + 0.5 + gStorageImages[params.motion][pixel].xy;
    if (!all(isfinite(point))) {
        return false;
    }
    const uint hash = pcgHash((pixel.y * params.size.x + pixel.x) ^
                              pcgHash(params.frameIndex ^ pcgHash(params.seed ^ 0x48495354u)));
    const float2 u = float2(hashToUnitFloat(hash), hashToUnitFloat(pcgHash(hash ^ 0x9E3779B9u)));
    // The next pixel along an axis with probability equal to the fraction. Comparing u with the fraction, instead of
    // flooring point - 0.5 + u, keeps the sum from rounding up to the next pixel when u is within a float step of 1.
    // A fraction within kHistoryCenterSnap of a center counts as on it: a still camera's motion vectors carry float
    // noise of about 1e-4 pixels, which would otherwise send a still pixel to its neighbor's history now and then.
    const float2 corner = floor(point - 0.5);
    float2 fraction = (point - 0.5) - corner;
    fraction = select(fraction < kHistoryCenterSnap, float2(0.0), fraction);
    fraction = select(fraction > 1.0 - kHistoryCenterSnap, float2(1.0), fraction);
    rounded = int2(corner) + select(u < fraction, int2(1), int2(0));
    return true;
}

// Last frame's pixel whose reservoir this pixel reuses: the shared reprojection's, if last frame wrote its reservoir
// and reuse surface (it was in last frame's active field, or the checkerboard was off). Otherwise, with the
// checkerboard, last frame's active pixels beside it along x, each accepted only by the shared validity function at its
// own coordinate (invariant 7: a consumer that reprojects to a coordinate of its own reruns that function there; it
// never tests on its own). False when none qualifies: no history. Every pixel of a frame tries the same side first,
// alternating each frame, so this frame's pixels map one to one onto last frame's (RTXDI's activation shifts by the
// field). Trying the side nearer the reprojected point first, the first design, sent pairs of pixels to the same
// history: copied reservoirs spread into patches that slid with the camera (tiles of 16 x 16 pixels in the moving
// gallery, decision 0043: error correlated 3.6 times with temporal reuse alone, against 1.2 without the checkerboard).
// Alternating keeps a still pixel's history within its own pair of pixels.
// Source: NVIDIA RTXDI's checkerboard activation of the previous frame's pixel (structure only, decision 0030).
bool historyPixel(RestirParams* params, uint2 pixel, Reprojection reprojection, out uint2 previous) {
    const PrimaryHit hit = decodePrimaryHit(params.hits[pixel.y * params.size.x + pixel.x]);
    const GpuInstance instance = params.instances[hit.instance];
    const PreviousSurface surface =
        previousSurface(instance, params.geometries[instance.firstGeometry + hit.localGeometry], hit);
    PreviousFrame frame;
    frame.hits = params.previousHits;
    frame.instanceRemap = params.instanceRemap;
    frame.instanceRemapCount = params.instanceRemapCount;
    frame.viewToWorld = params.previousViewToWorld;
    frame.tanHalfFovY = params.previousTanHalfFovY;
    frame.size = params.size;
    frame.valid = params.previousValid != 0;
    if (params.historySelection != kHistoryNearest) {
        int2 rounded;
        if (roundedHistoryPixel(params, pixel, rounded) && any(rounded != int2(reprojection.previousPixel)) &&
            all(rounded >= 0) && all(rounded < int2(params.size)) &&
            reuseSurfaceWritten(
                params.previousSurfaces[kReuseSurfaceWords * (uint(rounded.y) * params.size.x + uint(rounded.x)) + 2]
                    .w) &&
            reprojectionValid(surface, float2(rounded) + 0.5, frame, params.geometries, params.instances)) {
            previous = uint2(rounded);
            return true;
        }
    }
    previous = reprojection.previousPixel;
    const uint written = kReuseSurfaceWords * (previous.y * params.size.x + previous.x) + 2;
    if (reuseSurfaceWritten(params.previousSurfaces[written].w)) {
        return true;
    }
    const int first = (params.frameIndex & 1u) != 0 ? 1 : -1;
    for (int side = 0; side < 2; ++side) {
        const int2 candidate = int2(reprojection.previousPixel) + int2(side == 0 ? first : -first, 0);
        if (candidate.x < 0 || candidate.x >= int(params.size.x)) {
            continue;
        }
        const uint index = uint(candidate.y) * params.size.x + uint(candidate.x);
        if (reuseSurfaceWritten(params.previousSurfaces[kReuseSurfaceWords * index + 2].w) &&
            reprojectionValid(surface, float2(candidate) + 0.5, frame, params.geometries, params.instances)) {
            previous = uint2(candidate);
            return true;
        }
    }
    return false;
}

// At half resolution (the design notes, step 2), the block whose GI reservoir a traced pixel reuses
// next, and the pixel that received it last frame: of the four blocks around the reprojected point (the one holding it
// and its neighbors toward the point's side), the nearest whose last traced pixel passes the shared validity function
// at its own coordinate (invariant 7), as historyPixel judges last frame's active pixels beside it. False when none
// does: no history.
// Source: NVIDIA RTXDI's checkerboard ReSTIR GI (RTXDI-Library, GI/TemporalResampling.hlsli and
// Utils/ReservoirAddressing.hlsli: a reprojected pixel moves to its frame's active pixel, and both the receiver surface
// and the reservoir come from that pixel; structure only, decision 0030).
bool giHalfResolutionHistory(RestirParams* params, uint2 pixel, Reprojection reprojection, out uint2 block,
                             out uint2 receiver) {
    block = uint2(0);
    receiver = uint2(0);
    const PrimaryHit hit = decodePrimaryHit(params.hits[pixel.y * params.size.x + pixel.x]);
    const GpuInstance instance = params.instances[hit.instance];
    const PreviousSurface surface =
        previousSurface(instance, params.geometries[instance.firstGeometry + hit.localGeometry], hit);
    PreviousFrame frame;
    frame.hits = params.previousHits;
    frame.instanceRemap = params.instanceRemap;
    frame.instanceRemapCount = params.instanceRemapCount;
    frame.viewToWorld = params.previousViewToWorld;
    frame.tanHalfFovY = params.previousTanHalfFovY;
    frame.size = params.size;
    frame.valid = params.previousValid != 0;
    const uint2 blocks = (params.size + 1u) / 2u;
    const int2 point = int2(reprojection.previousPixel);
    const int2 home = point / 2;
    const int2 side = int2((point.x & 1) != 0 ? 1 : -1, (point.y & 1) != 0 ? 1 : -1);
    const int2 candidates[4] = {home, home + int2(side.x, 0), home + int2(0, side.y), home + side};
    float distances[4];
    uint2 receivers[4];
    for (uint i = 0; i < 4; ++i) {
        distances[i] = 1e30;
        receivers[i] = uint2(0);
        uint2 traced;
        if (all(candidates[i] >= 0) && all(candidates[i] < int2(blocks)) &&
            indirectThreadPixelAt(params, uint2(candidates[i]), params.frameIndex - 1u, traced)) {
            receivers[i] = traced;
            const float2 offset = float2(int2(traced) - point);
            distances[i] = dot(offset, offset);
        }
    }
    for (uint n = 0; n < 4; ++n) {
        uint best = 0;
        for (uint i = 1; i < 4; ++i) {
            best = distances[i] < distances[best] ? i : best;
        }
        if (!(distances[best] < 1e30)) {
            return false;
        }
        distances[best] = 1e30;
        const uint2 traced = receivers[best];
        const uint index = traced.y * params.size.x + traced.x;
        if (reuseSurfaceWritten(params.previousSurfaces[kReuseSurfaceWords * index + 2].w) &&
            reprojectionValid(surface, float2(traced) + 0.5, frame, params.geometries, params.instances)) {
            block = uint2(candidates[best]);
            receiver = traced;
            return true;
        }
    }
    return false;
}

// Column tiles for the dispatch ordering (M9 phase A1, decision 0112): an 8 x 8 entry point that gains from them runs
// its dispatch thread through restirTiledThread or indirectTiledThread first, and uses that thread everywhere, the
// continuation list included. Widths in groups, measured per pass on both benchmark routes: 7c and 9b (their
// neighbors' reads) at 8, 8c (its bounce rays) at 32. 7a, 7b, 7d, 9a, and 9c gained nothing or lost, so they keep
// the dispatch's own order. The denoiser's filter iterations (passes.SpatialFilter) use kSpatialTileWidth too; the
// DRAM-bound full-screen passes lose with any width.
static const uint kSpatialTileWidth = 8;
static const uint kIndirectTileWidth = 32;

// The thread 8c to 9c's dispatch thread stands for, in column tiles `tileWidth` groups wide (core.ThreadTiling).
uint2 indirectTiledThread(RestirParams* params, uint2 thread, uint tileWidth) {
    const uint2 threads = params.indirectResolution == kIndirectFull ? params.size : (params.size + 1u) / 2u;
    return tiledThread(thread, threads, uint2(8u), tileWidth);
}

// The pixel 8c's thread traces from (passes.Indirect; 10a's half-resolution fill finds the traced pixels with it). At full resolution every pixel; at half resolution one per 2 x 2 block: its top-left
// pixel (decision 0021), or one moving around the block each frame, (0, 0), (1, 0), (1, 1), (0, 1) (decision 0047), so
// every pixel is traced once in four frames. That order alternates the pixel's parity each frame, as checkerboard
// ReSTIR alternates its active field, so with the checkerboard the rotating pixel is always active and has a bounce hit;
// the fixed one moves to its active neighbor. A pixel past the image's edge takes the block's top-left. False past the
// image.
bool indirectThreadPixel(RestirParams* params, uint2 thread, out uint2 pixel) {
    return indirectThreadPixelAt(params, thread, params.frameIndex, pixel);
}

// The same for frame `frame` (at half resolution, ReSTIR GI's temporal reuse finds the pixel that traced a block last
// frame). The checkerboard is taken as this frame's setting: with checkerboard ReSTIR in its moving mode, the first
// frame of a move picks last frame's pixel one off, which the shared validity function then judges at its coordinate.
bool indirectThreadPixelAt(RestirParams* params, uint2 thread, uint frame, out uint2 pixel) {
    pixel = thread;
    if (params.indirectResolution == kIndirectFull) {
        return all(pixel < params.size);
    }
    const uint2 corner = 2 * thread;
    if (any(corner >= params.size)) {
        return false;
    }
    const uint2 kRotation[4] = {uint2(0, 0), uint2(1, 0), uint2(1, 1), uint2(0, 1)};
    pixel = corner;
    if (params.indirectResolution == kIndirectHalfRotating) {
        pixel += kRotation[frame & 3u];
        if (any(pixel >= params.size)) {
            pixel = corner;
        }
    }
    if (params.checkerboard != 0 && ((pixel.x + pixel.y + frame) & 1u) != 0) { // not in `frame`'s active field
        if (pixel.x + 1 < params.size.x || (pixel.x & 1u) != 0) {
            pixel.x ^= 1u;
        } else if (pixel.y + 1 < params.size.y || (pixel.y & 1u) != 0) {
            pixel.y ^= 1u;
        } else if (pixel.x > 0) {
            // The last block of a frame odd both ways is one pixel: both flips leave the frame, and the block went
            // untraced on every other frame, its light last frame's (NaN under --poison-unwritten). Its left
            // neighbor is in the active field.
            pixel.x -= 1u;
        } else {
            pixel.y -= 1u;
        }
    }
    return all(pixel < params.size);
}

// --- Continuation passes (decision 0109): a thread that takes a pass's rare branch is listed here and rerun whole ---

// Each pass's count in RestirParams::continuationCounts (renderer's kContinuationCounts).
static const uint kContinuationCandidates = 0;
static const uint kContinuationIndirect = 1;
// The indirect paths whose bounce hit is glass, listed from the list's top down (decision 0183).
static const uint kContinuationIndirectGlass = 2;
// The next listed indirect path the continuation takes (passes.Indirect's continueListed: path regeneration).
static const uint kContinuationIndirectNext = 3;
// The threads that met a material with layers in a pipeline without their code (RestirSurface::needsLayers; decision
// 0250), rerun by the pass's `listed` entry point. Candidates and the indirect path list theirs in the two lists above.
static const uint kContinuationTemporal = 4;
static const uint kContinuationSpatial = 5;
static const uint kContinuationShade = 6;
static const uint kContinuationGiTemporal = 7;
static const uint kContinuationGiSpatial = 8;
static const uint kContinuationGiShade = 9;
// Not a list: the frame's pixels whose surface has a material layer, for passes.LayerLists.
static const uint kContinuationLayerPixels = VCPT_LAYER_PIXELS;

void listContinuation(RestirParams* params, uint pass, uint2 thread) {
    uint slot;
    InterlockedAdd(params.continuationCounts[pass], 1u, slot);
    params.continuations[slot] = thread.x | (thread.y << 16);
}

// The list's last entry: it holds a thread for each pixel at most, so a second list grows down from here, apart from
// the first growing up.
uint continuationTop(RestirParams* params) {
    return params.size.x * params.size.y - 1u;
}

void listContinuationFromTop(RestirParams* params, uint pass, uint2 thread) {
    uint slot;
    InterlockedAdd(params.continuationCounts[pass], 1u, slot);
    params.continuations[continuationTop(params) - slot] = thread.x | (thread.y << 16);
}

uint2 listedThread(RestirParams* params, uint entry) {
    const uint packed = params.continuations[entry];
    return uint2(packed & 0xFFFFu, packed >> 16);
}

// --- Temporal reuse's shared pieces (ReSTIR DI's 7b and ReSTIR GI's temporal pass) ---

// The scene as last frame's surfaces saw it: last frame's TLAS where the scene kept it (decision 0039), so visibility at
// last frame's surface is what last frame's shading found. Traced against this frame's TLAS instead, a moving emitter
// or occluder blocked rays it didn't block then; with the history's own sample assumed visible, the candidates' weight
// rose toward 1 while the history's stayed, and the excess fed back through the history every frame: moving_lights
// grew 3 times too bright in 48 frames. The instance and geometry tables stay this frame's, which index the same as
// last frame's while the package set holds (the scene offers no previous TLAS otherwise), so alpha tests read the
// right materials.
SceneTables previousSceneTables(RestirParams* params) {
    SceneTables scene = sceneTables(params);
    if (params.previousTlas != 0) {
        scene.tlas = params.previousTlas;
    }
    return scene;
}

// What the history's M is capped at, in multiples of the candidates' M, at a surface (decision 0040): historyLimit, or
// less within the influence of an instance whose light group changed this frame or whose emitters moved
// (lightChangesAt), where the history's samples, drawn for last frame's light, fit this frame's poorly. The limit
// depends only on where the surface is, never on the history's sample, so the combination stays unbiased whatever it
// is; any rule that depends on the sample doesn't (translateHistory).
uint historyLimitAt(RestirParams* params, float3 position, uint limit) {
    const uint changes = lightChangesAt(params, position, 0u);
    if ((changes & VCPT_LIGHT_CHANGE_GROUP) != 0) {
        limit = min(limit, params.lightChangeHistoryLimit);
    }
    if ((changes & VCPT_LIGHT_CHANGE_MOVED) != 0) {
        limit = min(limit, params.movingLightHistoryLimit);
    }
    return limit;
}

// ReSTIR DI's: historyLimit.
uint historyLimitAt(RestirParams* params, float3 position) {
    return historyLimitAt(params, position, params.historyLimit);
}

// The generalized balance heuristic's weight of a source whose confidence-weighted target is `own` against the other's.
float balanceWeight(float own, float other) {
    const float total = own + other;
    return total > 0.0 ? own / total : 0.0;
}

// --- ReSTIR GI (the design notes) ---
//
// A pixel's GI sample is the first bounce's: the bounce hit x_s (7a's BSDF ray) with its geometric normal and roughness,
// and the light the indirect path (8c) brings back through it, L = L_o(x_s → x_v), the light arriving at x_s and later
// vertices (never x_s's own emission, which is ReSTIR DI's: invariant 1). Samples are in area measure on x_s, so every
// pixel's densities and targets are over the same points and reuse needs no Jacobian (the paper's reconnection
// Jacobian folded into the measure, as ReSTIR DI's samples are on the light: invariant 2). Two uint4 a reservoir:
//   0: x_s (3 x float32), its geometric normal (octahedral snorm16, core.Packing);
//   1: L as three halves (r, g in x; b in the low half of y, flags in the high half), W's float bits, M and age.
// Source: Ouyang, Liu, Kettunen, Pharr and Pantaleoni, "ReSTIR GI: Path Resampling for Real-Time Path Tracing",
// Computer Graphics Forum 40(8), HPG 2021, §4 (the sample, its target, reuse by reconnection).
static const uint kGiReservoirWords = 2;
static const uint kGiValid = 0x10000u;
static const uint kGiRough = 0x20000u; // x_s at least as rough as giRoughAlpha: shared with other pixels
static const uint kGiCacheEnd = 0x40000u; // 8c's path ended in the radiance cache at x_s: its light is the cache's

struct GiReservoir {
    float3 position;
    float3 normal; // x_s's geometric normal
    float3 radiance;
    float contributionWeight; // W: the estimate is f(x_s) W in area measure
    uint count;
    uint age;
    bool rough;
    bool cacheEnd; // 8c's path ended in the radiance cache at x_s (kGiCacheEnd)
    bool valid;
};

GiReservoir emptyGiReservoir() {
    GiReservoir reservoir;
    reservoir.position = float3(0.0);
    reservoir.normal = float3(0.0, 0.0, 1.0);
    reservoir.radiance = float3(0.0);
    reservoir.contributionWeight = 0.0;
    reservoir.count = 0;
    reservoir.age = 0;
    reservoir.rough = false;
    reservoir.cacheEnd = false;
    reservoir.valid = false;
    return reservoir;
}

// A traced pixel's index at the indirect resolution (indirectThreadPixel's thread grid at half resolution).
uint giTracedIndex(RestirParams* params, uint2 target) {
    const uint width = params.indirectResolution == kIndirectFull ? params.size.x : (params.size.x + 1) / 2;
    return target.y * width + target.x;
}

void storeGiReservoir(uint4* reservoirs, uint index, GiReservoir reservoir) {
    const uint base = index * kGiReservoirWords;
    const uint flags = (reservoir.valid ? kGiValid : 0u) | (reservoir.rough ? kGiRough : 0u) |
                       (reservoir.cacheEnd ? kGiCacheEnd : 0u);
    const float3 radiance = min(reservoir.radiance, float3(65504.0)); // half's largest finite value
    reservoirs[base] = uint4(asuint(reservoir.position), packNormal(reservoir.normal));
    reservoirs[base + 1] = uint4(packTwoHalves(radiance.xy), floatToHalf(radiance.z) | flags,
                                 asuint(reservoir.valid ? reservoir.contributionWeight : 0.0),
                                 min(reservoir.count, 0xFFFFu) | (min(reservoir.age, 0xFFFFu) << 16));
}

GiReservoir loadGiReservoir(uint4* reservoirs, uint index) {
    const uint base = index * kGiReservoirWords;
    const uint4 point = reservoirs[base];
    const uint4 light = reservoirs[base + 1];
    GiReservoir reservoir;
    reservoir.position = asfloat(point.xyz);
    reservoir.normal = unpackNormal(point.w);
    reservoir.radiance = float3(unpackTwoHalves(light.x), halfToFloat(light.y & 0xFFFFu));
    reservoir.valid = (light.y & kGiValid) != 0;
    reservoir.rough = (light.y & kGiRough) != 0;
    reservoir.cacheEnd = (light.y & kGiCacheEnd) != 0;
    reservoir.contributionWeight = asfloat(light.z);
    reservoir.count = light.w & 0xFFFFu;
    reservoir.age = light.w >> 16;
    return reservoir;
}

// One step of weighted reservoir sampling for GI reservoirs (core.Reservoir's streamSample's): adds `weight` to
// `weightSum` and selects `sample` with probability weight / weightSum, by u. A weight that isn't finite and positive
// adds nothing (NaN guard). Returns whether the sample was selected; the selection's target here goes to `selectedTarget`.
bool streamGiSample(inout GiReservoir combined, inout float weightSum, inout float selectedTarget, GiReservoir sample,
                    float targetHere, float weight, float u) {
    if (!(weight > 0.0) || !isfinite(weight)) {
        return false;
    }
    weightSum += weight;
    if (!(u * weightSum < weight)) {
        return false;
    }
    const uint count = combined.count;
    const uint age = combined.age;
    combined = sample;
    combined.count = count;
    combined.age = age;
    combined.valid = true;
    selectedTarget = targetHere;
    return true;
}

// W = weightSum / p̂(y) with normalization 1 (MIS weights inside the resampling weights); a reservoir whose W isn't
// finite and positive loses its sample (keeping M).
void finalizeGiReservoir(inout GiReservoir reservoir, float weightSum, float selectedTarget) {
    const float weight = weightSum / selectedTarget;
    if (!reservoir.valid || !(selectedTarget > 0.0) || !(weight > 0.0) || !isfinite(weight)) {
        reservoir.valid = false;
        reservoir.contributionWeight = 0.0;
        return;
    }
    reservoir.contributionWeight = weight;
}

// A GI sample's contribution at a surface: f(x_v → x_s) L G with G = |cos θ_v| |cos φ_s| / ‖x_v − x_s‖² (area measure),
// split by the surface's lobes, and its target p̂ (luminance). Invalid below the surface's horizon or where p̂ is 0.
// With `exact` false the lobes are StandardBsdf::evalLobesApproximate, for reuse's targets alone, as in
// evaluateLightSample: every target of one resampling step must use the same form, or its MIS weights don't sum to 1. A
// fresh sample's W is 1 / its density and shading keeps the exact BSDF, so no W depends on the form (decision 0110).
struct GiContribution {
    float3 diffuse;
    float3 specular;
    float targetPdf;
    float distance;
    bool valid;
};

GiContribution evaluateGiSample(RestirSurface surface, GiReservoir reservoir, bool exact) {
    GiContribution result;
    result.diffuse = float3(0.0);
    result.specular = float3(0.0);
    result.targetPdf = 0.0;
    result.valid = false;
    const float3 toSample = reservoir.position - surface.position;
    const float distanceSquared = dot(toSample, toSample);
    result.distance = sqrt(distanceSquared);
    if (!(distanceSquared > 0.0)) {
        return result;
    }
    const float3 direction = toSample / result.distance;
    if (dot(direction, surface.horizonNormal) <= 0.0) {
        return result;
    }
    const float3 wiLocal = surface.frame.toLocal(direction);
    const BsdfLobes lobes = exact ? surface.bsdf.evalLobes(wiLocal, surface.view)
                                  : surface.bsdf.evalLobesApproximate(wiLocal, surface.view);
    const float geometry = wiLocal.z * abs(dot(reservoir.normal, direction)) / distanceSquared;
    result.diffuse = lobes.diffuse * reservoir.radiance * geometry;
    result.specular = lobes.specular * reservoir.radiance * geometry;
    result.targetPdf = luminance(result.diffuse + result.specular);
    result.valid = result.targetPdf > 0.0 && isfinite(result.targetPdf) && all(isfinite(result.diffuse)) &&
                   all(isfinite(result.specular));
    return result;
}

// The sample point's normal on the side facing a receiver, which a visibility ray to it ends short of (lightVisible).
float3 giFacingNormal(GiReservoir sample, float3 receiver) {
    return dot(sample.normal, receiver - sample.position) >= 0.0 ? sample.normal : -sample.normal;
}

// The reconnection Jacobian of moving a GI sample from receiver `origin` to receiver `receiver`: x_s's |cos φ| over the
// squared distance at the new receiver, against the same at the old (the solid angle x_s fills, compared).
// Source: Ouyang et al., "ReSTIR GI", HPG 2021, eq. 11; NVIDIA RTXDI's RTXDI_CalculateJacobian (read for structure
// only, decision 0030).
float giReconnectionJacobian(GiReservoir sample, float3 receiver, float3 origin) {
    const float3 toReceiver = receiver - sample.position;
    const float3 toOrigin = origin - sample.position;
    const float receiverSquared = dot(toReceiver, toReceiver);
    const float originSquared = dot(toOrigin, toOrigin);
    const float receiverCos = abs(dot(sample.normal, toReceiver)) * rsqrt(receiverSquared);
    const float originCos = abs(dot(sample.normal, toOrigin)) * rsqrt(originSquared);
    return (receiverCos * originSquared) / (originCos * receiverSquared);
}

// A GI sample's target at a surface it may move to from receiver `origin` (reuse across receivers): 0 if its sample
// point isn't rough, where the shift fails (decision 0070), or with `jacobianLimit` > 0 if the reconnection Jacobian is
// outside [1 / limit, limit] (the design notes, approach 2): a point at a crease, millimeters from
// the new receiver, would shade it far brighter than its own. The test depends on geometry alone, and the reverse
// shift's Jacobian is the inverse, so it fails both ways and pairwise MIS stays unbiased, as the roughness test.
// Also 0 where x_s is nearer than giReconnectionDistance to either receiver (GRIS's distance condition): the geometry
// term is singular for short segments, at creases. With giRoughReceivers, also 0 where either receiver is glossier than
// giRoughAlpha (decision 0160), as for x_s: GRIS reconnects between two rough vertices, and on a glossy floor in motion
// reuse kept one point of a nearby wall for many frames and neighbors, sparkles the denoiser could not average. Both
// receivers' α enter, so the test holds both ways.
// Sources: NVIDIA RTXDI's sample application, RAB_ValidateGISampleWithJacobian (rejects outside [1/10, 10]; read for
// structure only, decision 0030); Lin, Kettunen, Bitterli, Pantaleoni, Yuksel and Wyman, "Generalized Resampled
// Importance Sampling: Foundations of ReSTIR", SIGGRAPH 2022, §7.2 and §7.5 (the reconnection's roughness and distance
// conditions, on both paths).
float movedGiTarget(RestirParams* params, RestirSurface surface, GiReservoir sample, float3 origin, float originAlpha) {
    // Nor at a glass receiver (M10 step 2): it keeps the indirect path's light (passes.RestirGiShade).
    if (!sample.rough || !surface.reflects || surface.glass) {
        return 0.0;
    }
    if (params.giRoughReceivers != 0 && min(surface.bsdf.narrowAlpha(), originAlpha) < params.giRoughAlpha) {
        return 0.0;
    }
    const float jacobianLimit = params.giJacobianLimit;
    const float minDistance = params.giReconnectionDistance;
    const float minSquared = minDistance * minDistance;
    if (dot(surface.position - sample.position, surface.position - sample.position) < minSquared ||
        dot(origin - sample.position, origin - sample.position) < minSquared) {
        return 0.0;
    }
    if (jacobianLimit > 0.0) {
        const float jacobian = giReconnectionJacobian(sample, surface.position, origin);
        // A NaN or infinite Jacobian (a receiver on x_s's plane or at x_s) fails too.
        if (!(jacobian <= jacobianLimit && jacobian * jacobianLimit >= 1.0)) {
            return 0.0;
        }
    }
    const GiContribution contribution = evaluateGiSample(surface, sample, false);
    return contribution.valid ? contribution.targetPdf : 0.0;
}

// The camera's position in a view-to-world transform.
float3 cameraPositionOf(float3x4 viewToWorld) {
    return float3(viewToWorld[0][3], viewToWorld[1][3], viewToWorld[2][3]);
}

// Whether a pixel's hit record is marked replaced.
bool pixelReplaced(RestirParams* params, uint pixel) {
    const uint4 record = params.hits[pixel];
    return record.x != kMissRecord && (record.w & kReplacedBit) != 0;
}

// A pixel's view through primary surface replacement's mirrors (M8 step 9; core.Replacement): its record where its hit
// record is marked replaced, else this frame's camera's.
Replacement pixelView(RestirParams* params, uint pixel) {
    return loadReplacement(params.replacements, pixel, pixelReplaced(params, pixel), cameraPositionOf(params.viewToWorld));
}

// Last frame's camera as `view`'s mirrors show it. The mirrors are taken as still, as the motion vectors take them
// (passes.PrimaryRays), so it's this frame's unfolding applied to last frame's camera: the camera itself where nothing
// was replaced.
float3 previousEye(RestirParams* params, Replacement view) {
    return view.eye + directionFromCamera(view, cameraPositionOf(params.previousViewToWorld) -
                                                    cameraPositionOf(params.viewToWorld));
}

// Whether a hit's triangle is flat-shaded: its corners' normals on its plane. Not the hit's interpolated normal, which on
// a smooth-shaded sphere meets the facet's near every triangle's center.
bool flatFace(SurfaceHit surface) {
    return dot(surface.cornerNormals[0], surface.geometricNormal) > 0.9999 &&
           dot(surface.cornerNormals[1], surface.geometricNormal) > 0.9999 &&
           dot(surface.cornerNormals[2], surface.geometricNormal) > 0.9999;
}

// A flat glass face's plane as a hash of its outward normal, quantized, so a face's two triangles and a slab's whole side
// are one; 0 where the face is curved. In the object's space (a world normal n turns into it by the transform's
// transpose), so a turning object's faces keep theirs.
uint glassPlaneOf(SurfaceHit surface, float3x4 objectToWorld) {
    if (!flatFace(surface)) {
        return 0u;
    }
    const float3 n = surface.geometricNormal;
    const float3 local =
        safeNormalize(n.x * objectToWorld[0].xyz + n.y * objectToWorld[1].xyz + n.z * objectToWorld[2].xyz, n);
    const int3 steps = int3(round(64.0 * local));
    return max(pcgHash(uint(steps.x & 255) | (uint(steps.y & 255) << 8) | (uint(steps.z & 255) << 16)), 1u);
}

// Whether the camera's hits read their normal maps at mip 0 at grazing views alone (normalMapFootprint).
bool unfilteredNormalsWhereGrazing(RestirParams* params) {
    return params.primaryNormalFiltering == VCPT_PRIMARY_NORMALS_GRAZING_MIP0;
}

// The share of its footprint a hit's normal map is filtered over, 0 at mip 0. A path vertex reads mip 0, and the camera's
// hit by RestirParams::primaryNormalFiltering. With GRAZING_MIP0 it goes to 0 as the view's cosine to the surface falls
// from 0.25 to 0.1: about the slope of a rough material's bumps, below which many of them tilt past the eye. Those shade
// at the horizon (adaptShadingNormal), which the shading of a mip's one mean normal can't average, so there the shading
// itself is averaged, by the jitter and the histories (decision 0244).
// Source: Pharr, Wronski, Salvi and Fajardo, "Filtering After Shading With Stochastic Texture Filtering", I3D 2024.
float normalMapFootprint(RestirParams* params, bool fromCamera, float viewCosine) {
    if (!fromCamera || params.primaryNormalFiltering == VCPT_PRIMARY_NORMALS_MIP0) {
        return 0.0;
    }
    return unfilteredNormalsWhereGrazing(params) ? smoothstep(0.1, 0.25, viewCosine) : 1.0;
}

// The surface a hit shows to a ray arriving along `direction` (unit), or with `fromCamera` to this frame's camera
// through `view`'s mirrors (its virtual eye, and the camera's axes as the mirrors turn them), its textures at the LOD of
// a ray cone `coneWidth` wide there (plan: Texture level of detail; kMipZero: mip 0), its shading normal bent toward
// the ray as the reference bends it (decision 0020), with the emission it sends back along the ray. With `endOnly` the
// caller only decides whether a path ends at the hit (decision 0121): its base color and view terms are read only
// where that decision reads them (cacheEndReadsMaterial), and its normal map there or for the cache read's jitter;
// elsewhere its base color is black, `view` unset, and without the normal map its frame the geometric normal's.
RestirSurface buildSurface(RestirParams* params, PrimaryHit hit, float3 direction, bool fromCamera, float coneWidth,
                           Replacement view, bool endOnly = false) {
    RestirSurface result;
    result.glassPlane = 0;
    result.normalShare = 1.0;
    result.reflects = false;
    result.hasLayers = false;
    result.emission = float3(0.0);
    result.receiveOnly = false;
    result.glass = false;
    if (!hit.hit) {
        return result;
    }
    const GpuInstance instance = params.instances[hit.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + hit.localGeometry];
    const GpuMaterial material = params.materials[geometry.material];
    SurfaceHit surface = reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics);
    if (fromCamera) {
        direction = safeNormalize(surface.position - view.eye, float3(0.0, 0.0, -1.0));
    }
    if (fromCamera && coneWidth > kMipZero) {
        // The rays through the next pixel in x and in y, a pixel's image-plane step apart (tan(pixelSpread): the
        // spread angle is atan(2 tan(fov / 2) / height)), for anisotropic filtering (decision 0062), scaled by
        // textureFootprintScale: under the jitter the resolve already averages over the pixel, so a whole pixel's
        // footprint blurs twice (decision 0090), and by the view's footprint scale past curved mirrors (decision 0130).
        const float3 right = directionFromCamera(
            view, float3(params.viewToWorld[0][0], params.viewToWorld[1][0], params.viewToWorld[2][0]));
        const float3 up = directionFromCamera(
            view, float3(params.viewToWorld[0][1], params.viewToWorld[1][1], params.viewToWorld[2][1]));
        const float3 forward = directionFromCamera(
            view, -float3(params.viewToWorld[0][2], params.viewToWorld[1][2], params.viewToWorld[2][2]));
        const float step = tan(params.pixelSpread) * params.textureFootprintScale * view.footprintScale;
        const float3 onPlane = direction / max(dot(direction, forward), 1e-6); // view z of -1
        setPixelFootprint(surface, view.eye, onPlane + step * right, onPlane - step * up);
    }
    const float3 wo = -direction;
    const bool front = dot(wo, surface.geometricNormal) > 0.0;
    // Glass has two sides by nature: a path finds its inside's back faces, and a camera inside glass sees them.
    const bool glass = (material.flags & VCPT_MATERIAL_GLASS) != 0;
    if (!front && !isDoubleSided(material) && !glass) {
        return result;
    }

    // One-sided as the reference. Filtered mips only where the camera sees the emission (invariant 5): a path vertex's
    // cone filters its material textures, never its emission.
    const float lod = fromCamera && material.emissionTexture != 0 && coneWidth > kMipZero
                          ? textureLod(material.emissionTexture, surface, coneWidth, direction)
                          : 0.0;
    result.emission = emittedRadiance(material, surface.uv, lod, params.lightGroups[instance.lightGroup].multiplier,
                                      abs(dot(wo, surface.geometricNormal)));

    const float side = front ? 1.0 : -1.0;
    result.reflects = true;
    result.receiveOnly = (material.flags & VCPT_MATERIAL_RECEIVE_ONLY) != 0;
    result.position = surface.position;
    result.geometricNormal = side * surface.geometricNormal;
    result.rayOrigin = offsetRayOrigin(surface.position, result.geometricNormal);
    const bool terminatorOffset = params.terminatorCutoff > 0.0;
    result.terminatorCutoff = terminatorOffset ? params.terminatorCutoff : 0.0;
    result.smoothOffset = terminatorOffset ? terminatorOffsetPoint(surface, side) - surface.position : float3(0.0);
    // An offset no larger than the ray origin's own moves nothing: on flat geometry it's rounding, and leaving it would
    // take grazing directions from the BSDF strategy (bsdfAreaPdf) for nothing.
    const float3 originOffset = result.rayOrigin - surface.position;
    if (dot(result.smoothOffset, result.smoothOffset) <= dot(originOffset, originOffset)) {
        result.smoothOffset = float3(0.0);
    }
    result.horizonNormal = terminatorOffset ? side * surface.vertexNormal : result.geometricNormal;
    const float2 metalRough = metallicRoughness(material, surface, coneWidth, direction);
    if (glass) {
        // As the reference's glass vertex (decision 0170): the frame's z out of the glass, along the vertex normal, or
        // the geometric one where the two disagree about wo's side; no terminator offset, no normal map yet.
        if (!front && !isDoubleSided(material)) {
            result.emission = float3(0.0);
        }
        result.glass = true;
        result.glassOutside = front;
        result.glassPlane = glassPlaneOf(surface, instance.objectToWorld);
        result.glassRoughness = metalRough.y;
        result.glassIor = material.ior;
        result.glassMaterial = geometry.material;
        result.smoothOffset = float3(0.0);
        result.terminatorCutoff = 0.0;
        result.horizonNormal = result.geometricNormal;
        const float3 glassNormal =
            (dot(wo, surface.vertexNormal) > 0.0) == front ? surface.vertexNormal : surface.geometricNormal;
        result.frame = shadingFrame(glassNormal, surface.tangent);
        result.woLocal = result.frame.toLocal(wo);
        // `bsdf` is a white conductor at the glass's α (M10 step 2, stage 3 part 2): at the camera's hit, ReSTIR DI's
        // resampling target, positive wherever the glass's reflection is, so the candidates and reuse passes run as
        // for any surface while the shading evaluates the glass (evaluateGlassLight); and its albedos, diffuse 0 and
        // specular exactly 1 (F82 and the multiple-scattering Fresnel both 1), the denoiser's demodulation for clear
        // glass. Path vertices read only its α.
        result.bsdf = StandardBsdf::create(params.tables, float3(1.0), 1.0, metalRough.y, material.ior, 1.0,
                                           float3(1.0));
        if (fromCamera) {
            result.view = result.bsdf.outgoing(result.woLocal);
        }
        return result;
    }
    if ((material.flags & VCPT_MATERIAL_THIN_GLASS) != 0) {
        // A thin glass pane (M10 step 3), where the camera's chain stopped on it (replacement off; a path's panes are
        // crossed or reflected before their surface is shaded). As glass's: `bsdf` a white conductor at its α, ReSTIR
        // DI's target (a delta where smooth, so no light sample lands) and the albedos the lit view and the denoiser
        // remodulate by, diffuse 0 and specular 1, for the light the indirect path brings through it
        // (passes.Indirect's beginPaneThread). The frame's z on wo's side, along the vertex normal or the geometric
        // one where the two disagree about it.
        result.smoothOffset = float3(0.0);
        result.terminatorCutoff = 0.0;
        result.horizonNormal = result.geometricNormal;
        const float3 paneNormal =
            side * ((dot(wo, surface.vertexNormal) > 0.0) == front ? surface.vertexNormal : surface.geometricNormal);
        result.frame = shadingFrame(paneNormal, surface.tangent);
        result.woLocal = result.frame.toLocal(wo);
        result.bsdf = StandardBsdf::create(params.tables, float3(1.0), 1.0, metalRough.y, material.ior, 1.0,
                                           float3(1.0));
        if (fromCamera) {
            result.view = result.bsdf.outgoing(result.woLocal);
        }
        return result;
    }
    result.hasLayers = material.layers != nullptr;
    // α first: it says whether an end-only vertex needs the rest (two texture reads and five table lookups). The cache
    // read's jitter in the shading frame's plane needs the normal map all the same.
    const bool shaded = !endOnly || cacheEndReadsMaterial(params, alphaFromRoughness(saturate(metalRough.y)));
    // A path vertex, and with RestirParams::primaryNormalFiltering off the camera's hit, reads its normal maps, the
    // coat's too, at mip 0 while its other textures stay filtered: a normal map's mips average its bumps into a flatter
    // normal, which shades smoother and brighter than the bumps it stands for
    // (RealtimeSettings::primaryNormalMapFiltering). The hit's UV derivatives shrink with the cone, or they would pick
    // the LOD. One copy for both maps: with a second one scaled the same way in the coat's block, the compiled shader
    // lost the coat's reflection where no map is read at all (decision 0244).
    const float footprint = normalMapFootprint(params, fromCamera, dot(wo, result.geometricNormal));
    SurfaceHit normalHit = surface;
    if (material.normalTexture != 0) {
        result.normalShare = unfilteredNormalsWhereGrazing(params) ? footprint : 1.0;
    }
    normalHit.uvDx *= footprint;
    normalHit.uvDy *= footprint;
    const float normalCone = footprint * coneWidth; // 0 is kMipZero
    float3 normal = result.geometricNormal;
    float3 tint = float3(0.0);
    if (shaded || params.cacheJitter == VCPT_CACHE_JITTER_SHADING_PLANE) {
        normal = adaptShadingNormal(side * shadingNormal(material, normalHit, normalCone, direction),
                                    result.geometricNormal, wo);
    }
    // The camera's filtered normal map keeps its bumps' spread (VCPT_PRIMARY_NORMALS_SPREAD; the design notes, step 1): every other read is at mip 0, where nothing spreads.
    const bool spread = shaded && fromCamera && params.primaryNormalFiltering == VCPT_PRIMARY_NORMALS_SPREAD &&
                        material.normalSpreadTexture != 0;
    if (shaded) {
        // A path vertex's base color at mip 0, as the reference reads it: the cone's LOD pays in the metallic-roughness
        // read, which every vertex makes first (RestirParams::pathTextureFootprint).
        tint = baseColor(material, surface, fromCamera ? coneWidth : kMipZero, direction).rgb;
    }
    float3 tangent = surface.tangent;
    float stretch = 0.0;
    if (kSceneLayers && material.layers != nullptr) {
        // The specular lobes' stretch (KHR_materials_anisotropy; M10 step 6): the frame's x along it, at the LOD of the
        // metallic-roughness read. An end-only vertex reads it too: its α says whether the path ends there.
        const float3 anisotropy = materialAnisotropy(material, surface, coneWidth, direction);
        if (anisotropy.z > 0.0) {
            tangent = stretchTangent(surface, anisotropy.xy);
            stretch = anisotropy.z;
        }
    }
    result.frame = shadingFrame(normal, tangent);
    result.woLocal = result.frame.toLocal(wo);
    result.bsdf = StandardBsdf::create(params.tables, tint, metalRough.x, metalRough.y, material.ior,
                                       material.specularWeight, material.f82Tint);
    result.bsdf.stretch(stretch);
    if (kSceneLayers && material.layers != nullptr) {
        // The clear coat (KHR_materials_clearcoat; M10 step 6).
        const CoatLayer coat = materialCoat(material, surface, coneWidth, direction, normalHit, normalCone);
        if (coat.weight > 0.0) {
            result.bsdf.addCoat(
                coat.weight, coat.roughness,
                result.frame.toLocal(adaptShadingNormal(side * coat.normal, result.geometricNormal, wo)));
        }
    }
    result.bsdf.addSheen(material.sheenOrAbsorption, material.sheenRoughnessOrDispersion); // decision 0192
    if (spread) {
        result.bsdf.spreadNormals(normalSpread(material, surface, coneWidth, direction));
    }
    if (shaded) {
        result.view = result.bsdf.outgoing(result.woLocal);
    }
    // Near-mirrors take no terminator offset (decision 0050), as the reference: where the offset moves the origin the
    // BSDF strategy gives its directions up (bsdfAreaPdf), and a near-mirror seen at a grazing angle reflects only in
    // those directions, where light sampling almost never lands in its lobe. The offset is for diffuse and rough
    // shading's terminator.
    if (result.bsdf.alpha < kNearMirrorAlpha) {
        result.smoothOffset = float3(0.0);
    }
    return result;
}

// The surface a hit record shows to this frame's camera through `view`'s mirrors, at the camera ray cone's LOD (the
// hit's distance is the whole path's through them, the cone widened by curved mirrors' footprint scale), with the
// emission the camera sees. The reuse passes read its
// compact copy instead (storeReuseSurface).
RestirSurface buildSurface(RestirParams* params, PrimaryHit hit, Replacement view) {
    return buildSurface(params, hit, float3(0.0), true, params.pixelSpread * hit.distance * view.footprintScale, view);
}

// The surface a path vertex shows to the ray that found it, along `direction`, its material textures at the LOD of a
// cone `coneWidth` wide there (kMipZero: mip 0, as the reference reads them), with its emission back along the ray at
// mip 0 (invariant 5). `endOnly` as buildSurface's: for a vertex the caller never shades or samples (passes.Indirect's
// first pass, which ends the path at the bounce hit or hands it on).
RestirSurface buildPathSurface(RestirParams* params, PrimaryHit hit, float3 direction, bool endOnly = false,
                               float coneWidth = kMipZero) {
    return buildSurface(params, hit, direction, false, coneWidth, noReplacement(float3(0.0)), endOnly);
}

// The pixel's primary surface this frame, through its mirrors where primary surface replacement replaced them, with all
// the light it reflects: what the radiance cache's training stores.
RestirSurface loadWholeSurface(RestirParams* params, uint pixel) {
    return buildSurface(params, decodePrimaryHit(params.hits[pixel]), pixelView(params, pixel));
}

// The same for the estimators of the pixel's own light, and the denoiser, which multiplies their light back. With RestirParams::coatLayer, a smooth coat the camera sees
// directly reflects its light in passes.Indirect's coat layer, traced at every pixel (decision 0238), so it is left out
// here: the one place that decides it, for every pass that shades, samples or demodulates the pixel (invariant 1). A
// coat seen through mirrors or glass keeps its reflection, one of the indirect path's samples.
RestirSurface loadSurface(RestirParams* params, uint pixel, PrimaryHit hit, Replacement view) {
    RestirSurface surface = buildSurface(params, hit, view);
    if (kSceneLayers && params.coatLayer != 0 && surface.reflects && !surface.glass && !pixelReplaced(params, pixel)) {
        surface.bsdf.separateCoat();
        surface.view = surface.bsdf.outgoing(surface.woLocal);
    }
    return surface;
}

RestirSurface loadSurface(RestirParams* params, uint pixel) {
    return loadSurface(params, pixel, decodePrimaryHit(params.hits[pixel]), pixelView(params, pixel));
}

// Only the plane of the surface loadSurface would build: its position and its geometric normal, turned toward the
// pixel's eye, and false where loadSurface's wouldn't reflect (no hit, or a one-sided material's back). The triangle's
// vertex positions and nothing else: no material textures, shading frame or BSDF, for a pass that needs only the plane
// test (passes.RestirResolve under the denoiser).
bool loadSurfacePlane(RestirParams* params, uint pixel, out float3 position, out float3 geometricNormal) {
    position = float3(0.0);
    geometricNormal = float3(0.0, 0.0, 1.0);
    const PrimaryHit hit = decodePrimaryHit(params.hits[pixel]);
    if (!hit.hit) {
        return false;
    }
    const GpuInstance instance = params.instances[hit.instance];
    const GpuGeometry geometry = params.geometries[instance.firstGeometry + hit.localGeometry];
    const SurfaceHit surface = reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics);
    const float3 wo = -safeNormalize(surface.position - pixelView(params, pixel).eye, float3(0.0, 0.0, -1.0));
    const bool front = dot(wo, surface.geometricNormal) > 0.0;
    const GpuMaterial material = params.materials[geometry.material];
    if (!front && !isDoubleSided(material) && (material.flags & VCPT_MATERIAL_GLASS) == 0) {
        return false;
    }
    position = surface.position;
    geometricNormal = front ? surface.geometricNormal : -surface.geometricNormal;
    return true;
}

// The reuse surface (the design notes, step 10): what the target function p̂ and the visibility rays read of
// a pixel's surface, written once by 7a and read by 7b to 7d instead of rebuilding the surface from its hit record
// (triangle, vertex attributes, material and textures) up to seven times a pixel. Three uint4 words:
//   0: the position (3 x float32) and the geometric normal (octahedral snorm16, core.Packing);
//   1: the shading and horizon normals, the terminator offset (3 x half) and, in w's bits 16 to 18, "reflects",
//      "replaced" (seen through mirrors: core.Replacement) and "glass" (RestirSurface::glass, M10 step 2);
//   2: base color and metallic (4 x unorm8), α and η (2 x half), the F82 tint and specular weight (4 x unorm8), and
//      in w's bits 1 to 15 an anisotropic lobe's across: √α_y (7 bits) and its x axis's angle (8 bits; packStretch).
// The rest is rebuilt: the ray origin, the view direction from a camera position, a shading frame from the normal
// alone (and a stretched lobe's angle) and the BSDF's view terms. p̂ needs only to be positive where the integrand is, and
// every pass evaluates it, and traces visibility, from the same quantized values, so the reuse stays consistent; the
// normals move by under 1e-4 radians. The emission seen is left out: only 7d needs it, from the full surface.
static const uint kReuseSurfaceWords = VCPT_REUSE_SURFACE_WORDS;
static const uint kReuseSurfaceReflects = 0x10000u;
static const uint kReuseSurfaceReplaced = 0x20000u;
static const uint kReuseSurfaceGlass = 0x40000u;
// Word 2's w, its lowest bit: 1 when this frame's 7a wrote the surface, 0 when the checkerboard resolve marked it
// unwritten (an inactive pixel's words are older), so temporal reuse reads only surfaces and reservoirs last frame
// wrote. Its high 16 bits hold the BSDF's normal spread (StandardBsdf's spreadNormals), unorm16.
static const uint kReuseSurfaceWritten = 1u;
static const uint kReuseSurfaceWrittenMask = 1u;

// Whether a reuse surface's word 2 w says this frame's 7a wrote the surface.
bool reuseSurfaceWritten(uint w) {
    return (w & kReuseSurfaceWrittenMask) == kReuseSurfaceWritten;
}

// Checkerboard ReSTIR (step 10; the design notes): a pixel is in this frame's active field when
// x + y + frameIndex is even, and 7a to 7d run one thread per active pixel, half of each row. Without the checkerboard
// every pixel is active. Source: NVIDIA RTXDI's checkerboard mode (structure only, decision 0030).
//
// The thread 7a to 7d's dispatch thread stands for, in column tiles (core.ThreadTiling): the dispatch covers the
// active width, half the row with the checkerboard.
uint2 restirTiledThread(RestirParams* params, uint2 thread, uint tileWidth) {
    const uint width = params.checkerboard != 0 ? (params.size.x + 1u) / 2u : params.size.x;
    return tiledThread(thread, uint2(width, params.size.y), uint2(8u), tileWidth);
}

// The pixel a thread of 7a to 7d works on, false past the image.
bool restirThreadPixel(RestirParams* params, uint2 thread, out uint2 pixel) {
    pixel = thread;
    if (params.checkerboard != 0) {
        pixel.x = 2 * thread.x + ((thread.y + params.frameIndex) & 1u);
    }
    return all(pixel < params.size);
}

// A stretched lobe's α_y and the angle of its x axis from perpendicularUnit(normal), 0 to π (a line, not a vector: the
// lobe is the same both ways), in bits 1 to 15 of a reuse surface's word 2 w; 0 for an isotropic lobe. Coarse steps (at
// most 0.7 degrees and 1 / 254 of √α), which the reuse passes all read alike.
uint packStretch(ShadingFrame frame, StandardBsdf bsdf) {
    if (!bsdf.stretched()) {
        return 0u;
    }
    const uint across = clamp(uint(round(sqrt(saturate(bsdf.alphaAcross)) * 127.0)), 1u, 127u);
    return (across << 1) | (packLineAngle(frame.normal, frame.tangent) << 8);
}

// A clear coat's weight (5 bits) and the square root of its α (8 bits; 0 for a smooth one, 1 for a smooth one whose
// reflection is separate: no rough α comes near it) in bits 19 to 31 of a reuse surface's word 1 w; 0 for none. Its normal isn't kept: a reuse surface's coat lies on the vertex normal
// (RestirSurface::horizonNormal), as it does without a normal map of its own.
uint packCoat(StandardBsdf bsdf) {
    if (!bsdf.hasCoat()) {
        return 0u;
    }
    const uint weight = clamp(uint(round(bsdf.coatWeight * 31.0)), 1u, 31u);
    const uint root = bsdf.coatSeparated() ? 1u : uint(round(sqrt(bsdf.coatAlpha) * 255.0));
    return (weight << 19) | (root << 24);
}

uint packUnorm4x8(float4 value) {
    const uint4 q = uint4(round(saturate(value) * 255.0));
    return q.x | (q.y << 8) | (q.z << 16) | (q.w << 24);
}

float4 unpackUnorm4x8(uint packed) {
    return float4(packed & 0xFFu, (packed >> 8) & 0xFFu, (packed >> 16) & 0xFFu, packed >> 24) / 255.0;
}

void storeReuseSurface(uint4* surfaces, uint pixel, RestirSurface surface, bool replaced) {
    const uint base = pixel * kReuseSurfaceWords;
    if (!surface.reflects) {
        surfaces[base + 1] = uint4(0u);
        surfaces[base + 2] = uint4(0u, 0u, 0u, kReuseSurfaceWritten);
        return;
    }
    surfaces[base] = uint4(asuint(surface.position), packNormal(surface.geometricNormal));
    surfaces[base + 1] =
        uint4(packNormal(surface.frame.normal), packNormal(surface.horizonNormal),
              packTwoHalves(surface.smoothOffset.xy),
              floatToHalf(surface.smoothOffset.z) | kReuseSurfaceReflects | (replaced ? kReuseSurfaceReplaced : 0u) |
                  (surface.glass ? kReuseSurfaceGlass : 0u) | packCoat(surface.bsdf));
    const StandardBsdf bsdf = surface.bsdf;
    surfaces[base + 2] = uint4(packUnorm4x8(float4(bsdf.baseColor, bsdf.metallic)),
                               packTwoHalves(float2(bsdf.smooth ? 0.0 : bsdf.alpha, bsdf.eta)),
                               packUnorm4x8(float4(bsdf.f82Tint, bsdf.specularWeight)),
                               kReuseSurfaceWritten | packStretch(surface.frame, bsdf) |
                                   (uint(round(saturate(bsdf.normalSpread) * 65535.0)) << 16));
}

// Another pixel's reuse surface this frame, seen from its eye. Its word says whether it's replaced, so only those pay for
// a neighbor's hit record, a cold read for a single bit.
RestirSurface loadNeighborSurface(RestirParams* params, uint pixel) {
    const bool replaced = (params.surfaces[pixel * kReuseSurfaceWords + 1].w & kReuseSurfaceReplaced) != 0;
    return loadReuseSurface(params, params.surfaces, pixel,
                            replaced ? pixelView(params, pixel).eye : cameraPositionOf(params.viewToWorld));
}

// A pixel's reuse surface, seen from `cameraPosition`: the pixel's eye (pixelView: this frame's camera, or its virtual
// eye through mirrors) for this frame's surfaces, previousEye for last frame's.
RestirSurface loadReuseSurface(RestirParams* params, uint4* surfaces, uint pixel, float3 cameraPosition) {
    const uint base = pixel * kReuseSurfaceWords;
    RestirSurface result;
    result.emission = float3(0.0);
    result.receiveOnly = false; // a primary surface: the camera sees it (decision 0127)
    result.normalShare = 1.0;   // not stored: only the filter guide's writer reads it, off the surface it builds
    const uint4 normals = surfaces[base + 1];
    result.reflects = (normals.w & kReuseSurfaceReflects) != 0;
    result.hasLayers = false;
    // Glass's flag alone: its `bsdf` below is the white conductor ReSTIR DI resamples with (buildSurface), and the
    // passes that read reuse surfaces only leave glass out of GI's reuse.
    result.glass = (normals.w & kReuseSurfaceGlass) != 0;
    result.glassOutside = true;
    result.glassPlane = 0;
    result.glassRoughness = 0.0;
    result.glassIor = 1.0;
    result.glassMaterial = 0;
    if (!result.reflects) {
        return result;
    }
    const uint4 point = surfaces[base];
    const uint4 material = surfaces[base + 2];
    // packStretch's bits and packCoat's.
    result.hasLayers = ((material.w & 0xFFFEu) | (normals.w >> 19)) != 0u;
    result.position = asfloat(point.xyz);
    result.geometricNormal = unpackNormal(point.w);
    result.rayOrigin = offsetRayOrigin(result.position, result.geometricNormal);
    result.smoothOffset = float3(unpackTwoHalves(normals.z), halfToFloat(normals.w));
    result.terminatorCutoff = params.terminatorCutoff;
    result.horizonNormal = unpackNormal(normals.y);
    const float3 normal = unpackNormal(normals.x);
    float3 tangent = perpendicularUnit(normal);
    const uint stretch = kSceneLayers ? (material.w >> 1) & 0x7FFFu : 0u;
    if (stretch != 0u) {
        tangent = unpackLineAngle(normal, stretch >> 7);
    }
    result.frame = shadingFrame(normal, tangent);
    result.woLocal = result.frame.toLocal(safeNormalize(cameraPosition - result.position, normal));
    const float4 colorMetal = unpackUnorm4x8(material.x);
    const float4 tintWeight = unpackUnorm4x8(material.z);
    StandardBsdf bsdf;
    bsdf.baseColor = colorMetal.xyz;
    bsdf.metallic = colorMetal.w;
    const float2 alphaEta = unpackTwoHalves(material.y);
    bsdf.smooth = alphaEta.x < kSmoothAlpha; // stored as 0 (storeReuseSurface)
    bsdf.alpha = max(alphaEta.x, kMinAlpha);
    const float acrossRoot = float(stretch & 0x7Fu) / 127.0;
    bsdf.alphaAcross = stretch != 0u ? clamp(acrossRoot * acrossRoot, kMinAlpha, bsdf.alpha) : bsdf.alpha;
    bsdf.eta = alphaEta.y;
    bsdf.specularWeight = tintWeight.w;
    bsdf.f82Tint = tintWeight.xyz;
    bsdf.bits = 0; // no validation bits; a reuse surface keeps no sheen (its target function is the BSDF below it)
    bsdf.coatWeight = kSceneLayers ? float((normals.w >> 19) & 31u) / 31.0 : 0.0;
    const uint coatWord = normals.w >> 24;
    const float coatRoot = float(coatWord) / 255.0;
    bsdf.coatAlpha = coatWord == 1u ? kCoatSeparate : coatRoot * coatRoot;
    bsdf.coatNormal = float3(0.0, 0.0, 1.0);
    if (bsdf.hasCoat()) {
        const float3 wo = safeNormalize(cameraPosition - result.position, normal);
        bsdf.coatNormal =
            result.frame.toLocal(adaptShadingNormal(result.horizonNormal, result.geometricNormal, wo));
    }
    bsdf.normalSpread = float(material.w >> 16) / 65535.0; // exactly 0 where nothing spread
    bsdf.tables = params.tables;
    result.bsdf = bsdf;
    result.view = bsdf.outgoing(result.woLocal);
    return result;
}

// What the denoiser's spatial filter (passes.SpatialFilter) reads of a pixel for its edge stops, 16 bytes a pixel so its
// 25 taps an iteration stay cheap (the reuse surface's 48 bytes a tap made each iteration 8.1 ms at 1440p): the
// position relative to the camera (3 halves: rounding stays under 0.1% of the view distance, a tenth of the plane
// test's tolerance), the roughness (a half, negative for a pixel that doesn't reflect), and the geometric and shading
// normals (octahedral snorm16, core.Packing). passes.TemporalAccumulation writes it from the surface it builds.
struct FilterGuide {
    bool reflects;
    bool replaced; // seen through mirrors (primary surface replacement): neighbors not seen alike are another view
    bool receiveOnly; // VCPT_MATERIAL_RECEIVE_ONLY: lit by light-only emitters no neighbor of another kind receives
    float3 position; // relative to the camera
    float3 geometricNormal;
    float3 normal;
    float normalShare; // RestirSurface's, in thirds
    float alpha;
};

// Positions stay in world space relative to the camera, through mirrors too: within one mirror every pixel's
// position, normals and irradiance vectors share the mirror's unfolding, so the stops compare them as they are. Pixels
// on either side of a mirror's edge can't be told apart that way (a floor seen directly and in a mirror share a
// plane), so the replaced flag rides in the geometric normal's lowest bit (an octahedral step of 1 / 65535). A
// receive-only surface (decision 0127, the troffers' models) is lit by light-only emitters that no other surface
// receives, so its light is a step the plane test can't see (a fixture flush with the ceiling): its flag rides in the
// second octahedral coordinate's lowest bit, and the filter's stops keep the two kinds apart (decision 0151). The share
// of the footprint a normal map is filtered over (decision 0244) rides in the shading normal's two lowest bits.
uint4 packFilterGuide(RestirSurface surface, float3 cameraPosition, bool replaced) {
    if (!surface.reflects) {
        return uint4(0u, floatToHalf(-1.0) << 16, 0u, 0u);
    }
    const float3 relative = surface.position - cameraPosition;
    const uint share = uint(round(3.0 * surface.normalShare));
    return uint4(packTwoHalves(relative.xy), floatToHalf(relative.z) | (floatToHalf(surface.bsdf.meanAlpha()) << 16),
                 (packNormal(surface.geometricNormal) & ~0x10001u) | (replaced ? 1u : 0u) |
                     (surface.receiveOnly ? 0x10000u : 0u),
                 (packNormal(surface.frame.normal) & ~0x10001u) | (share & 1u) | ((share >> 1) << 16));
}

FilterGuide unpackFilterGuide(uint4 packed) {
    FilterGuide guide;
    const float2 zAlpha = unpackTwoHalves(packed.y);
    guide.alpha = zAlpha.y;
    guide.reflects = guide.alpha >= 0.0;
    guide.position = float3(unpackTwoHalves(packed.x), zAlpha.x);
    guide.geometricNormal = unpackNormal(packed.z);
    guide.replaced = guide.reflects && (packed.z & 1u) != 0;
    guide.receiveOnly = guide.reflects && (packed.z & 0x10000u) != 0;
    guide.normal = unpackNormal(packed.w);
    guide.normalShare = float((packed.w & 1u) | ((packed.w >> 15) & 2u)) / 3.0;
    return guide;
}

// How much of a tap's specular light the center's lobe would have gathered itself (decision 0122): the tap's
// reflection, taken along its mirror direction to the specular hit distance, seen from the center's point, weighed
// by the center's GGX distribution of normals at that half vector over the distribution's peak, α narrowed by
// `lobe`. A mirror's neighbors show other points of the reflected image and fall outside its lobe within a pixel or
// two; a rough lobe covers many pixels' reflections; a short hit distance (a contact reflection) turns a small step
// along the surface into a large angle, so contacts stay sharp; and on a curved surface the taps' own normals turn
// their reflections away. The kernel's size isn't derived from any of this: the à-trous taps stay where they are,
// and each counts by this weight. The tangent comes from a cross product, since a float cosine can't resolve a
// near-mirror's angles. Positions are relative to the camera, so the view directions are theirs, negated.
// Sources: Stachowiak and Uludag, "Stochastic Screen-Space Reflections", SIGGRAPH 2015 Advances in Real-Time
// Rendering (a neighbor's reflected hit weighed by the center's BRDF); Tokuyoshi, "Specular Lobe-Aware Filtering
// and Upsampling for Interactive Indirect Illumination", CGF 34(6), 2015 (a bilateral weight from the lobes
// themselves instead of separate normal and roughness stops); the distribution: Walter, Marschner, Li and Torrance,
// "Microfacet Models for Refraction through Rough Surfaces", EGSR 2007.
float specularLobeWeight(FilterGuide center, float3 centerView, float hitDistance, float lobeAlpha2,
                         FilterGuide other) {
    const float3 otherView = -normalize(other.position);
    const float3 mirrored = 2.0 * dot(other.normal, otherView) * other.normal - otherView;
    const float3 toReflection = normalize(other.position + mirrored * hitDistance - center.position);
    const float3 halfVector = centerView + toReflection; // its length cancels in the tangent
    const float cosine = dot(center.normal, halfVector);
    if (!(cosine > 0.0)) {
        return 0.0;
    }
    const float3 sine = cross(center.normal, halfVector);
    const float tangent2 = dot(sine, sine) / (cosine * cosine);
    const float ratio = lobeAlpha2 / (lobeAlpha2 + tangent2);
    return ratio * ratio;
}

// --- The spatial filter's step 0 (passes.SpatialFilter's prepare), shared with 10b (decision 0113) ---
// Where neither of a pixel's histories is short enough for the history fix, step 0 only copies them with this frame's
// variance, values 10b has just computed, so 10b writes step 0's output itself and step 0 skips the pixel. Elsewhere
// 10b leaves a negative variance in the diffuse image and this frame's variance in its color, and step 0 runs whole:
// the history fix may replace the histories.
// The filter's images are half floats: values and variances past the largest finite one are clamped to it (plan:
// Pre-exposure, "Precision rules"). The filter only blends and reads them as guides, so a half's rounding (under
// 0.05%) doesn't accumulate as a history's would (decision 0061).
static const float kFilterHalfMax = 65504.0;
// The diffuse image's variance where step 0 runs whole.
static const float kFilterPrepareMarker = -1.0;

// Whether step 0 has work of its own at a pixel with these history lengths.
bool filterPrepareRuns(GpuDenoise denoise, float diffuseLength, float specularLength) {
    const float threshold = float(denoise.historyFixFrames);
    return diffuseLength < threshold || specularLength < threshold;
}

// Past its cap (still-scene accumulation) a history is the mean of more frames than the filter was tuned for: the
// luminance stop's variance shrinks by cap / n, so the blur fades as the still view converges. Under
// kShortHistoryFrames the stop widens by that many frames over the history's length: the stop compares histories, and
// a mean of so few frames is about as noisy as one frame (decision 0248). `alpha` is the guide's roughness.
static const float kShortHistoryFrames = 4.0;
float2 filterCappedVariance(GpuDenoise denoise, float2 variance, float diffuseLength, float specularLength,
                            float alpha) {
    const float diffuseCap = float(denoise.diffuseHistory);
    const float specularCap =
        lerp(float(denoise.specularHistoryMin), float(denoise.specularHistoryMax), roughnessRamp(alpha));
    variance.x *= diffuseLength > diffuseCap ? diffuseCap / diffuseLength : 1.0;
    variance.y *= specularLength > specularCap ? specularCap / specularLength : 1.0;
    const float2 widening = max(kShortHistoryFrames / max(float2(diffuseLength, specularLength), float2(1.0)), float2(1.0));
    return variance * widening * widening;
}

// Step 0's output at a pixel: each signal's light with its variance, and the irradiance vector with normal detail.
void writeFilterInput(GpuDenoise denoise, uint2 pixel, float3 diffuse, float3 specular, float2 variance,
                      bool normalDetail, float3 direction) {
    gStorageImages[denoise.filterDiffuse0][pixel] = min(float4(diffuse, variance.x), float4(kFilterHalfMax));
    gStorageImages[denoise.filterSpecular0][pixel] = min(float4(specular, variance.y), float4(kFilterHalfMax));
    if (normalDetail) {
        gStorageImages[denoise.filterDirection0][pixel] = float4(clamp(direction, -kFilterHalfMax, kFilterHalfMax), 0.0);
    }
}

// Normal-map detail through the denoiser (decision 0091; the design notes). The cosine floor
// of a sample's irradiance vector: below it, a grazing sample would steer the vector far for little light.
static const float kIrradianceCosineFloor = 0.05;

// How bright the denoiser takes a signal to be, in its firefly clamps, its statistics, and its filter's stops: the mean
// of the channels, not their luminance (decision 0239). A path through dispersive glass carries one wavelength, drawn by
// the summed response of the channels, so its weights have one sum at every wavelength while their luminance varies
// sevenfold: clamped by luminance, green and red samples were cut, blue ones passed, and white caustics came out purple.
float signalLevel(float3 light) {
    return dot(light, float3(1.0 / 3.0));
}

// The luminance irradiance vector b of demodulated diffuse light `light` that arrived along the unit `direction` at a
// surface lit with shading normal `normal`: b . normal is the light's luminance wherever the cosine is above the floor,
// and b adds over samples as the light does, so a sum of vectors evaluates the summed light at any normal.
// Source: Arvo, "The Irradiance Jacobian for Partially Occluded Polyhedral Sources", SIGGRAPH 1994 (irradiance as a
// vector's dot product with the normal, linear in the light).
float3 irradianceVector(float3 light, float3 direction, float3 normal) {
    const float luminance = dot(light, float3(0.2126, 0.7152, 0.0722));
    if (!(luminance > 0.0) || !all(isfinite(direction))) {
        return float3(0.0);
    }
    return direction * (luminance / max(dot(direction, normal), kIrradianceCosineFloor));
}

// The share of a filter tap's diffuse light that reaches the center's shading normal, by the tap's irradiance vector:
// (b . n_center) / (b . n_tap), clamped to [0, limit]. 1 where the tap's normal sees too little of b to divide by, so
// taps without light, or without a vector, count as they would without normal detail. On a flat surface without a
// normal map every ratio is exactly 1: the ratio is computed as 1 + (b . (n_center - n_tap)) / (b . n_tap), whose
// difference is exactly zero for equal normals. The plain quotient isn't: the GPU's division (a reciprocal) and the
// two dot products' separate rounding give 1 +- an ulp or two, which a tap much brighter than the center scales up
// (decision 0149: 4.2e-4 at one Cornell box pixel with the half-precision direction history, 1.1e-7 in fp32).
// Source: NVIDIA NRD's SH denoisers (structure only, decision 0030: the light filtered with its direction and evaluated
// at each pixel's normal after the blur); the irradiance vector's linearity makes the ratio exact for one sample.
float normalDetailRatio(float3 b, float3 tapNormal, float3 centerNormal, float limit) {
    const float atTap = dot(b, tapNormal);
    if (!(atTap > 0.0) || !(atTap * atTap > 1e-8 * dot(b, b))) { // atTap > 1e-4 |b|, without the square root
        return 1.0;
    }
    return clamp(1.0 + dot(b, centerNormal - tapNormal) / atTap, 0.0, limit);
}

// An emitter's triangle as it was last frame (plan: Moving lights, "Emitter records from the previous frame"): its
// corners in last frame's pose (core.Reprojection's previousTriangle, then its piece's, as loadEmitter takes them) and
// last frame's light group multiplier; the material's emission doesn't change. `emitter` is in this frame's indices.
EmitterTriangle previousEmitter(RestirParams* params, uint emitter) {
    EmitterTriangle triangle = restirEmitter(params, emitter);
    const GpuEmitter record = params.emitters[emitter];
    const GpuInstance instance = params.instances[record.instance];
    const GpuGeometry geometry = params.geometries[record.geometry];
    previousTriangle(geometry, instance.previousObjectToWorld, record.primitive, triangle.p0, triangle.p1, triangle.p2);
    emitterPiecePositions(emitterDivisions(geometry), record.flags, triangle.p0, triangle.p1, triangle.p2);
    const float3 edgeCross = cross(triangle.p1 - triangle.p0, triangle.p2 - triangle.p0);
    triangle.area = 0.5 * length(edgeCross);
    triangle.normal = safeNormalize(edgeCross, float3(0.0, 0.0, 1.0));
    triangle.groupMultiplier = params.previousLightGroups[instance.lightGroup].multiplier;
    return triangle;
}

// Last frame's reservoir in this frame's emitter indices, its sample dropped (keeping M, as a reservoir whose sample was
// occluded) if its emitter's package left: that light is gone, so the sample would contribute nothing anyway.
//
// A light group's change leaves the history alone. Dropping or emptying the reservoirs whose sample came from the
// changed group (the plan's first design) biases the image, measured by the lag tests (decision 0039): emptying them,
// M included, gives their candidates MIS weight 1 where every other pixel's get M_c / (M_c + M_h), and switching a
// group off left the image 48% too bright for the history cap's 20 frames; dropping only the sample loses what a
// dimmed light's sample still contributes, and a flickering group came out 25 to 48% too dark. Any change to the
// history that depends on which sample it holds breaks the weights' sum; the history's target at last frame's surface
// already uses last frame's multipliers (previousEmitter), which is all an unbiased combination needs.
Reservoir translateHistory(RestirParams* params, Reservoir history) {
    if (!history.valid) {
        return history;
    }
    uint emitter = history.emitter;
    if (params.emitterRemapCount != 0) {
        emitter = emitter < params.emitterRemapCount ? params.emitterRemap[emitter] : VCPT_REMOVED_INDEX;
    }
    if (emitter >= params.emitterCount) {
        dropSample(history);
        return history;
    }
    history.emitter = emitter;
    return history;
}

// The ratio of an emitter's area this frame to last frame's: how a density in last frame's area measure on it converts
// to this frame's (1 for rigid motion).
float areaRatio(EmitterTriangle now, EmitterTriangle before) {
    return before.area > 0.0 ? now.area / before.area : 0.0;
}

// A light sample y = (emitter, barycentrics) seen from the surface: its unshadowed contribution in area measure, f(wi,
// wo) cos θi L_e(y → x) |cos θy| / ‖x − y‖², by lobe, and the target function p̂, the luminance of their sum (plan:
// pass 7, "the unshadowed contribution as the target function"). With `exact` false (resampling), f is
// StandardBsdf::evalLobesApproximate: the target needn't be f, only positive wherever f is, and the approximation saves
// the incoming direction's table lookups, which set the candidates pass's register count (128 against 96 with them
// gone; at 1440p in a GPU trace, 6.9 against 6.1 ms) at no measurable cost in noise (decision 0032). With `exact` true
// (shading), f is the BSDF itself. Every pass that evaluates p̂ (the candidates now, temporal and spatial reuse later)
// must resample with `exact` false. L_e through emitterRadiance: mip 0, the light group and the emission profile
// (invariants 5 and 8). Zero below the surface's horizon: the geometric surface, as the reference rejects those light
// samples, or with the terminator offset the vertex normal's, since the shadow ray from the offset point guards
// against leaks (decision 0028).
struct LightContribution {
    float3 diffuse;
    float3 specular;
    float targetPdf;
    float3 point;
    float3 direction;   // unit, from the surface toward the point
    float distanceSquared;
    float3 lightNormal; // the triangle's normal on the side facing the surface
    float3 wiLocal;
    bool valid;     // p̂ is finite and positive
    bool lightOnly; // its emitter is light-only (decision 0100): no BSDF ray finds it
};

LightContribution evaluateLightSample(RestirSurface surface, EmitterTriangle triangle, float2 barycentrics,
                                      bool exact) {
    LightContribution result;
    result.diffuse = float3(0.0);
    result.specular = float3(0.0);
    result.targetPdf = 0.0;
    result.valid = false;
    result.lightOnly = triangle.lightOnly;
    const float3 weights = float3(1.0 - barycentrics.x - barycentrics.y, barycentrics.x, barycentrics.y);
    result.point = weights.x * triangle.p0 + weights.y * triangle.p1 + weights.z * triangle.p2;
    result.lightNormal =
        dot(triangle.normal, surface.position - result.point) > 0.0 ? triangle.normal : -triangle.normal;
    const float3 toLight = result.point - surface.position;
    const float distanceSquared = dot(toLight, toLight);
    result.distanceSquared = distanceSquared;
    result.direction = toLight * rsqrt(max(distanceSquared, 1e-30));
    result.wiLocal = surface.frame.toLocal(result.direction);
    if (!(distanceSquared > 0.0) || dot(result.direction, surface.horizonNormal) <= 0.0) {
        return result;
    }
    const BsdfLobes lobes = exact ? surface.bsdf.evalLobes(result.wiLocal, surface.view)
                                  : surface.bsdf.evalLobesApproximate(result.wiLocal, surface.view);
    const float3 radiance = emitterRadiance(triangle, weights, surface.position, result.point);
    const float geometry = result.wiLocal.z * abs(dot(triangle.normal, result.direction)) / distanceSquared;
    result.diffuse = lobes.diffuse * radiance * geometry;
    result.specular = lobes.specular * radiance * geometry;
    result.targetPdf = luminance(result.diffuse + result.specular);
    result.valid = result.targetPdf > 0.0 && isfinite(result.targetPdf) && all(isfinite(result.diffuse)) &&
                   all(isfinite(result.specular));
    return result;
}

// evaluateLightSample's exact contribution at the camera's hit on glass (M10 step 2, stage 3 part 2), with f the glass's
// own reflection, RoughGlass::eval, in place of the white conductor ReSTIR DI resamples with (buildSurface), all of it
// specular. Light from the transmission side is never DI's (the horizon test): a closed glass body blocks it.
// Source: the reference's glass vertex (passes.Reference, decision 0170).
LightContribution evaluateGlassLight(RestirParams* params, RestirSurface surface, EmitterTriangle triangle,
                                     float2 barycentrics) {
    LightContribution result;
    result.diffuse = float3(0.0);
    result.specular = float3(0.0);
    result.targetPdf = 0.0;
    result.valid = false;
    result.lightOnly = triangle.lightOnly;
    const float3 weights = float3(1.0 - barycentrics.x - barycentrics.y, barycentrics.x, barycentrics.y);
    result.point = weights.x * triangle.p0 + weights.y * triangle.p1 + weights.z * triangle.p2;
    result.lightNormal =
        dot(triangle.normal, surface.position - result.point) > 0.0 ? triangle.normal : -triangle.normal;
    const float3 toLight = result.point - surface.position;
    const float distanceSquared = dot(toLight, toLight);
    result.distanceSquared = distanceSquared;
    result.direction = toLight * rsqrt(max(distanceSquared, 1e-30));
    result.wiLocal = surface.frame.toLocal(result.direction);
    if (!(distanceSquared > 0.0) || dot(result.direction, surface.horizonNormal) <= 0.0) {
        return result;
    }
    const float f = surfaceGlass(params, surface).eval(result.wiLocal, surface.woLocal);
    const float3 radiance = emitterRadiance(triangle, weights, surface.position, result.point);
    const float geometry = abs(result.wiLocal.z) * abs(dot(triangle.normal, result.direction)) / distanceSquared;
    result.specular = f * radiance * geometry;
    result.targetPdf = luminance(result.specular);
    result.valid = result.targetPdf > 0.0 && isfinite(result.targetPdf) && all(isfinite(result.specular));
    return result;
}

// A light sample's target in solid angle measure at the surface, p̂_ω = p̂_A ‖x − y‖² / |cos θ_x| (invariant 2's
// relation used the other way): what a chain over directions compares (passes.RestirShade's mutations).
float solidAngleTarget(LightContribution contribution) {
    const float cosine = abs(dot(contribution.lightNormal, contribution.direction));
    return cosine > 0.0 ? contribution.targetPdf * contribution.distanceSquared / cosine : 0.0;
}

// The light strategy's density of the point on an emitter chosen with probability `pmf`, in area measure: the point
// density sampleEmitter used (by solid angle or by area), times the selection, converted (plan: ReSTIR sample measure).
// `solidAngle` is the triangle's from the surface (triangleSolidAngle), when the caller has it already.
float lightAreaPdf(RestirSurface surface, EmitterTriangle triangle, float pmf, float3 point, uint triangleSampling,
                   float solidAngle) {
    return solidAngleToAreaPdf(emitterPdf(triangle, pmf, surface.position, point, triangleSampling, solidAngle),
                               surface.position, point, triangle.normal);
}

float lightAreaPdf(RestirSurface surface, EmitterTriangle triangle, float pmf, float3 point, uint triangleSampling) {
    return solidAngleToAreaPdf(emitterPdf(triangle, pmf, surface.position, point, triangleSampling), surface.position,
                               point, triangle.normal);
}

// The share of the terminator offset a ray from the surface in `direction` (unit) takes (core.Scene's
// terminatorOffsetAmount): nonzero only where the offset moves the origin, near and below the triangle's horizon.
float terminatorOffsetAmount(RestirSurface surface, float3 direction) {
    if (all(surface.smoothOffset == float3(0.0))) {
        return 0.0; // off, or a flat or concave spot: the origin is the same for every direction
    }
    return terminatorOffsetAmount(surface.horizonNormal, surface.geometricNormal, direction, surface.terminatorCutoff);
}

// Where a shadow ray in `direction` leaves the surface: off the point its share of the terminator offset reaches.
float3 shadowRayOrigin(RestirSurface surface, float3 direction) {
    const float amount = terminatorOffsetAmount(surface, direction);
    return amount > 0.0 ? offsetRayOrigin(surface.position + amount * surface.smoothOffset, surface.geometricNormal)
                        : surface.rayOrigin;
}

// The BSDF strategy's density of the point, in area measure: the BSDF's solid-angle density for its direction,
// converted. The strategy covers only the directions the candidate's ray leaves from the plain ray origin: above the
// geometric surface (below it nothing is traced), and where the terminator offset doesn't move the origin. Where the
// offset moves it, the origin depends on the direction and the simple density no longer holds, so those light
// samples, a sliver near the horizon, are the light strategy's alone and MIS stays exact. With the offset off, that
// leaves the geometric rule alone.
// A light-only emitter's point has none (decision 0100): no ray hits it, so its light samples take MIS weight 1,
// unless `findsLightOnly`: a path vertex whose BSDF ray looks for light-only emitters too (decision 0126).
float bsdfAreaPdf(RestirSurface surface, LightContribution contribution, bool findsLightOnly = false) {
    if (contribution.lightOnly && !findsLightOnly) {
        return 0.0;
    }
    const float3 direction = safeNormalize(contribution.point - surface.rayOrigin, contribution.direction);
    if (dot(direction, surface.geometricNormal) <= 0.0 || terminatorOffsetAmount(surface, direction) > 0.0) {
        return 0.0;
    }
    return solidAngleToAreaPdf(surface.bsdf.pdf(surface.frame.toLocal(direction), surface.view), surface.rayOrigin,
                               contribution.point, contribution.lightNormal);
}

// Whether a light point is visible from the surface: the shadow ray from the origin for its direction
// (shadowRayOrigin) to the point offset off the emitter on the surface's side (`lightNormal`), so the emitter can't
// block itself (as the reference's light rays).
bool lightVisible(SceneTables scene, RestirSurface surface, float3 point, float3 lightNormal, uint seed) {
    const float3 direction = safeNormalize(point - surface.position, surface.geometricNormal);
    return segmentVisible(scene, shadowRayOrigin(surface, direction), offsetRayOrigin(point, lightNormal), kMipZero,
                          seed);
}

// The light the same shadow ray lets through, with the chance a path ray passes its panes (core.Trace's segmentLight):
// 0 or 1 without thin glass. Where a sample turns into light; reuse decisions keep lightVisible (M10 step 3, part 1).
SegmentTransmittance lightTransmittance(SceneTables scene, RestirSurface surface, float3 point, float3 lightNormal,
                                        uint seed) {
    const float3 direction = safeNormalize(point - surface.position, surface.geometricNormal);
    return segmentLight(scene, shadowRayOrigin(surface, direction), offsetRayOrigin(point, lightNormal), kMipZero, seed);
}

// The same for the point at `barycentrics` on an emitter's triangle, the normal taken on the side facing the surface.
bool lightVisible(SceneTables scene, RestirSurface surface, EmitterTriangle triangle, float2 barycentrics, uint seed) {
    const float3 point = (1.0 - barycentrics.x - barycentrics.y) * triangle.p0 + barycentrics.x * triangle.p1 +
                         barycentrics.y * triangle.p2;
    const float3 lightNormal =
        dot(triangle.normal, surface.position - point) > 0.0 ? triangle.normal : -triangle.normal;
    return lightVisible(scene, surface, point, lightNormal, seed);
}

// The light-only emitters the surface's smooth clear coat mirrors toward the viewer (decision 0255), whether or not
// separateCoat took the coat out: 0 without one. Neither a light sample nor a ray that takes the coat finds them, so
// this mirror ray owns them wherever the camera sees the coat sharply (invariant 1), and only there: elsewhere the
// light would be rare bright hits of rough surfaces on a coat.
float3 coatLightOnly(RestirParams* params, SceneTables scene, RestirSurface surface, uint seed) {
    if (!kSceneLayers || params.emitterCount == 0 || !surface.reflects || surface.glass || !surface.bsdf.coatSmooth()) {
        return float3(0.0);
    }
    float3 local;
    const float reflectance = surface.bsdf.coatMirror(surface.view, local);
    const float3 toward = surface.frame.toWorld(local);
    if (!(reflectance > 0.0) || !(dot(toward, surface.geometricNormal) > 0.0)) {
        return float3(0.0);
    }
    return reflectance * lightOnlyMirrored(scene, params.lightGroups, surface.rayOrigin, toward,
                                           restirRaySeed(seed, params.frameIndex, kShadowSegment));
}
