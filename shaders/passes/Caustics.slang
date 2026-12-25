// Caustics at the camera's hit by manifold next event estimation (M10 step 2, caustics option (a);
// the design notes, "Caustics, option (a)"). One light sample a pixel, drawn as next event
// estimation draws it; where the straight segment from the surface to it enters and leaves one smooth glass object, the
// two crossings are walked along the specular manifold (Newton's method on the generalized half vectors) until both
// faces obey Snell's law, and the refracted path's light is the sample's. passes.RestirShade's caustic variant adds it
// to ReSTIR DI's light, MIS-weighted against the indirect path's BSDF rays that find the same light through the same
// faces (passes.Indirect's caustic variant; invariant 1).
// The walk itself is core.Manifold's.
//
// Source: Hanika, Droske and Fascione, "Manifold Next Event Estimation", Computer Graphics Forum 34(4), 2015.

import bsdf.Fresnel;
import bsdf.Ggx;
import bsdf.StandardBsdf;
import core.Bindless;
import core.Hash;
import core.Lights;
import core.Manifold;
import core.RayOffset;
import core.Reservoir;
import core.Scene;
import core.Spectral;
import core.ThreadTiling;
import core.Trace;
import passes.RestirCommon;

#include "shared/Scene.h"

// The sample's decisions: its Sobol group, and the ray segments of its visibility rays' hashed alpha decisions.
static const uint kCausticGroup = 320;
static const uint kCausticSegment = 192;

// The light strategy's density for the light point, in area measure (invariant 2): the light BVH's choice from the
// surface (chooseEmitter, no light guide) and the triangle's point sampling, as causticLight draws them.
float causticLightPdf(RestirParams* params, float3 x, float3 horizonNormal, uint emitter, EmitterTriangle triangle,
                      float3 y) {
    const float pmf = chosenEmitterPmf(lightSelection(params), x, horizonNormal, emitter);
    return solidAngleToAreaPdf(emitterPdf(triangle, pmf, x, y, kPathTriangleSampling), x, y, triangle.normal);
}

// The caustic light one sample brings the surface, by lobe, and the direction it arrives from.
struct CausticLight {
    float3 diffuse;
    float3 specular;
    float3 direction;
    bool lightOnly; // from a light-only emitter (decision 0100)
    bool valid;
};

CausticLight noCausticLight() {
    CausticLight light;
    light.diffuse = float3(0.0);
    light.specular = float3(0.0);
    light.direction = float3(0.0, 0.0, 1.0);
    light.lightOnly = false;
    light.valid = false;
    return light;
}

// The light point one manifold sample takes from the camera's surface: drawn as causticLight draws it (the light BVH's
// choice and the triangle's point), the same in ReSTIR shade's listing and in the walk, from the same noise.
struct CausticSample {
    uint emitter;
    EmitterTriangle triangle;
    float3 weights; // the point's barycentrics on the triangle's corners
    float3 point;
    float pdf; // in area measure (invariant 2)
    bool valid;
};

// Whether a manifold sample runs at the receiver x: within (1 + causticReach) radii of some glass instance's bounding
// sphere (decision 0182). Picking the sample's light from the light tree costs every pixel of a scene with glass,
// wherever the glass is (2.9 ms at 1440p in the Backrooms' starting room, two rooms from it); outside the reach the
// paths' BSDF rays take that light at full weight (causticPathWeight), as with manifold samples off. Light-only emitters'
// light through glass, which only the manifold sample finds (decision 0175), is left out there: the reach's bias.
bool causticReachable(RestirParams* params, float3 x) {
    if (params.causticReach <= 0.0 || params.glassSpheres == nullptr) {
        return true;
    }
    const float scale = 1.0 + params.causticReach;
    for (uint i = 0; i < params.glassSphereCount; ++i) {
        const float4 sphere = params.glassSpheres[i];
        const float3 offset = x - sphere.xyz;
        const float reach = sphere.w * scale;
        if (dot(offset, offset) <= reach * reach) {
            return true;
        }
    }
    return false;
}

CausticSample causticSample(RestirParams* params, RestirSurface surface, uint2 pixel, uint pixelSeed,
                            uint group = kCausticGroup) {
    CausticSample result;
    result.valid = false;
    result.emitter = VCPT_NO_EMITTER;
    result.weights = float3(1.0, 0.0, 0.0);
    result.point = float3(0.0);
    result.pdf = 0.0;
    if (params.emitterCount == 0 || !surface.reflects || surface.glass || !causticReachable(params, surface.position)) {
        return result;
    }
    const float3 u = restirNoise3(params, pixelSeed, pixel, group, params.frameIndex);
    const EmitterChoice choice = chooseEmitter(lightSelection(params), surface.position, surface.horizonNormal, u.x);
    if (!(choice.pmf > 0.0)) {
        return result;
    }
    result.emitter = choice.emitter;
    result.triangle = restirEmitter(params, choice.emitter);
    if (result.triangle.lightOnly && params.causticLightOnly == 0) {
        return result;
    }
    const LightSample sample =
        sampleEmitterPoint(result.triangle, choice.pmf, surface.position, u.yz, kPathTriangleSampling);
    if (!sample.valid) {
        return result;
    }
    result.weights = sample.weights;
    result.point = sample.point;
    result.pdf = lightAreaPdf(surface, result.triangle, choice.pmf, sample.point, kPathTriangleSampling,
                              sample.solidAngle);
    result.valid = result.pdf > 0.0 && isfinite(result.pdf);
    return result;
}

// Whether a pixel's manifold sample has a seed to walk: its straight segment to the light point crosses exactly two
// smooth glass faces of one object (manifoldSeed). ReSTIR shade lists the pixels that do for the walk's own pass.
bool causticSeeded(RestirParams* params, RestirSurface surface, uint2 pixel, uint pixelSeed) {
    const CausticSample sample = causticSample(params, surface, pixel, pixelSeed);
    ManifoldPath path;
    return sample.valid && manifoldSeed(sceneTables(params), surface.rayOrigin, sample.point, path);
}

// One manifold next event estimation sample at the camera's surface: f(x, ω_1) cos θ_x · Π (1 − F_i)(η_x / η_y)² ·
// L_e(y) · |dω_x / dA_y| / p_A(y), MIS-weighted by the power heuristic against the BSDF paths that find the same light
// through the same faces (causticPathWeight), both densities over the light's area: p_L, and the BSDF strategy's
// p_B = p_ω(ω_1) Π (1 − F_i) |dω_x / dA_y| (its direction at the surface, its refraction at each face, carried onto the
// light by the generalized geometry term). Both strategies make the same specular chain, so its faces' deltas are
// common to both and the densities compare on the light's area. Without an indirect path (RestirParams::causticMnee 1)
// the light strategy is alone. Empty where manifoldPathTo has no path, and where the converged path is blocked.
// Source: Veach and Guibas 1995 (the power heuristic); Hanika et al. 2015, §3 (MNEE within MIS).
// `group`: the sample's noise (kCausticGroup at the camera's hit; training's vertices take their own). Through
// dispersive glass the walk follows a wavelength of its own (decision 0201), drawn as the paths draw theirs and weighted
// by its response over its density; a path's MIS weight walks at its own wavelength, so for each wavelength the two
// strategies share the light as they do without dispersion. `training`: a cache training vertex, whose chain twin draws
// wavelengths by VCPT_DISPERSION_TRAINING (decision 0205), not by the camera paths' rule (surfaceDisperses), so the
// sample does too and the pair's MIS weights walk at the same index of refraction.
CausticLight causticLight(RestirParams* params, RestirSurface surface, uint2 pixel, uint pixelSeed,
                          uint group = kCausticGroup, bool training = false) {
    CausticLight result = noCausticLight();
    const CausticSample sample = causticSample(params, surface, pixel, pixelSeed, group);
    if (!sample.valid) {
        return result;
    }
    const float3 y = sample.point;
    float wavelengthPdf = 1.0;
    const bool disperses =
        training ? (params.dispersionFlags & kDispersionTraining) != 0 : surfaceDisperses(params, surface);
    const float wavelength =
        disperses ? sampleResponseWavelength(
                        restirNoise3(params, pixelSeed, pixel, group + 512, params.frameIndex).x, wavelengthPdf) // past every group
                  : -1.0; // n_d, as the paths without it
    const ManifoldTransport transport = manifoldTransport(
        sceneTables(params), surface.position, surface.rayOrigin, surface.geometricNormal, y, sample.triangle.normal,
        uint3(restirRaySeed(pixelSeed, params.frameIndex, kCausticSegment),
              restirRaySeed(pixelSeed, params.frameIndex, kCausticSegment + 1),
              restirRaySeed(pixelSeed, params.frameIndex, kCausticSegment + 2)),
        wavelength);
    if (!transport.valid || dot(transport.direction, surface.horizonNormal) <= 0.0) {
        return result;
    }
    // Through parallel faces the walk's wavelength changed nothing but a sideways shift (decision 0202).
    const bool slab = (params.dispersionFlags & kDispersionSlabs) != 0 &&
                      dot(normalize(transport.path.v0.p - surface.position), normalize(y - transport.path.v1.p)) >=
                          kSlabExitCosine;
    const float3 spectral = disperses && glassDispersion(params.materials[transport.path.v0.material]) > 0.0 && !slab
                                ? wavelengthWeight(wavelength, wavelengthPdf)
                                : float3(1.0);
    const float3 wiLocal = surface.frame.toLocal(transport.direction);
    const BsdfLobes lobes = surface.bsdf.evalLobes(wiLocal, surface.view);
    if (!any(lobes.diffuse + lobes.specular > 0.0)) {
        return result;
    }
    // A light-only emitter has no BSDF strategy (decision 0100): no ray finds it.
    const float bsdfPdf = sample.triangle.lightOnly
                              ? 0.0
                              : surface.bsdf.pdf(wiLocal, surface.view) * transport.chance * transport.geometry;
    const float weight = params.causticMnee >= 2 ? powerHeuristic(sample.pdf, bsdfPdf) : 1.0;
    const float3 radiance = emitterRadiance(sample.triangle, sample.weights, transport.path.v1.p, y);
    const float3 scale = radiance * spectral * transport.transmittance * (wiLocal.z * transport.chance * transport.radianceScale * transport.geometry *
                                     weight / sample.pdf);
    result.diffuse = lobes.diffuse * scale;
    result.specular = lobes.specular * scale;
    result.direction = transport.direction;
    result.lightOnly = sample.triangle.lightOnly;
    result.valid = all(isfinite(result.diffuse)) && all(isfinite(result.specular));
    if (!result.valid) {
        return noCausticLight();
    }
    return result;
}

// The MIS weight of emission a BSDF path from the camera's surface x found through two smooth glass refractions (the
// chain passes.Indirect tracks), its first face at `firstGlass`, `bsdfPdf` its direction's density at x: the other half
// of causticLight's weight. The light strategy's density counts only where the walk from y's own seed comes back to this
// path (its first face within a small distance); elsewhere it couldn't have found it, and the path's light is whole.
// Source: Hanika et al. 2015, algorithm 2.
float causticPathWeight(RestirParams* params, float3 x, float3 xOrigin, float3 xNormal, float3 horizonNormal,
                        float bsdfPdf, float3 firstGlass, uint emitter, float3 y, float wavelength = 0.0) {
    if (params.causticMnee < 2 || emitter == VCPT_NO_EMITTER || !causticReachable(params, x)) {
        return 1.0;
    }
    const EmitterTriangle triangle = restirEmitter(params, emitter);
    const float lightPdf = causticLightPdf(params, x, horizonNormal, emitter, triangle, y);
    if (!(lightPdf > 0.0 && isfinite(lightPdf))) {
        return 1.0;
    }
    ManifoldPath path;
    if (!manifoldPathTo(sceneTables(params), x, xOrigin, xNormal, y, path, wavelength)) {
        return 1.0;
    }
    if (length(path.v0.p - firstGlass) > 5e-3 * length(firstGlass - x) + 1e-4) {
        return 1.0; // the walk finds another path for y
    }
    const float3 lightNormal = dot(triangle.normal, path.v1.p - y) > 0.0 ? triangle.normal : -triangle.normal;
    const float geometry = generalizedGeometry(path, x, y, lightNormal);
    if (!(geometry > 0.0 && isfinite(geometry))) {
        return 1.0;
    }
    float radianceScale;
    return powerHeuristic(bsdfPdf * refractionChance(path, x, y, radianceScale) * geometry, lightPdf);
}

// The listed pixels' walks: each pixel's manifold sample, its light added to the direct light ReSTIR shade wrote (the
// demodulated lobes the denoiser takes and the irradiance vector), the indirect composite, and the lit view without the
// denoiser.
[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 dispatchThread: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint3 threadId = uint3(rowedThread(dispatchThread, 64u), 0u, 0u);
    if (params.causticList == nullptr || threadId.x >= params.causticList[3]) {
        return;
    }
    const uint pixelIndex = params.causticPixels[threadId.x];
    const uint2 pixel = uint2(pixelIndex % params.size.x, pixelIndex / params.size.x);
    const RestirSurface surface = loadSurface(params, pixelIndex);
    const CausticLight caustic = causticLight(params, surface, pixel, restirPixelSeed(params, pixel));
    if (!caustic.valid) {
        return;
    }
    const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
    const float3 diffuse = demodulate(caustic.diffuse, albedos.diffuse);
    gStorageImages[params.diffuse][pixel] += float4(diffuse, 0.0);
    gStorageImages[params.specular][pixel] += float4(demodulate(caustic.specular, albedos.specular), 0.0);
    if (params.denoise.normalDetail != 0) {
        gStorageImages[params.denoise.directDirection][pixel] +=
            float4(irradianceVector(diffuse, caustic.direction, surface.frame.normal), 0.0);
    }
    // The tests' composites split light as the reference does, by its segments: a path through two faces to the light
    // is the indirect layer's (decision 0175), though the denoiser takes it with the direct light.
    const float3 light = caustic.diffuse + caustic.specular;
    if (params.indirect != 0) {
        gStorageImages[params.indirect][pixel] += float4(light, 0.0);
    }
    if (params.view == kRealtimeViewLit && params.denoise.on == 0) {
        gStorageImages[params.output][pixel] += float4(pixelView(params, pixelIndex).throughput * light, 0.0);
    }
}

// The walks' dispatch: a group for each 64 listed pixels, in rows (core.ThreadTiling).
[shader("compute")]
[numthreads(1, 1, 1)]
void causticArguments(uniform RestirParams* params) {
    const uint3 groups = rowedGroups((params.causticList[3] + 63u) / 64u);
    params.causticList[0] = groups.x;
    params.causticList[1] = groups.y;
    params.causticList[2] = groups.z;
}

// The training paths' walks' dispatch (passes.CacheTraining's causticWalks): a group for each 64 listed paths, in
// causticList's second four words.
[shader("compute")]
[numthreads(1, 1, 1)]
void causticTrainingArguments(uniform RestirParams* params) {
    const uint3 groups = rowedGroups((params.causticList[7] + 63u) / 64u);
    params.causticList[4] = groups.x;
    params.causticList[5] = groups.y;
    params.causticList[6] = groups.z;
}
