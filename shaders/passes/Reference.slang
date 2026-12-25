// The reference path tracer (plan: Reference path tracer; the design notes, "The reference
// mode"): one thread per pixel traces one whole path per frame with ray queries, with next event estimation and MIS at
// every vertex, and adds it into three running means split by light path ownership (invariant 1). No approximations
// (invariant 9): textures at mip 0, no clamping, no reuse across pixels or frames.

import bsdf.Dielectric;
import bsdf.Frame;
import bsdf.Glass;
import bsdf.StandardBsdf;
import core.Bindless;
import core.Camera;
import core.Emission;
import core.Hash;
import core.LightOnlyTrace;
import core.Lights;
import core.Manifold;
import core.Spectral;
import core.RayOffset;
import core.Reservoir;
import core.Scene;
import core.Sobol;
import core.Trace;

#include "shared/Reference.h"
#include "shared/Scene.h"

// The Sobol dimension groups (design note, "Sampling"): the one place the table lives. Each group is one 4D point of
// the shuffled scrambled sequence, its seed a hash of the pixel's and the group's.
static const uint kCameraGroup = 0; // sub-pixel jitter (x, y)
// The manifold sample of light-only emitters through glass (decision 0175): selection, the light point (u, v). Past
// every vertex's groups (bsdfGroup(kReferenceMaxBounces) is 130).
static const uint kCausticGroup = 300;
// Its three segments' rays (to the glass, across it, to the light): past every vertex's segments (2d + 1 is at most 129).
static const uint kCausticSegment = 200;
// The path's wavelength, drawn where it first meets dispersive glass (M10 step 7); its second component draws the
// manifold sample's own wavelength where the path has none yet.
static const uint kWavelengthGroup = 301;

// Light selection, the light point (u, v), Russian roulette.
uint lightGroup(uint depth) {
    return 1 + 2 * depth;
}

// BSDF lobe, BSDF direction (u, v).
uint bsdfGroup(uint depth) {
    return 2 + 2 * depth;
}

float4 pathSample(uint pixelSeed, uint group, uint sampleIndex) {
    return sobol4d(sampleIndex, pcgHash(pixelSeed ^ pcgHash(group)));
}

// The seed of one ray's hashed alpha decisions (invariant 4): distinct for every ray of every sample, so stochastic
// opacity decorrelates across samples while a repeated candidate within one ray gets the same answer. Segment 2d is
// the ray leaving vertex d - 1 (the camera ray for d = 0), 2d + 1 the shadow ray from vertex d.
uint raySeed(uint pixelSeed, uint sampleIndex, uint segment) {
    return pcgHash(pixelSeed ^ pcgHash(sampleIndex ^ pcgHash(segment)));
}

// Whether a pane the ray meets reflects it (else it passes through): a hashed uniform per ray and crossing, past the
// Sobol table's groups, since the number of crossings varies.
float paneChoice(uint seed, uint crossing) {
    return hashToUnitFloat(pcgHash(seed ^ pcgHash(0x9e3779b9u + crossing)));
}


// The three components of light path ownership, by the number of segments from the camera to the light: one is
// emission the camera sees, two is light arriving at the primary hit straight from an emitter (direct), more is
// indirect (design note, "Outputs and the component split"). Mitsuba's max_depth counts the same way.
struct Components {
    float3 emission;
    float3 direct;
    float3 indirect;

    [mutating]
    void add(uint segments, float3 value) {
        if (segments <= 1) {
            emission += value;
        } else if (segments == 2) {
            direct += value;
        } else {
            indirect += value;
        }
    }
};

// Folds this frame's sample into the running mean of a component: sample n (from 0) weighs 1 / (n + 1), and sample 0
// overwrites whatever the image held, which is how the accumulation resets.
void accumulate(uint slot, uint2 pixel, float3 value, uint sampleIndex) {
    const float3 mean = sampleIndex == 0 ? float3(0.0) : gStorageImages[slot][pixel].rgb;
    gStorageImages[slot][pixel] = float4(mean + (value - mean) / float(sampleIndex + 1), 1.0);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform ReferenceParams* params) {
    if (any(threadId.xy >= params.size)) {
        return;
    }
    const uint pixelSeed = pcgHash((threadId.y * params.size.x + threadId.x) ^ pcgHash(params.seed));
    SceneTables scene;
    scene.tlas = params.tlas;
    scene.geometries = params.geometries;
    scene.instances = params.instances;
    scene.materials = params.materials;
    scene.thinGlass = params.thinGlass;
    const uint n = params.sampleIndex;
    const bool lightSampling = params.strategy != VCPT_STRATEGY_BSDF_ONLY;
    const bool bsdfHitsLights = params.strategy != VCPT_STRATEGY_LIGHT_ONLY;

    // A box pixel filter: a uniform point in the pixel, as Mitsuba's `box`.
    const float2 jitter = pathSample(pixelSeed, kCameraGroup, n).xy;
    const CameraRay camera = cameraRay(params.viewToWorld, params.tanHalfFovY, params.size, float2(threadId.xy) + jitter);

    Components light;
    light.emission = float3(0.0);
    light.direct = float3(0.0);
    light.indirect = float3(0.0);
    float3 throughput = float3(1.0);
    float3 origin = camera.origin;
    float3 direction = camera.direction;
    float3 previousPosition = camera.origin;
    float previousBsdfPdf = 0.0; // the solid-angle density that sampled `direction`; unused for the camera ray
    bool previousDelta = false;  // `direction` was a delta sample (decision 0096): its emission hit counts whole
    // Every direction so far was the camera ray or a delta sample: the camera sees this ray's hit, and only there does
    // a display-only emitter's emission count (decision 0100).
    bool cameraChain = true;
    // Every direction so far the camera ray, a delta sample, or a near-mirror's reflection (the single-scattering GGX
    // lobe below VCPT_NEAR_MIRROR_ALPHA): the camera sees this ray's hit sharply, as an image in a mirror, and only
    // there does a receive-only surface reflect (decision 0127).
    bool seen = true;
    // The previous vertex's geometric normal, facing the path: the light BVH weighs emitters from there with it, so
    // the MIS weight of an emitter this ray finds must ask with it too.
    float3 previousNormal = float3(0.0);
    // The throughput's radiance scaling by refraction undone, (η_i / η_o)² per crossing, for Russian roulette only:
    // inside dense glass the radiance throughput shrinks by 1 / η², which says nothing about the path's worth.
    // Source: pbrt-v4, VolPathIntegrator::Li (etaScale, rrBeta = beta * etaScale).
    float etaScale = 1.0;
    // Dispersion (M10 step 7, decision 0199): the path stays RGB until it meets dispersive glass, then follows one
    // wavelength from there on, its throughput weighted by that wavelength's RGB response over its density
    // (core.Spectral). pbrt-v4 ends a path's secondary wavelengths at a dispersive refraction the same way, so hero
    // wavelength sampling (Wilkie et al., EGSR 2014) reduces to one wavelength through smooth glass. 0: none yet.
    // Source: pbrt-v4, SampledWavelengths::TerminateSecondary and DielectricBxDF::Sample_f.
    float wavelength = 0.0;
    // The solid glass the path is inside (its material), or kOutsideGlass: set where a ray leaves a glass vertex
    // through the body, cleared where one leaves outside (closed meshes, nothing nested: decision 0170).
    uint glassInside = kOutsideGlass;
    LightSelection selection;
    selection.mode = params.lightSelection;
    selection.emitterCount = params.emitterCount;
    selection.aliasTable = params.aliasTable;
    selection.nodes = params.lightNodes;
    selection.trails = params.lightTrails;

    for (uint depth = 0;; ++depth) {
        // Thin glass (M10 step 3) passes the ray straight through with probability t', its tint on the throughput and
        // no path vertex; the transmit choice's probability joins the density that sampled the ray, so an emitter
        // found past the panes weighs against light sampling from the ray's start, whose shadow ray carries the same
        // panes' t' and tint (the plan's transparency section). A pane that reflects is this ray's hit.
        PathHit hit;
        bool blocked = false;
        [loop]
        for (uint crossing = 0;; ++crossing) {
            hit = traceClosest(scene, origin, direction, kMipZero, raySeed(pixelSeed, n, 2 * depth));
            if (!hit.hit || params.thinGlass == 0) {
                break;
            }
            const GpuGeometry paneGeometry = params.geometries[hit.geometry];
            const GpuMaterial paneMaterial = params.materials[paneGeometry.material];
            if ((paneMaterial.flags & VCPT_MATERIAL_THIN_GLASS) == 0) {
                break;
            }
            if (crossing == kThinGlassCrossings) {
                blocked = true;
                break;
            }
            const SurfaceHit paneSurface = reconstructSurface(
                paneGeometry, params.instances[hit.instance].objectToWorld, hit.primitive, hit.barycentrics);
            const PaneCrossing pane = paneCrossing(paneMaterial, paneSurface, direction, kMipZero);
            if (paneChoice(raySeed(pixelSeed, n, 2 * depth), crossing) < pane.slab.reflectance) {
                break;
            }
            throughput *= pane.tint;
            previousBsdfPdf *= pane.slab.transmittance;
            origin = offsetRayOrigin(paneSurface.position, -pane.geometricNormal);
        }
        if (blocked) {
            break;
        }
        if (!hit.hit) {
            // The debug environment: reached only by rays that escape, never light sampled, so at weight 1.
            light.add(depth + 1, throughput * params.environment);
            break;
        }
        const GpuInstance instance = params.instances[hit.instance];
        const GpuGeometry geometry = params.geometries[hit.geometry];
        const GpuMaterial material = params.materials[geometry.material];
        const SurfaceHit surface = reconstructSurface(geometry, instance.objectToWorld, hit.primitive, hit.barycentrics);
        const float3 wo = -direction;
        const bool front = dot(wo, surface.geometricNormal) > 0.0;
        const bool doubleSided = isDoubleSided(material);
        // The segment just traced ran inside solid glass: Beer-Lambert's absorption over its length (M10 step 7),
        // whatever it ends on. A surface inside the glass (a slab's foot on the floor under it) counts too, as the
        // real-time chains absorb it (passes.PrimaryRays); only arrivals at the glass from behind did before.
        if (glassInside != kOutsideGlass) {
            throughput *= glassAbsorption(params.materials[glassInside], hit.distance);
        }

        // Emission found by this ray, one-sided along the geometric normal unless the material is double-sided, at
        // mip 0 (invariant 5). Past the camera ray, MIS weighs it against light sampling from the previous vertex.
        const bool displayOnly = (material.flags & VCPT_MATERIAL_DISPLAY_ONLY) != 0;
        if ((front || doubleSided) && (cameraChain || !displayOnly)) {
            const float3 radiance = emittedRadiance(material, surface.uv, 0.0,
                                                    params.lightGroups[instance.lightGroup].multiplier,
                                                    abs(dot(wo, surface.geometricNormal)));
            if (any(radiance > 0.0)) {
                float weight = 1.0;
                const uint emitter = emitterOfHit(instance, geometry, hit.primitive, hit.barycentrics);
                // After a delta sample no light strategy could have found it (decision 0096; pbrt-v4's
                // specularBounce): weight 1.
                if (depth > 0 && emitter != VCPT_NO_EMITTER && lightSampling && !previousDelta) {
                    const EmitterTriangle triangle = loadEmitter(params.emitters[emitter], params.instances,
                                                                 params.geometries, params.materials, params.lightGroups);
                    const float lightPdf =
                        emitterPdf(triangle, chosenEmitterPmf(selection, previousPosition, previousNormal, emitter),
                                   previousPosition, surface.position, params.triangleSampling);
                    weight = bsdfHitsLights ? powerHeuristic(previousBsdfPdf, lightPdf) : 0.0;
                }
                // Through a delta first bounce the emission is the indirect layer's (invariant 1, decision 0096: the
                // real-time indirect path owns it, since ReSTIR DI can't hold a delta sample).
                light.add(depth == 1 && previousDelta ? 3 : depth + 1, throughput * radiance * weight);
            }
        }
        if (depth == params.maxBounces) {
            break;
        }
        // A pane that reflected (above): the mirror direction about its shading normal, a delta vertex whose weight is
        // 1 (r' over the choice's probability r').
        if ((material.flags & VCPT_MATERIAL_THIN_GLASS) != 0) {
            const PaneCrossing pane = paneCrossing(material, surface, direction, kMipZero);
            direction = reflect(direction, pane.normal);
            if (dot(direction, pane.geometricNormal) <= 0.0) {
                break;
            }
            previousBsdfPdf = 0.0;
            previousDelta = true;
            previousPosition = surface.position;
            previousNormal = pane.geometricNormal;
            origin = offsetRayOrigin(surface.position, pane.geometricNormal);
            const float largest = max(throughput.x, max(throughput.y, throughput.z)) * etaScale;
            if (depth >= 1 && largest < 1.0) {
                const float q = max(0.0, 1.0 - largest);
                if (pathSample(pixelSeed, lightGroup(depth), n).w < q) {
                    break;
                }
                throughput /= 1.0 - q;
            }
            continue;
        }
        // Solid glass (M10 step 2): bsdf.Glass in the mesh's own frame, z outside, so wo below its horizon is inside the
        // glass. A light sample and the next ray may leave on either side, each from an origin offset to its side. The
        // shading normal is the interpolated vertex normal, or the geometric one where they disagree about wo's side.
        if ((material.flags & VCPT_MATERIAL_GLASS) != 0) {
            const float3 outward = surface.geometricNormal;
            const float3 facing = front ? outward : -outward;
            const float3 glassNormal = (dot(wo, surface.vertexNormal) > 0.0) == front ? surface.vertexNormal : outward;
            const ShadingFrame frame = shadingFrame(glassNormal, surface.tangent);
            if (wavelength == 0.0 && glassDispersion(material) > 0.0) {
                float wavelengthPdf;
                wavelength = sampleVisibleWavelength(pathSample(pixelSeed, kWavelengthGroup, n).x, wavelengthPdf);
                throughput *= wavelengthWeight(wavelength, wavelengthPdf);
            }
            RoughGlass glass = RoughGlass::create(params.tables,
                                                  metallicRoughness(material, surface, kMipZero, direction).y,
                                                  glassIor(material, wavelength));
            glass.validation = params.validationBsdf;
            glass.tint = glassCrossingTint(material);
            const float3 woLocal = frame.toLocal(wo);
            const float3 position = surface.position;
            const float4 lightU = pathSample(pixelSeed, lightGroup(depth), n);
            EmitterChoice choice;
            choice.emitter = 0;
            choice.pmf = 0.0;
            if (lightSampling && params.emitterCount > 0) {
                choice = chooseEmitter(selection, position, facing, lightU.x);
            }
            if (choice.pmf > 0.0) {
                const EmitterTriangle triangle = loadEmitter(params.emitters[choice.emitter], params.instances,
                                                             params.geometries, params.materials, params.lightGroups);
                const LightSample sample =
                    sampleEmitter(triangle, choice.pmf, position, lightU.yz, params.triangleSampling);
                if (sample.valid) {
                    const float3 wiLocal = frame.toLocal(sample.direction);
                    const float f = glass.eval(wiLocal, woLocal);
                    if (f > 0.0) {
                        const float bsdfPdf =
                            bsdfHitsLights && !triangle.lightOnly ? glass.pdf(wiLocal, woLocal) : 0.0;
                        const float3 lightNormal =
                            dot(triangle.normal, position - sample.point) > 0.0 ? triangle.normal : -triangle.normal;
                        const float3 start =
                            offsetRayOrigin(position, dot(sample.direction, outward) > 0.0 ? outward : -outward);
                        const SegmentTransmittance shadow =
                            segmentLight(scene, start, offsetRayOrigin(sample.point, lightNormal), kMipZero,
                                         raySeed(pixelSeed, n, 2 * depth + 1));
                        if (any(shadow.value > 0.0)) {
                            light.add(depth + 2, throughput * shadow.value * glass.filter(wiLocal, woLocal) * f *
                                                     abs(wiLocal.z) * sample.radiance *
                                                     (powerHeuristic(sample.pdf, bsdfPdf * shadow.chance) / sample.pdf));
                        }
                    }
                }
            }
            const float3 bsdfU = pathSample(pixelSeed, bsdfGroup(depth), n).xyz;
            const DielectricSample next = glass.sample(woLocal, bsdfU);
            if (!next.valid) {
                break;
            }
            seen = seen && next.delta;
            direction = frame.toWorld(next.wi);
            const bool leavesOutside = dot(direction, outward) > 0.0;
            if (leavesOutside != front) {
                // A crossing: undo its (η_o / η_i)² for the roulette.
                const float etaIn = leavesOutside ? 1.0 : glass.lobe.eta;
                const float etaOut = front ? 1.0 : glass.lobe.eta;
                etaScale *= (etaIn * etaIn) / (etaOut * etaOut);
            }
            throughput *= next.weight * glass.filter(next.wi, woLocal);
            previousBsdfPdf = next.pdf;
            previousDelta = next.delta;
            cameraChain = cameraChain && next.delta;
            previousPosition = position;
            previousNormal = facing;
            origin = offsetRayOrigin(position, leavesOutside ? outward : -outward);
            glassInside = leavesOutside ? kOutsideGlass : geometry.material;
            const float largest = max(throughput.x, max(throughput.y, throughput.z)) * etaScale;
            if (depth >= 1 && largest < 1.0) {
                const float q = max(0.0, 1.0 - largest);
                if (lightU.w < q) {
                    break;
                }
                throughput /= 1.0 - q;
            }
            continue;
        }
        // A one-sided material seen from behind reflects nothing (it still occludes).
        if (!front && !doubleSided) {
            break;
        }
        // A receive-only surface (decision 0127) reflects only toward the camera: anywhere else the path ends with its
        // emission alone.
        if ((material.flags & VCPT_MATERIAL_RECEIVE_ONLY) != 0 && !seen) {
            break;
        }

        // The surface, facing the ray: a double-sided material's back face mirrors the whole frame.
        const float side = front ? 1.0 : -1.0;
        const float3 geometricNormal = side * surface.geometricNormal;
        // Bent toward the viewer where it leans too far, or edges render black (decision 0020).
        const float3 anisotropy = materialAnisotropy(material, surface, kMipZero, direction);
        const ShadingFrame frame = shadingFrame(
            adaptShadingNormal(side * shadingNormal(material, surface, kMipZero, direction), geometricNormal, wo),
            anisotropy.z > 0.0 ? stretchTangent(surface, anisotropy.xy) : surface.tangent);
        const float2 metalRough = metallicRoughness(material, surface, kMipZero, direction);
        StandardBsdf bsdf =
            StandardBsdf::create(params.tables, baseColor(material, surface, kMipZero, direction).rgb, metalRough.x,
                                 metalRough.y, material.ior, material.specularWeight, material.f82Tint);
        bsdf.setValidation(params.validationBsdf);
        bsdf.stretch(anisotropy.z);
        const CoatLayer coat = materialCoat(material, surface, kMipZero, direction, surface, kMipZero);
        if (coat.weight > 0.0) {
            bsdf.addCoat(coat.weight, coat.roughness,
                         frame.toLocal(adaptShadingNormal(side * coat.normal, geometricNormal, wo)));
        }
        bsdf.addSheen(material.sheenOrAbsorption, material.sheenRoughnessOrDispersion); // decision 0192
        const float3 woLocal = frame.toLocal(wo);
        const float3 position = surface.position;
        const float3 rayOrigin = offsetRayOrigin(position, geometricNormal);
        const float4 lightU = pathSample(pixelSeed, lightGroup(depth), n);

        // One light sample, MIS-weighted against the BSDF's density for the same direction. A light behind the
        // geometric surface can't be reached: only solid glass, above, transmits.
        // (An if, not a ternary: the light tables don't exist when nothing emits, and both arms may be evaluated.)
        EmitterChoice choice;
        choice.emitter = 0;
        choice.pmf = 0.0;
        if (lightSampling && params.emitterCount > 0) {
            choice = chooseEmitter(selection, position, geometricNormal, lightU.x);
        }
        if (choice.pmf > 0.0) {
            const EmitterTriangle triangle = loadEmitter(params.emitters[choice.emitter], params.instances,
                                                         params.geometries, params.materials, params.lightGroups);
            const LightSample sample =
                sampleEmitter(triangle, choice.pmf, position, lightU.yz, params.triangleSampling);
            if (sample.valid && dot(sample.direction, geometricNormal) > 0.0) {
                const float3 wiLocal = frame.toLocal(sample.direction);
                const float3 f = bsdf.eval(wiLocal, woLocal);
                if (any(f > 0.0)) {
                    // A light-only emitter can't be hit (decision 0100): its light sample is the only strategy.
                    const float bsdfPdf =
                        bsdfHitsLights && !triangle.lightOnly ? bsdf.pdf(wiLocal, woLocal) : 0.0;
                    // The shadow ray ends offset off the emitter, on the side it's seen from, so the emitter can't
                    // block itself.
                    const float3 lightNormal =
                        dot(triangle.normal, position - sample.point) > 0.0 ? triangle.normal : -triangle.normal;
                    // Past panes, the BSDF strategy reaches the light only through their transmit choices.
                    const SegmentTransmittance shadow =
                        segmentLight(scene, rayOrigin, offsetRayOrigin(sample.point, lightNormal), kMipZero,
                                     raySeed(pixelSeed, n, 2 * depth + 1));
                    if (any(shadow.value > 0.0)) {
                        light.add(depth + 2, throughput * shadow.value * f * wiLocal.z * sample.radiance *
                                                 (powerHeuristic(sample.pdf, bsdfPdf * shadow.chance) / sample.pdf));
                    }
                }
            }
        }

        // The light-only emitters a smooth clear coat mirrors (decision 0255): neither a light sample nor a ray that
        // takes the coat finds them, so where the camera sees the coat sharply its mirror ray is traced against them,
        // whole. Indirect light, as all light through a delta.
        if (seen && lightSampling && params.emitterCount > 0 && bsdf.coatSmooth()) {
            float3 mirrored;
            const float reflectance = bsdf.coatMirror(bsdf.outgoing(woLocal), mirrored);
            const float3 toward = frame.toWorld(mirrored);
            if (reflectance > 0.0 && dot(toward, geometricNormal) > 0.0) {
                light.add(max(depth + 2, 3u), throughput * reflectance *
                                                  lightOnlyMirrored(scene, params.lightGroups, rayOrigin, toward,
                                                                    raySeed(pixelSeed, n, 2 * depth + 1)));
            }
        }

        // Light-only emitters through smooth glass (decision 0175): no ray finds them, so their light sample is their
        // only strategy, and glass blocks its shadow ray. At the first rough vertex the camera sees through delta
        // bounces, one manifold next event estimation sample of them walks the straight segment's two glass faces onto
        // the refracted path (core.Manifold), at weight 1: the rule the real-time frame's caustic samples follow, so the
        // two agree. A path through the glass and to the light has three more segments: indirect light.
        if (cameraChain && lightSampling && params.causticLightOnly != 0 && params.emitterCount > 0) {
            const float4 causticU = pathSample(pixelSeed, kCausticGroup, n);
            const EmitterChoice caustic = chooseEmitter(selection, position, geometricNormal, causticU.x);
            if (caustic.pmf > 0.0) {
                const EmitterTriangle triangle = loadEmitter(params.emitters[caustic.emitter], params.instances,
                                                             params.geometries, params.materials, params.lightGroups);
                const LightSample sample =
                    sampleEmitterPoint(triangle, caustic.pmf, position, causticU.yz, params.triangleSampling);
                if (triangle.lightOnly && sample.valid) {
                    // Through dispersive glass the sample follows the path's wavelength, or its own where the path
                    // has none (its weight then joins only this sample).
                    float sampleWavelength = wavelength;
                    float wavelengthPdf = 1.0;
                    if (wavelength == 0.0) {
                        sampleWavelength = sampleVisibleWavelength(pathSample(pixelSeed, kWavelengthGroup, n).y,
                                                                   wavelengthPdf);
                    }
                    const float pdf =
                        solidAngleToAreaPdf(emitterPdf(triangle, caustic.pmf, position, sample.point,
                                                       params.triangleSampling, sample.solidAngle),
                                            position, sample.point, triangle.normal);
                    const ManifoldTransport transport = manifoldTransport(
                        scene, position, rayOrigin, geometricNormal, sample.point, triangle.normal,
                        uint3(raySeed(pixelSeed, n, kCausticSegment), raySeed(pixelSeed, n, kCausticSegment + 1),
                              raySeed(pixelSeed, n, kCausticSegment + 2)),
                        sampleWavelength);
                    float3 spectral = float3(1.0);
                    if (wavelength == 0.0 && transport.valid &&
                        glassDispersion(params.materials[transport.path.v0.material]) > 0.0) {
                        spectral = wavelengthWeight(sampleWavelength, wavelengthPdf);
                    }
                    if (transport.valid && pdf > 0.0 && isfinite(pdf)) {
                        const float3 wiLocal = frame.toLocal(transport.direction);
                        const float3 f = bsdf.eval(wiLocal, woLocal);
                        const float3 radiance =
                            emitterRadiance(triangle, sample.weights, transport.path.v1.p, sample.point);
                        light.add(depth + 4, throughput * spectral * f * wiLocal.z * radiance *
                                                 transport.transmittance * (transport.chance * transport.radianceScale * transport.geometry / pdf));
                    }
                }
            }
        }

        // The next direction, by the BSDF. A direction below the geometric surface ends the path (plan: Normal
        // mapping).
        const float3 bsdfU = pathSample(pixelSeed, bsdfGroup(depth), n).xyz;
        const BsdfSample next = bsdf.sample(woLocal, bsdfU);
        if (!next.valid) {
            break;
        }
        // Whether the bounce took a near-mirror's lobe, the coat's or the base's (passes.Indirect's sharpBounce, the
        // real-time paths' same rule).
        seen = seen && (next.delta ||
                        bsdf.samplesSharply(bsdfU.x, bsdf.outgoing(woLocal), VCPT_NEAR_MIRROR_ALPHA));
        direction = frame.toWorld(next.wi);
        if (dot(direction, geometricNormal) <= 0.0) {
            break;
        }
        throughput *= next.weight;
        previousBsdfPdf = next.pdf;
        previousDelta = next.delta;
        cameraChain = cameraChain && next.delta;
        previousPosition = position;
        previousNormal = geometricNormal;
        origin = rayOrigin;

        // Russian roulette from the second vertex on, as pbrt-v4: survive with the throughput's largest component.
        // Source: pbrt-v4, VolPathIntegrator::Li (rrBeta.MaxComponentValue() < 1 && depth > 1).
        const float largest = max(throughput.x, max(throughput.y, throughput.z)) * etaScale;
        if (depth >= 1 && largest < 1.0) {
            const float q = max(0.0, 1.0 - largest);
            if (lightU.w < q) {
                break;
            }
            throughput /= 1.0 - q;
        }
    }

    accumulate(params.emission, threadId.xy, light.emission, n);
    accumulate(params.direct, threadId.xy, light.direct, n);
    accumulate(params.indirect, threadId.xy, light.indirect, n);
}
