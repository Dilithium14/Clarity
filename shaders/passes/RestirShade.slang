// ReSTIR DI's final shading (plan: Real-time frame pipeline, pass 7, "Final shading"; the design notes):
// the reservoir's sample y shaded as f(y) W with one shadow ray (unless an earlier pass traced it from here: see
// selectedSampleTraced), output as demodulated diffuse and specular direct light (M8's denoiser inputs), their sum,
// and the lit view: the emission the camera sees plus the direct light and pass 8c's indirect light, in stored
// radiance for the post pass (passes.Post). A sample found occluded is dropped (M kept) from the reservoir the next
// frame reuses, so occluded samples don't live on through temporal reuse (visibility reuse).
// Source: Bitterli et al. 2020, algorithm 5 (shade the final sample with its contribution weight; occluded samples
// discarded before they're reused).
//
// With mutations on (the design notes), a visible sample first takes a few Metropolis-Hastings
// steps toward the pixel's own target (mutateSample), so pixels holding copies of one rare visible sample shade, and
// pass on, nearby but different visible points instead.

import bsdf.StandardBsdf;
import core.Bindless;
import core.Color;
import core.Constants;
import core.Hash;
import core.Lights;
import core.Packing;
import core.Replacement;
import core.Reservoir;
import core.Scene;
import core.Trace;
import passes.Caustics;
import passes.MirrorLight;
import passes.RestirCommon;

// VCPT_NO_EMITTER: macros don't travel through an import.
#include "shared/Scene.h"

// Whether every sample reaching the shading was already found visible from this surface this frame, by the ray this
// pass would trace (the same surface, segment, seed and TLAS): 7a traces its selected sample, and with spatial reuse in
// the ray-traced mode 7b traces a history sample it selects and 7c each neighbor sample it streams. Then the shadow ray
// here repeats a decision already made, and is left out (decision 0035's consequences; step 10). With temporal reuse
// alone, or spatial reuse in a biased mode, a reused sample was traced only at another surface, and the ray stays.
bool selectedSampleTraced(RestirParams* params) {
    return params.visibilityReuse != 0 &&
           ((params.spatialReuse != 0 && params.spatialBiasCorrection == kBiasCorrectionRayTraced) ||
            (params.temporalReuse == 0 && params.spatialReuse == 0));
}

// The extra rays' segments (passes.RestirCommon's segments end at 15 with the extra BSDF candidates): mutation i
// traces segment kMutationSegment + i.
static const uint kMutationSegment = 16;

// A visible, uncovered sample's chain: each step rotates the direction to the sample by an angle drawn log-uniformly
// between the step range's ends about an axis uniform around it (a kernel that depends only on the angle between the
// directions, so symmetric), traces the closest hit along it (glass passes through, alpha tests hashed: invariants 3
// and 4), and accepts the emitter point it finds with probability min(1, p̂_ω(z) / p̂_ω(x)), the target in solid angle
// measure: the chain targets p̂ times visibility, which the traced ray provides, so samples walk within the light the
// surface sees. A proposal that misses, finds no emitter, or leaves the uncovered directions (the terminator offset's,
// where 7d's shadow rays and a straight ray differ; the BSDF candidate leaves them out too) is rejected. Afterwards
// W(x_k) = p̂_A(x_0) / p̂_A(x_k) W(x_0) in area measure, the measure the chain's stationary distribution and W share.
// Returns whether the sample moved; `reservoir` and `contribution` then hold the new one.
// Source: Sawhney, Lin, Kettunen, Bitterli, Ramamoorthi, Wyman and Pharr, "Decorrelating ReSTIR Samplers via MCMC
// Mutations", ACM TOG 43(1), 2024, §3 (equation 16, no burn-in) and §4.1 to 4.2 (direction mutations found by tracing,
// Kelemen et al.'s step sizes); Kelemen, Szirmay-Kalos, Antal and Csonka, "A Simple and Robust Mutation Strategy for
// the Metropolis Light Transport Algorithm", Eurographics 2002 (s = s2 exp(-log(s2 / s1) U)).
bool mutateSample(RestirParams* params, RestirSurface surface, uint pixelSeed, inout Reservoir reservoir,
                  inout LightContribution contribution) {
    if (terminatorOffsetAmount(surface, contribution.direction) > 0.0) {
        return false;
    }
    const SceneTables scene = sceneTables(params);
    const float startTarget = contribution.targetPdf;
    float currentSolidAngle = solidAngleTarget(contribution);
    bool moved = false;
    for (uint step = 0; step < params.mutations; ++step) {
        const uint hash = pcgHash(pixelSeed ^ pcgHash(params.frameIndex ^ pcgHash(step ^ 0x4D555441u)));
        const float angle =
            params.mutationAngleMax * exp(-log(params.mutationAngleMax / params.mutationAngleMin) * hashToUnitFloat(hash));
        const float turn = 2.0 * kPi * hashToUnitFloat(pcgHash(hash ^ 0x9E3779B9u));
        const float u = hashToUnitFloat(pcgHash(hash ^ 0x7F4A7C15u));
        const float3 tangent = perpendicularUnit(contribution.direction);
        const float3 bitangent = cross(contribution.direction, tangent);
        const float3 direction = normalize(cos(angle) * contribution.direction +
                                           sin(angle) * (cos(turn) * tangent + sin(turn) * bitangent));
        if (dot(direction, surface.geometricNormal) <= 0.0 || terminatorOffsetAmount(surface, direction) > 0.0) {
            continue;
        }
        const PathHit hit = traceClosest(scene, surface.rayOrigin, direction, kMipZero,
                                         restirRaySeed(pixelSeed, params.frameIndex, kMutationSegment + step));
        if (!hit.hit) {
            continue;
        }
        const GpuInstance instance = params.instances[hit.instance];
        const GpuGeometry geometry = params.geometries[hit.geometry];
        const uint emitter = emitterOfHit(instance, geometry, hit.primitive, hit.barycentrics);
        if (emitter == VCPT_NO_EMITTER) {
            continue;
        }
        const float2 barycentrics = quantizeBarycentrics(emitterBarycentricsOfHit(geometry, hit.barycentrics));
        const LightContribution proposal =
            evaluateLightSample(surface, restirEmitter(params, emitter), barycentrics, true);
        if (!proposal.valid) {
            continue;
        }
        const float proposalSolidAngle = solidAngleTarget(proposal);
        if (!(u * currentSolidAngle < proposalSolidAngle)) {
            continue;
        }
        reservoir.emitter = emitter;
        reservoir.barycentrics = barycentrics;
        contribution = proposal;
        currentSolidAngle = proposalSolidAngle;
        moved = true;
    }
    if (moved) {
        reservoir.contributionWeight *= startTarget / contribution.targetPdf;
    }
    return moved;
}

// The samples view's color for a reservoir (RealtimeView::Samples): a hash of its emitter and quantized barycentrics,
// so pixels holding the same sample, copied through reuse, show as one patch of one color; black without a sample (or
// after an occluded one was dropped above). The view shows where samples are shared, not whether the light is right.
float3 sampleColor(Reservoir reservoir) {
    if (!reservoir.valid) {
        return float3(0.0);
    }
    const uint2 codes = uint2(reservoir.barycentrics * 65535.0 + 0.5);
    const uint hash = pcgHash(reservoir.emitter ^ pcgHash(codes.x ^ pcgHash(codes.y ^ 0x53414D50u)));
    return 0.25 + 0.75 * float3(float(hash & 0xFFu), float((hash >> 8) & 0xFFu), float((hash >> 16) & 0xFFu)) / 255.0;
}

// One pixel's shading. With `caustics` (the variant RealtimeFrame picks where some material is glass, with
// RealtimeSettings::causticMnee or causticCache), the light that reaches the surface through smooth glass: with
// manifold samples it lists the pixel for passes.Caustics where its sample has a seed, and that pass adds the light;
// with the radiance cache's caustic cells (decision 0176) it reads them here.
bool shadePixel<let caustics : bool>(RestirParams* params, uint2 thread) {
    uint2 pixel;
    if (!restirThreadPixel(params, thread, pixel)) {
        return true;
    }
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const RestirSurface surface = loadSurface(params, pixelIndex);
    if (surface.needsLayers()) {
        return false;
    }
    float3 diffuse = float3(0.0);
    float3 specular = float3(0.0);
    float3 diffuseDemodulated = float3(0.0);
    float3 specularDemodulated = float3(0.0);
    float lightDistance = 0.0; // to the shaded light sample, for the denoiser's virtual motion (M8 step 7)
    float3 lightDirection = float3(0.0); // toward it, for the denoiser's normal detail (decision 0091)
    Reservoir reservoir = unpackReservoir(params.reservoirs[pixelIndex]);
    if (surface.reflects && reservoir.valid) {
        const EmitterTriangle triangle = restirEmitter(params, reservoir.emitter);
        LightContribution contribution = evaluateLightSample(surface, triangle, reservoir.barycentrics, true);
        const uint pixelSeed = restirPixelSeed(params, pixel);
        if (contribution.valid) {
            // A sample traced from this surface already this frame is visible; else the ray decides. Either way the
            // light guide learns from it (recordShadowRay): after reuse, this is how a sample one pixel found reaches
            // what its whole cell knows.
            const bool visible =
                selectedSampleTraced(params) ||
                lightVisible(sceneTables(params), surface, contribution.point, contribution.lightNormal,
                             restirRaySeed(pixelSeed, params.frameIndex, kShadowSegment));
            recordShadowRay(params, pixelIndex, surface.position, reservoir.emitter, visible);
            if (visible && params.mutations != 0 && mutateSample(params, surface, pixelSeed, reservoir, contribution)) {
                params.reservoirs[pixelIndex] = packReservoir(reservoir);
            }
            if (visible) {
                if (surface.glass) {
                    // The glass's own reflection (M10 step 2, stage 3 part 2): the white conductor was only the target
                    // the reservoir and the mutations resampled with (buildSurface).
                    contribution = evaluateGlassLight(params, surface, restirEmitter(params, reservoir.emitter),
                                                      reservoir.barycentrics);
                }
                // Through thin glass the sample is visible and dimmed: the panes' transmittance, traced again here
                // only in scenes with panes (decision 0187; M10 step 3, part 1).
                float3 panes = float3(1.0);
                if (params.thinGlass != 0) {
                    panes = lightTransmittance(sceneTables(params), surface, contribution.point,
                                               contribution.lightNormal,
                                               restirRaySeed(pixelSeed, params.frameIndex, kShadowSegment))
                                .value;
                }
                diffuse = contribution.diffuse * reservoir.contributionWeight * panes;
                specular = contribution.specular * reservoir.contributionWeight * panes;
                lightDistance = sqrt(contribution.distanceSquared);
                lightDirection = contribution.direction;
            } else if (params.visibilityReuse != 0) {
                dropSample(reservoir);
                params.reservoirs[pixelIndex] = packReservoir(reservoir);
            }
        }
    }
    // A pixel whose manifold sample has a seed to walk goes on the list passes.Caustics walks (decision 0174).
    float3 caustic = float3(0.0); // the radiance cache's caustic light (decision 0176)
    if (caustics && params.causticMnee == kCausticsCache) {
        caustic = causticCacheLight(params, surface);
    } else if (caustics && causticSeeded(params, surface, pixel, restirPixelSeed(params, pixel))) {
        uint slot;
        InterlockedAdd(params.causticList[3], 1u, slot);
        params.causticPixels[slot] = pixelIndex;
    }
    // The light flat mirrors reflect onto the surface from emitters (the design notes), shared by MIS with the
    // indirect path's bounce into the mirror: the denoiser takes it with the direct light, the tests' composites as
    // the reference splits it, in the indirect layer. Not on a thin pane: its path (passes.Indirect's beginPaneThread)
    // carries all of its light at full weight and never shares a bounce into a mirror, so a rough pane's conductor
    // lobe would count that light twice.
    bool pane = false;
    if (params.thinGlass != 0 && surface.reflects) {
        const PrimaryHit cameraHit = decodePrimaryHit(params.hits[pixelIndex]);
        pane = cameraHit.hit &&
               isPane(sceneTables(params), params.instances[cameraHit.instance].firstGeometry + cameraHit.localGeometry);
    }
    const MirrorLight mirrored =
        pane ? noMirrorLight() : mirrorLight(params, surface, pixel, restirPixelSeed(params, pixel));
    const float3 mirror = mirrored.diffuse + mirrored.specular;
    float3 indirect = float3(0.0);
    float3 causticDemodulated = float3(0.0);
    float3 mirrorDemodulated = float3(0.0);
    if (surface.reflects) {
        const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
        // The cell's light is split between the lobes by their albedos, as the cache divided it by their sum.
        const float3 share = albedos.diffuse / max(albedos.diffuse + albedos.specular, float3(1e-6));
        causticDemodulated = demodulate(caustic * share, albedos.diffuse);
        mirrorDemodulated = demodulate(mirrored.diffuse, albedos.diffuse);
        diffuseDemodulated = demodulate(diffuse, albedos.diffuse) + causticDemodulated + mirrorDemodulated;
        specularDemodulated = demodulate(specular, albedos.specular) +
                              demodulate(caustic * (1.0 - share), albedos.specular) +
                              demodulate(mirrored.specular, albedos.specular);
        indirect = indirectLight(params, pixel, albedos);
    }
    const float3 direct = diffuse + specular;
    // History confidence picks each stratum's gradient pixel by this (passes.HistoryConfidence).
    if (params.historyConfidence != 0) {
        params.directLuminance[pixelIndex] =
            packTwoHalves(min(float2(luminance(diffuse), luminance(specular)), float2(kHistoryLuminanceMax)));
    }
    if (params.view == kRealtimeViewSamples) {
        gStorageImages[params.output][pixel] = float4(sampleColor(reservoir), 1.0);
    } else if (params.view == kRealtimeViewCacheCells) {
        gStorageImages[params.output][pixel] =
            float4(cacheCellColor(surface, cameraPositionOf(params.viewToWorld), params.cacheCellsPerDistance), 1.0);
    } else if (params.view == kRealtimeViewCacheLight) {
        gStorageImages[params.output][pixel] = float4(cacheLightColor(params, surface), 1.0);
    } else if (params.view == kRealtimeViewCacheOccupancy) {
        gStorageImages[params.output][pixel] = float4(cacheOccupancyColor(params, surface, pixel), 1.0);
    } else if (params.view == kRealtimeViewGuide) {
        gStorageImages[params.output][pixel] =
            float4(surface.reflects ? guideColor(params, pixelIndex, surface.position) : float3(0.0), 1.0);
    }
    gStorageImages[params.diffuse][pixel] = float4(diffuseDemodulated, 1.0);
    if (params.denoise.normalDetail != 0) {
        // The cache's caustic light comes from no one direction it keeps: the normal's.
        const float3 b = surface.reflects
                             ? irradianceVector(diffuseDemodulated - causticDemodulated - mirrorDemodulated,
                                                lightDirection, surface.frame.normal) +
                                   irradianceVector(causticDemodulated, surface.frame.normal, surface.frame.normal) +
                                   irradianceVector(mirrorDemodulated, mirrored.direction, surface.frame.normal)
                             : float3(0.0);
        gStorageImages[params.denoise.directDirection][pixel] = float4(b, 0.0);
    }
    // Alpha: the light sample's distance, the direct specular's hit distance (passes.DenoiseInput picks a lobe's).
    gStorageImages[params.specular][pixel] = float4(specularDemodulated, isfinite(lightDistance) ? lightDistance : 0.0);
    if (params.direct != 0) { // a composite only tests and checks read (RealtimeSettings::lightComposites)
        gStorageImages[params.direct][pixel] = float4(direct, 1.0);
    }
    // The tests' composites split light as the reference does: through two faces to the light is the indirect layer's
    // (decision 0175), though the denoiser takes it with the direct light.
    if (caustics && params.causticMnee == kCausticsCache && params.indirect != 0) {
        gStorageImages[params.indirect][pixel] += float4(caustic, 0.0);
    }
    if (mirrored.valid && params.indirect != 0) {
        gStorageImages[params.indirect][pixel] += float4(mirror, 0.0);
    }
    if (params.view == kRealtimeViewLit && params.denoise.on == 0) { // with the denoiser, 10b writes the lit view
        gStorageImages[params.output][pixel] =
            float4(pixelView(params, pixelIndex).throughput * (surface.emission + direct + caustic + mirror + indirect),
                   1.0); // through mirrors
    }
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    if (!shadePixel<false>(params, threadId.xy)) {
        listContinuation(params, kContinuationShade, threadId.xy);
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void withCaustics(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    if (!shadePixel<true>(params, threadId.xy)) {
        listContinuation(params, kContinuationShade, threadId.xy);
    }
}

// The threads that met a material with layers, whole, in the pipeline with their code (decision 0250). A fixed dispatch,
// as passes.Indirect's continuePaths.
[shader("compute")]
[numthreads(64, 1, 1)]
void listed(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint count = params.continuationCounts[kContinuationShade];
    for (uint i = threadId.x; i < count; i += params.continuationStride) {
        shadePixel<false>(params, listedThread(params, i));
    }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void listedWithCaustics(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint count = params.continuationCounts[kContinuationShade];
    for (uint i = threadId.x; i < count; i += params.continuationStride) {
        shadePixel<true>(params, listedThread(params, i));
    }
}
