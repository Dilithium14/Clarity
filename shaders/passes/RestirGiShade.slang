// ReSTIR GI's shading (the design notes, "Passes"): each traced pixel's GI reservoir shaded as
// f(x_v → x_s) L G W in area measure, written as the demodulated diffuse and specular indirect light (and their sum)
// in place of the indirect path's own (8c, which wrote them first). The reservoir comes after reuse, whose samples
// from other pixels and frames were found visible from this surface there (visibility reuse), so shading traces no ray.
// Near-mirror visible points keep 8c's light:
// reuse can't follow a mirror's reflection (as ReSTIR DI's spatial reuse leaves them out), and the choice depends on
// the material alone. So does glass (M10 step 2, stage 3 part 2), whose reused point would be its own far face. Without reuse the reservoir is 8c's sample, and this reproduces 8c's light to rounding.
// With mutations on (the design notes, option A), a sample whose light is the radiance cache's at
// its point first takes a few Metropolis-Hastings steps (mutateGiSample), so pixels holding copies of one sample shade
// nearby, different points, and the next frame reuses the mutated one.
// Source: Ouyang et al., "ReSTIR GI: Path Resampling for Real-Time Path Tracing", HPG 2021, §4.2 (the final shading
// by the reservoir's sample and weight).

import bsdf.StandardBsdf;
import core.Bindless;
import core.Constants;
import core.Hash;
import core.Scene;
import core.Trace;
import passes.RestirCommon;

// The mutations' rays (8c's segments end at 159): mutation i traces segment kGiMutationSegment + i.
static const uint kGiMutationSegment = 160;

// Whether `point`, found from the receiver `surface` along `direction`, is one where 8c's path ends in the cache at
// its first bounce (passes.Indirect's rule: rough enough, its footprint from the receiver at least its cell's size, an
// entry with enough samples), and the cache's light there.
bool cacheEndedPoint(RestirParams* params, RestirSurface surface, RestirSurface point, float3 direction,
                     out float3 light) {
    light = float3(0.0);
    // A receive-only point (decision 0127): 8c's path ends there with nothing reflected.
    if (!point.reflects || point.receiveOnly || !cacheRoughEnough(params, point)) {
        return false;
    }
    const float3 segment = point.position - surface.position;
    const float pdf = surface.bsdf.pdf(surface.frame.toLocal(direction), surface.view);
    const float spread = sqrt(dot(segment, segment) / max(pdf * abs(dot(direction, point.geometricNormal)), 1e-20));
    return spread >= surfaceCacheCellSize(params, point) && pathCacheLight(params, point, spread, light);
}

// A GI sample's target in solid angle measure at the receiver: p̂_A ‖x_s − y‖² / |cos θ_s|.
float giSolidAngleTarget(RestirSurface surface, GiReservoir sample, GiContribution contribution) {
    const float3 toSample = sample.position - surface.position;
    const float cosine = abs(dot(sample.normal, normalize(toSample)));
    return cosine > 0.0 ? contribution.targetPdf * dot(toSample, toSample) / cosine : 0.0;
}

// A cache-ended final sample's chain (ReSTIR DI's mutateSample, for GI): proposals are points whose light is the
// cache's (cacheEndedPoint), with the target p̂ = luminance(f L_cache G) at this receiver; the start point keeps the
// light it was resampled with, and so its target. Then the shaded luminance, p̂(x_k) W(x_k) = p̂(x_0) W(x_0), is the
// unmutated sample's whatever the chain does, and only the point and the color move (measured: taking the start's
// target from this frame's cache instead darkened the roof's indirect light by about 7%, since resampling favors
// samples whose stored light reads high against the cache's current value). Each step rotates the direction by
// an angle drawn log-uniformly between the step range's ends about a uniform axis (a symmetric kernel), traces the
// closest hit (glass passes through, alpha tests hashed: invariants 3 and 4), and accepts a cache-ended point with
// probability min(1, p̂_ω(z) / p̂_ω(x)) in solid angle measure; a proposal off that set, or in the terminator offset's
// directions (where reuse's visibility rays and a straight ray differ), is rejected, which keeps the restricted chain
// reversible. Afterwards W(x_k) = p̂_A(x_0) / p̂_A(x_k) W(x_0). Returns whether the sample moved. The light stays
// reflected light only (invariant 1: the cache's), the point's own emission ReSTIR DI's.
// Source: Sawhney, Lin, Kettunen, Bitterli, Ramamoorthi, Wyman and Pharr, "Decorrelating ReSTIR Samplers via MCMC
// Mutations", ACM TOG 43(1), 2024, §3 (equation 16) and §4.3 (mutating the reconnection vertex); Kelemen et al. 2002
// (the step sizes).
bool mutateGiSample(RestirParams* params, RestirSurface surface, uint pixelSeed, inout GiReservoir reservoir,
                    inout bool needsLayers) {
    const float3 toStart = reservoir.position - surface.position;
    const float startDistance = length(toStart);
    if (!(startDistance > 0.0)) {
        return false;
    }
    float3 direction = toStart / startDistance;
    if (terminatorOffsetAmount(surface, direction) > 0.0) {
        return false;
    }
    const SceneTables scene = sceneTables(params);
    GiReservoir current = reservoir;
    GiContribution contribution = evaluateGiSample(surface, current, true);
    if (!contribution.valid) {
        return false;
    }
    const float startTarget = contribution.targetPdf;
    float currentSolidAngle = giSolidAngleTarget(surface, current, contribution);
    bool moved = false;
    for (uint step = 0; step < params.giMutations; ++step) {
        const uint hash = pcgHash(pixelSeed ^ pcgHash(params.frameIndex ^ pcgHash(step ^ 0x47494D55u)));
        const float angle =
            params.mutationAngleMax * exp(-log(params.mutationAngleMax / params.mutationAngleMin) * hashToUnitFloat(hash));
        const float turn = 2.0 * kPi * hashToUnitFloat(pcgHash(hash ^ 0x9E3779B9u));
        const float u = hashToUnitFloat(pcgHash(hash ^ 0x7F4A7C15u));
        const float3 tangent = perpendicularUnit(direction);
        const float3 bitangent = cross(direction, tangent);
        const float3 proposed =
            normalize(cos(angle) * direction + sin(angle) * (cos(turn) * tangent + sin(turn) * bitangent));
        if (dot(proposed, surface.geometricNormal) <= 0.0 || terminatorOffsetAmount(surface, proposed) > 0.0) {
            continue;
        }
        // Past any thin glass (M10 step 3): the proposal is the point beyond, which the shading dims by the panes.
        const PaneWalk walk = tracePath(scene, surface.rayOrigin, proposed, kMipZero,
                                        restirRaySeed(pixelSeed, params.frameIndex, kGiMutationSegment + step), false);
        const PathHit hit = walk.hit;
        if (!hit.hit || walk.blocked) {
            continue;
        }
        const RestirSurface point = buildPathSurface(params, pathHit(params, hit), proposed);
        if (point.needsLayers()) {
            needsLayers = true;
            return false;
        }
        GiReservoir proposal = current;
        if (!cacheEndedPoint(params, surface, point, proposed, proposal.radiance)) {
            continue;
        }
        proposal.position = point.position;
        proposal.normal = point.geometricNormal;
        proposal.rough = point.bsdf.narrowAlpha() >= params.giRoughAlpha;
        const GiContribution proposalContribution = evaluateGiSample(surface, proposal, true);
        if (!proposalContribution.valid) {
            continue;
        }
        const float proposalSolidAngle = giSolidAngleTarget(surface, proposal, proposalContribution);
        if (!(u * currentSolidAngle < proposalSolidAngle)) {
            continue;
        }
        current = proposal;
        contribution = proposalContribution;
        currentSolidAngle = proposalSolidAngle;
        direction = proposed;
        moved = true;
    }
    if (moved) {
        current.contributionWeight = reservoir.contributionWeight * startTarget / contribution.targetPdf;
        reservoir = current;
    }
    return moved;
}

// One thread's shading. False, with nothing written, where a surface's layers need the layered pipeline
// (RestirSurface::needsLayers).
bool giShadeThread(RestirParams* params, uint2 thread) {
    uint2 pixel;
    if (!indirectThreadPixel(params, thread, pixel)) {
        return true;
    }
    const uint pixelIndex = pixel.y * params.size.x + pixel.x;
    const RestirSurface surface = loadSurface(params, pixelIndex);
    if (surface.needsLayers()) {
        return false;
    }
    if (!surface.reflects || surface.bsdf.mirrorAlpha() < kNearMirrorAlpha || surface.glass) {
        return true;
    }
    const uint2 target = params.indirectResolution == kIndirectFull ? pixel : thread;
    const uint index = giTracedIndex(params, target);
    GiReservoir reservoir = loadGiReservoir(params.giReservoirs, index);
    if (reservoir.valid && reservoir.cacheEnd && params.giMutations != 0) {
        bool needsLayers = false;
        const bool moved = mutateGiSample(params, surface, restirPixelSeed(params, pixel), reservoir, needsLayers);
        if (needsLayers) {
            return false;
        }
        if (moved) {
            storeGiReservoir(params.giReservoirs, index, reservoir); // what the next frame reuses
        }
    }
    float3 diffuse = float3(0.0);
    float3 specular = float3(0.0);
    float hitDistance = 0.0;
    float3 sampleDirection = float3(0.0); // toward the sample point, for the denoiser's normal detail (decision 0091)
    if (reservoir.valid) {
        const GiContribution contribution = evaluateGiSample(surface, reservoir, true);
        if (contribution.valid) {
            // Through thin glass (M10 step 3) the reconnection is dimmed by the panes' transmittance: a sample's
            // radiance is what leaves its point, and its weight counts the chance a path passed the panes
            // (passes.Indirect's firstChance), so reuse and the pixel's own path agree.
            float3 panes = float3(1.0);
            if (params.thinGlass != 0) {
                panes = lightTransmittance(sceneTables(params), surface, reservoir.position,
                                           giFacingNormal(reservoir, surface.position),
                                           restirRaySeed(restirPixelSeed(params, pixel), params.frameIndex,
                                                         kGiMutationSegment))
                            .value;
            }
            diffuse = contribution.diffuse * reservoir.contributionWeight * panes;
            specular = contribution.specular * reservoir.contributionWeight * panes;
            hitDistance = contribution.distance;
            sampleDirection = (reservoir.position - surface.position) / max(contribution.distance, 1e-20);
        }
    }
    const BsdfAlbedos albedos = surface.bsdf.albedos(surface.woLocal);
    const float3 diffuseDemodulated = demodulate(diffuse, albedos.diffuse);
    gStorageImages[params.indirectDiffuse][target] = float4(diffuseDemodulated, 1.0);
    if (params.denoise.normalDetail != 0) {
        gStorageImages[params.denoise.indirectDirection][target] =
            float4(irradianceVector(diffuseDemodulated, sampleDirection, surface.frame.normal), 0.0);
    }
    gStorageImages[params.indirectSpecular][target] = float4(demodulate(specular, albedos.specular), hitDistance);
    if (params.indirect == 0) {
        return true; // no composite wanted (RealtimeSettings::lightComposites)
    }
    const float4 sum = float4(diffuse + specular, 1.0);
    if (params.indirectResolution == kIndirectFull) {
        gStorageImages[params.indirect][pixel] = sum;
        return true;
    }
    for (uint i = 0; i < 4; ++i) {
        const uint2 blockPixel = 2 * thread + uint2(i & 1u, i >> 1);
        if (all(blockPixel < params.size)) {
            gStorageImages[params.indirect][blockPixel] = sum;
        }
    }
    return true;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 thread = threadId.xy;
    if (!giShadeThread(params, thread)) {
        listContinuation(params, kContinuationGiShade, thread);
    }
}

// The threads that met a material with layers, whole, in the pipeline with their code (decision 0250). A fixed dispatch,
// as passes.Indirect's continuePaths.
[shader("compute")]
[numthreads(64, 1, 1)]
void listed(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint count = params.continuationCounts[kContinuationGiShade];
    for (uint i = threadId.x; i < count; i += params.continuationStride) {
        giShadeThread(params, listedThread(params, i));
    }
}
