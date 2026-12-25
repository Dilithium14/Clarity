// The denoiser's input (plan: Real-time frame pipeline, pass 10, "Direct and indirect light are summed per lobe first";
// the design notes, "Denoiser input"; M8 step 4): per pixel, 7d's demodulated direct light
// plus 8c's demodulated indirect light, diffuse and specular apart, with the specular hit distance; fireflies clamped
// (a switch: the clamp is a bias, measured); written for temporal accumulation (10b).
//
// At full resolution 8c's light is the pixel's own; at half resolution passes.RestirCommon's filledIndirect, a joint
// bilateral fill from the traced pixels around it (decision 0058: both resolutions work with the denoiser).

import core.Bindless;
import passes.RestirCommon;

// A signal's level (passes.RestirCommon's signalLevel), exposed, clamped at `limit` (0: no clamp) by scaling, so its hue
// stays.
// Source: NVIDIA NRD's REBLUR and RELAX anti-firefly (structure only, decision 0030: luminance-based suppression before
// the image's statistics see the outlier).
float3 clampFirefly(float3 light, float exposure, float limit) {
    const float exposed = signalLevel(light) * exposure;
    return limit > 0.0 && exposed > limit ? light * (limit / exposed) : light;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 threadId: SV_DispatchThreadID, uniform RestirParams* params) {
    const uint2 pixel = threadId.xy;
    if (any(pixel >= params.size)) {
        return;
    }
    float3 diffuse = gStorageImages[params.diffuse][pixel].rgb;
    const float4 directSpecular = gStorageImages[params.specular][pixel];
    float3 specular = directSpecular.rgb;
    float hitDistance = directSpecular.a; // 7d's light sample's distance
    const bool normalDetail = params.denoise.normalDetail != 0;
    float3 diffuseDirection = normalDetail ? gStorageImages[params.denoise.directDirection][pixel].rgb : float3(0.0);
    if (params.indirectBounces > 0) {
        const IndirectLight indirect = params.indirectResolution == kIndirectFull ? indirectAt(params, pixel)
                                                                                    : filledIndirect(params, pixel);
        diffuse += indirect.diffuse;
        diffuseDirection += indirect.diffuseDirection;
        // The hit distance, for virtual motion, is the bounce ray's wherever it has one: that ray follows the BSDF's
        // lobe, so on a mirror it's the distance to what the mirror shows. The light sample's distance is the light
        // ReSTIR picked, which on a near-mirror is mostly not the light reflected there, and choosing between the two
        // by brightness made the distance jump from frame to frame: the virtual read then took history from the wrong
        // place, and on a flat mirror its confidence test can't tell (2026-11-09, the Backrooms' metal cube: the
        // ceiling lights' reflections trailed behind a moving camera). Source: NVIDIA NRD's REBLUR, which reprojects
        // specular history by the specular ray's own hit distance (read for structure only, decision 0030).
        if (indirect.hitDistance > 0.0) {
            hitDistance = indirect.hitDistance;
        }
        specular += indirect.specular;
    }
    diffuse = all(isfinite(diffuse)) ? diffuse : float3(0.0); // the NaN check reports them; history never takes them
    specular = all(isfinite(specular)) ? specular : float3(0.0);
    diffuseDirection = all(isfinite(diffuseDirection)) ? diffuseDirection : float3(0.0);
    // The fixed clamp scales the light, so it scales the light's irradiance vector alike.
    const float diffuseLevel = signalLevel(diffuse);
    diffuse = clampFirefly(diffuse, params.exposure, params.denoise.fireflyLimit);
    if (diffuseLevel > 0.0) {
        diffuseDirection *= signalLevel(diffuse) / diffuseLevel;
    }
    specular = clampFirefly(specular, params.exposure, params.denoise.fireflyLimit);
    gStorageImages[params.denoise.inputDiffuse][pixel] = float4(diffuse, 1.0);
    if (normalDetail) {
        gStorageImages[params.denoise.inputDirection][pixel] = float4(diffuseDirection, 0.0);
    }
    gStorageImages[params.denoise.inputSpecular][pixel] = float4(specular, isfinite(hitDistance) ? hitDistance : 0.0);
}
