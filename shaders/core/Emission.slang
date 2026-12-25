// The one emission lookup (invariants 5, 6 and 8, decision 0012): every shader that needs a surface's emitted
// radiance calls this, so the stored units and the light group multiplier are applied in exactly one place.

import core.Scene;

// Stored radiance is in units of 100 cd/m²: 1.0 is 100 cd/m², the GT7 tone mapper's scale (decision 0012).
static const float kNitsPerRadianceUnit = 100.0;

// The fraction of an emitter's radiance sent at angle θ from its emitting face's normal (plan: Emission profiles):
// 1 within the inner angle, 0 from the outer angle on, smoothstep in cos θ between. 1 without a profile (equal
// cosines). The one profile function: every emission lookup applies it, through emittedRadiance, so every estimator
// sees the same light; scene/EmissionProfile is the host's copy.
float emissionProfile(GpuMaterial material, float cosTheta) {
    return emissionProfile(material.emissionCosInner, material.emissionCosOuter, cosTheta);
}

// The same from the material's two profile cosines.
float emissionProfile(float cosInner, float cosOuter, float cosTheta) {
    if (!(cosInner > cosOuter)) {
        return 1.0;
    }
    const float t = saturate((cosTheta - cosOuter) / (cosInner - cosOuter));
    return t * t * (3.0 - 2.0 * t);
}

// Emitted radiance in stored units: emissive factor times strength (nits) times the emission texture, times the
// light group's multiplier (the instance's GpuLightGroup; invariant 8), times the emission profile at `cosTheta`, the
// cosine between the emitting face's normal and the direction toward the receiver (positive for either face of a
// two-sided emitter: callers pass |cos θ|).
// `lod` is the emission texture's mip level: 0 wherever MIS is involved (light samples, BSDF-sampled hits;
// invariant 5), the ray cone's LOD only for emission the camera sees directly.
float3 emittedRadiance(GpuMaterial material, float2 uv, float lod, float3 lightGroupMultiplier, float cosTheta) {
    return emittedRadiance(material.emissiveFactor * material.emissiveStrength, material.emissionTexture, uv, lod,
                           lightGroupMultiplier, material.emissionCosInner, material.emissionCosOuter, cosTheta);
}

// The same from the material's emission fields: `emission` is its emissive factor times strength (nits), before the
// texture. For callers that keep those fields rather than the whole material (core.Lights' EmitterTriangle).
float3 emittedRadiance(float3 emission, uint emissionTexture, float2 uv, float lod, float3 lightGroupMultiplier,
                       float cosInner, float cosOuter, float cosTheta) {
    if (emissionTexture != 0) {
        // BC7 sRGB decodes to linear in the sampler; BC6H is linear already.
        emission *= sampleTexture(emissionTexture, uv, lod).rgb;
    }
    return emission * (lightGroupMultiplier * (emissionProfile(cosInner, cosOuter, cosTheta) / kNitsPerRadianceUnit));
}
