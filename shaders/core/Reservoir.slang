// ReSTIR DI's reservoir (plan: Real-time frame pipeline, pass 7, and ReSTIR sample measure; the design notes,
// "Reservoirs"; decision 0030). A reservoir holds one light sample as an emitter and barycentrics, which is area measure
// on the light (invariant 2: never a world position), with the resampling state around it. core/Reservoir.h is the
// host's copy of every function here, and the GPU tests compare the two.
//
// Weights follow generalized RIS: a candidate streams in with resampling weight m · p̂ · W_source, where W_source is
// 1 / p (in area measure) for a candidate with a known density, or the unbiased contribution weight of a reservoir
// it comes from, and m is its MIS weight. finalizeReservoir divides by the normalization the weights leave out: M for
// Bitterli's 1/M weights (m = 1 in the weight), 1 when the weights already include MIS weights summing to 1.
// Source: Bitterli, Wyman, Pharr, Shirley, Lefohn and Jarosz, "Spatiotemporal Reservoir Resampling for Real-time Ray
// Tracing with Dynamic Direct Lighting", SIGGRAPH 2020, §2 to 3 (algorithms 2 to 4, equation 6); Lin, Kettunen,
// Bitterli, Pantaleoni, Yuksel and Wyman, "Generalized Resampled Importance Sampling", SIGGRAPH 2022 (contribution
// weights in place of densities, MIS weights that sum to 1).

static const uint kReservoirValidBit = 0x80000000u;
static const uint kReservoirEmitterMask = 0x7FFFFFFFu;
static const uint kReservoirMaxCount = 0xFFFFu; // M and age in their packed 16 bits
static const float kBarycentricScale = 65535.0;

struct Reservoir {
    uint emitter;             // the selected sample's emitter; meaningful only when valid
    float2 barycentrics;      // (b1, b2) of the selected sample on the emitter's triangle, as quantizeBarycentrics gives
    float targetPdf;          // p̂ of the selected sample at this reservoir's surface; 0 after unpacking (recompute it)
    float weightSum;          // w_sum, the resampling weights streamed in; 0 after unpacking
    float contributionWeight; // W, after finalizeReservoir: the estimate is f(y) · W
    uint count;               // M: the candidates (or confidence) behind the selection, kept when the sample is dropped
    uint age;                 // frames the sample has lived through temporal reuse (step 6)
    bool valid;               // holds a sample
};

Reservoir emptyReservoir() {
    Reservoir reservoir;
    reservoir.emitter = 0;
    reservoir.barycentrics = float2(0.0);
    reservoir.targetPdf = 0.0;
    reservoir.weightSum = 0.0;
    reservoir.contributionWeight = 0.0;
    reservoir.count = 0;
    reservoir.age = 0;
    reservoir.valid = false;
    return reservoir;
}

// Barycentrics (b1, b2) as two unorm16 codes, b1 in the low half. b2's code is capped so the two codes sum to at most
// 65535, which keeps b0 = 1 − b1 − b2 nonnegative up to float rounding. floor(x + 0.5) rounds the same on both sides
// (Vulkan leaves round()'s halfway cases to the implementation).
uint packBarycentrics(float2 barycentrics) {
    const uint first = uint(floor(saturate(barycentrics.x) * kBarycentricScale + 0.5));
    const uint second = min(uint(floor(saturate(barycentrics.y) * kBarycentricScale + 0.5)), 0xFFFFu - first);
    return first | (second << 16);
}

float2 unpackBarycentrics(uint packed) {
    return float2(float(packed & 0xFFFFu), float(packed >> 16)) / kBarycentricScale;
}

// The barycentrics a reservoir stores for these. Candidates quantize before evaluating p̂ and f, so a sample read back
// from memory is the exact point its weights were computed for.
float2 quantizeBarycentrics(float2 barycentrics) {
    return unpackBarycentrics(packBarycentrics(barycentrics));
}

// A solid-angle density at `origin` in area measure on the light at `point`, whose unit normal is `lightNormal`:
// p_A = p_ω |cos θ_y| / ‖x − y‖² (plan: ReSTIR sample measure; invariant 2). Spherical triangle sampling and the BSDF
// candidate both pass through this before any RIS weight. Zero where the distance is zero or the result isn't finite.
float solidAngleToAreaPdf(float solidAnglePdf, float3 origin, float3 point, float3 lightNormal) {
    const float3 toOrigin = origin - point;
    const float distanceSquared = dot(toOrigin, toOrigin);
    if (!(distanceSquared > 0.0)) {
        return 0.0;
    }
    const float cosine = abs(dot(lightNormal, toOrigin)) / sqrt(distanceSquared);
    const float areaPdf = solidAnglePdf * cosine / distanceSquared;
    return isfinite(areaPdf) && areaPdf > 0.0 ? areaPdf : 0.0;
}

// One step of weighted reservoir sampling: adds `weight` to w_sum and makes the sample the selection with probability
// weight / w_sum, by u in [0, 1). A weight that isn't finite and positive adds nothing and is never selected (NaN
// guard). Leaves M alone; streamCandidate and combineReservoir count it. Returns whether the sample was selected.
// Source: Chao, "A general purpose unequal probability sampling plan", Biometrika 69(3), 1982, as Bitterli et al.
// 2020, algorithm 2, give it.
bool streamSample(inout Reservoir reservoir, uint emitter, float2 barycentrics, float targetPdf, float weight, float u) {
    if (!(weight > 0.0) || !isfinite(weight)) {
        return false;
    }
    reservoir.weightSum += weight;
    if (!(u * reservoir.weightSum < weight)) {
        return false;
    }
    reservoir.emitter = emitter;
    reservoir.barycentrics = barycentrics;
    reservoir.targetPdf = targetPdf;
    reservoir.valid = true;
    return true;
}

// A fresh candidate: one more in M, streamed with its resampling weight (p̂ / p in Bitterli's form, m · p̂ / p with MIS).
// Source: Bitterli et al. 2020, algorithm 3.
bool streamCandidate(inout Reservoir reservoir, uint emitter, float2 barycentrics, float targetPdf, float weight,
                     float u) {
    reservoir.count += 1;
    return streamSample(reservoir, emitter, barycentrics, targetPdf, weight, u);
}

// Another finalized reservoir's selection streamed in as one sample with weight p̂_here(y) · W · M, its M added to
// this one's. `targetPdfHere` is p̂ of the other's sample at this reservoir's surface. A reservoir without a sample
// still adds its M (an occluded sample was dropped, not its candidates). The result is equivalent to streaming both
// candidate streams into one reservoir, once finalized with normalization M.
// Source: Bitterli et al. 2020, algorithm 4.
bool combineReservoir(inout Reservoir reservoir, Reservoir other, float targetPdfHere, float u) {
    reservoir.count += other.count;
    if (!other.valid) {
        return false;
    }
    const float weight = targetPdfHere * other.contributionWeight * float(other.count);
    return streamSample(reservoir, other.emitter, other.barycentrics, targetPdfHere, weight, u);
}

// Drops the sample but keeps M: what visibility reuse does to an occluded sample (Bitterli et al. 2020, algorithm 5).
void dropSample(inout Reservoir reservoir) {
    reservoir.valid = false;
    reservoir.contributionWeight = 0.0;
}

// The unbiased contribution weight W = w_sum / (normalization · p̂(y)): normalization M for 1/M weights, 1 for weights
// that include MIS weights summing to 1, or a count of surfaces where the sample could have come from (Bitterli et al.
// 2020, §4's 1/Z). A reservoir whose W isn't finite and positive loses its sample (NaN guard).
// Source: Bitterli et al. 2020, equation 6.
void finalizeReservoir(inout Reservoir reservoir, float normalization) {
    const float denominator = normalization * reservoir.targetPdf;
    const float weight = reservoir.weightSum / denominator;
    if (!reservoir.valid || !(denominator > 0.0) || !(weight > 0.0) || !isfinite(weight)) {
        dropSample(reservoir);
        return;
    }
    reservoir.contributionWeight = weight;
}

// The 16-byte form (decision 0030): x the emitter in bits 0 to 30 with the valid bit 31, y the barycentrics as two
// unorm16, z W's float bits, w M in bits 0 to 15 and the age in bits 16 to 31, both saturating. A reservoir without a
// sample keeps only M and the age.
uint4 packReservoir(Reservoir reservoir) {
    const uint countAndAge = min(reservoir.count, kReservoirMaxCount) | (min(reservoir.age, kReservoirMaxCount) << 16);
    if (!reservoir.valid) {
        return uint4(0, 0, 0, countAndAge);
    }
    return uint4((reservoir.emitter & kReservoirEmitterMask) | kReservoirValidBit,
                 packBarycentrics(reservoir.barycentrics), asuint(reservoir.contributionWeight), countAndAge);
}

// p̂ and w_sum aren't stored: a consumer evaluates p̂ at its own surface (decision 0030).
Reservoir unpackReservoir(uint4 packed) {
    Reservoir reservoir = emptyReservoir();
    reservoir.valid = (packed.x & kReservoirValidBit) != 0;
    reservoir.count = packed.w & 0xFFFFu;
    reservoir.age = packed.w >> 16;
    if (reservoir.valid) {
        reservoir.emitter = packed.x & kReservoirEmitterMask;
        reservoir.barycentrics = unpackBarycentrics(packed.y);
        reservoir.contributionWeight = asfloat(packed.z);
    }
    return reservoir;
}
