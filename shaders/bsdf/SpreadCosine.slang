// The clamped cosine convolved with a von Mises-Fisher lobe of normals, g(mu, s): the diffuse shading of a normal map
// texel whose normals spread (the design notes, step 1). mu is the cosine between the light and
// the texel's mean normal, s = sqrt(1 - r) the cooker's normal spread, r the normals' mean length. g(1, s) is about r,
// and g's integral over the sphere is pi for every s: light from all around shades as it did.
//
// Convolving the clamped cosine with a normalized vMF lobe of concentration kappa equals the irradiance a surface of
// normal mu_axis receives from a normalized spherical Gaussian light of sharpness kappa, which Hill fitted in closed
// form. Against the exact integral (tools/lutgen/spread_cosine.py): within 1% for mu >= 0.5 up to s = 0.5 (5% at
// s = 0.8), and for the carpet's s = 0.25 up to 3% high at mu = 0.2 and 12% at mu = 0.05, in the grazing band. A
// 17 x 33 table of the exact integral, dynamically indexed, cost 2.6 to 5.5 ms a frame (the array copied into each
// thread's local memory in every pass that evaluates the BSDF).
// Sources: Han, Sun, Ramamoorthi and Grinspun, "Frequency Domain Normal Map Filtering", SIGGRAPH 2007 (normal map
// filtering as the BRDF convolved with the texel's normal distribution; the vMF's mean length, eq. 16; kappa after
// Banerjee et al. 2005); Hill's fitted SG irradiance, as published in Pettineo, "SG Series Part 3: Diffuse Lighting From
// an SG Light Source", 2016 (SGIrradianceFitted).

// The vMF lobe's concentration for a spread s, from its mean length r = 1 - s^2 (Banerjee et al.'s approximation of
// coth(kappa) - 1 / kappa = r, as Han et al.'s algorithm 1).
float spreadConcentration(float s) {
    const float r = 1.0 - s * s;
    const float r2 = r * r;
    return r2 < 1.0 ? max((3.0 * r - r * r2) / (1.0 - r2), 1e-4) : 1e9;
}

// The fit's terms that depend on s alone (an exponential and two divides), computed once per surface with the view
// (StandardBsdf::outgoing), so each evaluation is left a square root, a reciprocal square root and a few multiplies.
// Two floats, not the four the evaluation uses: a larger view grew what the GI spatial reuse pass keeps across its
// rays (0.25 ms at Sponza with the spread off).
static const float kSpreadFitC0 = 0.36;
struct SpreadCosineTerms {
    float scale;
    float bias;
};

// No spread: g = saturate(mu). Callers test the spread before reading the terms; these keep them defined.
SpreadCosineTerms noSpreadCosineTerms() {
    SpreadCosineTerms terms;
    terms.scale = 1.0;
    terms.bias = 0.0;
    return terms;
}

SpreadCosineTerms spreadCosineTerms(float s) {
    const float kappa = spreadConcentration(s);
    const float eml = exp(-kappa);
    const float em2l = eml * eml;
    const float rl = 1.0 / kappa;
    SpreadCosineTerms terms;
    terms.scale = 1.0 + 2.0 * em2l - rl;
    terms.bias = (eml - em2l) * rl - em2l;
    return terms;
}

// g(mu, s) for mu in [-1, 1], from s's terms.
float spreadCosine(float mu, SpreadCosineTerms terms) {
    const float c1 = 1.0 / (4.0 * kSpreadFitC0);
    const float t = max(1.0 - terms.scale, 1e-24);
    const float x = sqrt(t);
    const float x0 = kSpreadFitC0 * mu;
    const float x1 = c1 * x;
    const float n = x0 + x1;
    const float y = abs(x0) <= x1 ? n * n * rsqrt(t) : saturate(mu);
    return terms.scale * y + terms.bias;
}

// g(mu, s) for mu in [-1, 1] and s in (0, 1].
float spreadCosine(float mu, float s) {
    return spreadCosine(mu, spreadCosineTerms(s));
}

// The diffuse lobe's factor for a spread s at the incoming cosine mu, g(mu, s) / mu, with mu floored at
// kSpreadCosineFloor: g(0, s) > 0, so the ratio grows without bound toward the horizon, and the cosine-sampled diffuse
// lobe's weights with it. The floor bounds the factor (at most 2.8 at s = 0.3, 4.4 at s = 0.6) for up to 1.2% of the
// light a hemisphere receives from all around (tools/lutgen/spread_cosine.py, measured 2026-11-28).
static const float kSpreadCosineFloor = 0.05;
float spreadCosineRatio(float mu, SpreadCosineTerms terms) {
    const float floored = max(mu, kSpreadCosineFloor);
    return spreadCosine(floored, terms) / floored;
}

float spreadCosineRatio(float mu, float s) {
    return spreadCosineRatio(mu, spreadCosineTerms(s));
}
