// Dispersion's spectral pieces (M10 step 7, decision 0199): a path that meets dispersive glass follows one wavelength
// from there on, carrying that wavelength's RGB response as a weight, and dispersive glass refracts by the wavelength's
// own IOR. Everything else stays RGB: a material's color multiplies the weighted throughput channel by channel.

// The visible range pbrt-v4 samples, in nanometers.
static const float kWavelengthMin = 360.0;
static const float kWavelengthMax = 830.0;

// A wavelength drawn with density proportional to 1 / cosh²(0.0072 (λ − 538)), close to the luminous efficiency's
// shape, by the closed-form inverse of its distribution over [360, 830] nm; `pdf` per nanometer.
// Source: pbrt-v4, SampleVisibleWavelengths and VisibleWavelengthsPDF (Pharr, Jakob and Humphreys, 4th ed., 4.6.5).
float sampleVisibleWavelength(float u, out float pdf) {
    const float x = clamp(0.85691062 - 1.82750197 * u, -0.999999, 0.999999);
    const float wavelength = clamp(538.0 - 138.888889 * 0.5 * log((1.0 + x) / (1.0 - x)), kWavelengthMin,
                                   kWavelengthMax);
    const float c = cosh(0.0072 * (wavelength - 538.0));
    pdf = 0.0039398042 / (c * c);
    return wavelength;
}

// One lobe of the CIE matching functions' fit: a Gaussian with different widths below and above its peak.
float piecewiseGaussian(float x, float mu, float sigmaBelow, float sigmaAbove) {
    const float t = (x - mu) / (x < mu ? sigmaBelow : sigmaAbove);
    return exp(-0.5 * t * t);
}

// The CIE 1931 2° color matching functions at `wavelength` nm, by their multi-lobe fit.
// Source: Wyman, Sloan and Shirley, "Simple Analytic Approximations to the CIE XYZ Color Matching Functions", JCGT
// 2(2), 2013 (the multi-lobe fit, eq. 2).
float3 cieXyz(float wavelength) {
    const float x = 1.056 * piecewiseGaussian(wavelength, 599.8, 37.9, 31.0) +
                    0.362 * piecewiseGaussian(wavelength, 442.0, 16.0, 26.7) -
                    0.065 * piecewiseGaussian(wavelength, 501.1, 20.4, 26.2);
    const float y = 0.821 * piecewiseGaussian(wavelength, 568.8, 46.9, 40.5) +
                    0.286 * piecewiseGaussian(wavelength, 530.9, 16.3, 31.1);
    const float z = 1.217 * piecewiseGaussian(wavelength, 437.0, 11.8, 36.0) +
                    0.681 * piecewiseGaussian(wavelength, 459.0, 26.0, 13.8);
    return float3(x, y, z);
}

// Each channel's integral over [360, 830] nm of the matching functions in linear sRGB with their negative lobes
// clamped (computed offline from cieXyz at 0.001 nm steps): dividing by it makes a flat spectrum's weights average 1.
static const float3 kResponseIntegral = float3(176.177322, 115.391275, 109.370546);

// The RGB response of one wavelength, linear sRGB (Rec. 709, D65) from the CIE 1931 matching functions, negative
// lobes clamped to 0 (out-of-gamut spectral colors, which the display clips, read as the nearest displayable ones and
// no channel's weight goes negative), normalized so a flat spectrum stays white: E[response(λ) / p(λ)] = 1 in every
// channel.
// Source: IEC 61966-2-1 (sRGB), the XYZ to linear sRGB matrix.
float3 wavelengthResponse(float wavelength) {
    const float3 xyz = cieXyz(wavelength);
    const float3 rgb = float3(dot(float3(3.2404542, -1.5371385, -0.4985314), xyz),
                              dot(float3(-0.9692660, 1.8760108, 0.0415560), xyz),
                              dot(float3(0.0556434, -0.2040259, 1.0572252), xyz));
    return max(rgb, float3(0.0)) / kResponseIntegral;
}

// The real-time view through dispersive glass (decision 0200): three bands, equal thirds of the visible distribution's
// u (blue below 502.9 nm, green to 590.6, red above), one wavelength in each a frame, jittered within its band.
static const uint kDispersionBands = 3;

// Each band's response integrated over it (computed offline from wavelengthResponse at 0.001 nm steps): the three sum
// to white, so a view that doesn't disperse stays exactly its color.
static const float3 kBandResponse[kDispersionBands] = {
    float3(0.0459591, 0.0952139, 0.9909668),
    float3(0.2421392, 0.8747424, 0.0090341),
    float3(0.7119117, 0.0300502, 0.0),
};

// Each band's wavelengths at 33 evenly spaced quantiles of its dominant channel's response within it (blue, green and
// red; computed offline from wavelengthResponse): a band's color is mostly that channel's, so drawing its wavelength by
// that response weighs the wavelengths within it as the reference's integral does.
static const float kBandQuantiles[kDispersionBands][33] = {
    { 360.00, 415.13, 421.01, 424.72, 427.60, 430.03, 432.21, 434.23, 436.16, 438.03, 439.88, 441.70, 443.51, 445.30,
      447.08, 448.87, 450.65, 452.45, 454.25, 456.08, 457.94, 459.82, 461.76, 463.76, 465.86, 468.10, 470.52, 473.21,
      476.27, 479.92, 484.54, 491.00, 502.86 },
    { 502.86, 506.98, 510.54, 513.69, 516.55, 519.20, 521.67, 524.02, 526.28, 528.47, 530.62, 532.73, 534.83, 536.91,
      538.99, 541.07, 543.16, 545.27, 547.39, 549.55, 551.75, 553.99, 556.29, 558.67, 561.14, 563.73, 566.45, 569.35,
      572.47, 575.91, 579.82, 584.46, 590.57 },
    { 590.57, 592.36, 594.09, 595.79, 597.44, 599.07, 600.68, 602.26, 603.83, 605.40, 606.97, 608.54, 610.12, 611.71,
      613.33, 614.97, 616.65, 618.36, 620.13, 621.95, 623.84, 625.82, 627.90, 630.11, 632.48, 635.05, 637.87, 641.05,
      644.73, 649.18, 654.99, 663.94, 830.00 },
};

// Band `band`'s wavelength at `jitter` in [0, 1) across it, by its quantiles (piecewise linear).
float bandWavelength(uint band, float jitter) {
    const float t = clamp(jitter, 0.0, 1.0) * 32.0;
    const uint i = min(uint(t), 31u);
    return lerp(kBandQuantiles[band][i], kBandQuantiles[band][i + 1], t - float(i));
}

// The real-time paths' wavelengths (decision 0202): drawn in proportion to the sum of the three response curves, so
// each channel's weight, 3 r_c / (r_r + r_g + r_b), is at most about 3.5 at every wavelength (the visible distribution's
// reach 6.8 in blue), and a blue-noise u spreads neighboring pixels across the spectrum, whose colors the denoiser then
// averages to white. The distribution's CDF over 2 nm cells from 360 to 830 nm (computed offline from
// wavelengthResponse), sampled piecewise uniformly within a cell, whose density is then exactly the cell's.
static const uint kSpectrumCells = 235;
static const float kSpectrumCdf[kSpectrumCells + 1] = {
    0.0000000, 0.0000042, 0.0000097, 0.0000169, 0.0000264, 0.0000386, 0.0000545, 0.0000748,
    0.0001007, 0.0001337, 0.0001752, 0.0002272, 0.0002920, 0.0003722, 0.0004709, 0.0005918,
    0.0007397, 0.0009228, 0.0011499, 0.0014326, 0.0017963, 0.0022698, 0.0028868, 0.0036901,
    0.0047338, 0.0060841, 0.0078202, 0.0100338, 0.0128267, 0.0163071, 0.0205826, 0.0257520,
    0.0318956, 0.0390644, 0.0472706, 0.0564802, 0.0666095, 0.0775262, 0.0890555, 0.1009937,
    0.1131871, 0.1255409, 0.1379654, 0.1503993, 0.1627873, 0.1750737, 0.1872029, 0.1991202,
    0.2107723, 0.2221079, 0.2330807, 0.2437189, 0.2539720, 0.2637498, 0.2729819, 0.2817249,
    0.2899922, 0.2977718, 0.3050702, 0.3119101, 0.3183272, 0.3243666, 0.3300793, 0.3355192,
    0.3407403, 0.3457951, 0.3507335, 0.3556019, 0.3604437, 0.3652990, 0.3702052, 0.3751973,
    0.3803086, 0.3855704, 0.3910113, 0.3966566, 0.4025271, 0.4086385, 0.4150107, 0.4217448,
    0.4288514, 0.4363069, 0.4440796, 0.4521296, 0.4604102, 0.4688692, 0.4774514, 0.4861174,
    0.4948416, 0.5035988, 0.5123634, 0.5211094, 0.5298111, 0.5384429, 0.5469798, 0.5553972,
    0.5636714, 0.5719031, 0.5803521, 0.5890228, 0.5979086, 0.6070027, 0.6162971, 0.6257833,
    0.6354516, 0.6452914, 0.6552899, 0.6654321, 0.6757019, 0.6860825, 0.6965560, 0.7071038,
    0.7177063, 0.7283436, 0.7389950, 0.7496392, 0.7602549, 0.7708205, 0.7813141, 0.7917142,
    0.8019994, 0.8121468, 0.8221275, 0.8319124, 0.8414737, 0.8508735, 0.8601668, 0.8693079,
    0.8782539, 0.8869658, 0.8954081, 0.9035497, 0.9113637, 0.9188279, 0.9259243, 0.9326396,
    0.9389649, 0.9448951, 0.9504296, 0.9555710, 0.9603254, 0.9647019, 0.9687122, 0.9723703,
    0.9756919, 0.9786943, 0.9813958, 0.9838154, 0.9859727, 0.9878873, 0.9895788, 0.9910661,
    0.9923680, 0.9935022, 0.9944856, 0.9953343, 0.9960633, 0.9966864, 0.9972164, 0.9976651,
    0.9980429, 0.9983604, 0.9986300, 0.9988586, 0.9990517, 0.9992143, 0.9993508, 0.9994651,
    0.9995603, 0.9996395, 0.9997051, 0.9997593, 0.9998040, 0.9998407, 0.9998708, 0.9998953,
    0.9999154, 0.9999316, 0.9999448, 0.9999555, 0.9999641, 0.9999710, 0.9999765, 0.9999810,
    0.9999846, 0.9999874, 0.9999897, 0.9999915, 0.9999930, 0.9999943, 0.9999954, 0.9999962,
    0.9999969, 0.9999975, 0.9999980, 0.9999984, 0.9999987, 0.9999990, 0.9999992, 0.9999994,
    0.9999995, 0.9999996, 0.9999997, 0.9999998, 0.9999998, 0.9999999, 0.9999999, 0.9999999,
    0.9999999, 0.9999999, 1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000,
    1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000,
    1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000, 1.0000000,
    1.0000000, 1.0000000, 1.0000000, 1.0000000
};

// A wavelength by the summed response (kSpectrumCdf), its density per nanometer in `pdf`.
float sampleResponseWavelength(float u, out float pdf) {
    const float v = clamp(u, 0.0, 0.9999999);
    uint low = 0;
    uint high = kSpectrumCells;
    while (high - low > 1) { // the last cell whose CDF starts at or below v
        const uint middle = (low + high) / 2;
        if (kSpectrumCdf[middle] <= v) {
            low = middle;
        } else {
            high = middle;
        }
    }
    const float mass = kSpectrumCdf[low + 1] - kSpectrumCdf[low];
    pdf = mass / 2.0;
    const float t = mass > 0.0 ? (v - kSpectrumCdf[low]) / mass : 0.5;
    return kWavelengthMin + 2.0 * (float(low) + saturate(t));
}

// A path's weight on choosing `wavelength` with density `pdf`: its response over the density.
float3 wavelengthWeight(float wavelength, float pdf) {
    return pdf > 0.0 ? wavelengthResponse(wavelength) / pdf : float3(0.0);
}

// The IOR at `wavelength` nm of a glass whose IOR at the d line (587.6 nm) is `iorD` and whose dispersion is
// KHR_materials_dispersion's 20 / V (V the Abbe number), by the two-term Cauchy fit through n_d and V: n(λ) = A + B / λ²,
// B = (n_d − 1) / (V (1/λ_F² − 1/λ_C²)), A = n_d − B / λ_d², wavelengths in micrometers (F 486.1, C 656.3 nm). Cycles'
// Principled BSDF disperses its transmission by the same fit.
// Sources: OpenPBR Surface 1.1, eqs. 55 and 56; Blender Cycles, bsdf_microfacet.h (bsdf_glass_ior).
float dispersedIor(float iorD, float dispersion, float wavelength) {
    if (!(dispersion > 0.0) || !(wavelength > 0.0)) {
        return iorD;
    }
    const float lambdaD = 0.5876;
    const float lambdaF = 0.4861;
    const float lambdaC = 0.6563;
    const float fac = 1.0 / (1.0 / (lambdaF * lambdaF) - 1.0 / (lambdaC * lambdaC));
    const float b = (iorD - 1.0) * (dispersion / 20.0) * fac;
    const float a = iorD - b / (lambdaD * lambdaD);
    const float lambda = wavelength * 1e-3;
    return a + b / (lambda * lambda);
}
