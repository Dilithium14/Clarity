// Tone mapping for display (plan: Real-time frame pipeline › Tone mapping; decisions 0058 and 0059): Polyphony
// Digital's GT7 operator, the default, ported from their sample; AgX and Khronos PBR Neutral for comparison; and the
// Rec.709 / Rec.2020 conversions around them.
//
// Every function takes exposed values in frame buffer units, where 1.0 is 100 cd/m² (GT7's convention, and the
// engine's stored units times the exposure: decision 0012).

// Linear Rec.709 to linear Rec.2020, and back. Source: ITU-R BT.2087-0 (2015), the RGB-to-RGB matrices of its
// Annex 1, to 15 digits.
public float3 rec709ToRec2020(float3 rgb) {
    return float3(dot(rgb, float3(0.627403914928241, 0.329283038616285, 0.043313046455474)),
                  dot(rgb, float3(0.069097289358233, 0.919540395075459, 0.011362315566308)),
                  dot(rgb, float3(0.016391438875150, 0.088013307877226, 0.895595253247624)));
}

public float3 rec2020ToRec709(float3 rgb) {
    return float3(dot(rgb, float3(1.660491002108435, -0.587641138788550, -0.072849863319885)),
                  dot(rgb, float3(-0.124550474521591, 1.132899897125960, -0.008349422604369)),
                  dot(rgb, float3(-0.018150763354905, -0.100578898008007, 1.118729661363012)));
}

// The functions below up to Gt7ToneMapper follow the sample function by function, with the same constants and the same
// order of operations, so a GPU test can hold the port to the sample's own output (third_party/gt7).
// Source: Polyphony Digital, GT7 tone mapping sample 1.0 (2025-08-10, MIT), for Yasutomi, Suzuki and Uchimura,
// "Driving Toward Reality: Physically Based Tone Mapping and Perceptual Fidelity in Gran Turismo 7", SIGGRAPH 2025
// Physically Based Shading course.

static const float kGt7ReferenceLuminance = 100.0; // cd/m² for 1.0 in the frame buffer
static const float kGt7SdrPaperWhite = 250.0;      // cd/m²

float gt7SmoothStep(float x, float edge0, float edge1) {
    const float t = (x - edge0) / (edge1 - edge0);
    if (x < edge0) {
        return 0.0;
    }
    if (x > edge1) {
        return 1.0;
    }
    return t * t * (3.0 - 2.0 * t);
}

// SMPTE ST 2084 (PQ), normalized signal to frame buffer value, as the sample's eotfSt2084 (exponent scale 1).
float gt7EotfSt2084(float n) {
    n = clamp(n, 0.0, 1.0);
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    const float pqC = 10000.0;
    const float np = pow(n, 1.0 / m2);
    float l = max(np - c1, 0.0);
    l = l / (c2 - c3 * np);
    l = pow(l, 1.0 / m1);
    return l * pqC / kGt7ReferenceLuminance;
}

// Frame buffer value to normalized PQ signal, as the sample's inverseEotfSt2084. Negative values (which the sample
// would turn into NaN) count as 0; the operator never produces them from non-negative input.
float gt7InverseEotfSt2084(float v) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    const float pqC = 10000.0;
    const float y = max(v * kGt7ReferenceLuminance, 0.0) / pqC;
    const float ym = pow(y, m1);
    return exp2(m2 * (log2(c1 + c2 * ym) - log2(1.0 + c3 * ym)));
}

// ICtCp from linear Rec.2020 and back. Source: ITU-T T.302 (the sample's coefficients).
float3 gt7RgbToICtCp(float3 rgb) {
    const float l = (rgb.x * 1688.0 + rgb.y * 2146.0 + rgb.z * 262.0) / 4096.0;
    const float m = (rgb.x * 683.0 + rgb.y * 2951.0 + rgb.z * 462.0) / 4096.0;
    const float s = (rgb.x * 99.0 + rgb.y * 309.0 + rgb.z * 3688.0) / 4096.0;
    const float lPQ = gt7InverseEotfSt2084(l);
    const float mPQ = gt7InverseEotfSt2084(m);
    const float sPQ = gt7InverseEotfSt2084(s);
    return float3((2048.0 * lPQ + 2048.0 * mPQ) / 4096.0, (6610.0 * lPQ - 13613.0 * mPQ + 7003.0 * sPQ) / 4096.0,
                  (17933.0 * lPQ - 17390.0 * mPQ - 543.0 * sPQ) / 4096.0);
}

float3 gt7ICtCpToRgb(float3 ictCp) {
    const float l = ictCp.x + 0.00860904 * ictCp.y + 0.11103 * ictCp.z;
    const float m = ictCp.x - 0.00860904 * ictCp.y - 0.11103 * ictCp.z;
    const float s = ictCp.x + 0.560031 * ictCp.y - 0.320627 * ictCp.z;
    const float lLin = gt7EotfSt2084(l);
    const float mLin = gt7EotfSt2084(m);
    const float sLin = gt7EotfSt2084(s);
    return float3(max(3.43661 * lLin - 2.50645 * mLin + 0.0698454 * sLin, 0.0),
                  max(-0.79133 * lLin + 1.9836 * mLin - 0.192271 * sLin, 0.0),
                  max(-0.0259499 * lLin - 0.0989137 * mLin + 1.12486 * sLin, 0.0));
}

// GT7's operator, set up for one display: the sample's GT7ToneMapping with its GTToneMappingCurveV2.
public struct Gt7ToneMapper {
    float sdrCorrectionFactor;
    float framebufferLuminanceTarget;
    float framebufferLuminanceTargetUcs;
    // The curve ("GT Tone Mapping" with a convergent shoulder).
    float peakIntensity;
    float alpha;
    float midPoint;
    float linearSection;
    float toeStrength;
    float kA;
    float kB;
    float kC;
    float blendRatio;
    float fadeStart;
    float fadeEnd;

    [mutating]
    void initializeCurve(float monitorIntensity, float curveAlpha, float grayPoint, float linearPart, float toe) {
        peakIntensity = monitorIntensity;
        alpha = curveAlpha;
        midPoint = grayPoint;
        linearSection = linearPart;
        toeStrength = toe;
        const float k = (linearSection - 1.0) / (alpha - 1.0);
        kA = peakIntensity * linearSection + peakIntensity * k;
        kB = -peakIntensity * k * exp(linearSection / k);
        kC = -1.0 / (k * peakIntensity);
    }

    float evaluateCurve(float x) {
        if (x < 0.0) {
            return 0.0;
        }
        const float weightLinear = gt7SmoothStep(x, 0.0, midPoint);
        const float weightToe = 1.0 - weightLinear;
        const float shoulder = kA + kB * exp(x * kC);
        if (x < linearSection * peakIntensity) {
            const float toeMapped = midPoint * pow(x / midPoint, toeStrength);
            return weightToe * toeMapped + weightLinear * x;
        }
        return shoulder;
    }

    [mutating]
    void initializeParameters(float physicalTargetLuminance) {
        framebufferLuminanceTarget = physicalTargetLuminance / kGt7ReferenceLuminance;
        initializeCurve(framebufferLuminanceTarget, 0.25, 0.538, 0.444, 1.280);
        blendRatio = 0.6;
        fadeStart = 0.98;
        fadeEnd = 1.16;
        framebufferLuminanceTargetUcs = gt7RgbToICtCp(float3(framebufferLuminanceTarget)).x;
    }

    // Linear Rec.2020 frame buffer values in; out, in SDR, [0, 1] ready for the sRGB encoding (after the conversion
    // back to Rec.709), in HDR, [0, the display's peak / 100] ready for PQ.
    public float3 apply(float3 rgb) {
        const float3 ucs = gt7RgbToICtCp(rgb);
        const float3 skewedRgb = float3(evaluateCurve(rgb.x), evaluateCurve(rgb.y), evaluateCurve(rgb.z));
        const float3 skewedUcs = gt7RgbToICtCp(skewedRgb);
        const float chromaScale = 1.0 - gt7SmoothStep(ucs.x / framebufferLuminanceTargetUcs, fadeStart, fadeEnd);
        const float3 scaledUcs = float3(skewedUcs.x, ucs.y * chromaScale, ucs.z * chromaScale);
        const float3 scaledRgb = gt7ICtCpToRgb(scaledUcs);
        const float3 blended = (1.0 - blendRatio) * skewedRgb + blendRatio * scaledRgb;
        return sdrCorrectionFactor * min(blended, float3(framebufferLuminanceTarget));
    }
};

// For an SDR display: tone mapped against the 250 cd/m² paper white, then scaled so that white is 1.0.
public Gt7ToneMapper gt7Sdr() {
    Gt7ToneMapper mapper;
    mapper.sdrCorrectionFactor = kGt7ReferenceLuminance / kGt7SdrPaperWhite;
    mapper.initializeParameters(kGt7SdrPaperWhite);
    return mapper;
}

// For an HDR display of the given peak luminance, 250 to 10,000 cd/m².
public Gt7ToneMapper gt7Hdr(float peakLuminance) {
    Gt7ToneMapper mapper;
    mapper.sdrCorrectionFactor = 1.0;
    mapper.initializeParameters(peakLuminance);
    return mapper;
}

// AgX (Troy Sobotka's, as in Blender), base contrast and no look: linear Rec.709 in, where 0.18 is middle gray; linear
// Rec.709 in [0, 1] out.
// Sources: Filament's AgX (google/filament pull request 7236, Rec.2020 primaries and its inset and outset matrices) as
// ported to three.js r170 (tonemapping_pars_fragment, MIT); the sigmoid is the sixth-order fit from
// iolite-engine.com, "Minimal AgX Implementation" (2023).
public float3 agxToneMap(float3 rgb) {
    // The matrices are three.js's, column by column.
    const float3 insetColumn0 = float3(0.856627153315983, 0.0951212405381588, 0.0482516061458583);
    const float3 insetColumn1 = float3(0.137318972929847, 0.761241990602591, 0.101439036467562);
    const float3 insetColumn2 = float3(0.11189821299995, 0.0767994186031903, 0.811302368396859);
    const float3 outsetColumn0 = float3(1.1271005818144368, -0.11060664309660323, -0.016493938717834573);
    const float3 outsetColumn1 = float3(-0.1413297634984383, 1.157823702216272, -0.016493938717834257);
    const float3 outsetColumn2 = float3(-0.14132976349843826, -0.11060664309660294, 1.2519364065950405);
    const float minEv = -12.47393; // log2(2^-10 * 0.18)
    const float maxEv = 4.026069;  // log2(2^6.5 * 0.18)

    float3 color = rec709ToRec2020(max(rgb, float3(0.0)));
    color = insetColumn0 * color.x + insetColumn1 * color.y + insetColumn2 * color.z;
    color = log2(max(color, float3(1e-10)));
    color = saturate((color - minEv) / (maxEv - minEv));
    const float3 x2 = color * color;
    const float3 x4 = x2 * x2;
    color = 15.5 * x4 * x2 - 40.14 * x4 * color + 31.96 * x4 - 6.868 * x2 * color + 0.4298 * x2 + 0.1191 * color -
            0.00232;
    color = outsetColumn0 * color.x + outsetColumn1 * color.y + outsetColumn2 * color.z;
    color = pow(max(color, float3(0.0)), float3(2.2));
    return saturate(rec2020ToRec709(color));
}

// Khronos PBR Neutral: linear Rec.709 in, where 1.0 is white; linear Rec.709 in [0, 1] out. Base colors under unit
// light come out unchanged up to 0.76, then highlights compress toward white.
// Source: Khronos Group, "PBR Neutral" reference implementation (KhronosGroup/ToneMapping, pbrNeutral.glsl,
// Apache-2.0).
public float3 pbrNeutralToneMap(float3 color) {
    const float startCompression = 0.8 - 0.04;
    const float desaturation = 0.15;
    color = max(color, float3(0.0));
    const float x = min(color.x, min(color.y, color.z));
    const float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
    color -= offset;
    const float peak = max(color.x, max(color.y, color.z));
    if (peak < startCompression) {
        return color;
    }
    const float d = 1.0 - startCompression;
    const float newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    const float g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return lerp(color, float3(newPeak), g);
}
