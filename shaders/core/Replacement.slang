// Primary surface replacement (plan: Real-time frame pipeline, Primary surface replacement; the design notes, "Step 9 in detail"): where the primary ray meets a mirror, pass 5 continues it to the first
// surface that isn't one, and that surface fills the hit buffer. For planar mirrors what the camera sees is the
// replaced surface through an affine unfolding A(x) = M (x - e) + c from its world space into the camera's: c the
// camera, e the virtual eye (the camera reflected back through the mirrors) and M the product of the mirrors'
// Householder reflections. Every pass that rebuilds a replaced pixel's surface takes its view direction from e, and
// projects a point to the screen through A. The per-pixel record keeps e, M (as ±R(q)) and the mirrors' throughput.
// Source: NVIDIA RTX Remix, src/dxvk/shaders/rtx/algorithm/geometry_resolver.slangh (MIT; read 2026-10-28): the PSR
// loop's accumulated transform, the virtual hit along the camera ray and motion rotated by that transform.

import core.Packing;

struct Replacement {
    bool replaced;
    float3 eye;        // the virtual eye, in the replaced surface's world space; the camera where not replaced
    float3x3 toCamera; // M: a direction in that space to the camera's (orthogonal); the identity where not replaced
    float3 throughput; // the mirrors' reflectance along the path; 1 where not replaced
    uint mirrors;      // how many mirrors and glass faces the primary ray crossed
    // The primary ray refracted through solid glass (M10 step 2, stage 3 part 3; refractView), which leaves light the
    // replaced surface can't hold (the glass's reflections, passes.PrimaryRays).
    bool glass;
    // Light-only emitters (decision 0100) the primary ray passed after its near-mirrors (the metal plan's stage 2,
    // the design notes), through their throughput, in stored units: the light a replaced
    // near-mirror owns in place of its light sampling (decision 0130). 0 without.
    float3 glow;
    // How much wider the pixel's footprint is at the replaced surface than a flat mirror chain would make it (curved
    // mirrors' ray cones, passes.PrimaryRays): the camera's texture LOD there scales by it, so a convex mirror's
    // reflection reads the mip its footprint covers (specular antialiasing, decision 0130). 1 without.
    float footprintScale;
};

// The camera's own view: no mirror crossed.
// The lobe filter's tiles (shared/LobeFilter.h's VCPT_LOBE_TILE, which an import can't carry): a pixel's tile, row by
// row, VCPT_LOBE_TILE pixels square.
static const uint kLobeTile = 8;

uint lobeTileIndex(uint2 pixel, uint2 size) {
    const uint tilesX = (size.x + kLobeTile - 1) / kLobeTile;
    return (pixel.y / kLobeTile) * tilesX + pixel.x / kLobeTile;
}

Replacement noReplacement(float3 camera) {
    Replacement view;
    view.replaced = false;
    view.eye = camera;
    view.toCamera = float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    view.throughput = float3(1.0);
    view.mirrors = 0;
    view.glass = false;
    view.glow = float3(0.0);
    view.footprintScale = 1.0;
    return view;
}

// The view after one more mirror, the plane through `point` with unit normal `normal` (in the current view's space),
// reflectance `reflectance`: A' = A ∘ R with R the plane's reflection, so e' = R(e) and M' = M H, H = I - 2 n nᵀ.
Replacement reflectView(Replacement view, float3 point, float3 normal, float3 reflectance) {
    Replacement next = view;
    next.replaced = true;
    next.eye = view.eye - 2.0 * dot(view.eye - point, normal) * normal;
    const float3x3 householder = float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0) -
                                 2.0 * float3x3(normal * normal.x, normal * normal.y, normal * normal.z);
    next.toCamera = mul(view.toCamera, householder);
    next.throughput = view.throughput * reflectance;
    next.mirrors = view.mirrors + 1;
    return next;
}

// The view after a refraction at `point` (M10 step 2, stage 3 part 3), which turns the ray from `incident` to
// `refracted` (unit, both along the ray) and passes `transmittance` of its light. A refraction is no plane's mirror
// image, so the unfolding takes it as the rotation Q about the crossing point that turns the one direction into the
// other: e' = p + Q (e - p) and M' = M Qᵀ, which keeps the view direction exact at the replaced point (normalize(y - e)
// is the last segment's direction) and the flat unfolding's virtual point at the path's length along the camera ray.
// Q by Rodrigues' formula in the form c I + [k]x + k kᵀ / (1 + c), k = incident x refracted, c their cosine, which
// needs no division by |k| (a refraction turns the ray by less than 90 degrees, so c > 0).
// Source: NVIDIA RTX Remix, geometry_resolver.slangh (MIT; read 2026-12-02): the transmission continuation's
// accumulated rotation and its virtual hit at the accumulated distance.
Replacement refractView(Replacement view, float3 point, float3 incident, float3 refracted, float3 transmittance) {
    const float3 k = cross(incident, refracted);
    const float c = dot(incident, refracted);
    const float3x3 skew = float3x3(0.0, -k.z, k.y, k.z, 0.0, -k.x, -k.y, k.x, 0.0);
    const float3x3 q = float3x3(c, 0.0, 0.0, 0.0, c, 0.0, 0.0, 0.0, c) + skew +
                       float3x3(k * k.x, k * k.y, k * k.z) / max(1.0 + c, 1e-6);
    Replacement next = view;
    next.replaced = true;
    next.glass = true;
    next.eye = point + mul(q, view.eye - point);
    next.toCamera = mul(view.toCamera, transpose(q));
    next.throughput = view.throughput * transmittance;
    next.mirrors = view.mirrors + 1;
    return next;
}

// A(x): a point in the replaced surface's space where the camera sees it, unfolded into the camera's space (the
// virtual point: Remix's virtual hit), for projection with either frame's camera.
float3 toCameraSpace(Replacement view, float3 camera, float3 point) {
    return mul(view.toCamera, point - view.eye) + camera;
}

// M v: a direction or displacement in the replaced surface's space, in the camera's.
float3 directionToCamera(Replacement view, float3 direction) {
    return mul(view.toCamera, direction);
}

// Mᵀ v: a direction in the camera's space (the camera's right, up or forward), in the replaced surface's.
float3 directionFromCamera(Replacement view, float3 direction) {
    return mul(direction, view.toCamera);
}

// The rotation quaternion (x, y, z, w) of a rotation matrix, w >= 0.
// Source: Shepperd, "Quaternion from Rotation Matrix", Journal of Guidance and Control 1(3), 1978 (the largest of the
// four diagonal combinations picks the stable formula).
float4 quaternionFromRotation(float3x3 m) {
    const float trace = m[0][0] + m[1][1] + m[2][2];
    float4 q;
    if (trace > 0.0) {
        const float s = 2.0 * sqrt(1.0 + trace);
        q = float4((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, 0.25 * s);
    } else if (m[0][0] > m[1][1] && m[0][0] > m[2][2]) {
        const float s = 2.0 * sqrt(1.0 + m[0][0] - m[1][1] - m[2][2]);
        q = float4(0.25 * s, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s);
    } else if (m[1][1] > m[2][2]) {
        const float s = 2.0 * sqrt(1.0 + m[1][1] - m[0][0] - m[2][2]);
        q = float4((m[0][1] + m[1][0]) / s, 0.25 * s, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s);
    } else {
        const float s = 2.0 * sqrt(1.0 + m[2][2] - m[0][0] - m[1][1]);
        q = float4((m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, 0.25 * s, (m[1][0] - m[0][1]) / s);
    }
    q = normalize(q);
    return q.w < 0.0 ? -q : q;
}

// The rotation matrix of a unit quaternion (x, y, z, w).
float3x3 rotationFromQuaternion(float4 q) {
    const float x = q.x, y = q.y, z = q.z, w = q.w;
    return float3x3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
                    2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
                    2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y));
}

// Two components in [-1, 1] as snorm16 in one word, x low.
uint packTwoSnorm16(float2 value) {
    const int2 quantized = int2(round(clamp(value, -1.0, 1.0) * 32767.0));
    return (uint(quantized.x) & 0xFFFFu) | (uint(quantized.y) << 16);
}

float2 unpackTwoSnorm16(uint packed) {
    const int2 quantized = int2(int(packed << 16) >> 16, int(packed) >> 16);
    return max(float2(quantized) / 32767.0, -1.0);
}

// RGB in one word as a shared exponent, 9 bits of mantissa each (non-negative, up to 65408).
// Source: the OpenGL EXT_texture_shared_exponent specification (RGB9_E5's encoding, exponent bias 15).
uint packRgb9e5(float3 rgb) {
    const float maximum = 65408.0; // (511 / 512) * 2^16
    const float3 c = clamp(rgb, 0.0, maximum);
    const float largest = max(c.x, max(c.y, c.z));
    int exponent = max(-16, int(floor(log2(max(largest, 1e-30))))) + 1 + 15;
    float scale = exp2(float(exponent - 15 - 9));
    if (int(floor(largest / scale + 0.5)) == 512) {
        exponent += 1;
        scale *= 2.0;
    }
    const uint3 mantissa = uint3(floor(c / scale + 0.5));
    return mantissa.x | (mantissa.y << 9) | (mantissa.z << 18) | (uint(exponent) << 27);
}

float3 unpackRgb9e5(uint packed) {
    const float scale = exp2(float(int(packed >> 27) - 15 - 9));
    return float3(float(packed & 0x1FFu), float((packed >> 9) & 0x1FFu), float((packed >> 18) & 0x1FFu)) * scale;
}

// The 32-byte record, two uint4: [0] = e (three floats), throughput's r and g as halves; [1] = q as four snorm16 (two
// words), throughput's b as a half (bits 0-15) with the mirror count (bits 16-22), the glass bit (23), M's
// determinant's sign (bit 24:
// set for -1, M = -R(q)), the footprint scale's log2 in eighths from -4 (bits 25-31), and the glow as RGB9E5. Written only where the pixel's hit record is marked replaced
// (core.Scene's markReplaced); M has determinant (-1)^mirrors, so the sign bit is the count's parity, kept explicit.
// snorm16 rotations are within about 3e-5 radians: under 0.1 pixel at 1440p.
void encodeReplacement(Replacement view, out uint4 first, out uint4 second) {
    const float3x3 m = view.toCamera;
    const float determinant = dot(m[0], cross(m[1], m[2]));
    const bool negative = determinant < 0.0;
    const float4 q = quaternionFromRotation(negative ? -m : m);
    first = uint4(asuint(view.eye.x), asuint(view.eye.y), asuint(view.eye.z),
                      packTwoHalves(view.throughput.rg));
    second = uint4(packTwoSnorm16(q.xy), packTwoSnorm16(q.zw),
                      floatToHalf(view.throughput.b) | (min(view.mirrors, 127u) << 16) | (view.glass ? (1u << 23) : 0u) |
                      (negative ? (1u << 24) : 0u) |
                      (uint(clamp(round((log2(max(view.footprintScale, 1e-6)) + 4.0) * 8.0), 0.0, 127.0)) << 25),
                      packRgb9e5(view.glow));
}

// Whether a record's chain went through glass (Replacement::glass), from its second word alone.
bool replacementGlass(uint4 second) {
    return (second.z & (1u << 23)) != 0;
}

Replacement decodeReplacement(uint4 first, uint4 second) {
    Replacement view;
    view.replaced = true;
    view.eye = asfloat(first.xyz);
    const float4 q = normalize(float4(unpackTwoSnorm16(second.x), unpackTwoSnorm16(second.y)));
    const float3x3 rotation = rotationFromQuaternion(q);
    view.toCamera = (second.z & (1u << 24)) != 0 ? -rotation : rotation;
    view.throughput = float3(unpackTwoHalves(first.w), halfToFloat(second.z & 0xFFFFu));
    view.mirrors = (second.z >> 16) & 0x7Fu;
    view.glass = replacementGlass(second);
    view.glow = unpackRgb9e5(second.w);
    view.footprintScale = exp2(float(second.z >> 25) / 8.0 - 4.0);
    return view;
}

// A pixel's view: its record where its hit record is marked replaced (`records`: two uint4 a pixel, row by row; null
// with replacement off), else the camera's.
Replacement loadReplacement(uint4* records, uint pixelIndex, bool replaced, float3 camera) {
    if (!replaced || records == nullptr) {
        return noReplacement(camera);
    }
    return decodeReplacement(records[2 * pixelIndex], records[2 * pixelIndex + 1]);
}

// The least lobe passes.PrimaryRays stores at a pixel seen in a mirror, in pixels: far under a lobe that blurs, and
// kept by a 16-bit float. A pixel replaced through glass alone stores 0. The lobe filter's mask takes the first alone:
// with every replaced pixel in it, a thin metal bar behind a pane averaged in the bright ceiling tiles beside it.
static const float kLobeMirrorMark = 1e-3;

// The standard deviation, in full-resolution pixels, of passes.LobeFilter's pyramid level k read through the cubic
// B-spline: k [1 3 3 1] steps (each 0.75 of its source's texel squared) and the B-spline's 1/3 of a level-k texel
// squared.
float lobeLevelSigma(uint level) {
    const float area = exp2(2.0 * float(level));
    return sqrt(0.25 * (area - 1.0) + area / 3.0);
}
