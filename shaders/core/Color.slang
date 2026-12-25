// Color encodings for display.

// The sRGB transfer function, encoding. Source: IEC 61966-2-1:1999.
public float3 linearToSrgb(float3 linear) {
    return select(linear <= 0.0031308, linear * 12.92, 1.055 * pow(max(linear, 0.0), 1.0 / 2.4) - 0.055);
}

// RGB to YCoCg (luma, orange chroma, green chroma) and back, exactly inverse: the final resolve clips its history in
// YCoCg, where luma and chroma separate.
// Source: Malvar and Sullivan, "YCoCg-R: A Color Space with RGB Reversibility and Low Dynamic Range", JVT-I014, 2003.
public float3 rgbToYCoCg(float3 c) {
    return float3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b);
}

public float3 yCoCgToRgb(float3 c) {
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}
