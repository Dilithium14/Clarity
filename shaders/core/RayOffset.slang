// Where a secondary ray starts so it can't hit the surface it leaves: never a fixed epsilon (CONVENTIONS.md).

// Offsets `position` along the geometric normal `normal` (pointing to the side the ray leaves from) by a few ulps in
// integer float space, which scales with the coordinate's magnitude; near the origin, where ulps are tiny, by a small
// fixed float distance instead.
// Source: Wächter and Binder, "A Fast and Robust Method for Avoiding Self-Intersection", Ray Tracing Gems (2019),
// chapter 6, listing 6-1 (origin 1/32, float_scale 1/65536, int_scale 256).
public float3 offsetRayOrigin(float3 position, float3 normal) {
    const float kOrigin = 1.0 / 32.0;
    const float kFloatScale = 1.0 / 65536.0;
    const float kIntScale = 256.0;
    const int3 integerOffset = int3(kIntScale * normal);
    const float3 shifted = asfloat(asint(position) + select(position < 0.0, -integerOffset, integerOffset));
    return select(abs(position) < kOrigin, position + kFloatScale * normal, shifted);
}
