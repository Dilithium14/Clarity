// Camera rays, the same as core/Math.h's cameraRay on the host: camera space follows glTF (looking down -z, +y up,
// +x right), pixel (0, 0) is the top-left corner and a pixel's center is at +0.5.

public struct CameraRay {
    public float3 origin;
    public float3 direction; // unit length
};

// Where a world point lands in pixel coordinates for this camera: cameraRay's inverse ((0, 0) the top-left corner, a
// pixel's center at +0.5). A point behind the camera lands at (-16384, -16384), far outside any image.
public float2 cameraPixel(float3x4 viewToWorld, float tanHalfFovY, uint2 size, float3 world) {
    const float3 offset = world - float3(viewToWorld[0][3], viewToWorld[1][3], viewToWorld[2][3]);
    // The view-to-world rotation is orthonormal: its transpose takes world directions to view space.
    const float3 view = float3(dot(float3(viewToWorld[0][0], viewToWorld[1][0], viewToWorld[2][0]), offset),
                               dot(float3(viewToWorld[0][1], viewToWorld[1][1], viewToWorld[2][1]), offset),
                               dot(float3(viewToWorld[0][2], viewToWorld[1][2], viewToWorld[2][2]), offset));
    if (!(view.z < 0.0)) {
        return float2(-16384.0);
    }
    const float aspect = float(size.x) / float(size.y);
    const float ndcX = view.x / (-view.z * tanHalfFovY * aspect);
    const float ndcY = view.y / (-view.z * tanHalfFovY);
    return float2(0.5 * (ndcX + 1.0) * float(size.x), 0.5 * (1.0 - ndcY) * float(size.y));
}

public CameraRay cameraRay(float3x4 viewToWorld, float tanHalfFovY, uint2 size, float2 pixel) {
    const float aspect = float(size.x) / float(size.y);
    const float ndcX = 2.0 * pixel.x / float(size.x) - 1.0;
    const float ndcY = 1.0 - 2.0 * pixel.y / float(size.y);
    const float3 viewDirection = float3(ndcX * tanHalfFovY * aspect, ndcY * tanHalfFovY, -1.0);
    CameraRay ray;
    ray.origin = float3(viewToWorld[0][3], viewToWorld[1][3], viewToWorld[2][3]);
    ray.direction = normalize(mul(viewToWorld, float4(viewDirection, 0.0)));
    return ray;
}
