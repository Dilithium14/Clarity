// The renderer's one descriptor set (rhi/BindlessSet.h, decision 0006). Images carry their slots; slot 0 of each
// array is reserved, so an index of 0 means "none". Storage images have no format qualifier (the compiler sets
// -default-image-format-unknown), so one array serves every float format.

[[vk::binding(0, 0)]]
Texture2D gTextures[];

[[vk::binding(1, 0)]]
RWTexture2D<float4> gStorageImages[];

[[vk::binding(2, 0)]]
SamplerState gSamplers[];

// The standard samplers' slots (rhi::SamplerSlot).
static const uint kPointClampSampler = 0;
static const uint kLinearClampSampler = 1;
static const uint kLinearRepeatSampler = 2;
static const uint kAnisotropicRepeatSampler = 3; // up to 16x (decision 0062)
