// Tonemap pass: a fullscreen triangle that reads the HDR resolve target
// written by geometry.slang's fragment stage and maps it down to LDR before
// the swapchain's SRGB format applies the linear->sRGB OETF on store.
//
// Positions are generated from the vertex index rather than a vertex buffer
// (a single oversized triangle covering the whole screen, clipped by the
// viewport), so this pass needs no vertex/index buffers bound.
//
// Set 0 is the engine-wide bindless descriptor buffer (same convention as
// geometry.slang): the HDR resolve view is registered into the bindless
// `SampledImage2D` binding (`VulkanDevice::register_external_image_view`,
// called by `Renderer::new`/`resize`) rather than living in its own
// per-pass descriptor set, and read here via a push-constant index instead
// of a fixed binding.

import fullscreen;
import bindless;

typedef FullscreenVertex VertexOutput;

[shader("vertex")]
VertexOutput vertexMain(uint vertexIndex : SV_VertexID)
{
    return fullscreenTriangle(vertexIndex);
}

struct PushConstants
{
    uint hdrIndex;
    uint samplerIndex;
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

// Narkowicz 2015 ACES filmic fit; cheap, well-behaved approximation of the
// full ACES tonemap curve, operating directly on linear HDR color.
float3 acesFilmic(float3 color)
{
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return saturate((color * (a * color + b)) / (color * (c * color + d) + e));
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    // `pc.hdrIndex`/`pc.samplerIndex` are the same for every invocation of
    // this fullscreen triangle (dynamically uniform), so — unlike
    // `geometry.slang`'s per-instance material textures — no
    // `NonUniformResourceIndex` is needed here.
    float3 hdrColor = gTextures[pc.hdrIndex].Sample(gSamplers[pc.samplerIndex], input.uv).rgb;
    return float4(acesFilmic(hdrColor), 1.0);
}
