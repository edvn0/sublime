// Tonemap pass: a fullscreen triangle that reads the HDR resolve target
// written by geometry.slang's fragment stage and maps it down to LDR before
// the swapchain's SRGB format applies the linear->sRGB OETF on store.
//
// Positions are generated from the vertex index rather than a vertex buffer
// (a single oversized triangle covering the whole screen, clipped by the
// viewport), so this pass needs no vertex/index buffers bound.

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float2 uv : TEXCOORD;
};

[shader("vertex")]
VertexOutput vertexMain(uint vertexIndex : SV_VertexID)
{
    float2 uv = float2((vertexIndex << 1) & 2, vertexIndex & 2);

    VertexOutput output;
    output.uv = uv;
    output.clipPosition = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return output;
}

[[vk::binding(0, 0)]]
Sampler2D hdrTexture;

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
    float3 hdrColor = hdrTexture.Sample(input.uv).rgb;
    return float4(acesFilmic(hdrColor), 1.0);
}
