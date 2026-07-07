// Separable Gaussian blur pass for VSM shadow moments: a fullscreen triangle
// (vertex stage copied verbatim from `tonemap.slang`'s, same reasoning —
// covers the whole screen/target, clipped by the viewport, no vertex/index
// buffers needed) that samples `pc.sourceIndex` at 9 taps along
// `pc.texelStep` and writes the weighted-sum moments back out.
//
// Bound twice per cascade by `Renderer::render` (horizontal, then vertical),
// ping-ponging between a cascade's persistent moments target and the shared
// blur scratch target — see `renderer.rs`'s `shadow_moments_images`/
// `shadow_blur_scratch_images` doc comments.

import fullscreen;
import bindless;

typedef FullscreenVertex VertexOutput;

[shader("vertex")]
VertexOutput vertexMain(uint vertexIndex: SV_VertexID) {
  return fullscreenTriangle(vertexIndex);
}

struct PushConstants {
  uint sourceIndex;
  uint samplerIndex;
  float2 texelStep;
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

// Normalized 9-tap Gaussian, sigma ~= 2 (offsets -4..4 texels along
// `pc.texelStep`), a fixed/small kernel — plenty to soften VSM moments
// without costing much per fullscreen pixel.
static const int kBlurTapCount = 9;
static const float kBlurWeights[kBlurTapCount] = {
  0.028532, 0.067234, 0.124009, 0.179044, 0.202360,
  0.179044, 0.124009, 0.067234, 0.028532,
};

[shader("fragment")]
float2 fragmentMain(VertexOutput input) : SV_Target {
  // `pc.sourceIndex`/`pc.samplerIndex` are dynamically uniform across this
  // fullscreen triangle's invocations, same reasoning as `tonemap.slang`
  // — no `NonUniformResourceIndex` needed.
  SamplerState sampler = gSamplers[pc.samplerIndex];
  float2 moments = float2(0.0, 0.0);
  for (int i = 0; i < kBlurTapCount; ++i) {
    float offset = float(i - kBlurTapCount / 2);
    float2 uv = input.uv + pc.texelStep * offset;
    moments +=
        kBlurWeights[i] * gTextures[pc.sourceIndex].Sample(sampler, uv).rg;
  }
  return moments;
}
