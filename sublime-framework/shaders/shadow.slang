// Shadow depth pass (classic, vertex-input casters): renders one cascade's
// VSM moments `(depth, depth^2)` into an RG32F color attachment, from the
// light's point of view (`pc.lightViewProj`), for every instance whose
// material set `SHADOW_FLAG_CASTS` (`renderer.rs`'s `shadow_draw_ranges`
// picks which of `pc.instances` those are).
//
// Deliberately depth-only and lighting-free: no normal/PBR sampling, no
// `FrameUniforms` (the light has its own view-projection, not the camera's).
// Shares `Material`/`InstanceData` with `geometry.slang` via
// `shaders/include/material.slang` (same underlying buffers, reached through
// the same buffer-device-address convention) even though most `Material`
// fields go unused here — only `baseColorIndex`/`alphaMode`/`alphaCutoff`
// matter, for alpha-testing `Mask`/`Blend` casters the same way the color
// pass does, so e.g. leaves cast leaf-shaped shadows rather than solid
// rectangles.

import material;
import bindless;

// A plain push-constant value (not a buffer-device-address pointer): unlike
// `FrameUniforms`, a new `lightViewProj` is pushed before every cascade's
// draw (`Renderer::render`), so there's no per-frame buffer to point into.
struct PushConstants {
  column_major float4x4 lightViewProj;
  Material *materials;
  InstanceData *instances;
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

struct VertexInput {
  float3 position : POSITION;
  float3 normal : NORMAL;
  float2 uv : TEXCOORD;
};

struct VertexOutput {
  float4 clipPosition : SV_Position;
  float2 uv : TEXCOORD;
  nointerpolation uint materialIndex : MATERIAL;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input, uint instanceID: SV_InstanceID,
                        int baseInstance: SV_StartInstanceLocation) {
  InstanceData instance = pc.instances[uint(baseInstance) + instanceID];

  float4x4 model = buildModelMatrix(instance.modelCol0, instance.modelCol1,
                                    instance.modelCol2, instance.modelCol3);
  float4 worldPosition = mul(model, float4(input.position, 1.0));

  VertexOutput output;
  output.clipPosition = mul(pc.lightViewProj, worldPosition);
  output.uv = input.uv;
  output.materialIndex = instance.materialIndex;
  return output;
}

[shader("fragment")]
float2 fragmentMain(VertexOutput input) : SV_Target {
  Material material = pc.materials[input.materialIndex];

  if (material.alphaMode != kAlphaModeOpaque) {
    float alpha = material.baseColor.a *
                  gTextures[NonUniformResourceIndex(material.baseColorIndex)]
                      .Sample(gSamplers[kSamplerIndex], input.uv)
                      .a;
    if (alpha < material.alphaCutoff) {
      discard;
    }
  }

  // `SV_Position.z` in the fragment stage is already the post-perspective-
  // divide, viewport-mapped depth — linear here since `pc.lightViewProj`'s
  // projection half is orthographic (see `compute_cascades`), so it's usable
  // directly as the VSM depth moment with no extra transform.
  float z = input.clipPosition.z;
  return float2(z, z * z);
}
