// Geometry pass: draws instanced, flat-shaded cubes.
//
// Matrix convention: both `FrameUniforms.viewProj` and the per-instance model
// columns are uploaded verbatim from glam's column-major storage
// (`Mat4::to_cols_array`), so `viewProj` is declared `column_major` and the
// per-vertex model matrix is rebuilt from four column vectors via
// `transpose(float4x4(col0, col1, col2, col3))` (HLSL/Slang's
// matrix-from-vectors constructor fills rows, so transposing recovers the
// original columns).
//
// Per-frame globals live in a `FrameUniforms` buffer (one slice per frame in
// flight, written from the CPU each frame), materials live in a parallel
// `Material` array buffer, and per-instance data (model transform + resolved
// material index) lives in a third array buffer — all three reached through
// raw buffer-device-address pointers carried in `PushConstants`, so growing
// any of them never needs a push-constant-size bump. There's no per-instance
// vertex-attribute binding at all; `vertexMain` indexes `pc.instances`
// directly using the absolute instance index (see below), the same
// convention `meshlet.slang` uses for its own per-draw instance data.
//
// Set 0 is the engine-wide bindless descriptor buffer (`BindlessDescriptors`
// in `bindless.rs`), shared via `include/bindless.slang`. Bindings 1/2/4
// (storage images, cube images, comparison samplers) aren't declared there
// since this shader never reads them — the pipeline layout still reserves
// all five (`BindlessDescriptors::layout`).
import material;
import frame;
import bindless;
import lighting;
import vsm;

struct PushConstants {
  FrameUniforms *frame;
  Material *materials;
  InstanceData *instances;
  CascadeData *cascades;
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
  float3 worldPosition : POSITION;
  float3 worldNormal : NORMAL;
  float2 uv : TEXCOORD;
  nointerpolation uint materialIndex : MATERIAL;
};

[shader("vertex")]
VertexOutput vertexMain(
    VertexInput input, uint instanceID: SV_InstanceID,
    // SV_InstanceID is zero-based *per draw call* (same HLSL contract that
    // requires subtracting gl_BaseVertex for SV_VertexID — see the
    // `shader_draw_parameters` note in `vk_device.rs`), but every
    // `DrawIndexedIndirectCommand` in the frame's multi-draw-indirect batch
    // shares this one push constant, so `pc.instances` is one flat array
    // covering every draw. Recovering the absolute index needs the raw
    // BaseInstance builtin too (from the same `shader_draw_parameters`
    // feature); Slang exposes it via the `SV_StartInstanceLocation` semantic
    // (confirmed against Slang's own GLSL-compat module, which maps it to
    // `gl_BaseInstance`) rather than a `[[vk::builtin]]` attribute.
    int baseInstance: SV_StartInstanceLocation) {
  InstanceData instance = pc.instances[uint(baseInstance) + instanceID];

  float4x4 model = buildModelMatrix(instance.modelCol0, instance.modelCol1,
                                    instance.modelCol2, instance.modelCol3);
  float4 worldPosition = mul(model, float4(input.position, 1.0));

  VertexOutput output;
  output.clipPosition = mul(pc.frame.viewProj, worldPosition);
  output.worldPosition = worldPosition.xyz;
  output.worldNormal = mul((float3x3)model, input.normal);
  output.uv = input.uv;
  output.materialIndex = instance.materialIndex;
  return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
  Material material = pc.materials[input.materialIndex];
  SamplerState sampler = gSamplers[kSamplerIndex];

  float4 baseColorSample =
      gTextures[NonUniformResourceIndex(material.baseColorIndex)].Sample(
          sampler, input.uv);
  // glTF metallic-roughness packing: G = roughness, B = metallic.
  float3 metallicRoughnessSample =
      gTextures[NonUniformResourceIndex(material.metallicRoughnessIndex)]
          .Sample(sampler, input.uv)
          .rgb;
  float ao = gTextures[NonUniformResourceIndex(material.aoIndex)]
                 .Sample(sampler, input.uv)
                 .r;
  float3 normalSample = gTextures[NonUniformResourceIndex(material.normalIndex)]
                                .Sample(sampler, input.uv)
                                .rgb *
                            2.0 -
                        1.0;
  float3 emissiveSample =
      gTextures[NonUniformResourceIndex(material.emissiveIndex)]
          .Sample(sampler, input.uv)
          .rgb;

  float alpha = material.baseColor.a * baseColorSample.a;
  if (material.alphaMode == kAlphaModeMask && alpha < material.alphaCutoff) {
    discard;
  }

  float3 baseColor = material.baseColor.rgb * baseColorSample.rgb;
  float roughness =
      clamp(material.roughness * metallicRoughnessSample.g, kMinRoughness, 1.0);
  float metallic = saturate(material.metallic * metallicRoughnessSample.b);

  float3 geometricNormal = normalize(input.worldNormal);
  float3x3 tbn = tangentBasis(input.worldPosition, geometricNormal, input.uv);
  float3 normal = normalize(mul(normalSample, tbn));

  float3 lightDirection = normalize(pc.frame.lightDirection);
  float3 viewDirection =
      normalize(pc.frame.cameraPosition - input.worldPosition);

  float shadow = sampleShadow(material, input.worldPosition,
                              pc.frame.cameraPosition, pc.cascades);
  float3 directLight =
      evaluateDirectBRDF(baseColor, metallic, roughness, normal, viewDirection,
                         lightDirection, shadow);
  float3 diffuseColor = baseColor * (1.0 - metallic);
  float3 ambient = diffuseColor * kAmbient * ao;
  float3 emissive = material.emissiveFactor * emissiveSample;

  float3 color = directLight + ambient + emissive;
  float outputAlpha = material.alphaMode == kAlphaModeBlend ? alpha : 1.0;
  return float4(color, outputAlpha);
}
