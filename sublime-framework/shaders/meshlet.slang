// Meshlet pass: draws mesh-shaded, flat-shaded geometry via
// `VK_EXT_mesh_shader`, additive to `geometry.slang`'s classic vertex/index
// path. One mesh-shader workgroup processes exactly one meshlet
// (`cmd_draw_mesh_tasks(meshletCount, 1, 1)` dispatches one workgroup per
// meshlet); `SV_GroupID.x` selects which.
//
// No descriptor-bound SSBOs: every buffer (frame uniforms, materials, the
// shared vertex buffer, and the three meshlet buffers) is reached through a
// raw buffer-device-address pointer carried in `PushConstants`, mirroring
// `geometry.slang`'s convention exactly. `meshletTriangles` is addressed as
// `uint*` and bit-extracted a byte at a time rather than declared `uint8_t*`,
// to avoid needing `storageBuffer8BitAccess`.
//
// Shares its struct layouts and lighting/shadow math with `geometry.slang`
// via `shaders/include/` — see those files for the derivations. This pass
// samples no textures (no UV made it to `VertexOutput`), so only the scalar
// material factors (`baseColor`, `metallic`, `roughness`, `emissiveFactor`,
// `alphaMode`, `alphaCutoff`) feed this file's lighting.
//
// Set 0 is the engine-wide bindless descriptor buffer, same as
// `geometry.slang` (`create_meshlet_pipeline_layout` now includes it):
// unlike the rest of this pass, shadow receiving needs to sample the
// cascades' bindless moments textures, so this file imports `bindless`.
import material;
import frame;
import mesh_data;
import bindless;
import lighting;
import vsm;

struct PushConstants {
  FrameUniforms *frame;
  Material *materials;
  Vertex *vertices;
  MeshletDescriptor *meshlets;
  // Each element, after a meshlet's `vertexOffset`, indexes directly into
  // `vertices` (pre-shifted by `VulkanDevice::register_meshlet_mesh`).
  uint *meshletVertices;
  // Raw bytes (three per triangle, local to the meshlet's own vertex
  // range), addressed as `uint*` and bit-extracted — see file header.
  uint *meshletTriangles;
  MeshletInstance *instance;
  CascadeData *cascades;
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

struct VertexOutput {
  float4 clipPosition : SV_Position;
  float3 worldPosition : POSITION;
  float3 worldNormal : NORMAL;
  nointerpolation uint materialIndex : MATERIAL;
};

[shader("mesh")]
[numthreads(kGroupSize, 1, 1)]
[outputtopology("triangle")]
void meshMain(uint3 groupID: SV_GroupID, uint3 groupThreadID: SV_GroupThreadID,
              out vertices VertexOutput outVertices[64],
              out indices uint3 outTriangles[124]) {
  MeshletInstance instance = pc.instance[0];
  uint meshletIndex = instance.meshletBase + groupID.x;
  MeshletDescriptor desc = pc.meshlets[meshletIndex];
  SetMeshOutputCounts(desc.vertexCount, desc.triangleCount);

  float4x4 model = buildModelMatrix(instance.modelCol0, instance.modelCol1,
                                    instance.modelCol2, instance.modelCol3);

  for (uint i = groupThreadID.x; i < desc.vertexCount; i += kGroupSize) {
    uint vertexIndex = pc.meshletVertices[desc.vertexOffset + i];
    Vertex vertex = pc.vertices[vertexIndex];

    float4 worldPosition = mul(model, float4(vertex.position, 1.0));

    VertexOutput output;
    output.clipPosition = mul(pc.frame.viewProj, worldPosition);
    output.worldPosition = worldPosition.xyz;
    output.worldNormal = mul((float3x3)model, vertex.normal);
    output.materialIndex = instance.materialIndex;
    outVertices[i] = output;
  }

  for (uint t = groupThreadID.x; t < desc.triangleCount; t += kGroupSize) {
    uint byteOffset = desc.triangleOffset + t * 3;
    uint i0 = readByte(pc.meshletTriangles, byteOffset);
    uint i1 = readByte(pc.meshletTriangles, byteOffset + 1);
    uint i2 = readByte(pc.meshletTriangles, byteOffset + 2);
    outTriangles[t] = uint3(i0, i1, i2);
  }
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
  Material material = pc.materials[input.materialIndex];

  float alpha = material.baseColor.a;
  if (material.alphaMode == kAlphaModeMask && alpha < material.alphaCutoff) {
    discard;
  }

  float3 baseColor = material.baseColor.rgb;
  float roughness = clamp(material.roughness, kMinRoughness, 1.0);
  float metallic = saturate(material.metallic);

  float3 lightDirection = normalize(pc.frame.lightDirection);
  float3 normal = normalize(input.worldNormal);
  float3 viewDirection =
      normalize(pc.frame.cameraPosition - input.worldPosition);

  float shadow = sampleShadow(material, input.worldPosition,
                              pc.frame.cameraPosition, pc.cascades);
  float3 directLight =
      evaluateDirectBRDF(baseColor, metallic, roughness, normal, viewDirection,
                         lightDirection, shadow);
  float3 diffuseColor = baseColor * (1.0 - metallic);
  float3 ambient = diffuseColor * kAmbient;
  float3 emissive = material.emissiveFactor;

  float3 color = directLight + ambient + emissive;
  float outputAlpha = material.alphaMode == kAlphaModeBlend ? alpha : 1.0;
  return float4(color, outputAlpha);
}
