// Shadow depth pass (mesh-shader casters): mirrors `shadow.slang` exactly
// (depth-only, alpha-tested moments output), but for `MeshletMesh` casters,
// mirroring `meshlet.slang`'s mesh-stage transform instead of
// `geometry.slang`'s vertex stage. Kept in its own file for the same reason
// `meshlet.slang` is separate from `geometry.slang`: a mesh-shader pipeline
// and a vertex-input pipeline must not share a render-pass instance on this
// project's Intel Arc test hardware (see `CLAUDE.md`'s "Known issue" and
// `renderer.rs`'s classic/meshlet pass split).

import material;
import mesh_data;
import bindless;

// A plain push-constant value, not a buffer-device-address pointer — see
// `shadow.slang`'s `PushConstants.lightViewProj` doc comment.
struct PushConstants {
  column_major float4x4 lightViewProj;
  Material *materials;
  Vertex *vertices;
  MeshletDescriptor *meshlets;
  uint *meshletVertices;
  uint *meshletTriangles;
  MeshletInstance *instance;
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

struct VertexOutput {
  float4 clipPosition : SV_Position;
  float2 uv : TEXCOORD;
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
    output.clipPosition = mul(pc.lightViewProj, worldPosition);
    output.uv = vertex.uv;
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

  float z = input.clipPosition.z;
  return float2(z, z * z);
}
