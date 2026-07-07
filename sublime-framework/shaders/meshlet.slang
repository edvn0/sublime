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
// Not self-contained by choice: duplicates `geometry.slang`'s lighting logic
// rather than sharing a module, to keep this additive path isolated (see
// CLAUDE.md's "out of scope" notes).

struct FrameUniforms {
  column_major float4x4 viewProj;
  float3 cameraPosition;
  float timeSeconds;
  float deltaSeconds;
};

// Mirrors `geometry.slang`'s `Material` struct field-for-field (and
// `material.rs::Material` beneath both) — see file header for why this isn't
// a shared module. This pass samples no textures (no UV made it to
// `VertexOutput`, no bindless bindings declared below), so the
// `*Index` texture slots are unused here; only the scalar factors
// (`baseColor`, `metallic`, `roughness`, `emissiveFactor`, `alphaMode`,
// `alphaCutoff`) feed this file's lighting.
struct Material {
  float4 baseColor;
  float3 emissiveFactor;
  float metallic;
  float roughness;
  float alphaCutoff;
  uint alphaMode;
  uint baseColorIndex;
  uint metallicRoughnessIndex;
  uint normalIndex;
  uint aoIndex;
  uint emissiveIndex;
};

// Mirrors `material::AlphaMode`'s `u32` repr exactly.
static const uint kAlphaModeMask = 1;
static const uint kAlphaModeBlend = 2;

// Matches `vertex.rs::Vertex`'s tight 24-byte layout exactly.
struct Vertex {
  float3 position;
  float3 normal;
  float2 uv;
};

// Matches `mesh.rs::MeshletDescriptor`'s layout exactly.
struct MeshletDescriptor {
  uint vertexOffset;
  uint triangleOffset;
  uint vertexCount;
  uint triangleCount;
};

// Per-draw instance data, reached through the push constant's `instance`
// pointer rather than embedded directly in `PushConstants`: a Vulkan
// push-constant block's own fields are laid out with std430-style alignment
// (a `float3` here would force 16-byte-aligned padding after the six leading
// pointers), whereas structs reached through a buffer-device-address pointer
// use Slang's tightly-packed "natural" layout — matching `InstanceData` in
// `vertex.rs`/`geometry.slang` exactly, with no padding to keep in sync by
// hand.
struct MeshletInstance {
  float3 modelCol0;
  float3 modelCol1;
  float3 modelCol2;
  float3 modelCol3;
  uint materialIndex;
  // Added to SV_GroupID.x to select this draw's first meshlet in the
  // shared `meshlets` buffer.
  uint meshletBase;
};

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
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

// One thread per meshlet vertex/triangle slot; 64 covers the max vertex
// count in one pass and the max triangle count (124) in two.
static const uint kGroupSize = 64;

struct VertexOutput {
  float4 clipPosition : SV_Position;
  float3 worldPosition : POSITION;
  float3 worldNormal : NORMAL;
  nointerpolation uint materialIndex : MATERIAL;
};

// Reads the byte at `byteOffset` out of a buffer addressed as `uint*`.
uint readByte(uint *words, uint byteOffset) {
  uint word = words[byteOffset / 4];
  uint shift = (byteOffset % 4) * 8;
  return (word >> shift) & 0xFFu;
}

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

  float4x4 model = transpose(float4x4(
      float4(instance.modelCol0, 0.0), float4(instance.modelCol1, 0.0),
      float4(instance.modelCol2, 0.0), float4(instance.modelCol3, 1.0)));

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

// Mirrors `geometry.slang`'s lighting exactly (kept in sync by hand — see
// file header for why this isn't a shared module).
static const float3 kLightColor = float3(1.0, 0.98, 0.92);
static const float3 kAmbient = float3(0.28, 0.30, 0.34);
static const float kSunOrbitSpeed = 0.5;
static const float kSunOrbitHeight = 0.6;

float3 sunDirection(float timeSeconds) {
  float angle = timeSeconds * kSunOrbitSpeed;
  return normalize(float3(cos(angle), kSunOrbitHeight, sin(angle)));
}

static const float kPi = 3.14159265;
static const float kMinRoughness = 0.045;
static const float kMinDenominator = 1e-4;

// Mirrors `geometry.slang`'s GGX Cook-Torrance BRDF terms exactly (see its
// comments for the derivation of each), kept in sync by hand.
float distributionGGX(float nDotH, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float nDotH2 = nDotH * nDotH;
  float denom = nDotH2 * (a2 - 1.0) + 1.0;
  return a2 / max(kPi * denom * denom, kMinDenominator);
}

float geometrySchlickGGX(float nDotX, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  return nDotX / max(nDotX * (1.0 - k) + k, kMinDenominator);
}

float geometrySmith(float nDotV, float nDotL, float roughness) {
  return geometrySchlickGGX(nDotV, roughness) * geometrySchlickGGX(nDotL, roughness);
}

float3 fresnelSchlick(float cosTheta, float3 f0) {
  return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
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

  float3 lightDirection = sunDirection(pc.frame.timeSeconds);
  float3 normal = normalize(input.worldNormal);
  float3 viewDirection =
      normalize(pc.frame.cameraPosition - input.worldPosition);
  float3 halfVector = normalize(lightDirection + viewDirection);

  float nDotL = max(dot(normal, lightDirection), 0.0);
  float nDotV = max(dot(normal, viewDirection), kMinDenominator);
  float nDotH = max(dot(normal, halfVector), 0.0);
  float vDotH = max(dot(viewDirection, halfVector), 0.0);

  float3 diffuseColor = baseColor * (1.0 - metallic);
  float3 f0 = lerp(float3(0.04, 0.04, 0.04), baseColor, metallic);

  float distribution = distributionGGX(nDotH, roughness);
  float geometry = geometrySmith(nDotV, nDotL, roughness);
  float3 fresnel = fresnelSchlick(vDotH, f0);

  float3 specular =
      (distribution * geometry * fresnel) / max(4.0 * nDotV * nDotL, kMinDenominator);
  float3 diffuse = (1.0 - fresnel) * diffuseColor / kPi;

  float3 directLight = (diffuse + specular) * kLightColor * nDotL;
  float3 ambient = diffuseColor * kAmbient;
  float3 emissive = material.emissiveFactor;

  float3 color = directLight + ambient + emissive;
  float outputAlpha = material.alphaMode == kAlphaModeBlend ? alpha : 1.0;
  return float4(color, outputAlpha);
}
