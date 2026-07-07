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
// in `bindless.rs`): `gTextures[]`/`gSamplers[]` below are unbounded runtime
// arrays covering every live `ImageViewHandle`/`SamplerHandle` at once, bound
// once per frame via `BindlessDescriptors::bind` rather than per-draw
// descriptor sets. Bindings 1/2/4 (storage images, cube images, comparison
// samplers) aren't declared here since this shader never reads them — the
// pipeline layout still reserves all five (`BindlessDescriptors::layout`).
[[vk::binding(0, 0)]]
Texture2D<float4> gTextures[];
[[vk::binding(3, 0)]]
SamplerState gSamplers[];
// The only sampler `main.rs` registers, which is therefore always bindless
// slot 0 (the samplers pool assigns slots in registration order) — a single
// shared sampler for every bindless texture read here, so it doesn't need
// its own per-instance index or push-constant slot.
static const uint kSamplerIndex = 0;

struct FrameUniforms {
  column_major float4x4 viewProj;
  float3 cameraPosition;
  float timeSeconds;
  float deltaSeconds;
};

// Surface shading parameters, indexed by each instance's resolved material
// index (per-instance override, or the mesh's default material otherwise).
// Metallic-roughness PBR (glTF convention): `baseColor`/`metallic`/
// `roughness` are the BRDF inputs, `alphaMode`/`alphaCutoff` select how
// `baseColor.a` (times the sampled base-color texture's alpha) is used.
// `baseColorIndex`/`metallicRoughnessIndex`/`aoIndex`/`normalIndex`/
// `emissiveIndex` are bindless `gTextures[]` slots; every material gets one
// of each — materials that don't register a real texture for a channel just
// carry that channel's well-known default slot (`DEFAULT_BASE_COLOR_INDEX`
// etc., `material.rs`), which reads as a neutral value for that channel
// (white/white/flat/black). Must match `material.rs::Material` field-for-field
// and `meshlet.slang`'s copy of this same struct.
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
static const uint kAlphaModeOpaque = 0;
static const uint kAlphaModeMask = 1;
static const uint kAlphaModeBlend = 2;

// Matches `vertex.rs::InstanceData`'s tight, no-padding layout exactly: model
// matrix compressed to its top 3 rows per column (dropping the bottom row,
// always (0,0,0,1) for an affine transform) plus the resolved material index.
struct InstanceData {
  float3 modelCol0;
  float3 modelCol1;
  float3 modelCol2;
  float3 modelCol3;
  uint materialIndex;
};

struct PushConstants {
  FrameUniforms *frame;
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

  float4x4 model = transpose(float4x4(
      float4(instance.modelCol0, 0.0), float4(instance.modelCol1, 0.0),
      float4(instance.modelCol2, 0.0), float4(instance.modelCol3, 1.0)));
  float4 worldPosition = mul(model, float4(input.position, 1.0));

  VertexOutput output;
  output.clipPosition = mul(pc.frame.viewProj, worldPosition);
  output.worldPosition = worldPosition.xyz;
  output.worldNormal = mul((float3x3)model, input.normal);
  output.uv = input.uv;
  output.materialIndex = instance.materialIndex;
  return output;
}

static const float3 kLightColor = float3(1.0, 0.98, 0.92);
static const float3 kAmbient = float3(0.28, 0.30, 0.34);

// Orbit speed (radians/sec) and height of the sun's circle above the XZ plane.
static const float kSunOrbitSpeed = 0.5;
static const float kSunOrbitHeight = 0.6;

float3 sunDirection(float timeSeconds) {
  float angle = timeSeconds * kSunOrbitSpeed;
  return normalize(float3(cos(angle), kSunOrbitHeight, sin(angle)));
}

// Builds a tangent basis on the fly from screen-space derivatives of
// world position and UV (Christian Schuler's "normal mapping without
// precomputed tangents" trick), so `Vertex` doesn't need a tangent
// attribute purely to support `Material.normalIndex`.
float3x3 tangentBasis(float3 worldPosition, float3 normal, float2 uv) {
  float3 dp1 = ddx(worldPosition);
  float3 dp2 = ddy(worldPosition);
  float2 duv1 = ddx(uv);
  float2 duv2 = ddy(uv);

  float3 dp2perp = cross(dp2, normal);
  float3 dp1perp = cross(normal, dp1);
  float3 tangent = dp2perp * duv1.x + dp1perp * duv2.x;
  float3 bitangent = dp2perp * duv1.y + dp1perp * duv2.y;

  float invMax = rsqrt(max(dot(tangent, tangent), dot(bitangent, bitangent)));
  return float3x3(tangent * invMax, bitangent * invMax, normal);
}

static const float kPi = 3.14159265;
// Floor on roughness/NdotV/NdotL denominators so a fully smooth surface or a
// grazing angle never divides by (near-)zero.
static const float kMinRoughness = 0.045;
static const float kMinDenominator = 1e-4;

// Trowbridge-Reitz/GGX normal distribution function.
float distributionGGX(float nDotH, float roughness) {
  float a = roughness * roughness;
  float a2 = a * a;
  float nDotH2 = nDotH * nDotH;
  float denom = nDotH2 * (a2 - 1.0) + 1.0;
  return a2 / max(kPi * denom * denom, kMinDenominator);
}

// Schlick-GGX geometry (self-shadowing) term for one direction, combined via
// `geometrySmith` for the view/light pair (Smith's height-correlated form).
float geometrySchlickGGX(float nDotX, float roughness) {
  float r = roughness + 1.0;
  float k = (r * r) / 8.0;
  return nDotX / max(nDotX * (1.0 - k) + k, kMinDenominator);
}

float geometrySmith(float nDotV, float nDotL, float roughness) {
  return geometrySchlickGGX(nDotV, roughness) * geometrySchlickGGX(nDotL, roughness);
}

// Fresnel-Schlick approximation of the Fresnel reflectance term.
float3 fresnelSchlick(float cosTheta, float3 f0) {
  return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target {
  Material material = pc.materials[input.materialIndex];
  SamplerState sampler = gSamplers[kSamplerIndex];

  float4 baseColorSample = gTextures[NonUniformResourceIndex(material.baseColorIndex)]
                                .Sample(sampler, input.uv);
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
  float3 emissiveSample = gTextures[NonUniformResourceIndex(material.emissiveIndex)]
                        .Sample(sampler, input.uv)
                        .rgb;

  float alpha = material.baseColor.a * baseColorSample.a;
  if (material.alphaMode == kAlphaModeMask && alpha < material.alphaCutoff) {
    discard;
  }

  float3 baseColor = material.baseColor.rgb * baseColorSample.rgb;
  float roughness = clamp(material.roughness * metallicRoughnessSample.g, kMinRoughness, 1.0);
  float metallic = saturate(material.metallic * metallicRoughnessSample.b);

  float3 geometricNormal = normalize(input.worldNormal);
  float3x3 tbn = tangentBasis(input.worldPosition, geometricNormal, input.uv);
  float3 normal = normalize(mul(normalSample, tbn));

  float3 lightDirection = sunDirection(pc.frame.timeSeconds);
  float3 viewDirection =
      normalize(pc.frame.cameraPosition - input.worldPosition);
  float3 halfVector = normalize(lightDirection + viewDirection);

  float nDotL = max(dot(normal, lightDirection), 0.0);
  float nDotV = max(dot(normal, viewDirection), kMinDenominator);
  float nDotH = max(dot(normal, halfVector), 0.0);
  float vDotH = max(dot(viewDirection, halfVector), 0.0);

  // Dielectrics reflect ~4% at normal incidence; metals tint the reflectance
  // by their base color and contribute no diffuse term.
  float3 diffuseColor = baseColor * (1.0 - metallic);
  float3 f0 = lerp(float3(0.04, 0.04, 0.04), baseColor, metallic);

  float distribution = distributionGGX(nDotH, roughness);
  float geometry = geometrySmith(nDotV, nDotL, roughness);
  float3 fresnel = fresnelSchlick(vDotH, f0);

  float3 specular =
      (distribution * geometry * fresnel) / max(4.0 * nDotV * nDotL, kMinDenominator);
  // Energy conservation: whatever the Fresnel term reflects specularly
  // doesn't also get diffused.
  float3 diffuse = (1.0 - fresnel) * diffuseColor / kPi;

  float3 directLight = (diffuse + specular) * kLightColor * nDotL;
  float3 ambient = diffuseColor * kAmbient * ao;
  float3 emissive = material.emissiveFactor * emissiveSample;

  float3 color = directLight + ambient + emissive;
  float outputAlpha = material.alphaMode == kAlphaModeBlend ? alpha : 1.0;
  return float4(color, outputAlpha);
}
