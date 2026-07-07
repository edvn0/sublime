// Shared material/instance data, mirrored field-for-field by
// `material.rs::Material` and `vertex.rs::InstanceData` on the Rust side.
// Imported by every pass that reads material or per-instance transform data
// (`geometry`, `meshlet`, `shadow`, `shadow_meshlet`).

// Metallic-roughness PBR (glTF convention): `baseColor`/`metallic`/
// `roughness` are the BRDF inputs, `alphaMode`/`alphaCutoff` select how
// `baseColor.a` (times the sampled base-color texture's alpha) is used.
// `baseColorIndex`/`metallicRoughnessIndex`/`aoIndex`/`normalIndex`/
// `emissiveIndex` are bindless `gTextures[]` slots; every material gets one
// of each — materials that don't register a real texture for a channel just
// carry that channel's well-known default slot (`DEFAULT_BASE_COLOR_INDEX`
// etc., `material.rs`), which reads as a neutral value for that channel
// (white/white/flat/black).
public struct Material {
  public float4 baseColor;
  public float3 emissiveFactor;
  public float metallic;
  public float roughness;
  public float alphaCutoff;
  public uint alphaMode;
  public uint baseColorIndex;
  public uint metallicRoughnessIndex;
  public uint normalIndex;
  public uint aoIndex;
  public uint emissiveIndex;
  // `kShadowFlagCasts`/`kShadowFlagReceives`, combined with `|`. Mirrors
  // `material::SHADOW_FLAG_CASTS`/`SHADOW_FLAG_RECEIVES` exactly.
  public uint shadowFlags;
};

// Mirrors `material::AlphaMode`'s `u32` repr exactly.
public static const uint kAlphaModeOpaque = 0;
public static const uint kAlphaModeMask = 1;
public static const uint kAlphaModeBlend = 2;

public static const uint kShadowFlagCasts = 1;
public static const uint kShadowFlagReceives = 2;

// Matches `vertex.rs::InstanceData`'s tight, no-padding layout exactly: model
// matrix compressed to its top 3 rows per column (dropping the bottom row,
// always (0,0,0,1) for an affine transform) plus the resolved material index.
public struct InstanceData {
  public float3 modelCol0;
  public float3 modelCol1;
  public float3 modelCol2;
  public float3 modelCol3;
  public uint materialIndex;
};

// Rebuilds the affine model matrix from `InstanceData`'s four packed
// columns. Slang/HLSL's matrix-from-vectors constructor fills rows, so
// transposing recovers the original columns (glam uploads column-major).
public float4x4 buildModelMatrix(float3 col0, float3 col1, float3 col2, float3 col3) {
  return transpose(float4x4(
      float4(col0, 0.0), float4(col1, 0.0), float4(col2, 0.0), float4(col3, 1.0)));
}
