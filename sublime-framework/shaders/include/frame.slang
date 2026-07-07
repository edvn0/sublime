// Shared per-frame/per-cascade data, mirrored field-for-field by
// `renderer.rs::FrameUniforms`/`CascadeData` on the Rust side. Imported by
// every pass that shades with the camera/light (`geometry`, `meshlet`).

public struct FrameUniforms {
  public column_major float4x4 viewProj;
  public float3 cameraPosition;
  public float timeSeconds;
  public float deltaSeconds;
  // Unit direction toward the sun, computed once on the CPU (`sun_direction`,
  // `renderer.rs`) rather than recomputed here from `timeSeconds` — the
  // CPU-side cascade-fitting math (`compute_cascades`) needs the exact same
  // direction this shader lights with.
  public float3 lightDirection;
};

// Mirrors `renderer.rs::CascadeData` field-for-field: `MAX_CASCADES` (4)
// light-space view-projection matrices, the camera-space distance marking
// each cascade's far edge (used to pick a fragment's cascade), and each
// cascade's current-frame bindless `SampledImage2D` slot for its blurred
// moments texture.
public static const uint kCascadeCount = 4;
public struct CascadeData {
  public column_major float4x4 lightViewProj[kCascadeCount];
  public float splitDepths[kCascadeCount];
  public uint shadowMapIndices[kCascadeCount];
  public uint shadowSamplerIndex;
};
