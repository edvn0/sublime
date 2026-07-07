// Shared mesh-shader data, mirrored field-for-field by `vertex.rs::Vertex`
// and `mesh.rs::MeshletDescriptor` on the Rust side. Imported by both
// mesh-stage passes (`meshlet`, `shadow_meshlet`).

// Matches `vertex.rs::Vertex`'s tight 24-byte layout exactly.
public struct Vertex {
  public float3 position;
  public float3 normal;
  public float2 uv;
};

// Matches `mesh.rs::MeshletDescriptor`'s layout exactly.
public struct MeshletDescriptor {
  public uint vertexOffset;
  public uint triangleOffset;
  public uint vertexCount;
  public uint triangleCount;
};

// Per-draw instance data, reached through the push constant's `instance`
// pointer rather than embedded directly in `PushConstants`: a Vulkan
// push-constant block's own fields are laid out with std430-style alignment
// (a `float3` here would force 16-byte-aligned padding after the leading
// pointers), whereas structs reached through a buffer-device-address pointer
// use Slang's tightly-packed "natural" layout — matching `InstanceData` in
// `vertex.rs`/`material.slang` exactly, with no padding to keep in sync by
// hand.
public struct MeshletInstance {
  public float3 modelCol0;
  public float3 modelCol1;
  public float3 modelCol2;
  public float3 modelCol3;
  public uint materialIndex;
  // Added to SV_GroupID.x to select this draw's first meshlet in the
  // shared `meshlets` buffer.
  public uint meshletBase;
};

// One thread per meshlet vertex/triangle slot; 64 covers the max vertex
// count in one pass and the max triangle count (124) in two.
public static const uint kGroupSize = 64;

// Reads the byte at `byteOffset` out of a buffer addressed as `uint*`. Raw
// bytes (three per triangle, local to the meshlet's own vertex range),
// addressed this way rather than as `uint8_t*` to avoid needing
// `storageBuffer8BitAccess`.
public uint readByte(uint *words, uint byteOffset) {
  uint word = words[byteOffset / 4];
  uint shift = (byteOffset % 4) * 8;
  return (word >> shift) & 0xFFu;
}
