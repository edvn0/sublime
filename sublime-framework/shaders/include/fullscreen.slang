// Shared fullscreen-triangle vertex stage, imported by both post-process
// passes (`blur`, `tonemap`) that read a bindless source image and write a
// full-target result with no vertex/index buffers bound.

public struct FullscreenVertex {
  public float4 clipPosition : SV_Position;
  public float2 uv : TEXCOORD;
};

// A single oversized triangle covering the whole screen/target, clipped by
// the viewport — generated from the vertex index rather than a vertex
// buffer.
public FullscreenVertex fullscreenTriangle(uint vertexIndex) {
  float2 uv = float2((vertexIndex << 1) & 2, vertexIndex & 2);

  FullscreenVertex output;
  output.uv = uv;
  output.clipPosition = float4(uv * 2.0 - 1.0, 0.0, 1.0);
  return output;
}
