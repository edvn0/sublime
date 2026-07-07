// Shared VSM (variance shadow map) cascade sampling, imported by both
// fragment shading passes (`geometry`, `meshlet`) that light a `Material`
// against the cascaded shadow maps.

import material;
import frame;
import bindless;

// Floor on VSM variance: without it, a cascade region with near-zero stored
// variance (a perfectly flat occluder) can make `pMax`'s denominator blow up
// numerically. Not physically meaningful, just numerical hygiene.
static const float kMinVariance = 1e-5;
// VSM light-bleeding-reduction threshold (the standard "cut off the low end
// of the penumbra estimate" trick): raising this sharpens shadow edges at
// the cost of a harder cutoff; 0 disables the reduction entirely.
static const float kLightBleedReduction = 0.2;
// Fixed fraction of the [0,1] light-space depth range subtracted from a
// receiver's own depth before the VSM test — see `sampleShadow`'s comment.
// NOTE: this is a fraction of each cascade's own [0, 2*radius] depth range,
// so the same fraction is a much larger *world-space* bias for a cascade
// with a large radius (far cascades) than for one with a small radius (near
// cascades) — e.g. ~0.03m for a 170m-radius cascade vs. ~0.4m for a 675m-radius
// one at this value. That scale-dependence made distant cascades wash out
// almost all shadowing when this was 0.0015 (large enough to push
// `currentDepth` past the true occluder depth for most receivers on a
// large cascade). Kept small here as a stopgap; the correct fix is a
// per-cascade world-space bias (e.g. a fixed 0.05m converted to this
// cascade's NDC fraction via `1 / (2 * radius)`), which needs a new
// `CascadeData` field to carry each cascade's radius (or precomputed
// fraction) from `compute_cascades` to the shader.
static const float kShadowDepthBias = 0.00002;

float linstep(float low, float high, float value) {
  return clamp((value - low) / (high - low), 0.0, 1.0);
}

// Chebyshev's-inequality shadow test against a VSM cascade's blurred
// `(depth, depth^2)` moments. `currentDepth` and the stored moments are both
// in the same light-space linear-depth units (post-orthographic-projection
// NDC Z, see `compute_cascades`'s doc comment), so no extra transform is
// needed to compare them.
float vsmShadowFactor(float2 moments, float currentDepth) {
  float mean = moments.x;
  if (currentDepth <= mean) {
    return 1.0;
  }
  float variance = max(moments.y - mean * mean, kMinVariance);
  float d = currentDepth - mean;
  float pMax = variance / (variance + d * d);
  return linstep(kLightBleedReduction, 1.0, pMax);
}

// Picks `worldPosition`'s cascade (the first whose far split covers the
// fragment's camera distance, falling back to the last cascade) and returns
// its VSM shadow factor, or `1.0` (unshadowed) if `material` opted out via
// `kShadowFlagReceives`.
public float sampleShadow(Material material, float3 worldPosition,
                          float3 cameraPosition, CascadeData *cascades) {
  if ((material.shadowFlags & kShadowFlagReceives) == 0) {
    return 1.0;
  }

  float viewDepth = distance(cameraPosition, worldPosition);
  uint cascadeIndex = kCascadeCount - 1;
  for (uint i = 0; i < kCascadeCount; ++i) {
    if (viewDepth <= cascades.splitDepths[i]) {
      cascadeIndex = i;
      break;
    }
  }

  float4 lightClip =
      mul(cascades.lightViewProj[cascadeIndex], float4(worldPosition, 1.0));
  float2 shadowUv = lightClip.xy * float2(0.5, 0.5) + 0.5;
  SamplerState shadowSampler = gSamplers[cascades.shadowSamplerIndex];
  float2 moments = gTextures[NonUniformResourceIndex(
                                 cascades.shadowMapIndices[cascadeIndex])]
                       .Sample(shadowSampler, shadowUv)
                       .rg;
  // Depth bias: without it, a receiver samples its *own* moment (quantized
  // to a shadow-map texel, which covers a much larger world-space area than
  // one screen pixel for a distant/coarse cascade) and self-shadows at
  // grazing sun angles — visible as large, blocky, hard-edged "shadows"
  // with no relation to any actual occluder. Biasing `currentDepth` toward
  // the light by a fixed fraction of the [0,1] depth range is the standard
  // fix (`SHADOW_FLAG_CASTS` on the receiver itself, e.g. a flat ground
  // plane, sidesteps the worst case, but any surface can self-shadow at a
  // shallow enough angle).
  return vsmShadowFactor(moments, lightClip.z - kShadowDepthBias);
}
