// Shared metallic-roughness Cook-Torrance BRDF, imported by both fragment
// shading passes (`geometry`, `meshlet`) that light a `Material`.

static const float3 kLightColor = float3(1.0, 0.98, 0.92);
public static const float3 kAmbient = float3(0.28, 0.30, 0.34);

public static const float kPi = 3.14159265;
// Floor on roughness/NdotV/NdotL denominators so a fully smooth surface or a
// grazing angle never divides by (near-)zero.
public static const float kMinRoughness = 0.045;
public static const float kMinDenominator = 1e-4;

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

// Builds a tangent basis on the fly from screen-space derivatives of world
// position and UV (Christian Schuler's "normal mapping without precomputed
// tangents" trick), so `Vertex` doesn't need a tangent attribute purely to
// support `Material.normalIndex`. Only `geometry.slang` samples a normal map
// (the meshlet pass has no UV), so this is unused elsewhere.
public float3x3 tangentBasis(float3 worldPosition, float3 normal, float2 uv) {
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

// Evaluates the direct-light Cook-Torrance term for one light — the
// `(diffuse + specular) * NdotL * shadow` contribution both fragment passes
// compute identically. `shadow` is `sampleShadow`'s (`vsm.slang`) result;
// ambient/emissive stay per-caller since they differ (AO/emissive-texture
// sampling is geometry-only).
public float3 evaluateDirectBRDF(
    float3 baseColor, float metallic, float roughness, float3 normal,
    float3 viewDirection, float3 lightDirection, float shadow) {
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
  float geometryTerm = geometrySmith(nDotV, nDotL, roughness);
  float3 fresnel = fresnelSchlick(vDotH, f0);

  float3 specular =
      (distribution * geometryTerm * fresnel) / max(4.0 * nDotV * nDotL, kMinDenominator);
  // Energy conservation: whatever the Fresnel term reflects specularly
  // doesn't also get diffused.
  float3 diffuse = (1.0 - fresnel) * diffuseColor / kPi;

  return (diffuse + specular) * kLightColor * nDotL * shadow;
}
