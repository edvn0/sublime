// Geometry pass: draws instanced, flat-shaded cubes.
//
// Matrix convention: both `FrameUniforms.viewProj` and the per-instance model
// columns are uploaded verbatim from glam's column-major storage
// (`Mat4::to_cols_array`), so `viewProj` is declared `column_major` and the
// per-vertex model matrix is rebuilt from four column vectors via
// `transpose(float4x4(col0, col1, col2, col3))` (HLSL/Slang's matrix-from-vectors
// constructor fills rows, so transposing recovers the original columns).
//
// Per-frame globals live in a `FrameUniforms` buffer (one slice per frame in
// flight, written from the CPU each frame), and materials live in a parallel
// `Material` array buffer; both are reached through raw buffer-device-address
// pointers carried in `PushConstants`, so growing either buffer never needs a
// push-constant-size bump.

struct FrameUniforms
{
    column_major float4x4 viewProj;
    float3 cameraPosition;
    float timeSeconds;
    float deltaSeconds;
};

// Surface shading parameters, indexed by each instance's resolved material
// index (per-instance override, or the mesh's default material otherwise).
struct Material
{
    float3 albedo;
    float specularStrength;
    float shininess;
};

struct PushConstants
{
    FrameUniforms* frame;
    Material* materials;
};

[[vk::push_constant]]
ConstantBuffer<PushConstants> pc;

struct VertexInput
{
    float3 position : POSITION;
    float3 normal : NORMAL;
    // Instance model matrix compressed to its top 3 rows (dropping the bottom
    // row, always (0,0,0,1) for an affine transform); reconstructed below.
    float3 modelCol0 : MODEL0;
    float3 modelCol1 : MODEL1;
    float3 modelCol2 : MODEL2;
    float3 modelCol3 : MODEL3;
    // Resolved per-instance material index (per-instance override, or the
    // mesh's default material otherwise); constant across a triangle, so no
    // interpolation is meaningful.
    uint materialIndex : MATERIAL;
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 worldPosition : POSITION;
    float3 worldNormal : NORMAL;
    nointerpolation uint materialIndex : MATERIAL;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
    float4x4 model = transpose(float4x4(
        float4(input.modelCol0, 0.0),
        float4(input.modelCol1, 0.0),
        float4(input.modelCol2, 0.0),
        float4(input.modelCol3, 1.0)));
    float4 worldPosition = mul(model, float4(input.position, 1.0));

    VertexOutput output;
    output.clipPosition = mul(pc.frame.viewProj, worldPosition);
    output.worldPosition = worldPosition.xyz;
    output.worldNormal = mul((float3x3)model, input.normal);
    output.materialIndex = input.materialIndex;
    return output;
}

static const float3 kLightColor = float3(1.0, 0.98, 0.92);
static const float3 kAmbient = float3(0.28, 0.30, 0.34);

// Orbit speed (radians/sec) and height of the sun's circle above the XZ plane.
static const float kSunOrbitSpeed = 0.5;
static const float kSunOrbitHeight = 0.6;

float3 sunDirection(float timeSeconds)
{
    float angle = timeSeconds * kSunOrbitSpeed;
    return normalize(float3(cos(angle), kSunOrbitHeight, sin(angle)));
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    Material material = pc.materials[input.materialIndex];

    float3 lightDirection = sunDirection(pc.frame.timeSeconds);
    float3 normal = normalize(input.worldNormal);
    float3 viewDirection = normalize(pc.frame.cameraPosition - input.worldPosition);
    float3 halfVector = normalize(lightDirection + viewDirection);

    float diffuse = max(dot(normal, lightDirection), 0.0);
    float specular = diffuse > 0.0
        ? material.specularStrength * pow(max(dot(normal, halfVector), 0.0), material.shininess)
        : 0.0;

    float3 color = material.albedo * (kAmbient + diffuse * kLightColor) + specular * kLightColor;
    return float4(color, 1.0);
}
