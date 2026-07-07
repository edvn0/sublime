use bytemuck::{Pod, Zeroable};

/// Index into `GpuContext`'s material registry; always valid since index 0 is
/// seeded with a default material when the registry is created.
pub const DEFAULT_MATERIAL_INDEX: u32 = 0;

/// Bindless `SampledImage2D` slots `VulkanDevice::new` registers before
/// anything else, in this exact order — so their indices are these
/// compile-time constants rather than something callers have to query.
/// Every `Material` carries one of each by default (`Material::default`),
/// so a material that doesn't register a real texture for a channel still
/// reads a sane neutral value for it (opaque white base color/AO, flat
/// `(0,0,1)` normal, black/no emissive).
///
/// `DEFAULT_METALLIC_ROUGHNESS_INDEX` deliberately reuses the same white
/// slot as `DEFAULT_BASE_COLOR_INDEX`: a glTF-style metallic-roughness
/// texture reads roughness from G and metallic from B, and opaque white
/// samples both channels as `1.0`, so `Material::metallic`/`Material::roughness`
/// (both plain multiplicative factors) act as the sole controls unless a
/// material registers a real packed texture.
pub const DEFAULT_BASE_COLOR_INDEX: u32 = 0;
pub const DEFAULT_AO_INDEX: u32 = 1;
pub const DEFAULT_NORMAL_INDEX: u32 = 2;
pub const DEFAULT_EMISSIVE_INDEX: u32 = 3;
pub const DEFAULT_METALLIC_ROUGHNESS_INDEX: u32 = DEFAULT_BASE_COLOR_INDEX;

/// glTF-style alpha coverage behavior for a `Material`. Stored as a plain
/// `u32` in `Material` (rather than a Rust enum) since the field is read
/// directly by `geometry.slang`/`meshlet.slang` through a buffer-device-address
/// pointer — no enum-to-shader marshaling exists in this codebase.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlphaMode {
    /// Fully opaque; alpha is ignored and the fragment always covers its pixel.
    Opaque = 0,
    /// Alpha-tested cutout (e.g. leaves): fragments with sampled alpha below
    /// `Material::alpha_cutoff` are discarded, surviving fragments are fully
    /// opaque. Rendered with `alpha_to_coverage` enabled so MSAA edges stay
    /// clean without a blend pass.
    Mask = 1,
    /// True translucency: sampled alpha blends over whatever's already in
    /// the color attachment (straight/non-premultiplied `SRC_ALPHA`/
    /// `ONE_MINUS_SRC_ALPHA`), drawn depth-tested but not depth-writing,
    /// after all opaque/mask geometry, unsorted.
    Blend = 2,
}

/// `Material::shadow_flags` bit for "this material's geometry is drawn into
/// the shadow cascades" — cleared to opt a material out of casting (e.g. a
/// small decorative prop where the cost/quality tradeoff isn't worth it).
pub const SHADOW_FLAG_CASTS: u32 = 1 << 0;
/// `Material::shadow_flags` bit for "this material samples the shadow
/// cascades while shading" — cleared to opt a material out of receiving
/// (e.g. a self-illuminated surface that shouldn't be able to self-shadow).
pub const SHADOW_FLAG_RECEIVES: u32 = 1 << 1;

/// Surface shading parameters read by `geometry.slang`'s fragment stage
/// through a buffer-device-address pointer, indexed by each instance's
/// resolved material index. Field order/types must match Slang's natural
/// (tightly packed) layout exactly, mirroring `FrameUniforms` in `renderer.rs`.
///
/// Metallic-roughness PBR (glTF convention): `base_color` is the dielectric
/// diffuse / metal reflectance color, `metallic`/`roughness` are the two
/// scalar BRDF inputs (multiplied with `metallic_roughness_index`'s
/// B/G channels respectively), and alpha (`base_color.a` times the sampled
/// base-color texture's alpha) is interpreted per `alpha_mode`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Material {
    pub base_color: [f32; 4],
    pub emissive_factor: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    /// `Mask` alpha-test threshold; unused for `Opaque`/`Blend`.
    pub alpha_cutoff: f32,
    /// An `AlphaMode` value, stored as a raw `u32` (see `AlphaMode`'s doc).
    pub alpha_mode: u32,
    /// Bindless `SampledImage2D` slot multiplied into `base_color`; alpha
    /// channel feeds `Mask`/`Blend` coverage.
    pub base_color_index: u32,
    /// Bindless `SampledImage2D` slot sampled as a glTF-packed
    /// metallic-roughness map: G = roughness, B = metallic.
    pub metallic_roughness_index: u32,
    /// Bindless `SampledImage2D` slot sampled as a tangent-space normal map.
    pub normal_index: u32,
    /// Bindless `SampledImage2D` slot sampled (red channel) as an ambient-
    /// occlusion multiplier.
    pub ao_index: u32,
    /// Bindless `SampledImage2D` slot added directly to the final color.
    pub emissive_index: u32,
    /// `SHADOW_FLAG_CASTS`/`SHADOW_FLAG_RECEIVES`, combined with `|`. Kept as
    /// an explicit per-material opt-in/opt-out rather than derived from
    /// `alpha_mode`, so call sites control shadow behavior directly.
    pub shadow_flags: u32,
}

impl Default for Material {
    /// Metallic-roughness values chosen to approximate the shading constants
    /// `geometry.slang` hardcoded before the PBR material system existed
    /// (`specular_strength = 0.5`, `shininess = 32.0`), so the default
    /// material keeps roughly the same look: a non-metallic, moderately
    /// glossy dielectric.
    fn default() -> Self {
        Self {
            base_color: [0.75, 0.78, 0.85, 1.0],
            emissive_factor: [0.0, 0.0, 0.0],
            metallic: 0.0,
            roughness: 0.5,
            alpha_cutoff: 0.5,
            alpha_mode: AlphaMode::Opaque as u32,
            base_color_index: DEFAULT_BASE_COLOR_INDEX,
            metallic_roughness_index: DEFAULT_METALLIC_ROUGHNESS_INDEX,
            normal_index: DEFAULT_NORMAL_INDEX,
            ao_index: DEFAULT_AO_INDEX,
            emissive_index: DEFAULT_EMISSIVE_INDEX,
            shadow_flags: SHADOW_FLAG_CASTS | SHADOW_FLAG_RECEIVES,
        }
    }
}
