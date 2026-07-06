use bytemuck::{Pod, Zeroable};

/// Index into `GpuContext`'s material registry; always valid since index 0 is
/// seeded with a default material when the registry is created.
pub const DEFAULT_MATERIAL_INDEX: u32 = 0;

/// Surface shading parameters read by `geometry.slang`'s fragment stage
/// through a buffer-device-address pointer, indexed by each instance's
/// resolved material index. Field order/types must match Slang's natural
/// (tightly packed) layout exactly, mirroring `FrameUniforms` in `renderer.rs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Material {
    pub albedo: [f32; 3],
    pub specular_strength: f32,
    pub shininess: f32,
}

impl Default for Material {
    /// Matches the shading constants `geometry.slang` hardcoded before the
    /// material system existed, so the default material reproduces the same look.
    fn default() -> Self {
        Self {
            albedo: [0.75, 0.78, 0.85],
            specular_strength: 0.5,
            shininess: 32.0,
        }
    }
}
