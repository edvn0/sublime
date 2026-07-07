use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// Per-instance model matrix, compressed to a 3x4 affine transform: each of the
/// 4 columns keeps only its top 3 elements, dropping the bottom row that's
/// always `(0, 0, 0, 1)` for an affine (non-projective) matrix. This is lossless
/// for rotation, non-uniform scale, and shear — the shader reconstructs the full
/// 4x4 by appending the dropped row (`0` for columns 0-2, `1` for column 3).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct InstanceData {
    pub columns: [[f32; 3]; 4],
    /// Resolved material index (per-instance `MaterialOverride`, falling back
    /// to the mesh's default material) for this instance.
    pub material_index: u32,
}

impl InstanceData {
    /// # Panics
    /// In debug builds, panics if `model` isn't affine (bottom row isn't
    /// `(0, 0, 0, 1)`), since that row is discarded.
    pub fn from_model(model: glam::Mat4, material_index: u32) -> Self {
        let cols = model.to_cols_array_2d();
        debug_assert!(
            cols[0][3].abs() < 1e-5 && cols[1][3].abs() < 1e-5 && cols[2][3].abs() < 1e-5,
            "InstanceData::from_model requires an affine matrix (bottom row (0,0,0,1)); got {cols:?}"
        );
        debug_assert!(
            (cols[3][3] - 1.0).abs() < 1e-5,
            "InstanceData::from_model requires an affine matrix (bottom row (0,0,0,1)); got {cols:?}"
        );
        Self {
            columns: [
                [cols[0][0], cols[0][1], cols[0][2]],
                [cols[1][0], cols[1][1], cols[1][2]],
                [cols[2][0], cols[2][1], cols[2][2]],
                [cols[3][0], cols[3][1], cols[3][2]],
            ],
            material_index,
        }
    }
}
