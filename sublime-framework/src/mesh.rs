use crate::vertex::Vertex;

/// Meshlet vertex/triangle limits recommended by `meshoptimizer` for GPU mesh
/// shading: 64 vertices keeps a meshlet's local vertex indices within a
/// single wavefront-friendly batch, and 124 triangles (divisible by 4, as
/// `meshopt::clusterize::build_meshlets` requires) is the largest triangle
/// count that still fits a 128-vertex-equivalent budget on common hardware.
pub const MESHLET_MAX_VERTICES: usize = 64;
pub const MESHLET_MAX_TRIANGLES: usize = 124;
/// No cluster-cone culling weight: meshlets are not yet used with a
/// task-shader cone-culling pass, so bias purely toward vertex/triangle
/// balance instead of backface-cluster rejection.
pub const MESHLET_CONE_WEIGHT: f32 = 0.0;

/// GPU-friendly meshlet descriptor: offsets/counts into a mesh's shared
/// `MeshletMesh::vertices` (32-bit indirection into the mesh's own vertex
/// buffer) and `MeshletMesh::triangles` (8-bit local triangle indices)
/// arrays. Mirrors `meshopt::ffi::meshopt_Meshlet`'s layout but as our own
/// type, so callers (and the eventual GPU upload) don't depend on meshopt's
/// FFI struct directly.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MeshletDescriptor {
    pub vertex_offset: u32,
    pub triangle_offset: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
}

/// A mesh split into meshlets for GPU mesh shading (`VK_EXT_mesh_shader`):
/// each `MeshletDescriptor` names a slice of `vertices` (indices into the
/// mesh's original vertex buffer) and a slice of `triangles` (each triangle
/// three consecutive bytes, indexing into that meshlet's own `vertices`
/// slice rather than the mesh's).
pub struct MeshletMesh {
    pub meshlets: Vec<MeshletDescriptor>,
    pub vertices: Vec<u32>,
    pub triangles: Vec<u8>,
}

/// Splits `vertices`/`indices` (the same data `cube()`/`sphere()`/`capsule()`
/// produce) into meshlets sized for GPU mesh shading, using `meshoptimizer`'s
/// greedy clustering (`meshopt::clusterize::build_meshlets`).
///
/// # Panics
/// Panics if `vertices` is empty, or if `Vertex`'s layout is somehow
/// rejected by `meshopt`'s vertex adapter (both `debug_assert`-level
/// invariants of this codebase's own `Vertex` type, not a caller mistake).
pub fn build_meshlets(vertices: &[Vertex], indices: &[u16]) -> MeshletMesh {
    assert!(!vertices.is_empty(), "cannot build meshlets for an empty mesh");

    let indices: Vec<u32> = indices.iter().map(|&index| index as u32).collect();
    let vertex_bytes: &[u8] = bytemuck::cast_slice(vertices);
    let position_offset = std::mem::offset_of!(Vertex, position);
    let vertex_adapter =
        meshopt::VertexDataAdapter::new(vertex_bytes, std::mem::size_of::<Vertex>(), position_offset)
            .expect("Vertex's layout is a valid meshopt vertex stream");

    let built = meshopt::clusterize::build_meshlets(
        &indices,
        &vertex_adapter,
        MESHLET_MAX_VERTICES,
        MESHLET_MAX_TRIANGLES,
        MESHLET_CONE_WEIGHT,
    );

    let meshlets = built
        .meshlets
        .iter()
        .map(|meshlet| MeshletDescriptor {
            vertex_offset: meshlet.vertex_offset,
            triangle_offset: meshlet.triangle_offset,
            vertex_count: meshlet.vertex_count,
            triangle_count: meshlet.triangle_count,
        })
        .collect();

    MeshletMesh {
        meshlets,
        vertices: built.vertices,
        triangles: built.triangles,
    }
}

pub const CUBE_VERTEX_COUNT: usize = 24;
pub const CUBE_INDEX_COUNT: usize = 36;

/// Latitude rings / longitude sectors used by `sphere()`; chosen for a
/// reasonably smooth silhouette while staying well under `u16::MAX` vertices.
const SPHERE_RINGS: u32 = 16;
const SPHERE_SECTORS: u32 = 24;
pub const SPHERE_VERTEX_COUNT: usize = (SPHERE_RINGS as usize + 1) * (SPHERE_SECTORS as usize + 1);
pub const SPHERE_INDEX_COUNT: usize = SPHERE_RINGS as usize * SPHERE_SECTORS as usize * 6;

/// Latitude rings per hemisphere / longitude sectors used by `capsule()`.
const CAPSULE_HEMISPHERE_RINGS: u32 = 8;
const CAPSULE_SECTORS: u32 = 24;
/// Row count is `2 * CAPSULE_HEMISPHERE_RINGS + 2`, not `+ 1`: the equator
/// latitude is emitted as two distinct rows (see `capsule()`) so the
/// cylindrical body has two separate rims to connect rather than one shared
/// point.
pub const CAPSULE_VERTEX_COUNT: usize =
    (2 * CAPSULE_HEMISPHERE_RINGS as usize + 2) * (CAPSULE_SECTORS as usize + 1);
pub const CAPSULE_INDEX_COUNT: usize =
    (2 * CAPSULE_HEMISPHERE_RINGS as usize + 1) * CAPSULE_SECTORS as usize * 6;

/// Axis-aligned bounding box in mesh-local space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    /// Computes the tightest AABB containing every vertex position.
    ///
    /// # Panics
    /// Panics if `vertices` is empty; an empty mesh has no meaningful bounds.
    pub fn from_vertices(vertices: &[Vertex]) -> Self {
        assert!(!vertices.is_empty(), "cannot compute AABB of an empty mesh");

        let mut min = vertices[0].position;
        let mut max = vertices[0].position;
        for vertex in &vertices[1..] {
            for axis in 0..3 {
                min[axis] = min[axis].min(vertex.position[axis]);
                max[axis] = max[axis].max(vertex.position[axis]);
            }
        }

        Self { min, max }
    }
}

/// Describes one mesh's geometry as offsets into the shared static vertex/index
/// buffers owned by `GpuContext`. `base_vertex` and `first_index` are stable
/// across `GpuContext` buffer growth, since registration is append-only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticMesh {
    pub base_vertex: u32,
    pub first_index: u32,
    pub index_count: u32,
    pub aabb: Aabb,
    /// Material used when an instance drawn with this mesh has no
    /// `MaterialOverride`; an index into `GpuContext`'s material registry.
    pub material_index: u32,
}

/// Describes one mesh's meshlets as an offset/count into the shared
/// meshlet-descriptor buffer owned by `GpuContext` — the mesh-shader
/// counterpart to `StaticMesh`. Each `MeshletDescriptor` in that range
/// already carries offsets into `GpuContext`'s shared meshlet
/// vertex-indirection/triangle buffers, and its vertex indices are
/// pre-shifted to index directly into the same shared vertex buffer
/// `StaticMesh` uses (see `VulkanDevice::register_meshlet_mesh`), so mesh
/// shading and the classic vertex/index pipeline can draw from one vertex
/// buffer without duplicating geometry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletStaticMesh {
    pub meshlet_offset: u32,
    pub meshlet_count: u32,
    pub aabb: Aabb,
    /// Material used when an instance drawn with this mesh has no
    /// `MaterialOverride`; an index into `GpuContext`'s material registry.
    pub material_index: u32,
}

const HALF_EXTENT: f32 = 0.5;

/// Generates a unit cube centered on the origin with per-face normals
/// (24 vertices: 4 per face, so each face gets its own flat-shaded normal).
pub fn cube() -> (Vec<Vertex>, Vec<u16>) {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        // +X
        (
            [1.0, 0.0, 0.0],
            [
                [HALF_EXTENT, -HALF_EXTENT, -HALF_EXTENT],
                [HALF_EXTENT, -HALF_EXTENT, HALF_EXTENT],
                [HALF_EXTENT, HALF_EXTENT, HALF_EXTENT],
                [HALF_EXTENT, HALF_EXTENT, -HALF_EXTENT],
            ],
        ),
        // -X
        (
            [-1.0, 0.0, 0.0],
            [
                [-HALF_EXTENT, -HALF_EXTENT, HALF_EXTENT],
                [-HALF_EXTENT, -HALF_EXTENT, -HALF_EXTENT],
                [-HALF_EXTENT, HALF_EXTENT, -HALF_EXTENT],
                [-HALF_EXTENT, HALF_EXTENT, HALF_EXTENT],
            ],
        ),
        // +Y
        (
            [0.0, 1.0, 0.0],
            [
                [-HALF_EXTENT, HALF_EXTENT, -HALF_EXTENT],
                [HALF_EXTENT, HALF_EXTENT, -HALF_EXTENT],
                [HALF_EXTENT, HALF_EXTENT, HALF_EXTENT],
                [-HALF_EXTENT, HALF_EXTENT, HALF_EXTENT],
            ],
        ),
        // -Y
        (
            [0.0, -1.0, 0.0],
            [
                [-HALF_EXTENT, -HALF_EXTENT, HALF_EXTENT],
                [HALF_EXTENT, -HALF_EXTENT, HALF_EXTENT],
                [HALF_EXTENT, -HALF_EXTENT, -HALF_EXTENT],
                [-HALF_EXTENT, -HALF_EXTENT, -HALF_EXTENT],
            ],
        ),
        // +Z
        (
            [0.0, 0.0, 1.0],
            [
                [-HALF_EXTENT, -HALF_EXTENT, HALF_EXTENT],
                [-HALF_EXTENT, HALF_EXTENT, HALF_EXTENT],
                [HALF_EXTENT, HALF_EXTENT, HALF_EXTENT],
                [HALF_EXTENT, -HALF_EXTENT, HALF_EXTENT],
            ],
        ),
        // -Z
        (
            [0.0, 0.0, -1.0],
            [
                [HALF_EXTENT, -HALF_EXTENT, -HALF_EXTENT],
                [HALF_EXTENT, HALF_EXTENT, -HALF_EXTENT],
                [-HALF_EXTENT, HALF_EXTENT, -HALF_EXTENT],
                [-HALF_EXTENT, -HALF_EXTENT, -HALF_EXTENT],
            ],
        ),
    ];

    // Matches `positions`' per-face winding order (see the indices below),
    // so each face maps to a full, non-mirrored `[0,1]x[0,1]` UV square.
    const QUAD_UVS: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];

    let mut vertices = Vec::with_capacity(CUBE_VERTEX_COUNT);
    let mut indices = Vec::with_capacity(CUBE_INDEX_COUNT);

    for (normal, positions) in faces {
        let base = vertices.len() as u16;
        for (position, uv) in positions.into_iter().zip(QUAD_UVS) {
            vertices.push(Vertex { position, normal, uv });
        }
        indices.extend_from_slice(&[
            base,
            base + 1,
            base + 2,
            base,
            base + 2,
            base + 3,
        ]);
    }

    (vertices, indices)
}

/// Generates a UV sphere of radius `HALF_EXTENT` (matching `cube()`'s size)
/// centered on the origin, with smooth per-vertex normals (each normal is
/// simply the normalized position, since the sphere is centered at the
/// origin). Winding matches `cube()`'s "clockwise as seen from outside"
/// convention.
pub fn sphere() -> (Vec<Vertex>, Vec<u16>) {
    let mut vertices = Vec::with_capacity(SPHERE_VERTEX_COUNT);
    for ring in 0..=SPHERE_RINGS {
        let theta = std::f32::consts::PI * ring as f32 / SPHERE_RINGS as f32;
        let (sin_theta, cos_theta) = theta.sin_cos();
        for sector in 0..=SPHERE_SECTORS {
            let phi = 2.0 * std::f32::consts::PI * sector as f32 / SPHERE_SECTORS as f32;
            let (sin_phi, cos_phi) = phi.sin_cos();
            let normal = [sin_theta * cos_phi, cos_theta, sin_theta * sin_phi];
            let position = [
                normal[0] * HALF_EXTENT,
                normal[1] * HALF_EXTENT,
                normal[2] * HALF_EXTENT,
            ];
            let uv = [
                sector as f32 / SPHERE_SECTORS as f32,
                ring as f32 / SPHERE_RINGS as f32,
            ];
            vertices.push(Vertex { position, normal, uv });
        }
    }

    let mut indices = Vec::with_capacity(SPHERE_INDEX_COUNT);
    let stride = SPHERE_SECTORS + 1;
    for ring in 0..SPHERE_RINGS {
        for sector in 0..SPHERE_SECTORS {
            let a = (ring * stride + sector) as u16;
            let b = ((ring + 1) * stride + sector) as u16;
            let c = (ring * stride + sector + 1) as u16;
            let d = ((ring + 1) * stride + sector + 1) as u16;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }

    (vertices, indices)
}

/// Generates a capsule (two hemispherical caps joined by a cylindrical body),
/// centered on the origin: `radius` is the cap/cylinder radius and
/// `cylinder_height` is the straight-sided body length between the two
/// hemisphere centers, so the capsule's total height is
/// `cylinder_height + 2.0 * radius`.
///
/// Unlike `cube()` and `sphere()`, this isn't a unit shape meant to be resized
/// by a non-uniform scale matrix — scaling the caps' radius independently of
/// their height would turn them into ellipsoids instead of hemispheres — so
/// callers pass the real-world dimensions directly and instance it with a
/// translation/rotation-only transform.
pub fn capsule(radius: f32, cylinder_height: f32) -> (Vec<Vertex>, Vec<u16>) {
    let half_height = cylinder_height / 2.0;
    let ring_count = 2 * CAPSULE_HEMISPHERE_RINGS;

    // Each entry is a latitude row: a theta index (as used by `sphere()`,
    // 0 at the top pole, `ring_count` at the bottom pole) plus the y-offset
    // that row's hemisphere is centered on. The equator (theta index
    // `CAPSULE_HEMISPHERE_RINGS`) appears twice, once for each offset, giving
    // the cylindrical body two distinct rims instead of a single shared ring.
    let mut rows: Vec<(u32, f32)> = Vec::with_capacity(ring_count as usize + 2);
    for theta_index in 0..=CAPSULE_HEMISPHERE_RINGS {
        rows.push((theta_index, half_height));
    }
    for theta_index in CAPSULE_HEMISPHERE_RINGS..=ring_count {
        rows.push((theta_index, -half_height));
    }

    let mut vertices = Vec::with_capacity(CAPSULE_VERTEX_COUNT);
    let row_count = rows.len();
    for (row, &(theta_index, y_offset)) in rows.iter().enumerate() {
        let theta = std::f32::consts::PI * theta_index as f32 / ring_count as f32;
        let (sin_theta, cos_theta) = theta.sin_cos();
        for sector in 0..=CAPSULE_SECTORS {
            let phi = 2.0 * std::f32::consts::PI * sector as f32 / CAPSULE_SECTORS as f32;
            let (sin_phi, cos_phi) = phi.sin_cos();
            let normal = [sin_theta * cos_phi, cos_theta, sin_theta * sin_phi];
            let position = [
                normal[0] * radius,
                normal[1] * radius + y_offset,
                normal[2] * radius,
            ];
            let uv = [
                sector as f32 / CAPSULE_SECTORS as f32,
                row as f32 / (row_count - 1) as f32,
            ];
            vertices.push(Vertex { position, normal, uv });
        }
    }

    let mut indices = Vec::with_capacity(CAPSULE_INDEX_COUNT);
    let stride = CAPSULE_SECTORS + 1;
    for row in 0..rows.len() as u32 - 1 {
        for sector in 0..CAPSULE_SECTORS {
            let a = (row * stride + sector) as u16;
            let b = ((row + 1) * stride + sector) as u16;
            let c = (row * stride + sector + 1) as u16;
            let d = ((row + 1) * stride + sector + 1) as u16;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }

    (vertices, indices)
}
