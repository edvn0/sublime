use std::collections::HashMap;

use crate::device::BufferHandle;
use crate::material::Material;
use crate::mesh::{MeshletStaticMesh, StaticMesh};

/// A named registry of static meshes backed by two large, growable buffers
/// shared by every mesh: `vertex_buffer` holds every mesh's vertices back to
/// back, `index_buffer` every mesh's indices likewise. Each `StaticMesh` is
/// just an offset/count into these buffers, so mesh geometry is uploaded once
/// via `VulkanDevice::register_static_mesh` and never resubmitted per frame.
///
/// The mesh-shader path (`VulkanDevice::register_meshlet_mesh`) adds three
/// sibling buffers alongside these: `meshlet_buffer` holds every mesh's
/// `MeshletDescriptor`s back to back, `meshlet_vertex_buffer` each meshlet's
/// vertex-indirection indices (pre-shifted to index directly into the shared
/// `vertex_buffer` above), and `meshlet_triangle_buffer` each meshlet's local
/// triangle indices. Same append-only growth pattern as the classic buffers.
pub struct GpuContext {
    pub(crate) vertex_buffer: BufferHandle,
    pub(crate) index_buffer: BufferHandle,
    pub(crate) vertex_capacity: u32,
    pub(crate) index_capacity: u32,
    pub(crate) vertex_used: u32,
    pub(crate) index_used: u32,
    pub(crate) meshes: HashMap<String, StaticMesh>,
    pub(crate) meshlet_buffer: BufferHandle,
    pub(crate) meshlet_vertex_buffer: BufferHandle,
    pub(crate) meshlet_triangle_buffer: BufferHandle,
    pub(crate) meshlet_capacity: u32,
    pub(crate) meshlet_vertex_capacity: u32,
    pub(crate) meshlet_triangle_capacity: u32,
    pub(crate) meshlet_used: u32,
    pub(crate) meshlet_vertex_used: u32,
    pub(crate) meshlet_triangle_used: u32,
    pub(crate) meshlet_meshes: HashMap<String, MeshletStaticMesh>,
    /// Materials indexable by every `StaticMesh.material_index` and
    /// `InstanceData.material_index`; index 0 is always the default material,
    /// seeded when `GpuContext` is constructed.
    pub(crate) materials: Vec<Material>,
    pub(crate) material_indices: HashMap<String, u32>,
}

impl GpuContext {
    /// The shared vertex buffer every registered `StaticMesh` indexes into.
    pub fn vertex_buffer(&self) -> BufferHandle {
        self.vertex_buffer
    }

    /// The shared index buffer every registered `StaticMesh` indexes into.
    pub fn index_buffer(&self) -> BufferHandle {
        self.index_buffer
    }

    /// Looks up a previously registered mesh by name.
    pub fn get_mesh(&self, name: &str) -> Option<StaticMesh> {
        self.meshes.get(name).copied()
    }

    /// The shared meshlet-descriptor buffer every registered
    /// `MeshletStaticMesh` indexes into; each element is a `MeshletDescriptor`.
    pub fn meshlet_buffer(&self) -> BufferHandle {
        self.meshlet_buffer
    }

    /// The shared meshlet vertex-indirection buffer: each `u32` element,
    /// after a meshlet's `MeshletDescriptor::vertex_offset`, is an index
    /// directly into `vertex_buffer()`.
    pub fn meshlet_vertex_buffer(&self) -> BufferHandle {
        self.meshlet_vertex_buffer
    }

    /// The shared meshlet triangle buffer: each `u8` element, after a
    /// meshlet's `MeshletDescriptor::triangle_offset`, is a *local* index
    /// into that meshlet's own slice of `meshlet_vertex_buffer()`.
    pub fn meshlet_triangle_buffer(&self) -> BufferHandle {
        self.meshlet_triangle_buffer
    }

    /// Looks up a previously registered meshlet mesh by name.
    pub fn get_meshlet_mesh(&self, name: &str) -> Option<MeshletStaticMesh> {
        self.meshlet_meshes.get(name).copied()
    }

    /// Every registered material, ordered by index; uploaded verbatim into
    /// the renderer's per-frame material buffer.
    pub fn materials(&self) -> &[Material] {
        &self.materials
    }
}
