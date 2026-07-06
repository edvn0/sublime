use glam::Mat4;
use hecs::DynamicBundle;

use crate::mesh::StaticMesh;

#[derive(Clone, Copy, Debug)]
pub struct Transform(pub Mat4);

/// References the `StaticMesh` an entity should be drawn with. Copy since
/// `StaticMesh` is itself a small POD descriptor (buffer offsets + AABB).
#[derive(Clone, Copy, Debug)]
pub struct Mesh(pub StaticMesh);

/// Optional per-entity material index that takes precedence over the mesh's
/// own default material. Attach via `world.insert_one` on entities that need
/// to diverge from their mesh's material.
#[derive(Clone, Copy, Debug)]
pub struct MaterialOverride(pub u32);

pub struct Scene {
    pub world: hecs::World,
}

impl Scene {
    pub fn new() -> Self {
        Self {
            world: hecs::World::new(),
        }
    }

    pub fn spawn(&mut self, components: impl DynamicBundle) -> hecs::Entity {
        self.world.spawn(components)
    }

    pub fn add_mesh(&mut self, transform: Mat4, mesh: StaticMesh) -> hecs::Entity {
        self.world.spawn((Transform(transform), Mesh(mesh)))
    }
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}
