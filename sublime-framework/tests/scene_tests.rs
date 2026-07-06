use glam::Mat4;
use sublime_framework::{Aabb, DEFAULT_MATERIAL_INDEX, MaterialOverride, Mesh, Scene, StaticMesh, Transform};

fn dummy_mesh() -> StaticMesh {
    StaticMesh {
        base_vertex: 0,
        first_index: 0,
        index_count: 36,
        aabb: Aabb {
            min: [-0.5, -0.5, -0.5],
            max: [0.5, 0.5, 0.5],
        },
        material_index: DEFAULT_MATERIAL_INDEX,
    }
}

#[test]
fn add_mesh_spawns_entity_with_transform_and_mesh_components() {
    let mut scene = Scene::new();
    let transform = Mat4::from_translation(glam::Vec3::new(1.0, 2.0, 3.0));
    let mesh = dummy_mesh();

    let entity = scene.add_mesh(transform, mesh);

    let stored_transform = scene.world.get::<&Transform>(entity).unwrap();
    assert_eq!(stored_transform.0, transform);
    let stored_mesh = scene.world.get::<&Mesh>(entity).unwrap();
    assert_eq!(stored_mesh.0, mesh);
}

#[test]
fn query_yields_one_transform_per_added_mesh() {
    let mut scene = Scene::new();
    let mesh = dummy_mesh();
    scene.add_mesh(Mat4::from_translation(glam::Vec3::new(0.0, 0.0, 0.0)), mesh);
    scene.add_mesh(Mat4::from_translation(glam::Vec3::new(1.0, 0.0, 0.0)), mesh);
    scene.add_mesh(Mat4::from_translation(glam::Vec3::new(2.0, 0.0, 0.0)), mesh);

    let count = scene.world.query::<(&Transform, &Mesh)>().iter().count();

    assert_eq!(count, 3);
}

#[test]
fn entity_without_override_resolves_to_mesh_default_material() {
    let mut scene = Scene::new();
    let mesh = dummy_mesh();
    let entity = scene.add_mesh(Mat4::IDENTITY, mesh);

    let resolved = scene
        .world
        .query_one::<Option<&MaterialOverride>>(entity)
        .get()
        .unwrap()
        .map(|o| o.0)
        .unwrap_or(mesh.material_index);

    assert_eq!(resolved, DEFAULT_MATERIAL_INDEX);
}

#[test]
fn entity_with_override_resolves_to_override_material() {
    let mut scene = Scene::new();
    let mesh = dummy_mesh();
    let entity = scene.add_mesh(Mat4::IDENTITY, mesh);
    scene.world.insert_one(entity, MaterialOverride(7)).unwrap();

    let resolved = scene
        .world
        .query_one::<Option<&MaterialOverride>>(entity)
        .get()
        .unwrap()
        .map(|o| o.0)
        .unwrap_or(mesh.material_index);

    assert_eq!(resolved, 7);
}
