use sublime_framework::{
    Aabb, CAPSULE_INDEX_COUNT, CAPSULE_VERTEX_COUNT, CUBE_INDEX_COUNT, CUBE_VERTEX_COUNT,
    MESHLET_MAX_TRIANGLES, MESHLET_MAX_VERTICES, SPHERE_INDEX_COUNT, SPHERE_VERTEX_COUNT, Vertex,
    build_meshlets, capsule, cube, sphere,
};

#[test]
fn cube_generates_expected_vertex_and_index_counts() {
    let (vertices, indices) = cube();

    assert_eq!(vertices.len(), CUBE_VERTEX_COUNT);
    assert_eq!(indices.len(), CUBE_INDEX_COUNT);
}

#[test]
fn cube_indices_stay_within_vertex_bounds() {
    let (vertices, indices) = cube();

    assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));
}

#[test]
fn aabb_from_vertices_bounds_the_unit_cube() {
    let (vertices, _) = cube();

    let aabb = Aabb::from_vertices(&vertices);

    assert_eq!(aabb.min, [-0.5, -0.5, -0.5]);
    assert_eq!(aabb.max, [0.5, 0.5, 0.5]);
}

#[test]
fn aabb_from_vertices_handles_a_single_vertex() {
    let vertices = [Vertex {
        position: [1.0, 2.0, 3.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.0, 0.0],
    }];

    let aabb = Aabb::from_vertices(&vertices);

    assert_eq!(aabb.min, [1.0, 2.0, 3.0]);
    assert_eq!(aabb.max, [1.0, 2.0, 3.0]);
}

#[test]
#[should_panic]
fn aabb_from_vertices_panics_on_empty_slice() {
    Aabb::from_vertices(&[]);
}

/// Backface culling (`renderer.rs`) relies on every face using the same
/// winding. For each face's first triangle, `cross(v1 - v0, v2 - v0)` must be
/// *anti-parallel* to the stored face normal (a negative dot product): this is
/// the "clockwise as seen from outside" winding `Renderer` assumes when it
/// sets `FRONT_FACE = CLOCKWISE` after accounting for its Y-flipped viewport.
#[test]
fn cube_faces_share_consistent_winding() {
    let (vertices, indices) = cube();

    for face in indices.chunks(6) {
        let normal = vertices[face[0] as usize].normal;
        let v0 = vertices[face[0] as usize].position;
        let v1 = vertices[face[1] as usize].position;
        let v2 = vertices[face[2] as usize].position;

        let edge1 = sub(v1, v0);
        let edge2 = sub(v2, v0);
        let cross = cross(edge1, edge2);

        assert!(
            dot(cross, normal) < 0.0,
            "face with normal {normal:?} has winding facing the wrong way"
        );
    }
}

#[test]
fn sphere_generates_expected_vertex_and_index_counts() {
    let (vertices, indices) = sphere();

    assert_eq!(vertices.len(), SPHERE_VERTEX_COUNT);
    assert_eq!(indices.len(), SPHERE_INDEX_COUNT);
}

#[test]
fn sphere_indices_stay_within_vertex_bounds() {
    let (vertices, indices) = sphere();

    assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));
}

/// Same winding invariant as `cube_faces_share_consistent_winding`, but per
/// triangle rather than per quad since the sphere isn't flat-shaded per face.
#[test]
fn sphere_triangles_share_consistent_winding() {
    let (vertices, indices) = sphere();

    for triangle in indices.chunks(3) {
        let v0 = vertices[triangle[0] as usize];
        let v1 = vertices[triangle[1] as usize].position;
        let v2 = vertices[triangle[2] as usize].position;

        let edge1 = sub(v1, v0.position);
        let edge2 = sub(v2, v0.position);
        let cross = cross(edge1, edge2);

        // Degenerate triangles at the poles (zero-area, since every sector's
        // pole vertex sits at the same position) have an undefined cross
        // product direction; skip them. `sin(theta)` at the poles isn't
        // exactly zero in f32 (e.g. `sin(PI)` ~= -8.7e-8), so the cross
        // product is only *near* zero, not exactly — compare its squared
        // length against an epsilon rather than an exact match.
        const DEGENERATE_EPSILON_SQUARED: f32 = 1e-10;
        if dot(cross, cross) < DEGENERATE_EPSILON_SQUARED {
            continue;
        }

        assert!(
            dot(cross, v0.normal) < 0.0,
            "triangle with normal {:?} has winding facing the wrong way",
            v0.normal
        );
    }
}

#[test]
fn capsule_generates_expected_vertex_and_index_counts() {
    let (vertices, indices) = capsule(0.4, 1.0);

    assert_eq!(vertices.len(), CAPSULE_VERTEX_COUNT);
    assert_eq!(indices.len(), CAPSULE_INDEX_COUNT);
}

#[test]
fn capsule_indices_stay_within_vertex_bounds() {
    let (vertices, indices) = capsule(0.4, 1.0);

    assert!(indices.iter().all(|&i| (i as usize) < vertices.len()));
}

#[test]
fn capsule_total_height_matches_radius_and_cylinder_height() {
    let (vertices, _) = capsule(0.4, 1.0);

    let aabb = Aabb::from_vertices(&vertices);

    assert!((aabb.min[1] - -0.9).abs() < 1e-5);
    assert!((aabb.max[1] - 0.9).abs() < 1e-5);
    assert!((aabb.max[0] - 0.4).abs() < 1e-5);
    assert!((aabb.max[2] - 0.4).abs() < 1e-5);
}

/// Same winding invariant as `cube_faces_share_consistent_winding` and
/// `sphere_triangles_share_consistent_winding`.
#[test]
fn capsule_triangles_share_consistent_winding() {
    let (vertices, indices) = capsule(0.4, 1.0);

    for triangle in indices.chunks(3) {
        let v0 = vertices[triangle[0] as usize];
        let v1 = vertices[triangle[1] as usize].position;
        let v2 = vertices[triangle[2] as usize].position;

        let edge1 = sub(v1, v0.position);
        let edge2 = sub(v2, v0.position);
        let cross = cross(edge1, edge2);

        const DEGENERATE_EPSILON_SQUARED: f32 = 1e-10;
        if dot(cross, cross) < DEGENERATE_EPSILON_SQUARED {
            continue;
        }

        assert!(
            dot(cross, v0.normal) < 0.0,
            "triangle with normal {:?} has winding facing the wrong way",
            v0.normal
        );
    }
}

#[test]
fn build_meshlets_covers_every_cube_triangle_exactly_once() {
    let (vertices, indices) = cube();

    let meshlet_mesh = build_meshlets(&vertices, &indices);

    let total_triangles: usize = meshlet_mesh
        .meshlets
        .iter()
        .map(|meshlet| meshlet.triangle_count as usize)
        .sum();
    assert_eq!(total_triangles, indices.len() / 3);
}

#[test]
fn build_meshlets_respects_the_per_meshlet_vertex_and_triangle_limits() {
    let (vertices, indices) = sphere();

    let meshlet_mesh = build_meshlets(&vertices, &indices);

    assert!(!meshlet_mesh.meshlets.is_empty());
    for meshlet in &meshlet_mesh.meshlets {
        assert!(meshlet.vertex_count as usize <= MESHLET_MAX_VERTICES);
        assert!(meshlet.triangle_count as usize <= MESHLET_MAX_TRIANGLES);
    }
}

#[test]
fn build_meshlets_vertex_indirection_stays_within_the_source_vertex_buffer() {
    let (vertices, indices) = sphere();

    let meshlet_mesh = build_meshlets(&vertices, &indices);

    for meshlet in &meshlet_mesh.meshlets {
        let start = meshlet.vertex_offset as usize;
        let end = start + meshlet.vertex_count as usize;
        for &vertex_index in &meshlet_mesh.vertices[start..end] {
            assert!((vertex_index as usize) < vertices.len());
        }
    }
}

#[test]
fn build_meshlets_local_triangle_indices_stay_within_the_meshlet_vertex_slice() {
    let (vertices, indices) = capsule(0.4, 1.0);

    let meshlet_mesh = build_meshlets(&vertices, &indices);

    for meshlet in &meshlet_mesh.meshlets {
        let triangle_start = meshlet.triangle_offset as usize;
        let triangle_end = triangle_start + meshlet.triangle_count as usize * 3;
        for &local_index in &meshlet_mesh.triangles[triangle_start..triangle_end] {
            assert!((local_index as usize) < meshlet.vertex_count as usize);
        }
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
