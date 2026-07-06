# sublime

A small Vulkan renderer/engine, split into two crates:

- `sublime-framework` — the engine library: device/swapchain abstraction
  (`vk_device.rs`, `null_swapchain.rs`), the ECS `Scene` (via `hecs`),
  `Camera`, mesh generation (`mesh.rs`), the `Renderer` (`renderer.rs`,
  Slang shaders compiled at runtime from `shaders/*.slang`).
- `sublime` — the app binary (`main.rs`): window/input handling, the
  procedural city, the player capsule, both cameras.

Run with `cargo run -p sublime`. `SUBLIME_NULL_SWAPCHAIN=1` skips real
Vulkan (device/renderer stay `None`); `SUBLIME_CAPTURE_PATH=out.png` takes a
headless screenshot on the first stable frame and exits — the way to verify
rendering changes without a human watching the window, e.g.:

```
SUBLIME_CAPTURE_PATH=scratch.png cargo run -p sublime --release
```

## Rendering pipeline today

Classic vertex/index, indirect-draw pipeline: `GpuContext` owns one shared
`vertex_buffer` and one shared `index_buffer` (host-visible, mapped); every
`StaticMesh` (cube, sphere, capsule, houses, ground, player) is just an
offset/count into them, registered once via
`VulkanDevice::register_static_mesh` and drawn every frame via
`cmd_draw_indexed_indirect` in `renderer.rs`.

Two cameras in `sublime/src/main.rs`, toggled with `Tab`:
- **Fly** (`CameraMode::Fly`): free-fly editor camera, WASD + right-drag
  mouse-look, 30 m/s, 45° vertical FOV.
- **Third-person** (`CameraMode::ThirdPerson`): orbits the player capsule
  via `Camera::orbit(target, distance)`; WASD walks the capsule relative to
  camera facing (4 m/s walk / 8 m/s sprint on Shift), 60° vertical FOV.
  Player capsule is 0.4m radius / 1.8m total height — real human scale,
  checked against the 3–12m houses and 500m city footprint.

Both cameras gate WASD/mouse-look on the right mouse button being held
(matches Unity/Unreal scene-view convention); this was a deliberate choice
to reuse one input convention rather than invent a second.

## In progress: GPU mesh shading (`VK_EXT_mesh_shader`)

Goal: render meshlets (à la `meshopt_buildMeshlets`) through
`VK_EXT_mesh_shader`, **additive** to the classic pipeline above — nothing
existing gets replaced, meshlet meshes are a second, opt-in path.

### Done

- **CPU meshlet building** (`sublime-framework/src/mesh.rs`):
  `build_meshlets(vertices, indices) -> MeshletMesh` wraps
  `meshopt::clusterize::build_meshlets` (the `meshopt` crate, v0.6.2 — added
  to `sublime-framework/Cargo.toml`, confirmed it builds natively in this
  environment). 64 max vertices / 124 max triangles per meshlet
  (`MESHLET_MAX_VERTICES`/`MESHLET_MAX_TRIANGLES`), `cone_weight = 0.0` (no
  cluster-cone culling yet). Tested in `tests/mesh_tests.rs`: full triangle
  coverage, per-meshlet limits respected, both vertex-indirection and local
  triangle indices bounds-checked.
- **GPU buffers** (`sublime-framework/src/gpu_context.rs`,
  `src/vk_device.rs`): `GpuContext` grew three sibling storage buffers
  (`BufferUsage::Storage`, host-visible-mapped, same style as the classic
  buffers) — `meshlet_buffer` (`MeshletDescriptor` array), `meshlet_vertex_buffer`
  (`u32` vertex-indirection), `meshlet_triangle_buffer` (`u8` local triangle
  indices). `VulkanDevice::register_meshlet_mesh(name, vertices, indices,
  material_index) -> MeshletStaticMesh` builds the meshlets and uploads them,
  **shifting each meshlet's vertex indices by the mesh's `base_vertex`** so
  they index directly into the *same shared* `vertex_buffer` the classic
  pipeline uses (no geometry duplication between the two paths). Growth/write
  logic factored into `ensure_storage_capacity`/`write_storage<T: Pod>`,
  shared by all three buffers, mirroring (without touching)
  `ensure_vertex_capacity`/`write_vertices`'s existing pattern.
- Confirmed via `cargo doc -p meshopt --no-deps` (read the generated HTML
  under `target/doc/meshopt/`, since the crate wasn't in the usual registry
  cache path in this environment) the exact API:
  `meshopt::VertexDataAdapter::new(bytes, stride, position_offset)`,
  `meshopt::clusterize::build_meshlets(indices: &[u32], &VertexDataAdapter,
  max_vertices, max_triangles, cone_weight) -> Meshlets`, and
  `Meshlets { meshlets: Vec<meshopt_Meshlet>, vertices: Vec<u32>, triangles:
  Vec<u8> }` where `meshopt_Meshlet` has `vertex_offset/triangle_offset/
  vertex_count/triangle_count: c_uint`.
- Confirmed via `Explore` agent that `ash 0.38.0+1.3.281` (already pinned,
  no upgrade needed) has `ash::ext::mesh_shader::Device` (with
  `cmd_draw_mesh_tasks`/`_indirect`/`_indirect_count`),
  `vk::PhysicalDeviceMeshShaderFeaturesEXT`,
  `vk::PhysicalDeviceMeshShaderPropertiesEXT`, and
  `vk::DrawMeshTasksIndirectCommandEXT`.
- User confirmed Slang (this engine's runtime shader compiler,
  `shader-slang` crate) can compile a mesh-shader entry point — **taken on
  faith, not independently verified in this repo yet.** If the first mesh
  shader pipeline creation fails or produces garbage SPIR-V, that
  assumption is the first thing to re-check.

### Not done yet — pick up here

1. **Device extension/feature enabling** (`vk_device.rs`,
   `create_logical_device`): follow the exact existing pattern used for
   `VK_EXT_extended_dynamic_state3` (lines ~483–529) — probe
   `ash::ext::mesh_shader::NAME` via `enumerate_device_extension_properties`,
   push `vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true)`
   (skip `task_shader`/amplification for v1) onto `DeviceCreateInfo` via
   `push_next`, and store `Option<ash::ext::mesh_shader::Device>` as a new
   `VulkanDevice` field (constructed the same way
   `extended_dynamic_state3` is, `ash::ext::mesh_shader::Device::new(&instance,
   &device)`), with an accessor mirroring `extended_dynamic_state3()`.
2. **Shader**: new `sublime-framework/shaders/meshlet.slang` — a
   `mesh`-stage entry point reading `MeshletDescriptor`/vertex-indirection/
   triangle SSBOs (bind them the same way `geometry.slang`'s existing SSBOs
   are bound — check `renderer.rs`'s descriptor set layout for the current
   binding convention before inventing a new one) plus a `fragment` stage;
   reuse `geometry.slang`'s lighting/fragment logic rather than duplicating
   it if Slang's `import`/module system allows sharing it cleanly.
3. **Pipeline** (`renderer.rs`): a new `create_meshlet_pipeline`, mirroring
   `create_pipeline`'s shape but with **no vertex input state** (mesh
   shaders don't consume vertex buffers via fixed-function vertex input —
   they read via SSBOs/push constants instead) and stages
   `MESH_EXT`/`FRAGMENT_EXT` instead of `VERTEX`/`FRAGMENT`.
4. **Draw call**: `cmd_draw_mesh_tasks(command_buffer, meshlet_count, 1, 1)`
   per meshlet-mesh instance (start non-indirect for simplicity; the
   existing classic pipeline's `cmd_draw_indexed_indirect` batching is a
   later optimization, not a v1 requirement), passing the instance's
   transform/material via push constants the same way the classic pipeline
   does.
5. **Wire it into the app**: spawn one demo entity through
   `register_meshlet_mesh` in `sublime/src/main.rs` (e.g. render one house as
   a meshlet mesh instead of a raw cube) and verify end-to-end via
   `SUBLIME_CAPTURE_PATH` — this is the actual proof the whole path works,
   the same way the capsule/city changes were verified.

None of the "not done yet" steps have been attempted — no pipeline code, no
`.slang` mesh shader source, no draw call exists anywhere in the tree yet.
Everything in "Done" is committed (see `git log`) and passing
`cargo test --workspace`.
