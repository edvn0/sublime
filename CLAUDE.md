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

**Current status: implementation complete and spec-correct (validated SPIR-V,
clean Vulkan validation layers, all 76 tests pass), but the actual meshlet
draw corrupts the whole frame to solid white on this repo's test GPU (Intel
Arc, driver 101.8860) — see "Known issue" below before touching this again.**

### Done

- **CPU meshlet building** (`sublime-framework/src/mesh.rs`):
  `build_meshlets(vertices, indices) -> MeshletMesh` wraps
  `meshopt::clusterize::build_meshlets`. 64 max vertices / 124 max triangles
  per meshlet, tested in `tests/mesh_tests.rs`.
- **GPU buffers** (`gpu_context.rs`, `vk_device.rs`): `GpuContext`'s three
  sibling storage buffers (`meshlet_buffer`/`meshlet_vertex_buffer`/
  `meshlet_triangle_buffer`) and `VulkanDevice::register_meshlet_mesh`, which
  shifts meshlet vertex indices by `base_vertex` so they index directly into
  the *same shared* `vertex_buffer` the classic pipeline uses.
- **Device extension/feature** (`vk_device.rs`): `VK_EXT_mesh_shader` probed
  and enabled the same way as `VK_EXT_extended_dynamic_state3` —
  `Option<ash::ext::mesh_shader::Device>` field, `mesh_shader()` accessor.
  Also enabled `scalarBlockLayout` (core Vulkan 1.2) — **required**, not
  optional: every BDA-pointer-dereferenced struct with back-to-back `float3`
  fields (`InstanceData`, `MeshletInstance`) fails SPIR-V validation
  ("improperly straddling a 16-byte vector") without it.
- **Shaders**: `shaders/meshlet.slang` (mesh + fragment stage, all buffers
  reached via buffer-device-address pointers in push constants, same
  convention as `geometry.slang`, not descriptor sets). `geometry.slang`'s
  classic vertex shader was **also converted** from a per-instance
  vertex-attribute binding to reading `InstanceData` via a BDA pointer
  indexed by `SV_InstanceID` + `SV_StartInstanceLocation` (absolute instance
  index into one flat multi-draw-indirect-wide array) — this part is
  confirmed working and matches the pre-existing classic-pipeline screenshot
  exactly.
- **Pipeline** (`renderer.rs`): `create_meshlet_pipeline` — mesh+fragment
  stages, no vertex input state, real `vk::ShaderModule`s (not the
  `VK_KHR_maintenance5` inline-pNext trick — tried that too, see below).
- **Draw call**: one non-indirect `cmd_draw_mesh_tasks` per `MeshletDraw`
  entity, in its **own** dynamic-rendering instance (`cmd_begin_rendering`/
  `cmd_end_rendering`) separate from the classic pass — the classic pass now
  `STORE`s its MSAA color/depth (was `DONT_CARE`) and the meshlet pass
  `LOAD`s them, with an explicit same-layout barrier in between, finishing
  the MSAA resolve into `hdr_resolve_view` itself either way.
- **ECS + app wiring**: `scene::MeshletDraw` component (named to avoid
  colliding with `mesh::MeshletMesh`, the CPU-side `build_meshlets` result),
  `Scene::add_meshlet_mesh`, one demo magenta cube spawned in
  `sublime/src/main.rs` at `MESHLET_DEMO_POSITION`.

### Known issue — investigate before continuing

**Any actual mesh-shader draw that rasterizes a pixel corrupts the entire
frame to solid white, with zero Vulkan validation errors and zero panics.**
Confirmed via a long empirical bisection (see conversation/PR history, not
reproduced in detail here):

- Real bugs found and fixed along the way (all confirmed via `slangc`/
  `spirv-val`/`spirv-dis` directly, not guessed): `[[vk::builtin("BaseInstance")]]`
  is not real Slang syntax (silently became a phantom vertex attribute —
  the correct semantic is `SV_StartInstanceLocation`); the push-constant
  struct needs `scalarBlockLayout`/`-force-glsl-scalar-layout` for
  back-to-back `float3` fields; `SPV_EXT_mesh_shader` needs SPIR-V ≥1.4
  (`-capability spirv_1_4+SPV_EXT_mesh_shader`, wired up in
  `compile_shaders_with_capabilities`); `VkPhysicalDeviceFeatures::drawIndirectFirstInstance`
  was never enabled, which is a hard VUID violation
  (`VUID-VkDrawIndexedIndirectCommand-firstInstance-00554`) for *any*
  multi-group indirect draw with nonzero `firstInstance` — pre-existing, not
  new, but the classic pipeline's new `SV_StartInstanceLocation`-based
  absolute-instance-index scheme (see above) depends on the driver actually
  honoring it, so it's fixed too (`vk_device.rs`, `PhysicalDeviceFeatures`).
  All four are real, now fixed, confirmed via `spirv-val`.
- **Debug (validation-layer) builds are not a usable signal for this bug**:
  even the unmodified pre-mesh-shader baseline (`git stash`, no meshlet code
  at all) renders solid white under `cargo run` (debug) on this machine,
  while rendering correctly under `cargo run --release` — validation-layer
  overhead evidently perturbs this project's "first stable frame" capture
  heuristic. **Always reproduce/verify in `--release`**; debug-build output
  is only useful for reading the validation log text, not the screenshot.
- Ruled out (all re-verified in `--release` after the fixes above, still
  corrupts): mixing classic+mesh pipelines in one render pass (put them in
  separate passes — still corrupts); the `VK_KHR_maintenance5` inline-shader
  trick (switched to real `vk::ShaderModule`s — still corrupts); bad push
  constant/buffer-address values (logged at runtime — all looked sane:
  correct `meshlet_count`, non-null addresses, correct `meshlet_offset`);
  shader logic bugs (replaced the whole `meshMain` body with a hardcoded
  3-vertex/1-triangle output using **no buffer reads at all** — still
  corrupts the whole frame, and the hardcoded triangle itself never even
  became visible); mesh-shader device limits (checked
  `VkPhysicalDeviceMeshShaderPropertiesEXT` via `vulkaninfoSDK` — nowhere
  close to any limit for a 64-vertex/124-triangle meshlet); the missing
  `drawIndirectFirstInstance` feature (fixed it, re-tested in release — still
  corrupts, so it wasn't the cause of *this* bug, just a separate real bug).
- Not yet tried: the LunarG Crash Diagnostic Layer (`VK_LAYER_LUNARG_crash_diagnostic`,
  confirmed present in this SDK install) for actual GPU-hang diagnostics;
  testing on a different GPU/driver to see if this is Intel-Arc-driver-specific
  (mesh shading is a newer extension there); `RenderDoc`/`gfxreconstruct`
  capture for a frame-level GPU trace.
- **Working hypothesis**: a driver-level bug or an unmet-but-unvalidated
  requirement specific to this machine's Intel Arc mesh-shader implementation,
  since even a trivial, buffer-free mesh shader reproduces it. Re-verify on
  different hardware before assuming it's a driver bug and filing anything.

The demo entity (`sublime/src/main.rs`'s `meshlet_demo_entity`) is left wired
up and will currently produce a corrupted screenshot if run as-is with a
mesh-shader-capable GPU — this is expected until the issue above is resolved,
not a sign the rest of the plumbing is wrong.
