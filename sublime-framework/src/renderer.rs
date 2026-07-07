use std::collections::HashMap;
use std::path::Path;
use std::sync::mpsc::Receiver;
use std::time::Duration;

use ash::vk;
use notify_debouncer_mini::notify::RecommendedWatcher;
use notify_debouncer_mini::notify::RecursiveMode;
use notify_debouncer_mini::{DebounceEventResult, Debouncer, new_debouncer};
use shader_slang::Downcast;
use vk_mem::Alloc;

use crate::camera::Camera;
use crate::device::{
    BufferHandle, BufferRecord, BufferTag, GPUDevice, ImageViewHandle, SamplerHandle,
};
use crate::device_error::DeviceError;
use crate::material::{AlphaMode, Material, SHADOW_FLAG_CASTS};
use crate::mesh::{MeshletStaticMesh, StaticMesh};
use crate::object_pool::Pool;
use crate::scene::{MaterialOverride, Mesh, MeshletDraw, Scene, Transform};
use crate::swapchain::{AcquiredFrame, MAX_FRAMES_IN_FLIGHT};
use crate::vertex::{InstanceData, Vertex};
use crate::vk_device::VulkanDevice;

const SHADER_SEARCH_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders");
/// Shared Slang modules (`Material`, lighting, VSM shadow sampling, ...)
/// imported by multiple shader files under `SHADER_SEARCH_DIR` — see
/// `shaders/include/*.slang`.
const SHADER_INCLUDE_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/include");
const SHADER_MODULE_NAME: &str = "geometry";
const VERTEX_ENTRY_POINT: &str = "vertexMain";
const FRAGMENT_ENTRY_POINT: &str = "fragmentMain";
const MESHLET_MODULE_NAME: &str = "meshlet";
const MESH_ENTRY_POINT: &str = "meshMain";
const SHADOW_MODULE_NAME: &str = "shadow";
const SHADOW_MESHLET_MODULE_NAME: &str = "shadow_meshlet";
const BLUR_MODULE_NAME: &str = "blur";
/// Slang's default SPIR-V codegen renames every entry point to `main`
/// regardless of its Slang-side name (`vulkan_use_entry_point_name` would
/// preserve the original name, but isn't enabled here), so both pipeline
/// stages must look up `main` rather than `VERTEX_ENTRY_POINT`/`FRAGMENT_ENTRY_POINT`.
const SPIRV_ENTRY_POINT_NAME: &str = "main";
/// Debounce window for the shader hot-reload watcher: coalesces the burst of
/// filesystem events a single editor save can produce (write + rename, or
/// multiple writes) into one reload.
const SHADER_RELOAD_DEBOUNCE: Duration = Duration::from_millis(200);

const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
/// The geometry pass renders into this format (both the MSAA color target and
/// its single-sample resolve), giving specular highlights above 1.0 headroom
/// to survive until the tonemap pass maps them down to the swapchain's LDR format.
const HDR_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const CLEAR_COLOR: [f32; 4] = [0.02, 0.02, 0.05, 1.0];
const CLEAR_DEPTH: f32 = 0.0;
const TONEMAP_MODULE_NAME: &str = "tonemap";
/// Assumed byte width of the swapchain's color format when sizing/reading
/// screenshot readback buffers. Holds for every 8-bit-per-channel BGRA/RGBA
/// format `VulkanSwapchain::choose_surface_format` can select (desktop
/// surfaces essentially always report one of these).
const CAPTURE_BYTES_PER_PIXEL: u32 = 4;
/// Vertex count for the tonemap pass's fullscreen triangle (see
/// `tonemap.slang`'s `vertexMain`): one oversized triangle covering the whole
/// screen, clipped by the viewport, needs no vertex/index buffers.
const FULLSCREEN_TRIANGLE_VERTEX_COUNT: u32 = 3;

/// The three baked pipeline variants every classic/meshlet draw picks between,
/// keyed off each instance's resolved `Material::alpha_mode`. Blend-vs-not and
/// alpha-to-coverage-vs-not are *static* `vk::GraphicsPipelineCreateInfo`
/// fields (color-blend-attachment / multisample state) rather than dynamic
/// state — `VK_EXT_extended_dynamic_state3` is only enabled here for
/// `rasterization_samples` (see `vk_device.rs`; its other dynamic-blend/A2C
/// feature bits aren't requested, since they're not reliably supported on
/// this project's Intel Arc target) — so switching between them means
/// binding a different `vk::Pipeline`, not just setting dynamic state.
/// Depth-write for `Blend` is still toggled dynamically
/// (`cmd_set_depth_write_enable`), since that *is* core dynamic state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum PipelineVariant {
    Opaque,
    Mask,
    Blend,
}

/// Every variant, in the fixed order their sibling pipeline arrays
/// (`Renderer::pipelines`/`meshlet_pipelines`) and draw order use: opaque and
/// mask geometry both write depth and are order-independent, so they draw
/// first; blend draws last, depth-tested but not depth-writing, unsorted.
const PIPELINE_VARIANTS: [PipelineVariant; 3] = [
    PipelineVariant::Opaque,
    PipelineVariant::Mask,
    PipelineVariant::Blend,
];

impl PipelineVariant {
    fn index(self) -> usize {
        match self {
            PipelineVariant::Opaque => 0,
            PipelineVariant::Mask => 1,
            PipelineVariant::Blend => 2,
        }
    }

    fn from_alpha_mode(alpha_mode: u32) -> Self {
        if alpha_mode == AlphaMode::Mask as u32 {
            PipelineVariant::Mask
        } else if alpha_mode == AlphaMode::Blend as u32 {
            PipelineVariant::Blend
        } else {
            PipelineVariant::Opaque
        }
    }
}

/// Upper bound on instances drawn per frame; sizes the per-frame instance buffer.
const MAX_INSTANCES: usize = 4096;
/// Upper bound on distinct `StaticMesh`es drawn in a single frame; sizes the
/// per-frame indirect-command buffer (one `DrawIndexedIndirectCommand` per mesh).
const MAX_MESH_DRAWS: usize = 64;
/// Upper bound on registered materials; sizes the per-frame material buffer.
const MAX_MATERIALS: usize = 256;
/// The push constant is three buffer device addresses (pointers): the current
/// frame's `FrameUniforms` slice, the material buffer, and the instance
/// buffer; all other per-frame data lives in those buffers instead. There is
/// no per-instance vertex-attribute binding — `vertexMain` indexes the
/// instance buffer directly (see `geometry.slang`). The bindless sampler
/// binding doesn't need a push-constant slot: `main.rs` registers exactly one
/// real sampler, which always lands in bindless slot 0 (see `Textured`'s
/// doc comment), so `geometry.slang` reads `gSamplers[0]` directly.
const PUSH_CONSTANT_SIZE: u32 = 4 * std::mem::size_of::<vk::DeviceAddress>() as u32;

/// Mirrors the `PushConstants` struct in `geometry.slang`: four buffer
/// device addresses, `frame`, `materials`, `instances`, then `cascades`, in
/// that order.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PushConstants {
    frame: vk::DeviceAddress,
    materials: vk::DeviceAddress,
    instances: vk::DeviceAddress,
    cascades: vk::DeviceAddress,
}

/// The tonemap pass's push constant: the bindless `SampledImage2D` slot for
/// this frame's HDR resolve view, and the bindless `Sampler` slot to read it
/// with — both dynamically uniform across the fullscreen triangle's
/// invocations, unlike `geometry.slang`'s per-instance material textures, so
/// `tonemap.slang` doesn't need `NonUniformResourceIndex` to index with them.
const TONEMAP_PUSH_CONSTANT_SIZE: u32 = 2 * std::mem::size_of::<u32>() as u32;

/// Mirrors `tonemap.slang`'s `PushConstants`: `hdrIndex` then `samplerIndex`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TonemapPushConstants {
    hdr_index: u32,
    sampler_index: u32,
}

/// Upper bound on `MeshletMesh` instances drawn per frame; sizes the
/// per-frame meshlet-instance buffer. Each is a separate, non-indirect
/// `cmd_draw_mesh_tasks` call (see the "out of scope" note on batching in
/// `CLAUDE.md`).
const MAX_MESHLET_DRAWS: usize = 64;
/// The meshlet pipeline's push constant is seven buffer device addresses
/// (pointers): `frame`, `materials`, `vertices`, `meshlets`,
/// `meshlet_vertices`, `meshlet_triangles`, `instance` — mirroring
/// `meshlet.slang`'s `PushConstants` exactly. All per-draw data (model
/// transform, material index, meshlet base) lives behind the `instance`
/// pointer instead of being packed into the push constant directly, so it
/// isn't subject to constant-buffer vector-packing rules.
const MESHLET_PUSH_CONSTANT_SIZE: u32 = 8 * std::mem::size_of::<vk::DeviceAddress>() as u32;

/// Mirrors `meshlet.slang`'s `PushConstants`: eight buffer device addresses,
/// in declaration order.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshletPushConstants {
    frame: vk::DeviceAddress,
    materials: vk::DeviceAddress,
    vertices: vk::DeviceAddress,
    meshlets: vk::DeviceAddress,
    meshlet_vertices: vk::DeviceAddress,
    meshlet_triangles: vk::DeviceAddress,
    instance: vk::DeviceAddress,
    cascades: vk::DeviceAddress,
}

/// Mirrors `shadow.slang`'s `PushConstants`: a plain `light_view_proj`
/// matrix value (not a buffer-device-address pointer — a new one is pushed
/// before every cascade's draw, so there's no per-frame buffer to point
/// into), then `materials`/`instances` addresses.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowPushConstants {
    light_view_proj: [f32; 16],
    materials: vk::DeviceAddress,
    instances: vk::DeviceAddress,
}

/// Mirrors `shadow_meshlet.slang`'s `PushConstants`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ShadowMeshletPushConstants {
    light_view_proj: [f32; 16],
    materials: vk::DeviceAddress,
    vertices: vk::DeviceAddress,
    meshlets: vk::DeviceAddress,
    meshlet_vertices: vk::DeviceAddress,
    meshlet_triangles: vk::DeviceAddress,
    instance: vk::DeviceAddress,
}

/// Mirrors `blur.slang`'s `PushConstants`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BlurPushConstants {
    source_index: u32,
    sampler_index: u32,
    texel_step: [f32; 2],
}

/// Mirrors `meshlet.slang`'s `MeshletInstance`, reached through the push
/// constant's `instance` pointer. Compressed the same way `InstanceData` is
/// for the classic pipeline: each of the 4 model-matrix columns keeps only
/// its top 3 elements (the dropped bottom row is always `(0, 0, 0, 1)` for an
/// affine transform). Tightly packed (no cbuffer vector padding), matching
/// every other BDA-dereferenced struct in this codebase.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshletInstance {
    columns: [[f32; 3]; 4],
    material_index: u32,
    meshlet_base: u32,
}

impl MeshletInstance {
    /// # Panics
    /// In debug builds, panics if `model` isn't affine — see
    /// `InstanceData::from_model`, which this mirrors.
    fn from_model(model: glam::Mat4, material_index: u32, meshlet_base: u32) -> Self {
        let instance = InstanceData::from_model(model, material_index);
        Self {
            columns: instance.columns,
            material_index,
            meshlet_base,
        }
    }
}

/// Mirrors `FrameUniforms` in `geometry.slang`, accessed there through a raw
/// `FrameUniforms*` buffer-device-address pointer rather than a push constant.
/// Field order/types must match Slang's "natural" (tightly packed) layout for
/// buffer pointers exactly: offsets 0/64/76/80/84, no trailing padding —
/// verified with `slangc -target spirv` + `spirv-dis` against this exact
/// field list.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniforms {
    view_proj: [f32; 16],
    camera_position: [f32; 3],
    time_seconds: f32,
    delta_seconds: f32,
    /// Unit direction *toward* the sun, computed once here (`sun_direction`)
    /// rather than separately inside `geometry.slang`/`meshlet.slang` — both
    /// shaders' lighting and the CPU-side cascade-fitting math
    /// (`compute_cascades`) must agree on the exact same direction.
    light_direction: [f32; 3],
}

/// Radians/second the sun orbits, and the height of its orbit circle above
/// the XZ plane — matches the constants `geometry.slang`/`meshlet.slang` used
/// to hardcode this same formula before shadow mapping needed it on the CPU
/// side too (`compute_cascades`).
const SUN_ORBIT_SPEED: f32 = 0.0;
const SUN_ORBIT_HEIGHT: f32 = 0.6;

/// Unit direction toward the sun at `time_seconds`, shared by `FrameUniforms`
/// (for both shaders' lighting) and `compute_cascades` (for fitting the
/// shadow cascades to the same light).
fn sun_direction(time_seconds: f32) -> glam::Vec3 {
    let angle = time_seconds * SUN_ORBIT_SPEED;
    glam::Vec3::new(angle.cos(), SUN_ORBIT_HEIGHT, angle.sin()).normalize()
}

/// Number of shadow cascades, and the (square) resolution of each cascade's
/// moments/blur-scratch render targets. Fixed rather than runtime-configurable,
/// matching this project's other fixed-size-array conventions (e.g.
/// `MESHLET_MAX_VERTICES`).
const MAX_CASCADES: usize = 4;
const SHADOW_MAP_RESOLUTION: u32 = 2048;
/// Blend factor between logarithmic and uniform cascade splitting in
/// `compute_cascades`'s "practical split scheme": `0.0` = pure uniform
/// (equal-depth bands), `1.0` = pure logarithmic (equal-*ratio* bands, which
/// favors near-camera resolution). `0.5` balances the two.
const CASCADE_SPLIT_LAMBDA: f32 = 0.5;

/// Mirrors `CascadeData` in `geometry.slang`/`meshlet.slang`, reached there
/// through a raw `CascadeData*` buffer-device-address pointer. Field order
/// must match Slang's natural (tightly packed) layout exactly, same
/// contract as `FrameUniforms`/`Material`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CascadeData {
    light_view_proj: [[f32; 16]; MAX_CASCADES],
    /// Camera-space distance marking each cascade's far edge (cascade 0's
    /// near edge is implicitly `camera.near`); `geometry.slang`/
    /// `meshlet.slang` pick a fragment's cascade by comparing its distance
    /// from the camera against these, in order.
    split_depths: [f32; MAX_CASCADES],
    /// Each cascade's bindless `SampledImage2D` slot for the *current*
    /// frame-in-flight (`Renderer::render` refreshes these every frame, same
    /// reasoning as `hdr_resolve_bindless_handles`).
    shadow_map_indices: [u32; MAX_CASCADES],
    /// Bindless `Sampler` slot for `shadow_sampler_handle` (`LINEAR`/
    /// `CLAMP_TO_EDGE`) — distinct from `geometry.slang`'s hardcoded
    /// material-sampler slot 0, so it's threaded through here instead.
    shadow_sampler_index: u32,
}

/// Fits `MAX_CASCADES` light-space view-projection matrices to `camera`'s
/// current view frustum, split along `[camera.near, camera.far]` via the
/// "practical split scheme" (a blend of logarithmic and uniform splits, see
/// `CASCADE_SPLIT_LAMBDA`). Each cascade is fit to a bounding sphere around
/// that split band's 8 world-space frustum corners, so the ortho box's size
/// stays constant as the camera rotates (only translating as it moves) —
/// combined with texel-snapping below, this keeps cascade shadow edges from
/// "swimming" frame to frame as the camera moves. `shadow_map_index_for(i)`
/// resolves cascade `i`'s current frame-in-flight bindless handle.
fn compute_cascades(
    camera: &Camera,
    aspect: f32,
    light_direction: glam::Vec3,
    shadow_map_index_for: impl Fn(usize) -> u32,
    shadow_sampler_index: u32,
) -> CascadeData {
    let near = camera.near;
    let far = camera.far;

    let mut split_depths = [0.0f32; MAX_CASCADES];
    for (i, split) in split_depths.iter_mut().enumerate() {
        let p = (i + 1) as f32 / MAX_CASCADES as f32;
        let log_split = near * (far / near).powf(p);
        let uniform_split = near + (far - near) * p;
        *split = CASCADE_SPLIT_LAMBDA * log_split + (1.0 - CASCADE_SPLIT_LAMBDA) * uniform_split;
    }

    // Same view-space axes `Camera::view_proj` builds its view matrix from
    // (`camera.rs`'s LH, Y-up, +Z-forward convention): `up` derived from
    // `forward`/`right` the same way `Camera::right`'s doc comment derives
    // `right` from `WORLD_UP`/`forward`, so the frustum corners below match
    // exactly what the camera actually renders.
    let forward = camera.forward();
    let right = camera.right();
    let up = forward.cross(right).normalize();
    let tan_half_fov_y = (camera.fov_y_radians * 0.5).tan();

    let mut light_view_proj = [[0.0f32; 16]; MAX_CASCADES];
    let mut shadow_map_indices = [0u32; MAX_CASCADES];

    let mut band_near = near;
    for (i, split_depth) in split_depths.iter().enumerate() {
        let band_far = *split_depth;
        let corners = frustum_corners_world(
            camera.position,
            forward,
            right,
            up,
            aspect,
            tan_half_fov_y,
            band_near,
            band_far,
        );

        let corner_count = corners.len() as f32;
        let center = corners.iter().fold(glam::Vec3::ZERO, |sum, &c| sum + c) / corner_count;
        let radius = corners
            .iter()
            .map(|&c| (c - center).length())
            .fold(0.0f32, f32::max);

        let light_up = if light_direction.dot(glam::Vec3::Y).abs() > 0.99 {
            glam::Vec3::Z
        } else {
            glam::Vec3::Y
        };
        let eye = center + light_direction * radius;
        let mut light_view = glam::camera::lh::view::look_at_mat4(eye, center, light_up);

        // Texel-snapping: round the light-space XY translation to whole
        // texel increments so the ortho box moves in fixed steps rather than
        // sub-texel amounts as the camera moves (see this function's doc
        // comment).
        let texel_size = (2.0 * radius) / SHADOW_MAP_RESOLUTION as f32;
        let origin_light_space = light_view.transform_point3(glam::Vec3::ZERO);
        let snap = |value: f32| (value / texel_size).round() * texel_size - value;
        let offset = glam::Vec3::new(snap(origin_light_space.x), snap(origin_light_space.y), 0.0);
        light_view = glam::Mat4::from_translation(offset) * light_view;

        // Y-down NDC, Z in [0,1], linear (orthographic) — usable directly as
        // the VSM depth value with no extra linearization (see `shadow.slang`).
        let light_proj = glam::camera::lh::proj::vulkan::orthographic(
            -radius,
            radius,
            -radius,
            radius,
            0.0,
            2.0 * radius,
        );

        light_view_proj[i] = (light_proj * light_view).to_cols_array();
        shadow_map_indices[i] = shadow_map_index_for(i);
        band_near = band_far;
    }

    CascadeData {
        light_view_proj,
        split_depths,
        shadow_map_indices,
        shadow_sampler_index,
    }
}

/// The 8 world-space corners of the camera frustum slice between
/// `near_depth` and `far_depth` along `forward`, using the same `right`/`up`
/// axes the renderer's actual view matrix uses.
fn frustum_corners_world(
    position: glam::Vec3,
    forward: glam::Vec3,
    right: glam::Vec3,
    up: glam::Vec3,
    aspect: f32,
    tan_half_fov_y: f32,
    near_depth: f32,
    far_depth: f32,
) -> [glam::Vec3; 8] {
    let corners_at = |depth: f32| {
        let half_height = depth * tan_half_fov_y;
        let half_width = half_height * aspect;
        let center = position + forward * depth;
        [
            center + up * half_height - right * half_width,
            center + up * half_height + right * half_width,
            center - up * half_height - right * half_width,
            center - up * half_height + right * half_width,
        ]
    };
    let near = corners_at(near_depth);
    let far = corners_at(far_depth);
    [
        near[0], near[1], near[2], near[3], far[0], far[1], far[2], far[3],
    ]
}

/// A raw VMA-backed buffer, optionally persistently mapped for per-frame CPU writes.
struct GpuBuffer {
    buffer: vk::Buffer,
    allocation: vk_mem::Allocation,
    mapped_ptr: *mut u8,
}

impl GpuBuffer {
    fn create(
        allocator: &vk_mem::Allocator,
        size_bytes: vk::DeviceSize,
        usage: vk::BufferUsageFlags,
        host_visible: bool,
    ) -> Result<Self, DeviceError> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size_bytes)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let mut alloc_info = vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::AutoPreferDevice,
            ..Default::default()
        };
        if host_visible {
            alloc_info.flags = vk_mem::AllocationCreateFlags::MAPPED
                | vk_mem::AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE;
        }

        let (buffer, allocation) = unsafe { allocator.create_buffer(&buffer_info, &alloc_info) }
            .map_err(DeviceError::ResourceAllocation)?;

        let mapped_ptr = if host_visible {
            allocator.get_allocation_info(&allocation).mapped_data as *mut u8
        } else {
            std::ptr::null_mut()
        };

        Ok(Self {
            buffer,
            allocation,
            mapped_ptr,
        })
    }

    /// # Safety
    /// `bytes.len()` must not exceed the buffer's size, and the buffer must have
    /// been created with `host_visible = true`.
    unsafe fn write(&mut self, bytes: &[u8]) {
        debug_assert!(!self.mapped_ptr.is_null(), "buffer is not host-visible");
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped_ptr, bytes.len());
        }
    }

    fn destroy(&mut self, allocator: &vk_mem::Allocator) {
        unsafe { allocator.destroy_buffer(self.buffer, &mut self.allocation) };
    }

    /// Creates a host-visible buffer sized for a GPU-to-CPU copy, using
    /// `HOST_ACCESS_RANDOM` (rather than `GpuBuffer::create`'s
    /// `HOST_ACCESS_SEQUENTIAL_WRITE`) so VMA prefers cached memory for the
    /// CPU reads `Renderer::poll_capture` does once the copy completes.
    fn create_readback(
        allocator: &vk_mem::Allocator,
        size_bytes: vk::DeviceSize,
    ) -> Result<Self, DeviceError> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size_bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let alloc_info = vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::AutoPreferHost,
            flags: vk_mem::AllocationCreateFlags::MAPPED
                | vk_mem::AllocationCreateFlags::HOST_ACCESS_RANDOM,
            ..Default::default()
        };

        let (buffer, allocation) = unsafe { allocator.create_buffer(&buffer_info, &alloc_info) }
            .map_err(DeviceError::ResourceAllocation)?;
        let mapped_ptr = allocator.get_allocation_info(&allocation).mapped_data as *mut u8;

        Ok(Self {
            buffer,
            allocation,
            mapped_ptr,
        })
    }
}

/// A screenshot, read back from the swapchain once its GPU-side copy is
/// provably complete (see `Renderer::poll_capture`). Pixels are tightly
/// packed rows in `format`'s native channel order (e.g. BGRA for
/// `B8G8R8A8_SRGB`), matching whatever format the swapchain was created with.
pub struct CapturedFrame {
    pub width: u32,
    pub height: u32,
    pub format: vk::Format,
    pub pixels: Vec<u8>,
}

/// A screenshot copy queued on `frame_index`'s command buffer. That slot's
/// `in_flight_fence` is only ever waited on again the next time
/// `acquire_next_image` cycles back to `frame_index` (see
/// `Renderer::poll_capture`), which is exactly when this copy is guaranteed
/// finished — so the buffer can be read without ever calling `wait_idle` on
/// the render loop's hot path.
struct PendingCapture {
    buffer: GpuBuffer,
    frame_index: usize,
    extent: vk::Extent2D,
    format: vk::Format,
}

/// Draws every `(Transform, Mesh)` in a `Scene`, batched into one indirect
/// draw call per frame with one `DrawIndexedIndirectCommand` per distinct
/// `StaticMesh`, using Vulkan 1.3 dynamic rendering.
///
/// Static mesh geometry lives in the `VulkanDevice`'s `GpuContext` and is
/// uploaded once at registration, never resubmitted. `Renderer` owns its
/// pipeline, depth buffer, and one instance/indirect buffer pair per frame in
/// flight so CPU writes for frame N never race the GPU still reading frame
/// N-1's data.
pub struct Renderer {
    pipeline_layout: vk::PipelineLayout,
    // Indexed by `PipelineVariant::index` — see its doc comment for why this
    // is three baked pipelines rather than one plus dynamic state.
    pipelines: [vk::Pipeline; 3],

    // Watches `SHADER_SEARCH_DIR` for `.slang` edits; `poll_shader_reload`
    // drains `shader_change_rx` once per frame and recompiles+recreates the
    // pipelines below in place. The watcher itself is never read again after
    // construction — only kept alive so its background thread keeps running.
    _shader_watcher: Debouncer<RecommendedWatcher>,
    shader_change_rx: Receiver<DebounceEventResult>,

    color_format: vk::Format,
    sample_count: vk::SampleCountFlags,

    extent: vk::Extent2D,
    // One copy per frame in flight, so frame N+1's writes never race frame
    // N's still-in-flight reads/writes of the same attachment (unlike the
    // swapchain images, these aren't cycled by the swapchain itself).
    depth_images: Vec<vk::Image>,
    depth_allocations: Vec<vk_mem::Allocation>,
    depth_views: Vec<vk::ImageView>,
    msaa_color_images: Vec<vk::Image>,
    msaa_color_allocations: Vec<vk_mem::Allocation>,
    msaa_color_views: Vec<vk::ImageView>,
    // Single-sample HDR resolve target the geometry pass's MSAA color target
    // resolves into; the tonemap pass then samples this to produce the final
    // LDR image written to the swapchain. One per frame in flight, same
    // reasoning as the depth/MSAA targets above.
    hdr_resolve_images: Vec<vk::Image>,
    hdr_resolve_allocations: Vec<vk_mem::Allocation>,
    hdr_resolve_views: Vec<vk::ImageView>,

    tonemap_pipeline_layout: vk::PipelineLayout,
    tonemap_pipeline: vk::Pipeline,
    // Bindless `Sampler` binding slot (CLAMP_TO_EDGE/NEAREST — a fullscreen
    // resolve-target sample, not a tiled texture like the geometry pass's
    // materials), registered once and reused every frame via push constant
    // rather than a per-pass descriptor set.
    tonemap_sampler_handle: SamplerHandle,
    // One bindless `SampledImage2D` slot per frame in flight, each pointing
    // at that frame's `hdr_resolve_views` entry — kept in sync by `resize`.
    // Replaces the old per-pass descriptor-set/pool: reading the HDR resolve
    // target through the same bindless array every other sampled texture
    // uses, indexed via push constant instead of a separate `vkCmdBindDescriptorSets`.
    hdr_resolve_bindless_handles: Vec<ImageViewHandle>,

    // Set by `request_capture`, consumed by `render`, which starts the actual
    // GPU-side copy; `poll_capture` later reads the result back once safe.
    capture_requested: bool,
    pending_capture: Option<PendingCapture>,

    // Backing storage for `InstanceData`, one per frame in flight; the shader
    // reaches these through a buffer-device-address pointer passed as part of
    // the push constant (see `instance_addresses`), not a vertex-attribute binding.
    instance_buffers: Vec<GpuBuffer>,
    instance_addresses: Vec<vk::DeviceAddress>,
    indirect_buffers: Vec<GpuBuffer>,
    // Backing storage for `FrameUniforms`, one per frame in flight; the shader
    // reaches these through a buffer-device-address pointer passed as part of
    // the push constant (see `frame_uniform_addresses`).
    frame_uniform_buffers: Vec<GpuBuffer>,
    frame_uniform_addresses: Vec<vk::DeviceAddress>,
    // Backing storage for the material array, one per frame in flight;
    // rewritten each frame from `GpuContext::materials` and reached through a
    // buffer-device-address pointer (see `material_addresses`).
    material_buffers: Vec<GpuBuffer>,
    material_addresses: Vec<vk::DeviceAddress>,

    // `None` when the physical device lacks `VK_EXT_mesh_shader`. Indexed by
    // `PipelineVariant::index`, same as `pipelines`.
    meshlet_pipeline_layout: Option<vk::PipelineLayout>,
    meshlet_pipelines: Option<[vk::Pipeline; 3]>,
    // Backing storage for one `MeshletInstance` per `MeshletMesh` drawn this
    // frame, one buffer per frame in flight; each instance is reached through
    // a buffer-device-address pointer computed by offsetting
    // `meshlet_instance_addresses[frame_index]` (see `Renderer::render`).
    meshlet_instance_buffers: Vec<GpuBuffer>,
    meshlet_instance_addresses: Vec<vk::DeviceAddress>,

    // Shadow cascades (see `compute_cascades`/`CascadeData`). All flat
    // `Vec`s below are indexed `frame_index * MAX_CASCADES + cascade`
    // (rather than `Vec<[T; MAX_CASCADES]>`) since several element types
    // here (`vk_mem::Allocation`) aren't `Copy`, so a fixed-size-array
    // literal can't be built incrementally the way the flat `Vec` can via
    // repeated `push`.
    // Bindless `Sampler` slot for reading shadow moments/blur-scratch
    // textures: `LINEAR`/`CLAMP_TO_EDGE` (bilinear helps VSM smoothness;
    // clamping avoids wraparound at a cascade's texture edge), distinct from
    // both `tonemap_sampler_handle` (`NEAREST`) and the single shared
    // material sampler `geometry.slang` hardcodes as bindless slot 0.
    shadow_sampler_handle: SamplerHandle,
    shadow_pipeline_layout: vk::PipelineLayout,
    shadow_pipeline: vk::Pipeline,
    shadow_meshlet_pipeline_layout: Option<vk::PipelineLayout>,
    shadow_meshlet_pipeline: Option<vk::Pipeline>,
    blur_pipeline_layout: vk::PipelineLayout,
    blur_pipeline: vk::Pipeline,
    // Persistent per-cascade moments targets, sampled by the main
    // classic/meshlet passes — one bindless handle per (frame-in-flight,
    // cascade) pair, refreshed into `CascadeData::shadow_map_indices` each
    // frame (same reasoning as `hdr_resolve_bindless_handles`).
    shadow_moments_images: Vec<vk::Image>,
    shadow_moments_allocations: Vec<vk_mem::Allocation>,
    shadow_moments_views: Vec<vk::ImageView>,
    shadow_moments_bindless_handles: Vec<ImageViewHandle>,
    // Blur ping-pong scratch: one per frame-in-flight, reused sequentially
    // across all `MAX_CASCADES` cascades within that frame (no cross-cascade
    // dependency, so a single scratch target suffices instead of one per
    // cascade — see the plan's memory-budget note).
    shadow_blur_scratch_images: Vec<vk::Image>,
    shadow_blur_scratch_allocations: Vec<vk_mem::Allocation>,
    shadow_blur_scratch_views: Vec<vk::ImageView>,
    shadow_blur_scratch_bindless_handles: Vec<ImageViewHandle>,
    // Depth-test scratch for the shadow depth passes: also one per
    // frame-in-flight, reused across cascades (its contents never need to
    // survive past the cascade that just wrote it, unlike `hdr_resolve`).
    shadow_depth_scratch_images: Vec<vk::Image>,
    shadow_depth_scratch_allocations: Vec<vk_mem::Allocation>,
    shadow_depth_scratch_views: Vec<vk::ImageView>,
    // Backing storage for `CascadeData`, one per frame in flight, reached
    // through a buffer-device-address pointer (see `cascade_addresses`),
    // same pattern as `frame_uniform_buffers`/`material_buffers`.
    cascade_buffers: Vec<GpuBuffer>,
    cascade_addresses: Vec<vk::DeviceAddress>,
}

impl Renderer {
    pub fn new(
        ctx: &mut VulkanDevice,
        color_format: vk::Format,
        extent: vk::Extent2D,
    ) -> Result<Self, DeviceError> {
        let device = ctx.device();
        let allocator = ctx.allocator();
        let sample_count = ctx.msaa_samples();
        let rasterization_samples_dynamic = ctx.extended_dynamic_state3().is_some();

        let (vertex_spirv, fragment_spirv) =
            compile_shaders(SHADER_MODULE_NAME, VERTEX_ENTRY_POINT, FRAGMENT_ENTRY_POINT)?;

        let pipeline_layout = create_pipeline_layout(device, ctx.bindless().layout())?;
        let pipelines = create_pipeline_variants(
            device,
            pipeline_layout,
            &vertex_spirv,
            &fragment_spirv,
            HDR_FORMAT,
            sample_count,
            rasterization_samples_dynamic,
        )?;

        let (shader_change_tx, shader_change_rx) = std::sync::mpsc::channel();
        let mut shader_watcher =
            new_debouncer(SHADER_RELOAD_DEBOUNCE, shader_change_tx).map_err(|e| {
                DeviceError::ShaderCompilation(format!("failed to start shader watcher: {e}"))
            })?;
        shader_watcher
            .watcher()
            .watch(Path::new(SHADER_SEARCH_DIR), RecursiveMode::Recursive)
            .map_err(|e| {
                DeviceError::ShaderCompilation(format!("failed to watch shader directory: {e}"))
            })?;

        let mut depth_images = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut depth_allocations = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut depth_views = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut msaa_color_images = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut msaa_color_allocations = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut msaa_color_views = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut hdr_resolve_images = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut hdr_resolve_allocations = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut hdr_resolve_views = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let shadow_extent = vk::Extent2D {
            width: SHADOW_MAP_RESOLUTION,
            height: SHADOW_MAP_RESOLUTION,
        };
        let mut shadow_moments_images = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT * MAX_CASCADES);
        let mut shadow_moments_allocations =
            Vec::with_capacity(MAX_FRAMES_IN_FLIGHT * MAX_CASCADES);
        let mut shadow_moments_views = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT * MAX_CASCADES);
        let mut shadow_blur_scratch_images = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut shadow_blur_scratch_allocations = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut shadow_blur_scratch_views = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut shadow_depth_scratch_images = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut shadow_depth_scratch_allocations = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut shadow_depth_scratch_views = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            let (depth_image, depth_allocation, depth_view) =
                create_depth_target(device, allocator, extent, sample_count)?;
            depth_images.push(depth_image);
            depth_allocations.push(depth_allocation);
            depth_views.push(depth_view);

            let (msaa_color_image, msaa_color_allocation, msaa_color_view) =
                create_color_target(device, allocator, extent, HDR_FORMAT, sample_count)?;
            msaa_color_images.push(msaa_color_image);
            msaa_color_allocations.push(msaa_color_allocation);
            msaa_color_views.push(msaa_color_view);

            let (hdr_resolve_image, hdr_resolve_allocation, hdr_resolve_view) =
                create_hdr_resolve_target(device, allocator, extent)?;
            hdr_resolve_images.push(hdr_resolve_image);
            hdr_resolve_allocations.push(hdr_resolve_allocation);
            hdr_resolve_views.push(hdr_resolve_view);

            for _ in 0..MAX_CASCADES {
                let (moments_image, moments_allocation, moments_view) =
                    create_shadow_moments_target(device, allocator, shadow_extent)?;
                shadow_moments_images.push(moments_image);
                shadow_moments_allocations.push(moments_allocation);
                shadow_moments_views.push(moments_view);
            }

            let (blur_scratch_image, blur_scratch_allocation, blur_scratch_view) =
                create_shadow_moments_target(device, allocator, shadow_extent)?;
            shadow_blur_scratch_images.push(blur_scratch_image);
            shadow_blur_scratch_allocations.push(blur_scratch_allocation);
            shadow_blur_scratch_views.push(blur_scratch_view);

            let (depth_scratch_image, depth_scratch_allocation, depth_scratch_view) =
                create_depth_target(
                    device,
                    allocator,
                    shadow_extent,
                    vk::SampleCountFlags::TYPE_1,
                )?;
            shadow_depth_scratch_images.push(depth_scratch_image);
            shadow_depth_scratch_allocations.push(depth_scratch_allocation);
            shadow_depth_scratch_views.push(depth_scratch_view);
        }

        // Bindless registration (`&mut ctx`): must happen with no outstanding
        // borrow of `ctx.device()`/`ctx.allocator()` alive (both `device`/
        // `allocator` above are re-borrowed fresh below, for everything after
        // this point) — see `register_external_image_view`'s doc comment.
        let tonemap_sampler_handle = ctx.create_sampler(&tonemap_sampler_info())?;
        let hdr_resolve_bindless_handles: Vec<ImageViewHandle> = hdr_resolve_views
            .iter()
            .map(|&view| ctx.register_external_image_view(view, "renderer.hdr_resolve"))
            .collect();
        let shadow_sampler_handle = ctx.create_sampler(&shadow_sampler_info())?;
        let shadow_moments_bindless_handles: Vec<ImageViewHandle> = shadow_moments_views
            .iter()
            .map(|&view| ctx.register_external_image_view(view, "renderer.shadow_moments"))
            .collect();
        let shadow_blur_scratch_bindless_handles: Vec<ImageViewHandle> = shadow_blur_scratch_views
            .iter()
            .map(|&view| ctx.register_external_image_view(view, "renderer.shadow_blur_scratch"))
            .collect();

        let device = ctx.device();
        let allocator = ctx.allocator();
        let bindless_layout = ctx.bindless().layout();

        let (tonemap_vertex_spirv, tonemap_fragment_spirv) = compile_shaders(
            TONEMAP_MODULE_NAME,
            VERTEX_ENTRY_POINT,
            FRAGMENT_ENTRY_POINT,
        )?;
        let tonemap_pipeline_layout = create_tonemap_pipeline_layout(device, bindless_layout)?;
        let tonemap_pipeline = create_tonemap_pipeline(
            device,
            tonemap_pipeline_layout,
            &tonemap_vertex_spirv,
            &tonemap_fragment_spirv,
            color_format,
        )?;

        // The meshlet pipeline is additive and optional: skip it entirely
        // when the extension is unsupported, leaving both fields `None`
        // (see `Renderer::render`, which no-ops `MeshletDraw` draws in that case).
        let (meshlet_pipeline_layout, meshlet_pipelines) = if ctx.mesh_shader().is_some() {
            let (mesh_spirv, meshlet_fragment_spirv) = compile_shaders_with_capabilities(
                MESHLET_MODULE_NAME,
                MESH_ENTRY_POINT,
                FRAGMENT_ENTRY_POINT,
                &["spirv_1_4", "SPV_EXT_mesh_shader"],
            )?;
            let layout = create_meshlet_pipeline_layout(device, bindless_layout)?;
            let pipelines = create_meshlet_pipeline_variants(
                device,
                layout,
                &mesh_spirv,
                &meshlet_fragment_spirv,
                HDR_FORMAT,
                sample_count,
                rasterization_samples_dynamic,
            )?;
            (Some(layout), Some(pipelines))
        } else {
            (None, None)
        };

        let (shadow_vertex_spirv, shadow_fragment_spirv) =
            compile_shaders(SHADOW_MODULE_NAME, VERTEX_ENTRY_POINT, FRAGMENT_ENTRY_POINT)?;
        let shadow_pipeline_layout = create_shadow_pipeline_layout(device, bindless_layout)?;
        let shadow_pipeline = create_shadow_pipeline(
            device,
            shadow_pipeline_layout,
            &shadow_vertex_spirv,
            &shadow_fragment_spirv,
        )?;

        let (blur_vertex_spirv, blur_fragment_spirv) =
            compile_shaders(BLUR_MODULE_NAME, VERTEX_ENTRY_POINT, FRAGMENT_ENTRY_POINT)?;
        let blur_pipeline_layout = create_blur_pipeline_layout(device, bindless_layout)?;
        let blur_pipeline = create_blur_pipeline(
            device,
            blur_pipeline_layout,
            &blur_vertex_spirv,
            &blur_fragment_spirv,
        )?;

        // Additive/optional exactly like the meshlet color pipeline above —
        // shadow-casting meshlet geometry only needs its own depth pipeline
        // when the extension (and thus the meshlet pipeline) is supported.
        let (shadow_meshlet_pipeline_layout, shadow_meshlet_pipeline) =
            if ctx.mesh_shader().is_some() {
                let (shadow_mesh_spirv, shadow_meshlet_fragment_spirv) =
                    compile_shaders_with_capabilities(
                        SHADOW_MESHLET_MODULE_NAME,
                        MESH_ENTRY_POINT,
                        FRAGMENT_ENTRY_POINT,
                        &["spirv_1_4", "SPV_EXT_mesh_shader"],
                    )?;
                let layout = create_shadow_meshlet_pipeline_layout(device, bindless_layout)?;
                let pipeline = create_shadow_meshlet_pipeline(
                    device,
                    layout,
                    &shadow_mesh_spirv,
                    &shadow_meshlet_fragment_spirv,
                )?;
                (Some(layout), Some(pipeline))
            } else {
                (None, None)
            };

        let mut instance_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut instance_addresses = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut indirect_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut frame_uniform_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut frame_uniform_addresses = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut material_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut material_addresses = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut meshlet_instance_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut meshlet_instance_addresses = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut cascade_buffers = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut cascade_addresses = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        for _ in 0..MAX_FRAMES_IN_FLIGHT {
            // Storage buffer, not a vertex buffer: `vertexMain` indexes this
            // directly via a buffer-device-address pointer (see
            // `geometry.slang`'s `PushConstants::instances`) rather than
            // through a per-instance vertex-attribute binding.
            let instance_buffer = GpuBuffer::create(
                allocator,
                (MAX_INSTANCES * std::mem::size_of::<InstanceData>()) as vk::DeviceSize,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                true,
            )?;
            let instance_address_info =
                vk::BufferDeviceAddressInfo::default().buffer(instance_buffer.buffer);
            instance_addresses
                .push(unsafe { device.get_buffer_device_address(&instance_address_info) });
            instance_buffers.push(instance_buffer);

            indirect_buffers.push(GpuBuffer::create(
                allocator,
                (MAX_MESH_DRAWS * std::mem::size_of::<vk::DrawIndexedIndirectCommand>())
                    as vk::DeviceSize,
                vk::BufferUsageFlags::INDIRECT_BUFFER,
                true,
            )?);
            let frame_uniform_buffer = GpuBuffer::create(
                allocator,
                std::mem::size_of::<FrameUniforms>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                true,
            )?;
            let address_info =
                vk::BufferDeviceAddressInfo::default().buffer(frame_uniform_buffer.buffer);
            frame_uniform_addresses
                .push(unsafe { device.get_buffer_device_address(&address_info) });
            frame_uniform_buffers.push(frame_uniform_buffer);

            let material_buffer = GpuBuffer::create(
                allocator,
                (MAX_MATERIALS * std::mem::size_of::<Material>()) as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                true,
            )?;
            let material_address_info =
                vk::BufferDeviceAddressInfo::default().buffer(material_buffer.buffer);
            material_addresses
                .push(unsafe { device.get_buffer_device_address(&material_address_info) });
            material_buffers.push(material_buffer);

            let meshlet_instance_buffer = GpuBuffer::create(
                allocator,
                (MAX_MESHLET_DRAWS * std::mem::size_of::<MeshletInstance>()) as vk::DeviceSize,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                true,
            )?;
            let meshlet_instance_address_info =
                vk::BufferDeviceAddressInfo::default().buffer(meshlet_instance_buffer.buffer);
            meshlet_instance_addresses
                .push(unsafe { device.get_buffer_device_address(&meshlet_instance_address_info) });
            meshlet_instance_buffers.push(meshlet_instance_buffer);

            let cascade_buffer = GpuBuffer::create(
                allocator,
                std::mem::size_of::<CascadeData>() as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                true,
            )?;
            let cascade_address_info =
                vk::BufferDeviceAddressInfo::default().buffer(cascade_buffer.buffer);
            cascade_addresses
                .push(unsafe { device.get_buffer_device_address(&cascade_address_info) });
            cascade_buffers.push(cascade_buffer);
        }

        Ok(Self {
            pipeline_layout,
            pipelines,
            _shader_watcher: shader_watcher,
            shader_change_rx,
            color_format,
            sample_count,
            extent,
            depth_images,
            depth_allocations,
            depth_views,
            msaa_color_images,
            msaa_color_allocations,
            msaa_color_views,
            hdr_resolve_images,
            hdr_resolve_allocations,
            hdr_resolve_views,
            tonemap_pipeline_layout,
            tonemap_pipeline,
            tonemap_sampler_handle,
            hdr_resolve_bindless_handles,
            capture_requested: false,
            pending_capture: None,
            instance_buffers,
            instance_addresses,
            indirect_buffers,
            frame_uniform_buffers,
            frame_uniform_addresses,
            material_buffers,
            material_addresses,
            meshlet_pipeline_layout,
            meshlet_pipelines,
            meshlet_instance_buffers,
            meshlet_instance_addresses,
            shadow_sampler_handle,
            shadow_pipeline_layout,
            shadow_pipeline,
            shadow_meshlet_pipeline_layout,
            shadow_meshlet_pipeline,
            blur_pipeline_layout,
            blur_pipeline,
            shadow_moments_images,
            shadow_moments_allocations,
            shadow_moments_views,
            shadow_moments_bindless_handles,
            shadow_blur_scratch_images,
            shadow_blur_scratch_allocations,
            shadow_blur_scratch_views,
            shadow_blur_scratch_bindless_handles,
            shadow_depth_scratch_images,
            shadow_depth_scratch_allocations,
            shadow_depth_scratch_views,
            cascade_buffers,
            cascade_addresses,
        })
    }

    pub fn sample_count(&self) -> vk::SampleCountFlags {
        self.sample_count
    }

    /// Recreates the depth/MSAA color targets at `sample_count`, leaving the
    /// HDR resolve target untouched (it's always single-sample, so it
    /// doesn't depend on this). Mirrors `resize`'s recreate-in-place
    /// approach, but only for the two targets that actually vary with
    /// sample count.
    ///
    /// Requires `VK_EXT_extended_dynamic_state3`: without it, sample count is
    /// baked into the geometry/meshlet pipelines at creation time, and
    /// switching it here without rebuilding those pipelines would leave them
    /// mismatched with the new targets.
    pub fn on_sample_count_change(
        &mut self,
        ctx: &mut VulkanDevice,
        sample_count: vk::SampleCountFlags,
    ) -> Result<(), DeviceError> {
        log::info!(
            "Changing msaa from {} to {}",
            self.sample_count().as_raw(),
            sample_count.as_raw()
        );

        if sample_count == self.sample_count {
            return Ok(());
        }
        if ctx.extended_dynamic_state3().is_none() {
            return Err(DeviceError::InvalidArgument);
        }

        // Same race as `resize`: a frame still in flight reading the old
        // depth/MSAA images can't be allowed to overlap their destruction.
        ctx.wait_idle()?;

        let device = ctx.device();
        let allocator = ctx.allocator();

        unsafe {
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                device.destroy_image_view(self.depth_views[i], None);
                allocator.destroy_image(self.depth_images[i], &mut self.depth_allocations[i]);
                device.destroy_image_view(self.msaa_color_views[i], None);
                allocator.destroy_image(
                    self.msaa_color_images[i],
                    &mut self.msaa_color_allocations[i],
                );
            }
        }

        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (depth_image, depth_allocation, depth_view) =
                create_depth_target(device, allocator, self.extent, sample_count)?;
            let (msaa_color_image, msaa_color_allocation, msaa_color_view) =
                create_color_target(device, allocator, self.extent, HDR_FORMAT, sample_count)?;

            self.depth_images[i] = depth_image;
            self.depth_allocations[i] = depth_allocation;
            self.depth_views[i] = depth_view;
            self.msaa_color_images[i] = msaa_color_image;
            self.msaa_color_allocations[i] = msaa_color_allocation;
            self.msaa_color_views[i] = msaa_color_view;
        }

        ctx.set_msaa_samples(sample_count);
        self.sample_count = sample_count;

        Ok(())
    }

    pub fn resize(
        &mut self,
        ctx: &mut VulkanDevice,
        extent: vk::Extent2D,
    ) -> Result<(), DeviceError> {
        if extent == self.extent {
            return Ok(());
        }

        // The depth/MSAA/HDR-resolve images below are destroyed and
        // recreated unconditionally; without this wait, a frame still
        // in flight (reading the *old* images, or sampling through the
        // bindless slot this function is about to repoint) races the
        // destroy/recreate, which reads as exactly the kind of
        // structured-content-plus-noise corruption a resize can otherwise
        // produce.
        ctx.wait_idle()?;

        let device = ctx.device();
        let allocator = ctx.allocator();

        unsafe {
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                device.destroy_image_view(self.depth_views[i], None);
                allocator.destroy_image(self.depth_images[i], &mut self.depth_allocations[i]);
                device.destroy_image_view(self.msaa_color_views[i], None);
                allocator.destroy_image(
                    self.msaa_color_images[i],
                    &mut self.msaa_color_allocations[i],
                );
                device.destroy_image_view(self.hdr_resolve_views[i], None);
                allocator.destroy_image(
                    self.hdr_resolve_images[i],
                    &mut self.hdr_resolve_allocations[i],
                );
            }
        }

        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (depth_image, depth_allocation, depth_view) =
                create_depth_target(device, allocator, extent, self.sample_count)?;
            let (msaa_color_image, msaa_color_allocation, msaa_color_view) =
                create_color_target(device, allocator, extent, HDR_FORMAT, self.sample_count)?;
            let (hdr_resolve_image, hdr_resolve_allocation, hdr_resolve_view) =
                create_hdr_resolve_target(device, allocator, extent)?;
            ctx.bindless().write_sampled_image_2d(
                self.hdr_resolve_bindless_handles[i],
                hdr_resolve_view,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            );

            self.depth_images[i] = depth_image;
            self.depth_allocations[i] = depth_allocation;
            self.depth_views[i] = depth_view;
            self.msaa_color_images[i] = msaa_color_image;
            self.msaa_color_allocations[i] = msaa_color_allocation;
            self.msaa_color_views[i] = msaa_color_view;
            self.hdr_resolve_images[i] = hdr_resolve_image;
            self.hdr_resolve_allocations[i] = hdr_resolve_allocation;
            self.hdr_resolve_views[i] = hdr_resolve_view;
        }
        self.extent = extent;

        Ok(())
    }

    /// Drains the shader-directory watcher and, if any `.slang` file changed,
    /// recompiles and recreates the geometry/tonemap/meshlet pipelines in
    /// place. Call once per frame from the render loop. A compile or pipeline
    /// error is logged and otherwise ignored — the whole point of hot reload
    /// is that a bad edit doesn't crash the running app, it just leaves the
    /// previous pipelines bound until the next successful save.
    pub fn poll_shader_reload(&mut self, ctx: &mut VulkanDevice) -> Result<(), DeviceError> {
        let mut changed = false;
        while let Ok(result) = self.shader_change_rx.try_recv() {
            match result {
                Ok(events) => {
                    changed |= events.iter().any(|event| {
                        event.path.extension().and_then(|ext| ext.to_str()) == Some("slang")
                    });
                }
                Err(error) => {
                    log::error!("shader watcher error: {error}");
                }
            }
        }
        if !changed {
            return Ok(());
        }

        log::info!("shader source changed, recompiling pipelines");
        self.reload_pipelines(ctx)
    }

    /// Recompiles every Slang module and recreates the pipelines that read
    /// from them, reusing the existing pipeline layouts (the push-constant/
    /// descriptor-set ABI doesn't change on a shader edit) and the
    /// `color_format`/`sample_count` this `Renderer` already tracks. Mirrors
    /// `on_sample_count_change`'s wait-then-destroy-then-recreate shape.
    fn reload_pipelines(&mut self, ctx: &mut VulkanDevice) -> Result<(), DeviceError> {
        let rasterization_samples_dynamic = ctx.extended_dynamic_state3().is_some();

        let (vertex_spirv, fragment_spirv) =
            match compile_shaders(SHADER_MODULE_NAME, VERTEX_ENTRY_POINT, FRAGMENT_ENTRY_POINT) {
                Ok(spirv) => spirv,
                Err(e) => {
                    log::error!("shader hot-reload: {SHADER_MODULE_NAME} compile failed: {e}");
                    return Ok(());
                }
            };
        let (tonemap_vertex_spirv, tonemap_fragment_spirv) = match compile_shaders(
            TONEMAP_MODULE_NAME,
            VERTEX_ENTRY_POINT,
            FRAGMENT_ENTRY_POINT,
        ) {
            Ok(spirv) => spirv,
            Err(e) => {
                log::error!("shader hot-reload: {TONEMAP_MODULE_NAME} compile failed: {e}");
                return Ok(());
            }
        };
        let meshlet_spirv = if ctx.mesh_shader().is_some() {
            match compile_shaders_with_capabilities(
                MESHLET_MODULE_NAME,
                MESH_ENTRY_POINT,
                FRAGMENT_ENTRY_POINT,
                &["spirv_1_4", "SPV_EXT_mesh_shader"],
            ) {
                Ok(spirv) => Some(spirv),
                Err(e) => {
                    log::error!("shader hot-reload: {MESHLET_MODULE_NAME} compile failed: {e}");
                    None
                }
            }
        } else {
            None
        };
        let (shadow_vertex_spirv, shadow_fragment_spirv) =
            match compile_shaders(SHADOW_MODULE_NAME, VERTEX_ENTRY_POINT, FRAGMENT_ENTRY_POINT) {
                Ok(spirv) => spirv,
                Err(e) => {
                    log::error!("shader hot-reload: {SHADOW_MODULE_NAME} compile failed: {e}");
                    return Ok(());
                }
            };
        let (blur_vertex_spirv, blur_fragment_spirv) =
            match compile_shaders(BLUR_MODULE_NAME, VERTEX_ENTRY_POINT, FRAGMENT_ENTRY_POINT) {
                Ok(spirv) => spirv,
                Err(e) => {
                    log::error!("shader hot-reload: {BLUR_MODULE_NAME} compile failed: {e}");
                    return Ok(());
                }
            };
        let shadow_meshlet_spirv = if ctx.mesh_shader().is_some() {
            match compile_shaders_with_capabilities(
                SHADOW_MESHLET_MODULE_NAME,
                MESH_ENTRY_POINT,
                FRAGMENT_ENTRY_POINT,
                &["spirv_1_4", "SPV_EXT_mesh_shader"],
            ) {
                Ok(spirv) => Some(spirv),
                Err(e) => {
                    log::error!(
                        "shader hot-reload: {SHADOW_MESHLET_MODULE_NAME} compile failed: {e}"
                    );
                    None
                }
            }
        } else {
            None
        };

        // Same race as `resize`/`on_sample_count_change`: a frame still in
        // flight referencing the old pipelines can't be allowed to overlap
        // their destruction.
        ctx.wait_idle()?;
        let device = ctx.device();

        unsafe {
            for pipeline in self.pipelines {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline(self.tonemap_pipeline, None);
            device.destroy_pipeline(self.shadow_pipeline, None);
            device.destroy_pipeline(self.blur_pipeline, None);
        }
        self.pipelines = create_pipeline_variants(
            device,
            self.pipeline_layout,
            &vertex_spirv,
            &fragment_spirv,
            HDR_FORMAT,
            self.sample_count,
            rasterization_samples_dynamic,
        )?;
        self.tonemap_pipeline = create_tonemap_pipeline(
            device,
            self.tonemap_pipeline_layout,
            &tonemap_vertex_spirv,
            &tonemap_fragment_spirv,
            self.color_format,
        )?;
        self.shadow_pipeline = create_shadow_pipeline(
            device,
            self.shadow_pipeline_layout,
            &shadow_vertex_spirv,
            &shadow_fragment_spirv,
        )?;
        self.blur_pipeline = create_blur_pipeline(
            device,
            self.blur_pipeline_layout,
            &blur_vertex_spirv,
            &blur_fragment_spirv,
        )?;

        if let (Some(meshlet_spirv), Some(layout)) = (meshlet_spirv, self.meshlet_pipeline_layout) {
            let (mesh_spirv, meshlet_fragment_spirv) = meshlet_spirv;
            if let Some(old_pipelines) = self.meshlet_pipelines {
                unsafe {
                    for pipeline in old_pipelines {
                        device.destroy_pipeline(pipeline, None);
                    }
                }
            }
            self.meshlet_pipelines = Some(create_meshlet_pipeline_variants(
                device,
                layout,
                &mesh_spirv,
                &meshlet_fragment_spirv,
                HDR_FORMAT,
                self.sample_count,
                rasterization_samples_dynamic,
            )?);
        }

        if let (Some(shadow_meshlet_spirv), Some(layout)) =
            (shadow_meshlet_spirv, self.shadow_meshlet_pipeline_layout)
        {
            let (shadow_mesh_spirv, shadow_meshlet_fragment_spirv) = shadow_meshlet_spirv;
            if let Some(old_pipeline) = self.shadow_meshlet_pipeline {
                unsafe { device.destroy_pipeline(old_pipeline, None) };
            }
            self.shadow_meshlet_pipeline = Some(create_shadow_meshlet_pipeline(
                device,
                layout,
                &shadow_mesh_spirv,
                &shadow_meshlet_fragment_spirv,
            )?);
        }

        Ok(())
    }

    /// Requests that the next rendered frame be copied off the GPU and made
    /// available via `poll_capture`. Ignored while a capture is already in
    /// flight, so a burst of requests can't leak readback buffers or clobber
    /// one another.
    pub fn request_capture(&mut self) {
        if self.pending_capture.is_none() {
            self.capture_requested = true;
        }
    }

    /// Returns a screenshot queued by `request_capture`, once it's provably
    /// safe to read: `render` copies the swapchain image into a readback
    /// buffer on `frame_index`'s command buffer, and that copy is only
    /// guaranteed complete once `frame_index`'s `in_flight_fence` is waited on
    /// again — which `Swapchain::acquire_next_image` already does every time
    /// it cycles back to this slot, before returning the frame this method is
    /// called with. This never issues its own GPU wait, so it can't stall or
    /// deadlock the render loop.
    pub fn poll_capture(
        &mut self,
        allocator: &vk_mem::Allocator,
        frame_index: usize,
    ) -> Option<CapturedFrame> {
        let pending = self.pending_capture.as_ref()?;
        if pending.frame_index != frame_index {
            return None;
        }
        let mut pending = self.pending_capture.take().expect("checked Some above");

        let byte_count =
            (pending.extent.width * pending.extent.height * CAPTURE_BYTES_PER_PIXEL) as usize;
        let pixels =
            unsafe { std::slice::from_raw_parts(pending.buffer.mapped_ptr, byte_count).to_vec() };
        pending.buffer.destroy(allocator);

        Some(CapturedFrame {
            width: pending.extent.width,
            height: pending.extent.height,
            format: pending.format,
            pixels,
        })
    }

    pub fn render(
        &mut self,
        ctx: &VulkanDevice,
        scene: &Scene,
        camera: &Camera,
        frame: &AcquiredFrame,
        extent: vk::Extent2D,
        time_seconds: f32,
        delta_seconds: f32,
    ) -> Result<(), DeviceError> {
        let device = ctx.device();
        let command_buffer = ctx.command_buffer(frame.frame_index);

        // Fetched up front (rather than after gathering, as before) so the
        // gather loops below can resolve each instance's `PipelineVariant`
        // from its material's `alpha_mode`.
        let materials = ctx.gpu_context().materials();

        let resolve_variant = |material_index: u32| {
            materials
                .get(material_index as usize)
                .map(|material| PipelineVariant::from_alpha_mode(material.alpha_mode))
                .unwrap_or(PipelineVariant::Opaque)
        };
        let resolve_casts_shadow = |material_index: u32| {
            materials
                .get(material_index as usize)
                .map(|material| material.shadow_flags & SHADOW_FLAG_CASTS != 0)
                .unwrap_or(true)
        };

        // Group entities by the StaticMesh they reference (keyed on its buffer
        // offsets, since StaticMesh itself isn't Hash/Eq), by `PipelineVariant`,
        // and by whether the material casts a shadow, so every distinct
        // (mesh, variant, casts_shadow) triple drawn this frame gets one
        // contiguous instance range and one DrawIndexedIndirectCommand —
        // instances of the same mesh that differ in alpha mode or shadow-cast
        // flag end up in separate draws.
        let mut groups: HashMap<
            (u32, u32, PipelineVariant, bool),
            (StaticMesh, Vec<InstanceData>),
        > = HashMap::new();
        let mut total_instances = 0usize;
        'gather: for (transform, mesh, material_override) in scene
            .world
            .query::<(&Transform, &Mesh, Option<&MaterialOverride>)>()
            .iter()
        {
            if total_instances >= MAX_INSTANCES {
                break 'gather;
            }
            let material_index = material_override
                .map(|override_| override_.0)
                .unwrap_or(mesh.0.material_index);
            let variant = resolve_variant(material_index);
            let casts_shadow = resolve_casts_shadow(material_index);
            groups
                .entry((
                    mesh.0.base_vertex,
                    mesh.0.first_index,
                    variant,
                    casts_shadow,
                ))
                .or_insert_with(|| (mesh.0, Vec::new()))
                .1
                .push(InstanceData::from_model(transform.0, material_index));
            total_instances += 1;
        }

        // Split `groups` by variant (preserving the fixed `PIPELINE_VARIANTS`
        // order: Opaque, Mask, Blend), so opaque/mask draws — both
        // depth-writing and order-independent — happen before the unsorted
        // Blend draws. Each bucket still carries its `casts_shadow` flag,
        // sorted shadow-casting-first below so the shadow pass can draw a
        // single contiguous sub-range per variant.
        let mut groups_by_variant: [Vec<(bool, StaticMesh, Vec<InstanceData>)>; 3] =
            [Vec::new(), Vec::new(), Vec::new()];
        for ((_, _, variant, casts_shadow), (static_mesh, group_instances)) in groups {
            groups_by_variant[variant.index()].push((casts_shadow, static_mesh, group_instances));
        }

        let mut instances: Vec<InstanceData> = Vec::with_capacity(total_instances);
        let mut indirect_commands: Vec<vk::DrawIndexedIndirectCommand> = Vec::new();
        // (first_command_index, command_count) per `PipelineVariant::index`,
        // into `indirect_commands` — the ranges `Renderer::render`'s draw loop
        // issues one `cmd_draw_indexed_indirect` per.
        let mut variant_draw_ranges: [(u32, u32); 3] = [(0, 0); 3];
        // Contiguous shadow-casting sub-ranges into the same
        // `indirect_commands`/`instances` buffers — the shadow depth pass
        // draws these (once per cascade) instead of uploading a separate set
        // of instance/indirect buffers.
        let mut shadow_draw_ranges: Vec<(u32, u32)> = Vec::new();
        for variant in PIPELINE_VARIANTS {
            let range_start = indirect_commands.len();
            let mut entries = groups_by_variant[variant.index()]
                .drain(..)
                .collect::<Vec<_>>();
            // Shadow-casting entries first, so they land in one contiguous
            // run at the start of this variant's range.
            entries.sort_by_key(|(casts_shadow, _, _)| !casts_shadow);
            let casting_count = entries
                .iter()
                .take_while(|(casts_shadow, _, _)| *casts_shadow)
                .count();
            for (_, static_mesh, group_instances) in entries {
                if indirect_commands.len() >= MAX_MESH_DRAWS {
                    break;
                }
                let first_instance = instances.len() as u32;
                let instance_count = group_instances.len() as u32;
                instances.extend(group_instances);
                indirect_commands.push(vk::DrawIndexedIndirectCommand {
                    index_count: static_mesh.index_count,
                    instance_count,
                    first_index: static_mesh.first_index,
                    vertex_offset: static_mesh.base_vertex as i32,
                    first_instance,
                });
            }
            let range_end = indirect_commands.len();
            variant_draw_ranges[variant.index()] =
                (range_start as u32, (range_end - range_start) as u32);
            let actual_casting_count = casting_count.min(range_end - range_start);
            if actual_casting_count > 0 {
                shadow_draw_ranges.push((range_start as u32, actual_casting_count as u32));
            }
        }

        // Gathered independently of the classic `Mesh` query above: each
        // `MeshletMesh` becomes its own non-indirect `cmd_draw_mesh_tasks`
        // call (see the batching note on `MAX_MESHLET_DRAWS`). Bucketed by
        // `PipelineVariant` first (mirroring the classic path), then
        // flattened back into one `(MeshletInstance, MeshletStaticMesh)`
        // pair per draw, in `PIPELINE_VARIANTS` order — `meshlet_instances[i]`
        // and `meshlet_draws[i]` must stay index-aligned, since the draw loop
        // below addresses each draw's instance by flat index into the GPU
        // buffer written from `meshlet_instances`.
        let mut meshlet_gather_by_variant: [Vec<(bool, MeshletInstance, MeshletStaticMesh)>; 3] =
            [Vec::new(), Vec::new(), Vec::new()];
        let mut meshlet_gather_count = 0usize;
        if self.meshlet_pipelines.is_some() {
            'meshlet_gather: for (transform, mesh, material_override) in scene
                .world
                .query::<(&Transform, &MeshletDraw, Option<&MaterialOverride>)>()
                .iter()
            {
                if meshlet_gather_count >= MAX_MESHLET_DRAWS {
                    break 'meshlet_gather;
                }
                let material_index = material_override
                    .map(|override_| override_.0)
                    .unwrap_or(mesh.0.material_index);
                let variant = resolve_variant(material_index);
                let casts_shadow = resolve_casts_shadow(material_index);
                let instance =
                    MeshletInstance::from_model(transform.0, material_index, mesh.0.meshlet_offset);
                meshlet_gather_by_variant[variant.index()].push((casts_shadow, instance, mesh.0));
                meshlet_gather_count += 1;
            }
        }
        let mut meshlet_instances: Vec<MeshletInstance> = Vec::with_capacity(meshlet_gather_count);
        let mut meshlet_draws: Vec<MeshletStaticMesh> = Vec::with_capacity(meshlet_gather_count);
        // (first_draw_index, draw_count) per `PipelineVariant::index`, into
        // `meshlet_draws`/`meshlet_instances` — mirrors `variant_draw_ranges`.
        let mut meshlet_variant_ranges: [(u32, u32); 3] = [(0, 0); 3];
        // Mirrors `shadow_draw_ranges` for the meshlet path.
        let mut meshlet_shadow_draw_ranges: Vec<(u32, u32)> = Vec::new();
        for variant in PIPELINE_VARIANTS {
            let range_start = meshlet_draws.len();
            let mut entries = meshlet_gather_by_variant[variant.index()]
                .drain(..)
                .collect::<Vec<_>>();
            entries.sort_by_key(|(casts_shadow, _, _)| !casts_shadow);
            let casting_count = entries
                .iter()
                .take_while(|(casts_shadow, _, _)| *casts_shadow)
                .count();
            for (_, instance, static_mesh) in entries {
                meshlet_instances.push(instance);
                meshlet_draws.push(static_mesh);
            }
            let range_end = meshlet_draws.len();
            meshlet_variant_ranges[variant.index()] =
                (range_start as u32, (range_end - range_start) as u32);
            if casting_count > 0 {
                meshlet_shadow_draw_ranges.push((range_start as u32, casting_count as u32));
            }
        }

        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let view_proj = camera.view_proj(aspect);
        let light_direction = sun_direction(time_seconds);
        let frame_uniforms = FrameUniforms {
            view_proj: view_proj.to_cols_array(),
            camera_position: camera.position.to_array(),
            time_seconds,
            delta_seconds,
            light_direction: light_direction.to_array(),
        };
        let material_count = materials.len().min(MAX_MATERIALS);

        let shadow_moments_base = frame.frame_index * MAX_CASCADES;
        let cascade_data = compute_cascades(
            camera,
            aspect,
            light_direction,
            |cascade| self.shadow_moments_bindless_handles[shadow_moments_base + cascade].index(),
            self.shadow_sampler_handle.index(),
        );

        unsafe {
            self.instance_buffers[frame.frame_index].write(bytemuck::cast_slice(&instances));
            self.indirect_buffers[frame.frame_index].write(std::slice::from_raw_parts(
                indirect_commands.as_ptr() as *const u8,
                indirect_commands.len() * std::mem::size_of::<vk::DrawIndexedIndirectCommand>(),
            ));
            self.frame_uniform_buffers[frame.frame_index]
                .write(bytemuck::bytes_of(&frame_uniforms));
            self.material_buffers[frame.frame_index]
                .write(bytemuck::cast_slice(&materials[..material_count]));
            if !meshlet_instances.is_empty() {
                self.meshlet_instance_buffers[frame.frame_index]
                    .write(bytemuck::cast_slice(&meshlet_instances));
            }
            self.cascade_buffers[frame.frame_index].write(bytemuck::bytes_of(&cascade_data));
        }

        unsafe {
            device
                .reset_command_buffer(command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(DeviceError::CommandSubmission)?;

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            device
                .begin_command_buffer(command_buffer, &begin_info)
                .map_err(DeviceError::CommandSubmission)?;

            // The swapchain image isn't written until the tonemap pass, further
            // below, but it's transitioned out of UNDEFINED here alongside the
            // other attachments for the same reason as the MSAA/depth targets:
            // its prior contents never need to survive.
            let color_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::empty())
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(frame.image)
                .subresource_range(color_subresource_range());
            // The MSAA color target is cleared every frame (see `color_attachment`
            // below), so its prior contents never need to survive the transition.
            let msaa_color_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::empty())
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(self.msaa_color_images[frame.frame_index])
                .subresource_range(color_subresource_range());
            // The HDR resolve target is fully overwritten by the MSAA resolve
            // below, so its prior contents never need to survive either.
            let hdr_resolve_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::empty())
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(self.hdr_resolve_images[frame.frame_index])
                .subresource_range(color_subresource_range());
            // Depth is cleared every frame (see `depth_attachment` below), so its
            // prior contents never need to survive the UNDEFINED -> ATTACHMENT
            // transition, even after `resize` recreates the image.
            let depth_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::empty())
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .image(self.depth_images[frame.frame_index])
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(&[
                    color_barrier,
                    msaa_color_barrier,
                    hdr_resolve_barrier,
                    depth_barrier,
                ]),
            );

            // Shadow cascades: for each of `MAX_CASCADES`, a depth-only pass
            // (classic casters, then meshlet casters in their own render-pass
            // instance — same Intel Arc constraint as the classic/meshlet
            // color split below) writing VSM moments, followed by a
            // horizontal-then-vertical Gaussian blur. All four cascades'
            // moments targets end this section `SHADER_READ_ONLY_OPTIMAL`,
            // ready for the classic/meshlet color passes further down to
            // sample (see `geometry.slang`/`meshlet.slang`'s `sampleShadow`).
            let shadow_viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: SHADOW_MAP_RESOLUTION as f32,
                height: SHADOW_MAP_RESOLUTION as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let shadow_scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: SHADOW_MAP_RESOLUTION,
                    height: SHADOW_MAP_RESOLUTION,
                },
            };
            let shadow_depth_subresource_range = vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::DEPTH,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            };
            let depth_scratch_image = self.shadow_depth_scratch_images[frame.frame_index];
            let depth_scratch_view = self.shadow_depth_scratch_views[frame.frame_index];
            let blur_scratch_image = self.shadow_blur_scratch_images[frame.frame_index];
            let blur_scratch_view = self.shadow_blur_scratch_views[frame.frame_index];
            let blur_scratch_bindless_index =
                self.shadow_blur_scratch_bindless_handles[frame.frame_index].index();
            let shadow_sampler_index = self.shadow_sampler_handle.index();
            let indirect_command_size = std::mem::size_of::<vk::DrawIndexedIndirectCommand>();
            let shadow_gpu_context = ctx.gpu_context();
            let shadow_static_vertex_buffer = ctx
                .buffer_pool()
                .get(shadow_gpu_context.vertex_buffer())
                .expect("GpuContext vertex buffer handle is invalid")
                .native
                .0;
            let shadow_static_index_buffer = ctx
                .buffer_pool()
                .get(shadow_gpu_context.index_buffer())
                .expect("GpuContext index buffer handle is invalid")
                .native
                .0;

            for cascade in 0..MAX_CASCADES {
                let moments_image = self.shadow_moments_images[shadow_moments_base + cascade];
                let moments_view = self.shadow_moments_views[shadow_moments_base + cascade];
                let moments_bindless_index =
                    self.shadow_moments_bindless_handles[shadow_moments_base + cascade].index();

                // This cascade's moments target always starts undefined
                // (one per cascade, written fresh every frame); the shared
                // depth scratch starts undefined only on the first cascade,
                // otherwise it's a same-layout reuse barrier (mirrors the
                // classic/meshlet color pass's same-layout barrier below).
                let moments_to_attachment = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                    .src_access_mask(vk::AccessFlags2::empty())
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(moments_image)
                    .subresource_range(color_subresource_range());
                let depth_scratch_barrier = if cascade == 0 {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::empty())
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        )
                        .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .image(depth_scratch_image)
                        .subresource_range(shadow_depth_subresource_range)
                } else {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(
                            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        )
                        .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .dst_stage_mask(
                            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                        )
                        .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                        .image(depth_scratch_image)
                        .subresource_range(shadow_depth_subresource_range)
                };
                device.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(&[moments_to_attachment, depth_scratch_barrier]),
                );

                // Cleared to (1.0, 1.0): the max possible depth, so texels
                // never touched by a caster read back as "certainly not
                // occluded" (`vsmShadowFactor`'s `currentDepth <= mean`
                // early-out) rather than an arbitrary uninitialized value.
                let moments_attachment = vk::RenderingAttachmentInfo::default()
                    .image_view(moments_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .clear_value(vk::ClearValue {
                        color: vk::ClearColorValue {
                            float32: [1.0, 1.0, 0.0, 0.0],
                        },
                    });
                let shadow_depth_attachment = vk::RenderingAttachmentInfo::default()
                    .image_view(depth_scratch_view)
                    .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::CLEAR)
                    .store_op(vk::AttachmentStoreOp::DONT_CARE)
                    .clear_value(vk::ClearValue {
                        depth_stencil: vk::ClearDepthStencilValue {
                            depth: 1.0,
                            stencil: 0,
                        },
                    });
                let shadow_rendering_info = vk::RenderingInfo::default()
                    .render_area(shadow_scissor)
                    .layer_count(1)
                    .color_attachments(std::slice::from_ref(&moments_attachment))
                    .depth_attachment(&shadow_depth_attachment);
                device.cmd_begin_rendering(command_buffer, &shadow_rendering_info);
                device.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.shadow_pipeline,
                );
                ctx.bindless().bind(
                    device,
                    command_buffer,
                    self.shadow_pipeline_layout,
                    vk::PipelineBindPoint::GRAPHICS,
                    0,
                );
                device.cmd_set_cull_mode(command_buffer, vk::CullModeFlags::FRONT);
                device.cmd_set_front_face(command_buffer, vk::FrontFace::COUNTER_CLOCKWISE);
                device.cmd_set_primitive_topology(
                    command_buffer,
                    vk::PrimitiveTopology::TRIANGLE_LIST,
                );
                device.cmd_set_depth_test_enable(command_buffer, true);
                device.cmd_set_depth_write_enable(command_buffer, true);
                device.cmd_set_depth_compare_op(command_buffer, vk::CompareOp::LESS);
                device.cmd_set_depth_bounds_test_enable(command_buffer, false);
                device.cmd_set_stencil_test_enable(command_buffer, false);
                device.cmd_set_depth_bias_enable(command_buffer, false);
                device.cmd_set_primitive_restart_enable(command_buffer, false);
                device.cmd_set_rasterizer_discard_enable(command_buffer, false);
                device.cmd_set_viewport(command_buffer, 0, std::slice::from_ref(&shadow_viewport));
                device.cmd_set_scissor(command_buffer, 0, std::slice::from_ref(&shadow_scissor));

                let shadow_push_constants = ShadowPushConstants {
                    light_view_proj: cascade_data.light_view_proj[cascade],
                    materials: self.material_addresses[frame.frame_index],
                    instances: self.instance_addresses[frame.frame_index],
                };
                device.cmd_push_constants(
                    command_buffer,
                    self.shadow_pipeline_layout,
                    vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&shadow_push_constants),
                );
                device.cmd_bind_vertex_buffers(
                    command_buffer,
                    0,
                    &[shadow_static_vertex_buffer],
                    &[0],
                );
                device.cmd_bind_index_buffer(
                    command_buffer,
                    shadow_static_index_buffer,
                    0,
                    vk::IndexType::UINT16,
                );
                for &(first_command, command_count) in &shadow_draw_ranges {
                    device.cmd_draw_indexed_indirect(
                        command_buffer,
                        self.indirect_buffers[frame.frame_index].buffer,
                        first_command as u64 * indirect_command_size as u64,
                        command_count,
                        indirect_command_size as u32,
                    );
                }
                device.cmd_end_rendering(command_buffer);

                if let (Some(shadow_meshlet_pipeline), Some(shadow_meshlet_pipeline_layout)) = (
                    self.shadow_meshlet_pipeline,
                    self.shadow_meshlet_pipeline_layout,
                ) {
                    if !meshlet_shadow_draw_ranges.is_empty() {
                        // Same-layout reuse barrier for the depth scratch,
                        // and for the moments target (STORE'd above, LOAD'd
                        // here) — mirrors the classic/meshlet color pass's
                        // barrier further down, same Intel Arc reasoning.
                        let moments_reuse = vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .dst_access_mask(
                                vk::AccessFlags2::COLOR_ATTACHMENT_READ
                                    | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
                            )
                            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .image(moments_image)
                            .subresource_range(color_subresource_range());
                        let depth_scratch_reuse = vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                            .dst_stage_mask(
                                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                            )
                            .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                            .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                            .image(depth_scratch_image)
                            .subresource_range(shadow_depth_subresource_range);
                        device.cmd_pipeline_barrier2(
                            command_buffer,
                            &vk::DependencyInfo::default()
                                .image_memory_barriers(&[moments_reuse, depth_scratch_reuse]),
                        );

                        let meshlet_moments_attachment = vk::RenderingAttachmentInfo::default()
                            .image_view(moments_view)
                            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .load_op(vk::AttachmentLoadOp::LOAD)
                            .store_op(vk::AttachmentStoreOp::STORE);
                        let meshlet_shadow_depth_attachment =
                            vk::RenderingAttachmentInfo::default()
                                .image_view(depth_scratch_view)
                                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                                .load_op(vk::AttachmentLoadOp::LOAD)
                                .store_op(vk::AttachmentStoreOp::DONT_CARE);
                        let meshlet_shadow_rendering_info = vk::RenderingInfo::default()
                            .render_area(shadow_scissor)
                            .layer_count(1)
                            .color_attachments(std::slice::from_ref(&meshlet_moments_attachment))
                            .depth_attachment(&meshlet_shadow_depth_attachment);
                        device.cmd_begin_rendering(command_buffer, &meshlet_shadow_rendering_info);

                        let mesh_shader = ctx.mesh_shader().expect(
                            "shadow_meshlet_pipeline is only Some when mesh_shader is supported",
                        );
                        let buffer_pool = ctx.buffer_pool();
                        let vertex_address = buffer_device_address(
                            device,
                            buffer_pool,
                            shadow_gpu_context.vertex_buffer(),
                        );
                        let meshlet_address = buffer_device_address(
                            device,
                            buffer_pool,
                            shadow_gpu_context.meshlet_buffer(),
                        );
                        let meshlet_vertex_address = buffer_device_address(
                            device,
                            buffer_pool,
                            shadow_gpu_context.meshlet_vertex_buffer(),
                        );
                        let meshlet_triangle_address = buffer_device_address(
                            device,
                            buffer_pool,
                            shadow_gpu_context.meshlet_triangle_buffer(),
                        );
                        let instance_stride =
                            std::mem::size_of::<MeshletInstance>() as vk::DeviceAddress;
                        let instance_base_address =
                            self.meshlet_instance_addresses[frame.frame_index];

                        device.cmd_bind_pipeline(
                            command_buffer,
                            vk::PipelineBindPoint::GRAPHICS,
                            shadow_meshlet_pipeline,
                        );
                        ctx.bindless().bind(
                            device,
                            command_buffer,
                            shadow_meshlet_pipeline_layout,
                            vk::PipelineBindPoint::GRAPHICS,
                            0,
                        );
                        device.cmd_set_cull_mode(command_buffer, vk::CullModeFlags::BACK);
                        device.cmd_set_front_face(command_buffer, vk::FrontFace::COUNTER_CLOCKWISE);
                        device.cmd_set_depth_test_enable(command_buffer, true);
                        device.cmd_set_depth_write_enable(command_buffer, true);
                        device.cmd_set_depth_compare_op(command_buffer, vk::CompareOp::LESS);
                        device.cmd_set_depth_bounds_test_enable(command_buffer, false);
                        device.cmd_set_stencil_test_enable(command_buffer, false);
                        device.cmd_set_depth_bias_enable(command_buffer, false);
                        device.cmd_set_rasterizer_discard_enable(command_buffer, false);
                        device.cmd_set_viewport(
                            command_buffer,
                            0,
                            std::slice::from_ref(&shadow_viewport),
                        );
                        device.cmd_set_scissor(
                            command_buffer,
                            0,
                            std::slice::from_ref(&shadow_scissor),
                        );

                        for &(first_draw, draw_count) in &meshlet_shadow_draw_ranges {
                            for i in first_draw..first_draw + draw_count {
                                let mesh = &meshlet_draws[i as usize];
                                let push_constants = ShadowMeshletPushConstants {
                                    light_view_proj: cascade_data.light_view_proj[cascade],
                                    materials: self.material_addresses[frame.frame_index],
                                    vertices: vertex_address,
                                    meshlets: meshlet_address,
                                    meshlet_vertices: meshlet_vertex_address,
                                    meshlet_triangles: meshlet_triangle_address,
                                    instance: instance_base_address
                                        + i as vk::DeviceAddress * instance_stride,
                                };
                                device.cmd_push_constants(
                                    command_buffer,
                                    shadow_meshlet_pipeline_layout,
                                    vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT,
                                    0,
                                    bytemuck::bytes_of(&push_constants),
                                );
                                mesh_shader.cmd_draw_mesh_tasks(
                                    command_buffer,
                                    mesh.meshlet_count,
                                    1,
                                    1,
                                );
                            }
                        }
                        device.cmd_end_rendering(command_buffer);
                    }
                }

                // Blur horizontal: moments (this cascade) -> blur scratch.
                let moments_to_read = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(moments_image)
                    .subresource_range(color_subresource_range());
                let blur_scratch_to_attachment = if cascade == 0 {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                        .src_access_mask(vk::AccessFlags2::empty())
                        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .image(blur_scratch_image)
                        .subresource_range(color_subresource_range())
                } else {
                    vk::ImageMemoryBarrier2::default()
                        .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                        .src_access_mask(vk::AccessFlags2::SHADER_READ)
                        .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                        .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                        .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                        .image(blur_scratch_image)
                        .subresource_range(color_subresource_range())
                };
                device.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(&[moments_to_read, blur_scratch_to_attachment]),
                );

                let blur_h_attachment = vk::RenderingAttachmentInfo::default()
                    .image_view(blur_scratch_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let blur_h_rendering_info = vk::RenderingInfo::default()
                    .render_area(shadow_scissor)
                    .layer_count(1)
                    .color_attachments(std::slice::from_ref(&blur_h_attachment));
                device.cmd_begin_rendering(command_buffer, &blur_h_rendering_info);
                device.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.blur_pipeline,
                );
                ctx.bindless().bind(
                    device,
                    command_buffer,
                    self.blur_pipeline_layout,
                    vk::PipelineBindPoint::GRAPHICS,
                    0,
                );
                device.cmd_set_viewport(command_buffer, 0, std::slice::from_ref(&shadow_viewport));
                device.cmd_set_scissor(command_buffer, 0, std::slice::from_ref(&shadow_scissor));
                let blur_h_push_constants = BlurPushConstants {
                    source_index: moments_bindless_index,
                    sampler_index: shadow_sampler_index,
                    texel_step: [1.0 / SHADOW_MAP_RESOLUTION as f32, 0.0],
                };
                device.cmd_push_constants(
                    command_buffer,
                    self.blur_pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&blur_h_push_constants),
                );
                device.cmd_draw(command_buffer, FULLSCREEN_TRIANGLE_VERTEX_COUNT, 1, 0, 0);
                device.cmd_end_rendering(command_buffer);

                // Blur vertical: blur scratch -> moments (this cascade),
                // fully overwritten (`DONT_CARE` load) with the final
                // blurred result the color passes will sample.
                let blur_scratch_to_read = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(blur_scratch_image)
                    .subresource_range(color_subresource_range());
                let moments_to_attachment_again = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_READ)
                    .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .old_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .image(moments_image)
                    .subresource_range(color_subresource_range());
                device.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default().image_memory_barriers(&[
                        blur_scratch_to_read,
                        moments_to_attachment_again,
                    ]),
                );

                let blur_v_attachment = vk::RenderingAttachmentInfo::default()
                    .image_view(moments_view)
                    .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .load_op(vk::AttachmentLoadOp::DONT_CARE)
                    .store_op(vk::AttachmentStoreOp::STORE);
                let blur_v_rendering_info = vk::RenderingInfo::default()
                    .render_area(shadow_scissor)
                    .layer_count(1)
                    .color_attachments(std::slice::from_ref(&blur_v_attachment));
                device.cmd_begin_rendering(command_buffer, &blur_v_rendering_info);
                device.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.blur_pipeline,
                );
                ctx.bindless().bind(
                    device,
                    command_buffer,
                    self.blur_pipeline_layout,
                    vk::PipelineBindPoint::GRAPHICS,
                    0,
                );
                device.cmd_set_viewport(command_buffer, 0, std::slice::from_ref(&shadow_viewport));
                device.cmd_set_scissor(command_buffer, 0, std::slice::from_ref(&shadow_scissor));
                let blur_v_push_constants = BlurPushConstants {
                    source_index: blur_scratch_bindless_index,
                    sampler_index: shadow_sampler_index,
                    texel_step: [0.0, 1.0 / SHADOW_MAP_RESOLUTION as f32],
                };
                device.cmd_push_constants(
                    command_buffer,
                    self.blur_pipeline_layout,
                    vk::ShaderStageFlags::FRAGMENT,
                    0,
                    bytemuck::bytes_of(&blur_v_push_constants),
                );
                device.cmd_draw(command_buffer, FULLSCREEN_TRIANGLE_VERTEX_COUNT, 1, 0, 0);
                device.cmd_end_rendering(command_buffer);

                // Ready for the classic/meshlet color passes to sample.
                let moments_to_shader_read = vk::ImageMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                    .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                    .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                    .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                    .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                    .image(moments_image)
                    .subresource_range(color_subresource_range());
                device.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default()
                        .image_memory_barriers(std::slice::from_ref(&moments_to_shader_read)),
                );
            }

            // Split into two dynamic-rendering instances (classic, then
            // meshlet) rather than one shared pass: on this project's Intel
            // Arc test hardware, binding a mesh-shader pipeline in the same
            // render pass instance as the preceding classic (vertex-input)
            // pipeline corrupted the entire frame (silently — no validation
            // error), while the same two draws in separate `cmd_begin_rendering`/
            // `cmd_end_rendering` scopes render correctly. The classic pass
            // now `STORE`s (instead of discarding) its MSAA color/depth so
            // the meshlet pass can `LOAD` them and finish the MSAA resolve
            // into `hdr_resolve_view` itself, whether or not it draws anything.
            let color_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(self.msaa_color_views[frame.frame_index])
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue {
                        float32: CLEAR_COLOR,
                    },
                });
            let depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(self.depth_views[frame.frame_index])
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    depth_stencil: vk::ClearDepthStencilValue {
                        depth: CLEAR_DEPTH,
                        stencil: 0,
                    },
                });

            let rendering_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color_attachment))
                .depth_attachment(&depth_attachment);
            device.cmd_begin_rendering(command_buffer, &rendering_info);

            // Bound up front so the shared dynamic state below (and the
            // bindless/push-constant/vertex-buffer setup that follows) has a
            // pipeline to apply to; the draw loop further down rebinds the
            // matching `PipelineVariant` pipeline per range. All three
            // variants declare the identical dynamic-state list, so
            // rebinding mid-pass doesn't invalidate anything set here.
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipelines[PipelineVariant::Opaque.index()],
            );
            ctx.bindless().bind(
                device,
                command_buffer,
                self.pipeline_layout,
                vk::PipelineBindPoint::GRAPHICS,
                0,
            );

            // Each face in `cube()` is wound consistently clockwise as seen from
            // outside (audited via the cross product of its first two edges vs.
            // its stored face normal, in world space). `camera.rs` uses
            // `glam::camera::lh::proj::vulkan`, which already emits Vulkan's
            // native Y-down NDC (no extra viewport flip needed — see the
            // viewport below), so that world-space clockwise winding appears
            // as counter-clockwise once projected to screen space. If the
            // cube ever renders inside-out, flip this enum.
            device.cmd_set_cull_mode(command_buffer, vk::CullModeFlags::BACK);
            device.cmd_set_front_face(command_buffer, vk::FrontFace::COUNTER_CLOCKWISE);
            device.cmd_set_primitive_topology(command_buffer, vk::PrimitiveTopology::TRIANGLE_LIST);
            device.cmd_set_depth_test_enable(command_buffer, true);
            device.cmd_set_depth_write_enable(command_buffer, true);
            device.cmd_set_depth_compare_op(command_buffer, vk::CompareOp::GREATER_OR_EQUAL);
            device.cmd_set_depth_bounds_test_enable(command_buffer, false);
            device.cmd_set_stencil_test_enable(command_buffer, false);
            device.cmd_set_depth_bias_enable(command_buffer, false);
            device.cmd_set_primitive_restart_enable(command_buffer, false);
            device.cmd_set_rasterizer_discard_enable(command_buffer, false);
            if let Some(ds3) = ctx.extended_dynamic_state3() {
                ds3.cmd_set_rasterization_samples(command_buffer, self.sample_count);
            }

            // A standard (non-flipped) viewport: `camera.rs`'s `vulkan`
            // projection already outputs Vulkan's native Y-down NDC, which a
            // non-flipped viewport maps directly to screen space with world
            // up rendering at the top (see the winding note above for how
            // this interacts with front-face culling).
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent.width as f32,
                height: extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            device.cmd_set_viewport(command_buffer, 0, std::slice::from_ref(&viewport));
            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent,
            };
            device.cmd_set_scissor(command_buffer, 0, std::slice::from_ref(&scissor));

            let push_constants = PushConstants {
                frame: self.frame_uniform_addresses[frame.frame_index],
                materials: self.material_addresses[frame.frame_index],
                instances: self.instance_addresses[frame.frame_index],
                cascades: self.cascade_addresses[frame.frame_index],
            };
            device.cmd_push_constants(
                command_buffer,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&push_constants),
            );

            let gpu_context = ctx.gpu_context();
            let static_vertex_buffer = ctx
                .buffer_pool()
                .get(gpu_context.vertex_buffer())
                .expect("GpuContext vertex buffer handle is invalid")
                .native
                .0;
            let static_index_buffer = ctx
                .buffer_pool()
                .get(gpu_context.index_buffer())
                .expect("GpuContext index buffer handle is invalid")
                .native
                .0;

            // No instance vertex buffer bound at binding 1: `vertexMain`
            // reaches `InstanceData` via the `instances` push-constant
            // pointer above, indexed by `SV_InstanceID` + `BaseInstance`.
            device.cmd_bind_vertex_buffers(command_buffer, 0, &[static_vertex_buffer], &[0]);
            device.cmd_bind_index_buffer(
                command_buffer,
                static_index_buffer,
                0,
                vk::IndexType::UINT16,
            );

            // Opaque and Mask draw first (both depth-writing, order-
            // independent); Blend draws last, depth-tested but not
            // depth-writing, unsorted (see `PIPELINE_VARIANTS`'s doc comment).
            let indirect_command_size = std::mem::size_of::<vk::DrawIndexedIndirectCommand>();
            for variant in PIPELINE_VARIANTS {
                let (first_command, command_count) = variant_draw_ranges[variant.index()];
                if command_count == 0 {
                    continue;
                }
                device.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    self.pipelines[variant.index()],
                );
                device
                    .cmd_set_depth_write_enable(command_buffer, variant != PipelineVariant::Blend);
                device.cmd_draw_indexed_indirect(
                    command_buffer,
                    self.indirect_buffers[frame.frame_index].buffer,
                    first_command as u64 * indirect_command_size as u64,
                    command_count,
                    indirect_command_size as u32,
                );
            }

            device.cmd_end_rendering(command_buffer);

            // Same-layout barrier ordering the classic pass's writes before
            // the meshlet pass's LOAD below: separate dynamic-rendering
            // instances don't imply this ordering on their own (unlike
            // subpasses within one legacy render pass), so without it the
            // second instance's LOAD_OP_LOAD would race the first instance's
            // STORE.
            let msaa_color_write_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
                )
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(self.msaa_color_images[frame.frame_index])
                .subresource_range(color_subresource_range());
            let depth_write_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(
                    vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                )
                .dst_access_mask(
                    vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
                )
                .old_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .image(self.depth_images[frame.frame_index])
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::DEPTH,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(&[msaa_color_write_barrier, depth_write_barrier]),
            );

            // Second render pass instance: see the comment on `color_attachment`
            // above for why the meshlet draw can't share the classic pass's
            // instance. `LOAD` (not `CLEAR`) preserves the classic pass's
            // contents; the MSAA resolve into `hdr_resolve_view` — needed by
            // the tonemap pass below regardless of whether anything meshlet-
            // shaded is drawn this frame — happens here instead.
            let meshlet_color_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(self.msaa_color_views[frame.frame_index])
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .resolve_mode(vk::ResolveModeFlags::AVERAGE)
                .resolve_image_view(self.hdr_resolve_views[frame.frame_index])
                .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::DONT_CARE);
            let meshlet_depth_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(self.depth_views[frame.frame_index])
                .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::LOAD)
                .store_op(vk::AttachmentStoreOp::DONT_CARE);
            let meshlet_rendering_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&meshlet_color_attachment))
                .depth_attachment(&meshlet_depth_attachment);
            device.cmd_begin_rendering(command_buffer, &meshlet_rendering_info);

            if let (Some(meshlet_pipelines), Some(meshlet_pipeline_layout)) =
                (self.meshlet_pipelines, self.meshlet_pipeline_layout)
            {
                if !meshlet_draws.is_empty() {
                    let mesh_shader = ctx
                        .mesh_shader()
                        .expect("meshlet_pipeline is only Some when mesh_shader is supported");
                    let buffer_pool = ctx.buffer_pool();
                    let vertex_address =
                        buffer_device_address(device, buffer_pool, gpu_context.vertex_buffer());
                    let meshlet_address =
                        buffer_device_address(device, buffer_pool, gpu_context.meshlet_buffer());
                    let meshlet_vertex_address = buffer_device_address(
                        device,
                        buffer_pool,
                        gpu_context.meshlet_vertex_buffer(),
                    );
                    let meshlet_triangle_address = buffer_device_address(
                        device,
                        buffer_pool,
                        gpu_context.meshlet_triangle_buffer(),
                    );
                    let instance_stride =
                        std::mem::size_of::<MeshletInstance>() as vk::DeviceAddress;
                    let instance_base_address = self.meshlet_instance_addresses[frame.frame_index];

                    // Bound up front (Opaque variant); rebound per range below,
                    // same reasoning as the classic pass's initial bind.
                    device.cmd_bind_pipeline(
                        command_buffer,
                        vk::PipelineBindPoint::GRAPHICS,
                        meshlet_pipelines[PipelineVariant::Opaque.index()],
                    );
                    ctx.bindless().bind(
                        device,
                        command_buffer,
                        meshlet_pipeline_layout,
                        vk::PipelineBindPoint::GRAPHICS,
                        0,
                    );
                    device.cmd_set_cull_mode(command_buffer, vk::CullModeFlags::BACK);
                    device.cmd_set_front_face(command_buffer, vk::FrontFace::COUNTER_CLOCKWISE);
                    device.cmd_set_depth_test_enable(command_buffer, true);
                    device.cmd_set_depth_write_enable(command_buffer, true);
                    device
                        .cmd_set_depth_compare_op(command_buffer, vk::CompareOp::GREATER_OR_EQUAL);
                    device.cmd_set_depth_bounds_test_enable(command_buffer, false);
                    device.cmd_set_stencil_test_enable(command_buffer, false);
                    device.cmd_set_depth_bias_enable(command_buffer, false);
                    device.cmd_set_rasterizer_discard_enable(command_buffer, false);
                    if let Some(ds3) = ctx.extended_dynamic_state3() {
                        ds3.cmd_set_rasterization_samples(command_buffer, self.sample_count);
                    }
                    device.cmd_set_viewport(command_buffer, 0, std::slice::from_ref(&viewport));
                    device.cmd_set_scissor(command_buffer, 0, std::slice::from_ref(&scissor));

                    // Opaque and Mask draw first, Blend last — mirrors the
                    // classic pass's draw-order rationale exactly.
                    for variant in PIPELINE_VARIANTS {
                        let (first_draw, draw_count) = meshlet_variant_ranges[variant.index()];
                        if draw_count == 0 {
                            continue;
                        }
                        device.cmd_bind_pipeline(
                            command_buffer,
                            vk::PipelineBindPoint::GRAPHICS,
                            meshlet_pipelines[variant.index()],
                        );
                        device.cmd_set_depth_write_enable(
                            command_buffer,
                            variant != PipelineVariant::Blend,
                        );
                        for i in first_draw..first_draw + draw_count {
                            let mesh = &meshlet_draws[i as usize];
                            let push_constants = MeshletPushConstants {
                                frame: self.frame_uniform_addresses[frame.frame_index],
                                materials: self.material_addresses[frame.frame_index],
                                vertices: vertex_address,
                                meshlets: meshlet_address,
                                meshlet_vertices: meshlet_vertex_address,
                                meshlet_triangles: meshlet_triangle_address,
                                instance: instance_base_address
                                    + i as vk::DeviceAddress * instance_stride,
                                cascades: self.cascade_addresses[frame.frame_index],
                            };
                            device.cmd_push_constants(
                                command_buffer,
                                meshlet_pipeline_layout,
                                vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT,
                                0,
                                bytemuck::bytes_of(&push_constants),
                            );
                            mesh_shader.cmd_draw_mesh_tasks(
                                command_buffer,
                                mesh.meshlet_count,
                                1,
                                1,
                            );
                        }
                    }
                }
            }
            device.cmd_end_rendering(command_buffer);

            // The geometry pass finished resolving into the HDR target; make it
            // visible to the tonemap pass's fragment shader before sampling it.
            let hdr_resolve_read_barrier = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_READ)
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .image(self.hdr_resolve_images[frame.frame_index])
                .subresource_range(color_subresource_range());
            device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(std::slice::from_ref(&hdr_resolve_read_barrier)),
            );

            let tonemap_color_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(frame.image_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::DONT_CARE)
                .store_op(vk::AttachmentStoreOp::STORE);
            let tonemap_rendering_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&tonemap_color_attachment));
            device.cmd_begin_rendering(command_buffer, &tonemap_rendering_info);
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.tonemap_pipeline,
            );
            ctx.bindless().bind(
                device,
                command_buffer,
                self.tonemap_pipeline_layout,
                vk::PipelineBindPoint::GRAPHICS,
                0,
            );
            let tonemap_push_constants = TonemapPushConstants {
                hdr_index: self.hdr_resolve_bindless_handles[frame.frame_index].index(),
                sampler_index: self.tonemap_sampler_handle.index(),
            };
            device.cmd_push_constants(
                command_buffer,
                self.tonemap_pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                bytemuck::bytes_of(&tonemap_push_constants),
            );
            device.cmd_draw(command_buffer, FULLSCREEN_TRIANGLE_VERTEX_COUNT, 1, 0, 0);
            device.cmd_end_rendering(command_buffer);

            if self.capture_requested && self.pending_capture.is_none() {
                self.capture_requested = false;

                let size_bytes =
                    (extent.width * extent.height * CAPTURE_BYTES_PER_PIXEL) as vk::DeviceSize;
                match GpuBuffer::create_readback(ctx.allocator(), size_bytes) {
                    Ok(readback_buffer) => {
                        let to_transfer_src = vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .image(frame.image)
                            .subresource_range(color_subresource_range());
                        device.cmd_pipeline_barrier2(
                            command_buffer,
                            &vk::DependencyInfo::default()
                                .image_memory_barriers(std::slice::from_ref(&to_transfer_src)),
                        );

                        let copy_region = vk::BufferImageCopy::default()
                            .buffer_offset(0)
                            .buffer_row_length(0)
                            .buffer_image_height(0)
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_offset(vk::Offset3D::default())
                            .image_extent(vk::Extent3D {
                                width: extent.width,
                                height: extent.height,
                                depth: 1,
                            });
                        device.cmd_copy_image_to_buffer(
                            command_buffer,
                            frame.image,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            readback_buffer.buffer,
                            std::slice::from_ref(&copy_region),
                        );

                        let to_present = vk::ImageMemoryBarrier2::default()
                            .src_stage_mask(vk::PipelineStageFlags2::COPY)
                            .src_access_mask(vk::AccessFlags2::TRANSFER_READ)
                            .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                            .dst_access_mask(vk::AccessFlags2::empty())
                            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                            .image(frame.image)
                            .subresource_range(color_subresource_range());
                        device.cmd_pipeline_barrier2(
                            command_buffer,
                            &vk::DependencyInfo::default()
                                .image_memory_barriers(std::slice::from_ref(&to_present)),
                        );

                        self.pending_capture = Some(PendingCapture {
                            buffer: readback_buffer,
                            frame_index: frame.frame_index,
                            extent,
                            format: self.color_format,
                        });
                    }
                    Err(e) => {
                        log::error!("failed to allocate screenshot readback buffer: {e}");
                        self.present_barrier(device, command_buffer, frame.image);
                    }
                }
            } else {
                self.present_barrier(device, command_buffer, frame.image);
            }

            device
                .end_command_buffer(command_buffer)
                .map_err(DeviceError::CommandSubmission)?;
        }

        ctx.submit_frame(command_buffer, frame)
    }

    /// Transitions `image` (the swapchain image) from `COLOR_ATTACHMENT_OPTIMAL`
    /// to `PRESENT_SRC_KHR`, the ordinary end-of-frame path when no screenshot
    /// copy is being inserted this frame.
    fn present_barrier(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        image: vk::Image,
    ) {
        let present_barrier = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
            .dst_access_mask(vk::AccessFlags2::empty())
            .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .image(image)
            .subresource_range(color_subresource_range());
        unsafe {
            device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default()
                    .image_memory_barriers(std::slice::from_ref(&present_barrier)),
            );
        }
    }

    pub fn destroy(&mut self, ctx: &mut VulkanDevice) {
        // Bindless teardown (`&mut ctx`) first, before `device`/`allocator`
        // borrow `ctx` immutably for the rest of this function — same
        // ordering constraint as `Renderer::new`.
        for &handle in &self.hdr_resolve_bindless_handles {
            ctx.unregister_external_image_view(handle);
        }
        for &handle in &self.shadow_moments_bindless_handles {
            ctx.unregister_external_image_view(handle);
        }
        for &handle in &self.shadow_blur_scratch_bindless_handles {
            ctx.unregister_external_image_view(handle);
        }
        ctx.destroy_sampler(self.tonemap_sampler_handle);
        ctx.destroy_sampler(self.shadow_sampler_handle);

        let device = ctx.device();
        let allocator = ctx.allocator();

        if let Some(mut pending) = self.pending_capture.take() {
            pending.buffer.destroy(allocator);
        }

        unsafe {
            for buffer in &mut self.instance_buffers {
                buffer.destroy(allocator);
            }
            for buffer in &mut self.indirect_buffers {
                buffer.destroy(allocator);
            }
            for buffer in &mut self.frame_uniform_buffers {
                buffer.destroy(allocator);
            }
            for buffer in &mut self.material_buffers {
                buffer.destroy(allocator);
            }
            for buffer in &mut self.meshlet_instance_buffers {
                buffer.destroy(allocator);
            }
            for buffer in &mut self.cascade_buffers {
                buffer.destroy(allocator);
            }

            for i in 0..self.shadow_moments_images.len() {
                device.destroy_image_view(self.shadow_moments_views[i], None);
                allocator.destroy_image(
                    self.shadow_moments_images[i],
                    &mut self.shadow_moments_allocations[i],
                );
            }
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                device.destroy_image_view(self.shadow_blur_scratch_views[i], None);
                allocator.destroy_image(
                    self.shadow_blur_scratch_images[i],
                    &mut self.shadow_blur_scratch_allocations[i],
                );
                device.destroy_image_view(self.shadow_depth_scratch_views[i], None);
                allocator.destroy_image(
                    self.shadow_depth_scratch_images[i],
                    &mut self.shadow_depth_scratch_allocations[i],
                );
            }

            device.destroy_pipeline(self.shadow_pipeline, None);
            device.destroy_pipeline_layout(self.shadow_pipeline_layout, None);
            if let Some(pipeline) = self.shadow_meshlet_pipeline {
                device.destroy_pipeline(pipeline, None);
            }
            if let Some(layout) = self.shadow_meshlet_pipeline_layout {
                device.destroy_pipeline_layout(layout, None);
            }
            device.destroy_pipeline(self.blur_pipeline, None);
            device.destroy_pipeline_layout(self.blur_pipeline_layout, None);

            if let Some(pipelines) = self.meshlet_pipelines {
                for pipeline in pipelines {
                    device.destroy_pipeline(pipeline, None);
                }
            }
            if let Some(layout) = self.meshlet_pipeline_layout {
                device.destroy_pipeline_layout(layout, None);
            }

            for i in 0..MAX_FRAMES_IN_FLIGHT {
                device.destroy_image_view(self.depth_views[i], None);
                allocator.destroy_image(self.depth_images[i], &mut self.depth_allocations[i]);
                device.destroy_image_view(self.msaa_color_views[i], None);
                allocator.destroy_image(
                    self.msaa_color_images[i],
                    &mut self.msaa_color_allocations[i],
                );
                device.destroy_image_view(self.hdr_resolve_views[i], None);
                allocator.destroy_image(
                    self.hdr_resolve_images[i],
                    &mut self.hdr_resolve_allocations[i],
                );
            }

            device.destroy_pipeline(self.tonemap_pipeline, None);
            device.destroy_pipeline_layout(self.tonemap_pipeline_layout, None);

            for pipeline in self.pipelines {
                device.destroy_pipeline(pipeline, None);
            }
            device.destroy_pipeline_layout(self.pipeline_layout, None);
        }
    }
}

fn color_subresource_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

fn compile_shaders(
    module_name: &str,
    vertex_entry_point: &str,
    fragment_entry_point: &str,
) -> Result<(Vec<u8>, Vec<u8>), DeviceError> {
    compile_shaders_with_capabilities(module_name, vertex_entry_point, fragment_entry_point, &[])
}

/// Like `compile_shaders`, but adds Slang capability atoms (e.g.
/// `SPV_EXT_mesh_shader`) to the compile target — needed by
/// `meshlet.slang`'s mesh-shader entry point, which the classic/tonemap
/// modules don't require.
fn compile_shaders_with_capabilities(
    module_name: &str,
    vertex_entry_point: &str,
    fragment_entry_point: &str,
    extra_capabilities: &[&str],
) -> Result<(Vec<u8>, Vec<u8>), DeviceError> {
    let global_session = shader_slang::GlobalSession::new().ok_or_else(|| {
        DeviceError::ShaderCompilation(
            "failed to create Slang global session; is the Slang compiler installed?".into(),
        )
    })?;

    // Scalar layout so every struct reached through a buffer-device-address
    // pointer (`FrameUniforms`, `Material`, `InstanceData`, ...) packs
    // tightly with no padding — matching those structs' plain `repr(C)` Rust
    // counterparts exactly. Requires the device's `scalarBlockLayout`
    // feature (see `vk_device.rs`), which is core-mandatory as of Vulkan 1.2.
    let mut session_options = shader_slang::CompilerOptions::default()
        .matrix_layout_row(true)
        .glsl_force_scalar_layout(true)
        .optimization(shader_slang::OptimizationLevel::Default);
    for capability in extra_capabilities {
        session_options = session_options.capability(global_session.find_capability(capability));
    }

    let target_desc = shader_slang::TargetDesc::default()
        .format(shader_slang::CompileTarget::Spirv)
        .profile(global_session.find_profile("glsl_450"));

    let search_path = std::ffi::CString::new(SHADER_SEARCH_DIR).unwrap();
    let include_search_path = std::ffi::CString::new(SHADER_INCLUDE_DIR).unwrap();
    let targets = [target_desc];
    let search_paths = [search_path.as_ptr(), include_search_path.as_ptr()];

    let session_desc = shader_slang::SessionDesc::default()
        .targets(&targets)
        .search_paths(&search_paths)
        .options(&session_options);

    let session = session_desc_to_session(&global_session, &session_desc)?;

    let module_file_name = format!("{module_name}.slang");
    let module = session
        .load_module(&module_file_name)
        .map_err(|e| DeviceError::ShaderCompilation(format!("{module_file_name}: {e}")))?;

    let vertex_entry = module
        .find_entry_point_by_name(vertex_entry_point)
        .ok_or_else(|| {
            DeviceError::ShaderCompilation(format!("entry point not found: {vertex_entry_point}"))
        })?;
    let fragment_entry = module
        .find_entry_point_by_name(fragment_entry_point)
        .ok_or_else(|| {
            DeviceError::ShaderCompilation(format!("entry point not found: {fragment_entry_point}"))
        })?;

    let program = session
        .create_composite_component_type(&[
            module.downcast().clone(),
            vertex_entry.downcast().clone(),
            fragment_entry.downcast().clone(),
        ])
        .map_err(|e| DeviceError::ShaderCompilation(e.to_string()))?;

    let linked_program = program
        .link()
        .map_err(|e| DeviceError::ShaderCompilation(e.to_string()))?;

    let vertex_code = linked_program
        .entry_point_code(0, 0)
        .map_err(|e| DeviceError::ShaderCompilation(e.to_string()))?;
    let fragment_code = linked_program
        .entry_point_code(1, 0)
        .map_err(|e| DeviceError::ShaderCompilation(e.to_string()))?;

    Ok((
        vertex_code.as_slice().to_vec(),
        fragment_code.as_slice().to_vec(),
    ))
}

fn session_desc_to_session<'a>(
    global_session: &'a shader_slang::GlobalSession,
    session_desc: &shader_slang::SessionDesc<'a>,
) -> Result<shader_slang::Session, DeviceError> {
    global_session
        .create_session(session_desc)
        .ok_or_else(|| DeviceError::ShaderCompilation("failed to create Slang session".into()))
}

/// Reinterprets a SPIR-V blob as `u32` words, the form both `vk::ShaderModuleCreateInfo::code`
/// and the inline `push_next` path in `create_meshlet_pipeline` require.
fn spirv_to_words(spirv_bytes: &[u8]) -> Vec<u32> {
    debug_assert_eq!(spirv_bytes.len() % 4, 0, "SPIR-V blob is not u32-aligned");
    spirv_bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Resolves `handle`'s current buffer-device-address. Called once per frame
/// (not cached) since `GpuContext`'s shared buffers can reallocate as meshes
/// are registered, which would invalidate a stale address.
fn buffer_device_address(
    device: &ash::Device,
    buffer_pool: &Pool<BufferRecord, BufferTag>,
    handle: BufferHandle,
) -> vk::DeviceAddress {
    let buffer = buffer_pool
        .get(handle)
        .expect("GpuContext buffer handle is invalid")
        .native
        .0;
    let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    unsafe { device.get_buffer_device_address(&address_info) }
}

/// `bindless_layout` becomes set 0 of this pipeline layout, letting
/// `vertexMain`/`fragmentMain` sample `gTextures[]`/`gSamplers[]` — see
/// `BindlessDescriptors::bind`, called once per frame in `Renderer::render`
/// to actually bind the descriptor buffer this layout expects at set 0.
fn create_pipeline_layout(
    device: &ash::Device,
    bindless_layout: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, DeviceError> {
    let push_constant_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(PUSH_CONSTANT_SIZE);

    let create_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&bindless_layout))
        .push_constant_ranges(std::slice::from_ref(&push_constant_range));

    unsafe { device.create_pipeline_layout(&create_info, None) }
        .map_err(DeviceError::PipelineCreation)
}

/// The only per-`PipelineVariant` difference in color-blend state: `Blend`
/// gets straight (non-premultiplied) `SRC_ALPHA`/`ONE_MINUS_SRC_ALPHA` output
/// blending; `Opaque`/`Mask` both write straight through (mask's coverage is
/// handled by alpha-to-coverage plus the shader's `discard`, not blending).
/// Shared between `create_pipeline` and `create_meshlet_pipeline` so the two
/// pipelines' blend behavior can't drift apart.
fn color_blend_attachment_state(variant: PipelineVariant) -> vk::PipelineColorBlendAttachmentState {
    let state = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    if variant == PipelineVariant::Blend {
        state
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ZERO)
            .alpha_blend_op(vk::BlendOp::ADD)
    } else {
        state
    }
}

fn create_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex_spirv: &[u8],
    fragment_spirv: &[u8],
    color_format: vk::Format,
    sample_count: vk::SampleCountFlags,
    rasterization_samples_dynamic: bool,
    variant: PipelineVariant,
) -> Result<vk::Pipeline, DeviceError> {
    let entry_point_name_vs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();
    let entry_point_name_fs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();

    // `VK_KHR_maintenance5` inline-SPIR-V path: a `VkShaderModuleCreateInfo`
    // chained into each stage's `pNext` in place of a standalone
    // `vk::ShaderModule` (`.module(vk::ShaderModule::null())`), so there's no
    // module lifetime to manage — the SPIR-V words just need to outlive this
    // call. See `vk_device.rs`'s `maintenance5` feature/extension enablement.
    let vertex_words = spirv_to_words(vertex_spirv);
    let fragment_words = spirv_to_words(fragment_spirv);
    let mut vertex_module_info = vk::ShaderModuleCreateInfo::default().code(&vertex_words);
    let mut fragment_module_info = vk::ShaderModuleCreateInfo::default().code(&fragment_words);

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name_vs)
            .push_next(&mut vertex_module_info),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name_fs)
            .push_next(&mut fragment_module_info),
    ];

    let vertex_binding_size = std::mem::size_of::<Vertex>() as u32;

    // Binding 0 only: position/normal. There's no per-instance
    // vertex-attribute binding — `vertexMain` reads `InstanceData` through a
    // buffer-device-address pointer instead (see `geometry.slang` and the
    // `instance_buffers` doc comment on `Renderer`).
    let bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: vertex_binding_size,
        input_rate: vk::VertexInputRate::VERTEX,
    }];

    let attributes = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: std::mem::size_of::<[f32; 3]>() as u32,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 2 * std::mem::size_of::<[f32; 3]>() as u32,
        },
    ];

    let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);

    let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    // Baked-in defaults; both are re-set per-frame via cmd_set_cull_mode /
    // cmd_set_front_face (see the winding note in `Renderer::render`).
    let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);

    // The `rasterization_samples` value here is the pipeline's baked-in
    // default; when `rasterization_samples_dynamic` is true it's overridden
    // every frame via `cmd_set_rasterization_samples`
    // (VK_EXT_extended_dynamic_state3). `alpha_to_coverage_enable` is *not*
    // dynamic in this project (see `PipelineVariant`'s doc comment) — it's
    // what gives `Mask` materials (leaves, foliage) MSAA-clean cutout edges;
    // the fragment shader's `discard` still does the actual cutout at 1x.
    let multisample_state = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(sample_count)
        .alpha_to_coverage_enable(variant == PipelineVariant::Mask);

    // Static values below are baked-in defaults; every one of these states is
    // re-set per-frame in `Renderer::render` via VK_EXT_extended_dynamic_state /
    // extended_dynamic_state2 (both core-mandatory in Vulkan 1.3).
    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);

    let color_blend_attachment = color_blend_attachment_state(variant);
    let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));

    let mut dynamic_states = vec![
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::FRONT_FACE,
        vk::DynamicState::PRIMITIVE_TOPOLOGY,
        vk::DynamicState::DEPTH_TEST_ENABLE,
        vk::DynamicState::DEPTH_WRITE_ENABLE,
        vk::DynamicState::DEPTH_COMPARE_OP,
        vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
        vk::DynamicState::STENCIL_TEST_ENABLE,
        vk::DynamicState::DEPTH_BIAS_ENABLE,
        vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
        vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
    ];
    if rasterization_samples_dynamic {
        dynamic_states.push(vk::DynamicState::RASTERIZATION_SAMPLES_EXT);
    }
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(DEPTH_FORMAT);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
        // Required by `VK_EXT_descriptor_buffer` for any pipeline bound
        // against a descriptor-buffer set (this layout's set 0, the bindless
        // layer) rather than a classic `vkAllocateDescriptorSets` set.
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stages(&stages)
        .vertex_input_state(&vertex_input_state)
        .input_assembly_state(&input_assembly_state)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization_state)
        .multisample_state(&multisample_state)
        .depth_stencil_state(&depth_stencil_state)
        .color_blend_state(&color_blend_state)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info);

    let pipelines = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&create_info),
            None,
        )
    }
    .map_err(|(_, e)| DeviceError::PipelineCreation(e))?;

    Ok(pipelines[0])
}

/// Builds all three `PipelineVariant`s of the classic pipeline (see its doc
/// comment), indexed by `PipelineVariant::index`.
fn create_pipeline_variants(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex_spirv: &[u8],
    fragment_spirv: &[u8],
    color_format: vk::Format,
    sample_count: vk::SampleCountFlags,
    rasterization_samples_dynamic: bool,
) -> Result<[vk::Pipeline; 3], DeviceError> {
    let mut pipelines = [vk::Pipeline::null(); 3];
    for variant in PIPELINE_VARIANTS {
        pipelines[variant.index()] = create_pipeline(
            device,
            layout,
            vertex_spirv,
            fragment_spirv,
            color_format,
            sample_count,
            rasterization_samples_dynamic,
            variant,
        )?;
    }
    Ok(pipelines)
}

/// `bindless_layout` becomes set 0 — `shadow.slang`'s fragment stage needs
/// it for `Mask`/`Blend` casters' alpha-test sampling.
fn create_shadow_pipeline_layout(
    device: &ash::Device,
    bindless_layout: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, DeviceError> {
    let push_constant_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<ShadowPushConstants>() as u32);
    let create_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&bindless_layout))
        .push_constant_ranges(std::slice::from_ref(&push_constant_range));
    unsafe { device.create_pipeline_layout(&create_info, None) }
        .map_err(DeviceError::PipelineCreation)
}

/// Builds the classic shadow depth pass's pipeline: vertex+fragment stages
/// (same `Vertex` binding/attributes as `create_pipeline`), writing VSM
/// moments into a `SHADOW_MOMENTS_FORMAT` color attachment with a real
/// depth attachment for standard (non-reversed — the light's orthographic
/// projection outputs near-to-0/far-to-1, unlike the camera's reverse-Z
/// perspective) depth testing. No blending, no alpha-to-coverage: a single
/// pipeline handles every alpha mode uniformly via the fragment shader's own
/// `discard` (see `shadow.slang`).
fn create_shadow_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex_spirv: &[u8],
    fragment_spirv: &[u8],
) -> Result<vk::Pipeline, DeviceError> {
    let entry_point_name_vs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();
    let entry_point_name_fs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();

    let vertex_words = spirv_to_words(vertex_spirv);
    let fragment_words = spirv_to_words(fragment_spirv);
    let mut vertex_module_info = vk::ShaderModuleCreateInfo::default().code(&vertex_words);
    let mut fragment_module_info = vk::ShaderModuleCreateInfo::default().code(&fragment_words);

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name_vs)
            .push_next(&mut vertex_module_info),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name_fs)
            .push_next(&mut fragment_module_info),
    ];

    let vertex_binding_size = std::mem::size_of::<Vertex>() as u32;
    let bindings = [vk::VertexInputBindingDescription {
        binding: 0,
        stride: vertex_binding_size,
        input_rate: vk::VertexInputRate::VERTEX,
    }];
    let attributes = [
        vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: 0,
        },
        vk::VertexInputAttributeDescription {
            location: 1,
            binding: 0,
            format: vk::Format::R32G32B32_SFLOAT,
            offset: std::mem::size_of::<[f32; 3]>() as u32,
        },
        vk::VertexInputAttributeDescription {
            location: 2,
            binding: 0,
            format: vk::Format::R32G32_SFLOAT,
            offset: 2 * std::mem::size_of::<[f32; 3]>() as u32,
        },
    ];
    let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default()
        .vertex_binding_descriptions(&bindings)
        .vertex_attribute_descriptions(&attributes);

    let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample_state = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));

    let dynamic_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::FRONT_FACE,
        vk::DynamicState::PRIMITIVE_TOPOLOGY,
        vk::DynamicState::DEPTH_TEST_ENABLE,
        vk::DynamicState::DEPTH_WRITE_ENABLE,
        vk::DynamicState::DEPTH_COMPARE_OP,
        vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
        vk::DynamicState::STENCIL_TEST_ENABLE,
        vk::DynamicState::DEPTH_BIAS_ENABLE,
        vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
        vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
    ];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [SHADOW_MOMENTS_FORMAT];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(DEPTH_FORMAT);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stages(&stages)
        .vertex_input_state(&vertex_input_state)
        .input_assembly_state(&input_assembly_state)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization_state)
        .multisample_state(&multisample_state)
        .depth_stencil_state(&depth_stencil_state)
        .color_blend_state(&color_blend_state)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info);

    let pipelines = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&create_info),
            None,
        )
    }
    .map_err(|(_, e)| DeviceError::PipelineCreation(e))?;

    Ok(pipelines[0])
}

fn create_shadow_meshlet_pipeline_layout(
    device: &ash::Device,
    bindless_layout: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, DeviceError> {
    let push_constant_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<ShadowMeshletPushConstants>() as u32);
    let create_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&bindless_layout))
        .push_constant_ranges(std::slice::from_ref(&push_constant_range));
    unsafe { device.create_pipeline_layout(&create_info, None) }
        .map_err(DeviceError::PipelineCreation)
}

/// Mirrors `create_shadow_pipeline`, but mesh+fragment stages like
/// `create_meshlet_pipeline` (no vertex input state).
fn create_shadow_meshlet_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    mesh_spirv: &[u8],
    fragment_spirv: &[u8],
) -> Result<vk::Pipeline, DeviceError> {
    let entry_point_name = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();
    let mesh_words = spirv_to_words(mesh_spirv);
    let fragment_words = spirv_to_words(fragment_spirv);
    let mut mesh_module_info = vk::ShaderModuleCreateInfo::default().code(&mesh_words);
    let mut fragment_module_info = vk::ShaderModuleCreateInfo::default().code(&fragment_words);

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::MESH_EXT)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name)
            .push_next(&mut mesh_module_info),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name)
            .push_next(&mut fragment_module_info),
    ];

    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample_state = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::LESS);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));

    let dynamic_states = [
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::FRONT_FACE,
        vk::DynamicState::DEPTH_TEST_ENABLE,
        vk::DynamicState::DEPTH_WRITE_ENABLE,
        vk::DynamicState::DEPTH_COMPARE_OP,
        vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
        vk::DynamicState::STENCIL_TEST_ENABLE,
        vk::DynamicState::DEPTH_BIAS_ENABLE,
        vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
    ];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [SHADOW_MOMENTS_FORMAT];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(DEPTH_FORMAT);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stages(&stages)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization_state)
        .multisample_state(&multisample_state)
        .depth_stencil_state(&depth_stencil_state)
        .color_blend_state(&color_blend_state)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info);

    let pipelines = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&create_info),
            None,
        )
    }
    .map_err(|(_, e)| DeviceError::PipelineCreation(e))?;

    Ok(pipelines[0])
}

fn create_blur_pipeline_layout(
    device: &ash::Device,
    bindless_layout: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, DeviceError> {
    let push_constant_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(std::mem::size_of::<BlurPushConstants>() as u32);
    let create_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&bindless_layout))
        .push_constant_ranges(std::slice::from_ref(&push_constant_range));
    unsafe { device.create_pipeline_layout(&create_info, None) }
        .map_err(DeviceError::PipelineCreation)
}

/// Mirrors `create_tonemap_pipeline` exactly (fullscreen triangle, no depth,
/// no MSAA), writing `SHADOW_MOMENTS_FORMAT` instead of the swapchain's LDR
/// format.
fn create_blur_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex_spirv: &[u8],
    fragment_spirv: &[u8],
) -> Result<vk::Pipeline, DeviceError> {
    let entry_point_name_vs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();
    let entry_point_name_fs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();

    let vertex_words = spirv_to_words(vertex_spirv);
    let fragment_words = spirv_to_words(fragment_spirv);
    let mut vertex_module_info = vk::ShaderModuleCreateInfo::default().code(&vertex_words);
    let mut fragment_module_info = vk::ShaderModuleCreateInfo::default().code(&fragment_words);

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name_vs)
            .push_next(&mut vertex_module_info),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name_fs)
            .push_next(&mut fragment_module_info),
    ];

    let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample_state = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(false)
        .depth_write_enable(false);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [SHADOW_MOMENTS_FORMAT];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stages(&stages)
        .vertex_input_state(&vertex_input_state)
        .input_assembly_state(&input_assembly_state)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization_state)
        .multisample_state(&multisample_state)
        .depth_stencil_state(&depth_stencil_state)
        .color_blend_state(&color_blend_state)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info);

    let pipelines = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&create_info),
            None,
        )
    }
    .map_err(|(_, e)| DeviceError::PipelineCreation(e))?;

    Ok(pipelines[0])
}

/// `bindless_layout` becomes set 0, same convention as
/// `create_pipeline_layout` — needed now that `meshlet.slang`'s fragment
/// stage reads the shadow cascades' bindless `SampledImage2D`/`Sampler`
/// slots (`gTextures[]`/`gSamplers[]`) for shadow receiving, where
/// previously this pipeline read no bindless resources at all.
fn create_meshlet_pipeline_layout(
    device: &ash::Device,
    bindless_layout: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, DeviceError> {
    let push_constant_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(MESHLET_PUSH_CONSTANT_SIZE);

    let create_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&bindless_layout))
        .push_constant_ranges(std::slice::from_ref(&push_constant_range));

    unsafe { device.create_pipeline_layout(&create_info, None) }
        .map_err(DeviceError::PipelineCreation)
}

/// Builds the meshlet pipeline: mesh + fragment stages, no vertex input state
/// (mesh shaders read geometry through buffer-device-address pointers, not
/// fixed-function vertex input — see `meshlet.slang`). Like `create_pipeline`,
/// uses the `VK_KHR_maintenance5` inline-SPIR-V path instead of standalone
/// `vk::ShaderModule`s.
fn create_meshlet_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    mesh_spirv: &[u8],
    fragment_spirv: &[u8],
    color_format: vk::Format,
    sample_count: vk::SampleCountFlags,
    rasterization_samples_dynamic: bool,
    variant: PipelineVariant,
) -> Result<vk::Pipeline, DeviceError> {
    let entry_point_name = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();
    let mesh_words = spirv_to_words(mesh_spirv);
    let fragment_words = spirv_to_words(fragment_spirv);
    let mut mesh_module_info = vk::ShaderModuleCreateInfo::default().code(&mesh_words);
    let mut fragment_module_info = vk::ShaderModuleCreateInfo::default().code(&fragment_words);

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::MESH_EXT)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name)
            .push_next(&mut mesh_module_info),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name)
            .push_next(&mut fragment_module_info),
    ];

    // No vertex_input_state / input_assembly_state: both are ignored by the
    // driver when a graphics pipeline includes a mesh shader stage (topology
    // and vertex fetch are the mesh shader's own responsibility instead).
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);

    let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::BACK)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);

    let multisample_state = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(sample_count)
        .alpha_to_coverage_enable(variant == PipelineVariant::Mask);

    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);

    let color_blend_attachment = color_blend_attachment_state(variant);
    let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));

    // Same dynamic-state set `Renderer::render` already establishes for the
    // classic pipeline, minus PRIMITIVE_TOPOLOGY/PRIMITIVE_RESTART_ENABLE
    // (both fixed-function vertex-input concepts that don't apply to mesh
    // shaders), so binding this pipeline after the classic one leaves every
    // shared dynamic state untouched.
    let mut dynamic_states = vec![
        vk::DynamicState::VIEWPORT,
        vk::DynamicState::SCISSOR,
        vk::DynamicState::CULL_MODE,
        vk::DynamicState::FRONT_FACE,
        vk::DynamicState::DEPTH_TEST_ENABLE,
        vk::DynamicState::DEPTH_WRITE_ENABLE,
        vk::DynamicState::DEPTH_COMPARE_OP,
        vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
        vk::DynamicState::STENCIL_TEST_ENABLE,
        vk::DynamicState::DEPTH_BIAS_ENABLE,
        vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
    ];
    if rasterization_samples_dynamic {
        dynamic_states.push(vk::DynamicState::RASTERIZATION_SAMPLES_EXT);
    }
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(DEPTH_FORMAT);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stages(&stages)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization_state)
        .multisample_state(&multisample_state)
        .depth_stencil_state(&depth_stencil_state)
        .color_blend_state(&color_blend_state)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info);

    let pipelines = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&create_info),
            None,
        )
    }
    .map_err(|(_, e)| DeviceError::PipelineCreation(e));

    Ok(pipelines?[0])
}

/// Builds all three `PipelineVariant`s of the meshlet pipeline, mirroring
/// `create_pipeline_variants`.
fn create_meshlet_pipeline_variants(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    mesh_spirv: &[u8],
    fragment_spirv: &[u8],
    color_format: vk::Format,
    sample_count: vk::SampleCountFlags,
    rasterization_samples_dynamic: bool,
) -> Result<[vk::Pipeline; 3], DeviceError> {
    let mut pipelines = [vk::Pipeline::null(); 3];
    for variant in PIPELINE_VARIANTS {
        pipelines[variant.index()] = create_meshlet_pipeline(
            device,
            layout,
            mesh_spirv,
            fragment_spirv,
            color_format,
            sample_count,
            rasterization_samples_dynamic,
            variant,
        )?;
    }
    Ok(pipelines)
}

/// Neither target below is actually transient anymore: `Renderer::render`
/// `STORE`s both at the end of the classic pass and `LOAD`s them again at
/// the start of the following meshlet pass (a second, separate
/// `cmd_begin_rendering`/`cmd_end_rendering` instance — see the comment on
/// `color_attachment` there), so their contents must survive *across* a
/// render-pass-instance boundary. `TRANSIENT_ATTACHMENT`/`LAZILY_ALLOCATED`
/// only guarantee correct contents *within* one render pass instance —
/// using them here is exactly the misuse case the Vulkan spec calls out, and
/// on this project's Intel Arc test hardware it silently corrupted the
/// entire frame (recognizable geometry plus dithering/noise) rather than
/// erroring, since lazily-allocated memory has no obligation to still hold
/// the classic pass's `STORE`d data by the time the meshlet pass `LOAD`s it.
fn cross_pass_alloc_info() -> vk_mem::AllocationCreateInfo {
    vk_mem::AllocationCreateInfo {
        usage: vk_mem::MemoryUsage::AutoPreferDevice,
        ..Default::default()
    }
}

fn create_depth_target(
    device: &ash::Device,
    allocator: &vk_mem::Allocator,
    extent: vk::Extent2D,
    sample_count: vk::SampleCountFlags,
) -> Result<(vk::Image, vk_mem::Allocation, vk::ImageView), DeviceError> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(DEPTH_FORMAT)
        .extent(vk::Extent3D {
            width: extent.width.max(1),
            height: extent.height.max(1),
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(sample_count)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    let alloc_info = cross_pass_alloc_info();

    let (image, allocation) = unsafe { allocator.create_image(&image_info, &alloc_info) }
        .map_err(DeviceError::ResourceAllocation)?;

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(DEPTH_FORMAT)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: vk::ImageAspectFlags::DEPTH,
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        });
    let view = unsafe { device.create_image_view(&view_info, None) }
        .map_err(DeviceError::PipelineCreation)?;

    Ok((image, allocation, view))
}

fn create_color_target(
    device: &ash::Device,
    allocator: &vk_mem::Allocator,
    extent: vk::Extent2D,
    color_format: vk::Format,
    sample_count: vk::SampleCountFlags,
) -> Result<(vk::Image, vk_mem::Allocation, vk::ImageView), DeviceError> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(color_format)
        .extent(vk::Extent3D {
            width: extent.width.max(1),
            height: extent.height.max(1),
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(sample_count)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    let alloc_info = cross_pass_alloc_info();

    let (image, allocation) = unsafe { allocator.create_image(&image_info, &alloc_info) }
        .map_err(DeviceError::ResourceAllocation)?;

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(color_format)
        .subresource_range(color_subresource_range());
    let view = unsafe { device.create_image_view(&view_info, None) }
        .map_err(DeviceError::PipelineCreation)?;

    Ok((image, allocation, view))
}

/// Unlike the MSAA/depth targets, this isn't `TRANSIENT_ATTACHMENT`: the
/// tonemap pass samples it in a separate render pass instance after the
/// geometry pass ends, so it must be backed by real, addressable memory
/// rather than a tile-local-only allocation.
fn create_hdr_resolve_target(
    device: &ash::Device,
    allocator: &vk_mem::Allocator,
    extent: vk::Extent2D,
) -> Result<(vk::Image, vk_mem::Allocation, vk::ImageView), DeviceError> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(HDR_FORMAT)
        .extent(vk::Extent3D {
            width: extent.width.max(1),
            height: extent.height.max(1),
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    let alloc_info = vk_mem::AllocationCreateInfo {
        usage: vk_mem::MemoryUsage::AutoPreferDevice,
        ..Default::default()
    };

    let (image, allocation) = unsafe { allocator.create_image(&image_info, &alloc_info) }
        .map_err(DeviceError::ResourceAllocation)?;

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(HDR_FORMAT)
        .subresource_range(color_subresource_range());
    let view = unsafe { device.create_image_view(&view_info, None) }
        .map_err(DeviceError::PipelineCreation)?;

    Ok((image, allocation, view))
}

/// VSM moments `(depth, depth²)` target — RG32F for enough precision that
/// squaring depth (variance = E[x²] - E[x]²) doesn't band. Like
/// `create_hdr_resolve_target`, real (non-transient) memory: sampled by the
/// blur passes and then the main classic/meshlet passes, both later render-
/// pass instances. Used for both the persistent per-cascade moments targets
/// and the shared blur ping-pong scratch target (see `Renderer`'s doc
/// comments on `shadow_moments_images`/`shadow_blur_scratch_images`).
const SHADOW_MOMENTS_FORMAT: vk::Format = vk::Format::R32G32_SFLOAT;

fn create_shadow_moments_target(
    device: &ash::Device,
    allocator: &vk_mem::Allocator,
    extent: vk::Extent2D,
) -> Result<(vk::Image, vk_mem::Allocation, vk::ImageView), DeviceError> {
    let image_info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(SHADOW_MOMENTS_FORMAT)
        .extent(vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    let alloc_info = vk_mem::AllocationCreateInfo {
        usage: vk_mem::MemoryUsage::AutoPreferDevice,
        ..Default::default()
    };

    let (image, allocation) = unsafe { allocator.create_image(&image_info, &alloc_info) }
        .map_err(DeviceError::ResourceAllocation)?;

    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(SHADOW_MOMENTS_FORMAT)
        .subresource_range(color_subresource_range());
    let view = unsafe { device.create_image_view(&view_info, None) }
        .map_err(DeviceError::PipelineCreation)?;

    Ok((image, allocation, view))
}

/// The tonemap pass's sampler: `NEAREST` (a 1:1 fullscreen resolve read, not
/// a minified/magnified texture sample) and `CLAMP_TO_EDGE` (no wraparound at
/// the screen border). Registered once, into the bindless `Sampler` binding,
/// via `VulkanDevice::create_sampler` rather than a per-pass descriptor set.
fn tonemap_sampler_info() -> vk::SamplerCreateInfo<'static> {
    vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
}

/// `LINEAR` (bilinear helps VSM smoothness, stacked with the separable blur)
/// / `CLAMP_TO_EDGE` (a fragment just outside a cascade's fitted frustum
/// slice must not wrap around to the opposite edge).
fn shadow_sampler_info() -> vk::SamplerCreateInfo<'static> {
    vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
}

/// `bindless_layout` becomes set 0, same convention as `create_pipeline_layout`
/// — `fragmentMain` reads the HDR resolve view/sampler through
/// `gTextures[]`/`gSamplers[]`, indexed by `TonemapPushConstants`, instead of
/// a dedicated per-pass descriptor set.
fn create_tonemap_pipeline_layout(
    device: &ash::Device,
    bindless_layout: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, DeviceError> {
    let push_constant_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(TONEMAP_PUSH_CONSTANT_SIZE);
    let create_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&bindless_layout))
        .push_constant_ranges(std::slice::from_ref(&push_constant_range));
    unsafe { device.create_pipeline_layout(&create_info, None) }
        .map_err(DeviceError::PipelineCreation)
}

/// Builds the tonemap pass's pipeline: a fullscreen triangle (no vertex
/// buffers — see `tonemap.slang`'s `vertexMain`) with depth testing and MSAA
/// both disabled, writing directly to the swapchain's LDR color format.
fn create_tonemap_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex_spirv: &[u8],
    fragment_spirv: &[u8],
    color_format: vk::Format,
) -> Result<vk::Pipeline, DeviceError> {
    let entry_point_name_vs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();
    let entry_point_name_fs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();

    let vertex_words = spirv_to_words(vertex_spirv);
    let fragment_words = spirv_to_words(fragment_spirv);
    let mut vertex_module_info = vk::ShaderModuleCreateInfo::default().code(&vertex_words);
    let mut fragment_module_info = vk::ShaderModuleCreateInfo::default().code(&fragment_words);

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name_vs)
            .push_next(&mut vertex_module_info),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(vk::ShaderModule::null())
            .name(&entry_point_name_fs)
            .push_next(&mut fragment_module_info),
    ];

    let vertex_input_state = vk::PipelineVertexInputStateCreateInfo::default();
    let input_assembly_state = vk::PipelineInputAssemblyStateCreateInfo::default()
        .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport_state = vk::PipelineViewportStateCreateInfo::default()
        .viewport_count(1)
        .scissor_count(1);
    let rasterization_state = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0);
    let multisample_state = vk::PipelineMultisampleStateCreateInfo::default()
        .rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(false)
        .depth_write_enable(false);
    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
    let color_blend_state = vk::PipelineColorBlendStateCreateInfo::default()
        .attachments(std::slice::from_ref(&color_blend_attachment));
    let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dynamic_state =
        vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stages(&stages)
        .vertex_input_state(&vertex_input_state)
        .input_assembly_state(&input_assembly_state)
        .viewport_state(&viewport_state)
        .rasterization_state(&rasterization_state)
        .multisample_state(&multisample_state)
        .depth_stencil_state(&depth_stencil_state)
        .color_blend_state(&color_blend_state)
        .dynamic_state(&dynamic_state)
        .layout(layout)
        .push_next(&mut rendering_info);

    let pipelines = unsafe {
        device.create_graphics_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&create_info),
            None,
        )
    }
    .map_err(|(_, e)| DeviceError::PipelineCreation(e))?;

    Ok(pipelines[0])
}
