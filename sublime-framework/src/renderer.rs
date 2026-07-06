use std::collections::HashMap;

use ash::vk;
use shader_slang::Downcast;
use vk_mem::Alloc;

use crate::camera::Camera;
use crate::device::{BufferHandle, BufferRecord, BufferTag, GPUDevice};
use crate::object_pool::Pool;
use crate::device_error::DeviceError;
use crate::material::Material;
use crate::mesh::{MeshletStaticMesh, StaticMesh};
use crate::scene::{MaterialOverride, Mesh, MeshletDraw, Scene, Transform};
use crate::swapchain::{AcquiredFrame, MAX_FRAMES_IN_FLIGHT};
use crate::vertex::{InstanceData, Vertex};
use crate::vk_device::VulkanDevice;

const SHADER_SEARCH_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/shaders");
const SHADER_MODULE_NAME: &str = "geometry";
const VERTEX_ENTRY_POINT: &str = "vertexMain";
const FRAGMENT_ENTRY_POINT: &str = "fragmentMain";
const MESHLET_MODULE_NAME: &str = "meshlet";
const MESH_ENTRY_POINT: &str = "meshMain";
/// Slang's default SPIR-V codegen renames every entry point to `main`
/// regardless of its Slang-side name (`vulkan_use_entry_point_name` would
/// preserve the original name, but isn't enabled here), so both pipeline
/// stages must look up `main` rather than `VERTEX_ENTRY_POINT`/`FRAGMENT_ENTRY_POINT`.
const SPIRV_ENTRY_POINT_NAME: &str = "main";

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
/// instance buffer directly (see `geometry.slang`).
const PUSH_CONSTANT_SIZE: u32 = 3 * std::mem::size_of::<vk::DeviceAddress>() as u32;

/// Mirrors the `PushConstants` struct in `geometry.slang`: three buffer
/// device addresses, `frame`, `materials`, then `instances`, in that order.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PushConstants {
    frame: vk::DeviceAddress,
    materials: vk::DeviceAddress,
    instances: vk::DeviceAddress,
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
const MESHLET_PUSH_CONSTANT_SIZE: u32 = 7 * std::mem::size_of::<vk::DeviceAddress>() as u32;

/// Mirrors `meshlet.slang`'s `PushConstants`: seven buffer device addresses,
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
/// buffer pointers exactly: offsets 0/64/76/80, no trailing padding — verified
/// with `slangc -target spirv` + `spirv-dis` against this exact field list.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniforms {
    view_proj: [f32; 16],
    camera_position: [f32; 3],
    time_seconds: f32,
    delta_seconds: f32,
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
    fn create_readback(allocator: &vk_mem::Allocator, size_bytes: vk::DeviceSize) -> Result<Self, DeviceError> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size_bytes)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let alloc_info = vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::AutoPreferHost,
            flags: vk_mem::AllocationCreateFlags::MAPPED | vk_mem::AllocationCreateFlags::HOST_ACCESS_RANDOM,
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
    pipeline: vk::Pipeline,
    vertex_shader: vk::ShaderModule,
    fragment_shader: vk::ShaderModule,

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

    tonemap_vertex_shader: vk::ShaderModule,
    tonemap_fragment_shader: vk::ShaderModule,
    tonemap_pipeline_layout: vk::PipelineLayout,
    tonemap_pipeline: vk::Pipeline,
    tonemap_sampler: vk::Sampler,
    tonemap_descriptor_set_layout: vk::DescriptorSetLayout,
    tonemap_descriptor_pool: vk::DescriptorPool,
    // One per frame in flight, each bound to that frame's `hdr_resolve_views` entry.
    tonemap_descriptor_sets: Vec<vk::DescriptorSet>,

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

    // `None` when the physical device lacks `VK_EXT_mesh_shader`.
    meshlet_pipeline_layout: Option<vk::PipelineLayout>,
    meshlet_pipeline: Option<vk::Pipeline>,
    // Backing storage for one `MeshletInstance` per `MeshletMesh` drawn this
    // frame, one buffer per frame in flight; each instance is reached through
    // a buffer-device-address pointer computed by offsetting
    // `meshlet_instance_addresses[frame_index]` (see `Renderer::render`).
    meshlet_instance_buffers: Vec<GpuBuffer>,
    meshlet_instance_addresses: Vec<vk::DeviceAddress>,
}

impl Renderer {
    pub fn new(
        ctx: &VulkanDevice,
        color_format: vk::Format,
        extent: vk::Extent2D,
    ) -> Result<Self, DeviceError> {
        let device = ctx.device();
        let allocator = ctx.allocator();
        let sample_count = ctx.msaa_samples();
        let rasterization_samples_dynamic = ctx.extended_dynamic_state3().is_some();

        let (vertex_spirv, fragment_spirv) =
            compile_shaders(SHADER_MODULE_NAME, VERTEX_ENTRY_POINT, FRAGMENT_ENTRY_POINT)?;
        let vertex_shader = create_shader_module(device, &vertex_spirv)?;
        let fragment_shader = create_shader_module(device, &fragment_spirv)?;

        let pipeline_layout = create_pipeline_layout(device)?;
        let pipeline = create_pipeline(
            device,
            pipeline_layout,
            vertex_shader,
            fragment_shader,
            HDR_FORMAT,
            sample_count,
            rasterization_samples_dynamic,
        )?;

        let mut depth_images = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut depth_allocations = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut depth_views = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut msaa_color_images = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut msaa_color_allocations = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut msaa_color_views = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut hdr_resolve_images = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut hdr_resolve_allocations = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
        let mut hdr_resolve_views = Vec::with_capacity(MAX_FRAMES_IN_FLIGHT);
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
        }

        let (tonemap_vertex_spirv, tonemap_fragment_spirv) =
            compile_shaders(TONEMAP_MODULE_NAME, VERTEX_ENTRY_POINT, FRAGMENT_ENTRY_POINT)?;
        let tonemap_vertex_shader = create_shader_module(device, &tonemap_vertex_spirv)?;
        let tonemap_fragment_shader = create_shader_module(device, &tonemap_fragment_spirv)?;
        let (tonemap_descriptor_set_layout, tonemap_descriptor_pool, tonemap_descriptor_sets, tonemap_sampler) =
            create_tonemap_descriptor_resources(device)?;
        for (&descriptor_set, &hdr_resolve_view) in tonemap_descriptor_sets.iter().zip(&hdr_resolve_views) {
            update_tonemap_descriptor(device, descriptor_set, tonemap_sampler, hdr_resolve_view);
        }
        let tonemap_pipeline_layout = create_tonemap_pipeline_layout(device, tonemap_descriptor_set_layout)?;
        let tonemap_pipeline = create_tonemap_pipeline(
            device,
            tonemap_pipeline_layout,
            tonemap_vertex_shader,
            tonemap_fragment_shader,
            color_format,
        )?;

        // The meshlet pipeline is additive and optional: skip it entirely
        // when the extension is unsupported, leaving both fields `None`
        // (see `Renderer::render`, which no-ops `MeshletDraw` draws in that case).
        let (meshlet_pipeline_layout, meshlet_pipeline) =
            if ctx.mesh_shader().is_some() {
                let (mesh_spirv, meshlet_fragment_spirv) =
                    compile_shaders_with_capabilities(
                        MESHLET_MODULE_NAME,
                        MESH_ENTRY_POINT,
                        FRAGMENT_ENTRY_POINT,
                        &["spirv_1_4", "SPV_EXT_mesh_shader"],
                    )?;
                let layout = create_meshlet_pipeline_layout(device)?;
                let pipeline = create_meshlet_pipeline(
                    device,
                    layout,
                    &mesh_spirv,
                    &meshlet_fragment_spirv,
                    HDR_FORMAT,
                    sample_count,
                    rasterization_samples_dynamic,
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
            instance_addresses.push(unsafe { device.get_buffer_device_address(&instance_address_info) });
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
            frame_uniform_addresses.push(unsafe { device.get_buffer_device_address(&address_info) });
            frame_uniform_buffers.push(frame_uniform_buffer);

            let material_buffer = GpuBuffer::create(
                allocator,
                (MAX_MATERIALS * std::mem::size_of::<Material>()) as vk::DeviceSize,
                vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                true,
            )?;
            let material_address_info =
                vk::BufferDeviceAddressInfo::default().buffer(material_buffer.buffer);
            material_addresses.push(unsafe { device.get_buffer_device_address(&material_address_info) });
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
        }

        Ok(Self {
            pipeline_layout,
            pipeline,
            vertex_shader,
            fragment_shader,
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
            tonemap_vertex_shader,
            tonemap_fragment_shader,
            tonemap_pipeline_layout,
            tonemap_pipeline,
            tonemap_sampler,
            tonemap_descriptor_set_layout,
            tonemap_descriptor_pool,
            tonemap_descriptor_sets,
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
            meshlet_pipeline,
            meshlet_instance_buffers,
            meshlet_instance_addresses,
        })
    }

    pub fn resize(&mut self, ctx: &VulkanDevice, extent: vk::Extent2D) -> Result<(), DeviceError> {
        if extent == self.extent {
            return Ok(());
        }
        let device = ctx.device();
        let allocator = ctx.allocator();

        unsafe {
            for i in 0..MAX_FRAMES_IN_FLIGHT {
                device.destroy_image_view(self.depth_views[i], None);
                allocator.destroy_image(self.depth_images[i], &mut self.depth_allocations[i]);
                device.destroy_image_view(self.msaa_color_views[i], None);
                allocator.destroy_image(self.msaa_color_images[i], &mut self.msaa_color_allocations[i]);
                device.destroy_image_view(self.hdr_resolve_views[i], None);
                allocator.destroy_image(self.hdr_resolve_images[i], &mut self.hdr_resolve_allocations[i]);
            }
        }

        for i in 0..MAX_FRAMES_IN_FLIGHT {
            let (depth_image, depth_allocation, depth_view) =
                create_depth_target(device, allocator, extent, self.sample_count)?;
            let (msaa_color_image, msaa_color_allocation, msaa_color_view) =
                create_color_target(device, allocator, extent, HDR_FORMAT, self.sample_count)?;
            let (hdr_resolve_image, hdr_resolve_allocation, hdr_resolve_view) =
                create_hdr_resolve_target(device, allocator, extent)?;
            update_tonemap_descriptor(
                device,
                self.tonemap_descriptor_sets[i],
                self.tonemap_sampler,
                hdr_resolve_view,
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
    pub fn poll_capture(&mut self, allocator: &vk_mem::Allocator, frame_index: usize) -> Option<CapturedFrame> {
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

        // Group entities by the StaticMesh they reference (keyed on its buffer
        // offsets, since StaticMesh itself isn't Hash/Eq), so every distinct
        // mesh drawn this frame gets one contiguous instance range and one
        // DrawIndexedIndirectCommand.
        let mut groups: HashMap<(u32, u32), (StaticMesh, Vec<InstanceData>)> = HashMap::new();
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
            groups
                .entry((mesh.0.base_vertex, mesh.0.first_index))
                .or_insert_with(|| (mesh.0, Vec::new()))
                .1
                .push(InstanceData::from_model(transform.0, material_index));
            total_instances += 1;
        }

        let mut instances: Vec<InstanceData> = Vec::with_capacity(total_instances);
        let mut indirect_commands: Vec<vk::DrawIndexedIndirectCommand> =
            Vec::with_capacity(groups.len().min(MAX_MESH_DRAWS));
        for (static_mesh, group_instances) in groups.into_values().take(MAX_MESH_DRAWS) {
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

        // Gathered independently of the classic `Mesh` query above: each
        // `MeshletMesh` becomes its own non-indirect `cmd_draw_mesh_tasks`
        // call (see the batching note on `MAX_MESHLET_DRAWS`), so there's no
        // grouping step to mirror the classic path's `groups` map.
        let mut meshlet_instances: Vec<MeshletInstance> = Vec::new();
        let mut meshlet_draws: Vec<MeshletStaticMesh> = Vec::new();
        if self.meshlet_pipeline.is_some() {
            'meshlet_gather: for (transform, mesh, material_override) in scene
                .world
                .query::<(&Transform, &MeshletDraw, Option<&MaterialOverride>)>()
                .iter()
            {
                if meshlet_instances.len() >= MAX_MESHLET_DRAWS {
                    break 'meshlet_gather;
                }
                let material_index = material_override
                    .map(|override_| override_.0)
                    .unwrap_or(mesh.0.material_index);
                meshlet_instances.push(MeshletInstance::from_model(
                    transform.0,
                    material_index,
                    mesh.0.meshlet_offset,
                ));
                meshlet_draws.push(mesh.0);
            }
        }

        let aspect = extent.width as f32 / extent.height.max(1) as f32;
        let view_proj = camera.view_proj(aspect);
        let frame_uniforms = FrameUniforms {
            view_proj: view_proj.to_cols_array(),
            camera_position: camera.position.to_array(),
            time_seconds,
            delta_seconds,
        };
        let materials = ctx.gpu_context().materials();
        let material_count = materials.len().min(MAX_MATERIALS);

        unsafe {
            self.instance_buffers[frame.frame_index].write(bytemuck::cast_slice(&instances));
            self.indirect_buffers[frame.frame_index].write(std::slice::from_raw_parts(
                indirect_commands.as_ptr() as *const u8,
                indirect_commands.len() * std::mem::size_of::<vk::DrawIndexedIndirectCommand>(),
            ));
            self.frame_uniform_buffers[frame.frame_index].write(bytemuck::bytes_of(&frame_uniforms));
            self.material_buffers[frame.frame_index]
                .write(bytemuck::cast_slice(&materials[..material_count]));
            if !meshlet_instances.is_empty() {
                self.meshlet_instance_buffers[frame.frame_index]
                    .write(bytemuck::cast_slice(&meshlet_instances));
            }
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

            device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, self.pipeline);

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
            device.cmd_bind_index_buffer(command_buffer, static_index_buffer, 0, vk::IndexType::UINT16);

            if !indirect_commands.is_empty() {
                device.cmd_draw_indexed_indirect(
                    command_buffer,
                    self.indirect_buffers[frame.frame_index].buffer,
                    0,
                    indirect_commands.len() as u32,
                    std::mem::size_of::<vk::DrawIndexedIndirectCommand>() as u32,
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
                    vk::AccessFlags2::COLOR_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_READ,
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

            if let (Some(meshlet_pipeline), Some(meshlet_pipeline_layout)) =
                (self.meshlet_pipeline, self.meshlet_pipeline_layout)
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
                    let meshlet_vertex_address =
                        buffer_device_address(device, buffer_pool, gpu_context.meshlet_vertex_buffer());
                    let meshlet_triangle_address = buffer_device_address(
                        device,
                        buffer_pool,
                        gpu_context.meshlet_triangle_buffer(),
                    );
                    let instance_stride = std::mem::size_of::<MeshletInstance>() as vk::DeviceAddress;
                    let instance_base_address = self.meshlet_instance_addresses[frame.frame_index];

                    device.cmd_bind_pipeline(
                        command_buffer,
                        vk::PipelineBindPoint::GRAPHICS,
                        meshlet_pipeline,
                    );
                    device.cmd_set_cull_mode(command_buffer, vk::CullModeFlags::BACK);
                    device.cmd_set_front_face(command_buffer, vk::FrontFace::COUNTER_CLOCKWISE);
                    device.cmd_set_depth_test_enable(command_buffer, true);
                    device.cmd_set_depth_write_enable(command_buffer, true);
                    device.cmd_set_depth_compare_op(command_buffer, vk::CompareOp::GREATER_OR_EQUAL);
                    device.cmd_set_depth_bounds_test_enable(command_buffer, false);
                    device.cmd_set_stencil_test_enable(command_buffer, false);
                    device.cmd_set_depth_bias_enable(command_buffer, false);
                    device.cmd_set_rasterizer_discard_enable(command_buffer, false);
                    if let Some(ds3) = ctx.extended_dynamic_state3() {
                        ds3.cmd_set_rasterization_samples(command_buffer, self.sample_count);
                    }
                    device.cmd_set_viewport(command_buffer, 0, std::slice::from_ref(&viewport));
                    device.cmd_set_scissor(command_buffer, 0, std::slice::from_ref(&scissor));

                    for (i, mesh) in meshlet_draws.iter().enumerate() {
                        let push_constants = MeshletPushConstants {
                            frame: self.frame_uniform_addresses[frame.frame_index],
                            materials: self.material_addresses[frame.frame_index],
                            vertices: vertex_address,
                            meshlets: meshlet_address,
                            meshlet_vertices: meshlet_vertex_address,
                            meshlet_triangles: meshlet_triangle_address,
                            instance: instance_base_address + i as vk::DeviceAddress * instance_stride,
                        };
                        device.cmd_push_constants(
                            command_buffer,
                            meshlet_pipeline_layout,
                            vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT,
                            0,
                            bytemuck::bytes_of(&push_constants),
                        );
                        mesh_shader.cmd_draw_mesh_tasks(command_buffer, mesh.meshlet_count, 1, 1);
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
            device.cmd_bind_pipeline(command_buffer, vk::PipelineBindPoint::GRAPHICS, self.tonemap_pipeline);
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::GRAPHICS,
                self.tonemap_pipeline_layout,
                0,
                std::slice::from_ref(&self.tonemap_descriptor_sets[frame.frame_index]),
                &[],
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
    fn present_barrier(&self, device: &ash::Device, command_buffer: vk::CommandBuffer, image: vk::Image) {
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

    pub fn destroy(&mut self, ctx: &VulkanDevice) {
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

            if let Some(pipeline) = self.meshlet_pipeline {
                device.destroy_pipeline(pipeline, None);
            }
            if let Some(layout) = self.meshlet_pipeline_layout {
                device.destroy_pipeline_layout(layout, None);
            }

            for i in 0..MAX_FRAMES_IN_FLIGHT {
                device.destroy_image_view(self.depth_views[i], None);
                allocator.destroy_image(self.depth_images[i], &mut self.depth_allocations[i]);
                device.destroy_image_view(self.msaa_color_views[i], None);
                allocator.destroy_image(self.msaa_color_images[i], &mut self.msaa_color_allocations[i]);
                device.destroy_image_view(self.hdr_resolve_views[i], None);
                allocator.destroy_image(self.hdr_resolve_images[i], &mut self.hdr_resolve_allocations[i]);
            }

            device.destroy_pipeline(self.tonemap_pipeline, None);
            device.destroy_pipeline_layout(self.tonemap_pipeline_layout, None);
            device.destroy_shader_module(self.tonemap_vertex_shader, None);
            device.destroy_shader_module(self.tonemap_fragment_shader, None);
            device.destroy_descriptor_pool(self.tonemap_descriptor_pool, None);
            device.destroy_descriptor_set_layout(self.tonemap_descriptor_set_layout, None);
            device.destroy_sampler(self.tonemap_sampler, None);

            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_shader_module(self.vertex_shader, None);
            device.destroy_shader_module(self.fragment_shader, None);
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
    let global_session = shader_slang::GlobalSession::new()
        .ok_or_else(|| DeviceError::ShaderCompilation("failed to create Slang global session; is the Slang compiler installed?".into()))?;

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
    let targets = [target_desc];
    let search_paths = [search_path.as_ptr()];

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
            DeviceError::ShaderCompilation(format!(
                "entry point not found: {fragment_entry_point}"
            ))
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

    Ok((vertex_code.as_slice().to_vec(), fragment_code.as_slice().to_vec()))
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

fn create_shader_module(device: &ash::Device, spirv_bytes: &[u8]) -> Result<vk::ShaderModule, DeviceError> {
    let code = spirv_to_words(spirv_bytes);
    let create_info = vk::ShaderModuleCreateInfo::default().code(&code);
    unsafe { device.create_shader_module(&create_info, None) }.map_err(DeviceError::PipelineCreation)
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

fn create_pipeline_layout(device: &ash::Device) -> Result<vk::PipelineLayout, DeviceError> {
    let push_constant_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(PUSH_CONSTANT_SIZE);

    let create_info = vk::PipelineLayoutCreateInfo::default()
        .push_constant_ranges(std::slice::from_ref(&push_constant_range));

    unsafe { device.create_pipeline_layout(&create_info, None) }.map_err(DeviceError::PipelineCreation)
}

fn create_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex_shader: vk::ShaderModule,
    fragment_shader: vk::ShaderModule,
    color_format: vk::Format,
    sample_count: vk::SampleCountFlags,
    rasterization_samples_dynamic: bool,
) -> Result<vk::Pipeline, DeviceError> {
    let entry_point_name_vs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();
    let entry_point_name_fs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex_shader)
            .name(&entry_point_name_vs),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment_shader)
            .name(&entry_point_name_fs),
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

    // The static value here is the pipeline's baked-in default; when
    // `rasterization_samples_dynamic` is true it's overridden every frame via
    // `cmd_set_rasterization_samples` (VK_EXT_extended_dynamic_state3).
    let multisample_state =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(sample_count);

    // Static values below are baked-in defaults; every one of these states is
    // re-set per-frame in `Renderer::render` via VK_EXT_extended_dynamic_state /
    // extended_dynamic_state2 (both core-mandatory in Vulkan 1.3).
    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);

    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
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
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(DEPTH_FORMAT);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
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
        device.create_graphics_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&create_info), None)
    }
    .map_err(|(_, e)| DeviceError::PipelineCreation(e))?;

    Ok(pipelines[0])
}

fn create_meshlet_pipeline_layout(device: &ash::Device) -> Result<vk::PipelineLayout, DeviceError> {
    let push_constant_range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT)
        .offset(0)
        .size(MESHLET_PUSH_CONSTANT_SIZE);

    let create_info = vk::PipelineLayoutCreateInfo::default()
        .push_constant_ranges(std::slice::from_ref(&push_constant_range));

    unsafe { device.create_pipeline_layout(&create_info, None) }.map_err(DeviceError::PipelineCreation)
}

/// Builds the meshlet pipeline: mesh + fragment stages, no vertex input state
/// (mesh shaders read geometry through buffer-device-address pointers, not
/// fixed-function vertex input — see `meshlet.slang`). Like `create_pipeline`,
/// builds standalone `vk::ShaderModule`s for each stage and destroys them
/// once the pipeline owns their SPIR-V.
fn create_meshlet_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    mesh_spirv: &[u8],
    fragment_spirv: &[u8],
    color_format: vk::Format,
    sample_count: vk::SampleCountFlags,
    rasterization_samples_dynamic: bool,
) -> Result<vk::Pipeline, DeviceError> {
    let entry_point_name = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();
    let mesh_shader_module = create_shader_module(device, mesh_spirv)?;
    let fragment_shader_module = create_shader_module(device, fragment_spirv)?;

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::MESH_EXT)
            .module(mesh_shader_module)
            .name(&entry_point_name),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment_shader_module)
            .name(&entry_point_name),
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

    let multisample_state =
        vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(sample_count);

    let depth_stencil_state = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(true)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);

    let color_blend_attachment = vk::PipelineColorBlendAttachmentState::default()
        .color_write_mask(vk::ColorComponentFlags::RGBA);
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
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering_info = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&color_formats)
        .depth_attachment_format(DEPTH_FORMAT);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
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
        device.create_graphics_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&create_info), None)
    }
    .map_err(|(_, e)| DeviceError::PipelineCreation(e));

    // A `vk::ShaderModule` is only needed while building the pipeline (its
    // SPIR-V is copied into the pipeline at creation time); destroying it
    // right after, success or failure, needs no `Renderer` field to track it.
    unsafe {
        device.destroy_shader_module(mesh_shader_module, None);
        device.destroy_shader_module(fragment_shader_module, None);
    }

    Ok(pipelines?[0])
}

/// Both targets below are `TRANSIENT_ATTACHMENT` with lazily-allocated memory
/// preferred: they're written and read entirely on-tile within a single
/// render pass instance (depth via `DONT_CARE`, color via MSAA resolve) and
/// never need to be backed by real memory on tile-based GPUs. `preferred_flags`
/// is a hint only — VMA falls back to plain device-local memory on IMRs/
/// desktop GPUs that expose no `LAZILY_ALLOCATED` memory type.
fn transient_alloc_info() -> vk_mem::AllocationCreateInfo {
    vk_mem::AllocationCreateInfo {
        usage: vk_mem::MemoryUsage::AutoPreferDevice,
        preferred_flags: vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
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
        .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    let alloc_info = transient_alloc_info();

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
        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    let alloc_info = transient_alloc_info();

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

/// Creates the tonemap pass's sampler and one combined-image-sampler
/// descriptor set per frame in flight (binding 0, fragment stage only). Each
/// set is left pointing at nothing until `update_tonemap_descriptor` targets
/// it at that frame's HDR resolve view, since those views don't exist until
/// after this returns.
fn create_tonemap_descriptor_resources(
    device: &ash::Device,
) -> Result<(vk::DescriptorSetLayout, vk::DescriptorPool, Vec<vk::DescriptorSet>, vk::Sampler), DeviceError> {
    let sampler_info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::NEAREST)
        .min_filter(vk::Filter::NEAREST)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    let sampler =
        unsafe { device.create_sampler(&sampler_info, None) }.map_err(DeviceError::PipelineCreation)?;

    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::FRAGMENT);
    let layout_info =
        vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding));
    let descriptor_set_layout = unsafe { device.create_descriptor_set_layout(&layout_info, None) }
        .map_err(DeviceError::PipelineCreation)?;

    let pool_size = vk::DescriptorPoolSize {
        ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        descriptor_count: MAX_FRAMES_IN_FLIGHT as u32,
    };
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(MAX_FRAMES_IN_FLIGHT as u32)
        .pool_sizes(std::slice::from_ref(&pool_size));
    let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
        .map_err(DeviceError::PipelineCreation)?;

    let set_layouts = [descriptor_set_layout; MAX_FRAMES_IN_FLIGHT];
    let alloc_info = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(descriptor_pool)
        .set_layouts(&set_layouts);
    let descriptor_sets = unsafe { device.allocate_descriptor_sets(&alloc_info) }
        .map_err(DeviceError::PipelineCreation)?;

    Ok((descriptor_set_layout, descriptor_pool, descriptor_sets, sampler))
}

/// Points `descriptor_set`'s binding 0 at `hdr_resolve_view`; called once at
/// startup and again every time `Renderer::resize` recreates that view.
fn update_tonemap_descriptor(
    device: &ash::Device,
    descriptor_set: vk::DescriptorSet,
    sampler: vk::Sampler,
    hdr_resolve_view: vk::ImageView,
) {
    let image_info = vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(hdr_resolve_view)
        .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let write = vk::WriteDescriptorSet::default()
        .dst_set(descriptor_set)
        .dst_binding(0)
        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
        .image_info(std::slice::from_ref(&image_info));
    unsafe { device.update_descriptor_sets(std::slice::from_ref(&write), &[]) };
}

fn create_tonemap_pipeline_layout(
    device: &ash::Device,
    descriptor_set_layout: vk::DescriptorSetLayout,
) -> Result<vk::PipelineLayout, DeviceError> {
    let create_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(std::slice::from_ref(&descriptor_set_layout));
    unsafe { device.create_pipeline_layout(&create_info, None) }.map_err(DeviceError::PipelineCreation)
}

/// Builds the tonemap pass's pipeline: a fullscreen triangle (no vertex
/// buffers — see `tonemap.slang`'s `vertexMain`) with depth testing and MSAA
/// both disabled, writing directly to the swapchain's LDR color format.
fn create_tonemap_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    vertex_shader: vk::ShaderModule,
    fragment_shader: vk::ShaderModule,
    color_format: vk::Format,
) -> Result<vk::Pipeline, DeviceError> {
    let entry_point_name_vs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();
    let entry_point_name_fs = std::ffi::CString::new(SPIRV_ENTRY_POINT_NAME).unwrap();

    let stages = [
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .module(vertex_shader)
            .name(&entry_point_name_vs),
        vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::FRAGMENT)
            .module(fragment_shader)
            .name(&entry_point_name_fs),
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
    let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

    let color_formats = [color_format];
    let mut rendering_info =
        vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&color_formats);

    let create_info = vk::GraphicsPipelineCreateInfo::default()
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
        device.create_graphics_pipelines(vk::PipelineCache::null(), std::slice::from_ref(&create_info), None)
    }
    .map_err(|(_, e)| DeviceError::PipelineCreation(e))?;

    Ok(pipelines[0])
}

