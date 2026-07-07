use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::collections::HashMap;
use std::ffi::CString;
use ash::vk::CommandBuffer;
use vk_mem::Alloc;
use crate::{DeviceError, device::{BufferImpl, BufferRecord, BufferTag, ImageImpl, ImageRecord, ImageTag, ImageViewImpl, ImageViewKind, ImageViewRecord, ImageViewTag, StorageImageViewTag, CubeImageViewTag, SamplerTag, ComparisonSamplerTag}, gpu_context::GpuContext, material::Material, mesh::{Aabb, MeshletDescriptor, MeshletStaticMesh, StaticMesh, build_meshlets}, swapchain::{AcquiredFrame, MAX_FRAMES_IN_FLIGHT}, vertex::Vertex, vk_swapchain::VulkanSwapchain, GPUDevice, Pool};
use crate::device::{BufferHandle, BufferProps, BufferUsage, ImageHandle, ImageProps, ImageViewHandle, ImageViewProps, MemoryLocation, StorageImageViewHandle, CubeImageViewHandle, SamplerHandle, ComparisonSamplerHandle};
use crate::bindless::{BindlessCapacities, BindlessDescriptors, BindlessImagePool, BindlessSamplerPool};

const CLEAR_COLOR: [f32; 4] = [0.02, 0.02, 0.05, 1.0];

#[cfg(debug_assertions)]
const VALIDATION_LAYER_NAME: &std::ffi::CStr = c"VK_LAYER_KHRONOS_validation";

/// Initial element counts for `GpuContext`'s shared static vertex/index
/// buffers; both grow (reallocate + copy) as meshes are registered.
const INITIAL_VERTEX_CAPACITY: u32 = 256;
const INITIAL_INDEX_CAPACITY: u32 = 256;

/// Initial element counts for `GpuContext`'s shared meshlet buffers; all
/// three grow (reallocate + copy) as meshlet meshes are registered, mirroring
/// the classic vertex/index buffers' growth above.
const INITIAL_MESHLET_CAPACITY: u32 = 64;
const INITIAL_MESHLET_VERTEX_CAPACITY: u32 = 4096;
const INITIAL_MESHLET_TRIANGLE_CAPACITY: u32 = 4096 * 3;

pub struct VulkanDevice {
    entry: ash::Entry,
    instance: ash::Instance,
    // `None` in release builds, or if the validation layer / messenger
    // couldn't be created; see `create_debug_messenger`.
    debug_messenger: Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)>,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    device: ash::Device,
    graphics_queue: vk::Queue,
    graphics_queue_family: u32,
    // ManuallyDrop so `Drop::drop` can destroy the VMA allocator (which frees
    // any VkDeviceMemory blocks it retained for reuse) before `destroy_device`
    // runs: Rust auto-drops struct fields in declaration order only *after*
    // the custom `drop` body finishes, which would otherwise destroy the
    // allocator (and its retained device memory) against an already-destroyed
    // VkDevice.
    allocator: std::mem::ManuallyDrop<vk_mem::Allocator>,
    command_pool: vk::CommandPool,
    command_buffers: Vec<vk::CommandBuffer>,

    buffers: crate::object_pool::Pool<BufferRecord, BufferTag>,
    images: crate::object_pool::Pool<ImageRecord, ImageTag>,
    image_views: BindlessImagePool<ImageViewTag>,
    storage_image_views: BindlessImagePool<StorageImageViewTag>,
    cube_image_views: BindlessImagePool<CubeImageViewTag>,
    samplers: BindlessSamplerPool<SamplerTag>,
    comparison_samplers: BindlessSamplerPool<ComparisonSamplerTag>,
    bindless: BindlessDescriptors,
    gpu_context: GpuContext,

    msaa_samples: vk::SampleCountFlags,
    // `Some` only when the physical device supports `VK_EXT_extended_dynamic_state3`
    // with `extendedDynamicState3RasterizationSamples`, letting `Renderer` set the
    // pipeline's MSAA sample count with `cmd_set_rasterization_samples` instead of
    // baking it into the pipeline.
    extended_dynamic_state3: Option<ash::ext::extended_dynamic_state3::Device>,
    // `Some` only when the physical device supports `VK_EXT_mesh_shader`, letting
    // `Renderer` create the meshlet pipeline and issue `cmd_draw_mesh_tasks`.
    mesh_shader: Option<ash::ext::mesh_shader::Device>,
}

/// Highest sample count both color and depth attachments can use together,
/// capped at 4x MSAA (the quality/bandwidth sweet spot; higher counts are
/// supported by some hardware but not worth the extra attachment memory here).
const MAX_MSAA_SAMPLES: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;

fn max_usable_sample_count(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> vk::SampleCountFlags {
    let limits = unsafe { instance.get_physical_device_properties(physical_device) }.limits;
    let supported = limits.framebuffer_color_sample_counts & limits.framebuffer_depth_sample_counts;

    for candidate in [
        vk::SampleCountFlags::TYPE_64,
        vk::SampleCountFlags::TYPE_32,
        vk::SampleCountFlags::TYPE_16,
        vk::SampleCountFlags::TYPE_8,
        vk::SampleCountFlags::TYPE_4,
        vk::SampleCountFlags::TYPE_2,
    ] {
        if candidate.as_raw() <= MAX_MSAA_SAMPLES.as_raw() && supported.contains(candidate) {
            return candidate;
        }
    }
    vk::SampleCountFlags::TYPE_1
}

impl VulkanDevice {
    pub fn new(window: &(impl HasDisplayHandle + HasWindowHandle)) -> Result<Self, DeviceError> {
        let entry = unsafe { ash::Entry::load() }
            .map_err(|_| DeviceError::InstanceCreation(vk::Result::ERROR_INITIALIZATION_FAILED))?;

        let instance = Self::create_instance(&entry, window)?;
        let debug_messenger = create_debug_messenger(&entry, &instance);
        let surface_loader = ash::khr::surface::Instance::new(&entry, &instance);
        let surface = unsafe {
            ash_window::create_surface(
                &entry,
                &instance,
                window.display_handle().unwrap().as_raw(),
                window.window_handle().unwrap().as_raw(),
                None,
            )
        }
        .map_err(DeviceError::SurfaceCreation)?;

        let (physical_device, graphics_queue_family) =
            Self::pick_physical_device(&instance, &surface_loader, surface)?;

        let (device, supports_eds3, supports_mesh_shader) =
            Self::create_logical_device(&instance, physical_device, graphics_queue_family)?;
        let graphics_queue = unsafe { device.get_device_queue(graphics_queue_family, 0) };

        let msaa_samples = max_usable_sample_count(&instance, physical_device);
        let extended_dynamic_state3 = supports_eds3
            .then(|| ash::ext::extended_dynamic_state3::Device::new(&instance, &device));
        let mesh_shader = supports_mesh_shader
            .then(|| ash::ext::mesh_shader::Device::new(&instance, &device));

        let mut allocator_info =
            vk_mem::AllocatorCreateInfo::new(&instance, &device, physical_device);
        allocator_info.flags |= vk_mem::AllocatorCreateFlags::BUFFER_DEVICE_ADDRESS;
        allocator_info.flags |= vk_mem::AllocatorCreateFlags::KHR_MAINTENANCE4;
        allocator_info.flags |= vk_mem::AllocatorCreateFlags::KHR_MAINTENANCE5;
        let allocator = unsafe { vk_mem::Allocator::new(allocator_info) }
            .map_err(DeviceError::AllocatorCreation)?;

        let (command_pool, command_buffers) =
            Self::create_command_objects(&device, graphics_queue_family)?;

        let bindless = BindlessDescriptors::new(
            &instance,
            &device,
            physical_device,
            &allocator,
            command_pool,
            graphics_queue,
            BindlessCapacities::default(),
        )?;

        let mut buffers = crate::object_pool::Pool::new();
        let vertex_buffer = create_buffer_raw(
            &allocator,
            &device,
            command_pool,
            graphics_queue,
            &mut buffers,
            &BufferProps {
                size_bytes: INITIAL_VERTEX_CAPACITY as usize * std::mem::size_of::<Vertex>(),
                usage: BufferUsage::Vertex,
                location: MemoryLocation::HostVisible,
                initial_data: &[],
                debug_name: "gpu_context.vertex_buffer",
            },
        )?;
        let index_buffer = create_buffer_raw(
            &allocator,
            &device,
            command_pool,
            graphics_queue,
            &mut buffers,
            &BufferProps {
                size_bytes: INITIAL_INDEX_CAPACITY as usize * std::mem::size_of::<u16>(),
                usage: BufferUsage::Index,
                location: MemoryLocation::HostVisible,
                initial_data: &[],
                debug_name: "gpu_context.index_buffer",
            },
        )?;
        let meshlet_buffer = create_buffer_raw(
            &allocator,
            &device,
            command_pool,
            graphics_queue,
            &mut buffers,
            &BufferProps {
                size_bytes: INITIAL_MESHLET_CAPACITY as usize * std::mem::size_of::<MeshletDescriptor>(),
                usage: BufferUsage::Storage,
                location: MemoryLocation::HostVisible,
                initial_data: &[],
                debug_name: "gpu_context.meshlet_buffer",
            },
        )?;
        let meshlet_vertex_buffer = create_buffer_raw(
            &allocator,
            &device,
            command_pool,
            graphics_queue,
            &mut buffers,
            &BufferProps {
                size_bytes: INITIAL_MESHLET_VERTEX_CAPACITY as usize * std::mem::size_of::<u32>(),
                usage: BufferUsage::Storage,
                location: MemoryLocation::HostVisible,
                initial_data: &[],
                debug_name: "gpu_context.meshlet_vertex_buffer",
            },
        )?;
        let meshlet_triangle_buffer = create_buffer_raw(
            &allocator,
            &device,
            command_pool,
            graphics_queue,
            &mut buffers,
            &BufferProps {
                size_bytes: INITIAL_MESHLET_TRIANGLE_CAPACITY as usize * std::mem::size_of::<u8>(),
                usage: BufferUsage::Storage,
                location: MemoryLocation::HostVisible,
                initial_data: &[],
                debug_name: "gpu_context.meshlet_triangle_buffer",
            },
        )?;
        let gpu_context = GpuContext {
            vertex_buffer,
            index_buffer,
            vertex_capacity: INITIAL_VERTEX_CAPACITY,
            index_capacity: INITIAL_INDEX_CAPACITY,
            vertex_used: 0,
            index_used: 0,
            meshes: HashMap::new(),
            meshlet_buffer,
            meshlet_vertex_buffer,
            meshlet_triangle_buffer,
            meshlet_capacity: INITIAL_MESHLET_CAPACITY,
            meshlet_vertex_capacity: INITIAL_MESHLET_VERTEX_CAPACITY,
            meshlet_triangle_capacity: INITIAL_MESHLET_TRIANGLE_CAPACITY,
            meshlet_used: 0,
            meshlet_vertex_used: 0,
            meshlet_triangle_used: 0,
            meshlet_meshes: HashMap::new(),
            materials: vec![Material::default()],
            material_indices: HashMap::new(),
        };

        log::info!("Initialised all vulkan / vma objects!");

        let mut device = Self {
            entry,
            instance,
            debug_messenger,
            surface_loader,
            surface,
            physical_device,
            device,
            graphics_queue,
            graphics_queue_family,
            allocator: std::mem::ManuallyDrop::new(allocator),
            command_pool,
            command_buffers,
            buffers,
            images: crate::object_pool::Pool::new(),
            image_views: BindlessImagePool::new(),
            storage_image_views: BindlessImagePool::new(),
            cube_image_views: BindlessImagePool::new(),
            samplers: BindlessSamplerPool::new(),
            comparison_samplers: BindlessSamplerPool::new(),
            bindless,
            gpu_context,
            msaa_samples,
            extended_dynamic_state3,
            mesh_shader,
        };
        device.register_default_textures()?;
        Ok(device)
    }

    /// Registers the four channel-default textures, in the exact order
    /// `material::DEFAULT_BASE_COLOR_INDEX`/`DEFAULT_AO_INDEX`/`DEFAULT_NORMAL_INDEX`/
    /// `DEFAULT_EMISSIVE_INDEX` assume: `image_views` is an empty
    /// append-only pool at this point (`VulkanDevice::new` hasn't returned
    /// yet), so these four `register_texture` calls are guaranteed the
    /// bindless slots 0-3 those constants name. `DEFAULT_METALLIC_ROUGHNESS_INDEX`
    /// aliases the base-color slot (see its doc comment), so it needs no
    /// registration of its own.
    fn register_default_textures(&mut self) -> Result<(), DeviceError> {
        let (w, h, pixels) = crate::texture::white();
        let base_color_index = self
            .register_texture("default-base-color", w, h, &pixels)?
            .index();
        debug_assert_eq!(base_color_index, crate::material::DEFAULT_BASE_COLOR_INDEX);

        let (w, h, pixels) = crate::texture::white();
        let ao_index = self.register_texture("default-ao", w, h, &pixels)?.index();
        debug_assert_eq!(ao_index, crate::material::DEFAULT_AO_INDEX);

        let (w, h, pixels) = crate::texture::flat_normal();
        let normal_index = self.register_texture("default-normal", w, h, &pixels)?.index();
        debug_assert_eq!(normal_index, crate::material::DEFAULT_NORMAL_INDEX);

        let (w, h, pixels) = crate::texture::black();
        let emissive_index = self.register_texture("default-emissive", w, h, &pixels)?.index();
        debug_assert_eq!(emissive_index, crate::material::DEFAULT_EMISSIVE_INDEX);

        Ok(())
    }

    pub fn gpu_context(&self) -> &GpuContext {
        &self.gpu_context
    }

    pub fn msaa_samples(&self) -> vk::SampleCountFlags {
        self.msaa_samples
    }

    /// Multisample counts this device can actually use, ascending, capped at
    /// `MAX_MSAA_SAMPLES`. Used to cycle through MSAA levels at runtime
    /// without picking one the hardware can't do.
    ///
    /// Deliberately excludes `TYPE_1`: the geometry pass's color attachment
    /// always resolves (`resolveMode = AVERAGE`), which is a validation
    /// error — and a hard crash on at least one driver — when the source
    /// has only one sample. Turning MSAA off entirely would need the
    /// resolve step itself to become conditional, which this cycle feature
    /// doesn't attempt.
    pub fn available_msaa_sample_counts(&self) -> Vec<vk::SampleCountFlags> {
        let limits =
            unsafe { self.instance.get_physical_device_properties(self.physical_device) }.limits;
        let supported = limits.framebuffer_color_sample_counts & limits.framebuffer_depth_sample_counts;

        let mut counts = Vec::new();
        for candidate in [vk::SampleCountFlags::TYPE_2, vk::SampleCountFlags::TYPE_4] {
            if candidate.as_raw() <= MAX_MSAA_SAMPLES.as_raw() && supported.contains(candidate) {
                counts.push(candidate);
            }
        }
        counts
    }

    /// Changes the sample count `Renderer` will use for its depth/MSAA color
    /// targets. Callers are expected to pass a value from
    /// `available_msaa_sample_counts`; this only records the new value; it's
    /// `Renderer::on_sample_count_change`'s job to actually recreate the
    /// targets at the new count.
    pub fn set_msaa_samples(&mut self, sample_count: vk::SampleCountFlags) {
        self.msaa_samples = sample_count;
    }

    /// `Some` when `VK_EXT_extended_dynamic_state3` is available, letting
    /// `Renderer` set the pipeline's rasterization sample count per-frame
    /// via `cmd_set_rasterization_samples` instead of baking it into the
    /// pipeline at creation time.
    pub fn extended_dynamic_state3(&self) -> Option<&ash::ext::extended_dynamic_state3::Device> {
        self.extended_dynamic_state3.as_ref()
    }

    /// `Some` when `VK_EXT_mesh_shader` is available, letting `Renderer` create
    /// the meshlet pipeline and issue `cmd_draw_mesh_tasks`.
    pub fn mesh_shader(&self) -> Option<&ash::ext::mesh_shader::Device> {
        self.mesh_shader.as_ref()
    }

    /// The bindless descriptor-buffer layer backing set 0 of every pipeline
    /// that samples through it. `Renderer` needs `layout()` when building a
    /// pipeline layout and `bind()` once per frame before issuing draws.
    pub fn bindless(&self) -> &BindlessDescriptors {
        &self.bindless
    }

    /// Uploads `rgba8` into a fresh sampled 2D texture and registers it in
    /// the bindless `SampledImage2D` binding, returning the handle whose
    /// `index()` is the descriptor-array slot shaders read through
    /// (`gTextures[NonUniformResourceIndex(index)]` in `geometry.slang`).
    pub fn register_texture(
        &mut self,
        name: &str,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) -> Result<ImageViewHandle, DeviceError> {
        debug_assert_eq!(
            rgba8.len(),
            width as usize * height as usize * 4,
            "rgba8 length must be width * height * 4 bytes"
        );

        let image = self.create_image(&ImageProps {
            format: crate::bindless::DEFAULT_IMAGE_FORMAT,
            width,
            height,
            array_layers: 1,
            cube_compatible: false,
            usage: vk::ImageUsageFlags::SAMPLED,
            debug_name: name,
        })?;

        let vk_image = {
            let ImageImpl(vk_image, _) = self
                .images
                .get(image)
                .expect("image was just created by create_image")
                .native;
            vk_image
        };
        crate::bindless::transition_and_seed_image(
            &self.device,
            &self.allocator,
            self.command_pool,
            self.graphics_queue,
            vk_image,
            vk::Extent3D {
                width,
                height,
                depth: 1,
            },
            vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            },
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            Some(rgba8),
        )?;

        self.create_image_view(&ImageViewProps {
            image,
            format: crate::bindless::DEFAULT_IMAGE_FORMAT,
            kind: ImageViewKind::Sampled,
            debug_name: name,
        })
    }

    /// Writes `view` (a `vk::ImageView` this device does *not* own — e.g.
    /// `Renderer`'s per-frame HDR resolve view) into a freshly reserved
    /// bindless `SampledImage2D` slot, returning its handle. Unlike
    /// `register_texture`, there is no backing `Image`/upload: the caller
    /// already created `view` against an image it manages (and destroys)
    /// itself, so this only threads it through the same bindless
    /// descriptor-array plumbing every other sampled view uses.
    pub fn register_external_image_view(
        &mut self,
        view: vk::ImageView,
        debug_name: &str,
    ) -> ImageViewHandle {
        let record = ImageViewRecord {
            debug_name: debug_name.to_string(),
            native: ImageViewImpl(view, vk::ImageViewType::TYPE_2D),
        };
        self.image_views.insert(
            &self.bindless,
            record,
            view,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        )
    }

    /// Resets `handle`'s bindless slot back to the layer's default image,
    /// without destroying the underlying `vk::ImageView` — the counterpart to
    /// `register_external_image_view`, for callers that own and destroy that
    /// view themselves (unlike `destroy_image_view`, which also destroys it).
    pub fn unregister_external_image_view(&mut self, handle: ImageViewHandle) {
        self.image_views.remove(&self.bindless, handle);
    }

    /// Registers `name`'s geometry into the shared static vertex/index
    /// buffers if not already present, growing them (reallocate + copy) as
    /// needed. Returns the (possibly pre-existing) `StaticMesh` descriptor.
    /// Registration is append-only, so previously returned `StaticMesh`
    /// offsets remain valid across future growth.
    pub fn register_static_mesh(
        &mut self,
        name: &str,
        vertices: &[Vertex],
        indices: &[u16],
        material_index: u32,
    ) -> StaticMesh {
        if let Some(existing) = self.gpu_context.meshes.get(name) {
            return *existing;
        }

        let base_vertex = self.gpu_context.vertex_used;
        let first_index = self.gpu_context.index_used;
        let vertex_count = vertices.len() as u32;
        let index_count = indices.len() as u32;

        self.ensure_vertex_capacity(base_vertex + vertex_count);
        self.ensure_index_capacity(first_index + index_count);

        self.write_vertices(base_vertex, vertices);
        self.write_indices(first_index, indices);

        self.gpu_context.vertex_used += vertex_count;
        self.gpu_context.index_used += index_count;

        let mesh = StaticMesh {
            base_vertex,
            first_index,
            index_count,
            aabb: Aabb::from_vertices(vertices),
            material_index,
        };
        self.gpu_context.meshes.insert(name.to_string(), mesh);
        mesh
    }

    /// Registers `name`'s material in the shared material registry if not
    /// already present. Returns the (possibly pre-existing) index, which is
    /// stable across future registrations since the registry is append-only.
    pub fn register_material(&mut self, name: &str, material: Material) -> u32 {
        if let Some(&existing) = self.gpu_context.material_indices.get(name) {
            return existing;
        }

        let index = self.gpu_context.materials.len() as u32;
        self.gpu_context.materials.push(material);
        self.gpu_context.material_indices.insert(name.to_string(), index);
        index
    }

    /// Registers `name`'s geometry into the shared meshlet buffers (the
    /// mesh-shader path) if not already present, splitting `vertices`/
    /// `indices` into meshlets via `crate::mesh::build_meshlets`. Also
    /// registers the same vertex data into the classic shared vertex buffer
    /// (see `GpuContext`'s docs) so meshlet vertex indices can index
    /// directly into it — mesh shading and the classic vertex/index
    /// pipeline share one vertex buffer rather than duplicating geometry.
    /// Returns the (possibly pre-existing) `MeshletStaticMesh` descriptor;
    /// registration is append-only, so previously returned offsets remain
    /// valid across future growth.
    pub fn register_meshlet_mesh(
        &mut self,
        name: &str,
        vertices: &[Vertex],
        indices: &[u16],
        material_index: u32,
    ) -> MeshletStaticMesh {
        if let Some(existing) = self.gpu_context.meshlet_meshes.get(name) {
            return *existing;
        }

        let base_vertex = self.gpu_context.vertex_used;
        let vertex_count = vertices.len() as u32;
        self.ensure_vertex_capacity(base_vertex + vertex_count);
        self.write_vertices(base_vertex, vertices);
        self.gpu_context.vertex_used += vertex_count;

        let built = build_meshlets(vertices, indices);

        let meshlet_vertex_base = self.gpu_context.meshlet_vertex_used;
        let meshlet_triangle_base = self.gpu_context.meshlet_triangle_used;
        let meshlet_base = self.gpu_context.meshlet_used;

        // Shift every local vertex index (0..vertices.len()) by base_vertex
        // so it indexes directly into the shared vertex buffer, the same way
        // StaticMesh::base_vertex does for the classic pipeline.
        let shared_vertex_indices: Vec<u32> = built
            .vertices
            .iter()
            .map(|&local_index| local_index + base_vertex)
            .collect();
        let descriptors: Vec<MeshletDescriptor> = built
            .meshlets
            .iter()
            .map(|meshlet| MeshletDescriptor {
                vertex_offset: meshlet.vertex_offset + meshlet_vertex_base,
                triangle_offset: meshlet.triangle_offset + meshlet_triangle_base,
                vertex_count: meshlet.vertex_count,
                triangle_count: meshlet.triangle_count,
            })
            .collect();

        self.ensure_meshlet_vertex_capacity(meshlet_vertex_base + shared_vertex_indices.len() as u32);
        self.write_meshlet_vertices(meshlet_vertex_base, &shared_vertex_indices);

        self.ensure_meshlet_triangle_capacity(meshlet_triangle_base + built.triangles.len() as u32);
        self.write_meshlet_triangles(meshlet_triangle_base, &built.triangles);

        self.ensure_meshlet_capacity(meshlet_base + descriptors.len() as u32);
        self.write_meshlet_descriptors(meshlet_base, &descriptors);

        self.gpu_context.meshlet_vertex_used += shared_vertex_indices.len() as u32;
        self.gpu_context.meshlet_triangle_used += built.triangles.len() as u32;
        self.gpu_context.meshlet_used += descriptors.len() as u32;

        let mesh = MeshletStaticMesh {
            meshlet_offset: meshlet_base,
            meshlet_count: descriptors.len() as u32,
            aabb: Aabb::from_vertices(vertices),
            material_index,
        };
        self.gpu_context.meshlet_meshes.insert(name.to_string(), mesh);
        mesh
    }

    fn ensure_meshlet_capacity(&mut self, required: u32) {
        let (handle, capacity) = self.ensure_storage_capacity(
            self.gpu_context.meshlet_buffer,
            self.gpu_context.meshlet_capacity,
            self.gpu_context.meshlet_used,
            required,
            std::mem::size_of::<MeshletDescriptor>(),
            "gpu_context.meshlet_buffer",
        );
        self.gpu_context.meshlet_buffer = handle;
        self.gpu_context.meshlet_capacity = capacity;
    }

    fn ensure_meshlet_vertex_capacity(&mut self, required: u32) {
        let (handle, capacity) = self.ensure_storage_capacity(
            self.gpu_context.meshlet_vertex_buffer,
            self.gpu_context.meshlet_vertex_capacity,
            self.gpu_context.meshlet_vertex_used,
            required,
            std::mem::size_of::<u32>(),
            "gpu_context.meshlet_vertex_buffer",
        );
        self.gpu_context.meshlet_vertex_buffer = handle;
        self.gpu_context.meshlet_vertex_capacity = capacity;
    }

    fn ensure_meshlet_triangle_capacity(&mut self, required: u32) {
        let (handle, capacity) = self.ensure_storage_capacity(
            self.gpu_context.meshlet_triangle_buffer,
            self.gpu_context.meshlet_triangle_capacity,
            self.gpu_context.meshlet_triangle_used,
            required,
            std::mem::size_of::<u8>(),
            "gpu_context.meshlet_triangle_buffer",
        );
        self.gpu_context.meshlet_triangle_buffer = handle;
        self.gpu_context.meshlet_triangle_capacity = capacity;
    }

    /// Grows a `BufferUsage::Storage` buffer (currently sized for `capacity`
    /// elements of `element_size` bytes, `used` of which are populated) to at
    /// least `required` elements, preserving existing contents via a copy —
    /// the meshlet buffers' counterpart to `ensure_vertex_capacity`/
    /// `ensure_index_capacity`, generalized here since three sibling buffers
    /// (descriptors, vertex indirection, triangles) all grow identically.
    fn ensure_storage_capacity(
        &mut self,
        handle: BufferHandle,
        capacity: u32,
        used: u32,
        required: u32,
        element_size: usize,
        debug_name: &'static str,
    ) -> (BufferHandle, u32) {
        if required <= capacity {
            return (handle, capacity);
        }
        let new_capacity = required.max(capacity.saturating_mul(2)).max(1);
        let used_bytes = used as usize * element_size;
        let old_bytes = unsafe {
            let mapped = self
                .buffer_pool()
                .get(handle)
                .expect("gpu_context storage buffer handle is invalid")
                .native
                .2
                .mapped_data as *const u8;
            std::slice::from_raw_parts(mapped, used_bytes).to_vec()
        };

        let new_handle = self
            .create_buffer(&BufferProps {
                size_bytes: new_capacity as usize * element_size,
                usage: BufferUsage::Storage,
                location: MemoryLocation::HostVisible,
                initial_data: &old_bytes,
                debug_name,
            })
            .expect("failed to grow GpuContext storage buffer");

        self.destroy_buffer(handle);
        (new_handle, new_capacity)
    }

    fn write_meshlet_descriptors(&mut self, offset: u32, descriptors: &[MeshletDescriptor]) {
        self.write_storage(self.gpu_context.meshlet_buffer, offset, descriptors);
    }

    fn write_meshlet_vertices(&mut self, offset: u32, indices: &[u32]) {
        self.write_storage(self.gpu_context.meshlet_vertex_buffer, offset, indices);
    }

    fn write_meshlet_triangles(&mut self, offset: u32, triangles: &[u8]) {
        self.write_storage(self.gpu_context.meshlet_triangle_buffer, offset, triangles);
    }

    /// Copies `elements` into `handle` at `offset` elements from the start,
    /// via the buffer's persistently mapped pointer — the meshlet buffers'
    /// counterpart to `write_vertices`/`write_indices`, generalized over
    /// `T` since three sibling buffers share this exact write pattern.
    fn write_storage<T: bytemuck::Pod>(&mut self, handle: BufferHandle, offset: u32, elements: &[T]) {
        let mapped = self
            .buffer_pool()
            .get(handle)
            .expect("gpu_context storage buffer handle is invalid")
            .native
            .2
            .mapped_data as *mut u8;
        let byte_offset = offset as usize * std::mem::size_of::<T>();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice(elements).as_ptr(),
                mapped.add(byte_offset),
                std::mem::size_of_val(elements),
            );
        }
    }

    fn ensure_vertex_capacity(&mut self, required: u32) {
        if required <= self.gpu_context.vertex_capacity {
            return;
        }
        let new_capacity = required.max(self.gpu_context.vertex_capacity.saturating_mul(2));
        let used_bytes = self.gpu_context.vertex_used as usize * std::mem::size_of::<Vertex>();
        let old_bytes = unsafe {
            let mapped = self
                .buffer_pool()
                .get(self.gpu_context.vertex_buffer)
                .expect("gpu_context vertex buffer handle is invalid")
                .native
                .2
                .mapped_data as *const u8;
            std::slice::from_raw_parts(mapped, used_bytes).to_vec()
        };

        let new_handle = self
            .create_buffer(&BufferProps {
                size_bytes: new_capacity as usize * std::mem::size_of::<Vertex>(),
                usage: BufferUsage::Vertex,
                location: MemoryLocation::HostVisible,
                initial_data: &old_bytes,
                debug_name: "gpu_context.vertex_buffer",
            })
            .expect("failed to grow GpuContext vertex buffer");

        let old_handle = std::mem::replace(&mut self.gpu_context.vertex_buffer, new_handle);
        self.gpu_context.vertex_capacity = new_capacity;
        self.destroy_buffer(old_handle);
    }

    fn ensure_index_capacity(&mut self, required: u32) {
        if required <= self.gpu_context.index_capacity {
            return;
        }
        let new_capacity = required.max(self.gpu_context.index_capacity.saturating_mul(2));
        let used_bytes = self.gpu_context.index_used as usize * std::mem::size_of::<u16>();
        let old_bytes = unsafe {
            let mapped = self
                .buffer_pool()
                .get(self.gpu_context.index_buffer)
                .expect("gpu_context index buffer handle is invalid")
                .native
                .2
                .mapped_data as *const u8;
            std::slice::from_raw_parts(mapped, used_bytes).to_vec()
        };

        let new_handle = self
            .create_buffer(&BufferProps {
                size_bytes: new_capacity as usize * std::mem::size_of::<u16>(),
                usage: BufferUsage::Index,
                location: MemoryLocation::HostVisible,
                initial_data: &old_bytes,
                debug_name: "gpu_context.index_buffer",
            })
            .expect("failed to grow GpuContext index buffer");

        let old_handle = std::mem::replace(&mut self.gpu_context.index_buffer, new_handle);
        self.gpu_context.index_capacity = new_capacity;
        self.destroy_buffer(old_handle);
    }

    fn write_vertices(&mut self, offset: u32, vertices: &[Vertex]) {
        let mapped = self
            .buffer_pool()
            .get(self.gpu_context.vertex_buffer)
            .expect("gpu_context vertex buffer handle is invalid")
            .native
            .2
            .mapped_data as *mut u8;
        let byte_offset = offset as usize * std::mem::size_of::<Vertex>();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice(vertices).as_ptr(),
                mapped.add(byte_offset),
                std::mem::size_of_val(vertices),
            );
        }
    }

    fn write_indices(&mut self, offset: u32, indices: &[u16]) {
        let mapped = self
            .buffer_pool()
            .get(self.gpu_context.index_buffer)
            .expect("gpu_context index buffer handle is invalid")
            .native
            .2
            .mapped_data as *mut u8;
        let byte_offset = offset as usize * std::mem::size_of::<u16>();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytemuck::cast_slice(indices).as_ptr(),
                mapped.add(byte_offset),
                std::mem::size_of_val(indices),
            );
        }
    }

    pub fn create_swapchain(&self, extent: vk::Extent2D) -> Result<VulkanSwapchain, DeviceError> {
        VulkanSwapchain::new(
            &self.instance,
            &self.device,
            &self.surface_loader,
            self.surface,
            self.physical_device,
            self.graphics_queue,
            extent,
        )
    }

    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    pub fn allocator(&self) -> &vk_mem::Allocator {
        &self.allocator
    }

    pub fn command_buffer(&self, frame_index: usize) -> vk::CommandBuffer {
        self.command_buffers[frame_index]
    }

    /// Submits `command_buffer` waiting on `frame.image_available` and signaling
    /// `frame.render_finished` / `frame.in_flight_fence`, so the swapchain's next
    /// acquire can proceed. Shared by `draw_clear_frame` and external renderers.
    pub fn submit_frame(
        &self,
        command_buffer: vk::CommandBuffer,
        frame: &AcquiredFrame,
    ) -> Result<(), DeviceError> {
        let wait_semaphore = vk::SemaphoreSubmitInfo::default()
            .semaphore(frame.image_available)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let signal_semaphore = vk::SemaphoreSubmitInfo::default()
            .semaphore(frame.render_finished)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let command_buffer_info =
            vk::CommandBufferSubmitInfo::default().command_buffer(command_buffer);
        let submit_info = vk::SubmitInfo2::default()
            .wait_semaphore_infos(std::slice::from_ref(&wait_semaphore))
            .command_buffer_infos(std::slice::from_ref(&command_buffer_info))
            .signal_semaphore_infos(std::slice::from_ref(&signal_semaphore));

        unsafe {
            self.device
                .queue_submit2(self.graphics_queue, &[submit_info], frame.in_flight_fence)
                .map_err(DeviceError::CommandSubmission)
        }
    }

    fn create_instance(
        entry: &ash::Entry,
        window: &impl HasDisplayHandle,
    ) -> Result<ash::Instance, DeviceError> {
        let app_name = CString::new("dockyard").unwrap();
        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(vk::make_api_version(0, 1, 0, 0))
            .engine_name(&app_name)
            .api_version(vk::API_VERSION_1_3);

        let mut extension_names =
            ash_window::enumerate_required_extensions(window.display_handle().unwrap().as_raw())
                .map_err(|e| DeviceError::InstanceCreation(e.into()))?
                .to_vec();

        #[cfg(debug_assertions)]
        extension_names.push(ash::ext::debug_utils::NAME.as_ptr());

        let layer_names = validation_layer_names(entry);

        let create_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info)
            .enabled_extension_names(&extension_names)
            .enabled_layer_names(&layer_names);

        unsafe { entry.create_instance(&create_info, None) }.map_err(DeviceError::InstanceCreation)
    }

    fn pick_physical_device(
        instance: &ash::Instance,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
    ) -> Result<(vk::PhysicalDevice, u32), DeviceError> {
        let physical_devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|_| DeviceError::NoSuitablePhysicalDevice)?;

        for pd in physical_devices {
            let queue_families =
                unsafe { instance.get_physical_device_queue_family_properties(pd) };
            for (i, family) in queue_families.iter().enumerate() {
                let i = i as u32;
                let supports_graphics = family.queue_flags.contains(vk::QueueFlags::GRAPHICS);
                let supports_present =
                    unsafe { surface_loader.get_physical_device_surface_support(pd, i, surface) }
                        .unwrap_or(false);

                if supports_graphics && supports_present {
                    return Ok((pd, i));
                }
            }
        }
        Err(DeviceError::NoSuitablePhysicalDevice)
    }

    /// Returns the created device plus whether `VK_EXT_extended_dynamic_state3`
    /// (with `rasterizationSamples`) and `VK_EXT_mesh_shader` were enabled,
    /// letting the caller decide whether the pipeline can set MSAA sample
    /// count dynamically / create the meshlet pipeline.
    fn create_logical_device(
        instance: &ash::Instance,
        physical_device: vk::PhysicalDevice,
        graphics_queue_family: u32,
    ) -> Result<(ash::Device, bool, bool), DeviceError> {
        let queue_priorities = [1.0f32];
        let queue_create_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(graphics_queue_family)
            .queue_priorities(&queue_priorities);

        let supported_extensions =
            unsafe { instance.enumerate_device_extension_properties(physical_device) }
                .map_err(DeviceError::DeviceCreation)?;
        let supports_eds3 = supported_extensions.iter().any(|ext| {
            ext.extension_name_as_c_str() == Ok(ash::ext::extended_dynamic_state3::NAME)
        });
        let supports_mesh_shader = supported_extensions
            .iter()
            .any(|ext| ext.extension_name_as_c_str() == Ok(ash::ext::mesh_shader::NAME));
        // Required, not optional, unlike eds3/mesh_shader above: the bindless
        // descriptor layer (`BindlessDescriptors`) is constructed
        // unconditionally in `VulkanDevice::new`, so a missing extension here
        // must fail device creation with a clear error rather than let
        // `BindlessDescriptors::new` fail later against a half-enabled device.
        let supports_descriptor_buffer = supported_extensions
            .iter()
            .any(|ext| ext.extension_name_as_c_str() == Ok(ash::ext::descriptor_buffer::NAME));
        if !supports_descriptor_buffer {
            return Err(DeviceError::DeviceCreation(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
        }

        // Required, not optional: `Renderer`'s pipeline creation always uses
        // the maintenance5 inline-SPIR-V path (a `VkShaderModuleCreateInfo`
        // chained into each `PipelineShaderStageCreateInfo`, no standalone
        // `vk::ShaderModule`), so a missing extension here must fail device
        // creation up front rather than let pipeline creation fail later.
        let supports_maintenance5 = supported_extensions
            .iter()
            .any(|ext| ext.extension_name_as_c_str() == Ok(ash::khr::maintenance5::NAME));
        if !supports_maintenance5 {
            return Err(DeviceError::DeviceCreation(vk::Result::ERROR_EXTENSION_NOT_PRESENT));
        }

        let mut device_extensions = vec![
            ash::khr::swapchain::NAME.as_ptr(),
            ash::ext::descriptor_buffer::NAME.as_ptr(),
            ash::khr::maintenance5::NAME.as_ptr(),
        ];
        if supports_eds3 {
            device_extensions.push(ash::ext::extended_dynamic_state3::NAME.as_ptr());
        }
        if supports_mesh_shader {
            device_extensions.push(ash::ext::mesh_shader::NAME.as_ptr());
        }

        let mut features13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true);

        // scalar_block_layout: every struct reached through a
        // buffer-device-address pointer (`FrameUniforms`, `InstanceData`,
        // `MeshletInstance`, ...) is compiled with Slang's scalar/tightly-packed
        // layout (see `compile_shaders_with_capabilities`'s `glsl_force_scalar_layout`),
        // which back-to-back `float3` fields need — otherwise SPIR-V validation
        // rejects them for "improperly straddling" a 16-byte vector boundary.
        // descriptor_binding_partially_bound: required by the bindless
        // descriptor set layout's PARTIALLY_BOUND binding flags
        // (`BindlessDescriptors::create_layout`) — `descriptor_indexing`
        // alone is a separate, unrelated feature bit and does not imply it.
        // runtime_descriptor_array: `geometry.slang`'s `Texture2D gTextures[]`/
        // `SamplerState gSamplers[]` are unbounded arrays, which SPIR-V's
        // RuntimeDescriptorArray capability (and this feature) gate.
        // shader_sampled_image_array_non_uniform_indexing: required for
        // `NonUniformResourceIndex`-wrapped indices into those same arrays
        // (both binding 0's SAMPLED_IMAGE and binding 3's SAMPLER type).
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .buffer_device_address(true)
            .descriptor_indexing(true)
            .descriptor_binding_partially_bound(true)
            .runtime_descriptor_array(true)
            .shader_sampled_image_array_non_uniform_indexing(true)
            .scalar_block_layout(true);

        // shader_draw_parameters backs SPIR-V's DrawParameters capability,
        // which Slang's HLSL-style SV_VertexID codegen requires even for the
        // tonemap pass's non-indexed fullscreen-triangle draw (it subtracts
        // gl_BaseVertex to give SV_VertexID zero-based semantics) —
        // core-mandatory in Vulkan 1.2+ but not implied by anything else
        // enabled here, so it must be requested explicitly.
        let mut features11 =
            vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);

        // multi_draw_indirect lets Renderer::render batch every distinct
        // StaticMesh drawn this frame into a single indirect draw call with
        // one DrawIndexedIndirectCommand per mesh. draw_indirect_first_instance
        // is required as soon as any of those DrawIndexedIndirectCommands has
        // a nonzero firstInstance (every group after the first one drawn) —
        // without it, VUID-VkDrawIndexedIndirectCommand-firstInstance-00554
        // forbids nonzero firstInstance outright, and `vertexMain`'s
        // `SV_StartInstanceLocation`-based absolute instance indexing (see
        // `geometry.slang`) depends on the driver actually honoring it.
        let features = vk::PhysicalDeviceFeatures::default()
            .multi_draw_indirect(true)
            .draw_indirect_first_instance(true);

        let mut eds3_features = vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT::default()
            .extended_dynamic_state3_rasterization_samples(true);

        // task_shader/amplification is left off for v1 — the meshlet path
        // draws one workgroup per meshlet directly via cmd_draw_mesh_tasks,
        // with no task-shader culling stage yet.
        let mut mesh_shader_features =
            vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true);

        let mut descriptor_buffer_features =
            vk::PhysicalDeviceDescriptorBufferFeaturesEXT::default().descriptor_buffer(true);

        let mut maintenance5_features =
            vk::PhysicalDeviceMaintenance5FeaturesKHR::default().maintenance5(true);

        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_create_info))
            .enabled_extension_names(&device_extensions)
            .enabled_features(&features)
            .push_next(&mut features11)
            .push_next(&mut features12)
            .push_next(&mut features13)
            .push_next(&mut descriptor_buffer_features)
            .push_next(&mut maintenance5_features);
        if supports_eds3 {
            create_info = create_info.push_next(&mut eds3_features);
        }
        if supports_mesh_shader {
            create_info = create_info.push_next(&mut mesh_shader_features);
        }

        let device = unsafe { instance.create_device(physical_device, &create_info, None) }
            .map_err(DeviceError::DeviceCreation)?;
        Ok((device, supports_eds3, supports_mesh_shader))
    }

    fn create_command_objects(
        device: &ash::Device,
        graphics_queue_family: u32,
    ) -> Result<(vk::CommandPool, Vec<vk::CommandBuffer>), DeviceError> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(graphics_queue_family);
        let command_pool = unsafe { device.create_command_pool(&pool_info, None) }
            .map_err(DeviceError::CommandSubmission)?;

        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(MAX_FRAMES_IN_FLIGHT as u32);
        let command_buffers = unsafe { device.allocate_command_buffers(&alloc_info) }
            .map_err(DeviceError::CommandSubmission)?;

        Ok((command_pool, command_buffers))
    }

    /// Records and submits a dynamic-rendering pass that clears `frame`'s
    /// swapchain image, signaling `frame.render_finished` and
    /// `frame.in_flight_fence` so the swapchain's next acquire can proceed.
    pub fn draw_clear_frame(
        &mut self,
        frame: &AcquiredFrame,
        extent: vk::Extent2D,
    ) -> Result<(), DeviceError> {
        self.bindless.tick_retirements(&self.allocator);

        let command_buffer = self.command_buffers[frame.frame_index];

        unsafe {
            self.device
                .reset_command_buffer(command_buffer, vk::CommandBufferResetFlags::empty())
                .map_err(DeviceError::CommandSubmission)?;

            let begin_info = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            self.device
                .begin_command_buffer(command_buffer, &begin_info)
                .map_err(DeviceError::CommandSubmission)?;

            let to_attachment = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .src_access_mask(vk::AccessFlags2::empty())
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .image(frame.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_attachment)),
            );

            let color_attachment = vk::RenderingAttachmentInfo::default()
                .image_view(frame.image_view)
                .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .clear_value(vk::ClearValue {
                    color: vk::ClearColorValue { float32: CLEAR_COLOR },
                });
            let rendering_info = vk::RenderingInfo::default()
                .render_area(vk::Rect2D {
                    offset: vk::Offset2D { x: 0, y: 0 },
                    extent,
                })
                .layer_count(1)
                .color_attachments(std::slice::from_ref(&color_attachment));
            self.device.cmd_begin_rendering(command_buffer, &rendering_info);
            self.device.cmd_end_rendering(command_buffer);

            let to_present = vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::BOTTOM_OF_PIPE)
                .dst_access_mask(vk::AccessFlags2::empty())
                .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                .image(frame.image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            self.device.cmd_pipeline_barrier2(
                command_buffer,
                &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_present)),
            );

            self.device
                .end_command_buffer(command_buffer)
                .map_err(DeviceError::CommandSubmission)?;
        }

        self.submit_frame(command_buffer, frame)
    }
}

/// Creates a buffer and, if `props.initial_data` is non-empty, uploads it
/// (directly for host-visible memory, via a one-shot staging copy for
/// device-local memory). Free function so `VulkanDevice::new` can populate
/// `GpuContext`'s buffers before `Self` exists to call the trait method on.
/// Returns `[VALIDATION_LAYER_NAME]` if the layer is actually installed
/// (debug builds only), otherwise an empty list. Checking availability
/// avoids failing `create_instance` outright on machines without the
/// Vulkan SDK's validation layer installed.
#[cfg(debug_assertions)]
fn validation_layer_names(entry: &ash::Entry) -> Vec<*const std::ffi::c_char> {
    let available_layers = match unsafe { entry.enumerate_instance_layer_properties() } {
        Ok(layers) => layers,
        Err(err) => {
            log::warn!("failed to enumerate Vulkan instance layers: {err:?}");
            return Vec::new();
        }
    };

    let is_available = available_layers
        .iter()
        .any(|layer| layer.layer_name_as_c_str() == Ok(VALIDATION_LAYER_NAME));

    if is_available {
        vec![VALIDATION_LAYER_NAME.as_ptr()]
    } else {
        log::warn!(
            "{} not found; Vulkan validation logging is disabled (install the Vulkan SDK to enable it)",
            VALIDATION_LAYER_NAME.to_string_lossy()
        );
        Vec::new()
    }
}

#[cfg(not(debug_assertions))]
fn validation_layer_names(_entry: &ash::Entry) -> Vec<*const std::ffi::c_char> {
    Vec::new()
}

/// Routes `VK_EXT_debug_utils` messages (validation layer output, among
/// other things) through the `log` crate at a severity matching Vulkan's.
#[cfg(debug_assertions)]
unsafe extern "system" fn vulkan_debug_callback(
    message_severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    message_types: vk::DebugUtilsMessageTypeFlagsEXT,
    callback_data: *const vk::DebugUtilsMessengerCallbackDataEXT,
    _user_data: *mut std::ffi::c_void,
) -> vk::Bool32 {
    const TARGET: &str = "vulkan_validation";

    let message = if callback_data.is_null() || unsafe { *callback_data }.p_message.is_null() {
        std::borrow::Cow::Borrowed("<no message>")
    } else {
        unsafe { std::ffi::CStr::from_ptr((*callback_data).p_message) }.to_string_lossy()
    };

    match message_severity {
        vk::DebugUtilsMessageSeverityFlagsEXT::ERROR => {
            log::error!(target: TARGET, "[{message_types:?}] {message}")
        }
        vk::DebugUtilsMessageSeverityFlagsEXT::WARNING => {
            log::warn!(target: TARGET, "[{message_types:?}] {message}")
        }
        vk::DebugUtilsMessageSeverityFlagsEXT::INFO => {
            log::info!(target: TARGET, "[{message_types:?}] {message}")
        }
        _ => log::debug!(target: TARGET, "[{message_types:?}] {message}"),
    }

    vk::FALSE
}

/// Creates a `VkDebugUtilsMessengerEXT` that logs validation/general/
/// performance messages via `vulkan_debug_callback`. Returns `None` (without
/// erroring) if creation fails, since debug logging is a diagnostic aid, not
/// something that should block startup.
#[cfg(debug_assertions)]
fn create_debug_messenger(
    entry: &ash::Entry,
    instance: &ash::Instance,
) -> Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)> {
    let loader = ash::ext::debug_utils::Instance::new(entry, instance);

    let create_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING
                | vk::DebugUtilsMessageSeverityFlagsEXT::INFO,
        )
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(vulkan_debug_callback));

    match unsafe { loader.create_debug_utils_messenger(&create_info, None) } {
        Ok(messenger) => Some((loader, messenger)),
        Err(err) => {
            log::warn!("failed to create Vulkan debug messenger: {err:?}");
            None
        }
    }
}

#[cfg(not(debug_assertions))]
fn create_debug_messenger(
    _entry: &ash::Entry,
    _instance: &ash::Instance,
) -> Option<(ash::ext::debug_utils::Instance, vk::DebugUtilsMessengerEXT)> {
    None
}

fn create_buffer_raw(
    allocator: &vk_mem::Allocator,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    buffers: &mut Pool<BufferRecord, BufferTag>,
    props: &BufferProps,
) -> Result<BufferHandle, DeviceError> {
    let buffer_info = vk::BufferCreateInfo::default()
        .size(props.size_bytes as vk::DeviceSize)
        .usage(crate::device::buffer_usage_flags(props.usage))
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let alloc_info = crate::device::memory_location_alloc_info(props.location);

    let (buffer, allocation) = unsafe { allocator.create_buffer(&buffer_info, &alloc_info) }
        .map_err(DeviceError::ResourceAllocation)?;
    let allocation_info = allocator.get_allocation_info(&allocation);

    if !props.initial_data.is_empty() {
        assert!(
            props.initial_data.len() <= props.size_bytes,
            "initial_data ({} bytes) exceeds buffer size ({} bytes)",
            props.initial_data.len(),
            props.size_bytes
        );
        if !allocation_info.mapped_data.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    props.initial_data.as_ptr(),
                    allocation_info.mapped_data as *mut u8,
                    props.initial_data.len(),
                );
            }
        } else {
            upload_via_staging_raw(allocator, device, command_pool, graphics_queue, buffer, props.initial_data)?;
        }
    }

    let record = BufferRecord {
        debug_name: props.debug_name.to_string(),
        size_bytes: props.size_bytes,
        native: BufferImpl(buffer, allocation, allocation_info),
    };
    Ok(buffers.insert(record))
}

/// Copies `data` into `dst` via a one-shot staging buffer and command
/// buffer, blocking until the transfer completes. Used by `create_buffer_raw`
/// when `initial_data` targets a device-local (non-host-visible) buffer.
fn upload_via_staging_raw(
    allocator: &vk_mem::Allocator,
    device: &ash::Device,
    command_pool: vk::CommandPool,
    graphics_queue: vk::Queue,
    dst: vk::Buffer,
    data: &[u8],
) -> Result<(), DeviceError> {
    let staging_info = vk::BufferCreateInfo::default()
        .size(data.len() as vk::DeviceSize)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let staging_alloc_info = vk_mem::AllocationCreateInfo {
        usage: vk_mem::MemoryUsage::AutoPreferHost,
        flags: vk_mem::AllocationCreateFlags::MAPPED
            | vk_mem::AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE,
        ..Default::default()
    };
    let (staging_buffer, mut staging_allocation) =
        unsafe { allocator.create_buffer(&staging_info, &staging_alloc_info) }
            .map_err(DeviceError::ResourceAllocation)?;

    let mapped_ptr = allocator.get_allocation_info(&staging_allocation).mapped_data as *mut u8;
    debug_assert!(!mapped_ptr.is_null(), "staging allocation was not mapped");
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), mapped_ptr, data.len()) };

    let alloc_info = vk::CommandBufferAllocateInfo::default()
        .command_pool(command_pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let result = unsafe {
        let command_buffer = device
            .allocate_command_buffers(&alloc_info)
            .map_err(DeviceError::CommandSubmission)?[0];

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        device
            .begin_command_buffer(command_buffer, &begin_info)
            .map_err(DeviceError::CommandSubmission)?;

        let region = vk::BufferCopy::default().size(data.len() as vk::DeviceSize);
        device.cmd_copy_buffer(command_buffer, staging_buffer, dst, std::slice::from_ref(&region));

        device
            .end_command_buffer(command_buffer)
            .map_err(DeviceError::CommandSubmission)?;

        let submit_info =
            vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command_buffer));
        let submit_result = device
            .queue_submit(graphics_queue, std::slice::from_ref(&submit_info), vk::Fence::null())
            .and_then(|()| device.queue_wait_idle(graphics_queue))
            .map_err(DeviceError::CommandSubmission);

        device.free_command_buffers(command_pool, std::slice::from_ref(&command_buffer));
        submit_result
    };

    unsafe { allocator.destroy_buffer(staging_buffer, &mut staging_allocation) };
    result
}

impl GPUDevice for VulkanDevice {
    fn create_buffer(&mut self, props: &BufferProps) -> Result<BufferHandle, DeviceError> {
        create_buffer_raw(
            &self.allocator,
            &self.device,
            self.command_pool,
            self.graphics_queue,
            &mut self.buffers,
            props,
        )
    }

    fn destroy_buffer(&mut self, handle: BufferHandle) {
        let Some(record) = self.buffers.remove(handle) else {
            log::warn!("destroy_buffer called with unknown or stale {handle:?}");
            return;
        };
        let BufferImpl(buffer, mut allocation, _) = record.native;
        unsafe { self.allocator.destroy_buffer(buffer, &mut allocation) };
    }

    fn buffer_pool(&self) -> &Pool<BufferRecord, BufferTag> {
        &self.buffers
    }

    fn create_image(&mut self, props: &ImageProps) -> Result<ImageHandle, DeviceError> {
        let image_info = vk::ImageCreateInfo::default()
            .flags(if props.cube_compatible {
                vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                vk::ImageCreateFlags::empty()
            })
            .image_type(vk::ImageType::TYPE_2D)
            .format(props.format)
            .extent(vk::Extent3D { width: props.width, height: props.height, depth: 1 })
            .mip_levels(1)
            .array_layers(props.array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(props.usage | vk::ImageUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let alloc_info =
            vk_mem::AllocationCreateInfo { usage: vk_mem::MemoryUsage::AutoPreferDevice, ..Default::default() };

        let (image, allocation) = unsafe { self.allocator.create_image(&image_info, &alloc_info) }
            .map_err(DeviceError::ResourceAllocation)?;

        let record = ImageRecord {
            debug_name: props.debug_name.to_string(),
            array_layers: props.array_layers,
            native: ImageImpl(image, allocation),
        };
        Ok(self.images.insert(record))
    }

    fn destroy_image(&mut self, handle: ImageHandle) {
        let Some(record) = self.images.remove(handle) else {
            log::warn!("destroy_image called with unknown or stale {handle:?}");
            return;
        };
        let ImageImpl(image, mut allocation) = record.native;
        unsafe { self.allocator.destroy_image(image, &mut allocation) };
    }

    fn image_pool(&self) -> &Pool<ImageRecord, ImageTag> {
        &self.images
    }

    fn create_image_view(&mut self, props: &ImageViewProps) -> Result<ImageViewHandle, DeviceError> {
        debug_assert!(
            props.kind == ImageViewKind::Sampled,
            "create_image_view is the sampled-image-view entry point; use create_storage_image_view for storage views"
        );
        let image_record = self.images.get(props.image).ok_or(DeviceError::InvalidArgument)?;
        let ImageImpl(image, _) = image_record.native;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(props.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { self.device.create_image_view(&view_info, None) }
            .map_err(DeviceError::PipelineCreation)?;

        let record = ImageViewRecord {
            debug_name: props.debug_name.to_string(),
            native: ImageViewImpl(view, vk::ImageViewType::TYPE_2D),
        };
        Ok(self
            .image_views
            .insert(&self.bindless, record, view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL))
    }

    fn destroy_image_view(&mut self, handle: ImageViewHandle) {
        let Some(record) = self.image_views.remove(&self.bindless, handle) else {
            log::warn!("destroy_image_view called with unknown or stale {handle:?}");
            return;
        };
        let ImageViewImpl(view, _) = record.native;
        unsafe { self.device.destroy_image_view(view, None) };
    }

    fn image_view_pool(&self) -> &BindlessImagePool<ImageViewTag> {
        &self.image_views
    }

    fn create_storage_image_view(
        &mut self,
        props: &ImageViewProps,
    ) -> Result<StorageImageViewHandle, DeviceError> {
        debug_assert!(
            props.kind == ImageViewKind::Storage,
            "create_storage_image_view is the storage-image-view entry point; use create_image_view for sampled views"
        );
        let image_record = self.images.get(props.image).ok_or(DeviceError::InvalidArgument)?;
        let ImageImpl(image, _) = image_record.native;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(props.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = unsafe { self.device.create_image_view(&view_info, None) }
            .map_err(DeviceError::PipelineCreation)?;

        let record = ImageViewRecord {
            debug_name: props.debug_name.to_string(),
            native: ImageViewImpl(view, vk::ImageViewType::TYPE_2D),
        };
        Ok(self
            .storage_image_views
            .insert(&self.bindless, record, view, vk::ImageLayout::GENERAL))
    }

    fn destroy_storage_image_view(&mut self, handle: StorageImageViewHandle) {
        let Some(record) = self.storage_image_views.remove(&self.bindless, handle) else {
            log::warn!("destroy_storage_image_view called with unknown or stale {handle:?}");
            return;
        };
        let ImageViewImpl(view, _) = record.native;
        unsafe { self.device.destroy_image_view(view, None) };
    }

    fn storage_image_view_pool(&self) -> &BindlessImagePool<StorageImageViewTag> {
        &self.storage_image_views
    }

    fn create_cube_image_view(&mut self, props: &ImageViewProps) -> Result<CubeImageViewHandle, DeviceError> {
        let image_record = self.images.get(props.image).ok_or(DeviceError::InvalidArgument)?;
        let ImageImpl(image, _) = image_record.native;
        let layer_count = image_record.array_layers;

        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::CUBE)
            .format(props.format)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count,
            });
        let view = unsafe { self.device.create_image_view(&view_info, None) }
            .map_err(DeviceError::PipelineCreation)?;

        let record = ImageViewRecord {
            debug_name: props.debug_name.to_string(),
            native: ImageViewImpl(view, vk::ImageViewType::CUBE),
        };
        Ok(self
            .cube_image_views
            .insert(&self.bindless, record, view, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL))
    }

    fn destroy_cube_image_view(&mut self, handle: CubeImageViewHandle) {
        let Some(record) = self.cube_image_views.remove(&self.bindless, handle) else {
            log::warn!("destroy_cube_image_view called with unknown or stale {handle:?}");
            return;
        };
        let ImageViewImpl(view, _) = record.native;
        unsafe { self.device.destroy_image_view(view, None) };
    }

    fn cube_image_view_pool(&self) -> &BindlessImagePool<CubeImageViewTag> {
        &self.cube_image_views
    }

    fn create_sampler(&mut self, info: &vk::SamplerCreateInfo) -> Result<SamplerHandle, DeviceError> {
        let sampler = unsafe { self.device.create_sampler(info, None) }
            .map_err(DeviceError::ResourceAllocation)?;
        Ok(self.samplers.insert(&self.bindless, sampler))
    }

    fn destroy_sampler(&mut self, handle: SamplerHandle) {
        let Some(sampler) = self.samplers.remove(&self.bindless, handle) else {
            log::warn!("destroy_sampler called with unknown or stale {handle:?}");
            return;
        };
        unsafe { self.device.destroy_sampler(sampler, None) };
    }

    fn sampler_pool(&self) -> &BindlessSamplerPool<SamplerTag> {
        &self.samplers
    }

    fn create_comparison_sampler(&mut self, info: &vk::SamplerCreateInfo) -> Result<ComparisonSamplerHandle, DeviceError> {
        let sampler = unsafe { self.device.create_sampler(info, None) }
            .map_err(DeviceError::ResourceAllocation)?;
        Ok(self.comparison_samplers.insert(&self.bindless, sampler))
    }

    fn destroy_comparison_sampler(&mut self, handle: ComparisonSamplerHandle) {
        let Some(sampler) = self.comparison_samplers.remove(&self.bindless, handle) else {
            log::warn!("destroy_comparison_sampler called with unknown or stale {handle:?}");
            return;
        };
        unsafe { self.device.destroy_sampler(sampler, None) };
    }

    fn comparison_sampler_pool(&self) -> &BindlessSamplerPool<ComparisonSamplerTag> {
        &self.comparison_samplers
    }

    fn submit(&mut self, command_buffers: &[CommandBuffer]) -> Result<(), DeviceError> {
        todo!()
    }

    fn wait_idle(&mut self) -> Result<(), DeviceError> {
        unsafe { self.device.device_wait_idle().map_err(DeviceError::CommandSubmission) }
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        self.wait_idle().ok();

        let vertex_buffer = self.gpu_context.vertex_buffer;
        let index_buffer = self.gpu_context.index_buffer;
        let meshlet_buffer = self.gpu_context.meshlet_buffer;
        let meshlet_vertex_buffer = self.gpu_context.meshlet_vertex_buffer;
        let meshlet_triangle_buffer = self.gpu_context.meshlet_triangle_buffer;
        self.destroy_buffer(vertex_buffer);
        self.destroy_buffer(index_buffer);
        self.destroy_buffer(meshlet_buffer);
        self.destroy_buffer(meshlet_vertex_buffer);
        self.destroy_buffer(meshlet_triangle_buffer);

        if self.buffers.live_count() > 0 {
            log::warn!("{} buffer(s) leaked at shutdown", self.buffers.live_count());
            for (h, r) in self.buffers.iter_live() {
                log::warn!("  {h:?} \"{}\" ({} bytes)", r.debug_name, r.size_bytes);
            }
        }

        // Unlike `self.buffers` above, live entries here aren't leaks: images/
        // views/samplers registered via `register_texture`/`create_sampler`
        // are meant to live for the app's lifetime, so shutdown just tears
        // them all down. Collected into `Vec`s first since each `destroy_*`
        // call needs `&mut self` (it resets the resource's bindless slot),
        // which can't happen while `iter_live()` still borrows the pool. Must
        // run before `self.bindless.destroy` below, since resetting a slot
        // writes into the bindless descriptor buffer that call frees.
        for handle in self.image_views.iter_live().map(|(h, _)| h).collect::<Vec<_>>() {
            self.destroy_image_view(handle);
        }
        for handle in self
            .storage_image_views
            .iter_live()
            .map(|(h, _)| h)
            .collect::<Vec<_>>()
        {
            self.destroy_storage_image_view(handle);
        }
        for handle in self.cube_image_views.iter_live().map(|(h, _)| h).collect::<Vec<_>>() {
            self.destroy_cube_image_view(handle);
        }
        for handle in self.samplers.iter_live().map(|(h, _)| h).collect::<Vec<_>>() {
            self.destroy_sampler(handle);
        }
        for handle in self
            .comparison_samplers
            .iter_live()
            .map(|(h, _)| h)
            .collect::<Vec<_>>()
        {
            self.destroy_comparison_sampler(handle);
        }
        for handle in self.images.iter_live().map(|(h, _)| h).collect::<Vec<_>>() {
            self.destroy_image(handle);
        }

        // Must run before the allocator is torn down below, and while
        // `self.device` is still valid.
        self.bindless.destroy(&self.device, &self.allocator);

        unsafe {
            // Must run before `destroy_device`: VMA retains freed
            // VkDeviceMemory blocks for reuse and only actually frees them
            // when the allocator itself is torn down, so destroying the
            // allocator after the device would free memory against an
            // already-destroyed VkDevice.
            std::mem::ManuallyDrop::drop(&mut self.allocator);

            self.device.destroy_command_pool(self.command_pool, None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.device.destroy_device(None);

            if let Some((loader, messenger)) = self.debug_messenger.take() {
                loader.destroy_debug_utils_messenger(messenger, None);
            }
            self.instance.destroy_instance(None);

            log::info!("Destroyed all vulkan / vma objects!");
        }
    }
}
