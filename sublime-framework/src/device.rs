use crate::DeviceError;

/// Maps a logical buffer usage to the Vulkan usage flags `VulkanDevice::create_buffer`
/// needs, mirroring the hardcoded flags `renderer.rs`'s `GpuBuffer` used to pass directly.
pub(crate) fn buffer_usage_flags(usage: BufferUsage) -> ash::vk::BufferUsageFlags {
    let base = match usage {
        // SHADER_DEVICE_ADDRESS: the mesh-shader path (`meshlet.slang`) reads
        // the shared vertex buffer through a raw `Vertex*` BDA pointer rather
        // than fixed-function vertex input, the same convention `geometry.slang`
        // already uses for `FrameUniforms`/`Material`.
        BufferUsage::Vertex => {
            ash::vk::BufferUsageFlags::VERTEX_BUFFER
                | ash::vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        }
        BufferUsage::Index => ash::vk::BufferUsageFlags::INDEX_BUFFER,
        BufferUsage::Uniform => ash::vk::BufferUsageFlags::UNIFORM_BUFFER,
        // SHADER_DEVICE_ADDRESS: the three meshlet buffers (`GpuContext`) are
        // read via BDA pointers from `meshlet.slang`, not descriptor bindings.
        BufferUsage::Storage => {
            ash::vk::BufferUsageFlags::STORAGE_BUFFER
                | ash::vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
        }
        BufferUsage::Staging => ash::vk::BufferUsageFlags::TRANSFER_SRC,
        BufferUsage::Indirect => ash::vk::BufferUsageFlags::INDIRECT_BUFFER,
    };
    // Every buffer can also serve as a transfer destination, so growable
    // buffers (see `GpuContext`) can be repopulated via a staging copy.
    base | ash::vk::BufferUsageFlags::TRANSFER_DST
}

/// Maps a logical memory location to VMA allocation flags. `HostVisible` and
/// `HostVisibleCoherent` both request a persistently mapped, host-writable
/// allocation; VMA-managed host-visible memory on discrete GPUs is coherent
/// in practice, so the two are not distinguished further here.
pub(crate) fn memory_location_alloc_info(location: MemoryLocation) -> vk_mem::AllocationCreateInfo {
    match location {
        MemoryLocation::DeviceLocal => vk_mem::AllocationCreateInfo {
            usage: vk_mem::MemoryUsage::AutoPreferDevice,
            ..Default::default()
        },
        MemoryLocation::HostVisible | MemoryLocation::HostVisibleCoherent => {
            vk_mem::AllocationCreateInfo {
                usage: vk_mem::MemoryUsage::AutoPreferDevice,
                flags: vk_mem::AllocationCreateFlags::MAPPED
                    | vk_mem::AllocationCreateFlags::HOST_ACCESS_SEQUENTIAL_WRITE,
                ..Default::default()
            }
        }
    }
}

pub struct BufferTag;
pub struct ImageTag;
pub struct ImageViewTag;
pub struct StorageImageViewTag;
pub struct PipelineTag;

pub type ImageHandle = crate::object_pool::Handle<ImageTag>;
pub type BufferHandle = crate::object_pool::Handle<BufferTag>;
pub type ImageViewHandle = crate::object_pool::Handle<ImageViewTag>;
pub type StorageImageViewHandle = crate::object_pool::Handle<StorageImageViewTag>;
pub type PipelineHandle = crate::object_pool::Handle<PipelineTag>;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BufferUsage {
    Vertex,
    Index,
    Uniform,
    Storage,
    Staging,
    Indirect,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MemoryLocation {
    DeviceLocal,
    HostVisible,
    HostVisibleCoherent,
}

pub struct BufferProps<'a> {
    pub size_bytes: usize,
    pub usage: BufferUsage,
    pub location: MemoryLocation,
    pub initial_data: &'a [u8],
    pub debug_name: &'a str,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ImageViewKind {
    Sampled,
    Storage,
}

pub struct ImageViewProps<'a> {
    pub image: ImageHandle,      // assume ImageHandle exists alongside these
    pub format: ash::vk::Format, // your existing format enum
    pub kind: ImageViewKind,
    pub debug_name: &'a str,
}

pub struct BufferImpl(
    pub(crate) ash::vk::Buffer,
    pub(crate) vk_mem::Allocation,
    pub(crate) vk_mem::AllocationInfo,
);
pub struct BufferRecord {
    pub debug_name: String,
    pub size_bytes: usize,
    pub native: BufferImpl, // e.g. (vk::Buffer, vk_mem::Allocation)
}

pub struct ImageViewImpl(ash::vk::ImageView, ash::vk::ImageViewType);
pub struct ImageViewRecord {
    pub debug_name: String,
    pub native: ImageViewImpl,
}

pub trait GPUDevice {
    // Buffers
    fn create_buffer(&mut self, props: &BufferProps) -> Result<BufferHandle, DeviceError>;
    fn destroy_buffer(&mut self, handle: BufferHandle);
    fn buffer_pool(&self) -> &crate::object_pool::Pool<BufferRecord, BufferTag>;

    // Sampled image views
    fn create_image_view(&mut self, props: &ImageViewProps)
    -> Result<ImageViewHandle, DeviceError>;
    fn destroy_image_view(&mut self, handle: ImageViewHandle);
    fn image_view_pool(&self) -> &crate::object_pool::Pool<ImageViewRecord, ImageViewTag>;

    // Storage image views — same record shape, distinct pool/tag, so a
    // StorageImageViewHandle can never be passed to destroy_image_view or
    // vice versa; the compiler rejects it before it ever reaches a driver call.
    fn create_storage_image_view(
        &mut self,
        props: &ImageViewProps,
    ) -> Result<StorageImageViewHandle, DeviceError>;
    fn destroy_storage_image_view(&mut self, handle: StorageImageViewHandle);
    fn storage_image_view_pool(
        &self,
    ) -> &crate::object_pool::Pool<ImageViewRecord, StorageImageViewTag>;

    // Coarse per-frame operations — still infrequent relative to draw calls.
    fn submit(&mut self, command_buffers: &[ash::vk::CommandBuffer]) -> Result<(), DeviceError>;
    fn wait_idle(&mut self) -> Result<(), DeviceError>;
}
