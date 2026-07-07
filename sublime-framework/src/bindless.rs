use ash::vk;
use vk_mem::Alloc;

use crate::DeviceError;
use crate::device::{
    ComparisonSamplerHandle, ComparisonSamplerTag, CubeImageViewHandle, CubeImageViewTag,
    ImageViewHandle, ImageViewRecord, ImageViewTag, MemoryLocation, SamplerHandle, SamplerTag,
    StorageImageViewHandle, StorageImageViewTag, memory_location_alloc_info,
};
use crate::object_pool::{Handle, Pool};

/// Per-binding descriptor-array capacities for the bindless descriptor
/// buffer. Sized generously up front (image bindings default to 100,000
/// slots, sampler bindings to a few hundred) so normal `Pool` growth never
/// touches the descriptor buffer — only a hard-cap overflow triggers
/// `BindlessDescriptors::ensure_capacity`.
#[derive(Clone, Copy)]
pub struct BindlessCapacities {
    pub sampled_images_2d: u32,
    pub storage_images: u32,
    pub sampled_images_cube: u32,
    pub samplers: u32,
    pub comparison_samplers: u32,
}

const DEFAULT_IMAGE_CAPACITY: u32 = 100_000;
const DEFAULT_SAMPLER_CAPACITY: u32 = 256;

impl Default for BindlessCapacities {
    fn default() -> Self {
        Self {
            sampled_images_2d: DEFAULT_IMAGE_CAPACITY,
            storage_images: DEFAULT_IMAGE_CAPACITY,
            sampled_images_cube: DEFAULT_IMAGE_CAPACITY,
            samplers: DEFAULT_SAMPLER_CAPACITY,
            comparison_samplers: DEFAULT_SAMPLER_CAPACITY,
        }
    }
}

impl BindlessCapacities {
    fn get(&self, binding: BindlessBinding) -> u32 {
        match binding {
            BindlessBinding::SampledImage2D => self.sampled_images_2d,
            BindlessBinding::StorageImage => self.storage_images,
            BindlessBinding::SampledImageCube => self.sampled_images_cube,
            BindlessBinding::Sampler => self.samplers,
            BindlessBinding::ComparisonSampler => self.comparison_samplers,
        }
    }
}

/// Set-0 bindless binding indices. `Texture2D[]`/`TextureCube[]` and
/// `SamplerState[]`/`SamplerComparisonState[]` are distinct Slang/HLSL
/// resource types, so each gets its own binding even where the underlying
/// `vk::DescriptorType` is shared (see the spec's binding-table notes).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BindlessBinding {
    SampledImage2D = 0,
    StorageImage = 1,
    SampledImageCube = 2,
    Sampler = 3,
    ComparisonSampler = 4,
}

impl BindlessBinding {
    const ALL: [BindlessBinding; 5] = [
        BindlessBinding::SampledImage2D,
        BindlessBinding::StorageImage,
        BindlessBinding::SampledImageCube,
        BindlessBinding::Sampler,
        BindlessBinding::ComparisonSampler,
    ];

    fn descriptor_type(self) -> vk::DescriptorType {
        match self {
            BindlessBinding::SampledImage2D | BindlessBinding::SampledImageCube => {
                vk::DescriptorType::SAMPLED_IMAGE
            }
            BindlessBinding::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
            BindlessBinding::Sampler | BindlessBinding::ComparisonSampler => {
                vk::DescriptorType::SAMPLER
            }
        }
    }
}

/// One descriptor-buffer allocation backing all five bindings at a given
/// capacity. `ensure_capacity` allocates a new `Generation` and retires the
/// old one for `MAX_FRAMES_IN_FLIGHT` frames rather than mutating this one
/// in place, so in-flight command buffers referencing the old buffer address
/// stay valid.
struct Generation {
    buffer: vk::Buffer,
    allocation: vk_mem::Allocation,
    device_address: vk::DeviceAddress,
    mapped_data: *mut u8,
    capacities: BindlessCapacities,
    // Byte offset of each binding's descriptor array within `buffer`, from
    // `get_descriptor_set_layout_binding_offset`.
    binding_offsets: [vk::DeviceSize; 5],
    // `None` while live; set to `MAX_FRAMES_IN_FLIGHT` when superseded by a
    // grown generation, decremented once per frame by `tick_retirements`
    // until it reaches zero and the buffer is actually destroyed.
    frames_until_free: Option<u8>,
}

/// One default resource per binding kind, owned directly by
/// `BindlessDescriptors` and never reachable via a real pool handle — every
/// live-or-not descriptor slot across all five bindings points at one of
/// these until a real resource is written over it.
struct DefaultImage {
    image: vk::Image,
    allocation: vk_mem::Allocation,
    view: vk::ImageView,
}

struct DefaultResources {
    sampled_image_2d: DefaultImage,
    storage_image: DefaultImage,
    sampled_image_cube: DefaultImage,
    sampler: vk::Sampler,
    comparison_sampler: vk::Sampler,
}

impl DefaultResources {
    /// `command_pool`/`queue` back a one-shot command buffer used to seed
    /// each default image's pixel data and transition it out of `UNDEFINED`
    /// — the same one-shot convention `upload_via_staging_raw` (`vk_device.rs`)
    /// uses for buffers, generalized here for images.
    fn new(
        device: &ash::Device,
        allocator: &vk_mem::Allocator,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
    ) -> Result<Self, DeviceError> {
        const WHITE_PIXEL: [u8; 4] = [255, 255, 255, 255];
        let mut cube_pixels = Vec::with_capacity(WHITE_PIXEL.len() * 6);
        for _ in 0..6 {
            cube_pixels.extend_from_slice(&WHITE_PIXEL);
        }

        let sampled_image_2d = create_default_image(
            device,
            allocator,
            command_pool,
            queue,
            DEFAULT_IMAGE_FORMAT,
            1,
            vk::ImageCreateFlags::empty(),
            vk::ImageViewType::TYPE_2D,
            vk::ImageUsageFlags::SAMPLED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            Some(&WHITE_PIXEL),
        )?;

        // No seed data: a storage image's contents are only ever written by
        // shaders, so it just needs a valid `GENERAL`-layout slot to point
        // at, not any particular pixel value.
        let storage_image = create_default_image(
            device,
            allocator,
            command_pool,
            queue,
            DEFAULT_IMAGE_FORMAT,
            1,
            vk::ImageCreateFlags::empty(),
            vk::ImageViewType::TYPE_2D,
            vk::ImageUsageFlags::STORAGE,
            vk::ImageLayout::GENERAL,
            None,
        )?;

        let sampled_image_cube = create_default_image(
            device,
            allocator,
            command_pool,
            queue,
            DEFAULT_IMAGE_FORMAT,
            6,
            vk::ImageCreateFlags::CUBE_COMPATIBLE,
            vk::ImageViewType::CUBE,
            vk::ImageUsageFlags::SAMPLED,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            Some(&cube_pixels),
        )?;

        let sampler = create_default_sampler(device)?;
        let comparison_sampler = create_default_comparison_sampler(device)?;

        Ok(Self {
            sampled_image_2d,
            storage_image,
            sampled_image_cube,
            sampler,
            comparison_sampler,
        })
    }

    fn destroy(&mut self, device: &ash::Device, allocator: &vk_mem::Allocator) {
        for image in [
            &mut self.sampled_image_2d,
            &mut self.storage_image,
            &mut self.sampled_image_cube,
        ] {
            unsafe {
                device.destroy_image_view(image.view, None);
                allocator.destroy_image(image.image, &mut image.allocation);
            }
        }
        unsafe {
            device.destroy_sampler(self.sampler, None);
            device.destroy_sampler(self.comparison_sampler, None);
        }
    }
}

/// Format for all three default images. Nothing in this repo declares a
/// storage-image format yet (see spec point 5); this is a sane general-
/// purpose choice shared with the sampled defaults, not a match against a
/// real shader declaration.
pub(crate) const DEFAULT_IMAGE_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

fn create_default_image(
    device: &ash::Device,
    allocator: &vk_mem::Allocator,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    format: vk::Format,
    array_layers: u32,
    create_flags: vk::ImageCreateFlags,
    view_type: vk::ImageViewType,
    usage: vk::ImageUsageFlags,
    final_layout: vk::ImageLayout,
    pixel_data: Option<&[u8]>,
) -> Result<DefaultImage, DeviceError> {
    let image_info = vk::ImageCreateInfo::default()
        .flags(create_flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        })
        .mip_levels(1)
        .array_layers(array_layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage | vk::ImageUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE)
        .initial_layout(vk::ImageLayout::UNDEFINED);

    let alloc_info = vk_mem::AllocationCreateInfo {
        usage: vk_mem::MemoryUsage::AutoPreferDevice,
        ..Default::default()
    };
    let (image, allocation) = unsafe { allocator.create_image(&image_info, &alloc_info) }
        .map_err(DeviceError::ResourceAllocation)?;

    let subresource_range = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: array_layers,
    };
    let view_info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(view_type)
        .format(format)
        .subresource_range(subresource_range);
    let view = unsafe { device.create_image_view(&view_info, None) }
        .map_err(DeviceError::PipelineCreation)?;

    transition_and_seed_image(
        device,
        allocator,
        command_pool,
        queue,
        image,
        vk::Extent3D {
            width: 1,
            height: 1,
            depth: 1,
        },
        subresource_range,
        final_layout,
        pixel_data,
    )?;

    Ok(DefaultImage {
        image,
        allocation,
        view,
    })
}

/// Runs a one-shot command buffer that copies `pixel_data` (if any) into
/// `image` via a staging buffer, then transitions it from `UNDEFINED` to
/// `final_layout` — default bindless slots need a specific layout, not just
/// data, unlike `upload_via_staging_raw`'s buffers. `pub(crate)` since
/// `VulkanDevice::register_texture` (`vk_device.rs`) reuses this for
/// arbitrary-size textures rather than duplicating the staging/barrier
/// dance for a second image size.
pub(crate) fn transition_and_seed_image(
    device: &ash::Device,
    allocator: &vk_mem::Allocator,
    command_pool: vk::CommandPool,
    queue: vk::Queue,
    image: vk::Image,
    extent: vk::Extent3D,
    subresource_range: vk::ImageSubresourceRange,
    final_layout: vk::ImageLayout,
    pixel_data: Option<&[u8]>,
) -> Result<(), DeviceError> {
    let staging = match pixel_data {
        Some(data) => Some(create_staging_buffer(allocator, data)?),
        None => None,
    };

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

        let to_transfer_dst = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
            .src_access_mask(vk::AccessFlags2::empty())
            .dst_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .image(image)
            .subresource_range(subresource_range);
        device.cmd_pipeline_barrier2(
            command_buffer,
            &vk::DependencyInfo::default()
                .image_memory_barriers(std::slice::from_ref(&to_transfer_dst)),
        );

        if let Some((staging_buffer, _)) = &staging {
            let region = vk::BufferImageCopy::default()
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: subresource_range.aspect_mask,
                    mip_level: 0,
                    base_array_layer: subresource_range.base_array_layer,
                    layer_count: subresource_range.layer_count,
                })
                .image_extent(extent);
            device.cmd_copy_buffer_to_image(
                command_buffer,
                *staging_buffer,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&region),
            );
        }

        let to_final = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE)
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(final_layout)
            .image(image)
            .subresource_range(subresource_range);
        device.cmd_pipeline_barrier2(
            command_buffer,
            &vk::DependencyInfo::default().image_memory_barriers(std::slice::from_ref(&to_final)),
        );

        device
            .end_command_buffer(command_buffer)
            .map_err(DeviceError::CommandSubmission)?;

        let submit_info =
            vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&command_buffer));
        let submit_result = device
            .queue_submit(queue, std::slice::from_ref(&submit_info), vk::Fence::null())
            .and_then(|()| device.queue_wait_idle(queue))
            .map_err(DeviceError::CommandSubmission);

        device.free_command_buffers(command_pool, std::slice::from_ref(&command_buffer));
        submit_result
    };

    if let Some((staging_buffer, mut staging_allocation)) = staging {
        unsafe { allocator.destroy_buffer(staging_buffer, &mut staging_allocation) };
    }

    result
}

fn create_staging_buffer(
    allocator: &vk_mem::Allocator,
    data: &[u8],
) -> Result<(vk::Buffer, vk_mem::Allocation), DeviceError> {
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
    let (buffer, allocation) =
        unsafe { allocator.create_buffer(&staging_info, &staging_alloc_info) }
            .map_err(DeviceError::ResourceAllocation)?;
    let mapped = allocator.get_allocation_info(&allocation).mapped_data as *mut u8;
    debug_assert!(!mapped.is_null(), "staging allocation was not mapped");
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), mapped, data.len()) };
    Ok((buffer, allocation))
}

fn create_default_sampler(device: &ash::Device) -> Result<vk::Sampler, DeviceError> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::REPEAT)
        .address_mode_v(vk::SamplerAddressMode::REPEAT)
        .address_mode_w(vk::SamplerAddressMode::REPEAT);
    unsafe { device.create_sampler(&info, None) }.map_err(DeviceError::ResourceAllocation)
}

/// `compare_enable(true)` is the whole point of this sampler existing
/// separately from `create_default_sampler` — a filtering-mode sampler read
/// through the comparison-sampler binding is its own failure mode (wrong PCF
/// results), not just "wrong image" (spec point 5).
fn create_default_comparison_sampler(device: &ash::Device) -> Result<vk::Sampler, DeviceError> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(vk::Filter::LINEAR)
        .min_filter(vk::Filter::LINEAR)
        .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .compare_enable(true)
        .compare_op(vk::CompareOp::LESS_OR_EQUAL);
    unsafe { device.create_sampler(&info, None) }.map_err(DeviceError::ResourceAllocation)
}

/// Per-binding descriptor byte sizes, queried once from
/// `VkPhysicalDeviceDescriptorBufferPropertiesEXT` — needed to compute
/// write offsets into a `Generation`'s buffer and to size the scratch buffer
/// `vkGetDescriptorEXT` writes into.
struct DescriptorSizes {
    sampled_image: usize,
    storage_image: usize,
    sampler: usize,
}

impl DescriptorSizes {
    fn size_of(&self, binding: BindlessBinding) -> usize {
        match binding {
            BindlessBinding::SampledImage2D | BindlessBinding::SampledImageCube => {
                self.sampled_image
            }
            BindlessBinding::StorageImage => self.storage_image,
            BindlessBinding::Sampler | BindlessBinding::ComparisonSampler => self.sampler,
        }
    }
}

fn query_descriptor_sizes(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> (DescriptorSizes, vk::DeviceSize) {
    let mut props = vk::PhysicalDeviceDescriptorBufferPropertiesEXT::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

    (
        DescriptorSizes {
            sampled_image: props.sampled_image_descriptor_size,
            storage_image: props.storage_image_descriptor_size,
            sampler: props.sampler_descriptor_size,
        },
        props.descriptor_buffer_offset_alignment,
    )
}

fn align_up(value: vk::DeviceSize, alignment: vk::DeviceSize) -> vk::DeviceSize {
    if alignment == 0 {
        value
    } else {
        (value + alignment - 1) / alignment * alignment
    }
}

fn create_generation(
    device: &ash::Device,
    allocator: &vk_mem::Allocator,
    descriptor_buffer_device: &ash::ext::descriptor_buffer::Device,
    layout: vk::DescriptorSetLayout,
    capacities: BindlessCapacities,
    offset_alignment: vk::DeviceSize,
) -> Result<Generation, DeviceError> {
    let unaligned_size = unsafe { descriptor_buffer_device.get_descriptor_set_layout_size(layout) };
    let size = align_up(unaligned_size, offset_alignment);

    let buffer_info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(
            vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
        )
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let alloc_info = memory_location_alloc_info(MemoryLocation::HostVisible);

    let (buffer, allocation) = unsafe { allocator.create_buffer(&buffer_info, &alloc_info) }
        .map_err(DeviceError::ResourceAllocation)?;

    let allocation_info = allocator.get_allocation_info(&allocation);
    // Point 8 of the spec: a `vkGetDescriptorEXT` + memcpy write with no
    // explicit flush relies on the allocation actually being coherent, not
    // just host-visible — fail loudly rather than silently corrupting writes
    // on a driver/memory-type combination that isn't.
    let memory_type = unsafe { allocator.get_memory_properties() }.memory_types
        [allocation_info.memory_type as usize];
    if !memory_type
        .property_flags
        .contains(vk::MemoryPropertyFlags::HOST_COHERENT)
    {
        return Err(DeviceError::ResourceAllocation(
            vk::Result::ERROR_MEMORY_MAP_FAILED,
        ));
    }

    let device_address = unsafe {
        device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer))
    };

    let mapped_data = allocation_info.mapped_data as *mut u8;
    debug_assert!(
        !mapped_data.is_null(),
        "descriptor buffer allocation was not mapped"
    );

    let mut binding_offsets = [0 as vk::DeviceSize; 5];
    for &binding in &BindlessBinding::ALL {
        binding_offsets[binding as usize] = unsafe {
            descriptor_buffer_device
                .get_descriptor_set_layout_binding_offset(layout, binding as u32)
        };
    }

    Ok(Generation {
        buffer,
        allocation,
        device_address,
        mapped_data,
        capacities,
        binding_offsets,
        frames_until_free: None,
    })
}

pub struct BindlessDescriptors {
    layout: vk::DescriptorSetLayout,
    descriptor_buffer_device: ash::ext::descriptor_buffer::Device,
    descriptor_sizes: DescriptorSizes,
    offset_alignment: vk::DeviceSize,
    defaults: DefaultResources,
    generation: Generation,
    retiring: Vec<Generation>,
}

impl BindlessDescriptors {
    /// `command_pool`/`queue` are used only during construction, to run the
    /// one-shot command buffer that seeds the default images — not stored,
    /// since every other bindless operation after this either writes
    /// directly into the mapped descriptor buffer or is recorded by the
    /// caller's own command buffer (`bind`).
    pub fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        physical_device: vk::PhysicalDevice,
        allocator: &vk_mem::Allocator,
        command_pool: vk::CommandPool,
        queue: vk::Queue,
        capacities: BindlessCapacities,
    ) -> Result<Self, DeviceError> {
        let layout = Self::create_layout(device, &capacities)?;
        let descriptor_buffer_device = ash::ext::descriptor_buffer::Device::new(instance, device);
        let (descriptor_sizes, offset_alignment) =
            query_descriptor_sizes(instance, physical_device);

        let defaults = DefaultResources::new(device, allocator, command_pool, queue)?;
        let generation = create_generation(
            device,
            allocator,
            &descriptor_buffer_device,
            layout,
            capacities,
            offset_alignment,
        )?;

        let bindless = Self {
            layout,
            descriptor_buffer_device,
            descriptor_sizes,
            offset_alignment,
            defaults,
            generation,
            retiring: Vec::new(),
        };
        bindless.fill_generation_with_defaults(&bindless.generation);

        Ok(bindless)
    }

    fn create_layout(
        device: &ash::Device,
        capacities: &BindlessCapacities,
    ) -> Result<vk::DescriptorSetLayout, DeviceError> {
        let bindings = BindlessBinding::ALL
            .iter()
            .map(|&binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding as u32)
                    .descriptor_type(binding.descriptor_type())
                    .descriptor_count(capacities.get(binding))
                    .stage_flags(vk::ShaderStageFlags::ALL)
            })
            .collect::<Vec<_>>();

        let binding_flags = vec![vk::DescriptorBindingFlags::PARTIALLY_BOUND; bindings.len()];
        let mut flags_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);

        let create_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&bindings)
            .flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT)
            .push_next(&mut flags_info);

        unsafe { device.create_descriptor_set_layout(&create_info, None) }
            .map_err(DeviceError::ResourceAllocation)
    }

    /// Pre-fills every slot in every binding of `generation` with the
    /// matching default resource — required before any real resource write
    /// lands, for both the initial generation and any later grown one (spec
    /// point 5).
    fn fill_generation_with_defaults(&self, generation: &Generation) {
        for &binding in &BindlessBinding::ALL {
            for index in 0..generation.capacities.get(binding) {
                self.write_default(generation, binding, index);
            }
        }
    }

    fn write_default(&self, generation: &Generation, binding: BindlessBinding, index: u32) {
        match binding {
            BindlessBinding::SampledImage2D => {
                let image_info = vk::DescriptorImageInfo::default()
                    .image_view(self.defaults.sampled_image_2d.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                self.write_descriptor_bytes(
                    generation,
                    binding,
                    index,
                    vk::DescriptorDataEXT {
                        p_sampled_image: &image_info,
                    },
                );
            }
            BindlessBinding::StorageImage => {
                let image_info = vk::DescriptorImageInfo::default()
                    .image_view(self.defaults.storage_image.view)
                    .image_layout(vk::ImageLayout::GENERAL);
                self.write_descriptor_bytes(
                    generation,
                    binding,
                    index,
                    vk::DescriptorDataEXT {
                        p_storage_image: &image_info,
                    },
                );
            }
            BindlessBinding::SampledImageCube => {
                let image_info = vk::DescriptorImageInfo::default()
                    .image_view(self.defaults.sampled_image_cube.view)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
                self.write_descriptor_bytes(
                    generation,
                    binding,
                    index,
                    vk::DescriptorDataEXT {
                        p_sampled_image: &image_info,
                    },
                );
            }
            BindlessBinding::Sampler => {
                let sampler = self.defaults.sampler;
                self.write_descriptor_bytes(
                    generation,
                    binding,
                    index,
                    vk::DescriptorDataEXT {
                        p_sampler: &sampler,
                    },
                );
            }
            BindlessBinding::ComparisonSampler => {
                let sampler = self.defaults.comparison_sampler;
                self.write_descriptor_bytes(
                    generation,
                    binding,
                    index,
                    vk::DescriptorDataEXT {
                        p_sampler: &sampler,
                    },
                );
            }
        }
    }

    /// Fetches `binding`'s descriptor bytes for the given data via
    /// `vkGetDescriptorEXT` into a scratch buffer, then memcpys them into
    /// `generation`'s mapped descriptor buffer at `index`'s slot. The single
    /// low-level primitive every write — real or default — goes through.
    fn write_descriptor_bytes(
        &self,
        generation: &Generation,
        binding: BindlessBinding,
        index: u32,
        data: vk::DescriptorDataEXT,
    ) {
        let size = self.descriptor_sizes.size_of(binding);
        let mut bytes = vec![0u8; size];
        let mut info = vk::DescriptorGetInfoEXT::default().ty(binding.descriptor_type());
        info.data = data;
        unsafe {
            self.descriptor_buffer_device
                .get_descriptor(&info, &mut bytes)
        };

        let offset = generation.binding_offsets[binding as usize] as usize + index as usize * size;
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), generation.mapped_data.add(offset), size);
        }
    }

    pub fn layout(&self) -> vk::DescriptorSetLayout {
        self.layout
    }

    pub fn write_sampled_image_2d(
        &self,
        handle: ImageViewHandle,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) {
        let image_info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(layout);
        self.write_descriptor_bytes(
            &self.generation,
            BindlessBinding::SampledImage2D,
            handle.index(),
            vk::DescriptorDataEXT {
                p_sampled_image: &image_info,
            },
        );
    }

    pub fn write_storage_image(
        &self,
        handle: StorageImageViewHandle,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) {
        let image_info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(layout);
        self.write_descriptor_bytes(
            &self.generation,
            BindlessBinding::StorageImage,
            handle.index(),
            vk::DescriptorDataEXT {
                p_storage_image: &image_info,
            },
        );
    }

    pub fn write_sampled_image_cube(
        &self,
        handle: CubeImageViewHandle,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) {
        let image_info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(layout);
        self.write_descriptor_bytes(
            &self.generation,
            BindlessBinding::SampledImageCube,
            handle.index(),
            vk::DescriptorDataEXT {
                p_sampled_image: &image_info,
            },
        );
    }

    pub fn write_sampler(&self, handle: SamplerHandle, sampler: vk::Sampler) {
        self.write_descriptor_bytes(
            &self.generation,
            BindlessBinding::Sampler,
            handle.index(),
            vk::DescriptorDataEXT {
                p_sampler: &sampler,
            },
        );
    }

    pub fn write_comparison_sampler(&self, handle: ComparisonSamplerHandle, sampler: vk::Sampler) {
        self.write_descriptor_bytes(
            &self.generation,
            BindlessBinding::ComparisonSampler,
            handle.index(),
            vk::DescriptorDataEXT {
                p_sampler: &sampler,
            },
        );
    }

    // Reset variants reuse `write_default` rather than duplicating each
    // binding's default-resource lookup a second time — see spec point 5's
    // "pick one approach, be consistent across all five".
    pub fn reset_sampled_image_2d(&self, handle: ImageViewHandle) {
        self.write_default(
            &self.generation,
            BindlessBinding::SampledImage2D,
            handle.index(),
        );
    }

    pub fn reset_storage_image(&self, handle: StorageImageViewHandle) {
        self.write_default(
            &self.generation,
            BindlessBinding::StorageImage,
            handle.index(),
        );
    }

    pub fn reset_sampled_image_cube(&self, handle: CubeImageViewHandle) {
        self.write_default(
            &self.generation,
            BindlessBinding::SampledImageCube,
            handle.index(),
        );
    }

    pub fn reset_sampler(&self, handle: SamplerHandle) {
        self.write_default(&self.generation, BindlessBinding::Sampler, handle.index());
    }

    pub fn reset_comparison_sampler(&self, handle: ComparisonSamplerHandle) {
        self.write_default(
            &self.generation,
            BindlessBinding::ComparisonSampler,
            handle.index(),
        );
    }

    /// Binds set 0's descriptor buffer and offsets, replacing
    /// `cmd_bind_descriptor_sets` entirely for this set (spec point 9).
    /// `_device` is unused — `descriptor_buffer_device`'s function pointers
    /// were already loaded against it in `new` — but kept in the signature
    /// to match the spec's method list.
    pub fn bind(
        &self,
        _device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        pipeline_layout: vk::PipelineLayout,
        bind_point: vk::PipelineBindPoint,
        first_set: u32,
    ) {
        let binding_info = vk::DescriptorBufferBindingInfoEXT::default()
            .address(self.generation.device_address)
            .usage(
                vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                    | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
            );
        unsafe {
            self.descriptor_buffer_device
                .cmd_bind_descriptor_buffers(command_buffer, std::slice::from_ref(&binding_info));
            self.descriptor_buffer_device
                .cmd_set_descriptor_buffer_offsets(
                    command_buffer,
                    bind_point,
                    pipeline_layout,
                    first_set,
                    &[0],
                    &[0],
                );
        }
    }

    /// Grows every binding whose capacity `required` exceeds to
    /// `required.max(current)`, only if at least one binding actually
    /// overflows its current ceiling — expected to be effectively
    /// unreachable given `BindlessCapacities::default()`'s ceiling, per spec
    /// point 3.
    ///
    /// Because each binding's `descriptorCount` is immutable once its
    /// `vk::DescriptorSetLayout` is created, growing past the ceiling means
    /// creating a *new* layout, which is a different Vulkan object from the
    /// one `layout()` returned before this call. Any `vk::PipelineLayout`/
    /// `vk::Pipeline` already created against the old layout remains valid
    /// to use (destroying a `VkDescriptorSetLayout` after it backs a
    /// pipeline layout is legal), but pipelines created *after* this call
    /// must be built against the new `layout()` — mixing old-layout
    /// pipelines with this method's post-growth descriptor buffer at bind
    /// time is a pipeline-layout-compatibility violation. This is a real
    /// limitation the spec doesn't cover; it's acceptable only because this
    /// path should never fire in practice.
    pub fn ensure_capacity(
        &mut self,
        device: &ash::Device,
        allocator: &vk_mem::Allocator,
        required: BindlessCapacities,
    ) -> Result<(), DeviceError> {
        let current = self.generation.capacities;
        let overflowed = required.sampled_images_2d > current.sampled_images_2d
            || required.storage_images > current.storage_images
            || required.sampled_images_cube > current.sampled_images_cube
            || required.samplers > current.samplers
            || required.comparison_samplers > current.comparison_samplers;
        if !overflowed {
            return Ok(());
        }

        let grown = BindlessCapacities {
            sampled_images_2d: required.sampled_images_2d.max(current.sampled_images_2d),
            storage_images: required.storage_images.max(current.storage_images),
            sampled_images_cube: required
                .sampled_images_cube
                .max(current.sampled_images_cube),
            samplers: required.samplers.max(current.samplers),
            comparison_samplers: required
                .comparison_samplers
                .max(current.comparison_samplers),
        };

        let new_layout = Self::create_layout(device, &grown)?;
        let new_generation = create_generation(
            device,
            allocator,
            &self.descriptor_buffer_device,
            new_layout,
            grown,
            self.offset_alignment,
        )?;
        self.fill_generation_with_defaults(&new_generation);

        for &binding in &BindlessBinding::ALL {
            let size = self.descriptor_sizes.size_of(binding);
            let live_count = current.get(binding) as usize;
            let old_offset = self.generation.binding_offsets[binding as usize] as usize;
            let new_offset = new_generation.binding_offsets[binding as usize] as usize;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.generation.mapped_data.add(old_offset),
                    new_generation.mapped_data.add(new_offset),
                    live_count * size,
                );
            }
        }

        let old_layout = std::mem::replace(&mut self.layout, new_layout);
        let mut old_generation = std::mem::replace(&mut self.generation, new_generation);
        old_generation.frames_until_free = Some(crate::MAX_FRAMES_IN_FLIGHT as u8);
        self.retiring.push(old_generation);

        // Safe to destroy immediately even though pipelines created against
        // it may still be in use: a VkDescriptorSetLayout has no further
        // role once it has backed a VkPipelineLayout/VkPipeline.
        unsafe { device.destroy_descriptor_set_layout(old_layout, None) };

        Ok(())
    }

    /// Frees any retiring generation's descriptor buffer once it's been
    /// superseded for `MAX_FRAMES_IN_FLIGHT` frames, so no in-flight command
    /// buffer can still be reading through its now-stale device address.
    /// Call once per frame.
    pub fn tick_retirements(&mut self, allocator: &vk_mem::Allocator) {
        self.retiring.retain_mut(|generation| {
            let frames = generation
                .frames_until_free
                .as_mut()
                .expect("generation in the retirement queue must have frames_until_free set");
            if *frames == 0 {
                unsafe { allocator.destroy_buffer(generation.buffer, &mut generation.allocation) };
                false
            } else {
                *frames -= 1;
                true
            }
        });
    }

    /// Tears down everything owned by `self`: any not-yet-freed retiring
    /// generations, the live generation's descriptor buffer, the default
    /// resources, and the descriptor set layout. Must run while `device`/
    /// `allocator` are still valid, and before the allocator itself is torn
    /// down (mirrors `VulkanDevice::Drop`'s existing ordering constraint).
    pub fn destroy(&mut self, device: &ash::Device, allocator: &vk_mem::Allocator) {
        for generation in self.retiring.iter_mut() {
            unsafe { allocator.destroy_buffer(generation.buffer, &mut generation.allocation) };
        }
        self.retiring.clear();

        unsafe {
            allocator.destroy_buffer(self.generation.buffer, &mut self.generation.allocation)
        };
        self.defaults.destroy(device, allocator);
        unsafe { device.destroy_descriptor_set_layout(self.layout, None) };
    }
}

/// Tells `BindlessImagePool<Tag>` which binding — and which of
/// `BindlessDescriptors`' concrete write/reset methods — a given image-view
/// tag maps to, since those methods take distinct handle types rather than
/// one generic one.
pub trait BindlessImageBinding: Sized {
    fn write(
        bindless: &BindlessDescriptors,
        handle: Handle<Self>,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    );
    fn reset(bindless: &BindlessDescriptors, handle: Handle<Self>);
}

impl BindlessImageBinding for ImageViewTag {
    fn write(
        bindless: &BindlessDescriptors,
        handle: ImageViewHandle,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) {
        bindless.write_sampled_image_2d(handle, view, layout);
    }
    fn reset(bindless: &BindlessDescriptors, handle: ImageViewHandle) {
        bindless.reset_sampled_image_2d(handle);
    }
}

impl BindlessImageBinding for StorageImageViewTag {
    fn write(
        bindless: &BindlessDescriptors,
        handle: StorageImageViewHandle,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) {
        bindless.write_storage_image(handle, view, layout);
    }
    fn reset(bindless: &BindlessDescriptors, handle: StorageImageViewHandle) {
        bindless.reset_storage_image(handle);
    }
}

impl BindlessImageBinding for CubeImageViewTag {
    fn write(
        bindless: &BindlessDescriptors,
        handle: CubeImageViewHandle,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) {
        bindless.write_sampled_image_cube(handle, view, layout);
    }
    fn reset(bindless: &BindlessDescriptors, handle: CubeImageViewHandle) {
        bindless.reset_sampled_image_cube(handle);
    }
}

/// Wraps `Pool<ImageViewRecord, Tag>` so `insert`/`remove` are the only way
/// to mutate the pool, writing/resetting the matching bindless slot inline
/// as part of the same call — there is no code path that can add or remove
/// an image view without also updating its descriptor slot (spec point 6).
pub struct BindlessImagePool<Tag: BindlessImageBinding> {
    pool: Pool<ImageViewRecord, Tag>,
}

impl<Tag: BindlessImageBinding> BindlessImagePool<Tag> {
    pub fn new() -> Self {
        Self { pool: Pool::new() }
    }

    pub fn insert(
        &mut self,
        bindless: &BindlessDescriptors,
        record: ImageViewRecord,
        view: vk::ImageView,
        layout: vk::ImageLayout,
    ) -> Handle<Tag> {
        let handle = self.pool.insert(record);
        Tag::write(bindless, handle, view, layout);
        handle
    }

    pub fn remove(
        &mut self,
        bindless: &BindlessDescriptors,
        handle: Handle<Tag>,
    ) -> Option<ImageViewRecord> {
        let record = self.pool.remove(handle);
        if record.is_some() {
            Tag::reset(bindless, handle);
        }
        record
    }

    pub fn get(&self, handle: Handle<Tag>) -> Option<&ImageViewRecord> {
        self.pool.get(handle)
    }

    pub fn iter_live(&self) -> impl Iterator<Item = (Handle<Tag>, &ImageViewRecord)> {
        self.pool.iter_live()
    }

    pub fn live_count(&self) -> usize {
        self.pool.live_count()
    }
}

impl<Tag: BindlessImageBinding> Default for BindlessImagePool<Tag> {
    fn default() -> Self {
        Self::new()
    }
}

/// Same shape as `BindlessImageBinding`, for the two sampler bindings.
pub trait BindlessSamplerBinding: Sized {
    fn write(bindless: &BindlessDescriptors, handle: Handle<Self>, sampler: vk::Sampler);
    fn reset(bindless: &BindlessDescriptors, handle: Handle<Self>);
}

impl BindlessSamplerBinding for SamplerTag {
    fn write(bindless: &BindlessDescriptors, handle: SamplerHandle, sampler: vk::Sampler) {
        bindless.write_sampler(handle, sampler);
    }
    fn reset(bindless: &BindlessDescriptors, handle: SamplerHandle) {
        bindless.reset_sampler(handle);
    }
}

impl BindlessSamplerBinding for ComparisonSamplerTag {
    fn write(
        bindless: &BindlessDescriptors,
        handle: ComparisonSamplerHandle,
        sampler: vk::Sampler,
    ) {
        bindless.write_comparison_sampler(handle, sampler);
    }
    fn reset(bindless: &BindlessDescriptors, handle: ComparisonSamplerHandle) {
        bindless.reset_comparison_sampler(handle);
    }
}

/// Wraps `Pool<vk::Sampler, Tag>`, same shape and same structural-coupling
/// rationale as `BindlessImagePool`, for the two sampler bindings.
pub struct BindlessSamplerPool<Tag: BindlessSamplerBinding> {
    pool: Pool<vk::Sampler, Tag>,
}

impl<Tag: BindlessSamplerBinding> BindlessSamplerPool<Tag> {
    pub fn new() -> Self {
        Self { pool: Pool::new() }
    }

    pub fn insert(&mut self, bindless: &BindlessDescriptors, sampler: vk::Sampler) -> Handle<Tag> {
        let handle = self.pool.insert(sampler);
        Tag::write(bindless, handle, sampler);
        handle
    }

    pub fn remove(
        &mut self,
        bindless: &BindlessDescriptors,
        handle: Handle<Tag>,
    ) -> Option<vk::Sampler> {
        let sampler = self.pool.remove(handle);
        if sampler.is_some() {
            Tag::reset(bindless, handle);
        }
        sampler
    }

    pub fn get(&self, handle: Handle<Tag>) -> Option<&vk::Sampler> {
        self.pool.get(handle)
    }

    pub fn iter_live(&self) -> impl Iterator<Item = (Handle<Tag>, &vk::Sampler)> {
        self.pool.iter_live()
    }

    pub fn live_count(&self) -> usize {
        self.pool.live_count()
    }
}

impl<Tag: BindlessSamplerBinding> Default for BindlessSamplerPool<Tag> {
    fn default() -> Self {
        Self::new()
    }
}
