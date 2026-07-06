use ash::vk;

use crate::{
    DeviceError,
    swapchain::{AcquireOutcome, AcquiredFrame, MAX_FRAMES_IN_FLIGHT, PresentOutcome, Swapchain},
};

pub struct VulkanSwapchain {
    device: ash::Device,
    surface_loader: ash::khr::surface::Instance,
    surface: vk::SurfaceKHR,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,

    swapchain_loader: ash::khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    format: vk::Format,
    color_space: vk::ColorSpaceKHR,
    present_mode: vk::PresentModeKHR,
    extent: vk::Extent2D,

    image_views: Vec<vk::ImageView>,
    image_available: Vec<vk::Semaphore>,
    render_finished: Vec<vk::Semaphore>,
    in_flight: Vec<vk::Fence>,
    current_frame: usize,
}

impl VulkanSwapchain {
    pub(crate) fn new(
        instance: &ash::Instance,
        device: &ash::Device,
        surface_loader: &ash::khr::surface::Instance,
        surface: vk::SurfaceKHR,
        physical_device: vk::PhysicalDevice,
        queue: vk::Queue,
        extent: vk::Extent2D,
    ) -> Result<Self, DeviceError> {
        let swapchain_loader = ash::khr::swapchain::Device::new(instance, device);

        let (format, color_space) =
            Self::choose_surface_format(surface_loader, physical_device, surface)?;
        let present_mode = Self::choose_present_mode(surface_loader, physical_device, surface)?;
        let capabilities = unsafe {
            surface_loader.get_physical_device_surface_capabilities(physical_device, surface)
        }
        .map_err(DeviceError::SwapchainCreation)?;

        let extent = Self::choose_extent(&capabilities, extent);
        let image_count = Self::choose_image_count(&capabilities);
        let image_usage = Self::choose_image_usage(&capabilities);

        let (swapchain, images) = Self::create_swapchain_khr(
            &swapchain_loader,
            surface,
            &capabilities,
            format,
            color_space,
            present_mode,
            extent,
            image_count,
            image_usage,
            vk::SwapchainKHR::null(),
        )?;

        let image_views = Self::create_image_views(device, &images, format)?;
        let (image_available, render_finished, in_flight) =
            Self::create_sync_objects(device, images.len())?;

        Ok(Self {
            device: device.clone(),
            surface_loader: surface_loader.clone(),
            surface,
            physical_device,
            queue,
            swapchain_loader,
            swapchain,
            images,
            format,
            color_space,
            present_mode,
            extent,
            image_views,
            image_available,
            render_finished,
            in_flight,
            current_frame: 0,
        })
    }

    fn choose_surface_format(
        surface_loader: &ash::khr::surface::Instance,
        physical_device: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
    ) -> Result<(vk::Format, vk::ColorSpaceKHR), DeviceError> {
        let formats =
            unsafe { surface_loader.get_physical_device_surface_formats(physical_device, surface) }
                .map_err(DeviceError::SwapchainCreation)?;

        let chosen = formats
            .iter()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_SRGB
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| formats.first())
            .ok_or(DeviceError::SwapchainCreation(vk::Result::ERROR_UNKNOWN))?;

        Ok((chosen.format, chosen.color_space))
    }

    fn choose_present_mode(
        surface_loader: &ash::khr::surface::Instance,
        physical_device: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
    ) -> Result<vk::PresentModeKHR, DeviceError> {
        let present_modes = unsafe {
            surface_loader.get_physical_device_surface_present_modes(physical_device, surface)
        }
        .map_err(DeviceError::SwapchainCreation)?;

        Ok(if present_modes.contains(&vk::PresentModeKHR::MAILBOX) {
            vk::PresentModeKHR::MAILBOX
        } else {
            vk::PresentModeKHR::FIFO
        })
    }

    fn choose_extent(
        capabilities: &vk::SurfaceCapabilitiesKHR,
        requested_extent: vk::Extent2D,
    ) -> vk::Extent2D {
        if capabilities.current_extent.width != u32::MAX {
            capabilities.current_extent
        } else {
            vk::Extent2D {
                width: requested_extent.width.clamp(
                    capabilities.min_image_extent.width,
                    capabilities.max_image_extent.width,
                ),
                height: requested_extent.height.clamp(
                    capabilities.min_image_extent.height,
                    capabilities.max_image_extent.height,
                ),
            }
        }
    }

    fn choose_image_count(capabilities: &vk::SurfaceCapabilitiesKHR) -> u32 {
        const ACTUAL_MINIMUM: u32 = 6;
        let desired = ACTUAL_MINIMUM.max(capabilities.min_image_count + 1);
        if capabilities.max_image_count > 0 {
            desired.min(capabilities.max_image_count)
        } else {
            desired
        }
    }

    /// Adds `TRANSFER_SRC` to the swapchain images' usage flags when the
    /// surface supports it, so `Renderer`'s screenshot capture can
    /// `cmd_copy_image_to_buffer` straight from a presentable image. Desktop
    /// drivers always support this; gating on `supported_usage_flags` avoids
    /// swapchain creation failing on a hypothetical surface that doesn't.
    fn choose_image_usage(capabilities: &vk::SurfaceCapabilitiesKHR) -> vk::ImageUsageFlags {
        let mut usage = vk::ImageUsageFlags::COLOR_ATTACHMENT;
        if capabilities
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        } else {
            log::warn!("swapchain surface doesn't support TRANSFER_SRC; screen capture will be unavailable");
        }
        usage
    }

    #[allow(clippy::too_many_arguments)]
    fn create_swapchain_khr(
        swapchain_loader: &ash::khr::swapchain::Device,
        surface: vk::SurfaceKHR,
        capabilities: &vk::SurfaceCapabilitiesKHR,
        format: vk::Format,
        color_space: vk::ColorSpaceKHR,
        present_mode: vk::PresentModeKHR,
        extent: vk::Extent2D,
        image_count: u32,
        image_usage: vk::ImageUsageFlags,
        old_swapchain: vk::SwapchainKHR,
    ) -> Result<(vk::SwapchainKHR, Vec<vk::Image>), DeviceError> {
        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(format)
            .image_color_space(color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(image_usage)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(capabilities.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_swapchain);

        let swapchain = unsafe { swapchain_loader.create_swapchain(&create_info, None) }
            .map_err(DeviceError::SwapchainCreation)?;
        let images = unsafe { swapchain_loader.get_swapchain_images(swapchain) }
            .map_err(DeviceError::SwapchainCreation)?;

        Ok((swapchain, images))
    }

    fn create_image_views(
        device: &ash::Device,
        images: &[vk::Image],
        format: vk::Format,
    ) -> Result<Vec<vk::ImageView>, DeviceError> {
        images
            .iter()
            .map(|&image| {
                let create_info = vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    });
                unsafe { device.create_image_view(&create_info, None) }
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(DeviceError::SwapchainCreation)
    }

    fn create_sync_objects(
        device: &ash::Device,
        image_count: usize,
    ) -> Result<(Vec<vk::Semaphore>, Vec<vk::Semaphore>, Vec<vk::Fence>), DeviceError> {
        let semaphore_info = vk::SemaphoreCreateInfo::default();
        let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);

        let image_available = (0..MAX_FRAMES_IN_FLIGHT)
            .map(|_| unsafe { device.create_semaphore(&semaphore_info, None) })
            .collect::<Result<Vec<_>, _>>()
            .map_err(DeviceError::SwapchainCreation)?;

        let render_finished = (0..image_count)
            .map(|_| unsafe { device.create_semaphore(&semaphore_info, None) })
            .collect::<Result<Vec<_>, _>>()
            .map_err(DeviceError::SwapchainCreation)?;

        let in_flight = (0..MAX_FRAMES_IN_FLIGHT)
            .map(|_| unsafe { device.create_fence(&fence_info, None) })
            .collect::<Result<Vec<_>, _>>()
            .map_err(DeviceError::SwapchainCreation)?;

        Ok((image_available, render_finished, in_flight))
    }

    fn destroy_swapchain_resources(&mut self) {
        unsafe {
            for &semaphore in &self.render_finished {
                self.device.destroy_semaphore(semaphore, None);
            }
            for &image_view in &self.image_views {
                self.device.destroy_image_view(image_view, None);
            }
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
        }
        self.render_finished.clear();
        self.image_views.clear();
        self.images.clear();
    }
}

impl Swapchain for VulkanSwapchain {
    fn acquire_next_image(&mut self) -> Result<AcquireOutcome, DeviceError> {
        unsafe {
            self.device
                .wait_for_fences(&[self.in_flight[self.current_frame]], true, u64::MAX)
                .map_err(DeviceError::SwapchainCreation)?;
        }

        let result = unsafe {
            self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available[self.current_frame],
                vk::Fence::null(),
            )
        };

        let (image_index, suboptimal) = match result {
            Ok(value) => value,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => return Ok(AcquireOutcome::OutOfDate),
            Err(err) => return Err(DeviceError::SwapchainCreation(err)),
        };

        unsafe {
            self.device
                .reset_fences(&[self.in_flight[self.current_frame]])
                .map_err(DeviceError::SwapchainCreation)?;
        }

        Ok(AcquireOutcome::Acquired(AcquiredFrame {
            image_index,
            suboptimal,
            image: self.images[image_index as usize],
            image_view: self.image_views[image_index as usize],
            frame_index: self.current_frame,
            image_available: self.image_available[self.current_frame],
            render_finished: self.render_finished[image_index as usize],
            in_flight_fence: self.in_flight[self.current_frame],
        }))
    }

    fn present(&mut self, frame: &AcquiredFrame) -> Result<PresentOutcome, DeviceError> {
        let wait_semaphores = [frame.render_finished];
        let swapchains = [self.swapchain];
        let image_indices = [frame.image_index];

        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(&wait_semaphores)
            .swapchains(&swapchains)
            .image_indices(&image_indices);

        let result = unsafe {
            self.swapchain_loader
                .queue_present(self.queue, &present_info)
        };

        self.current_frame = (self.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;

        match result {
            Ok(false) => Ok(PresentOutcome::Optimal),
            Ok(true) => Ok(PresentOutcome::Suboptimal),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Ok(PresentOutcome::OutOfDate),
            Err(err) => Err(DeviceError::SwapchainCreation(err)),
        }
    }

    fn recreate(&mut self, extent: vk::Extent2D) -> Result<(), DeviceError> {
        log::info!("Recreating the swapchain at size {}x{}", extent.width, extent.height);
        unsafe {
            self.device
                .device_wait_idle()
                .map_err(DeviceError::SwapchainCreation)?;
        }

        let capabilities = unsafe {
            self.surface_loader
                .get_physical_device_surface_capabilities(self.physical_device, self.surface)
        }
        .map_err(DeviceError::SwapchainCreation)?;

        let new_extent = Self::choose_extent(&capabilities, extent);
        let image_count = Self::choose_image_count(&capabilities);
        let image_usage = Self::choose_image_usage(&capabilities);
        let old_swapchain = self.swapchain;

        let (swapchain, images) = Self::create_swapchain_khr(
            &self.swapchain_loader,
            self.surface,
            &capabilities,
            self.format,
            self.color_space,
            self.present_mode,
            new_extent,
            image_count,
            image_usage,
            old_swapchain,
        )?;

        self.destroy_swapchain_resources();

        let render_finished = (0..images.len())
            .map(|_| unsafe {
                self.device
                    .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(DeviceError::SwapchainCreation)?;
        let image_views = Self::create_image_views(&self.device, &images, self.format)?;

        self.swapchain = swapchain;
        self.images = images;
        self.image_views = image_views;
        self.render_finished = render_finished;
        self.extent = new_extent;

        log::info!("Swapchain successfully created");
        Ok(())
    }

    fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    fn format(&self) -> vk::Format {
        self.format
    }

    fn image_count(&self) -> u32 {
        self.images.len() as u32
    }
}

impl Drop for VulkanSwapchain {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().ok();
            for &semaphore in &self.image_available {
                self.device.destroy_semaphore(semaphore, None);
            }
            for &fence in &self.in_flight {
                self.device.destroy_fence(fence, None);
            }
        }
        self.destroy_swapchain_resources();
    }
}
