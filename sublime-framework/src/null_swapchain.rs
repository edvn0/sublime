use ash::vk;

use crate::{
    DeviceError,
    swapchain::{AcquireOutcome, AcquiredFrame, MAX_FRAMES_IN_FLIGHT, PresentOutcome, Swapchain},
};

pub struct NullSwapchain {
    extent: vk::Extent2D,
    format: vk::Format,
    image_count: u32,
    next_image: u32,
    current_frame: usize,
}

impl NullSwapchain {
    pub fn new(extent: vk::Extent2D, format: vk::Format, image_count: u32) -> Self {
        Self {
            extent,
            format,
            image_count,
            next_image: 0,
            current_frame: 0,
        }
    }
}

impl Swapchain for NullSwapchain {
    fn acquire_next_image(&mut self) -> Result<AcquireOutcome, DeviceError> {
        let image_index = self.next_image;
        self.next_image = (self.next_image + 1) % self.image_count;

        Ok(AcquireOutcome::Acquired(AcquiredFrame {
            image_index,
            suboptimal: false,
            image: vk::Image::null(),
            image_view: vk::ImageView::null(),
            frame_index: self.current_frame,
            image_available: vk::Semaphore::null(),
            render_finished: vk::Semaphore::null(),
            in_flight_fence: vk::Fence::null(),
        }))
    }

    fn present(&mut self, _frame: &AcquiredFrame) -> Result<PresentOutcome, DeviceError> {
        self.current_frame = (self.current_frame + 1) % MAX_FRAMES_IN_FLIGHT;
        Ok(PresentOutcome::Optimal)
    }

    fn recreate(&mut self, extent: vk::Extent2D) -> Result<(), DeviceError> {
        self.extent = extent;
        Ok(())
    }

    fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    fn format(&self) -> vk::Format {
        self.format
    }

    fn image_count(&self) -> u32 {
        self.image_count
    }
}
