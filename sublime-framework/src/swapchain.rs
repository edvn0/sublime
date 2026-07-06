use ash::vk;

use crate::DeviceError;

pub const MAX_FRAMES_IN_FLIGHT: usize = 3;

pub struct AcquiredFrame {
    pub image_index: u32,
    pub suboptimal: bool,
    pub image: vk::Image,
    pub image_view: vk::ImageView,
    pub frame_index: usize,
    pub image_available: vk::Semaphore,
    pub render_finished: vk::Semaphore,
    pub in_flight_fence: vk::Fence,
}

pub enum AcquireOutcome {
    Acquired(AcquiredFrame),
    OutOfDate,
}

pub enum PresentOutcome {
    Optimal,
    Suboptimal,
    OutOfDate,
}

pub trait Swapchain {
    fn acquire_next_image(&mut self) -> Result<AcquireOutcome, DeviceError>;
    fn present(&mut self, frame: &AcquiredFrame) -> Result<PresentOutcome, DeviceError>;
    fn recreate(&mut self, extent: vk::Extent2D) -> Result<(), DeviceError>;
    fn extent(&self) -> vk::Extent2D;
    fn format(&self) -> vk::Format;
    fn image_count(&self) -> u32;
}
