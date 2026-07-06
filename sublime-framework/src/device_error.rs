use core::fmt;

#[derive(Debug)]
pub enum DeviceError {
    InstanceCreation(ash::vk::Result),
    NoSuitablePhysicalDevice,
    DeviceCreation(ash::vk::Result),
    SurfaceCreation(ash::vk::Result),
    AllocatorCreation(ash::vk::Result),
    SwapchainCreation(ash::vk::Result),
    CommandSubmission(ash::vk::Result),
    OutOfMemory,
    InvalidArgument,
    ShaderCompilation(String),
    PipelineCreation(ash::vk::Result),
    ResourceAllocation(ash::vk::Result),
}

impl fmt::Display for DeviceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
