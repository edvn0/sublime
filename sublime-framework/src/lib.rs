mod bindless;
mod camera;
mod device;
mod device_error;
mod gpu_context;
mod material;
mod mesh;
mod null_swapchain;
mod object_pool;
mod renderer;
mod replay;
mod scene;
mod signal;
mod swapchain;
mod texture;
mod vertex;
mod vk_device;
mod vk_swapchain;

pub use device_error::DeviceError;
pub use object_pool::*;

pub use bindless::{
    BindlessBinding, BindlessCapacities, BindlessDescriptors, BindlessImageBinding,
    BindlessImagePool, BindlessSamplerBinding, BindlessSamplerPool,
};
pub use camera::Camera;
pub use device::GPUDevice;
pub use gpu_context::GpuContext;
pub use material::{
    AlphaMode, DEFAULT_AO_INDEX, DEFAULT_BASE_COLOR_INDEX, DEFAULT_EMISSIVE_INDEX,
    DEFAULT_MATERIAL_INDEX, DEFAULT_METALLIC_ROUGHNESS_INDEX, DEFAULT_NORMAL_INDEX, Material,
    SHADOW_FLAG_CASTS, SHADOW_FLAG_RECEIVES,
};
pub use mesh::{
    Aabb, CAPSULE_INDEX_COUNT, CAPSULE_VERTEX_COUNT, CUBE_INDEX_COUNT, CUBE_VERTEX_COUNT,
    MESHLET_CONE_WEIGHT, MESHLET_MAX_TRIANGLES, MESHLET_MAX_VERTICES, MeshletDescriptor,
    MeshletMesh, MeshletStaticMesh, SPHERE_INDEX_COUNT, SPHERE_VERTEX_COUNT, StaticMesh,
    build_meshlets, capsule, cube, sphere,
};
pub use renderer::{CapturedFrame, Renderer};
pub use replay::{ReplayError, parse_replay_script};
pub use scene::{MaterialOverride, Mesh, MeshletDraw, Scene, Transform};
pub use signal::{Key, Modifiers, Signal, SignalMapper};
pub use swapchain::{
    AcquireOutcome, AcquiredFrame, MAX_FRAMES_IN_FLIGHT, PresentOutcome, Swapchain,
};
pub use texture::{black, bumpy_normal, checkerboard, flat_normal, leaf, white};
pub use vertex::{InstanceData, Vertex};

pub use null_swapchain::NullSwapchain;
pub use vk_device::VulkanDevice;
pub use vk_swapchain::VulkanSwapchain;
