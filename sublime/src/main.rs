use glam::{Mat4, Vec3};
use std::path::PathBuf;
use std::sync::Arc;
use sublime_framework::{
    AcquireOutcome, AlphaMode, Camera, CapturedFrame, DEFAULT_MATERIAL_INDEX, GPUDevice, Key,
    Material, MaterialOverride, Modifiers, NullSwapchain, PresentOutcome, Renderer, Scene, Signal,
    SignalMapper, Swapchain, Transform, VulkanDevice, bumpy_normal, capsule, checkerboard, cube,
    leaf,
};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{CursorGrabMode, Fullscreen, Window, WindowId},
};

const NULL_SWAPCHAIN_ENV_VAR: &str = "SUBLIME_NULL_SWAPCHAIN";
const NULL_SWAPCHAIN_IMAGE_COUNT: u32 = 3;
const NULL_SWAPCHAIN_FORMAT: ash::vk::Format = ash::vk::Format::B8G8R8A8_SRGB;
const REPLAY_SCRIPT_ENV_VAR: &str = "SUBLIME_REPLAY_SCRIPT";
/// When set, a screenshot is requested as soon as the first frame presents
/// and saved to this path, then the app quits — a headless path for
/// verifying the render output without a human watching the window.
const CAPTURE_PATH_ENV_VAR: &str = "SUBLIME_CAPTURE_PATH";
/// Byte width of the BGRA8 pixels `Renderer::poll_capture` returns, matching
/// `CAPTURE_BYTES_PER_PIXEL` in `sublime-framework`'s `renderer.rs`.
const CAPTURE_BYTES_PER_PIXEL: usize = 4;

const CAMERA_FOV_Y_RADIANS: f32 = std::f32::consts::FRAC_PI_4;
const CAMERA_NEAR: f32 = 0.1;
const CAMERA_FAR: f32 = 900.0;
const CAMERA_POSITION: Vec3 = Vec3::new(0.0, 140.0, 260.0);
const CAMERA_TARGET: Vec3 = Vec3::ZERO;
/// Units per second the editor fly camera moves while a WASD key is held;
/// higher than a walking human since this camera is a free-flying scene
/// inspector, not the player's own movement (see `PLAYER_WALK_SPEED` for that).
const CAMERA_MOVE_SPEED: f32 = 30.0;
/// Radians of yaw/pitch per pixel of mouse motion while right-click-dragging.
const CAMERA_LOOK_SENSITIVITY: f32 = 0.0025;

/// Real-world human proportions, in meters, for the third-person player
/// capsule: `PLAYER_CAPSULE_CYLINDER_HEIGHT + 2.0 * PLAYER_CAPSULE_RADIUS`
/// gives a total height of 1.8m, an average adult standing height, so the
/// capsule reads at the correct scale against the houses and city footprint.
const PLAYER_CAPSULE_RADIUS: f32 = 0.4;
const PLAYER_CAPSULE_CYLINDER_HEIGHT: f32 = 1.0;
const PLAYER_CAPSULE_HALF_HEIGHT: f32 =
    PLAYER_CAPSULE_CYLINDER_HEIGHT / 2.0 + PLAYER_CAPSULE_RADIUS;
/// Camera look-at height above the capsule's feet, roughly eye level.
const PLAYER_EYE_HEIGHT: f32 = 1.6;
const PLAYER_ALBEDO: [f32; 3] = [0.15, 0.35, 0.55];
/// Meters per second: average adult human walking and sprinting pace.
const PLAYER_WALK_SPEED: f32 = 4.0;
const PLAYER_SPRINT_SPEED: f32 = 8.0;

/// Distance behind the look-at point the third-person camera orbits at.
const THIRD_PERSON_CAMERA_DISTANCE: f32 = 4.5;
/// Wider than the editor fly camera's FOV: third-person games (Cyberpunk
/// 2077, GTA, etc.) commonly use 60-90 degrees vertical so nearby geometry
/// doesn't feel telephoto-compressed while following a character.
const THIRD_PERSON_CAMERA_FOV_Y_RADIANS: f32 = std::f32::consts::FRAC_PI_3;
const THIRD_PERSON_CAMERA_NEAR: f32 = 0.05;
/// Initial camera placement, orbit-corrected every frame afterward by
/// `Camera::orbit`; only its yaw/pitch (derived from facing away from
/// +Z at the player's start) matter, not this exact position.
const THIRD_PERSON_CAMERA_START_OFFSET: Vec3 = Vec3::new(0.0, 2.0, THIRD_PERSON_CAMERA_DISTANCE);

/// City footprint, in meters, centered on the world origin.
const CITY_SIZE_METERS: f32 = 500.0;
const CITY_HALF_SIZE_METERS: f32 = CITY_SIZE_METERS / 2.0;
const GROUND_THICKNESS_METERS: f32 = 0.5;
const GROUND_ALBEDO: [f32; 3] = [0.25, 0.42, 0.2];

/// Demo entity proving out the mesh-shader path (`VK_EXT_mesh_shader`,
/// additive to the classic pipeline above): one cube drawn via
/// `register_meshlet_mesh`/`Scene::add_meshlet_mesh` instead of
/// `register_static_mesh`/`Scene::add_mesh`, given a saturated, distinct
/// color specifically so it's unmistakable in a screenshot if anything about
/// the meshlet path (indexing, transform, lighting) diverges from the
/// classic cubes around it.
const MESHLET_DEMO_ALBEDO: [f32; 3] = [0.85, 0.1, 0.75];
const MESHLET_DEMO_POSITION: Vec3 = Vec3::new(5.0, 1.0, 0.0);

/// Demo entity proving out the bindless texture path end-to-end
/// (`BindlessDescriptors`, `VulkanDevice::register_texture`,
/// `geometry.slang`'s `gTextures[]`/`gSamplers[]`): one cube with a real
/// checkerboard base-color texture and bumpy normal map registered via
/// `Material`, instead of the flat per-material `base_color` tint every
/// other cube uses.
const TEXTURED_DEMO_POSITION: Vec3 = Vec3::new(-5.0, 1.0, 0.0);
const TEXTURED_DEMO_TEXTURE_SIZE: u32 = 64;
const TEXTURED_DEMO_TEXTURE_CELLS: u32 = 8;
const TEXTURED_DEMO_ALBEDO_A: [u8; 3] = [235, 235, 235];
const TEXTURED_DEMO_ALBEDO_B: [u8; 3] = [40, 60, 200];

/// Demo entity proving out `AlphaMode::Mask` (alpha-tested cutout, e.g.
/// foliage): a cube textured with `leaf()`'s alpha-cutout sprite.
const LEAF_DEMO_POSITION: Vec3 = Vec3::new(-10.0, 1.0, 0.0);
const LEAF_DEMO_TEXTURE_SIZE: u32 = 64;
const LEAF_DEMO_ALPHA_CUTOFF: f32 = 0.5;
const LEAF_DEMO_BASE_COLOR: [f32; 4] = [0.2, 0.55, 0.15, 1.0];

/// Demo entity proving out `AlphaMode::Blend` (true translucency): a cube
/// with `base_color.a < 1.0`.
const BLEND_DEMO_POSITION: Vec3 = Vec3::new(10.0, 1.0, 0.0);
const BLEND_DEMO_BASE_COLOR: [f32; 4] = [0.25, 0.55, 0.95, 0.4];

/// Fixed seed so the generated city layout is reproducible between runs.
const CITY_RNG_SEED: u64 = 0x5EED_CA75_C170_0001;

/// Houses are scattered one-per-cell on a grid, each jittered within its
/// cell, so placements vary without needing overlap checks between houses.
const HOUSE_CELL_SIZE_METERS: f32 = 20.0;
const HOUSE_SPAWN_CHANCE: f32 = 0.55;
/// Fraction of `HOUSE_CELL_SIZE_METERS` a house's position may jitter from
/// its cell center, kept under 0.5 so houses can't cross into neighboring cells.
const HOUSE_JITTER_FRACTION: f32 = 0.35;
const HOUSE_WIDTH_RANGE: (f32, f32) = (4.0, 9.0);
const HOUSE_DEPTH_RANGE: (f32, f32) = (4.0, 9.0);
const HOUSE_HEIGHT_RANGE: (f32, f32) = (3.0, 12.0);

/// Small palette of house colors reused across all houses, rather than one
/// material per instance, to keep the material registry compact for
/// hundreds of houses.
const HOUSE_MATERIAL_COUNT: usize = 6;
const HOUSE_HUE_MIN: f32 = 0.05;
const HOUSE_HUE_MAX: f32 = 0.12;
const HOUSE_SATURATION: f32 = 0.35;
const HOUSE_VALUE: f32 = 0.8;

/// Minimal splitmix64 PRNG, used instead of pulling in the `rand` crate for
/// this one-off deterministic city layout.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0, 1)`.
    fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn range(&mut self, min: f32, max: f32) -> f32 {
        min + self.next_f32() * (max - min)
    }
}

/// Converts an HSV color (each component in `[0, 1]`) to linear RGB, used to
/// spread `HOUSE_MATERIAL_COUNT` distinct hues evenly across the palette.
fn hsv_to_rgb(hue: f32, saturation: f32, value: f32) -> [f32; 3] {
    let sector = hue * 6.0;
    let chroma = value * saturation;
    let x = chroma * (1.0 - (sector.rem_euclid(2.0) - 1.0).abs());
    let (r, g, b) = match sector as u32 % 6 {
        0 => (chroma, x, 0.0),
        1 => (x, chroma, 0.0),
        2 => (0.0, chroma, x),
        3 => (0.0, x, chroma),
        4 => (x, 0.0, chroma),
        _ => (chroma, 0.0, x),
    };
    let m = value - chroma;
    [r + m, g + m, b + m]
}

/// Which camera drives rendering and consumes WASD/mouse input this frame.
/// Toggled by `Tab` (see `window_event`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CameraMode {
    /// Free-flying scene inspector, unaffected by the player capsule.
    Fly,
    /// Orbits behind the player capsule; WASD walks the capsule instead of
    /// moving the camera directly.
    ThirdPerson,
}

struct App {
    window: Option<Arc<Window>>,
    // Declared before `device` so it drops first: VulkanSwapchain holds a
    // clone of the ash::Device and must be torn down before VulkanDevice
    // destroys the underlying VkDevice/surface.
    swapchain: Option<Box<dyn Swapchain>>,
    // Owns GPU resources allocated through `device`; must be destroyed
    // (`Renderer::destroy`) before `device` is dropped.
    renderer: Option<Renderer>,
    device: Option<VulkanDevice>,
    extent: ash::vk::Extent2D,
    scene: Scene,
    camera_mode: CameraMode,
    fly_camera: Camera,
    third_person_camera: Camera,
    // The player capsule: `None` under the null-swapchain path, where no
    // meshes are registered at all. `player_facing_radians` is the capsule's
    // own yaw, distinct from the orbiting camera's yaw.
    player_capsule_entity: Option<hecs::Entity>,
    player_position: Vec3,
    player_facing_radians: f32,
    signals: SignalMapper,
    stable: bool,
    start_time: std::time::Instant,
    last_frame_time: std::time::Instant,
    // Both camera modes move/look only while the right mouse button is held
    // (see `update_fly_camera` / `update_third_person`), matching the classic
    // editor-camera convention (Unity/Unreal scene view).
    right_mouse_held: bool,
    pending_mouse_delta: (f64, f64),
    movement_input: MovementInput,
    // Sprint modifier for third-person walking; unused by the fly camera.
    shift_held: bool,
    // Screenshot capture: `capture_save_path` names where the *next* frame
    // `Renderer::poll_capture` returns should be written; `headless_capture_path`
    // is set only under `CAPTURE_PATH_ENV_VAR`, driving both the auto-request on
    // first stable frame and the quit-after-save in `save_captured_frame`.
    headless_capture_path: Option<PathBuf>,
    capture_save_path: Option<PathBuf>,
    quit_after_capture: bool,
}

/// Which WASD keys are currently held, sampled from edge-triggered
/// `WindowEvent::KeyboardInput` presses/releases and applied continuously
/// each frame in `App::update_fly_camera` / `App::update_third_person`.
#[derive(Default)]
struct MovementInput {
    forward: bool,
    back: bool,
    left: bool,
    right: bool,
}

impl MovementInput {
    /// Combines the held keys into an un-normalized direction relative to
    /// the given `forward`/`right` basis, shared by both camera modes (the
    /// fly camera uses its own forward/right; third person uses the
    /// camera's horizontal forward/right so movement is camera-relative).
    fn direction(&self, forward: Vec3, right: Vec3) -> Vec3 {
        let mut movement = Vec3::ZERO;
        if self.forward {
            movement += forward;
        }
        if self.back {
            movement -= forward;
        }
        if self.right {
            movement += right;
        }
        if self.left {
            movement -= right;
        }
        movement
    }
}

/// Projects `v` onto the horizontal plane and renormalizes, discarding pitch
/// so third-person movement stays camera-yaw-relative regardless of how far
/// the camera is looking up or down.
fn horizontal(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z).normalize_or_zero()
}

impl App {
    fn extent_from_size(size: PhysicalSize<u32>) -> ash::vk::Extent2D {
        ash::vk::Extent2D {
            width: size.width,
            height: size.height,
        }
    }

    /// Applies mouse-look and WASD movement to whichever camera is active,
    /// accumulated since the last frame. Both are gated on the right mouse
    /// button being held, matching the classic editor-camera convention
    /// (Unity/Unreal scene view): the mouse only steers while dragging with
    /// the right button.
    fn update_camera(&mut self, delta_seconds: f32) {
        let (mouse_dx, mouse_dy) = std::mem::take(&mut self.pending_mouse_delta);
        if !self.right_mouse_held {
            return;
        }

        match self.camera_mode {
            CameraMode::Fly => {
                self.update_fly_camera(delta_seconds, mouse_dx as f32, mouse_dy as f32)
            }
            CameraMode::ThirdPerson => {
                self.update_third_person(delta_seconds, mouse_dx as f32, mouse_dy as f32)
            }
        }
    }

    fn update_fly_camera(&mut self, delta_seconds: f32, mouse_dx: f32, mouse_dy: f32) {
        self.fly_camera.yaw_radians += mouse_dx * CAMERA_LOOK_SENSITIVITY;
        self.fly_camera.pitch_radians -= mouse_dy * CAMERA_LOOK_SENSITIVITY;
        self.fly_camera.clamp_pitch();

        let movement = self
            .movement_input
            .direction(self.fly_camera.forward(), self.fly_camera.right());
        if movement != Vec3::ZERO {
            self.fly_camera.position += movement.normalize() * CAMERA_MOVE_SPEED * delta_seconds;
        }
    }

    /// Orbits the third-person camera with mouse-look and walks the player
    /// capsule with WASD, both relative to the camera's horizontal facing
    /// (not the capsule's own facing) — the standard third-person
    /// convention, matching Cyberpunk/GTA-style controls: "forward" always
    /// means "away from the camera," and the capsule turns to face wherever
    /// it's actually walking.
    fn update_third_person(&mut self, delta_seconds: f32, mouse_dx: f32, mouse_dy: f32) {
        self.third_person_camera.yaw_radians += mouse_dx * CAMERA_LOOK_SENSITIVITY;
        self.third_person_camera.pitch_radians -= mouse_dy * CAMERA_LOOK_SENSITIVITY;
        self.third_person_camera.clamp_pitch();

        let camera_forward = horizontal(self.third_person_camera.forward());
        let camera_right = self.third_person_camera.right();
        let movement = self.movement_input.direction(camera_forward, camera_right);
        if movement != Vec3::ZERO {
            let direction = movement.normalize();
            let speed = if self.shift_held {
                PLAYER_SPRINT_SPEED
            } else {
                PLAYER_WALK_SPEED
            };
            self.player_position += direction * speed * delta_seconds;
            self.player_facing_radians = direction.x.atan2(direction.z);
        }

        let look_at = self.player_position + Vec3::new(0.0, PLAYER_EYE_HEIGHT, 0.0);
        self.third_person_camera
            .orbit(look_at, THIRD_PERSON_CAMERA_DISTANCE);

        if let Some(entity) = self.player_capsule_entity {
            if let Ok(transform) = self.scene.world.query_one_mut::<&mut Transform>(entity) {
                transform.0 = Mat4::from_translation(Vec3::new(
                    self.player_position.x,
                    PLAYER_CAPSULE_HALF_HEIGHT,
                    self.player_position.z,
                )) * Mat4::from_rotation_y(self.player_facing_radians);
            }
        }
    }

    fn redraw(&mut self) -> bool {
        let now = std::time::Instant::now();
        let time_seconds = self.start_time.elapsed().as_secs_f32();
        let delta_seconds = (now - self.last_frame_time).as_secs_f32();
        self.last_frame_time = now;
        self.update_camera(delta_seconds);

        let Some(swapchain) = self.swapchain.as_mut() else {
            return false;
        };
        let outcome = swapchain
            .acquire_next_image()
            .expect("failed to acquire swapchain image");

        let frame = match outcome {
            AcquireOutcome::OutOfDate => {
                swapchain
                    .recreate(self.extent)
                    .expect("failed to recreate swapchain");
                return false;
            }
            AcquireOutcome::Acquired(frame) => frame,
        };

        // Polled (and, if ready, saved) before rendering: this frame's slot
        // may carry a screenshot copy queued several frames ago (see
        // `Renderer::poll_capture`), which is now provably safe to read back.
        let captured_frame = match (self.device.as_mut(), self.renderer.as_mut()) {
            (Some(device), Some(renderer)) => {
                renderer.poll_capture(device.allocator(), frame.frame_index)
            }
            _ => None,
        };
        if let Some(captured) = captured_frame {
            self.save_captured_frame(&captured);
        }

        let active_camera = match self.camera_mode {
            CameraMode::Fly => &self.fly_camera,
            CameraMode::ThirdPerson => &self.third_person_camera,
        };
        match (self.device.as_mut(), self.renderer.as_mut()) {
            (Some(device), Some(renderer)) => {
                if let Err(e) = renderer.poll_shader_reload(device) {
                    log::error!("shader hot-reload failed: {e}");
                }
                renderer
                    .render(
                        device,
                        &self.scene,
                        active_camera,
                        &frame,
                        self.extent,
                        time_seconds,
                        delta_seconds,
                    )
                    .expect("failed to record/submit geometry pass");
            }
            (Some(device), None) => {
                device
                    .draw_clear_frame(&frame, self.extent)
                    .expect("failed to record/submit clear pass");
            }
            (None, _) => {}
        }

        let swapchain = self
            .swapchain
            .as_mut()
            .expect("swapchain presence was already checked above");
        match swapchain
            .present(&frame)
            .expect("failed to present swapchain image")
        {
            PresentOutcome::OutOfDate => {
                swapchain
                    .recreate(self.extent)
                    .expect("failed to recreate swapchain");
                false
            }
            PresentOutcome::Suboptimal | PresentOutcome::Optimal => true,
        }
    }

    fn handle_signal(&mut self, signal: Signal, event_loop: &ActiveEventLoop) {
        match signal {
            Signal::Quit => event_loop.exit(),
            Signal::CaptureScreenshot => self.request_screenshot(),
            Signal::CycleMsaaSamples => self.cycle_msaa_samples(),
        }
    }

    /// Cycles the renderer's MSAA sample count through whatever the device
    /// actually supports (see `VulkanDevice::available_msaa_sample_counts`),
    /// wrapping back to the lowest after the highest.
    fn cycle_msaa_samples(&mut self) {
        let (Some(device), Some(renderer)) = (self.device.as_mut(), self.renderer.as_mut())
        else {
            return;
        };

        let available = device.available_msaa_sample_counts();
        if available.is_empty() {
            return;
        }
        let current_index = available
            .iter()
            .position(|&count| count == renderer.sample_count())
            .unwrap_or(0);
        let next = available[(current_index + 1) % available.len()];

        if let Err(e) = renderer.on_sample_count_change(device, next) {
            eprintln!("failed to change MSAA sample count to {next:?}: {e}");
        }
    }

    /// Asks the renderer to copy the next presented frame off the GPU (see
    /// `Renderer::request_capture`) and records where `save_captured_frame`
    /// should write it once `poll_capture` returns it, a few frames later.
    fn request_screenshot(&mut self) {
        let Some(renderer) = self.renderer.as_mut() else {
            return;
        };
        renderer.request_capture();
        self.capture_save_path = Some(
            self.headless_capture_path
                .clone()
                .unwrap_or_else(default_screenshot_path),
        );
    }

    /// Encodes a captured frame as PNG and writes it to the path
    /// `request_screenshot` recorded. Under `CAPTURE_PATH_ENV_VAR`, this is
    /// also the headless verification path's exit signal.
    fn save_captured_frame(&mut self, captured: &CapturedFrame) {
        let Some(path) = self.capture_save_path.take() else {
            return;
        };

        let rgba = bgra_to_rgba(&captured.pixels);
        let image_buffer = image::RgbaImage::from_raw(captured.width, captured.height, rgba)
            .expect("captured pixel buffer size matches width * height * 4");
        image_buffer
            .save(&path)
            .unwrap_or_else(|e| panic!("failed to save screenshot to {}: {e}", path.display()));
        println!("Saved screenshot to {}", path.display());

        if self.headless_capture_path.is_some() {
            self.quit_after_capture = true;
        }
    }

    fn on_stable(&mut self, event_loop: &ActiveEventLoop) {
        if self.headless_capture_path.is_some() {
            self.request_screenshot();
        }

        let Ok(path) = std::env::var(REPLAY_SCRIPT_ENV_VAR) else {
            return;
        };
        let contents = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read replay script {path}: {e}"));
        let signals = sublime_framework::parse_replay_script(&contents).unwrap_or_else(|e| {
            panic!(
                "invalid replay script at {path}:{}: {}",
                e.line_number, e.line
            )
        });
        for signal in signals {
            self.handle_signal(signal, event_loop);
        }
    }
}

/// `Renderer::poll_capture` returns pixels in the swapchain's native BGRA8
/// order; `image::RgbaImage` needs RGBA, so swap each pixel's B and R bytes.
fn bgra_to_rgba(bgra: &[u8]) -> Vec<u8> {
    let mut rgba = bgra.to_vec();
    for pixel in rgba.chunks_exact_mut(CAPTURE_BYTES_PER_PIXEL) {
        pixel.swap(0, 2);
    }
    rgba
}

fn default_screenshot_path() -> PathBuf {
    let millis = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    PathBuf::from(format!("screenshot-{millis}.png"))
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let monitor = event_loop.primary_monitor().expect("No monitors attached");

        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title("dockyard"))
                .expect("failed to create window"),
        );

        self.extent = Self::extent_from_size(window.inner_size());
        self.headless_capture_path = std::env::var(CAPTURE_PATH_ENV_VAR).ok().map(PathBuf::from);

        if std::env::var(NULL_SWAPCHAIN_ENV_VAR).is_ok() {
            self.device = None;
            self.renderer = None;
            self.swapchain = Some(Box::new(NullSwapchain::new(
                self.extent,
                NULL_SWAPCHAIN_FORMAT,
                NULL_SWAPCHAIN_IMAGE_COUNT,
            )));
        } else {
            let mut device =
                VulkanDevice::new(window.as_ref()).expect("failed to initialize VulkanDevice");
            let swapchain = device
                .create_swapchain(self.extent)
                .expect("failed to create swapchain");

            // Registered before `Renderer::new` specifically so it claims
            // bindless slot 0 — the slot `geometry.slang`'s `kSamplerIndex`
            // hardcodes, since every textured material here shares one
            // sampler. `Renderer::new` registers its own (tonemap) sampler
            // too; whichever runs first gets slot 0, and `Renderer` always
            // reads its own sampler's index back through its handle rather
            // than assuming a fixed slot, so this ordering is the only thing
            // that keeps `kSamplerIndex` true.
            let _textured_demo_sampler = device
                .create_sampler(
                    &ash::vk::SamplerCreateInfo::default()
                        .mag_filter(ash::vk::Filter::LINEAR)
                        .min_filter(ash::vk::Filter::LINEAR)
                        .mipmap_mode(ash::vk::SamplerMipmapMode::LINEAR)
                        .address_mode_u(ash::vk::SamplerAddressMode::REPEAT)
                        .address_mode_v(ash::vk::SamplerAddressMode::REPEAT)
                        .address_mode_w(ash::vk::SamplerAddressMode::REPEAT),
                )
                .expect("failed to create textured-demo sampler");

            self.renderer = Some(
                Renderer::new(&mut device, swapchain.format(), self.extent)
                    .expect("failed to initialize Renderer"),
            );
            self.swapchain = Some(Box::new(swapchain));

            let (cube_vertices, cube_indices) = cube();
            let cube_mesh = device.register_static_mesh(
                "cube",
                &cube_vertices,
                &cube_indices,
                DEFAULT_MATERIAL_INDEX,
            );

            let meshlet_cube_mesh = device.register_meshlet_mesh(
                "meshlet-cube",
                &cube_vertices,
                &cube_indices,
                DEFAULT_MATERIAL_INDEX,
            );

            let (capsule_vertices, capsule_indices) =
                capsule(PLAYER_CAPSULE_RADIUS, PLAYER_CAPSULE_CYLINDER_HEIGHT);
            let capsule_mesh = device.register_static_mesh(
                "player-capsule",
                &capsule_vertices,
                &capsule_indices,
                DEFAULT_MATERIAL_INDEX,
            );
            let player_material = device.register_material(
                "player",
                Material {
                    base_color: [PLAYER_ALBEDO[0], PLAYER_ALBEDO[1], PLAYER_ALBEDO[2], 1.0],
                    ..Material::default()
                },
            );

            let ground_material = device.register_material(
                "ground",
                Material {
                    base_color: [GROUND_ALBEDO[0], GROUND_ALBEDO[1], GROUND_ALBEDO[2], 1.0],
                    // A large flat receiver has no business also casting onto
                    // itself: at grazing sun angles this self-shadowed at the
                    // scale of a shadow-map texel, showing up as a large,
                    // blocky, hard-edged "shadow" with no relation to any
                    // actual occluder (`sublime_framework::SHADOW_FLAG_RECEIVES`
                    // stays set — the ground still receives shadows cast by
                    // houses/etc).
                    shadow_flags: sublime_framework::SHADOW_FLAG_RECEIVES,
                    ..Material::default()
                },
            );
            let house_materials: Vec<u32> = (0..HOUSE_MATERIAL_COUNT)
                .map(|i| {
                    let hue = HOUSE_HUE_MIN
                        + (HOUSE_HUE_MAX - HOUSE_HUE_MIN) * i as f32
                            / (HOUSE_MATERIAL_COUNT - 1) as f32;
                    let color = hsv_to_rgb(hue, HOUSE_SATURATION, HOUSE_VALUE);
                    device.register_material(
                        &format!("house-color-{i}"),
                        Material {
                            base_color: [color[0], color[1], color[2], 1.0],
                            ..Material::default()
                        },
                    )
                })
                .collect();
            let meshlet_demo_material = device.register_material(
                "meshlet-demo",
                Material {
                    base_color: [
                        MESHLET_DEMO_ALBEDO[0],
                        MESHLET_DEMO_ALBEDO[1],
                        MESHLET_DEMO_ALBEDO[2],
                        1.0,
                    ],
                    ..Material::default()
                },
            );

            let (albedo_width, albedo_height, albedo_pixels) = checkerboard(
                TEXTURED_DEMO_TEXTURE_SIZE,
                TEXTURED_DEMO_TEXTURE_CELLS,
                TEXTURED_DEMO_ALBEDO_A,
                TEXTURED_DEMO_ALBEDO_B,
            );
            let textured_demo_albedo = device
                .register_texture(
                    "textured-demo-albedo",
                    albedo_width,
                    albedo_height,
                    &albedo_pixels,
                )
                .expect("failed to register textured-demo albedo texture");

            let (normal_width, normal_height, normal_pixels) =
                bumpy_normal(TEXTURED_DEMO_TEXTURE_SIZE, TEXTURED_DEMO_TEXTURE_CELLS);
            let textured_demo_normal = device
                .register_texture(
                    "textured-demo-normal",
                    normal_width,
                    normal_height,
                    &normal_pixels,
                )
                .expect("failed to register textured-demo normal map");

            let textured_demo_material = device.register_material(
                "textured-demo",
                Material {
                    base_color: [1.0, 1.0, 1.0, 1.0],
                    base_color_index: textured_demo_albedo.index(),
                    normal_index: textured_demo_normal.index(),
                    ..Material::default()
                },
            );

            // Demo entity proving out `AlphaMode::Mask`: an opaque-white leaf
            // silhouette sprite (`leaf()`, alpha 0 outside the leaf shape),
            // tinted green via `base_color`, discarded below `alpha_cutoff`
            // in the fragment shader and drawn with alpha-to-coverage for a
            // clean MSAA edge (see `PipelineVariant::Mask`).
            let (leaf_width, leaf_height, leaf_pixels) = leaf(LEAF_DEMO_TEXTURE_SIZE);
            let leaf_demo_albedo = device
                .register_texture("leaf-demo-albedo", leaf_width, leaf_height, &leaf_pixels)
                .expect("failed to register leaf-demo albedo texture");
            let leaf_demo_material = device.register_material(
                "leaf-demo",
                Material {
                    base_color: LEAF_DEMO_BASE_COLOR,
                    base_color_index: leaf_demo_albedo.index(),
                    alpha_mode: AlphaMode::Mask as u32,
                    alpha_cutoff: LEAF_DEMO_ALPHA_CUTOFF,
                    ..Material::default()
                },
            );

            // Demo entity proving out `AlphaMode::Blend`: a translucent cube
            // (`base_color.a < 1`), drawn depth-tested but not depth-writing,
            // after every opaque/mask draw (see `PipelineVariant::Blend`).
            let blend_demo_material = device.register_material(
                "blend-demo",
                Material {
                    base_color: BLEND_DEMO_BASE_COLOR,
                    alpha_mode: AlphaMode::Blend as u32,
                    ..Material::default()
                },
            );

            self.device = Some(device);

            let ground_transform =
                Mat4::from_translation(Vec3::new(0.0, -GROUND_THICKNESS_METERS / 2.0, 0.0))
                    * Mat4::from_scale(Vec3::new(
                        CITY_SIZE_METERS,
                        GROUND_THICKNESS_METERS,
                        CITY_SIZE_METERS,
                    ));
            let ground_entity = self.scene.add_mesh(ground_transform, cube_mesh);
            self.scene
                .world
                .insert_one(ground_entity, MaterialOverride(ground_material))
                .expect("entity was just spawned");

            // Not spawned: per CLAUDE.md's "Known issue" section, an actual
            // mesh-shader draw (`cmd_draw_mesh_tasks`) corrupts the entire
            // frame to a solid color on this project's Intel Arc test GPU —
            // confirmed here again by bisecting the exact commit that
            // introduced this entity (`git log`) and finding the corruption
            // starts and ends with whether it's spawned. `meshlet_cube_mesh`/
            // `meshlet_demo_material` stay registered (harmless — nothing
            // draws them) so the mesh-shader pipeline/plumbing is still
            // exercised at startup and ready to re-enable once the
            // corruption is root-caused (RenderDoc/gfxreconstruct capture,
            // or testing on non-Intel-Arc hardware — see CLAUDE.md).
            let meshlet_entity = self.scene.add_meshlet_mesh(
                Mat4::from_translation(MESHLET_DEMO_POSITION),
                meshlet_cube_mesh,
            );
            self.scene
                .world
                .insert_one(meshlet_entity, MaterialOverride(textured_demo_material))
                .expect("entity was just spawned");

            let textured_demo_transform = Mat4::from_translation(TEXTURED_DEMO_POSITION);
            let textured_demo_entity = self.scene.add_mesh(textured_demo_transform, cube_mesh);
            self.scene
                .world
                .insert_one(
                    textured_demo_entity,
                    MaterialOverride(textured_demo_material),
                )
                .expect("entity was just spawned");

            let leaf_demo_transform = Mat4::from_translation(LEAF_DEMO_POSITION);
            let leaf_demo_entity = self.scene.add_mesh(leaf_demo_transform, cube_mesh);
            self.scene
                .world
                .insert_one(leaf_demo_entity, MaterialOverride(leaf_demo_material))
                .expect("entity was just spawned");

            let blend_demo_transform = Mat4::from_translation(BLEND_DEMO_POSITION);
            let blend_demo_entity = self.scene.add_mesh(blend_demo_transform, cube_mesh);
            self.scene
                .world
                .insert_one(blend_demo_entity, MaterialOverride(blend_demo_material))
                .expect("entity was just spawned");

            let mut rng = Rng::new(CITY_RNG_SEED);
            let cell_count = (CITY_SIZE_METERS / HOUSE_CELL_SIZE_METERS) as i32;
            let grid_origin = -CITY_HALF_SIZE_METERS + HOUSE_CELL_SIZE_METERS / 2.0;
            let jitter_range = HOUSE_CELL_SIZE_METERS * HOUSE_JITTER_FRACTION;

            for row in 0..cell_count {
                for col in 0..cell_count {
                    if rng.next_f32() > HOUSE_SPAWN_CHANCE {
                        continue;
                    }

                    let cell_center_x = grid_origin + col as f32 * HOUSE_CELL_SIZE_METERS;
                    let cell_center_z = grid_origin + row as f32 * HOUSE_CELL_SIZE_METERS;
                    let x = cell_center_x + rng.range(-jitter_range, jitter_range);
                    let z = cell_center_z + rng.range(-jitter_range, jitter_range);
                    let width = rng.range(HOUSE_WIDTH_RANGE.0, HOUSE_WIDTH_RANGE.1);
                    let depth = rng.range(HOUSE_DEPTH_RANGE.0, HOUSE_DEPTH_RANGE.1);
                    let height = rng.range(HOUSE_HEIGHT_RANGE.0, HOUSE_HEIGHT_RANGE.1);
                    let rotation_y = rng.next_f32() * std::f32::consts::TAU;

                    let transform = Mat4::from_translation(Vec3::new(x, height / 2.0, z))
                        * Mat4::from_rotation_y(rotation_y)
                        * Mat4::from_scale(Vec3::new(width, height, depth));
                    let entity = self.scene.add_mesh(transform, cube_mesh);
                    let material_index =
                        house_materials[(rng.next_u64() as usize) % house_materials.len()];
                    self.scene
                        .world
                        .insert_one(entity, MaterialOverride(material_index))
                        .expect("entity was just spawned");
                }
            }

            self.player_position = Vec3::ZERO;
            let player_transform = Mat4::from_translation(Vec3::new(
                self.player_position.x,
                PLAYER_CAPSULE_HALF_HEIGHT,
                self.player_position.z,
            ));
            let player_entity = self.scene.add_mesh(player_transform, capsule_mesh);
            self.scene
                .world
                .insert_one(player_entity, MaterialOverride(player_material))
                .expect("entity was just spawned");
            self.player_capsule_entity = Some(player_entity);

            self.third_person_camera = Camera::looking_at(
                self.player_position + THIRD_PERSON_CAMERA_START_OFFSET,
                self.player_position + Vec3::new(0.0, PLAYER_EYE_HEIGHT, 0.0),
                THIRD_PERSON_CAMERA_FOV_Y_RADIANS,
                THIRD_PERSON_CAMERA_NEAR,
                CAMERA_FAR,
            );
        }

        self.window = Some(window);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => {
                let signal = self.signals.close_requested();
                self.handle_signal(signal, event_loop);
            }
            WindowEvent::ModifiersChanged(mods) => {
                let state = mods.state();
                self.signals.set_modifiers(Modifiers {
                    alt: state.alt_key(),
                    ctrl: state.control_key(),
                    shift: state.shift_key(),
                });
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::F4),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                if let Some(signal) = self.signals.key_pressed(Key::F4) {
                    self.handle_signal(signal, event_loop);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::F2),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                if let Some(signal) = self.signals.key_pressed(Key::F2) {
                    self.handle_signal(signal, event_loop);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::F3),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                if let Some(signal) = self.signals.key_pressed(Key::F3) {
                    self.handle_signal(signal, event_loop);
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state,
                        repeat: false,
                        ..
                    },
                ..
            } if matches!(
                code,
                KeyCode::KeyW
                    | KeyCode::KeyA
                    | KeyCode::KeyS
                    | KeyCode::KeyD
                    | KeyCode::ShiftLeft
                    | KeyCode::ShiftRight
            ) =>
            {
                let held = state == ElementState::Pressed;
                match code {
                    KeyCode::KeyW => self.movement_input.forward = held,
                    KeyCode::KeyA => self.movement_input.left = held,
                    KeyCode::KeyS => self.movement_input.back = held,
                    KeyCode::KeyD => self.movement_input.right = held,
                    KeyCode::ShiftLeft | KeyCode::ShiftRight => self.shift_held = held,
                    _ => unreachable!(),
                }
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::Tab),
                        state: ElementState::Pressed,
                        repeat: false,
                        ..
                    },
                ..
            } => {
                self.camera_mode = match self.camera_mode {
                    CameraMode::Fly => CameraMode::ThirdPerson,
                    CameraMode::ThirdPerson => CameraMode::Fly,
                };
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Right,
                ..
            } => {
                self.right_mouse_held = state == ElementState::Pressed;
                // Discard motion accumulated before the button changed state,
                // so releasing-then-repressing doesn't apply a stale jump.
                self.pending_mouse_delta = (0.0, 0.0);
                if let Some(window) = &self.window {
                    if self.right_mouse_held {
                        window
                            .set_cursor_grab(CursorGrabMode::Confined)
                            .or_else(|_| window.set_cursor_grab(CursorGrabMode::Locked))
                            .unwrap_or_else(|e| eprintln!("failed to grab cursor: {e}"));
                        window.set_cursor_visible(false);
                    } else {
                        window
                            .set_cursor_grab(CursorGrabMode::None)
                            .unwrap_or_else(|e| eprintln!("failed to release cursor: {e}"));
                        window.set_cursor_visible(true);
                    }
                }
            }
            WindowEvent::Resized(size) => {
                self.extent = Self::extent_from_size(size);
                if let Some(swapchain) = self.swapchain.as_mut() {
                    swapchain
                        .recreate(self.extent)
                        .expect("failed to recreate swapchain");
                }
                if let (Some(device), Some(renderer)) =
                    (self.device.as_mut(), self.renderer.as_mut())
                {
                    renderer
                        .resize(device, self.extent)
                        .expect("failed to resize renderer's depth target");
                }
            }
            WindowEvent::RedrawRequested => {
                let presented = self.redraw();
                if presented && !self.stable {
                    self.stable = true;
                    self.on_stable(event_loop);
                }
                if self.quit_after_capture {
                    event_loop.exit();
                    return;
                }
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            _ => {}
        }
    }

    /// Accumulates raw, unaccelerated mouse motion (`DeviceEvent` rather than
    /// `WindowEvent::CursorMoved`, which reports absolute, OS-accelerated
    /// position and clamps at screen edges — unsuitable for continuous look
    /// input) for `update_camera` to consume once per frame.
    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let DeviceEvent::MouseMotion { delta } = event {
            if self.right_mouse_held {
                self.pending_mouse_delta.0 += delta.0;
                self.pending_mouse_delta.1 += delta.1;
            }
        }
    }
}

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut app = App {
        window: None,
        swapchain: None,
        renderer: None,
        device: None,
        extent: ash::vk::Extent2D {
            width: 0,
            height: 0,
        },
        scene: Scene::new(),
        camera_mode: CameraMode::Fly,
        fly_camera: Camera::looking_at(
            CAMERA_POSITION,
            CAMERA_TARGET,
            CAMERA_FOV_Y_RADIANS,
            CAMERA_NEAR,
            CAMERA_FAR,
        ),
        third_person_camera: Camera::looking_at(
            THIRD_PERSON_CAMERA_START_OFFSET,
            Vec3::new(0.0, PLAYER_EYE_HEIGHT, 0.0),
            THIRD_PERSON_CAMERA_FOV_Y_RADIANS,
            THIRD_PERSON_CAMERA_NEAR,
            CAMERA_FAR,
        ),
        player_capsule_entity: None,
        player_position: Vec3::ZERO,
        player_facing_radians: 0.0,
        signals: SignalMapper::new(),
        stable: false,
        start_time: std::time::Instant::now(),
        last_frame_time: std::time::Instant::now(),
        right_mouse_held: false,
        pending_mouse_delta: (0.0, 0.0),
        movement_input: MovementInput::default(),
        shift_held: false,
        headless_capture_path: None,
        capture_save_path: None,
        quit_after_capture: false,
    };
    event_loop.run_app(&mut app).expect("event loop error");

    if let Some(device) = app.device.as_mut() {
        device.wait_idle().expect("failed to wait for device idle");
        if let Some(renderer) = app.renderer.as_mut() {
            renderer.destroy(device);
        }
    }
}
