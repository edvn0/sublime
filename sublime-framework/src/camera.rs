use glam::{Mat4, Vec3};

const WORLD_UP: Vec3 = Vec3::Y;

/// Furthest either direction `pitch_radians` may reach; kept strictly under
/// 90 degrees so `forward()` never becomes parallel to `WORLD_UP`, which would
/// make `right()`'s cross product degenerate.
const MAX_PITCH_RADIANS: f32 = 89.0 * std::f32::consts::PI / 180.0;

/// A fly camera oriented by yaw (rotation around world up) and pitch (tilt up
/// or down), rather than a fixed look-at target, so an editor camera can
/// freely re-aim every frame from mouse-look input.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub position: Vec3,
    pub yaw_radians: f32,
    pub pitch_radians: f32,
    pub fov_y_radians: f32,
    pub near: f32,
    pub far: f32,
}

impl Camera {
    /// Builds a camera at `position` aimed at `target`, deriving the
    /// equivalent yaw/pitch. Convenience for callers migrating from a
    /// look-at-style setup (e.g. initial placement of an editor camera).
    pub fn looking_at(position: Vec3, target: Vec3, fov_y_radians: f32, near: f32, far: f32) -> Self {
        let direction = (target - position).normalize();
        Self {
            position,
            yaw_radians: direction.x.atan2(direction.z),
            pitch_radians: direction.y.asin(),
            fov_y_radians,
            near,
            far,
        }
    }

    /// Unit direction the camera looks along, derived from yaw/pitch.
    pub fn forward(&self) -> Vec3 {
        let (sin_yaw, cos_yaw) = self.yaw_radians.sin_cos();
        let (sin_pitch, cos_pitch) = self.pitch_radians.sin_cos();
        Vec3::new(cos_pitch * sin_yaw, sin_pitch, cos_pitch * cos_yaw)
    }

    /// Unit direction to the camera's right, perpendicular to both `forward()`
    /// and world up.
    ///
    /// `WORLD_UP.cross(forward())`, not `forward().cross(WORLD_UP)`: glam's
    /// `lh::view` builds its X-right basis vector as `-(forward.cross(up))`
    /// (see `look_to_axes4` in glam's `camera_impl.rs`), so the cross order
    /// must match that or `right()` points to on-screen left instead.
    pub fn right(&self) -> Vec3 {
        WORLD_UP.cross(self.forward()).normalize()
    }

    /// Clamps `pitch_radians` to `[-MAX_PITCH_RADIANS, MAX_PITCH_RADIANS]`,
    /// preventing the camera from flipping past straight up/down.
    pub fn clamp_pitch(&mut self) {
        self.pitch_radians = self.pitch_radians.clamp(-MAX_PITCH_RADIANS, MAX_PITCH_RADIANS);
    }

    /// Repositions the camera `distance` units back along its current facing
    /// so `target` stays centered in view — the core of an orbiting
    /// third-person follow camera: mouse-look drives `yaw_radians` and
    /// `pitch_radians` around `target`, and this pins the orbit radius each
    /// frame after `target` (and possibly the angles) change.
    pub fn orbit(&mut self, target: Vec3, distance: f32) {
        self.position = target - self.forward() * distance;
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let target = self.position + self.forward();
        let view = glam::camera::lh::view::look_at_mat4(self.position, target, WORLD_UP);
        let proj = perspective_vulkan_lh(self.fov_y_radians, aspect, self.near);
        proj * view
    }
}

/// Left-handed, infinite-far, reverse-Z perspective projection for Vulkan
/// clip-space conventions (Y pointing down, depth in `[0, 1]`). Reverse-Z
/// (near maps to depth `1`, infinity to depth `0`) matches the pipeline's
/// `GREATER_OR_EQUAL` depth compare op and `0.0` depth clear value
/// (`renderer.rs`), which together give better floating-point depth precision
/// for distant geometry than the standard near-to-0/far-to-1 mapping.
fn perspective_vulkan_lh(fov_y_radians: f32, aspect: f32, near: f32) -> Mat4 {
    glam::camera::lh::proj::vulkan::perspective_infinite_reverse(fov_y_radians, aspect, near)
}
