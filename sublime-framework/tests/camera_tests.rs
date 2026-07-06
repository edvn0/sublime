use glam::Vec3;
use sublime_framework::Camera;

#[test]
fn view_proj_maps_target_point_to_screen_center_within_depth_range() {
    let camera = Camera::looking_at(
        Vec3::new(0.0, 0.0, 5.0),
        Vec3::ZERO,
        std::f32::consts::FRAC_PI_2,
        0.1,
        100.0,
    );

    let clip = camera.view_proj(1.0) * glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
    let ndc = clip / clip.w;

    assert!(clip.w > 0.0, "target must be in front of the camera");
    assert!((ndc.x).abs() < 1e-5, "target should be centered on x");
    assert!((ndc.y).abs() < 1e-5, "target should be centered on y");
    assert!(
        (0.0..=1.0).contains(&ndc.z),
        "depth {} should be within Vulkan's [0, 1] NDC range",
        ndc.z
    );
}

#[test]
fn view_proj_flips_y_for_vulkan_clip_space() {
    let camera = Camera::looking_at(
        Vec3::new(0.0, 0.0, 5.0),
        Vec3::ZERO,
        std::f32::consts::FRAC_PI_2,
        0.1,
        100.0,
    );

    // A point above the target in world space (+Y) should land in negative
    // NDC-Y (top of screen) under Vulkan's Y-down clip-space convention.
    let clip = camera.view_proj(1.0) * glam::Vec4::new(0.0, 1.0, 0.0, 1.0);
    let ndc_y = clip.y / clip.w;

    assert!(ndc_y < 0.0);
}

#[test]
fn looking_at_derives_forward_matching_the_original_direction() {
    let position = Vec3::new(1.0, 2.0, 3.0);
    let target = Vec3::new(-4.0, -1.0, 5.0);
    let expected_forward = (target - position).normalize();

    let camera = Camera::looking_at(position, target, std::f32::consts::FRAC_PI_2, 0.1, 100.0);

    assert!((camera.forward() - expected_forward).length() < 1e-5);
}

#[test]
fn right_is_perpendicular_to_forward_and_world_up() {
    let camera = Camera::looking_at(
        Vec3::ZERO,
        Vec3::new(1.0, 0.5, -2.0),
        std::f32::consts::FRAC_PI_2,
        0.1,
        100.0,
    );

    let right = camera.right();

    assert!(right.dot(camera.forward()).abs() < 1e-5);
    assert!(right.dot(Vec3::Y).abs() < 1e-5);
    assert!((right.length() - 1.0).abs() < 1e-5);
}

#[test]
fn right_matches_positive_ndc_x_in_view_proj() {
    let camera = Camera::looking_at(
        Vec3::ZERO,
        Vec3::new(0.0, 0.0, 1.0),
        std::f32::consts::FRAC_PI_2,
        0.1,
        100.0,
    );

    // A point offset along `right()` from a point straight ahead must land
    // on the positive-X side of the screen; this pins down `right()`'s sign
    // against the actual rendering pipeline; `right_is_perpendicular_to_forward_and_world_up`
    // alone can't catch it being negated, since perpendicularity holds either way.
    let ahead = camera.forward() * 5.0;
    let point = ahead + camera.right();
    let clip = camera.view_proj(1.0) * point.extend(1.0);
    let ndc_x = clip.x / clip.w;

    assert!(ndc_x > 0.0, "right() should project to the right half of the screen");
}

#[test]
fn orbit_keeps_target_centered_at_the_requested_distance() {
    let mut camera = Camera::looking_at(
        Vec3::new(0.0, 0.0, 5.0),
        Vec3::ZERO,
        std::f32::consts::FRAC_PI_2,
        0.1,
        100.0,
    );
    let target = Vec3::new(3.0, 1.0, -2.0);

    camera.orbit(target, 6.0);

    assert!((camera.position - target).length() - 6.0 < 1e-4);
    let clip = camera.view_proj(1.0) * target.extend(1.0);
    let ndc = clip / clip.w;
    assert!(clip.w > 0.0, "target must be in front of the camera");
    assert!(ndc.x.abs() < 1e-4);
    assert!(ndc.y.abs() < 1e-4);
}

#[test]
fn clamp_pitch_keeps_pitch_within_bounds() {
    let mut camera = Camera::looking_at(
        Vec3::ZERO,
        Vec3::new(0.0, 1.0, 0.0),
        std::f32::consts::FRAC_PI_2,
        0.1,
        100.0,
    );
    camera.pitch_radians = std::f32::consts::FRAC_PI_2 + 1.0;

    camera.clamp_pitch();

    assert!(camera.pitch_radians < std::f32::consts::FRAC_PI_2);
    assert!(camera.pitch_radians > 0.0);
}
