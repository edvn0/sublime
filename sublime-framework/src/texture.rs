//! Procedural placeholder textures, used to exercise the bindless texture
//! path (`BindlessDescriptors`, `VulkanDevice::register_texture`) without an
//! image-loading crate or shipping asset files. Each function returns
//! `(width, height, rgba8_pixels)`, ready for `register_texture`.

/// 1x1 opaque white — the bindless layer's own default-image color, kept
/// here too so callers that want an explicit "no texture" albedo handle
/// don't have to know that detail of `bindless.rs`.
pub fn white() -> (u32, u32, Vec<u8>) {
    (1, 1, vec![255, 255, 255, 255])
}

/// 1x1 flat tangent-space normal `(0, 0, 1)`, encoded as RGBA8 — the
/// "no normal map" default (matches the bindless layer's default normal-map
/// reading, so untextured surfaces keep their unperturbed vertex normal).
pub fn flat_normal() -> (u32, u32, Vec<u8>) {
    (1, 1, vec![128, 128, 255, 255])
}

/// 1x1 opaque black — the "no emissive" default (contributes nothing when
/// added to the lit color).
pub fn black() -> (u32, u32, Vec<u8>) {
    (1, 1, vec![0, 0, 0, 255])
}

/// `size`x`size` RGBA8 checkerboard, `cells`x`cells` squares alternating
/// `color_a`/`color_b`.
pub fn checkerboard(size: u32, cells: u32, color_a: [u8; 3], color_b: [u8; 3]) -> (u32, u32, Vec<u8>) {
    let cell_size = (size / cells.max(1)).max(1);
    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let color = if ((x / cell_size) + (y / cell_size)) % 2 == 0 {
                color_a
            } else {
                color_b
            };
            pixels.extend_from_slice(&[color[0], color[1], color[2], 255]);
        }
    }
    (size, size, pixels)
}

/// `size`x`size` RGBA8 tangent-space normal map: a `cells`x`cells` grid of
/// round bumps, each encoded as `(n * 0.5 + 0.5) * 255`.
pub fn bumpy_normal(size: u32, cells: u32) -> (u32, u32, Vec<u8>) {
    let cell_size = size as f32 / cells.max(1) as f32;
    let encode = |n: f32| ((n * 0.5 + 0.5) * 255.0).round() as u8;

    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let local_x = (x as f32 % cell_size) / cell_size * 2.0 - 1.0;
            let local_y = (y as f32 % cell_size) / cell_size * 2.0 - 1.0;
            let radius_sq = local_x * local_x + local_y * local_y;
            let normal = if radius_sq < 1.0 {
                [local_x, local_y, (1.0 - radius_sq).sqrt()]
            } else {
                [0.0, 0.0, 1.0]
            };
            pixels.extend_from_slice(&[
                encode(normal[0]),
                encode(normal[1]),
                encode(normal[2]),
                255,
            ]);
        }
    }
    (size, size, pixels)
}

/// `size`x`size` RGBA8 opaque-white leaf silhouette (an ellipse, narrower than
/// it is tall) on a fully transparent background — a hard-edged alpha-cutout
/// sprite (alpha 255 inside, 0 outside) for exercising `AlphaMode::Mask`
/// (foliage-style cutout materials). Opaque white so a `Material`'s
/// `base_color` tints the leaf directly, the same convention `white()`
/// establishes for the albedo default.
pub fn leaf(size: u32) -> (u32, u32, Vec<u8>) {
    let radius_x = size as f32 * 0.28;
    let radius_y = size as f32 * 0.45;
    let center = size as f32 / 2.0;

    let mut pixels = Vec::with_capacity((size * size * 4) as usize);
    for y in 0..size {
        for x in 0..size {
            let nx = (x as f32 + 0.5 - center) / radius_x;
            let ny = (y as f32 + 0.5 - center) / radius_y;
            let alpha = if nx * nx + ny * ny <= 1.0 { 255 } else { 0 };
            pixels.extend_from_slice(&[255, 255, 255, alpha]);
        }
    }
    (size, size, pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn white_is_a_single_opaque_white_pixel() {
        assert_eq!(white(), (1, 1, vec![255, 255, 255, 255]));
    }

    #[test]
    fn flat_normal_is_a_single_up_facing_normal_pixel() {
        assert_eq!(flat_normal(), (1, 1, vec![128, 128, 255, 255]));
    }

    #[test]
    fn black_is_a_single_opaque_black_pixel() {
        assert_eq!(black(), (1, 1, vec![0, 0, 0, 255]));
    }

    #[test]
    fn checkerboard_has_correct_dimensions_and_pixel_count() {
        let (width, height, pixels) = checkerboard(64, 8, [255, 0, 0], [0, 255, 0]);
        assert_eq!((width, height), (64, 64));
        assert_eq!(pixels.len(), 64 * 64 * 4);
    }

    #[test]
    fn checkerboard_alternates_colors_between_adjacent_cells() {
        let (width, _, pixels) = checkerboard(16, 4, [255, 0, 0], [0, 255, 0]);
        let pixel_at = |x: u32, y: u32| {
            let offset = (y * width + x) as usize * 4;
            &pixels[offset..offset + 3]
        };
        assert_eq!(pixel_at(0, 0), [255, 0, 0]);
        assert_eq!(pixel_at(4, 0), [0, 255, 0]);
    }

    #[test]
    fn bumpy_normal_has_correct_dimensions_and_pixel_count() {
        let (width, height, pixels) = bumpy_normal(64, 8);
        assert_eq!((width, height), (64, 64));
        assert_eq!(pixels.len(), 64 * 64 * 4);
    }

    #[test]
    fn bumpy_normal_center_of_a_bump_points_straight_up() {
        let size = 64;
        let cells = 8;
        let (width, _, pixels) = bumpy_normal(size, cells);
        let cell_size = size / cells;
        let center = cell_size / 2;
        let offset = (center * width + center) as usize * 4;
        assert_eq!(&pixels[offset..offset + 4], [128, 128, 255, 255]);
    }

    #[test]
    fn leaf_has_correct_dimensions_and_pixel_count() {
        let (width, height, pixels) = leaf(64);
        assert_eq!((width, height), (64, 64));
        assert_eq!(pixels.len(), 64 * 64 * 4);
    }

    #[test]
    fn leaf_center_is_opaque() {
        let size = 64;
        let (width, _, pixels) = leaf(size);
        let center = size / 2;
        let offset = (center * width + center) as usize * 4;
        assert_eq!(pixels[offset + 3], 255);
    }

    #[test]
    fn leaf_corner_is_fully_transparent() {
        let size = 64;
        let (_, _, pixels) = leaf(size);
        assert_eq!(pixels[3], 0);
    }
}
