use ash::vk;
use sublime_framework::{AcquireOutcome, NullSwapchain, PresentOutcome, Swapchain};

fn extent() -> vk::Extent2D {
    vk::Extent2D {
        width: 1920,
        height: 1080,
    }
}

fn acquired_image_index(swapchain: &mut NullSwapchain) -> u32 {
    match swapchain.acquire_next_image().unwrap() {
        AcquireOutcome::Acquired(frame) => frame.image_index,
        AcquireOutcome::OutOfDate => panic!("NullSwapchain should never report out of date"),
    }
}

#[test]
fn acquire_cycles_through_image_indices() {
    let mut swapchain = NullSwapchain::new(extent(), vk::Format::B8G8R8A8_SRGB, 3);

    assert_eq!(acquired_image_index(&mut swapchain), 0);
    assert_eq!(acquired_image_index(&mut swapchain), 1);
    assert_eq!(acquired_image_index(&mut swapchain), 2);
    assert_eq!(acquired_image_index(&mut swapchain), 0);
}

#[test]
fn present_always_reports_optimal() {
    let mut swapchain = NullSwapchain::new(extent(), vk::Format::B8G8R8A8_SRGB, 3);
    let AcquireOutcome::Acquired(frame) = swapchain.acquire_next_image().unwrap() else {
        panic!("expected acquired frame");
    };

    match swapchain.present(&frame).unwrap() {
        PresentOutcome::Optimal => {}
        _ => panic!("NullSwapchain present should always be optimal"),
    }
}

#[test]
fn recreate_updates_extent() {
    let mut swapchain = NullSwapchain::new(extent(), vk::Format::B8G8R8A8_SRGB, 3);
    let new_extent = vk::Extent2D {
        width: 1280,
        height: 720,
    };

    swapchain.recreate(new_extent).unwrap();

    assert_eq!(swapchain.extent(), new_extent);
}
