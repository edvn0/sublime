# Bindless descriptor buffer implementation spec

## Context

Engine: Dockforge/Dockyard, a Vulkan 1.3 renderer in Rust using `ash` + `vk-mem` +
`bytemuck`, Slang shaders, BDA push constants, generational-handle object pools.

Repo already has:
- `crate::object_pool::{Pool, Handle}` — generational (index, generation) pool,
  generic over a phantom `Tag` type so e.g. `Pool<ImageViewRecord, ImageViewTag>`
  and `Pool<ImageViewRecord, StorageImageViewTag>` are mutually incompatible at
  the handle level despite sharing `T`.
- `VulkanDevice` (in `device.rs` or similar) owning:
  - `buffers: Pool<BufferRecord, BufferTag>`
  - `image_views: Pool<ImageViewRecord, ImageViewTag>`
  - `storage_image_views: Pool<ImageViewRecord, StorageImageViewTag>`
  - a `vk_mem::Allocator`, `ash::Device`, `ash::Instance`, `vk::PhysicalDevice`
- `GPUDevice` trait with `create_image_view` / `destroy_image_view` /
  `create_storage_image_view` / `destroy_storage_image_view` currently `todo!()`.
- `MAX_FRAMES_IN_FLIGHT` constant in `swapchain.rs`.

## Goal

Implement a bindless resource-descriptor layer (descriptor set 0) using
`VK_EXT_descriptor_buffer` that lives *beside* (does not own) the object
pools, where each pool handle's slot index is used directly as the bindless
descriptor array index for that binding — no separate slot allocator.

## Binding table (set 0)

| Binding | Descriptor type | Pool | Handle type |
|---|---|---|---|
| 0 | `SAMPLED_IMAGE` (2D) | `Pool<ImageViewRecord, ImageViewTag>` | `ImageViewHandle` |
| 1 | `STORAGE_IMAGE` | `Pool<ImageViewRecord, StorageImageViewTag>` | `StorageImageViewHandle` |
| 2 | `SAMPLED_IMAGE` (cube) | `Pool<ImageViewRecord, CubeImageViewTag>` | `CubeImageViewHandle` |
| 3 | `SAMPLER` | `Pool<vk::Sampler, SamplerTag>` | `SamplerHandle` |
| 4 | `SAMPLER` (comparison) | `Pool<vk::Sampler, ComparisonSamplerTag>` | `ComparisonSamplerHandle` |

Notes on why the table looks like this (do not "simplify" without re-reading
these — each split is a real constraint, not a style choice):

- **Textures and samplers are separate bindings (0/2 vs 3/4), not combined-
  image-samplers.** Shaders index texture and sampler independently
  (`texture_index`, `sampler_index` as two separate uints), so any texture
  can be paired with any sampler without needing one descriptor per
  combination.
- **Binding 0 (2D) and binding 2 (cube) are separate bindings, not a shared
  array.** Slang/HLSL's resource type system treats `Texture2D[]` and
  `TextureCube[]` as distinct array types — they cannot share one binding
  or one index space, regardless of both being `VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE`
  at the Vulkan level.
- **Binding 3 (regular) and binding 4 (comparison) are separate bindings,
  not a shared array**, for the same reason: `SamplerState` vs
  `SamplerComparisonState` are distinct types shader-side. A comparison
  sampler (`compareEnable = VK_TRUE`, used for shadow-map PCF) cannot be
  declared in the same array as a filtering sampler.
- **No storage-buffer or acceleration-structure binding.** Both have a
  `vkGet*DeviceAddressKHR`-style raw GPU address and are referenced via BDA
  (a `u64` in a push constant or BDA-addressed struct field) exactly like
  the engine's existing buffers, converted in-shader via the appropriate
  raw-address intrinsic. They do not need — and should not get — a
  descriptor-buffer binding. Do not add these bindings.
- **No storage-view-of-cube binding.** HLSL/Slang has no `RWTextureCube`
  type at all (DXC disallows it). When compute-shader write access to a
  cubemap's faces is needed (e.g. IBL prefiltering/convolution passes), the
  caller creates a **second `VkImageView`** over the *same* `VkImage` with
  `view_type = TYPE_2D_ARRAY` and `layer_count = 6`, and registers that
  second view through the existing binding-1 (`StorageImageViewTag`) pool.
  One `VkImage`, two independent `VkImageView`s, no new binding. Image
  creation call sites that need both should support creating and returning
  both views (a struct with `cube_view` + `storage_view` fields, or similar)
  rather than assuming one image maps to exactly one view/one pool entry.

## Required behavior

1. **Five bindings as above**, each sized via `VkDescriptorSetLayoutCreateInfo`
   with `PARTIALLY_BOUND` binding flags and `DESCRIPTOR_BUFFER_EXT` layout
   flag on the set.
2. **Pool index == descriptor array index**, for all five bindings. `insert()`
   into the object pool and `write_*` into the bindless buffer happen
   atomically from the caller's perspective — see "structural coupling" below.
3. **Dynamic growth without disturbing frame-in-flight state**: preallocate
   a generous capacity ceiling per binding up front (images/cubes: ~100,000;
   samplers/comparison samplers: a few hundred is plenty — these are not
   expected to grow like textures do, but should still go through the same
   pool+bindless mechanism rather than being a fixed immutable array) so
   normal pool growth never touches the descriptor buffer at all. Only a
   hard-cap overflow triggers `ensure_capacity`, which allocates a new
   descriptor buffer generation, copies existing descriptor bytes across for
   all five bindings, and defers destruction of the old buffer for
   `MAX_FRAMES_IN_FLIGHT` frames (timeline-tracked retirement queue).
4. **No defragmentation of the descriptor table.** Pool index is the bindless
   index by design; do not implement compaction/defrag for this structure.
5. **Every slot (live or not), across all five bindings, always points at a
   valid default resource**:
   - default sampled image (2D): 1x1 white, `SHADER_READ_ONLY_OPTIMAL`
   - default storage image: 1x1, `GENERAL` layout, format matching what
     storage-image shaders declare
   - default sampled image (cube): 1x1x6 white, `SHADER_READ_ONLY_OPTIMAL`
   - default sampler: linear-repeat
   - default comparison sampler: a real sampler with `compareEnable = TRUE`
     (not a filtering sampler — an uninitialized/wrong-mode comparison
     sampler read is its own failure mode, not just "wrong image")
   - New generations (initial + grown) must pre-fill *all* slots in *all
     five* bindings with defaults before any real resource writes land.
   - On destroy of any of the five resource kinds, the descriptor slot must
     be reset to the default **immediately** — do NOT wait for the object
     pool's deferred index-reuse window (`frames_in_flight` delay on
     returning the index to the free list). The two lifecycles are
     decoupled: slot content can be reset the instant the underlying
     Vulkan object is destroyed; only *reuse of the index for a new
     resource* needs the deferred window.
6. **Structural coupling, not discipline**: wrap each pool in a facade
   (`BindlessImagePool<Tag>` for the three image-view pools,
   `BindlessSamplerPool<Tag>` for the two sampler pools) whose `insert`/
   `remove` are the *only* entry points, and which write/reset the matching
   bindless slot inline as part of the same call. There must be no code path
   that can mutate a pool without also updating its descriptor slot.
7. **No batching/sync pass needed** for the normal case — `vkGetDescriptorEXT`
   + memcpy is cheap per-resource; write inline at the mutation site rather
   than accumulating dirty lists per frame. Exception: bulk/background loads
   (e.g. level load populating thousands of textures on a worker thread)
   should accumulate into a `PendingBindlessWrites` batch and flush once at
   the start of the next frame, purely to avoid per-resource lock contention
   with the render thread — not for descriptor-write cost reasons.
8. **Memory coherency check**: after creating the descriptor buffer
   allocation, verify the resulting memory type is `HOST_COHERENT`. If not,
   either fail loudly at init or add `vk_mem::Allocator::flush_allocation`
   calls after every write. Do not silently skip this.
9. **Binding at draw time**: `cmd_bind_descriptor_buffers` +
   `cmd_set_descriptor_buffer_offsets` once per frame before any bindless
   draw/dispatch (this replaces `cmd_bind_descriptor_sets` entirely for
   this set).

## Files to create/modify

- **New file**: `src/bindless.rs`
  - `BindlessCapacities` struct: `sampled_images_2d`, `storage_images`,
    `sampled_images_cube`, `samplers`, `comparison_samplers` (all `u32`,
    with sane defaults per point 3 above)
  - `BindlessBinding` enum: `SampledImage2D = 0`, `StorageImage = 1`,
    `SampledImageCube = 2`, `Sampler = 3`, `ComparisonSampler = 4`
  - `Generation` struct (buffer, allocation, device_address, mapped_data,
    per-binding capacities × 5, `frames_until_free: Option<u8>`)
  - `DefaultResources` struct + creation helpers (1x1 white 2D, 1x1 storage,
    1x1x6 white cube, default linear-repeat sampler, default comparison
    sampler) — owned directly by `BindlessDescriptors`, never reachable via
    a real pool handle
  - `BindlessDescriptors` struct:
    - `new(instance, device, physical_device, allocator, capacities) -> Result<Self, DeviceError>`
      (no longer takes a `Vec<vk::Sampler>` — samplers are pooled now, not
      baked in at construction)
    - `write_sampled_image_2d(handle: ImageViewHandle, view, layout)`
    - `write_storage_image(handle: StorageImageViewHandle, view, layout)`
    - `write_sampled_image_cube(handle: CubeImageViewHandle, view, layout)`
    - `write_sampler(handle: SamplerHandle, sampler: vk::Sampler)`
    - `write_comparison_sampler(handle: ComparisonSamplerHandle, sampler: vk::Sampler)`
    - reset-to-default variants for all five (or reuse the `write_*` calls
      with the stored default resource — pick one approach, be consistent
      across all five)
    - `bind(device, command_buffer, pipeline_layout, bind_point, first_set)`
    - `ensure_capacity(device, allocator, required: BindlessCapacities) -> Result<(), DeviceError>`
    - `tick_retirements(allocator)` — call once per frame
    - `layout() -> vk::DescriptorSetLayout`
    - `destroy(device, allocator)`
  - `BindlessImagePool<Tag>` facade wrapping `Pool<ImageViewRecord, Tag>`,
    parameterized so it works for all three image-view bindings (2D, storage,
    cube) — likely via a small trait or an enum field telling it which
    `write_*`/reset method on `BindlessDescriptors` to call
  - `BindlessSamplerPool<Tag>` facade wrapping `Pool<vk::Sampler, Tag>`,
    same shape, for the two sampler bindings

- **Modify**: `src/object_pool.rs`
  - Add `pub fn index(&self) -> u32` to `Handle<Tag>` (currently private field)

- **Modify**: device creation (wherever `create_logical_device` lives)
  - Detect `VK_EXT_descriptor_buffer` support, enable extension +
    `VkPhysicalDeviceDescriptorBufferFeaturesEXT::descriptor_buffer(true)`
  - Query `VkPhysicalDeviceDescriptorBufferPropertiesEXT` once at startup
    (descriptor sizes for combined/storage image and sampler, plus
    `descriptor_buffer_offset_alignment`)
  - `buffer_device_address` is already enabled — no change needed there

- **Modify**: `VulkanDevice` struct
  - Replace `image_views: Pool<ImageViewRecord, ImageViewTag>` with
    `image_views: BindlessImagePool<ImageViewTag>`
  - Replace `storage_image_views: Pool<ImageViewRecord, StorageImageViewTag>`
    with `storage_image_views: BindlessImagePool<StorageImageViewTag>`
  - Add `cube_image_views: BindlessImagePool<CubeImageViewTag>`
  - Add `samplers: BindlessSamplerPool<SamplerTag>`
  - Add `comparison_samplers: BindlessSamplerPool<ComparisonSamplerTag>`
  - Add `bindless: BindlessDescriptors` field
  - Implement `GPUDevice::create_image_view` / `destroy_image_view` /
    `create_storage_image_view` / `destroy_storage_image_view` using the
    facades (replace the current `todo!()`s), plus equivalent new trait
    methods for cube views, samplers, and comparison samplers
  - Call `bindless.tick_retirements(&allocator)` once per frame (same spot
    as other per-frame bookkeeping, e.g. near `draw_clear_frame` or wherever
    frame-start work happens)
  - `Drop for VulkanDevice`: call `bindless.destroy(&device, &allocator)`
    before destroying the allocator (respect existing `ManuallyDrop` ordering
    already in place for the allocator)

## Style / conventions to follow (existing repo conventions)

- Rust: `snake_case` for functions/variables, existing doc-comment style
  (see `object_pool.rs` / `device.rs` for tone — explain *why*, not just what)
- Prefer `Result<T, DeviceError>` returns matching existing error handling,
  not `unwrap`/`expect` except where the existing code already asserts
  invariants (e.g. "handle is invalid" expects already used in `device.rs`)
- Match existing patterns for buffer creation via `vk_mem` (see
  `create_buffer_raw` in the provided `device.rs` for the allocation/mapping
  idiom to mirror)
- No `unsafe` beyond what raw Vulkan calls require; keep unsafe blocks minimal
  and localized like the existing code does

## Explicitly out of scope for this pass

- Descriptor-buffer bindings for storage buffers or acceleration structures
  — both are BDA-addressed instead (see binding table notes above)
- Non-descriptor-buffer fallback path for hardware without the extension
- Descriptor table defragmentation
- Any support for the "sub-range view of a larger array image" case (e.g. a
  2-layer view into a 10-layer image) beyond what already works naturally —
  this is just a normal `VkImageViewCreateInfo` with a restricted
  `VkImageSubresourceRange` and needs no special bindless handling, but
  metadata about *which* layer range a view covers (if needed by shader
  logic) is out of scope here and should travel separately (e.g. push
  constant), not through the bindless index
