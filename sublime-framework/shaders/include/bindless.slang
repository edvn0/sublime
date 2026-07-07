// Engine-wide bindless descriptor buffer (`BindlessDescriptors` in
// `bindless.rs`): `gTextures[]`/`gSamplers[]` are unbounded runtime arrays
// covering every live `ImageViewHandle`/`SamplerHandle` at once, bound once
// per frame via `BindlessDescriptors::bind` rather than per-draw descriptor
// sets. Bindings 1/2/4 (storage images, cube images, comparison samplers)
// aren't declared here since no importing shader reads them — the pipeline
// layout still reserves all five (`BindlessDescriptors::layout`).
[[vk::binding(0, 0)]]
public Texture2D<float4> gTextures[];
[[vk::binding(3, 0)]]
public SamplerState gSamplers[];

// The only sampler `main.rs` registers, which is therefore always bindless
// slot 0 (the samplers pool assigns slots in registration order) — a single
// shared sampler for every bindless texture read, so it doesn't need its own
// per-instance index or push-constant slot.
public static const uint kSamplerIndex = 0;
