# burn-kornia

**Differentiable computer vision for [Burn](https://github.com/tracel-ai/burn): trainable warps, image losses and augmentations in Rust.**

![A tilted picture card straightens itself while gradient descent learns the perspective transform](https://github.com/PaoXi/burn-kornia/raw/main/assets/straighten.gif)

*Input, learning, target. Gradient descent finds the 8 numbers of the perspective transform that
undoes the tilt, using gradients that flow from an image loss back through the warp. It is one
file: [`examples/straighten.rs`](https://github.com/PaoXi/burn-kornia/blob/main/examples/straighten.rs).*

**Try it in your browser**, on your own GPU: [tilt the card yourself](https://paoxi.github.io/burn-kornia/)
and watch it straighten, or [turn a flat photo into a 3D scene](https://paoxi.github.io/burn-kornia/depth.html)
by learning its depth, also with three photos of your own. Needs WebGPU: a current Chrome, Edge or
Safari, or Firefox on Windows or Apple silicon.

The image operations and losses work on Burn tensors and have gradients, so you can put a warp or
an SSIM loss inside a model and train through it, like
[Kornia](https://github.com/kornia/kornia) does for PyTorch.

- **Learnable geometry**: affine, perspective and dense-flow warps with gradients to the image
  *and* to the transform.
- **Image losses**: SSIM, MS-SSIM, Charbonnier, a combined photometric loss, total variation and
  edge-aware depth smoothness.
- **Seeded augmentations**: affine, perspective, elastic, color jitter, erasing, MixUp, CutMix and a
  simple RandAugment-style mix, with matching affine transforms for boxes, keypoints and masks.
- **Checked against the originals**: outputs and gradients of the warps, most filters, PSNR, the
  SSIM map and the geometric augmentations are tested against real PyTorch and Kornia results.

> Early release (0.4). The API may still change.

## Example

Backpropagate an SSIM loss into a 2x3 affine matrix, the core of a Spatial Transformer Network:

```rust,no_run
use burn::tensor::{Device, Distribution, Tensor};
use burn_kornia::{ssim, warp_affine, WarpOptions};

let device = Device::flex().autodiff();
let image = Tensor::<4>::random([1, 3, 64, 64], Distribution::Default, &device);
let target = Tensor::<4>::random([1, 3, 64, 64], Distribution::Default, &device);

// Maps normalized output coordinates to normalized input coordinates.
let affine =
    Tensor::<3>::from_floats([[[1.0, 0.0, 0.05], [0.0, 1.0, -0.03]]], &device).require_grad();

let warped = warp_affine(image, affine.clone(), (64, 64), WarpOptions::default());
let loss = ssim(warped, target, 11, 1.5);

let grads = loss.backward();
let affine_grad = affine.grad(&grads).unwrap();
```

More in [`examples/`](https://github.com/PaoXi/burn-kornia/tree/main/examples):

```bash
cargo run --release --example straighten  # the animation above; takes a few minutes on CPU
cargo run --release --example depth_from_photos  # learns a depth map; about a minute on CPU
cargo run --release --example stn_mnist   # trains two digit classifiers; 6 minutes on CPU
cargo run --example stn_ssim              # warp + SSIM, gradients into the affine matrix
cargo run --example flow_warp             # dense flow warp
cargo run --example ssim_training         # optimize an image with SSIM
cargo run --example augmentation_replay   # seeded augmentation with label transforms
```

`depth_from_photos` learns how far away everything is from three views of a scene, without ever
being told a depth. If the depth of the middle view is right, `warp_frame_depth` can rebuild that
view from its two neighbours, and the error of the rebuilt image flows back into the depth. The
scene is rendered, so the true depth is known: the learned one ends up 3.0% off on average, with
most of the visible errors at the edges of the spheres. View, learned depth, true depth:

![A flat depth map turns into four spheres on a floor while gradient descent runs](https://github.com/PaoXi/burn-kornia/raw/main/assets/depth_from_photos.gif)

It also takes three photos of your own, from left to right, and first finds out how the camera
moved between them: `-- depth.gif left.jpg middle.jpg right.jpg`.

`stn_mnist` trains a Spatial Transformer Network on MNIST digits rotated by up to 60 degrees. With
a learned `warp_affine` in front, the same classifier reaches 96.7% test accuracy instead of 95.3%
after 3 epochs (one run). Digits before (top) and after (bottom) the warp, which was never told
which way is up:

![Rotated digits, and the same digits turned mostly upright by the learned warp](https://github.com/PaoXi/burn-kornia/raw/main/assets/stn_mnist.png)

## Install

```bash
cargo add burn@0.22 burn-kornia
```

Requires Burn 0.22.1 or a later 0.22 release, and Rust 1.95. The default features are `flex` (pure-Rust CPU) and `autodiff`; `wgpu`,
`cuda` and `cpu` (CubeCL) enable three more Burn backends.

## Operations

Images are `[N, C, H, W]` tensors of `f32`. The SSIM losses expect values in `[0, 1]`.

| Geometry and filters | |
|---|---|
| `warp_affine(image, matrix [N,2,3], out_hw, options)` | gradients to image and matrix |
| `warp_perspective(image, matrix [N,3,3], out_hw, options)` | gradients to image and matrix |
| `get_perspective_transform(points_src, points_dst)` | homography from 4 point pairs `[N,4,2]`, gradients to the points |
| `remap(image, grid [N,H,W,2], options)` | gradients to image and grid |
| `get_tps_transform`, `warp_points_tps`, `warp_image_tps` | thin-plate spline from point pairs, gradients to the points |
| `depth_to_3d(depth, camera)` | depth map to 3D points |
| `warp_frame_depth(image, depth, motion, camera, padding)` | one camera view from another, gradients to image, depth, motion and camera |
| `register_images(source, target, model)` | finds the shift, similarity, affine or perspective transform that lines up two images |
| `elastic_transform2d(image, noise, options)` | smooth non-rigid deformation, gradients to image and noise |
| `resize(image, out_hw, options)` | clamps at the image edge |
| `resize_antialiased(image, out_hw, options)` | blurs first where the image shrinks |
| `pyrdown(image)`, `build_pyramid(image, levels)` | Gaussian pyramid: half the size, or a list of sizes |
| `crop`, `flip`, `rot90` | |
| `gaussian_blur2d(image, kernel_size, sigma, padding)` | odd kernel sizes |
| `bilateral_blur(image, kernel_size, sigma_color, sigma_space, padding, distance)` | smooths but keeps edges sharp |
| `unsharp_mask(image, kernel_size, sigma, padding)` | sharpens |
| `sobel(image)`, `laplacian(image)` | 3x3, edge padding |
| `canny(image, options)` | gradient magnitude, differentiable, and edge map |
| `rgb_to_gray(image)` | BT.601 weights |

| Losses and metrics | |
|---|---|
| `ssim(pred, target, window, sigma)` | `1 - mean SSIM` |
| `ssim_map(pred, target, window, sigma)` | per-pixel SSIM |
| `ms_ssim(pred, target, window, sigma)` | `1 - MS-SSIM`, 5 scales, needs `H, W >= 16` |
| `charbonnier(pred, target, eps)` | `mean(sqrt(diff^2 + eps^2))` |
| `total_variation(image, reduction)` | per image and channel, sum or mean |
| `depth_smoothness_loss(depth, image)` | keeps depth smooth except at image edges |
| `photometric_loss(pred, target, config)` | weighted SSIM + Charbonnier |
| `psnr(pred, target, max_val)` | in dB, higher is better |

| Augmentations | |
|---|---|
| `random_affine(image, config, seed)` | rotation, translation, scale, as in Kornia |
| `random_perspective(image, config, seed)` | moves the four corners inwards, as in Kornia |
| `random_resized_crop(image, out_hw, config, seed)` | random crop resized to a fixed size, as in Kornia |
| `random_thin_plate_spline(image, config, seed)` | smooth deformation from five moved points, as in Kornia |
| `random_elastic_transform(image, options, seed)` | elastic deformation |
| `color_jitter(image, config, seed)` | brightness, contrast, saturation, hue |
| `random_erasing(image, config, seed)` | random rectangle fill |
| `random_gaussian_blur(image, config, seed)` | blur with a random strength, as in Kornia |
| `random_gaussian_noise(image, config, seed)` | additive noise |
| `random_mixup(image, config, seed)` | blends pairs of images |
| `random_cutmix(image, config, seed)` | pastes a rectangle from another image |
| `rand_augment(image, config, seed)` | random sequence of affine, jitter and erasing, without a global magnitude |
| `transform_bboxes`, `transform_keypoints`, `transform_mask` | apply the sampled affine or crop to labels; not differentiable |

Each image in a batch gets its own random parameters, returned as a `Vec` with one entry per
image. Set `same_on_batch` in the config to share one draw. `rand_augment` applies the same
sequence of operations to the whole batch, with separate parameters for each image.

## Conventions

- Grids are `(x, y)` in `[-1, 1]` with `(-1, -1)` at the top left, as in PyTorch's `grid_sample`.
- Warp matrices map **normalized output coordinates to normalized input coordinates**, as in
  PyTorch's `affine_grid`. Kornia's `warp_affine` takes pixel-space matrices in the opposite
  direction.
- `WarpOptions` defaults to bilinear sampling, zero padding and `align_corners = false`.
- Shape errors panic; each function documents its conditions.

## How it compares with Kornia

`tests/kornia_parity.rs` checks outputs and gradients against PyTorch 2.16 and Kornia 0.9.2 for the
warps, `remap`, both resizes, `pyrdown`, `build_pyramid`, `gaussian_blur2d`, `bilateral_blur`,
`unsharp_mask`, `sobel`, `canny`, `rgb_to_gray`, `flip`, `rot90`, `psnr`, `ssim_map`,
`total_variation`, `depth_smoothness_loss`, `get_perspective_transform`, the thin-plate splines,
`depth_to_3d`, `warp_frame_depth`, `elastic_transform2d`, `random_affine`, `random_perspective`,
`random_resized_crop`, `random_gaussian_blur` and `random_thin_plate_spline`.

Known differences, including functions that share a name but not a convention:

| | burn-kornia | Kornia |
|---|---|---|
| `ssim` loss | `1 - SSIM` | `(1 - SSIM) / 2` |
| MS-SSIM | `1 - MS-SSIM` over a 5-level pyramid | `MS_SSIMLoss` adds an L1 term and works at full resolution |
| `sobel` | returns `(gx, gy)`, not normalized | returns the gradient magnitude, normalized |
| `laplacian` | 4-neighbour kernel, not normalized | 8-neighbour kernel, normalized |
| `remap` | one normalized `[N,H,W,2]` grid | separate x and y maps, in pixels |
| `align_corners` in warps | `false` by default | `true` by default |
| `align_corners` in `random_resized_crop` | always `false`, as in torchvision | `true` by default |
| `scale` in `random_thin_plate_spline` | at most 0.5 | no limit |
| `warp_frame_depth` behind the camera | outside the image, filled by `padding` | projected as if in front, mirrored |
| `register_images` | least squares, also matches the brightness | `ImageRegistrator` uses Adam and compares the values as they are |
| `color_jitter` | fixed order, no clamping | random order, clamped to `[0, 1]` |
| `charbonnier` | `sqrt(d^2 + eps^2)` | `sqrt(d^2 + 1) - 1` |
| MixUp and CutMix weight | `lambda` is the share of the original image | MixUp returns the share of the partner; CutMix does too by default |
| hue jitter | rotation in YIQ | shift in HSV |

`ms_ssim`, `laplacian`, `charbonnier`, `photometric_loss` and the other augmentations are tested
against independent reference code and finite differences instead. `register_images` is tested on
images moved by a known transform.

## How it fits with other crates

- **Burn itself** has `affine_grid_2d` and `grid_sample_2d`, which are enough for a learnable
  corner-aligned affine warp. This crate builds on `grid_sample_2d` and adds perspective warps,
  both `align_corners` conventions, SSIM losses, and augmentations that also move the labels.
- **`burn-vision`** has morphology, connected components, NMS, color conversion, box and median
  blur, `filter2d`, a VGG style loss, and a `Transform2D` whose matrix is a constant.
- **`burn-train`** has SSIM, MS-SSIM and PSNR as evaluation *metrics*. The ones here are
  tensor functions you can call `backward()` on. For a deep-feature distance, use its LPIPS and
  DISTS modules.
- **`kornia-rs`** is fast image processing on image buffers, without gradients.

## Backends

Select the test backend with `BURN_KORNIA_BACKEND` and the matching feature:

```bash
cargo test                                           # CPU (Flex), what CI runs
BURN_KORNIA_BACKEND=wgpu cargo test --features wgpu
BURN_KORNIA_BACKEND=cuda cargo test --features cuda
```

- `Interpolation::Nearest` only works without autodiff on Flex, a limitation of Burn 0.22.
  This includes `transform_mask`, so call it on a plain Flex device.
- `cuda` and `cpu` pin `llvm-sys` to 231.0.5 to avoid a build failure in Burn 0.22.1's
  dependencies.
- In a browser, use `canny_async`, `get_tps_transform_async` and `register_images_async`: the plain
  versions wait for the GPU, which a web page cannot do.
- A program on WGPU can crash at exit, inside the GPU driver, if work is still queued. Reading a
  result waits for the work before it. If the last result is never read, call `device.sync()` before
  the program ends. The driver may also still be compiling shaders in the background, which `sync`
  does not wait for; a pause of a few seconds before the exit helped there. Seen with an NVIDIA GPU
  on Linux.
- On Jetson Orin, build with `RUSTFLAGS="-C target-feature=+fp16"`. CUDA does not build on
  JetPack 5 because its glibc is too old; WGPU does.

## Benchmarks

Forward plus backward, with gradients to the image, on a batch of 8 RGB 256x256 images. Median of
30 runs, in milliseconds.
CPU: Intel i7-6850K. GPU: RTX 2080 Ti. Jetson: Orin NX 16 GB.

| Operation | CPU (Flex) | WGPU | CUDA | Jetson CPU (Flex) | Jetson WGPU |
|---|---|---|---|---|---|
| `warp_affine` | 324 | 8.7 | 10.0 | 308 | 20.9 |
| `warp_perspective` | 318 | 7.0 | 10.0 | 310 | 17.6 |
| `resize` to 512x512 | 1269 | 18.2 | 37.1 | 1091 | 51.5 |
| `gaussian_blur2d` 5x5 | 40 | 3.4 | 1.8 | 52 | 11.8 |
| `color_jitter` | 31 | 14.2 | 6.4 | 45 | 43.7 |
| `ssim` | 500 | 7.7 | 5.8 | 531 | 56.4 |
| `ms_ssim` | 663 | 15.8 | 9.3 | 696 | 79.6 |
| `photometric_loss` | 524 | 9.4 | 6.3 | 555 | 59.3 |

Reproduce with
`BURN_KORNIA_BACKEND=wgpu cargo run --release --features wgpu --example backend_benchmark`.

### On a Jetson or another ARM board

All tests pass on a Jetson Orin NX with JetPack 5.1.2, on the CPU and on the GPU through WGPU.
Release builds need nothing special. Debug builds, which `cargo test` uses, stop with
`instruction requires: fullfp16` in `gemm-f16`, a dependency of Burn. If the processor supports
half precision, as the Orin does, this helps:

```bash
RUSTFLAGS="-C target-feature=+fp16" cargo test
```

CUDA does not build on JetPack 5: the LLVM that Burn downloads needs glibc 2.34, and JetPack 5 has
2.31. I have not tried JetPack 6. With WGPU, a test program sometimes crashed while closing, after
all its tests had passed.

## About the project

**About why I did not just use burn-vision**

I would use burn-vision for morphology, connected components, NMS and color conversion. Its
`Transform2D` takes a fixed matrix. In burn-kornia the matrix is a tensor, so gradients reach it and
it can be learned. Burn's own `affine_grid_2d` and `grid_sample_2d` already allow a learnable affine
warp; burn-kornia builds on them.

**About moving parts of it into Burn**

I am open to it. If the Burn team wants parts of burn-kornia in Burn itself, that is fine with me,
as long as I get credit for the work.

**About why I did not use kornia-rs**

kornia-rs is fast image processing on image buffers, without gradients. burn-kornia works on Burn
tensors, so I can train through it. For preprocessing alone, I would look at kornia-rs. I have not
benchmarked the two against each other.

**About whether my project is an official Kornia project**

It is not. I follow Kornia's defaults where I can, and I [list the
differences](#how-it-compares-with-kornia) above.

**About how I test it**

I compare outputs and gradients with PyTorch 2.16 and Kornia 0.9.2 for the warps, `remap`, both
resizes, `pyrdown`, `build_pyramid`, `gaussian_blur2d`, `bilateral_blur`, `unsharp_mask`, `sobel`,
`canny`, `rgb_to_gray`, `flip`, `rot90`, `psnr`, `ssim_map`, `total_variation`,
`depth_smoothness_loss`, homographies, thin-plate splines, elastic deformation, `depth_to_3d`,
`warp_frame_depth`, `random_affine`, `random_perspective`, `random_resized_crop`,
`random_gaussian_blur` and `random_thin_plate_spline`. The reference values and the script that
generates them are in the repository. `ms_ssim`, `laplacian`, `charbonnier` and the other
augmentations have no direct Kornia comparison. I test them against independent reference code and
finite differences. CI runs on CPU. I also run all the tests on WGPU and CUDA, on an RTX 2080 Ti.
I ran them on a Jetson Orin NX too, on CPU and WGPU.

**About how fast it is on my machine**

On a GPU, `warp_affine` takes 8.7 ms and `ssim` 7.7 ms with WGPU, forward plus backward, for a batch
of 8 RGB 256x256 images on an RTX 2080 Ti. On CPU it is slow: 324 ms and 500 ms on an i7-6850K. I
have not published a comparison with Kornia.

**About using my augmentations for training**

They are made for it. Each image in a batch gets its own random parameters, and the same seed gives
the same result. Boxes, keypoints and masks can follow `random_affine`, `random_resized_crop` and
your own affine warps. Masks can also follow the elastic deformation, by reusing its noise. There
are no label helpers for perspective.

**About the photos in my depth demo**

The first ones are not real. I render them, which is how I know the true depth. I never use the true
depth for learning. On 60 random scenes the average error was at most 5.9%, with a median of 2.2%.
You can also use three photos of your own. Then the demo has to estimate how the camera moved, and
nothing tells how large the scene is. Shiny or plain surfaces come out worse, and so does anything
that only the middle photo shows.

**About whether my crate works in the browser**

It does, through WebGPU, and my demo shows it. A web page cannot wait for the GPU, so `canny` and
fitting a thin-plate spline have separate async versions that I added for it.

**About whether I will maintain it**

I will, and my colleagues at work can help me with that. I would also be happy to have more people
involved, so if you want to help maintain it, tell me.

## Contributing

Missing operations are listed in the
[issues](https://github.com/PaoXi/burn-kornia/issues), and most are self-contained.
[CONTRIBUTING.md](https://github.com/PaoXi/burn-kornia/blob/main/CONTRIBUTING.md) explains how to add one.

The idea, the architecture and the design are mine. I used AI to validate the architecture and to
write most of the code following that design. It started with DeepSeek.

## License

[MIT](https://github.com/PaoXi/burn-kornia/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/PaoXi/burn-kornia/blob/main/LICENSE-APACHE), at your option.
