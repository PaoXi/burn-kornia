# Test fixtures

- `kornia.json`: outputs and gradients from **real PyTorch 2.16.0 and Kornia 0.9.2**, produced
  by [`generate_kornia.py`](generate_kornia.py) and checked in `tests/kornia_parity.rs`.
- `parity.json`: small cases computed by hand, described below and checked in
  `tests/conventions_parity.rs`.

## `parity.json`

The file is loaded at test time with `include_str!("fixtures/parity.json")` and parsed
via `serde_json`; no Python/network is required. All tensors are `[N, C, H, W]` f32,
row-major. Grids are `[N, H_out, W_out, 2]` with last dim `(x, y)` normalized to
`[-1, 1]` (`x = width`, `y = height`, `x=-1` left, `y=-1` top).

Geometry conventions used throughout:

- `align_corners = true`: pixel center `i` of size `S` maps to `2*i/(S-1) - 1`
  (0 when `S == 1`).
- `align_corners = false` (half-pixel): pixel center `i` maps to `(2*i+1)/S - 1`.
- `warp_affine` matrix maps **normalized output coords -> normalized input coords**
  (STN convention): `x_in = a00*x_out + a01*y_out + a02`, `y_in = ...`.
- Bilinear sampling, `Zeros` padding unless stated otherwise.

#### `warp_affine` (4 cases, tolerance 1e-5)

| name | image | affine | convention | expected |
|---|---|---|---|---|
| `identity_2x3_half_pixel` | `[1,1,2,3] = [[1,2,3],[4,5,6]]` | `[1,0,0, 0,1,0]` | align_corners=false | input unchanged (identity maps every output center to the same input center) |
| `identity_2x3_corner_aligned` | same | same | align_corners=true | input unchanged |
| `translation_x_one_pixel_3x3_corner` | `[1,1,3,3] = [[1,2,3],[4,5,6],[7,8,9]]` | `[1,0,1, 0,1,0]` | align_corners=true, zeros | rows `[2,3,0]`, `[5,6,0]`, `[8,9,0]` |
| `scale_half_3x3_corner` | same 3x3 | `[0.5,0,0, 0,0.5,0]` | align_corners=true, zeros | `[3,3.5,4, 4.5,5,5.5, 6,6.5,7]` |

Derivations:

- Translation: for W=3, one pixel step is `2/(W-1) = 1.0` normalized. `x_in = x_out + 1`
  samples input column `x+1`; column 2 maps to normalized 2.0 (outside) and zero-pads.
- Scale-by-half: `x_in = 0.5*x_out` with corner grid `-1, 0, 1` on a 3x3 input gives
  unnormalized pixel coordinates `i in {0.5, 1.0, 1.5}`. Bilinear samples:
  row y=0.5: `(1+2+4+5)/4 = 3.0`, `(2+5)/2 = 3.5`, `(2+3+5+6)/4 = 4.0`;
  row y=1.0 (exact): `(4+5)/2 = 4.5`, `5.0`, `(5+6)/2 = 5.5`;
  row y=1.5: `(4+5+7+8)/4 = 6.0`, `(5+8)/2 = 6.5`, `(5+6+8+9)/4 = 7.0`.
  Yielding the 3x3 table `[3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7]`.

#### `remap` (forward + both gradients, tolerances 1e-4 forward / 1e-3 grads)

- Input `[1,1,2,2] = [[1,2],[3,4]]`, grid `[1,1,1,2] = [0.0, 0.0]`,
  `align_corners=false`, bilinear, zeros.
- With half-pixel centers `(0,0)` maps to unnormalized pixel `(0.5, 0.5)`, the exact
  midpoint of all four pixels: output `= (1+2+3+4)/4 = 2.5`.
- Input gradient: each of the four bilinear weights is `0.5 * 0.5 = 0.25`.
- Grid gradient: `dx` moves the bilinear result at `iy=0.5` horizontally:
  `d(out)/dgx = (W/2) * (avg of right column - avg of left column)`
  `= (2/2) * ((2+4)/2 - (1+3)/2) = 1.0`.
  Similarly `d(out)/dgy = (H/2) * ((3+4)/2 - (1+2)/2) = 1.0 * 2.0 = 2.0`.
  (`dx` normalized moves `W/2` pixels because normalized range `[-1,1]` spans `W/2` pixel
  distances per unit; bilinear slope is 1 per pixel. For `W=H=2` the factor is 1.)

#### `resize` (tolerance 1e-4)

- `2x2_to_4x4_half_pixel_bilinear`: `src = (dst + 0.5) * 2/4 - 0.5 = dst/2 - 0.25`, clamped to
  the image. Row 0 samples `sy = 0` at `sx = 0, 0.25, 0.75, 1`: `[1, 1.25, 1.75, 2]`; full matrix in JSON. Cross-checked in-test with an
  independent host bilinear reference.
- `2x2_to_3x3_corner_aligned`: `src = dst * (2-1)/(3-1) = dst/2`; bilinear interpolation
  gives `[1,1.5,2, 2,2.5,3, 3,3.5,4]`.

#### `gaussian_blur2d` (tolerance 1e-5)

Kernel 3x3, sigma = (1.0, 1.0). 1D weights: `exp(-(i-1)^2/2)` normalized ->
`[0.274068619061197, 0.45186276187760605, 0.274068619061197]`. 2D kernel = outer product
`K = [[0.07511360795411152, 0.12384140315297398, 0.07511360795411152], ...]`
(center `0.2041799555716581`).

- `border_impulse_corner_3x3_sigma1`: image `[[1,0,0],[0,0,0],[0,0,0]]` with edge-replicate
  padding. Top-left output sees padded neighborhoods containing values `1` replicated across
  the top/left; hand convolution gives `[[0.5269763698317176, 0.19895501110708552, 0.0],
  [0.19895501110708552, 0.07511360795411152, 0.0], [0,0,0]]`.
- `zeros_impulse_center_3x3_sigma1`: centre impulse `[[0,0,0],[0,1,0],[0,0,0]]`, zero padding.
  Response is `K` rotated 180 degrees about the centre; `K` is symmetric so the output equals
  `K` itself.

#### `rgb_to_gray` (exact, tolerance 1e-6)

Image `[1,3,1,4]`: four RGB pixels `(0.2,0.4,0.6), (1,0,0), (0,1,0), (0,0,1)`.
BT.601 luma `0.299R + 0.587G + 0.114B`:
`0.2*0.299 + 0.4*0.587 + 0.6*0.114 = 0.0598 + 0.2348 + 0.0684 = 0.363`,
then `0.299`, `0.587`, `0.114`. The test also checks gradients equal the weights.

#### `sobel_laplacian` (exact, tolerance 1e-5)

Input `[[1,2,3],[4,5,6],[7,8,9]]`, 3x3 Border (edge-replicate) padding.
- Sobel `Kx = [[-1,0,1],[-2,0,2],[-1,0,1]]` -> `gx` all rows `[4,8,4]` (x-gradient constant 4).
- Sobel `Ky = [[-1,-2,-1],[0,0,0],[1,2,1]]` -> `gy` rows `[12,12,12]`, `[24,24,24]`, `[12,12,12]`.
- Laplacian `[[0,1,0],[1,-4,1],[0,1,0]]` -> `[[4,3,2],[1,0,-1],[-2,-3,-4]]`.

#### `ssim` (tolerance 1e-4 API / 1e-5 host reference)

`pred = [[1,2,3],[4,5,6],[7,8,9]]`, `target = [[1,2,4],[4,5,6],[7,8,9]]` (single channel,
3x3), `window_size = 3`, `sigma = 1.0`, reflect-padded Gaussian window (same 2D kernel as
gaussian_blur2d above), biased statistics, `C1 = 1e-4`, `C2 = 9e-4`.
The expected per-pixel map and loss `1 - mean(map)` were produced by an independent
host-side pure-Rust reference in `tests/conventions_parity.rs` (which recomputes them at
test time from the same formulas and asserts agreement with the stored JSON values):
`expected_map = [1.000000, 0.979740, 0.964060, 1.000000, 0.993417, 0.988750, 1.000000, 1.000000, 1.000000]`,
`expected_loss = 0.008226`.
Pixels far from the single changed value (2 -> 4 at position (0,2)) have identical
3x3 neighborhoods hence map value 1.0.

#### `psnr` (exact, tolerance 1e-4)

`pred = [1,2,3,4]` (shape `[1,1,2,2]`), `target = 0`, `max_val = 4`.
`mse = (1+4+9+16)/4 = 7.5`; `psnr = 10*log10(16/7.5) = 3.2905871926422474`.

#### `charbonnier` (exact, tolerance 1e-4)

`pred = [1,2,3,4]`, `target = 0`, shape `[1,1,2,2]`.
`mean(sqrt(d^2 + eps^2))`:
- `eps = 1e-3` -> `2.5000002604166296`
- `eps = 0.5` -> `2.5630242352142774`
