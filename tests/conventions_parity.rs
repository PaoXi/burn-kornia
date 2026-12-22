//! Convention and forward/gradient parity tests.
//!
//! Independent verification of burn-kornia's geometry conventions (pixel
//! centers, half-pixel resizing, translation sign, rot90/flip orientation)
//! and of fixed parity fixtures stored in `tests/fixtures/parity.json`.
//!
//! Every fixture value is hand-computed/analytic (no PyTorch available in this
//! environment); see `tests/fixtures/README.md` for the derivation of each
//! fixture. Only the public `burn_kornia` API is used.

mod common;
use common::*;

use burn_kornia::types::{FlipAxis, Interpolation, PaddingMode, WarpOptions};
use burn_kornia::{
    charbonnier, flip, gaussian_blur2d, laplacian, psnr, remap, resize, rgb_to_gray, rot90, sobel,
    ssim, ssim_map, warp_affine,
};

// ---------------------------------------------------------------------------
// Fixture parsing helpers
// ---------------------------------------------------------------------------

fn fixture() -> serde_json::Value {
    let raw = include_str!("fixtures/parity.json");
    serde_json::from_str(raw).expect("tests/fixtures/parity.json must be valid JSON")
}

fn f32_vec(v: &serde_json::Value) -> Vec<f32> {
    v.as_array()
        .expect("expected JSON array")
        .iter()
        .map(|x| x.as_f64().expect("expected JSON number") as f32)
        .collect()
}

fn usize_vec(v: &serde_json::Value) -> Vec<usize> {
    v.as_array()
        .expect("expected JSON array")
        .iter()
        .map(|x| x.as_u64().expect("expected JSON integer") as usize)
        .collect()
}

fn shape4(v: &serde_json::Value) -> [usize; 4] {
    let s = usize_vec(v);
    assert_eq!(s.len(), 4);
    [s[0], s[1], s[2], s[3]]
}

fn parse_interpolation(s: &str) -> Interpolation {
    match s {
        "bilinear" => Interpolation::Bilinear,
        "nearest" => Interpolation::Nearest,
        other => panic!("unknown interpolation in fixture: {other}"),
    }
}

fn parse_padding(s: &str) -> PaddingMode {
    match s {
        "zeros" => PaddingMode::Zeros,
        "border" => PaddingMode::Border,
        "reflection" => PaddingMode::Reflection,
        other => panic!("unknown padding in fixture: {other}"),
    }
}

fn fixture_options(interpolation: &str, padding: &str, align_corners: bool) -> WarpOptions {
    WarpOptions::default()
        .with_interpolation(parse_interpolation(interpolation))
        .with_padding(parse_padding(padding))
        .with_align_corners(align_corners)
}

// ---------------------------------------------------------------------------
// Independent host reference for bilinear grid sampling
// ---------------------------------------------------------------------------

/// Host-side bilinear sampling reference on a single-channel `[H, W]` image.
///
/// Conventions :
/// * `align_corners = true`: pixel center `i` -> `2*i/(size-1) - 1`, so
///   unnormalized `i = (coord + 1) * (size - 1) / 2`.
/// * `align_corners = false`: pixel center `i` -> `(2*i+1)/size - 1`, so
///   unnormalized `i = ((coord + 1) * size - 1) / 2`.
/// * Bilinear interpolation with zeros padding outside `[0, size-1]`.
fn host_bilinear_sample(
    image: &[f32],
    h: usize,
    w: usize,
    gx: f32,
    gy: f32,
    align_corners: bool,
) -> f32 {
    let (ix, iy) = if align_corners {
        (
            (gx + 1.0) * (w as f32 - 1.0) / 2.0,
            (gy + 1.0) * (h as f32 - 1.0) / 2.0,
        )
    } else {
        (
            ((gx + 1.0) * w as f32 - 1.0) / 2.0,
            ((gy + 1.0) * h as f32 - 1.0) / 2.0,
        )
    };
    let x0 = ix.floor();
    let y0 = iy.floor();
    let fx = ix - x0;
    let fy = iy - y0;
    let mut acc = 0.0f32;
    for (dy, wy) in [(0i32, 1.0 - fy), (1, fy)] {
        for (dx, wx) in [(0i32, 1.0 - fx), (1, fx)] {
            let yy = y0 as i32 + dy;
            let xx = x0 as i32 + dx;
            if yy >= 0 && yy < h as i32 && xx >= 0 && xx < w as i32 {
                acc += image[yy as usize * w + xx as usize] * wx * wy;
            }
        }
    }
    acc
}

/// Normalized coordinate of pixel center `i` for size `size`.
fn center_coord(i: usize, size: usize, align_corners: bool) -> f32 {
    if align_corners {
        if size > 1 {
            2.0 * i as f32 / (size - 1) as f32 - 1.0
        } else {
            0.0
        }
    } else {
        (2.0 * i as f32 + 1.0) / size as f32 - 1.0
    }
}

const IMG_2X3: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

// ---------------------------------------------------------------------------
// 1. Geometry conventions
// ---------------------------------------------------------------------------

/// Identity `warp_affine` and an explicit identity `remap` grid reproduce a
/// non-square `[1,1,2,3]` image exactly for both `align_corners` settings.
#[test]
fn identity_warp_and_remap_on_non_square_2x3_exact() {
    let img = tensor4(&IMG_2X3, [1, 1, 2, 3]);
    let identity = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0];

    for align in [false, true] {
        let opts = WarpOptions::default().with_align_corners(align);

        // warp_affine with the identity matrix.
        let aff = tensor3(&identity, [1, 2, 3]);
        let warped = warp_affine(img.clone(), aff, (2, 3), opts);
        assert_eq!(warped.dims(), [1, 1, 2, 3]);
        assert_close(
            &to_vec(&warped),
            &IMG_2X3,
            1e-6,
            0.0,
            &format!("identity warp_affine align_corners={align}"),
        );

        // remap with an explicitly built identity grid on the output pixels.
        let mut grid = Vec::with_capacity(2 * 3 * 2);
        for y in 0..2 {
            for x in 0..3 {
                grid.push(center_coord(x, 3, align));
                grid.push(center_coord(y, 2, align));
            }
        }
        let g = tensor4(&grid, [1, 2, 3, 2]);
        let remapped = remap(img.clone(), g, opts);
        assert_eq!(remapped.dims(), [1, 1, 2, 3]);
        assert_close(
            &to_vec(&remapped),
            &IMG_2X3,
            1e-6,
            0.0,
            &format!("identity remap align_corners={align}"),
        );
    }
}

/// An explicit center-coordinate grid selects exact pixels for
/// `align_corners=false`, and the corner-coordinate grid does so for
/// `align_corners=true`; the two grids genuinely differ.
#[test]
fn explicit_center_vs_corner_grid_selects_exact_pixels() {
    let img = tensor4(&IMG_2X3, [1, 1, 2, 3]);

    // Pick the pixel (row=1, col=2) == 6.0 and (row=0, col=1) == 2.0.
    let picks = [(1usize, 2usize, 6.0f32), (0, 1, 2.0)];
    for align in [false, true] {
        let mut grid = Vec::new();
        for &(y, x, _) in &picks {
            grid.push(center_coord(x, 3, align));
            grid.push(center_coord(y, 2, align));
        }
        let g = tensor4(&grid, [1, 1, picks.len(), 2]);
        let out = remap(
            img.clone(),
            g,
            WarpOptions::default().with_align_corners(align),
        );
        let expected: Vec<f32> = picks.iter().map(|p| p.2).collect();
        assert_close(
            &to_vec(&out),
            &expected,
            1e-6,
            0.0,
            &format!("explicit pixel pick align_corners={align}"),
        );
    }

    // The half-pixel center coordinate and the corner coordinate coincide only
    // at the image centre: for W=3, center x=1 is 0.0 under both conventions,
    // while x=0 is -2/3 (half-pixel) vs -1.0 (corner).
    assert!((center_coord(0, 3, false) - (-2.0 / 3.0)).abs() < 1e-6);
    assert!((center_coord(0, 3, true) - (-1.0)).abs() < 1e-6);
    assert!((center_coord(1, 3, false) - 0.0).abs() < 1e-6);
    assert!((center_coord(1, 3, true) - 0.0).abs() < 1e-6);
    assert!((center_coord(2, 3, false) - (2.0 / 3.0)).abs() < 1e-6);
    assert!((center_coord(2, 3, true) - 1.0).abs() < 1e-6);
}

/// Translation sign convention: `warp_affine` maps **normalized output
/// coordinates to normalized input coordinates**, `x_in = x_out + dx`.
///
/// With a 3x3 image and `align_corners=true`, one pixel step is
/// `2/(W-1) = 1.0` in normalized coordinates. Setting `dx = 1.0` therefore
/// samples input column `x+1` for output column `x`: the output row is
/// `[p1, p2, 0]` (the last column falls outside and zero-pads). Positive `dx`
/// moves the *content* left (output is shifted one pixel to the right).
#[test]
fn translation_sign_convention_3x3_align_corners_true() {
    let img_vals: Vec<f32> = (1..=9).map(|v| v as f32).collect(); // row-major 1..9
    let img = tensor4(&img_vals, [1, 1, 3, 3]);
    let dx = 1.0f32; // = 2 / (W - 1), exactly one pixel for W = 3
    let aff = tensor3(&[1.0, 0.0, dx, 0.0, 1.0, 0.0], [1, 2, 3]);
    let opts = WarpOptions::default().with_align_corners(true);
    let out = warp_affine(img, aff, (3, 3), opts);
    let got = to_vec(&out);

    // Explicit numbers: rows [2,3,0], [5,6,0], [8,9,0].
    let expected = [
        2.0f32, 3.0, 0.0, //
        5.0, 6.0, 0.0, //
        8.0, 9.0, 0.0,
    ];
    assert_close(
        &got,
        &expected,
        1e-5,
        0.0,
        "translation dx=+1 align_corners=true",
    );

    // Same expectation holds for the independent host reference.
    for y in 0..3 {
        for x in 0..3 {
            let gx = 2.0 * x as f32 / 2.0 - 1.0;
            let gy = 2.0 * y as f32 / 2.0 - 1.0;
            let host = host_bilinear_sample(&img_vals, 3, 3, gx + dx, gy, true);
            let i = y * 3 + x;
            assert!(
                (got[i] - host).abs() <= 1e-5,
                "host mismatch at ({y},{x}): got {} host {host}",
                got[i]
            );
        }
    }
}

/// Resize half-pixel mapping `2x2 -> 4x4` (`align_corners=false`, bilinear,
/// edge-clamped): expected values computed independently in-test from
/// `src = (dst + 0.5) * src_size / dst_size - 0.5`.
#[test]
fn resize_2x2_to_4x4_half_pixel_matches_host_reference() {
    let src = [1.0f32, 2.0, 3.0, 4.0];
    let img = tensor4(&src, [1, 1, 2, 2]);
    let out = resize(
        img,
        (4, 4),
        WarpOptions::default().with_align_corners(false),
    );
    assert_eq!(out.dims(), [1, 1, 4, 4]);

    let mut expected = Vec::with_capacity(16);
    for oy in 0..4 {
        for ox in 0..4 {
            let sy = ((oy as f32 + 0.5) * 2.0 / 4.0 - 0.5).clamp(0.0, 1.0);
            let sx = ((ox as f32 + 0.5) * 2.0 / 4.0 - 0.5).clamp(0.0, 1.0);
            // Convert unnormalized pixel index into normalized coord for the
            // host reference under the half-pixel convention:
            // i = ((g + 1) * size - 1) / 2  =>  g = (2*i + 1)/size - 1.
            let gx = (2.0 * sx + 1.0) / 2.0 - 1.0;
            let gy = (2.0 * sy + 1.0) / 2.0 - 1.0;
            expected.push(host_bilinear_sample(&src, 2, 2, gx, gy, false));
        }
    }
    // Analytic first row: [1.0, 1.25, 1.75, 2.0].
    assert!((expected[0] - 1.0).abs() < 1e-6);
    assert!((expected[1] - 1.25).abs() < 1e-6);
    assert!((expected[2] - 1.75).abs() < 1e-6);
    assert!((expected[3] - 2.0).abs() < 1e-6);

    assert_close(
        &to_vec(&out),
        &expected,
        1e-4,
        0.0,
        "resize 2x2->4x4 half-pixel",
    );
}

/// Resize corner-aligned mapping `2x2 -> 3x3` (`align_corners=true`, bilinear):
/// expected values computed independently in-test from
/// `src = dst * (src_size - 1) / (dst_size - 1)`.
#[test]
fn resize_2x2_to_3x3_align_corners_true_matches_host_reference() {
    let src = [1.0f32, 2.0, 3.0, 4.0];
    let img = tensor4(&src, [1, 1, 2, 2]);
    let out = resize(img, (3, 3), WarpOptions::default().with_align_corners(true));
    assert_eq!(out.dims(), [1, 1, 3, 3]);

    let mut expected = Vec::with_capacity(9);
    for oy in 0..3 {
        for ox in 0..3 {
            let sy = oy as f32 * (2.0 - 1.0) / (3.0 - 1.0);
            let sx = ox as f32 * (2.0 - 1.0) / (3.0 - 1.0);
            // Under align_corners=true: i = (g + 1)*(size - 1)/2
            // => g = 2*i/(size - 1) - 1.
            let gx = 2.0 * sx / (2.0 - 1.0) - 1.0;
            let gy = 2.0 * sy / (2.0 - 1.0) - 1.0;
            expected.push(host_bilinear_sample(&src, 2, 2, gx, gy, true));
        }
    }
    let analytic = [
        1.0f32, 1.5, 2.0, //
        2.0, 2.5, 3.0, //
        3.0, 3.5, 4.0,
    ];
    assert_close(
        &expected,
        &analytic,
        1e-6,
        0.0,
        "host resize corner analytic",
    );
    assert_close(
        &to_vec(&out),
        &analytic,
        1e-4,
        0.0,
        "resize 2x2->3x3 corner",
    );
}

/// `rot90` is counter-clockwise and `flip` mirrors on the expected axes;
/// exact tiny matrices.
#[test]
fn rot90_and_flip_exact_small_matrices() {
    // 2x2 input [[1,2],[3,4]].
    let m2 = tensor4(&[1.0f32, 2.0, 3.0, 4.0], [1, 1, 2, 2]);
    let r1 = rot90(m2.clone(), 1);
    assert_eq!(r1.dims(), [1, 1, 2, 2]);
    assert_close(
        &to_vec(&r1),
        &[2.0, 4.0, 1.0, 3.0],
        0.0,
        0.0,
        "rot90 k=1 2x2",
    );
    let r2 = rot90(m2.clone(), 2);
    assert_close(
        &to_vec(&r2),
        &[4.0, 3.0, 2.0, 1.0],
        0.0,
        0.0,
        "rot90 k=2 2x2",
    );
    let r3 = rot90(m2.clone(), 3);
    assert_close(
        &to_vec(&r3),
        &[3.0, 1.0, 4.0, 2.0],
        0.0,
        0.0,
        "rot90 k=3 2x2",
    );
    let r0 = rot90(m2.clone(), 0);
    assert_close(
        &to_vec(&r0),
        &[1.0, 2.0, 3.0, 4.0],
        0.0,
        0.0,
        "rot90 k=0 2x2",
    );
    // Negative k and k=4 reduce modulo 4: rot90(-1) == rot90(3), rot90(4) == id.
    let rm1 = rot90(m2.clone(), -1);
    assert_close(
        &to_vec(&rm1),
        &[3.0, 1.0, 4.0, 2.0],
        0.0,
        0.0,
        "rot90 k=-1 2x2",
    );
    let r4 = rot90(m2.clone(), 4);
    assert_close(
        &to_vec(&r4),
        &[1.0, 2.0, 3.0, 4.0],
        0.0,
        0.0,
        "rot90 k=4 2x2",
    );

    // 2x3 input [[1,2,3],[4,5,6]]; k=1 swaps H/W to 3x2 and rotates CCW.
    let m23 = tensor4(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [1, 1, 2, 3]);
    let r1 = rot90(m23.clone(), 1);
    assert_eq!(r1.dims(), [1, 1, 3, 2]);
    // CCW 90: [[3,6],[2,5],[1,4]] = columns read top-to-bottom, right to left.
    assert_close(
        &to_vec(&r1),
        &[3.0, 6.0, 2.0, 5.0, 1.0, 4.0],
        0.0,
        0.0,
        "rot90 k=1 2x3",
    );
    let r3 = rot90(m23.clone(), 3);
    assert_eq!(r3.dims(), [1, 1, 3, 2]);
    // 270 CCW / 90 CW: [[4,1],[5,2],[6,3]].
    assert_close(
        &to_vec(&r3),
        &[4.0, 1.0, 5.0, 2.0, 6.0, 3.0],
        0.0,
        0.0,
        "rot90 k=3 2x3",
    );
    let r2 = rot90(m23.clone(), 2);
    assert_eq!(r2.dims(), [1, 1, 2, 3]);
    assert_close(
        &to_vec(&r2),
        &[6.0, 5.0, 4.0, 3.0, 2.0, 1.0],
        0.0,
        0.0,
        "rot90 k=2 2x3",
    );

    // flip exact values.
    let fh = flip(m2.clone(), FlipAxis::Horizontal);
    assert_close(
        &to_vec(&fh),
        &[2.0, 1.0, 4.0, 3.0],
        0.0,
        0.0,
        "flip horizontal",
    );
    let fv = flip(m2.clone(), FlipAxis::Vertical);
    assert_close(
        &to_vec(&fv),
        &[3.0, 4.0, 1.0, 2.0],
        0.0,
        0.0,
        "flip vertical",
    );
    let fb = flip(m2.clone(), FlipAxis::Both);
    assert_close(&to_vec(&fb), &[4.0, 3.0, 2.0, 1.0], 0.0, 0.0, "flip both");

    let fh23 = flip(m23.clone(), FlipAxis::Horizontal);
    assert_close(
        &to_vec(&fh23),
        &[3.0, 2.0, 1.0, 6.0, 5.0, 4.0],
        0.0,
        0.0,
        "flip horizontal 2x3",
    );
    let fv23 = flip(m23.clone(), FlipAxis::Vertical);
    assert_close(
        &to_vec(&fv23),
        &[4.0, 5.0, 6.0, 1.0, 2.0, 3.0],
        0.0,
        0.0,
        "flip vertical 2x3",
    );
}

// ---------------------------------------------------------------------------
// 2. Parity fixtures loaded from tests/fixtures/parity.json
// ---------------------------------------------------------------------------

/// All `warp_affine` fixtures from `parity.json` (identity both conventions,
/// explicit one-pixel translation, scale-by-half), tolerance 1e-5.
#[test]
fn fixture_warp_affine_cases() {
    let f = fixture();
    let cases = f["warp_affine"].as_array().expect("warp_affine array");
    assert!(cases.len() >= 4, "expected at least 4 warp_affine fixtures");
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let shape = shape4(&case["image_shape"]);
        let img_vals = f32_vec(&case["image"]);
        let aff_vals = f32_vec(&case["affine"]);
        let out_hw_v = usize_vec(&case["out_hw"]);
        let out_hw = (out_hw_v[0], out_hw_v[1]);
        let align = case["align_corners"].as_bool().unwrap();
        let opts = fixture_options(
            case["interpolation"].as_str().unwrap_or("bilinear"),
            case["padding"].as_str().unwrap_or("zeros"),
            align,
        );
        let expected = f32_vec(&case["expected"]);
        let img = tensor4(&img_vals, shape);
        let aff = tensor3(&aff_vals, [shape[0], 2, 3]);
        let out = warp_affine(img, aff, out_hw, opts);
        assert_eq!(
            out.dims(),
            [shape[0], shape[1], out_hw.0, out_hw.1],
            "fixture {name}: output shape"
        );
        assert_close(
            &to_vec(&out),
            &expected,
            1e-5,
            0.0,
            &format!("fixture warp_affine/{name}"),
        );
    }
}

/// `remap` fixture: forward output 2.5, input gradient [0.25; 4], grid
/// gradient [1.0, 2.0] (see README derivation). Tolerances: 1e-4 forward,
/// 1e-3 gradients (f32 autodiff accumulation).
#[test]
fn fixture_remap_forward_and_gradients() {
    let f = fixture();
    let case = &f["remap"];
    let img_shape = shape4(&case["image_shape"]);
    let img_vals = f32_vec(&case["image"]);
    let grid_shape = shape4(&case["grid_shape"]);
    let grid_vals = f32_vec(&case["grid"]);
    let align = case["align_corners"].as_bool().unwrap();
    let opts = fixture_options(
        case["interpolation"].as_str().unwrap_or("bilinear"),
        case["padding"].as_str().unwrap_or("zeros"),
        align,
    );
    let expected_out = f32_vec(&case["expected_output"]);
    let expected_img_grad = f32_vec(&case["expected_input_grad"]);
    let expected_grid_grad = f32_vec(&case["expected_grid_grad"]);

    // Forward on the plain device.
    let img = tensor4(&img_vals, img_shape);
    let grid = tensor4(&grid_vals, grid_shape);
    let out = remap(img, grid, opts);
    assert_close(
        &to_vec(&out),
        &expected_out,
        1e-4,
        0.0,
        "fixture remap forward",
    );

    // Forward + backward on the autodiff device. The scalar loss is the single
    // output element (sum of the 1x1 output).
    let dev = autodiff_device();
    let img_ad = tensor4_on(&img_vals, img_shape, &dev).require_grad();
    let grid_ad = tensor4_on(&grid_vals, grid_shape, &dev).require_grad();
    let out_ad = remap(img_ad.clone(), grid_ad.clone(), opts);
    let loss = out_ad.sum();
    assert!(
        (scalar(&loss) - expected_out[0]).abs() < 1e-4,
        "fixture remap autodiff forward mismatch"
    );
    let grads = loss.backward();
    let g_img = to_vec(&img_ad.grad(&grads).expect("remap image gradient"));
    let g_grid = to_vec(&grid_ad.grad(&grads).expect("remap grid gradient"));
    assert_close(
        &g_img,
        &expected_img_grad,
        1e-3,
        0.0,
        "fixture remap input grad",
    );
    assert_close(
        &g_grid,
        &expected_grid_grad,
        1e-3,
        0.0,
        "fixture remap grid grad",
    );
}

/// `resize` fixtures (2x2->4x4 half-pixel and 2x2->3x3 corner-aligned) loaded
/// from `parity.json`, tolerance 1e-4.
#[test]
fn fixture_resize_cases() {
    let f = fixture();
    let cases = f["resize"].as_array().expect("resize array");
    assert!(cases.len() >= 2);
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let shape = shape4(&case["image_shape"]);
        let img_vals = f32_vec(&case["image"]);
        let out_hw_v = usize_vec(&case["out_hw"]);
        let align = case["align_corners"].as_bool().unwrap();
        let expected = f32_vec(&case["expected"]);
        let img = tensor4(&img_vals, shape);
        let out = resize(
            img,
            (out_hw_v[0], out_hw_v[1]),
            WarpOptions::default().with_align_corners(align),
        );
        assert_eq!(
            out.dims(),
            [shape[0], shape[1], out_hw_v[0], out_hw_v[1]],
            "fixture {name}: output shape"
        );
        assert_close(
            &to_vec(&out),
            &expected,
            1e-4,
            0.0,
            &format!("fixture resize/{name}"),
        );
    }
}

/// `gaussian_blur2d` fixtures: 3x3 sigma=1 impulse responses with Border and
/// Zeros padding, tolerance 1e-5.
#[test]
fn fixture_gaussian_blur2d_cases() {
    let f = fixture();
    let cases = f["gaussian_blur2d"]
        .as_array()
        .expect("gaussian_blur2d array");
    assert!(cases.len() >= 2);
    for case in cases {
        let name = case["name"].as_str().unwrap_or("<unnamed>");
        let shape = shape4(&case["image_shape"]);
        let img_vals = f32_vec(&case["image"]);
        let ks = usize_vec(&case["kernel_size"]);
        let sg = f32_vec(&case["sigma"]);
        let padding = parse_padding(case["padding"].as_str().unwrap());
        let expected = f32_vec(&case["expected"]);
        let img = tensor4(&img_vals, shape);
        let out = gaussian_blur2d(img, (ks[0], ks[1]), (sg[0], sg[1]), padding);
        assert_eq!(out.dims(), shape, "fixture {name}: output shape");
        assert_close(
            &to_vec(&out),
            &expected,
            1e-5,
            0.0,
            &format!("fixture gaussian_blur2d/{name}"),
        );
    }
}

/// `rgb_to_gray` fixture: exact BT.601 weights and channel gradients.
#[test]
fn fixture_rgb_to_gray_exact() {
    let f = fixture();
    let case = &f["rgb_to_gray"];
    let shape = shape4(&case["image_shape"]);
    let img_vals = f32_vec(&case["image"]);
    let expected = f32_vec(&case["expected"]);
    let img = tensor4(&img_vals, shape);
    let out = rgb_to_gray(img);
    assert_eq!(out.dims(), [shape[0], 1, shape[2], shape[3]]);
    assert_close(&to_vec(&out), &expected, 1e-6, 0.0, "fixture rgb_to_gray");

    // Channel weights: gradient of sum(gray) w.r.t. R/G/B is 0.299/0.587/0.114.
    let dev = autodiff_device();
    let img_ad = tensor4_on(&img_vals, shape, &dev).require_grad();
    let loss = rgb_to_gray(img_ad.clone()).sum();
    let grads = loss.backward();
    let g = to_vec(&img_ad.grad(&grads).expect("rgb_to_gray gradient"));
    let hw = shape[2] * shape[3];
    for i in 0..hw {
        assert!((g[i] - 0.299).abs() < 1e-5, "R weight at {i}: {}", g[i]);
        assert!(
            (g[hw + i] - 0.587).abs() < 1e-5,
            "G weight at {i}: {}",
            g[hw + i]
        );
        assert!(
            (g[2 * hw + i] - 0.114).abs() < 1e-5,
            "B weight at {i}: {}",
            g[2 * hw + i]
        );
    }
}

/// `sobel` and `laplacian` fixtures: exact hand-computed 3x3 Border-padded
/// responses.
#[test]
fn fixture_sobel_and_laplacian_exact() {
    let f = fixture();
    let case = &f["sobel_laplacian"];
    let shape = shape4(&case["image_shape"]);
    let img_vals = f32_vec(&case["image"]);
    let expected_gx = f32_vec(&case["sobel_gx"]);
    let expected_gy = f32_vec(&case["sobel_gy"]);
    let expected_lap = f32_vec(&case["laplacian"]);

    let img = tensor4(&img_vals, shape);
    let (gx, gy) = sobel(img.clone());
    assert_eq!(gx.dims(), shape);
    assert_eq!(gy.dims(), shape);
    assert_close(&to_vec(&gx), &expected_gx, 1e-5, 0.0, "fixture sobel gx");
    assert_close(&to_vec(&gy), &expected_gy, 1e-5, 0.0, "fixture sobel gy");

    let lap = laplacian(img);
    assert_close(&to_vec(&lap), &expected_lap, 1e-5, 0.0, "fixture laplacian");
}

/// `ssim` fixture: [1,1,3,3], window=3, sigma=1.0, reflect padding, biased stats.
/// Checks the per-pixel map and the scalar `1 - mean(map)` loss against the
/// stored host-reference values AND recomputes them from an independent
/// in-test host reference.
#[test]
fn fixture_ssim_map_and_loss() {
    let f = fixture();
    let case = &f["ssim"];
    let shape = shape4(&case["pred_shape"]);
    let pred_vals = f32_vec(&case["pred"]);
    let target_vals = f32_vec(&case["target"]);
    let window = case["window_size"].as_u64().unwrap() as usize;
    let sigma = case["sigma"].as_f64().unwrap() as f32;
    let expected_map = f32_vec(&case["expected_map"]);
    let expected_loss = case["expected_loss"].as_f64().unwrap() as f32;

    // Independent host SSIM reference (pure Rust, no tensors).
    let h = shape[2];
    let w = shape[3];
    let k = window;
    let center = (k as f32 - 1.0) / 2.0;
    let mut w1 = vec![0.0f32; k];
    let mut sum = 0.0f64;
    for i in 0..k {
        let d = i as f32 - center;
        let v = (-(d * d) / (2.0 * sigma * sigma)).exp();
        w1[i] = v;
        sum += v as f64;
    }
    for v in w1.iter_mut() {
        *v = (*v as f64 / sum) as f32;
    }
    let mut kernel = vec![0.0f32; k * k];
    for y in 0..k {
        for x in 0..k {
            kernel[y * k + x] = w1[y] * w1[x];
        }
    }
    let reflect = |i: isize, size: usize| -> usize {
        let last = size as isize - 1;
        (if i < 0 {
            -i
        } else if i > last {
            2 * last - i
        } else {
            i
        }) as usize
    };
    let conv_reflect = |src: &[f32]| -> Vec<f32> {
        let pad = k / 2;
        let mut out = vec![0.0f32; h * w];
        for y in 0..h {
            for x in 0..w {
                let mut acc = 0.0f32;
                for ky in 0..k {
                    let sy = reflect(y as isize + ky as isize - pad as isize, h);
                    for kx in 0..k {
                        let sx = reflect(x as isize + kx as isize - pad as isize, w);
                        acc += src[sy * w + sx] * kernel[ky * k + kx];
                    }
                }
                out[y * w + x] = acc;
            }
        }
        out
    };
    let mul = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x * y).collect() };
    let sub = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
    let c1 = 0.01f32 * 0.01f32;
    let c2 = 0.03f32 * 0.03f32;
    let mu_x = conv_reflect(&pred_vals);
    let mu_y = conv_reflect(&target_vals);
    let mu_x2 = conv_reflect(&mul(&pred_vals, &pred_vals));
    let mu_y2 = conv_reflect(&mul(&target_vals, &target_vals));
    let mu_xy = conv_reflect(&mul(&pred_vals, &target_vals));
    let sx2 = sub(&mu_x2, &mul(&mu_x, &mu_x));
    let sy2 = sub(&mu_y2, &mul(&mu_y, &mu_y));
    let sxy = sub(&mu_xy, &mul(&mu_x, &mu_y));
    let mut host_map = Vec::with_capacity(h * w);
    for i in 0..h * w {
        let num = (2.0 * mu_x[i] * mu_y[i] + c1) * (2.0 * sxy[i] + c2);
        let den = (mu_x[i] * mu_x[i] + mu_y[i] * mu_y[i] + c1) * (sx2[i] + sy2[i] + c2);
        host_map.push(num / den);
    }
    let host_mean: f32 = host_map.iter().sum::<f32>() / host_map.len() as f32;
    let host_loss = 1.0 - host_mean;

    assert_close(
        &host_map,
        &expected_map,
        1e-5,
        0.0,
        "fixture ssim host map vs JSON",
    );
    assert!(
        (host_loss - expected_loss).abs() < 1e-5,
        "fixture ssim host loss {host_loss} vs JSON {expected_loss}"
    );

    // Public API: ssim_map and ssim.
    let pred = tensor4(&pred_vals, shape);
    let target = tensor4(&target_vals, shape);
    let map = ssim_map(pred.clone(), target.clone(), window, sigma);
    assert_eq!(map.dims(), shape);
    assert_close(
        &to_vec(&map),
        &expected_map,
        1e-4,
        0.0,
        "fixture ssim_map vs JSON",
    );
    let loss = ssim(pred, target, window, sigma);
    assert!(
        (scalar(&loss) - expected_loss).abs() < 1e-4,
        "fixture ssim loss {} vs JSON {expected_loss}",
        scalar(&loss)
    );
}

/// `psnr` and `charbonnier` fixtures: exact analytic scalars.
#[test]
fn fixture_psnr_and_charbonnier_exact() {
    let f = fixture();

    // PSNR: pred=[1,2,3,4], target=0, max_val=4 -> 10*log10(16/7.5).
    let p = &f["psnr"];
    let shape = shape4(&p["shape"]);
    let pred_vals = f32_vec(&p["pred"]);
    let target_vals = f32_vec(&p["target"]);
    let max_val = p["max_val"].as_f64().unwrap() as f32;
    let expected = p["expected"].as_f64().unwrap() as f32;
    let out = psnr(
        tensor4(&pred_vals, shape),
        tensor4(&target_vals, shape),
        max_val,
    );
    assert!(
        (scalar(&out) - expected).abs() < 1e-4,
        "fixture psnr: got {} expected {expected}",
        scalar(&out)
    );

    // Charbonnier: mean(sqrt(diff^2 + eps^2)) for each listed eps.
    let c = &f["charbonnier"];
    let shape = shape4(&c["shape"]);
    let pred_vals = f32_vec(&c["pred"]);
    let target_vals = f32_vec(&c["target"]);
    let cases = c["cases"].as_array().expect("charbonnier cases");
    assert!(cases.len() >= 2);
    for case in cases {
        let eps = case["eps"].as_f64().unwrap() as f32;
        let expected = case["expected"].as_f64().unwrap() as f32;
        let out = charbonnier(
            tensor4(&pred_vals, shape),
            tensor4(&target_vals, shape),
            eps,
        );
        assert!(
            (scalar(&out) - expected).abs() < 1e-4,
            "fixture charbonnier eps={eps}: got {} expected {expected}",
            scalar(&out)
        );
    }
}
