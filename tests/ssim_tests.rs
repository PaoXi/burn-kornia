//! Tests for differentiable SSIM / MS-SSIM losses.
//!
//! Forward parity is checked against an independent host-side (pure Rust `Vec<f32>`)
//! reference implementation of the Gaussian-window SSIM and 5-scale MS-SSIM formulas.
//! Gradients are checked against central finite differences in f32 with `eps = 1e-2`
//! (smooth quadratic-rational loss; tolerance documented at each check).

mod common;

use burn_kornia::losses::{ms_ssim, ssim, ssim_map};
use common::*;

// ---------------------------------------------------------------------------
// Host-side reference implementation (no tensor library involved)
// ---------------------------------------------------------------------------

fn host_gaussian_1d(k: usize, sigma: f32) -> Vec<f32> {
    let center = (k as f32 - 1.0) / 2.0;
    let raw: Vec<f64> = (0..k)
        .map(|i| {
            let d = i as f32 - center;
            ((-(d * d)) / (2.0 * sigma * sigma)).exp() as f64
        })
        .collect();
    let sum: f64 = raw.iter().sum();
    raw.into_iter().map(|v| (v / sum) as f32).collect()
}

fn host_gaussian_2d(k: usize, sigma: f32) -> Vec<f32> {
    let w1 = host_gaussian_1d(k, sigma);
    let mut out = vec![0.0f32; k * k];
    for y in 0..k {
        for x in 0..k {
            out[y * k + x] = w1[y] * w1[x];
        }
    }
    out
}

/// Mirror an out-of-range index back into `0..size` around the edge pixels.
fn reflect(mut i: isize, size: usize) -> usize {
    let last = size as isize - 1;
    if last == 0 {
        return 0;
    }
    while i < 0 || i > last {
        i = if i < 0 { -i } else { 2 * last - i };
    }
    i as usize
}

/// Reflect-padded 2D convolution with a `k x k` kernel, stride 1, same spatial size.
fn host_conv2d(src: &[f32], h: usize, w: usize, kernel: &[f32], k: usize) -> Vec<f32> {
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
}

/// Host SSIM map from explicit pred/target channel slices.
fn host_ssim_channel(
    x: &[f32],
    y: &[f32],
    h: usize,
    w: usize,
    kernel: &[f32],
    k: usize,
) -> Vec<f32> {
    let c1 = 0.01f32 * 0.01f32;
    let c2 = 0.03f32 * 0.03f32;
    let xx: Vec<f32> = x.iter().map(|v| v * v).collect();
    let yy: Vec<f32> = y.iter().map(|v| v * v).collect();
    let xy: Vec<f32> = x.iter().zip(y).map(|(a, b)| a * b).collect();
    let mu_x = host_conv2d(x, h, w, kernel, k);
    let mu_y = host_conv2d(y, h, w, kernel, k);
    let mu_x2 = host_conv2d(&xx, h, w, kernel, k);
    let mu_y2 = host_conv2d(&yy, h, w, kernel, k);
    let mu_xy = host_conv2d(&xy, h, w, kernel, k);
    (0..h * w)
        .map(|i| {
            let mx = mu_x[i];
            let my = mu_y[i];
            let sx2 = mu_x2[i] - mx * mx;
            let sy2 = mu_y2[i] - my * my;
            let sxy = mu_xy[i] - mx * my;
            ((2.0 * mx * my + c1) * (2.0 * sxy + c2))
                / ((mx * mx + my * my + c1) * (sx2 + sy2 + c2))
        })
        .collect()
}

fn host_ssim_map_all(
    pred: &[f32],
    target: &[f32],
    shape: [usize; 4],
    k: usize,
    sigma: f32,
) -> Vec<f32> {
    let [n, c, h, w] = shape;
    let kernel = host_gaussian_2d(k, sigma);
    let mut out = Vec::with_capacity(n * c * h * w);
    for nc in 0..(n * c) {
        let off = nc * h * w;
        out.extend(host_ssim_channel(
            &pred[off..off + h * w],
            &target[off..off + h * w],
            h,
            w,
            &kernel,
            k,
        ));
    }
    out
}

fn host_mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len() as f32
}

fn host_avg_pool2x2(data: &[f32], shape: [usize; 4]) -> (Vec<f32>, [usize; 4]) {
    let [n, c, h, w] = shape;
    let oh = h / 2;
    let ow = w / 2;
    let mut out = vec![0.0f32; n * c * oh * ow];
    for nc in 0..(n * c) {
        let src = &data[nc * h * w..(nc + 1) * h * w];
        for y in 0..oh {
            for x in 0..ow {
                let v = src[(2 * y) * w + 2 * x]
                    + src[(2 * y) * w + 2 * x + 1]
                    + src[(2 * y + 1) * w + 2 * x]
                    + src[(2 * y + 1) * w + 2 * x + 1];
                out[nc * oh * ow + y * ow + x] = v / 4.0;
            }
        }
    }
    (out, [n, c, oh, ow])
}

/// Host MS-SSIM loss `1 - MS-SSIM` replicating the 5-scale formula.
fn host_ms_ssim(pred: &[f32], target: &[f32], shape: [usize; 4], k: usize, sigma: f32) -> f32 {
    let weights = [0.0448f32, 0.2856, 0.3001, 0.2363, 0.1333];
    let kernel = host_gaussian_2d(k, sigma);
    let c1 = 0.01f32 * 0.01f32;
    let c2 = 0.03f32 * 0.03f32;
    let [n, c, h, w] = shape;
    let mut x = pred.to_vec();
    let mut y = target.to_vec();
    let mut cur_shape = [n, c, h, w];
    let mut ms = 1.0f32;
    for scale in 0..5 {
        let [n, c, h, w] = cur_shape;
        let mut cs_all = Vec::with_capacity(n * c * h * w);
        let mut l_all = Vec::with_capacity(n * c * h * w);
        for nc in 0..(n * c) {
            let off = nc * h * w;
            let xs = &x[off..off + h * w];
            let ys = &y[off..off + h * w];
            let xx: Vec<f32> = xs.iter().map(|v| v * v).collect();
            let yy: Vec<f32> = ys.iter().map(|v| v * v).collect();
            let xy: Vec<f32> = xs.iter().zip(ys).map(|(a, b)| a * b).collect();
            let mu_x = host_conv2d(xs, h, w, &kernel, k);
            let mu_y = host_conv2d(ys, h, w, &kernel, k);
            let mu_x2 = host_conv2d(&xx, h, w, &kernel, k);
            let mu_y2 = host_conv2d(&yy, h, w, &kernel, k);
            let mu_xy = host_conv2d(&xy, h, w, &kernel, k);
            for i in 0..h * w {
                let mx = mu_x[i];
                let my = mu_y[i];
                let sx2 = mu_x2[i] - mx * mx;
                let sy2 = mu_y2[i] - my * my;
                let sxy = mu_xy[i] - mx * my;
                cs_all.push((2.0 * sxy + c2) / (sx2 + sy2 + c2));
                l_all.push((2.0 * mx * my + c1) / (mx * mx + my * my + c1));
            }
        }
        let mean_cs = host_mean(&cs_all);
        let term = if scale == 4 {
            let mean_l = host_mean(&l_all);
            (mean_l * mean_cs).powf(weights[scale])
        } else {
            mean_cs.powf(weights[scale])
        };
        ms *= term;
        if scale < 4 {
            let (px, sh) = host_avg_pool2x2(&x, cur_shape);
            let (py, _) = host_avg_pool2x2(&y, cur_shape);
            x = px;
            y = py;
            cur_shape = sh;
        }
    }
    1.0 - ms
}

// ---------------------------------------------------------------------------
// Deterministic data helpers
// ---------------------------------------------------------------------------

fn pattern(shape: [usize; 4], seed: u32) -> Vec<f32> {
    let total: usize = shape.iter().product();
    let mut s = seed.wrapping_mul(286293355).wrapping_add(303700049);
    (0..total)
        .map(|i| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = ((s >> 8) & 0xFFFF) as f32 / 65535.0;
            // Smooth-ish deterministic signal in [0.05, 0.95]
            0.05 + 0.9 * (0.6 * r + 0.4 * (((i % 7) as f32) / 6.0))
        })
        .collect()
}

fn grads_for_ssim(
    pred_data: &[f32],
    target_data: &[f32],
    shape: [usize; 4],
    k: usize,
    sigma: f32,
) -> (Vec<f32>, Vec<f32>) {
    let device = autodiff_device();
    let pred = tensor4_on(pred_data, shape, &device).require_grad();
    let target = tensor4_on(target_data, shape, &device).require_grad();
    let loss = ssim(pred.clone(), target.clone(), k, sigma);
    let grads = loss.backward();
    let gp = pred
        .grad(&grads)
        .expect("pred grad")
        .to_data()
        .try_to_vec::<f32>()
        .unwrap();
    let gt = target
        .grad(&grads)
        .expect("target grad")
        .to_data()
        .try_to_vec::<f32>()
        .unwrap();
    (gp, gt)
}

// ---------------------------------------------------------------------------
// SSIM forward parity against independent host reference
// ---------------------------------------------------------------------------

#[test]
fn ssim_map_matches_host_reference_small() {
    // [1,1,4,4], window=3, sigma=1.0. Host reference is computed in f32 with the
    // same reflect-padded 2D Gaussian formula; tolerance atol=1e-4, rtol=1e-4.
    let shape = [1, 1, 4, 4];
    let pred = pattern(shape, 1);
    let target = pattern(shape, 2);
    let expected = host_ssim_map_all(&pred, &target, shape, 3, 1.0);

    let map = ssim_map(tensor4(&pred, shape), tensor4(&target, shape), 3, 1.0);
    let actual = to_vec(&map);
    assert_eq!(actual.len(), expected.len());
    assert_close(
        &actual,
        &expected,
        1e-4,
        1e-4,
        "ssim_map [1,1,4,4] k=3 sigma=1",
    );
}

#[test]
fn ssim_map_matches_host_reference_multi_channel_asymmetric() {
    // [2,2,5,6], window=5, sigma=1.5: exercises batch, multiple channels and
    // non-square spatial dims. Tolerance atol=2e-4, rtol=2e-4 (f32 accumulation).
    let shape = [2, 2, 5, 6];
    let pred = pattern(shape, 3);
    let target = pattern(shape, 4);
    let expected = host_ssim_map_all(&pred, &target, shape, 5, 1.5);

    let map = ssim_map(tensor4(&pred, shape), tensor4(&target, shape), 5, 1.5);
    let actual = to_vec(&map);
    assert_close(
        &actual,
        &expected,
        2e-4,
        2e-4,
        "ssim_map [2,2,5,6] k=5 sigma=1.5",
    );
}

#[test]
fn ssim_scalar_matches_host_reference() {
    let shape = [1, 2, 6, 5];
    let pred = pattern(shape, 5);
    let target = pattern(shape, 6);
    let expected_map = host_ssim_map_all(&pred, &target, shape, 3, 0.8);
    let expected_loss = 1.0 - host_mean(&expected_map);

    let loss = ssim(tensor4(&pred, shape), tensor4(&target, shape), 3, 0.8);
    let got = scalar(&loss);
    assert!(
        (got - expected_loss).abs() <= 1e-4 + 1e-4 * expected_loss.abs(),
        "ssim loss parity: got {got}, expected {expected_loss}"
    );

    // `ssim` must equal `1 - mean(ssim_map)` on the same inputs.
    let map_mean = scalar(&ssim_map(tensor4(&pred, shape), tensor4(&target, shape), 3, 0.8).mean());
    assert!(
        (got - (1.0 - map_mean)).abs() < 1e-6,
        "ssim vs 1 - mean(ssim_map)"
    );
}

#[test]
fn ssim_identical_image_smooth_and_constant() {
    // Constant image: variance is 0, so map = (2 mu^2 + C1)/(2 mu^2 + C1) * C2/C2 = 1 everywhere.
    let shape = [1, 1, 6, 6];
    let data = vec![0.5f32; 36];
    let map = ssim_map(tensor4(&data, shape), tensor4(&data, shape), 3, 1.0);
    let m = to_vec(&map);
    assert_close(&m, &[1.0f32; 36], 1e-4, 0.0, "constant image");

    // Smooth linear ramp: away from the borders the local window sees a locally
    // similar gradient, and for x == y the map is exactly 1 by symmetry.
    let ramp: Vec<f32> = (0..36).map(|i| 0.1 + 0.8 * (i as f32) / 35.0).collect();
    let ramp_map = to_vec(&ssim_map(
        tensor4(&ramp, shape),
        tensor4(&ramp, shape),
        3,
        1.0,
    ));
    // x == y => mu_x == mu_y, sigma_x2 == sigma_y2, sigma_xy == sigma_x2
    // => map = ((2 mu^2 + C1)(2 sigma^2 + C2))/((2 mu^2 + C1)(2 sigma^2 + C2)) = 1 everywhere.
    assert_close(
        &ramp_map,
        &[1.0f32; 36],
        1e-4,
        1e-4,
        "identical ramp map == 1",
    );

    let loss = scalar(&ssim(tensor4(&ramp, shape), tensor4(&ramp, shape), 3, 1.0));
    assert!(
        loss.is_finite() && loss.abs() < 1e-4,
        "identical loss ~ 0, got {loss}"
    );
}

#[test]
fn ssim_symmetry_and_different_gt_identical() {
    let shape = [1, 1, 6, 6];
    let a = pattern(shape, 7);
    let b = pattern(shape, 8);
    let la = scalar(&ssim(tensor4(&a, shape), tensor4(&b, shape), 3, 1.0));
    let lb = scalar(&ssim(tensor4(&b, shape), tensor4(&a, shape), 3, 1.0));
    assert!((la - lb).abs() < 1e-5, "symmetry: {la} vs {lb}");

    let l_ident = scalar(&ssim(tensor4(&a, shape), tensor4(&a, shape), 3, 1.0));
    assert!(
        la > l_ident,
        "different-image loss {la} should exceed identical loss {l_ident}"
    );
    assert!(la.is_finite());
}

// ---------------------------------------------------------------------------
// SSIM gradient checks (central FD, eps = 1e-2 on f32 scalar loss)
// ---------------------------------------------------------------------------

#[test]
fn ssim_grad_matches_finite_difference() {
    // Smooth rational loss; central FD with eps=1e-2 in f32 has truncation
    // O(eps^2)~1e-4 and roundoff ~1e-5/eps. Tolerance atol=1e-2, rtol=2e-2
    // absorbs f32 cancellation across the 3x3 window sums.
    let shape = [1, 1, 4, 4];
    let pred = pattern(shape, 11);
    let target = pattern(shape, 12);
    let (gp, gt) = grads_for_ssim(&pred, &target, shape, 3, 1.0);

    let fd_pred = central_diff(&pred, 1e-2, |p| {
        scalar(&ssim(tensor4(p, shape), tensor4(&target, shape), 3, 1.0))
    });
    let fd_target = central_diff(&target, 1e-2, |t| {
        scalar(&ssim(tensor4(&pred, shape), tensor4(t, shape), 3, 1.0))
    });

    assert_grad_close(
        &gp,
        &fd_pred,
        1e-2,
        2e-2,
        "ssim grad wrt pred [1,1,4,4] k=3",
    );
    assert_grad_close(
        &gt,
        &fd_target,
        1e-2,
        2e-2,
        "ssim grad wrt target [1,1,4,4] k=3",
    );
}

#[test]
fn ssim_map_grad_through_weighted_sum() {
    // Differentiate sum(ssim_map * w) with a fixed non-uniform weight map,
    // checking autodiff gradients wrt pred and target against central FD.
    let shape = [1, 1, 4, 4];
    let pred = pattern(shape, 13);
    let target = pattern(shape, 14);
    let weights: Vec<f32> = (0..16).map(|i| 0.25 + 0.1 * i as f32).collect();

    let device = autodiff_device();
    let p_leaf = tensor4_on(&pred, shape, &device).require_grad();
    let t_leaf = tensor4_on(&target, shape, &device).require_grad();
    let w_t = tensor4_on(&weights, shape, &device);
    let map = ssim_map(p_leaf.clone(), t_leaf.clone(), 3, 1.0);
    let loss = (map * w_t).sum();
    let grads = loss.backward();
    let gp = p_leaf
        .grad(&grads)
        .expect("pred grad")
        .to_data()
        .try_to_vec::<f32>()
        .unwrap();
    let gt = t_leaf
        .grad(&grads)
        .expect("target grad")
        .to_data()
        .try_to_vec::<f32>()
        .unwrap();

    let fd_pred = central_diff(&pred, 1e-2, |p| {
        let m = ssim_map(tensor4(p, shape), tensor4(&target, shape), 3, 1.0);
        let prod: Vec<f32> = to_vec(&m)
            .iter()
            .zip(&weights)
            .map(|(a, b)| a * b)
            .collect();
        prod.iter().sum()
    });
    let fd_target = central_diff(&target, 1e-2, |t| {
        let m = ssim_map(tensor4(&pred, shape), tensor4(t, shape), 3, 1.0);
        let prod: Vec<f32> = to_vec(&m)
            .iter()
            .zip(&weights)
            .map(|(a, b)| a * b)
            .collect();
        prod.iter().sum()
    });

    assert_grad_close(
        &gp,
        &fd_pred,
        2e-2,
        2e-2,
        "ssim_map weighted-sum grad wrt pred",
    );
    assert_grad_close(
        &gt,
        &fd_target,
        2e-2,
        2e-2,
        "ssim_map weighted-sum grad wrt target",
    );
}

// ---------------------------------------------------------------------------
// MS-SSIM forward parity / behaviour
// ---------------------------------------------------------------------------

#[test]
fn ms_ssim_matches_host_reference() {
    // [1,1,16,16], window=3, sigma=1.0. Host reference replicates the exact
    // 5-scale formula (avg_pool2d 2x2/stride 2, scalar means, weights).
    // Tolerance atol=2e-4, rtol=2e-4 (f32 powf accumulation).
    let shape = [1, 1, 16, 16];
    let pred = pattern(shape, 21);
    let target = pattern(shape, 22);
    let expected = host_ms_ssim(&pred, &target, shape, 3, 1.0);

    let loss = ms_ssim(tensor4(&pred, shape), tensor4(&target, shape), 3, 1.0);
    let got = scalar(&loss);
    assert!(
        (got - expected).abs() <= 2e-4 + 2e-4 * expected.abs(),
        "ms_ssim parity: got {got}, expected {expected}"
    );
}

#[test]
fn ms_ssim_identical_symmetry_and_different() {
    let shape = [1, 1, 16, 16];
    let a = pattern(shape, 31);
    let b = pattern(shape, 32);
    let ident = scalar(&ms_ssim(tensor4(&a, shape), tensor4(&a, shape), 3, 1.0));
    assert!(ident.is_finite(), "identical ms_ssim must be finite");
    assert!(
        ident.abs() < 1e-3,
        "identical ms_ssim should be ~0, got {ident}"
    );

    let ab = scalar(&ms_ssim(tensor4(&a, shape), tensor4(&b, shape), 3, 1.0));
    let ba = scalar(&ms_ssim(tensor4(&b, shape), tensor4(&a, shape), 3, 1.0));
    assert!(ab.is_finite());
    assert!(
        ab > ident,
        "different-image ms_ssim {ab} should exceed identical {ident}"
    );
    assert!((ab - ba).abs() < 1e-5, "ms_ssim symmetry: {ab} vs {ba}");

    // Multi-batch/channel shape also works (H=W=16, N=2, C=2).
    let shape2 = [2, 2, 16, 16];
    let p = pattern(shape2, 33);
    let t = pattern(shape2, 34);
    let got = scalar(&ms_ssim(tensor4(&p, shape2), tensor4(&t, shape2), 3, 1.0));
    let expected = host_ms_ssim(&p, &t, shape2, 3, 1.0);
    assert!(
        (got - expected).abs() <= 3e-4,
        "ms_ssim [2,2,16,16] parity: {got} vs {expected}"
    );
}

#[test]
fn ms_ssim_grad_matches_finite_difference_sampled_indices() {
    // Full 256-index central FD on 5-scale MS-SSIM would be slow, so compare
    // autodiff gradients against central FD (eps=1e-2) at a deterministic sample
    // of 8 indices per input. Tolerance atol=2e-2, rtol=3e-2: f32 cancellation
    // is amplified because MS-SSIM is a product of 5 small powers and each
    // pooled scale sums many f32 terms; eps=1e-2 keeps roundoff bounded.
    let shape = [1, 1, 16, 16];
    let pred = pattern(shape, 41);
    let target = pattern(shape, 42);

    let device = autodiff_device();
    let p_leaf = tensor4_on(&pred, shape, &device).require_grad();
    let t_leaf = tensor4_on(&target, shape, &device).require_grad();
    let loss = ms_ssim(p_leaf.clone(), t_leaf.clone(), 3, 1.0);
    let grads = loss.backward();
    let gp = p_leaf
        .grad(&grads)
        .expect("pred grad")
        .to_data()
        .try_to_vec::<f32>()
        .unwrap();
    let gt = t_leaf
        .grad(&grads)
        .expect("target grad")
        .to_data()
        .try_to_vec::<f32>()
        .unwrap();

    let sample = [0usize, 17, 51, 84, 127, 160, 201, 255];
    let eps = 1e-2;
    let mut fd_p = Vec::new();
    let mut ad_p = Vec::new();
    let mut fd_t = Vec::new();
    let mut ad_t = Vec::new();
    for &idx in &sample {
        let mut xp = pred.clone();
        let mut xm = pred.clone();
        xp[idx] += eps;
        xm[idx] -= eps;
        let vp = scalar(&ms_ssim(
            tensor4(&xp, shape),
            tensor4(&target, shape),
            3,
            1.0,
        ));
        let vm = scalar(&ms_ssim(
            tensor4(&xm, shape),
            tensor4(&target, shape),
            3,
            1.0,
        ));
        fd_p.push((vp - vm) / (2.0 * eps));
        ad_p.push(gp[idx]);

        let mut yp = target.clone();
        let mut ym = target.clone();
        yp[idx] += eps;
        ym[idx] -= eps;
        let vp = scalar(&ms_ssim(tensor4(&pred, shape), tensor4(&yp, shape), 3, 1.0));
        let vm = scalar(&ms_ssim(tensor4(&pred, shape), tensor4(&ym, shape), 3, 1.0));
        fd_t.push((vp - vm) / (2.0 * eps));
        ad_t.push(gt[idx]);
    }
    assert_grad_close(&ad_p, &fd_p, 2e-2, 3e-2, "ms_ssim sampled grad wrt pred");
    assert_grad_close(&ad_t, &fd_t, 2e-2, 3e-2, "ms_ssim sampled grad wrt target");
}

// ---------------------------------------------------------------------------
// Panic / precondition tests
// ---------------------------------------------------------------------------

#[test]
#[should_panic(expected = "ssim: pred and target must have the same shape")]
fn ssim_panics_on_shape_mismatch() {
    let a = tensor4(&[0.5f32; 16], [1, 1, 4, 4]);
    let b = tensor4(&[0.5f32; 16], [1, 1, 2, 8]);
    let _ = ssim(a, b, 3, 1.0);
}

#[test]
#[should_panic(expected = "window_size must be positive and odd")]
fn ssim_panics_on_even_window() {
    let a = tensor4(&[0.5f32; 16], [1, 1, 4, 4]);
    let b = tensor4(&[0.5f32; 16], [1, 1, 4, 4]);
    let _ = ssim(a, b, 4, 1.0);
}

#[test]
#[should_panic(expected = "window_size must be positive and odd")]
fn ssim_map_panics_on_zero_window() {
    let a = tensor4(&[0.5f32; 16], [1, 1, 4, 4]);
    let b = tensor4(&[0.5f32; 16], [1, 1, 4, 4]);
    let _ = ssim_map(a, b, 0, 1.0);
}

#[test]
#[should_panic(expected = "sigma must be positive and finite")]
fn ssim_panics_on_zero_sigma() {
    let a = tensor4(&[0.5f32; 16], [1, 1, 4, 4]);
    let b = tensor4(&[0.5f32; 16], [1, 1, 4, 4]);
    let _ = ssim(a, b, 3, 0.0);
}

#[test]
#[should_panic(expected = "sigma must be positive and finite")]
fn ssim_panics_on_negative_sigma() {
    let a = tensor4(&[0.5f32; 16], [1, 1, 4, 4]);
    let b = tensor4(&[0.5f32; 16], [1, 1, 4, 4]);
    let _ = ssim(a, b, 3, -1.0);
}

#[test]
#[should_panic(expected = "ms_ssim: input spatial dimensions must be >= 16x16")]
fn ms_ssim_panics_on_small_input() {
    let a = tensor4(&vec![0.5f32; 64], [1, 1, 8, 8]);
    let b = tensor4(&vec![0.5f32; 64], [1, 1, 8, 8]);
    let _ = ms_ssim(a, b, 3, 1.0);
}

#[test]
#[should_panic(expected = "ms_ssim: pred and target must have the same shape")]
fn ms_ssim_panics_on_shape_mismatch() {
    let a = tensor4(&vec![0.5f32; 256], [1, 1, 16, 16]);
    let b = tensor4(&vec![0.5f32; 128], [1, 1, 8, 16]);
    let _ = ms_ssim(a, b, 3, 1.0);
}

#[test]
#[should_panic(expected = "ms_ssim: window_size must be positive and odd")]
fn ms_ssim_panics_on_even_window() {
    let a = tensor4(&vec![0.5f32; 256], [1, 1, 16, 16]);
    let b = tensor4(&vec![0.5f32; 256], [1, 1, 16, 16]);
    let _ = ms_ssim(a, b, 2, 1.0);
}

// ---------------------------------------------------------------------------
// Edge guards: signed / anti-correlated inputs keep MS-SSIM finite
// ---------------------------------------------------------------------------

/// Anti-correlated inputs (`target = -pred`) with signed values in [-0.5, 0.5]:
/// the raw mean cs can go negative, so each scalar base is floored to 1e-6
/// before the fractional power. Loss and gradients must stay finite.
#[test]
fn ms_ssim_anti_correlated_signed_inputs_finite() {
    let shape = [1, 1, 16, 16];
    let pred: Vec<f32> = (0..256).map(|i| ((i % 17) as f32 - 8.0) / 16.0).collect();
    let target: Vec<f32> = pred.iter().map(|v| -v).collect();

    let loss_plain = scalar(&ms_ssim(
        tensor4(&pred, shape),
        tensor4(&target, shape),
        3,
        1.0,
    ));
    assert!(
        loss_plain.is_finite(),
        "anti-correlated ms_ssim loss must be finite, got {loss_plain}"
    );

    // Autodiff gradients w.r.t. pred must be finite as well.
    let dev = autodiff_device();
    let p_leaf = tensor4_on(&pred, shape, &dev).require_grad();
    let t_leaf = tensor4_on(&target, shape, &dev).require_grad();
    let loss = ms_ssim(p_leaf.clone(), t_leaf.clone(), 3, 1.0);
    let val = scalar(&loss);
    assert!(
        val.is_finite(),
        "anti-correlated ms_ssim autodiff loss finite"
    );
    let grads = loss.backward();
    let gp = to_vec(&p_leaf.grad(&grads).expect("pred grad"));
    let gt = to_vec(&t_leaf.grad(&grads).expect("target grad"));
    assert!(
        gp.iter().all(|g| g.is_finite()),
        "anti-correlated ms_ssim pred grad must be finite"
    );
    assert!(
        gt.iter().all(|g| g.is_finite()),
        "anti-correlated ms_ssim target grad must be finite"
    );
}

/// Constant opposite-sign inputs exercise the last-scale `mean(l)*mean(cs)`
/// base (negative luminance product) as well as the per-scale cs base.
#[test]
fn ms_ssim_constant_opposite_sign_finite() {
    let shape = [1, 1, 16, 16];
    let pred = vec![-0.5f32; 256];
    let target = vec![0.5f32; 256];
    let val = scalar(&ms_ssim(
        tensor4(&pred, shape),
        tensor4(&target, shape),
        3,
        1.0,
    ));
    assert!(
        val.is_finite(),
        "constant opposite-sign ms_ssim must be finite, got {val}"
    );
}
