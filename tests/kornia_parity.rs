//! Forward and gradient parity against real PyTorch / Kornia outputs.
//!
//! The references in `fixtures/kornia.json` come from `fixtures/generate_kornia.py`.
//! No Python is needed to run these tests.

mod common;

use burn::tensor::Tensor;
use burn_kornia::{
    bilateral_blur, build_pyramid, canny, crop, depth_smoothness_loss, depth_to_3d,
    elastic_transform2d, flip, gaussian_blur2d, get_perspective_transform, get_tps_transform, psnr,
    pyrdown, random_affine, random_gaussian_blur, random_perspective, random_resized_crop,
    random_thin_plate_spline, remap, resize, resize_antialiased, rgb_to_gray, rot90, sobel,
    ssim_map, total_variation, unsharp_mask, warp_affine, warp_frame_depth, warp_image_tps,
    warp_perspective, CannyOptions, ColorDistance, ElasticOptions, FlipAxis, PaddingMode,
    RandomAffineConfig, RandomGaussianBlurConfig, RandomPerspectiveConfig, RandomResizedCropConfig,
    RandomThinPlateSplineConfig, Reduction, WarpOptions,
};
use common::{assert_close, autodiff_device, tensor3_on, tensor4_on, to_vec};
use serde_json::Value;

const FORWARD_ATOL: f32 = 2e-5;
const GRAD_ATOL: f32 = 1e-4;
const GRAD_RTOL: f32 = 1e-3;

fn floats(v: &Value) -> Vec<f32> {
    v["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

fn shape<const D: usize>(v: &Value) -> [usize; D] {
    let dims: Vec<usize> = v["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect();
    dims.try_into().unwrap()
}

fn usize_pair(v: &Value) -> (usize, usize) {
    (
        v[0].as_u64().unwrap() as usize,
        v[1].as_u64().unwrap() as usize,
    )
}

fn padding(params: &Value) -> PaddingMode {
    match params["padding"].as_str().unwrap() {
        "zeros" => PaddingMode::Zeros,
        "border" => PaddingMode::Border,
        "reflection" => PaddingMode::Reflection,
        other => panic!("unknown padding {other}"),
    }
}

fn options(params: &Value) -> WarpOptions {
    WarpOptions::new()
        .with_padding(padding(params))
        .with_align_corners(params["align_corners"].as_bool().unwrap())
}

fn input4(case: &Value, name: &str) -> Tensor<4> {
    let v = &case["inputs"][name];
    tensor4_on(&floats(v), shape(v), &autodiff_device()).require_grad()
}

fn matrix(case: &Value) -> Tensor<3> {
    let v = &case["inputs"]["matrix"];
    tensor3_on(&floats(v), shape(v), &autodiff_device()).require_grad()
}

fn check_forward<const D: usize>(case: &Value, out: &Tensor<D>, ctx: &str) {
    assert_eq!(out.dims(), shape::<D>(&case["output"]), "{ctx}: shape");
    assert_close(
        &to_vec(out),
        &floats(&case["output"]),
        FORWARD_ATOL,
        1e-5,
        ctx,
    );
}

fn check_grad(case: &Value, name: &str, grad: Vec<f32>, ctx: &str) {
    assert_close(
        &grad,
        &floats(&case["grads"][name]),
        GRAD_ATOL,
        GRAD_RTOL,
        &format!("{ctx}: grad {name}"),
    );
}

/// Run every stored case of `op`, comparing output and all input gradients.
fn check(op: &str, run: impl Fn(&Value) -> (Tensor<4>, Vec<(&'static str, Tensor<4>)>)) {
    check_with_matrix(op, |case| {
        let (out, inputs) = run(case);
        (out, inputs, None)
    });
}

type Run = (Tensor<4>, Vec<(&'static str, Tensor<4>)>, Option<Tensor<3>>);

fn check_with_matrix(op: &str, run: impl Fn(&Value) -> Run) {
    let root: Value = serde_json::from_str(include_str!("fixtures/kornia.json")).unwrap();
    let cases: Vec<&Value> = root["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c["op"] == op)
        .collect();
    assert!(!cases.is_empty(), "no fixtures for {op}");
    for case in cases {
        let ctx = format!("{op} {} vs {}", case["params"], case["source"]);
        let (out, inputs, matrix) = run(case);
        check_forward(case, &out, &ctx);
        let w = &case["weight"];
        let weight = tensor4_on(&floats(w), shape(w), &autodiff_device());
        let grads = (out * weight).sum().backward();
        for (name, input) in inputs {
            check_grad(case, name, to_vec(&input.grad(&grads).unwrap()), &ctx);
        }
        if let Some(m) = matrix {
            check_grad(case, "matrix", to_vec(&m.grad(&grads).unwrap()), &ctx);
        }
    }
}

fn check_image(op: &str, run: impl Fn(Tensor<4>, &Value) -> Tensor<4>) {
    check(op, |case| {
        let image = input4(case, "image");
        (run(image.clone(), &case["params"]), vec![("image", image)])
    });
}

#[test]
fn warp_affine_matches_torch() {
    check_with_matrix("warp_affine", |case| {
        let (image, m, p) = (input4(case, "image"), matrix(case), &case["params"]);
        let out = warp_affine(
            image.clone(),
            m.clone(),
            usize_pair(&p["out_hw"]),
            options(p),
        );
        (out, vec![("image", image)], Some(m))
    });
}

#[test]
fn warp_perspective_matches_kornia() {
    check_with_matrix("warp_perspective", |case| {
        let (image, m, p) = (input4(case, "image"), matrix(case), &case["params"]);
        let out = warp_perspective(
            image.clone(),
            m.clone(),
            usize_pair(&p["out_hw"]),
            options(p),
        );
        (out, vec![("image", image)], Some(m))
    });
}

/// Compare a function of two point sets `[N, K, 2]`, which are not images.
fn check_points(op: &str, rtol: f32, run: impl Fn(Tensor<3>, Tensor<3>) -> Tensor<3>) {
    let root: Value = serde_json::from_str(include_str!("fixtures/kornia.json")).unwrap();
    let cases = root["cases"].as_array().unwrap().iter();
    let mut count = 0;
    for case in cases.filter(|c| c["op"] == op) {
        let (src, dst) = (points(case, "points_src"), points(case, "points_dst"));
        let out = run(src.clone(), dst.clone());
        let ctx = format!("{op} {}", case["params"]);
        // Entries can be larger than image values, so the tolerance is relative too.
        let expected = floats(&case["output"]);
        assert_close(&to_vec(&out), &expected, FORWARD_ATOL, rtol, &ctx);
        let w = &case["weight"];
        let weight = tensor3_on(&floats(w), shape(w), &autodiff_device());
        let grads = (out * weight).sum().backward();
        check_grad(case, "points_src", to_vec(&src.grad(&grads).unwrap()), &ctx);
        check_grad(case, "points_dst", to_vec(&dst.grad(&grads).unwrap()), &ctx);
        count += 1;
    }
    assert!(count > 1, "expected several cases of {op}");
}

fn points(case: &Value, name: &str) -> Tensor<3> {
    let v = &case["inputs"][name];
    tensor3_on(&floats(v), shape(v), &autodiff_device()).require_grad()
}

#[test]
fn get_perspective_transform_matches_kornia() {
    check_points("get_perspective_transform", 1e-4, get_perspective_transform);
}

#[test]
fn get_tps_transform_matches_kornia() {
    // f32 kernels of points in pixels, against f64 in Kornia: 3e-4 is a small part of a pixel.
    check_points("get_tps_transform", 3e-4, |src, dst| {
        let (kernel, affine) = get_tps_transform(src, dst);
        Tensor::cat(vec![kernel, affine], 1)
    });
}

#[test]
fn warp_image_tps_matches_kornia() {
    let root: Value = serde_json::from_str(include_str!("fixtures/kornia.json")).unwrap();
    let cases = root["cases"].as_array().unwrap().iter();
    let mut count = 0;
    for case in cases.filter(|c| c["op"] == "warp_image_tps") {
        let ctx = format!("warp_image_tps {}", case["params"]);
        let image = input4(case, "image");
        let (src, dst) = (points(case, "points_src"), points(case, "points_dst"));
        let (kernel, affine) = get_tps_transform(src.clone(), dst.clone());
        let hw = (image.dims()[2], image.dims()[3]);
        let options = options(&case["params"]);
        let out = warp_image_tps(image.clone(), src.clone(), kernel, affine, hw, options);
        check_forward(case, &out, &ctx);
        let w = &case["weight"];
        let weight = tensor4_on(&floats(w), shape(w), &autodiff_device());
        let grads = (out * weight).sum().backward();
        check_grad(case, "image", to_vec(&image.grad(&grads).unwrap()), &ctx);
        check_grad(case, "points_src", to_vec(&src.grad(&grads).unwrap()), &ctx);
        check_grad(case, "points_dst", to_vec(&dst.grad(&grads).unwrap()), &ctx);
        count += 1;
    }
    assert_eq!(count, 2);
}

#[test]
fn remap_matches_torch() {
    check("remap", |case| {
        let (image, grid) = (input4(case, "image"), input4(case, "grid"));
        let out = remap(image.clone(), grid.clone(), options(&case["params"]));
        (out, vec![("image", image), ("grid", grid)])
    });
}

#[test]
fn resize_matches_kornia() {
    check_image("resize", |image, p| {
        let options = WarpOptions::new().with_align_corners(p["align_corners"].as_bool().unwrap());
        resize(image, usize_pair(&p["out_hw"]), options)
    });
}

#[test]
fn random_affine_matches_kornia() {
    let range = |v: &Value| {
        let at = |i: usize| v[i].as_f64().unwrap() as f32;
        (at(0), at(1))
    };
    check_image("random_affine", |image, p| {
        let config = RandomAffineConfig {
            degrees: range(&p["degrees"]),
            translate: range(&p["translate"]),
            scale: range(&p["scale"]),
            align_corners: p["align_corners"].as_bool().unwrap(),
            ..Default::default()
        };
        random_affine(image, config, p["seed"].as_u64().unwrap()).0
    });
}

#[test]
fn elastic_transform2d_matches_kornia() {
    check("elastic_transform2d", |case| {
        let (image, noise, p) = (
            input4(case, "image"),
            input4(case, "noise"),
            &case["params"],
        );
        let pair = |name: &str| {
            let at = |i: usize| p[name][i].as_f64().unwrap() as f32;
            (at(0), at(1))
        };
        let config = ElasticOptions {
            kernel_size: usize_pair(&p["kernel_size"]),
            sigma: pair("sigma"),
            alpha: pair("alpha"),
            warp: options(p),
        };
        let out = elastic_transform2d(image.clone(), noise.clone(), config);
        (out, vec![("image", image), ("noise", noise)])
    });
}

#[test]
fn canny_matches_kornia() {
    check_image("canny", |image, p| {
        let options = CannyOptions {
            low_threshold: p["low"].as_f64().unwrap() as f32,
            high_threshold: p["high"].as_f64().unwrap() as f32,
            hysteresis: p["hysteresis"].as_bool().unwrap(),
            ..Default::default()
        };
        let (magnitude, edges) = canny(image, options);
        Tensor::cat(vec![magnitude, edges], 1)
    });
}

#[test]
fn random_perspective_matches_kornia() {
    check_image("random_perspective", |image, p| {
        let config = RandomPerspectiveConfig {
            distortion_scale: p["distortion_scale"].as_f64().unwrap() as f32,
            align_corners: p["align_corners"].as_bool().unwrap(),
            ..Default::default()
        };
        random_perspective(image, config, p["seed"].as_u64().unwrap()).0
    });
}

#[test]
fn random_resized_crop_matches_kornia() {
    check_image("random_resized_crop", |image, p| {
        let range = |v: &Value| (v[0].as_f64().unwrap() as f32, v[1].as_f64().unwrap() as f32);
        let config = RandomResizedCropConfig {
            scale: range(&p["scale"]),
            ratio: range(&p["ratio"]),
            ..Default::default()
        };
        let seed = p["seed"].as_u64().unwrap();
        let (out, crops) = random_resized_crop(image, usize_pair(&p["out_hw"]), config, seed);
        for (crop, expected) in crops.iter().zip(p["crops"].as_array().unwrap()) {
            let crop = [crop.top, crop.left, crop.height, crop.width];
            assert_eq!(serde_json::json!(crop), *expected);
        }
        out
    });
}

#[test]
fn gaussian_blur2d_matches_kornia() {
    check_image("gaussian_blur2d", |image, p| {
        let sigma = (
            p["sigma"][0].as_f64().unwrap() as f32,
            p["sigma"][1].as_f64().unwrap() as f32,
        );
        gaussian_blur2d(image, usize_pair(&p["kernel_size"]), sigma, padding(p))
    });
}

#[test]
fn sobel_matches_kornia() {
    check_image("sobel_x", |image, _| sobel(image).0);
    check_image("sobel_y", |image, _| sobel(image).1);
}

#[test]
fn rgb_to_gray_matches_kornia() {
    check_image("rgb_to_gray", |image, _| rgb_to_gray(image));
}

#[test]
fn flips_and_rotations_match() {
    check_image("hflip", |image, _| flip(image, FlipAxis::Horizontal));
    check_image("vflip", |image, _| flip(image, FlipAxis::Vertical));
    check_image("rot90", |image, p| {
        rot90(image, p["k"].as_i64().unwrap() as i32)
    });
}

#[test]
fn psnr_matches_kornia() {
    let root: Value = serde_json::from_str(include_str!("fixtures/kornia.json")).unwrap();
    let case = root["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["op"] == "psnr")
        .unwrap();
    let (pred, target) = (input4(case, "pred"), input4(case, "target"));
    let out = psnr(pred.clone(), target.clone(), 1.0);
    check_forward(case, &out, "psnr");
    let grads = out.mul_scalar(floats(&case["weight"])[0]).backward();
    check_grad(case, "pred", to_vec(&pred.grad(&grads).unwrap()), "psnr");
    check_grad(
        case,
        "target",
        to_vec(&target.grad(&grads).unwrap()),
        "psnr",
    );
}

/// Away from the border, SSIM does not depend on the padding convention.
#[test]
fn ssim_interior_matches_kornia() {
    check("ssim_map_valid", |case| {
        let (pred, target) = (input4(case, "pred"), input4(case, "target"));
        let [_, _, h, w] = shape::<4>(&case["output"]);
        let map = ssim_map(pred.clone(), target.clone(), 11, 1.5);
        let out = crop(map, 5, 5, h, w);
        (out, vec![("pred", pred), ("target", target)])
    });
}

#[test]
fn ssim_full_map_matches_kornia() {
    check("ssim_map_same", |case| {
        let (pred, target) = (input4(case, "pred"), input4(case, "target"));
        let map = ssim_map(pred.clone(), target.clone(), 11, 1.5);
        (map, vec![("pred", pred), ("target", target)])
    });
}

#[test]
fn total_variation_matches_kornia() {
    check_image("total_variation", |image, p| {
        let reduction = match p["reduction"].as_str().unwrap() {
            "sum" => Reduction::Sum,
            _ => Reduction::Mean,
        };
        let [n, c, _, _] = image.dims();
        total_variation(image, reduction).reshape([n, c, 1, 1])
    });
}

#[test]
fn depth_smoothness_loss_matches_kornia() {
    let root: Value = serde_json::from_str(include_str!("fixtures/kornia.json")).unwrap();
    let name = "depth_smoothness_loss";
    let mut cases = root["cases"].as_array().unwrap().iter();
    let case = cases.find(|c| c["op"] == name).unwrap();
    let (depth, image) = (input4(case, "depth"), input4(case, "image"));
    let out = depth_smoothness_loss(depth.clone(), image.clone());
    check_forward(case, &out, name);
    let grads = out.mul_scalar(floats(&case["weight"])[0]).backward();
    check_grad(case, "depth", to_vec(&depth.grad(&grads).unwrap()), name);
    check_grad(case, "image", to_vec(&image.grad(&grads).unwrap()), name);
}

#[test]
fn unsharp_mask_matches_kornia() {
    check_image("unsharp_mask", |image, p| {
        let sigma = |i: usize| p["sigma"][i].as_f64().unwrap() as f32;
        let kernel_size = usize_pair(&p["kernel_size"]);
        unsharp_mask(image, kernel_size, (sigma(0), sigma(1)), padding(p))
    });
}

#[test]
fn resize_antialiased_matches_kornia() {
    check_image("resize_antialiased", |image, p| {
        let align = p["align_corners"].as_bool().unwrap();
        let options = WarpOptions::new().with_align_corners(align);
        resize_antialiased(image, usize_pair(&p["out_hw"]), options)
    });
}

/// The only case of an operation, by name.
fn single_case(root: &Value, op: &str) -> Value {
    let mut cases = root["cases"].as_array().unwrap().iter();
    cases.find(|c| c["op"] == op).unwrap().clone()
}

/// Gradients of the output weighted with the weights of the case.
fn weighted_backward(case: &Value, out: Tensor<4>) -> burn::tensor::Gradients {
    let w = &case["weight"];
    let weight = tensor4_on(&floats(w), shape(w), &autodiff_device());
    (out * weight).sum().backward()
}

#[test]
fn depth_to_3d_matches_kornia() {
    let root: Value = serde_json::from_str(include_str!("fixtures/kornia.json")).unwrap();
    let name = "depth_to_3d";
    let case = &single_case(&root, name);
    let (depth, camera) = (input4(case, "depth"), points(case, "camera"));
    let out = depth_to_3d(depth.clone(), camera.clone());
    check_forward(case, &out, name);
    let grads = weighted_backward(case, out);
    check_grad(case, "depth", to_vec(&depth.grad(&grads).unwrap()), name);
    check_grad(case, "camera", to_vec(&camera.grad(&grads).unwrap()), name);
}

#[test]
fn warp_frame_depth_matches_kornia() {
    let root: Value = serde_json::from_str(include_str!("fixtures/kornia.json")).unwrap();
    let name = "warp_frame_depth";
    let case = &single_case(&root, name);
    let (image, depth) = (input4(case, "image"), input4(case, "depth"));
    let (motion, camera) = (points(case, "motion"), points(case, "camera"));
    let out = warp_frame_depth(
        image.clone(),
        depth.clone(),
        motion.clone(),
        camera.clone(),
        PaddingMode::Zeros,
    );
    check_forward(case, &out, name);
    let grads = weighted_backward(case, out);
    check_grad(case, "image", to_vec(&image.grad(&grads).unwrap()), name);
    check_grad(case, "depth", to_vec(&depth.grad(&grads).unwrap()), name);
    check_grad(case, "motion", to_vec(&motion.grad(&grads).unwrap()), name);
    check_grad(case, "camera", to_vec(&camera.grad(&grads).unwrap()), name);
}

#[test]
fn bilateral_blur_matches_kornia() {
    check_image("bilateral_blur", |image, p| {
        let float = |v: &Value| v.as_f64().unwrap() as f32;
        let distance = match p["distance"].as_str().unwrap() {
            "l1" => ColorDistance::L1,
            _ => ColorDistance::L2,
        };
        bilateral_blur(
            image,
            usize_pair(&p["kernel_size"]),
            float(&p["sigma_color"]),
            (float(&p["sigma_space"][0]), float(&p["sigma_space"][1])),
            padding(p),
            distance,
        )
    });
}

#[test]
fn pyramids_match_kornia() {
    check_image("pyrdown", |image, _| pyrdown(image));
    check_image("build_pyramid", |image, p| {
        let levels = p["levels"].as_u64().unwrap() as usize;
        build_pyramid(image, levels).pop().unwrap()
    });
}

#[test]
fn random_thin_plate_spline_matches_kornia() {
    check_image("random_thin_plate_spline", |image, p| {
        let config = RandomThinPlateSplineConfig {
            scale: p["scale"].as_f64().unwrap() as f32,
            padding: padding(p),
            align_corners: p["align_corners"].as_bool().unwrap(),
            ..Default::default()
        };
        random_thin_plate_spline(image, config, p["seed"].as_u64().unwrap()).0
    });
}

#[test]
fn random_gaussian_blur_matches_kornia() {
    check_image("random_gaussian_blur", |image, p| {
        let sigma = |i: usize| p["sigma"][i].as_f64().unwrap() as f32;
        let config = RandomGaussianBlurConfig {
            p: 1.0,
            kernel_size: usize_pair(&p["kernel_size"]),
            sigma: (sigma(0), sigma(1)),
            padding: padding(p),
            same_on_batch: false,
        };
        random_gaussian_blur(image, config, p["seed"].as_u64().unwrap()).0
    });
}
