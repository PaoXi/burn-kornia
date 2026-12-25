"""Generate tests/fixtures/kornia.json from real PyTorch and Kornia.

Only needed to refresh the fixtures; `cargo test` reads the committed JSON.

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python torch==2.16.0 kornia==0.9.2 numpy
    .venv/bin/python tests/fixtures/generate_kornia.py

Every case stores its inputs, the reference output, and the gradients of
`sum(output * weight)` with respect to each differentiable input.
"""

import json
import math
from pathlib import Path

import kornia
import torch
import torch.nn.functional as F

torch.manual_seed(20261222)
CASES = []


def pack(t):
    t = t.detach().to(torch.float32)
    return {"shape": list(t.shape), "data": [float(f"{v:.7g}") for v in t.flatten().tolist()]}


def case(op, source, fn, inputs, **params):
    leaves = {k: v.clone().requires_grad_(True) for k, v in inputs.items()}
    out = fn(*leaves.values())
    weight = torch.rand_like(out) + 0.5
    (out * weight).sum().backward()
    CASES.append(
        {
            "op": op,
            "source": source,
            "params": params,
            "inputs": {k: pack(v) for k, v in leaves.items()},
            "output": pack(out),
            "weight": pack(weight),
            "grads": {k: pack(v.grad) for k, v in leaves.items()},
        }
    )


IMAGE = torch.rand(2, 3, 9, 11)
OUT_HW = (7, 8)
AFFINE = torch.tensor(
    [[[0.83, -0.21, 0.13], [0.17, 0.91, -0.08]], [[1.24, 0.31, -0.22], [-0.27, 1.13, 0.19]]]
)
HOMOGRAPHY = torch.tensor(
    [
        [[0.83, -0.21, 0.13], [0.17, 0.91, -0.08], [0.11, -0.07, 1.0]],
        [[1.24, 0.31, -0.22], [-0.27, 1.13, 0.19], [-0.09, 0.14, 1.05]],
    ]
)

for padding in ("zeros", "border", "reflection"):
    for align in (False, True):

        def affine_ref(image, matrix, padding=padding, align=align):
            grid = F.affine_grid(matrix, [2, 3, *OUT_HW], align_corners=align)
            return F.grid_sample(image, grid, "bilinear", padding, align)

        case(
            "warp_affine",
            "torch.nn.functional.affine_grid + grid_sample",
            affine_ref,
            {"image": IMAGE, "matrix": AFFINE},
            out_hw=OUT_HW,
            padding=padding,
            align_corners=align,
        )

    # Kornia builds a corner-aligned grid here, so only align_corners=True is comparable.
    case(
        "warp_perspective",
        "kornia.geometry.transform.homography_warp",
        lambda image, matrix, padding=padding: kornia.geometry.transform.homography_warp(
            image, matrix, OUT_HW, mode="bilinear", padding_mode=padding, align_corners=True
        ),
        {"image": IMAGE, "matrix": HOMOGRAPHY},
        out_hw=OUT_HW,
        padding=padding,
        align_corners=True,
    )
    case(
        "remap",
        "torch.nn.functional.grid_sample",
        lambda image, grid, padding=padding: F.grid_sample(image, grid, "bilinear", padding, False),
        {"image": IMAGE, "grid": torch.rand(2, *OUT_HW, 2) * 2.6 - 1.3},
        padding=padding,
        align_corners=False,
    )

for hw in ((18, 22), (13, 7), (5, 6)):
    for align in (False, True):
        case(
            "resize",
            "kornia.geometry.transform.resize",
            lambda image, hw=hw, align=align: kornia.geometry.transform.resize(
                image, hw, interpolation="bilinear", align_corners=align, antialias=False
            ),
            {"image": IMAGE},
            out_hw=hw,
            align_corners=align,
        )

for padding, border in (("zeros", "constant"), ("border", "replicate"), ("reflection", "reflect")):
    case(
        "gaussian_blur2d",
        "kornia.filters.gaussian_blur2d",
        lambda image, border=border: kornia.filters.gaussian_blur2d(
            image, (3, 5), (0.8, 1.4), border_type=border
        ),
        {"image": IMAGE},
        kernel_size=(3, 5),
        sigma=(0.8, 1.4),
        padding=padding,
    )

for index, name in enumerate(("sobel_x", "sobel_y")):
    case(
        name,
        "kornia.filters.spatial_gradient(normalized=False)",
        lambda image, index=index: kornia.filters.spatial_gradient(
            image, "sobel", 1, normalized=False
        )[:, :, index],
        {"image": IMAGE},
    )

case("rgb_to_gray", "kornia.color.rgb_to_grayscale", kornia.color.rgb_to_grayscale, {"image": IMAGE})
case("hflip", "kornia.geometry.transform.hflip", kornia.geometry.transform.hflip, {"image": IMAGE})
case("vflip", "kornia.geometry.transform.vflip", kornia.geometry.transform.vflip, {"image": IMAGE})
for k in (1, 2, 3):
    case("rot90", "torch.rot90", lambda image, k=k: torch.rot90(image, k, (2, 3)), {"image": IMAGE}, k=k)

PRED = torch.rand(2, 3, 16, 18)
TARGET = (PRED + 0.2 * torch.randn_like(PRED)).clamp(0, 1)
PAIR = {"pred": PRED, "target": TARGET}
case(
    "psnr",
    "kornia.metrics.psnr",
    lambda pred, target: kornia.metrics.psnr(pred, target, 1.0).reshape(1),
    PAIR,
    max_val=1.0,
)
# "valid" keeps only windows fully inside the image, so it is independent of border padding.
case(
    "ssim_map_valid",
    "kornia.metrics.ssim(padding='valid')",
    lambda pred, target: kornia.metrics.ssim(pred, target, 11, 1.0, padding="valid"),
    PAIR,
    window_size=11,
    sigma=1.5,
)
case(
    "ssim_map_same",
    "kornia.metrics.ssim(padding='same')",
    lambda pred, target: kornia.metrics.ssim(pred, target, 11, 1.0, padding="same"),
    PAIR,
    window_size=11,
    sigma=1.5,
)

# A single output pixel along an axis samples coordinate 0 when align_corners=True.
for hw in ((1, 4), (5, 1), (1, 1)):
    for align in (False, True):
        case(
            "resize",
            "kornia.geometry.transform.resize",
            lambda image, hw=hw, align=align: kornia.geometry.transform.resize(
                image, hw, interpolation="bilinear", align_corners=align, antialias=False
            ),
            {"image": IMAGE},
            out_hw=hw,
            align_corners=align,
        )


def uniform_draws(seed, count):
    """The first `count` values of the crate's SplitMix64 `Rng::next_f32`."""
    mask, state, draws = (1 << 64) - 1, seed, []
    for _ in range(count):
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        draws.append(((z ^ (z >> 31)) >> 40) / (1 << 24))
    return draws


# Give Kornia the values that `random_affine` samples for each seed and image.
DEGREES, TRANSLATE, SCALE = (-60.0, 60.0), (0.2, 0.3), (0.6, 1.6)
for seed in (1, 2, 3):
    for align in (False, True):

        def random_affine_ref(image, seed=seed, align=align):
            n, _, height, width = image.shape
            a, x, y, s = torch.tensor(uniform_draws(seed, 4 * n)).reshape(n, 4).T
            aug = kornia.augmentation.RandomAffine(
                DEGREES, TRANSLATE, SCALE, p=1.0, align_corners=align
            )
            params = aug.forward_parameters(image.shape)
            params["angle"] = DEGREES[0] + (DEGREES[1] - DEGREES[0]) * a
            params["scale"] = (SCALE[0] + (SCALE[1] - SCALE[0]) * s)[:, None].repeat(1, 2)
            params["translations"] = torch.stack(
                [(2 * x - 1) * TRANSLATE[0] * width, (2 * y - 1) * TRANSLATE[1] * height], 1
            )
            return aug(image, params=params)

        case(
            "random_affine",
            "kornia.augmentation.RandomAffine",
            random_affine_ref,
            {"image": IMAGE},
            seed=seed,
            degrees=DEGREES,
            translate=TRANSLATE,
            scale=SCALE,
            align_corners=align,
        )

SQUARE = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
QUADS = SQUARE + 0.8 * torch.rand(3, 4, 2) - 0.4
for name, src, dst in (
    ("normalized", QUADS, SQUARE + 0.8 * torch.rand(3, 4, 2) - 0.4),
    ("pixels", (QUADS + 1.5) * 40, (SQUARE + 0.6 * torch.rand(3, 4, 2) + 1.5) * 60),
    ("affine", SQUARE.expand(3, 4, 2).clone(), SQUARE.expand(3, 4, 2) * 0.5 + 0.1),
):
    case(
        "get_perspective_transform",
        "kornia.geometry.transform.get_perspective_transform",
        kornia.geometry.transform.get_perspective_transform,
        {"points_src": src, "points_dst": dst},
        points=name,
    )

for seed in (1, 2, 3):
    for align in (False, True):

        def random_perspective_ref(image, seed=seed, align=align):
            n, _, height, width = image.shape
            aug = kornia.augmentation.RandomPerspective(0.6, p=1.0, align_corners=align)
            params = aug.forward_parameters(image.shape)
            u = torch.tensor(uniform_draws(seed, 8 * n)).reshape(n, 4, 2)
            inwards = torch.tensor([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
            offset = u * inwards * 0.6 * torch.tensor([width, height]) / 2
            params["end_points"] = params["start_points"] + offset
            return aug(image, params=params)

        case(
            "random_perspective",
            "kornia.augmentation.RandomPerspective",
            random_perspective_ref,
            {"image": IMAGE},
            seed=seed,
            distortion_scale=0.6,
            align_corners=align,
        )

NOISE = 2 * torch.rand(2, 2, *IMAGE.shape[-2:]) - 1
for kernel, sigma, alpha in (((63, 63), (32.0, 32.0), (1.0, 1.0)), ((5, 3), (1.5, 0.8), (0.4, 0.7))):
    for padding, align in (("zeros", False), ("border", True)):
        case(
            "elastic_transform2d",
            "kornia.geometry.transform.elastic_transform2d",
            lambda image, noise, k=kernel, s=sigma, a=alpha, p=padding, c=align: (
                kornia.geometry.transform.elastic_transform2d(
                    image, noise, k, s, a, align_corners=c, padding_mode=p
                )
            ),
            {"image": IMAGE, "noise": NOISE},
            kernel_size=kernel,
            sigma=sigma,
            alpha=alpha,
            padding=padding,
            align_corners=align,
        )

SMOOTH = F.interpolate(torch.rand(2, 3, 7, 6), (26, 31), mode="bicubic", align_corners=False)
for image, name in ((SMOOTH, "rgb"), (SMOOTH[:, :1], "gray")):
    for hysteresis in (False, True):
        case(
            "canny",
            "kornia.filters.canny (magnitude and edges)",
            lambda image, h=hysteresis: torch.cat(
                kornia.filters.canny(image, 0.3, 0.9, hysteresis=h), 1
            ),
            {"image": image},
            image=name,
            low=0.3,
            high=0.9,
            hysteresis=hysteresis,
        )

CENTERS = torch.cat([SQUARE.expand(2, 4, 2) * 0.9, 0.8 * torch.rand(2, 3, 2) - 0.4], 1)
MOVED = CENTERS + 0.3 * torch.rand(2, 7, 2) - 0.15


def tps_ref(image, src, dst, align=False, padding="zeros"):
    # Fitting and warping in one go, so that the gradients cover the linear solve.
    kernel, affine = kornia.geometry.transform.get_tps_transform(src, dst)
    return kornia.geometry.transform.warp_image_tps(image, src, kernel, affine, align, padding)


for padding, align in (("zeros", False), ("border", True)):
    case(
        "warp_image_tps",
        "kornia.geometry.transform.get_tps_transform + warp_image_tps",
        lambda image, src, dst, align=align, padding=padding: tps_ref(
            image, src, dst, align, padding
        ),
        {"image": IMAGE, "points_src": CENTERS, "points_dst": MOVED},
        padding=padding,
        align_corners=align,
    )
for name, scale in (("normalized", 1.0), ("pixels", 100.0)):
    case(
        "get_tps_transform",
        "kornia.geometry.transform.get_tps_transform (kernel and affine weights)",
        lambda src, dst: torch.cat(kornia.geometry.transform.get_tps_transform(src, dst), 1),
        {"points_src": CENTERS.double() * scale, "points_dst": MOVED.double() * scale},
        points=name,
    )

for reduction in ("sum", "mean"):
    case(
        "total_variation",
        "kornia.losses.total_variation, as [N, C, 1, 1]",
        lambda image, reduction=reduction: kornia.losses.total_variation(image, reduction)[
            ..., None, None
        ],
        {"image": IMAGE},
        reduction=reduction,
    )
case(
    "depth_smoothness_loss",
    "kornia.losses.inverse_depth_smoothness_loss",
    lambda depth, image: kornia.losses.inverse_depth_smoothness_loss(depth, image).reshape(1),
    {"depth": torch.rand(2, 1, 9, 11), "image": IMAGE},
)
for border, padding in (("constant", "zeros"), ("replicate", "border"), ("reflect", "reflection")):
    case(
        "unsharp_mask",
        "kornia.filters.unsharp_mask",
        lambda image, border=border: kornia.filters.unsharp_mask(image, (3, 5), (0.8, 1.4), border),
        {"image": IMAGE},
        kernel_size=[3, 5],
        sigma=[0.8, 1.4],
        padding=padding,
    )
LARGE = torch.rand(2, 2, 21, 26)
for image, hw, align in (
    (LARGE, (5, 6), False),
    (LARGE, (5, 6), True),
    (LARGE, (8, 40), False),
    (LARGE, (30, 11), False),
    (LARGE, (20, 25), False),
    (LARGE[:, :, :1], (1, 7), False),
    (LARGE, (1, 1), False),
    (LARGE, (30, 40), False),
):
    case(
        "resize_antialiased",
        "kornia.geometry.transform.resize(antialias=True)",
        lambda image, hw=hw, align=align: kornia.geometry.transform.resize(
            image, hw, align_corners=align, antialias=True
        ),
        {"image": image},
        out_hw=hw,
        align_corners=align,
    )

CAMERA = torch.tensor(
    [
        [[9.3, 0.0, 5.2], [0.0, 8.7, 3.9], [0.0, 0.0, 1.0]],
        [[12.1, 0.0, 4.6], [0.0, 12.9, 4.3], [0.0, 0.0, 1.0]],
    ]
)
DEPTH = 1.5 + 2.0 * torch.rand(2, 1, 9, 11)
MOTION = torch.eye(4).repeat(2, 1, 1)
MOTION[:, :3, :3] = kornia.geometry.conversions.axis_angle_to_rotation_matrix(
    torch.tensor([[0.05, -0.11, 0.08], [-0.09, 0.06, -0.21]])
)
MOTION[:, :3, 3] = torch.tensor([[0.31, -0.17, 0.23], [-0.22, 0.13, -0.19]])
case(
    "depth_to_3d",
    "kornia.geometry.depth.depth_to_3d",
    lambda depth, camera: kornia.geometry.depth.depth_to_3d(depth, camera),
    {"depth": DEPTH, "camera": CAMERA},
)
case(
    "warp_frame_depth",
    "kornia.geometry.depth.warp_frame_depth",
    lambda image, depth, motion, camera: kornia.geometry.depth.warp_frame_depth(
        image, depth, motion, camera
    ),
    {"image": IMAGE, "depth": DEPTH, "motion": MOTION, "camera": CAMERA},
)


def split_mix(seed):
    """The generator of the crate: a function that returns a uniform value with n random bits."""
    mask, state = (1 << 64) - 1, seed

    def bits(n):
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & mask
        z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        return ((z ^ (z >> 31)) >> (64 - n)) / (1 << n)

    return bits


def resized_crops(seed, count, height, width, scale, ratio):
    """The crops that `random_resized_crop` samples, as (top, left, height, width)."""
    bits = split_mix(seed)
    crops = []
    for _ in range(count):
        for _ in range(10):
            area = (scale[0] + (scale[1] - scale[0]) * bits(24)) * height * width
            low, high = math.log(ratio[0]), math.log(ratio[1])
            shape = math.exp(low + (high - low) * bits(24))
            w, h = round(math.sqrt(area * shape)), round(math.sqrt(area / shape))
            if 0 < w <= width and 0 < h <= height:
                break
        else:
            raise ValueError("choose a seed without a fallback")
        left, top = int(bits(53) * (width - w + 1)), int(bits(53) * (height - h + 1))
        crops.append((top, left, h, w))
    return crops


for seed, hw, scale, ratio in (
    (3, (7, 8), (0.08, 1.0), (3 / 4, 4 / 3)),
    (8, (15, 13), (0.1, 0.4), (0.5, 2.0)),
    (21, (1, 4), (0.3, 0.9), (0.4, 0.9)),
):
    crops = resized_crops(seed, 2, *IMAGE.shape[-2:], scale, ratio)

    def random_resized_crop_ref(image, hw=hw, scale=scale, ratio=ratio, crops=crops):
        aug = kornia.augmentation.RandomResizedCrop(hw, scale, ratio, align_corners=False)
        params = aug.forward_parameters(image.shape)
        params["src"] = torch.tensor(
            [
                [[x, y], [x + w - 1, y], [x + w - 1, y + h - 1], [x, y + h - 1]]
                for y, x, h, w in crops
            ],
            dtype=params["src"].dtype,
        )
        return aug(image, params=params)

    case(
        "random_resized_crop",
        "kornia.augmentation.RandomResizedCrop(align_corners=False)",
        random_resized_crop_ref,
        {"image": IMAGE},
        seed=seed,
        out_hw=hw,
        scale=scale,
        ratio=ratio,
        crops=crops,
    )

for border, padding, distance, kernel, sigma_color, sigma_space in (
    ("reflect", "reflection", "l1", (5, 3), 0.4, (1.1, 0.7)),
    ("replicate", "border", "l2", (3, 5), 0.3, (0.9, 1.6)),
    ("constant", "zeros", "l2", (3, 3), 0.15, (1.5, 1.5)),
):
    case(
        "bilateral_blur",
        "kornia.filters.bilateral_blur",
        lambda image, args=(kernel, sigma_color, sigma_space, border, distance): (
            kornia.filters.bilateral_blur(image, *args)
        ),
        {"image": IMAGE},
        kernel_size=kernel,
        sigma_color=sigma_color,
        sigma_space=sigma_space,
        padding=padding,
        distance=distance,
    )

for image in (IMAGE, LARGE[:, :, :8, :2], LARGE[:, :, :3, :5]):
    case(
        "pyrdown",
        "kornia.geometry.transform.pyrdown",
        kornia.geometry.transform.pyrdown,
        {"image": image},
    )


def last_level(image, levels):
    return kornia.geometry.transform.build_pyramid(image, levels)[-1]


# 21x26 -> 10x13 -> 5x6 -> 2x3 -> 1x1
for levels in (1, 3, 5):
    case(
        "build_pyramid",
        "kornia.geometry.transform.build_pyramid, last level",
        lambda image, levels=levels: last_level(image, levels),
        {"image": LARGE},
        levels=levels,
    )

for seed, scale, padding, align in ((5, 0.2, "zeros", False), (12, 0.45, "border", True)):
    bits = split_mix(seed)
    offsets = [[[scale * (2 * bits(24) - 1) for _ in "xy"] for _ in range(5)] for _ in range(2)]

    def random_tps_ref(image, scale=scale, padding=padding, align=align, offsets=offsets):
        aug = kornia.augmentation.RandomThinPlateSpline(scale, align, padding, p=1.0)
        params = aug.forward_parameters(image.shape)
        params["dst"] = params["src"] + torch.tensor(offsets)
        return aug(image, params=params)

    case(
        "random_thin_plate_spline",
        "kornia.augmentation.RandomThinPlateSpline",
        random_tps_ref,
        {"image": IMAGE},
        seed=seed,
        scale=scale,
        padding=padding,
        align_corners=align,
    )

for seed, kernel, sigma, border, padding in (
    (4, (5, 3), (0.1, 2.0), "reflect", "reflection"),
    (6, (3, 7), (0.5, 4.0), "constant", "zeros"),
):
    bits = split_mix(seed)
    sigmas = []
    for _ in range(2):
        bits(24)  # selects the image, always with p = 1
        sigmas.append(sigma[0] + (sigma[1] - sigma[0]) * bits(24))

    def random_blur_ref(image, kernel=kernel, sigma=sigma, border=border, sigmas=sigmas):
        aug = kornia.augmentation.RandomGaussianBlur(kernel, sigma, border, p=1.0)
        params = aug.forward_parameters(image.shape)
        params["sigma"] = torch.tensor(sigmas)
        return aug(image, params=params)

    case(
        "random_gaussian_blur",
        "kornia.augmentation.RandomGaussianBlur",
        random_blur_ref,
        {"image": IMAGE},
        seed=seed,
        kernel_size=kernel,
        sigma=sigma,
        padding=padding,
    )

out = Path(__file__).with_name("kornia.json")
out.write_text(
    json.dumps(
        {"torch": torch.__version__, "kornia": kornia.__version__, "cases": CASES},
        separators=(",", ":"),
    )
    + "\n"
)
print(f"{out}: {len(CASES)} cases, {out.stat().st_size / 1024:.0f} KiB")
