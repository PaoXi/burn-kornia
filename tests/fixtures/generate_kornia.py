"""Generate tests/fixtures/kornia.json from real PyTorch and Kornia.

Only needed to refresh the fixtures; `cargo test` reads the committed JSON.

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python torch==2.16.0 kornia==0.9.2 numpy
    .venv/bin/python tests/fixtures/generate_kornia.py

Every case stores its inputs, the reference output, and the gradients of
`sum(output * weight)` with respect to each differentiable input.
"""

import json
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

out = Path(__file__).with_name("kornia.json")
out.write_text(
    json.dumps(
        {"torch": torch.__version__, "kornia": kornia.__version__, "cases": CASES},
        separators=(",", ":"),
    )
    + "\n"
)
print(f"{out}: {len(CASES)} cases, {out.stat().st_size / 1024:.0f} KiB")
