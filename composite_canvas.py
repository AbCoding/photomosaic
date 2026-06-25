"""
Composite dataset images onto a fixed canvas in painter's order.

Given a canvas size (M rows x N cols), a list of dataset image indices, and a
top-left coordinate for each, paste the images onto the canvas in the order
provided — later images overwrite earlier ones (opaque, last on top). Any part of
an image that falls outside the canvas (including negative coords) is clipped.

Coordinate convention: origin top-left. A placement is (idx, x, y) or
(idx, x, y, scale) where x is the horizontal column and y the vertical row of the
image's top-left corner, and scale (default 1.0) down/upscales the image before
pasting. Scale is applied first, then the top-left corner is placed at (x, y).

Images are read from the packed dataset built by build_image_dataset.py.

Run:  python composite_canvas.py --out painting_dataset --canvas 600 800 \
          --placements layout.json --save out.png
      python composite_canvas.py --out painting_dataset --canvas 600 800 \
          --random 12 --scale-range 0.3 1.5 --save out.png
where layout.json is e.g.  [[3, 10, 20], [7, 120, 40, 0.5], [3, 400, 300, 2.0]]
"""

import argparse
import json
import os
import random

import numpy as np
import torch

from build_image_dataset import PackedImageDataset
from opaque_boxes import default_device


def scale_image(img, scale):
    """Resize a uint8 (C,h,w) image by `scale`, returning uint8 (C,h2,w2).

    Bilinear with antialias when shrinking (clean downscale). Avoids "area"
    resampling, which MPS only supports for divisible sizes. A scale of 1.0 is a
    no-op; output sides are clamped to >= 1px.
    """
    if scale == 1.0:
        return img
    _, h, w = img.shape
    h2, w2 = max(1, round(h * scale)), max(1, round(w * scale))
    out = torch.nn.functional.interpolate(
        img.unsqueeze(0).float(), size=(h2, w2), mode="bilinear",
        align_corners=False, antialias=scale < 1.0)
    return out.squeeze(0).round().clamp(0, 255).to(torch.uint8)


def paste(canvas, img, x, y):
    """Paste img (C,h,w) onto canvas (C,H,W) at top-left (x, y), clipping to bounds.

    Opaque overwrite. Returns the number of pixels actually drawn (0 if fully
    off-canvas).
    """
    _, H, W = canvas.shape
    _, h, w = img.shape

    # Intersect the image's target rectangle [y, y+h) x [x, x+w) with the canvas.
    dst_y0, dst_y1 = max(0, y), min(H, y + h)
    dst_x0, dst_x1 = max(0, x), min(W, x + w)
    if dst_y1 <= dst_y0 or dst_x1 <= dst_x0:
        return 0  # fully clipped

    # Matching source sub-rectangle (handles negative x/y, i.e. off top/left).
    src_y0, src_x0 = dst_y0 - y, dst_x0 - x
    src_y1, src_x1 = src_y0 + (dst_y1 - dst_y0), src_x0 + (dst_x1 - dst_x0)

    canvas[:, dst_y0:dst_y1, dst_x0:dst_x1] = img[:, src_y0:src_y1, src_x0:src_x1]
    return (dst_y1 - dst_y0) * (dst_x1 - dst_x0)


def composite(dataset, placements, canvas_hw, background=(0, 0, 0), device=None):
    """Build a canvas and paint each (idx, x, y) placement in order.

    dataset: indexable -> uint8 (C,H,W) tensors (PackedImageDataset(to_float=False)).
    placements: iterable of (idx, x, y) or (idx, x, y, scale), painted first-to-last
        (last on top). scale defaults to 1.0.
    canvas_hw: (M, N) = (rows, cols).
    device: compute device (defaults to MPS/CUDA/CPU via default_device()).
    Returns a uint8 (C, M, N) tensor on `device`.
    """
    device = torch.device(device) if device else default_device()
    M, N = canvas_hw
    bg = torch.tensor(background, dtype=torch.uint8, device=device).view(3, 1, 1)
    canvas = bg.repeat(1, M, N).contiguous()
    for p in placements:
        idx, x, y = p[0], p[1], p[2]
        scale = float(p[3]) if len(p) > 3 else 1.0
        img = dataset[int(idx)].to(device)  # (C, h, w) uint8
        img = scale_image(img, scale)
        paste(canvas, img, int(x), int(y))
    return canvas


def save_png(canvas, path):
    from PIL import Image
    arr = canvas.permute(1, 2, 0).cpu().numpy()  # H, W, C uint8
    Image.fromarray(arr).save(path)


def random_layout(dataset, k, canvas_hw, seed=0, scale_range=(1.0, 1.0)):
    """Demo layout: k random images at random coords with a random per-image scale.

    Coords may fall off-canvas to exercise clipping. scale_range=(lo, hi) is
    sampled uniformly per image (lo==hi disables scaling).
    """
    rng = random.Random(seed)
    M, N = canvas_hw
    lo, hi = scale_range
    out = []
    for _ in range(k):
        idx = rng.randrange(len(dataset))
        # Allow some off-canvas placement to exercise clipping.
        x = rng.randint(-N // 4, N)
        y = rng.randint(-M // 4, M)
        scale = rng.uniform(lo, hi)
        out.append((idx, x, y, scale))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="painting_dataset",
                    help="packed dataset directory")
    ap.add_argument("--canvas", type=int, nargs=2, metavar=("M", "N"),
                    required=True, help="canvas size: M rows x N cols")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--placements", type=str,
                   help="JSON file: [[idx, x, y], ...] in paint order")
    g.add_argument("--random", type=int, help="place K random images (demo)")
    ap.add_argument("--scale-range", type=float, nargs=2, default=[1.0, 1.0],
                    metavar=("LO", "HI"), help="random per-image scale range")
    ap.add_argument("--background", type=int, nargs=3, default=[0, 0, 0],
                    metavar=("R", "G", "B"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save", type=str, default="composite.png")
    args = ap.parse_args()

    dataset = PackedImageDataset(args.out, to_float=False)
    canvas_hw = (args.canvas[0], args.canvas[1])

    if args.placements:
        with open(args.placements) as f:
            placements = json.load(f)
    else:
        placements = random_layout(dataset, args.random, canvas_hw, seed=args.seed,
                                   scale_range=tuple(args.scale_range))

    canvas = composite(dataset, placements, canvas_hw, background=tuple(args.background))
    save_png(canvas, args.save)
    print(f"composited {len(placements)} images onto {canvas_hw[0]}x{canvas_hw[1]} "
          f"-> {args.save}")


if __name__ == "__main__":
    main()
