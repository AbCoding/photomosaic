"""
Tag every image in a packed dataset with its whole-image average RGB color.

The averages are tiny (N x 3) and get written to a sidecar so they load instantly
without ever touching images.bin — useful for sorting/filtering by color, picking
a palette, or seeding the box painter's canvas.

Reads:   <out>/config.json, meta.npz, images.bin   (from build_image_dataset.py)
Writes:  <out>/avg_colors.npy   float32 (N, 3) in [0, 1]
         adds "avg_colors" to config.json

Run:  python tag_average_color.py --out painting_dataset
"""

import argparse
import json
import os

import numpy as np


def compute_average_colors(out_dir, batch_log=2000):
    """Compute the per-image mean RGB over the packed blob. Returns (N, 3) float32."""
    with open(os.path.join(out_dir, "config.json")) as f:
        config = json.load(f)
    meta = np.load(os.path.join(out_dir, "meta.npz"))
    offsets, shapes = meta["offsets"], meta["shapes"]
    blob = np.memmap(os.path.join(out_dir, config["blob"]),
                     dtype=np.uint8, mode="r")

    n = config["count"]
    avg = np.empty((n, 3), dtype=np.float32)
    for i in range(n):
        start, end = int(offsets[i]), int(offsets[i + 1])
        # Mean over all pixels per channel; reshape to (-1, 3) avoids needing H, W.
        px = np.asarray(blob[start:end]).reshape(-1, 3)
        avg[i] = px.mean(axis=0) / 255.0
        if batch_log and (i + 1) % batch_log == 0:
            print(f"  tagged {i + 1}/{n}")
    return avg, config


def compute_grid_colors(out_dir, grid=3, batch_log=2000):
    """Per-image G x G average-color signature. Returns (N, G, G, 3) float32.

    A single average color throws away where the light/dark and warm/cool parts
    of a tile are. A coarse G x G downsample keeps that layout, so tiles can be
    matched to a region by *structure* (top-left dark, bottom bright, ...) and not
    just overall tone — which is what makes the original readable in the mosaic.

    Pooled with adaptive_avg_pool2d so it matches the region signature the collage
    computes at match time exactly (same operator, same arbitrary input size).
    """
    import torch
    import torch.nn.functional as F

    with open(os.path.join(out_dir, "config.json")) as f:
        config = json.load(f)
    meta = np.load(os.path.join(out_dir, "meta.npz"))
    offsets, shapes = meta["offsets"], meta["shapes"]
    blob = np.memmap(os.path.join(out_dir, config["blob"]),
                     dtype=np.uint8, mode="r")

    n = config["count"]
    sigs = np.empty((n, grid, grid, 3), dtype=np.float32)
    for i in range(n):
        start, end = int(offsets[i]), int(offsets[i + 1])
        h, w = int(shapes[i, 0]), int(shapes[i, 1])
        px = np.asarray(blob[start:end]).reshape(h, w, 3)
        t = torch.from_numpy(px.copy()).permute(2, 0, 1).float() / 255.0  # (3,h,w)
        g = F.adaptive_avg_pool2d(t.unsqueeze(0), (grid, grid)).squeeze(0)  # (3,G,G)
        sigs[i] = g.permute(1, 2, 0).numpy()                               # (G,G,3)
        if batch_log and (i + 1) % batch_log == 0:
            print(f"  grid-tagged {i + 1}/{n}")
    return sigs, config


def tag(out_dir, grid=0):
    avg, config = compute_average_colors(out_dir)
    path = os.path.join(out_dir, "avg_colors.npy")
    np.save(path, avg)
    config["avg_colors"] = "avg_colors.npy"
    print(f"saved {avg.shape[0]} average colors -> {path}")

    if grid and grid > 1:
        sigs, config = compute_grid_colors(out_dir, grid=grid)
        gpath = os.path.join(out_dir, "grid_colors.npy")
        np.save(gpath, sigs)
        config["grid_colors"] = "grid_colors.npy"
        config["grid_size"] = int(grid)
        print(f"saved {sigs.shape[0]} {grid}x{grid} grid signatures -> {gpath}")

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    return avg


def load_avg_colors(out_dir):
    """Quick load: just the (N, 3) float array, no image decoding."""
    return np.load(os.path.join(out_dir, "avg_colors.npy"))


def load_grid_colors(out_dir):
    """Load the (N, G, G, 3) grid signatures, or None if the dataset wasn't tagged.

    Also returns the grid size G (None when absent).
    """
    path = os.path.join(out_dir, "grid_colors.npy")
    if not os.path.isfile(path):
        return None, None
    sigs = np.load(path)
    return sigs, int(sigs.shape[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="painting_dataset",
                    help="packed dataset directory")
    ap.add_argument("--grid", type=int, default=0,
                    help="also tag a GxG grid signature per tile (e.g. 3) for "
                         "structure-aware matching; 0 skips it")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    avg = tag(args.out, grid=args.grid)

    if args.self_test:
        loaded = load_avg_colors(args.out)
        assert np.allclose(loaded, avg)
        print(f"\nself-test: loaded {loaded.shape} avg colors")
        print(f"  overall dataset mean RGB = {loaded.mean(axis=0).round(3)}")
        # Show the 3 darkest and 3 brightest images by luminance.
        lum = loaded @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        order = np.argsort(lum)
        print(f"  darkest idxs  = {order[:3].tolist()}")
        print(f"  brightest idxs = {order[-3:].tolist()}")


if __name__ == "__main__":
    main()
