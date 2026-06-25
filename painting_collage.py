"""
painting_collage — reconstruct an input image as a collage of dataset paintings.

Same greedy painter's-algorithm skeleton as opaque_boxes.py, but instead of
filling each chosen rectangle with its optimal *solid* color, we drop in a real
dataset image whose precomputed average color best matches that region. The tile
fills the rectangle's footprint and is painted opaquely (last on top); by default
its aspect ratio is preserved (uniform scale + center-crop, fit="cover").

All compute runs on the MPS/CUDA/CPU device chosen by opaque_boxes.default_device().

Pipeline reuse:
  * region mean + gain (where is painting most worth it?) -> opaque_boxes SAT math
  * average-color tags -> tag_average_color.avg_colors.npy
  * tiles -> build_image_dataset.PackedImageDataset (packed, memmapped)

Per placement:
  1. sample K candidate rectangles (coarse-to-fine size cap), score each by the
     box-painter gain, keep the best rectangle and its target mean color
  2. hill-climb the rectangle
  3. pick a dataset tile whose average color is nearest that mean (random among the
     top-k nearest, for variety), resize it to the footprint, paint it

Run:  python painting_collage.py --input some_image.png --samples 600 \
          --out painting_dataset --save collage.png --compare
"""

import argparse
import math
import os

import numpy as np
import torch

import torch.nn.functional as F

from build_image_dataset import PackedImageDataset
from opaque_boxes import OpaqueBoxPainter, build_sat
from tag_average_color import load_avg_colors, load_grid_colors


def _resize(img, h, w):
    """Resize a float (C, H, W) image to (C, h, w).

    Bilinear with antialias when shrinking (clean downscale). Avoids "area"
    resampling, which MPS only supports for divisible sizes.
    """
    shrinking = h * w < img.shape[1] * img.shape[2]
    return torch.nn.functional.interpolate(
        img.unsqueeze(0), size=(h, w), mode="bilinear",
        align_corners=False, antialias=shrinking).squeeze(0)


def fit_tile(img, h, w, mode="cover"):
    """Fit a uint8 (C, th, tw) tile to the (h, w) footprint, return float (C, h, w).

    mode="cover":  preserve aspect ratio — uniformly scale so the tile covers the
                   rectangle, then center-crop the overflow (no distortion, no gaps).
    mode="stretch": fill the rectangle exactly, distorting aspect ratio.
    """
    img = img.float()
    _, th, tw = img.shape
    if mode == "stretch":
        return _resize(img, h, w).clamp(0, 255) / 255.0

    # cover: scale by the larger ratio so both dims meet/exceed the target.
    scale = max(h / th, w / tw)
    rh, rw = max(h, round(th * scale)), max(w, round(tw * scale))
    img = _resize(img, rh, rw)
    top, left = (rh - h) // 2, (rw - w) // 2          # center crop
    img = img[:, top:top + h, left:left + w]
    return img.clamp(0, 255) / 255.0


class PaintingCollage(OpaqueBoxPainter):
    """Greedy collage builder. Inherits SATs, sampling, gain, and hill-climb."""

    def __init__(self, target, tiles, avg_colors, seed=0, top_k=5, fit="cover",
                 opacity=1.0, norm="sse", color_match=0.0, grid_colors=None,
                 index=False, match_device=None):
        super().__init__(target, seed=seed, norm=norm)
        # Device for the batched grid match only. Defaults to the painter's device
        # (CPU). "cuda" offloads the whole match; "mps" offloads just the distance
        # math (topk stays on CPU — see _batch_knn). The rest of the painter is
        # sequential and stays on CPU regardless.
        self.match_device = torch.device(match_device) if match_device else self.device
        self.tiles = tiles  # PackedImageDataset(to_float=False) -> uint8 (C,h,w)
        self.avg = torch.as_tensor(np.asarray(avg_colors), dtype=torch.float32,
                                   device=self.device)  # (Ntiles, 3)
        # Optional GxG structure signatures: match tiles to a region by *layout*,
        # not just average tone. (Ntiles, G*G*3); region uses the same pooling.
        if grid_colors is not None:
            g = torch.as_tensor(np.asarray(grid_colors), dtype=torch.float32,
                                 device=self.device)        # (Ntiles, G, G, 3)
            self.grid_size = int(g.shape[1])
            self.grid = g.reshape(g.shape[0], -1)           # (Ntiles, G*G*3)
        else:
            self.grid_size, self.grid = None, None
        self.top_k = top_k

        # Optional k-d tree index for ~O(log N) matching instead of an O(N) scan.
        self.color_index = self.grid_index = None
        if index:
            from tile_index import TileIndex
            self.color_index = TileIndex(np.asarray(avg_colors))  # 3-D, exact
            if grid_colors is not None:                           # high-D, PCA'd
                self.grid_index = TileIndex(self.grid.cpu().numpy())
        self.fit = fit  # "cover" (keep aspect) or "stretch"
        self.opacity = float(opacity)  # 1.0 = opaque overwrite; <1 alpha-blends
        # Pull each placed tile toward the real target pixels under it. 0 keeps
        # the raw tile; ~0.3-0.5 keeps its texture but snaps the local color so
        # the original reads clearly; 1 collapses to a blur of the target.
        self.color_match = float(color_match)
        self.placements = []  # (tile_idx, x, y, w, h)

    def _choose(self, cand):
        """Pick one tile at random from a candidate list (the top-k nearest)."""
        j = torch.randint(len(cand), (1,), generator=self.gen, device=self.device)
        return int(cand[int(j)])

    def _pick_from(self, dist):
        """Given per-tile distances, return a random index among the top-k nearest."""
        k = min(self.top_k, dist.numel())
        cand = torch.topk(dist, k, largest=False).indices
        return self._choose(cand)

    def pick_tile(self, color):
        """Nearest tile by average color, chosen randomly among the top-k nearest."""
        if self.color_index is not None:
            cand = self.color_index.query(color.cpu().numpy(), self.top_k)
            return self._choose(cand)
        d = ((self.avg - color.view(1, 3)) ** 2).sum(dim=1)  # (Ntiles,)
        return self._pick_from(d)

    def region_signature(self, x, y, w, h):
        """GxG average-color signature of the target region, flattened (G*G*3,).

        Same operator as the tile tagger, so distances are apples-to-apples.
        """
        xs, ys = int(x), int(y)
        region = self.T[:, ys:ys + int(h), xs:xs + int(w)].unsqueeze(0)  # (1,3,h,w)
        g = F.adaptive_avg_pool2d(region, (self.grid_size, self.grid_size))  # (1,3,G,G)
        return g.squeeze(0).permute(1, 2, 0).reshape(-1)                     # (G*G*3,)

    def pick_tile_grid(self, x, y, w, h):
        """Nearest tile by GxG structure signature over the region."""
        sig = self.region_signature(x, y, w, h)
        if self.grid_index is not None:
            cand = self.grid_index.query(sig.cpu().numpy(), self.top_k)
            return self._choose(cand)
        d = ((self.grid - sig.view(1, -1)) ** 2).sum(dim=1)  # (Ntiles,)
        return self._pick_from(d)

    def _batch_knn(self, queries, bank, k, chunk=512):
        """Top-k nearest bank rows for every query, batched (one op, not N scans).

        queries (M, D), bank (N, D) -> indices (M, k). Runs on self.match_device
        and chunks the M axis so the (chunk, N) distance matrix stays bounded.

        MPS note: Metal's `cdist` is ~2.7x faster than CPU, but PyTorch's `topk`
        on MPS is ~12x *slower* and sinks the whole op. So on MPS we run the heavy
        distance math on the GPU and move just the (chunk, N) result to the CPU for
        the topk — a measured net win and bit-exact. CUDA keeps both on-device.
        """
        dev = self.match_device
        bank = bank.to(dev)
        k = min(int(k), bank.shape[0])
        topk_on_cpu = dev.type == "mps"
        out = []
        for s in range(0, queries.shape[0], chunk):
            d = torch.cdist(queries[s:s + chunk].to(dev), bank)  # (chunk, N)
            if topk_on_cpu:
                d = d.cpu()
            out.append(torch.topk(d, k, largest=False, dim=1).indices)
        return torch.cat(out, dim=0).to(self.device)  # (M, k)

    def match(self, x, y, w, h, color):
        """Pick a tile for a region: by structure if grid signatures exist, else tone."""
        if self.grid is not None:
            return self.pick_tile_grid(x, y, w, h)
        return self.pick_tile(color)

    def commit_tile(self, x, y, w, h, tile_idx, paint_idx, update_sat=True):
        xs, ys, xe, ye = int(x), int(y), int(x) + int(w), int(y) + int(h)
        tile = self.tiles[tile_idx].to(self.device)            # uint8 (C, th, tw)
        tile = fit_tile(tile, ye - ys, xe - xs, mode=self.fit)  # float (C, h, w)

        # Color-correct toward the actual target region (legibility lever): a
        # per-pixel lerp keeps the tile's texture but pulls its color to where it
        # belongs, so the original image stays visible through the mosaic.
        if self.color_match > 0.0:
            tgt = self.T[:, ys:ye, xs:xe]
            tile = (1.0 - self.color_match) * tile + self.color_match * tgt

        # Alpha-blend over what's already on the canvas (opacity 1.0 = overwrite).
        if self.opacity < 1.0:
            under = self.canvas[:, ys:ye, xs:xe]
            tile = self.opacity * tile + (1.0 - self.opacity) * under

        # Error of the placed tile, measured in the active norm (so collage
        # quality tracks the same objective the search optimizes).
        new_err = self.norm.pixel_error(tile, xs, ys, xe - xs, ye - ys)
        self.E += new_err.sum() - self.err[ys:ye, xs:xe].sum()
        self.canvas[:, ys:ye, xs:xe] = tile
        self.err[ys:ye, xs:xe] = new_err
        self.topIdx[ys:ye, xs:xe] = paint_idx
        self.placements.append((tile_idx, xs, ys, xe - xs, ye - ys))
        # The greedy search needs a fresh error SAT before the next candidate
        # batch; the grid layout never reads it, so it skips this O(H*W) rebuild.
        if update_sat:
            self.err_sat = build_sat(self.err)

    def build(self, n_samples, K=256, hc_budget=20, verbose=True):
        for i in range(n_samples):
            # Coarse-to-fine: big tiles early establish broad color, small late add detail.
            frac = 1.0 - i / max(1, n_samples)
            max_w = max(4, int(self.W * (0.06 + 0.5 * frac)))
            max_h = max(4, int(self.H * (0.06 + 0.5 * frac)))

            x, y, w, h = self._rand_rects(K, max_w, max_h)
            x, y, w, h = self._clamp(x, y, w, h)
            g, color = self.gain(x, y, w, h)
            b = int(torch.argmax(g))
            bx, by, bw, bh, bg, bc = x[b], y[b], w[b], h[b], g[b], color[:, b]

            delta = max(2.0, min(max_w, max_h) / 4.0)
            bx, by, bw, bh, bg, bc = self._hill_climb(
                bx, by, bw, bh, bg, bc, delta, hc_budget)

            tile_idx = self.match(bx, by, bw, bh, bc)  # tile -> region structure/tone
            self.commit_tile(bx, by, bw, bh, tile_idx, i)

            if verbose and (i % 50 == 0 or i == n_samples - 1):
                rms = math.sqrt(self.E.item() / (self.H * self.W * self.C))
                print(f"sample {i:4d}  E = {self.E.item():.1f}  rms = {rms:.4f}")

    def build_grid(self, cols, verbose=True):
        """Tile the canvas as a regular grid of uniform cells (one tile each).

        Far more legible than the greedy variable-size boxes: every region of the
        original gets exactly one same-size tile, so the eye blends them into the
        picture instead of fighting big overlapping rectangles. `cols` sets the
        horizontal tile count; rows are chosen so cells stay ~square.

        Grid cells don't depend on each other for *matching* (the signature comes
        only from the static target), so all matches are done in ONE batched
        nearest-neighbour pass instead of a per-cell scan, and the per-cell SAT
        rebuild is skipped. That batched op is what a GPU would accelerate.
        """
        cols = max(1, int(cols))
        cell = max(2, self.W / cols)
        rows = max(1, round(self.H / cell))

        # Every cell's signature in one pooling op: pool the target to a
        # (rows*G, cols*G) grid so each cell contributes a GxG block (G=1 -> the
        # cell mean, which matches the average-color bank).
        g = self.grid_size if self.grid is not None else 1
        pooled = F.adaptive_avg_pool2d(self.T.unsqueeze(0), (rows * g, cols * g))
        sigs = (pooled.squeeze(0).view(self.C, rows, g, cols, g)
                .permute(1, 3, 2, 4, 0).reshape(rows * cols, g * g * self.C))

        bank = self.grid if self.grid is not None else self.avg  # (N, D)
        cand = self._batch_knn(sigs, bank, self.top_k)           # (M, k)
        j = torch.randint(cand.shape[1], (cand.shape[0],),
                          generator=self.gen, device=self.device)
        chosen = cand[torch.arange(cand.shape[0], device=self.device), j]  # (M,)

        n = rows * cols
        for idx in range(n):
            r, c = divmod(idx, cols)
            xs, xe = round(c * self.W / cols), round((c + 1) * self.W / cols)
            ys, ye = round(r * self.H / rows), round((r + 1) * self.H / rows)
            if xe - xs < 1 or ye - ys < 1:
                continue
            self.commit_tile(xs, ys, xe - xs, ye - ys, int(chosen[idx]), idx,
                             update_sat=False)
            if verbose and (idx + 1) % cols == 0:
                rms = math.sqrt(self.E.item() / (self.H * self.W * self.C))
                print(f"grid row {r + 1}/{rows}  ({idx + 1}/{n} tiles)  rms = {rms:.4f}")


def load_input(path, max_side=None):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    if max_side:
        w, h = im.size
        if max(w, h) > max_side:
            s = max_side / max(w, h)
            im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    arr = torch.from_numpy(np.asarray(im)).float() / 255.0  # (H, W, 3)
    return arr.permute(2, 0, 1)                              # (3, H, W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, required=True, help="target image")
    ap.add_argument("--samples", type=int, default=600, help="N tiles to place")
    ap.add_argument("--out", type=str, default="painting_dataset",
                    help="packed dataset dir (needs avg_colors.npy)")
    ap.add_argument("--candidates", type=int, default=256, help="K per sample")
    ap.add_argument("--hc-budget", type=int, default=20)
    ap.add_argument("--top-k", type=int, default=5, help="random among k color matches")
    ap.add_argument("--fit", choices=["cover", "stretch"], default="cover",
                    help="cover keeps tile aspect ratio (center-crop); stretch fills exactly")
    ap.add_argument("--opacity", type=float, default=1.0,
                    help="tile alpha 0-1; <1 blends with the layers underneath")
    ap.add_argument("--color-match", type=float, default=0.0,
                    help="0-1: tint each tile toward the target region so the "
                         "original stays visible. ~0.3-0.5 is a good range")
    ap.add_argument("--layout", choices=["greedy", "grid"], default="greedy",
                    help="greedy = adaptive variable-size boxes; grid = regular "
                         "uniform tiles (more legible, set density with --grid-cols)")
    ap.add_argument("--grid-cols", type=int, default=48,
                    help="grid layout: number of tile columns (rows auto, ~square)")
    ap.add_argument("--match", choices=["auto", "color", "grid"], default="auto",
                    help="tile matching: color = average tone; grid = GxG structure "
                         "(needs `tag_average_color.py --grid`); auto uses grid if tagged")
    ap.add_argument("--index", action="store_true",
                    help="use a k-d tree for ~O(log N) matching instead of a full "
                         "scan (big speedup on large datasets; grid match is PCA-approx)")
    ap.add_argument("--match-device", type=str, default=None,
                    help="device for the batched grid match (default CPU). 'cuda' "
                         "offloads fully; 'mps' offloads the distance math only "
                         "(topk stays on CPU) — a modest win on Apple GPUs")
    ap.add_argument("--norm", choices=["sse", "wsse", "lab"], default="sse",
                    help="error norm steering region search: sse (L2), wsse "
                         "(edge-weighted), lab (perceptual, CIELab)")
    ap.add_argument("--max-side", type=int, default=512, help="cap input resolution")
    ap.add_argument("--save", type=str, default="collage.png")
    ap.add_argument("--compare", action="store_true", help="also save target|collage")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    target = load_input(args.input, max_side=args.max_side)
    tiles = PackedImageDataset(args.out, to_float=False)
    avg = load_avg_colors(args.out)

    grid_colors = None
    if args.match in ("auto", "grid"):
        grid_colors, gsize = load_grid_colors(args.out)
        if args.match == "grid" and grid_colors is None:
            raise SystemExit("--match grid needs grid signatures: run "
                             "`python tag_average_color.py --out <dir> --grid 3`")
        if grid_colors is not None:
            print(f"grid matching on {gsize}x{gsize} signatures")
    print(f"target {tuple(target.shape[1:])}, {len(tiles)} tiles")

    collage = PaintingCollage(target, tiles, avg, seed=args.seed, top_k=args.top_k,
                              fit=args.fit, opacity=args.opacity, norm=args.norm,
                              color_match=args.color_match, grid_colors=grid_colors,
                              index=args.index, match_device=args.match_device)
    if args.layout == "grid":
        collage.build_grid(args.grid_cols)
    else:
        collage.build(args.samples, K=args.candidates, hc_budget=args.hc_budget)

    out = collage.render()  # (H, W, 3)
    from PIL import Image
    Image.fromarray((out.numpy() * 255).astype("uint8")).save(args.save)
    print(f"saved {args.save}")

    if args.compare:
        a = (target.permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype("uint8")
        b = (out.numpy() * 255).astype("uint8")
        cmp = np.concatenate([a, b], axis=1)
        cmp_path = os.path.splitext(args.save)[0] + "_compare.png"
        Image.fromarray(cmp).save(cmp_path)
        print(f"saved {cmp_path}  (target | collage)")


if __name__ == "__main__":
    main()
