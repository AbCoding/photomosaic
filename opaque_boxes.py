
"""
Opaque box painter — greedy image approximation with rectangles.

Painter's algorithm: each box overwrites the pixels under its footprint; the last
box painted wins. For an opaque box on top, the optimal fill color is simply the
target mean over its footprint, and both that mean and the resulting error are
O(1) summed-area-table (SAT) lookups over the (static) target.

The whole construction is greedy:
  for each of N boxes:
      1. sample K random candidate rectangles, keep the best gain
      2. hill-climb (perturb x/y/w/h) until no improvement
      3. commit it (overwrite canvas, update error, record top-index)
then a few passes of exact color-only backfitting, which re-solves each box's
color over the region where it is still *visible* (topmost), not its full footprint.

Everything is vectorized with PyTorch so K can be large and candidate evaluation
is O(1) per rectangle. The only per-commit cost is rebuilding the error SAT,
which is O(H*W).

Run:  python "opaque_boxes.py" --target path/to/image.png --boxes 400
If no --target is given a synthetic test image is generated.
"""

import argparse
import math

import torch


def default_device():
    """Default compute device.

    CPU on purpose: the greedy painter is a sequential, sync-per-commit dependency
    chain of many tiny kernels, which is latency-bound. CPU has ~zero per-op
    latency and measured ~18x faster than MPS here. CUDA still helps for large
    batched work; pass device="mps"/"cuda" explicitly to override.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Summed-area tables
# ---------------------------------------------------------------------------
def build_sat(img):
    """Padded summed-area table.

    img: (..., H, W) -> sat: (..., H+1, W+1) with a zero first row/col so that
    a rectangle sum needs no boundary special-casing.
    """
    sat = torch.cumsum(torch.cumsum(img, dim=-1), dim=-2)
    sat = torch.nn.functional.pad(sat, (1, 0, 1, 0))  # pad left & top with zeros
    return sat


def sat_query(sat, x, y, w, h):
    """Sum over the rectangle [y, y+h) x [x, x+w) using a padded SAT.

    sat: (C, H+1, W+1) or (H+1, W+1). x, y, w, h are 1-D long tensors (batch B).
    Returns (C, B) for a channel SAT, or (B,) for a 2-D SAT.
    """
    x0, y0, x1, y1 = x, y, x + w, y + h
    if sat.dim() == 3:  # per-channel: (C, H+1, W+1)
        a = sat[:, y1, x1]
        b = sat[:, y0, x1]
        c = sat[:, y1, x0]
        d = sat[:, y0, x0]
    else:               # scalar map: (H+1, W+1)
        a = sat[y1, x1]
        b = sat[y0, x1]
        c = sat[y1, x0]
        d = sat[y0, x0]
    return a - b - c + d


# ---------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------
class OpaqueBoxPainter:
    def __init__(self, target, seed=0, device=None, norm="sse"):
        self.device = torch.device(device) if device else default_device()
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

        # T — target, kept channel-first (C, H, W) for cheap SAT math.
        self.T = target.to(self.device).float()
        self.C, self.H, self.W = self.T.shape

        # Pluggable error norm. It owns the target-side SATs and defines the
        # optimal fill color + residual for a rectangle. "sse" reproduces the
        # original mean-color / squared-error behaviour exactly.
        from error_norms import make_norm  # lazy: avoids an import cycle
        self.norm = make_norm(norm, self.T)

        # Canvas init to the norm's global optimal color (mean for SSE).
        c0 = self.norm.global_color()                       # (C,)
        self.canvas = c0.view(self.C, 1, 1).expand_as(self.T).clone()

        # Per-pixel error (in the norm's units) and its running sum.
        self.err = self.norm.pixel_error(self.canvas, 0, 0, self.W, self.H)  # (H, W)
        self.E = self.err.sum()
        self.err_sat = build_sat(self.err)                   # (H+1, W+1)

        # topIdx: index of the topmost box at each pixel (-1 = background).
        self.topIdx = torch.full((self.H, self.W), -1, dtype=torch.long,
                                 device=self.device)
        self.boxes = []  # list of (x, y, w, h, color_tensor)

    # -- candidate evaluation (fully batched) -------------------------------
    def gain(self, x, y, w, h):
        """Vectorized gain = E_old - E_new for a batch of B rectangles.

        Delegates to the active norm, which supplies the optimal fill color and
        residual. Returns (gain (B,), color (C, B)) with color in RGB.
        """
        return self.norm.gain(x, y, w, h, self.err_sat)

    # -- random rectangle sampling ------------------------------------------
    def _rand_rects(self, n, max_w, max_h):
        max_w = max(2, min(max_w, self.W))
        max_h = max(2, min(max_h, self.H))
        w = torch.randint(1, max_w + 1, (n,), generator=self.gen, device=self.device)
        h = torch.randint(1, max_h + 1, (n,), generator=self.gen, device=self.device)
        x = (torch.rand(n, generator=self.gen, device=self.device)
             * (self.W - w).float()).long()
        y = (torch.rand(n, generator=self.gen, device=self.device)
             * (self.H - h).float()).long()
        return x, y, w, h

    def _clamp(self, x, y, w, h):
        """Keep a batch of rectangles inside the image with w, h >= 1."""
        w = w.clamp(1, self.W)
        h = h.clamp(1, self.H)
        x = x.clamp(0, self.W - 1)
        y = y.clamp(0, self.H - 1)
        w = torch.minimum(w, self.W - x)
        h = torch.minimum(h, self.H - y)
        return x, y, w, h

    # -- hill climbing -------------------------------------------------------
    def _hill_climb(self, x, y, w, h, g, color, delta, budget):
        """Perturb (x, y, w, h) by +-delta on each axis, greedily accept the
        best improving neighbour, annealing delta on a stall."""
        # 8 neighbours: +/- delta on each of the 4 parameters.
        steps = torch.tensor(
            [[1, 0, 0, 0], [-1, 0, 0, 0],
             [0, 1, 0, 0], [0, -1, 0, 0],
             [0, 0, 1, 0], [0, 0, -1, 0],
             [0, 0, 0, 1], [0, 0, 0, -1]],
            device=self.device, dtype=torch.long)
        for _ in range(budget):
            d = max(1, int(delta))
            nx = x + steps[:, 0] * d
            ny = y + steps[:, 1] * d
            nw = w + steps[:, 2] * d
            nh = h + steps[:, 3] * d
            nx, ny, nw, nh = self._clamp(nx, ny, nw, nh)
            ng, ncolor = self.gain(nx, ny, nw, nh)
            best = int(torch.argmax(ng))
            if ng[best] > g:
                x, y, w, h = nx[best], ny[best], nw[best], nh[best]
                g, color = ng[best], ncolor[:, best]
            else:
                delta /= 2.0           # stall -> shrink the step
                if delta < 1:
                    break
        return x, y, w, h, g, color

    # -- commit --------------------------------------------------------------
    def commit(self, x, y, w, h, color, idx):
        xs, ys = int(x), int(y)
        xe, ye = xs + int(w), ys + int(h)
        col = color.view(self.C, 1, 1)
        rendered = col.expand(self.C, ye - ys, xe - xs)
        new_err = self.norm.pixel_error(rendered, xs, ys, xe - xs, ye - ys)  # (h, w)

        self.E += new_err.sum() - self.err[ys:ye, xs:xe].sum()
        self.canvas[:, ys:ye, xs:xe] = col
        self.err[ys:ye, xs:xe] = new_err
        self.topIdx[ys:ye, xs:xe] = idx
        self.boxes.append((xs, ys, int(w), int(h), color.clone()))
        # Rebuild the error SAT so the next candidate batch sees the new canvas.
        self.err_sat = build_sat(self.err)

    # -- construction --------------------------------------------------------
    def build(self, n_boxes, K=256, hc_budget=30, verbose=True):
        for i in range(n_boxes):
            # Coarse-to-fine size cap: big early boxes, shrinking to small ones.
            frac = 1.0 - i / max(1, n_boxes)
            max_w = max(2, int(self.W * (0.08 + 0.6 * frac)))
            max_h = max(2, int(self.H * (0.08 + 0.6 * frac)))

            x, y, w, h = self._rand_rects(K, max_w, max_h)
            x, y, w, h = self._clamp(x, y, w, h)
            g, color = self.gain(x, y, w, h)
            b = int(torch.argmax(g))
            bx, by, bw, bh, bg, bc = x[b], y[b], w[b], h[b], g[b], color[:, b]

            delta = max(2.0, min(max_w, max_h) / 4.0)
            bx, by, bw, bh, bg, bc = self._hill_climb(
                bx, by, bw, bh, bg, bc, delta, hc_budget)

            if bg <= 0:
                continue  # no candidate helps; skip this slot
            self.commit(bx, by, bw, bh, bc, i)

            if verbose and (i % 25 == 0 or i == n_boxes - 1):
                print(f"box {i:4d}  E = {self.E.item():.1f}  "
                      f"rms = {math.sqrt(self.E.item() / (self.H * self.W * self.C)):.4f}")

    # -- color-only backfit (exact) -----------------------------------------
    def backfit_colors(self, passes=3, verbose=True):
        """Re-solve each box's color over its *visible* (topmost) region.

        Once a box is partly buried, its optimal color is the target mean over
        the pixels where it is still topmost, not over its full footprint.
        """
        for p in range(passes):
            for i, (x, y, w, h, _) in enumerate(self.boxes):
                vis = self.topIdx[y:y + h, x:x + w] == i      # visible mask
                count = int(vis.sum())
                if count == 0:
                    continue
                # Optimal color over the visible pixels only (norm-aware: mean
                # for SSE, weighted/Lab mean otherwise), as RGB.
                c_new = self.norm.masked_color(vis, x, y, w, h)  # (C,)

                # Update canvas / err / E only where this box is visible.
                col = c_new.view(self.C, 1, 1)
                old_err_sub = self.err[y:y + h, x:x + w]
                new_err_full = self.norm.pixel_error(
                    col.expand(self.C, h, w), x, y, w, h)
                self.canvas[:, y:y + h, x:x + w] = torch.where(
                    vis.unsqueeze(0), col, self.canvas[:, y:y + h, x:x + w])
                upd_err = torch.where(vis, new_err_full, old_err_sub)
                self.E += upd_err.sum() - old_err_sub.sum()
                self.err[y:y + h, x:x + w] = upd_err
                self.boxes[i] = (x, y, w, h, c_new)
            self.err_sat = build_sat(self.err)
            if verbose:
                print(f"backfit pass {p}  E = {self.E.item():.1f}")

    def render(self):
        """Return the rendered canvas as (H, W, C) in [0, 1]-ish float."""
        return self.canvas.permute(1, 2, 0).clamp(0, 1).cpu()


# ---------------------------------------------------------------------------
# Demo / CLI
# ---------------------------------------------------------------------------
def synthetic_target(H=128, W=128):
    yy, xx = torch.meshgrid(torch.linspace(0, 1, H), torch.linspace(0, 1, W),
                            indexing="ij")
    r = (0.5 + 0.5 * torch.sin(6 * xx)) * (1 - yy)
    g = xx * yy
    b = 0.5 + 0.5 * torch.cos(5 * yy)
    img = torch.stack([r, g, b], dim=0)  # (3, H, W)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=str, default=None, help="path to an image")
    ap.add_argument("--boxes", type=int, default=300)
    ap.add_argument("--candidates", type=int, default=256, help="K per box")
    ap.add_argument("--hc-budget", type=int, default=30)
    ap.add_argument("--backfit-passes", type=int, default=3)
    ap.add_argument("--norm", choices=["sse", "wsse", "lab"], default="sse",
                    help="error norm: sse (L2), wsse (edge-weighted SSE), "
                         "lab (perceptual weighted SSE in CIELab)")
    ap.add_argument("--out", type=str, default="opaque_boxes_out.png")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.target:
        from PIL import Image
        import numpy as np
        im = Image.open(args.target).convert("RGB")
        arr = torch.from_numpy(np.asarray(im)).float() / 255.0  # (H, W, 3)
        target = arr.permute(2, 0, 1)                            # (3, H, W)
    else:
        target = synthetic_target()
        print("No --target given; using a synthetic image.")

    painter = OpaqueBoxPainter(target, seed=args.seed, norm=args.norm)
    painter.build(args.boxes, K=args.candidates, hc_budget=args.hc_budget)
    painter.backfit_colors(passes=args.backfit_passes)

    out = painter.render()  # (H, W, 3)
    try:
        from PIL import Image
        import numpy as np
        Image.fromarray((out.numpy() * 255).astype("uint8")).save(args.out)
        print(f"saved -> {args.out}")
    except ImportError:
        torch.save(out, args.out + ".pt")
        print(f"PIL not available; saved tensor -> {args.out}.pt")


if __name__ == "__main__":
    main()
