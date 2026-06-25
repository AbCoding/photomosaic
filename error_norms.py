"""
Pluggable error norms for the greedy box painter / collage.

Each norm defines, over a candidate rectangle:
  * the optimal fill color (closed form), and
  * the residual error if filled with it,
both as O(1) summed-area-table (SAT) lookups over the target — so swapping the
norm doesn't change the algorithm's complexity.

Implemented (closed-form + SAT-O(1)):
  sse   — L2 / SSE. optimal color = mean. baseline.
  wsse  — weighted SSE. optimal = weighted mean. weights up-rank detailed/edge
          regions, preserving detail "for free" (7 SAT planes: W, W·T, W·T²).
  lab   — weighted SSE in CIELab. perceptual, ~same cost (SATs over Lab).

Not done here (the table's lower rows): L1 needs a 256-bin histogram SAT; L∞ a
range min/max table; quantile/gradient/SSIM aren't closed-form — those belong to
final scoring, not the inner loop (see metrics.py-style eval, not this module).

A norm exposes, all batched/vectorized:
  global_color()                  -> (C,) initial canvas color
  gain(x,y,w,h, err_sat)          -> (gain (B,), color_rgb (C,B))
  pixel_error(rendered, x,y,w,h)  -> (h,w) per-pixel error of a rendered RGB region
  masked_color(mask, x,y,w,h)     -> (C,) optimal RGB color over a boolean mask
"""

import torch

# SAT helpers live in opaque_boxes; import lazily-safe (this module is only
# imported once OpaqueBoxPainter is constructing, so opaque_boxes is loaded).
from opaque_boxes import build_sat, sat_query


# ---------------------------------------------------------------------------
# sRGB <-> CIELab (D65), channel-first (3, ...) tensors in [0, 1]
# ---------------------------------------------------------------------------
_RGB2XYZ = torch.tensor([[0.4124, 0.3576, 0.1805],
                         [0.2126, 0.7152, 0.0722],
                         [0.0193, 0.1192, 0.9505]])
_XYZ2RGB = torch.linalg.inv(_RGB2XYZ)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])
_EPS = 0.008856
_KAPPA = 7.787


def _srgb_to_linear(c):
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c):
    return torch.where(c <= 0.0031308, 12.92 * c, 1.055 * c.clamp(min=0) ** (1 / 2.4) - 0.055)


def rgb_to_lab(rgb):
    shape = rgb.shape
    flat = rgb.reshape(3, -1).clamp(0, 1)
    lin = _srgb_to_linear(flat)
    xyz = (_RGB2XYZ.to(flat)) @ lin / _WHITE.to(flat).view(3, 1)
    f = torch.where(xyz > _EPS, xyz.clamp(min=0) ** (1 / 3), _KAPPA * xyz + 16 / 116)
    L = 116 * f[1] - 16
    a = 500 * (f[0] - f[1])
    b = 200 * (f[1] - f[2])
    return torch.stack([L, a, b], 0).reshape(shape)


def lab_to_rgb(lab):
    shape = lab.shape
    L, a, b = lab.reshape(3, -1)
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    f = torch.stack([fx, fy, fz], 0)
    f3 = f ** 3
    xyz = torch.where(f3 > _EPS, f3, (f - 16 / 116) / _KAPPA) * _WHITE.to(lab).view(3, 1)
    lin = (_XYZ2RGB.to(lab)) @ xyz
    return _linear_to_srgb(lin).clamp(0, 1).reshape(shape)


# ---------------------------------------------------------------------------
# Edge/detail weight map (Sobel gradient magnitude -> weight >= 1)
# ---------------------------------------------------------------------------
def edge_weight(T, gain=4.0):
    """Per-pixel weight (H, W): 1 in flat areas, up to ~1+gain on strong edges."""
    gray = T.mean(0, keepdim=True).unsqueeze(0)  # (1,1,H,W)
    kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=T.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    gp = torch.nn.functional.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = torch.nn.functional.conv2d(gp, kx)
    gy = torch.nn.functional.conv2d(gp, ky)
    mag = torch.sqrt(gx * gx + gy * gy).squeeze()  # (H,W)
    mag = mag / (mag.max() + 1e-8)
    return 1.0 + gain * mag


# ---------------------------------------------------------------------------
# Norms
# ---------------------------------------------------------------------------
class _Norm:
    name = "base"

    def __init__(self, T):
        self.T = T
        self.C, self.H, self.W = T.shape
        self.device = T.device


class SSE(_Norm):
    """L2 baseline: optimal color = mean, error = area * variance."""
    name = "sse"

    def __init__(self, T):
        super().__init__(T)
        self.S1 = build_sat(T)
        self.S2 = build_sat(T * T)

    def global_color(self):
        return self.T.mean(dim=(1, 2))

    def gain(self, x, y, w, h, err_sat):
        area = (w * h).clamp(min=1).float()
        sumT = sat_query(self.S1, x, y, w, h)
        sumT2 = sat_query(self.S2, x, y, w, h)
        color = sumT / area
        E_new = (sumT2 - sumT * sumT / area).sum(dim=0)
        E_old = sat_query(err_sat, x, y, w, h)
        return E_old - E_new, color

    def pixel_error(self, rendered, x, y, w, h):
        sub = self.T[:, y:y + h, x:x + w]
        return ((sub - rendered) ** 2).sum(dim=0)

    def masked_color(self, mask, x, y, w, h):
        sub = self.T[:, y:y + h, x:x + w]
        cnt = mask.sum().clamp(min=1)
        return (sub * mask).sum(dim=(1, 2)) / cnt


class WeightedSSE(_Norm):
    """Weighted SSE: optimal = weighted mean. Detail/edge weighting preserves
    high-frequency regions at no extra asymptotic cost (7 SAT planes)."""
    name = "wsse"

    def __init__(self, T, weight=None, edge_gain=4.0, space="rgb"):
        super().__init__(T)
        self.Wm = edge_weight(T, edge_gain) if weight is None else weight  # (H,W)
        self.F = T if space == "rgb" else rgb_to_lab(T)  # feature space
        w3 = self.Wm.unsqueeze(0)
        self.SW = build_sat(self.Wm)            # scalar plane
        self.SWT = build_sat(self.F * w3)       # 3 planes
        self.SWT2 = build_sat(self.F * self.F * w3)  # 3 planes
        self._lab = space == "lab"

    def _feat_to_rgb(self, c):
        return lab_to_rgb(c) if self._lab else c

    def global_color(self):
        c = (self.F * self.Wm).sum(dim=(1, 2)) / self.Wm.sum()
        return self._feat_to_rgb(c.view(3, 1, 1)).view(3) if self._lab else c

    def gain(self, x, y, w, h, err_sat):
        sumW = sat_query(self.SW, x, y, w, h).clamp(min=1e-6)  # (B,)
        sumWT = sat_query(self.SWT, x, y, w, h)               # (C,B)
        sumWT2 = sat_query(self.SWT2, x, y, w, h)
        feat = sumWT / sumW
        E_new = (sumWT2 - sumWT * sumWT / sumW).sum(dim=0)
        E_old = sat_query(err_sat, x, y, w, h)
        return E_old - E_new, self._feat_to_rgb(feat)

    def pixel_error(self, rendered, x, y, w, h):
        subF = self.F[:, y:y + h, x:x + w]
        rF = rgb_to_lab(rendered) if self._lab else rendered
        wsub = self.Wm[y:y + h, x:x + w]
        return wsub * ((subF - rF) ** 2).sum(dim=0)

    def masked_color(self, mask, x, y, w, h):
        subF = self.F[:, y:y + h, x:x + w]
        wsub = self.Wm[y:y + h, x:x + w] * mask
        denom = wsub.sum().clamp(min=1e-6)
        c = (subF * wsub).sum(dim=(1, 2)) / denom
        return self._feat_to_rgb(c.view(3, 1, 1)).view(3) if self._lab else c


def make_norm(name, T, **kw):
    name = (name or "sse").lower()
    if name in ("sse", "l2"):
        return SSE(T)
    if name in ("wsse", "weighted"):
        return WeightedSSE(T, space="rgb", **kw)
    if name in ("lab", "lab_wsse", "perceptual"):
        return WeightedSSE(T, space="lab", **kw)
    raise ValueError(f"unknown norm '{name}' (use: sse, wsse, lab)")
