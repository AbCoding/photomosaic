"""
Build a packed, downsampled image dataset that's fast to read from PyTorch.

Goal: ingest 10k+ images, keep each image's *proper aspect ratio* but cap its
resolution (longest side -> --max-side), and store everything on disk in a layout
that torch can random-access quickly.

Storage layout (in --out, default ./painting_dataset/):
    images.bin   one big uint8 blob: every image's HxWx3 pixels, concatenated
    meta.npz     offsets (N+1 int64) and shapes (N x 2 int32: H, W)
    config.json  max_side, count, channels, dtype, blob filename

Why a single blob + offset index instead of 10k .pt/.jpg files?
  * one file handle, memory-mapped: __getitem__ slices the mmap with no per-image
    open()/decode(), so random access stays fast even at 100k+ images.
  * variable H/W is fine — the offset index records each image's shape, so we keep
    true dimensions rather than forcing a square crop.

Sources (pick one):
    --hf-dataset huggan/wikiart           stream from HuggingFace (needs `datasets`)
    --image-dir /path/to/images           recurse a local folder
    --synthetic 200                        generate fake images (no network; for tests)

Examples:
    python build_image_dataset.py --hf-dataset huggan/wikiart --num 12000 --max-side 256
    python build_image_dataset.py --image-dir ~/art --num 10000 --max-side 320
    python build_image_dataset.py --synthetic 64 --self-test
"""

import argparse
import glob
import json
import os

import numpy as np
from PIL import Image

# Torch is only needed for the Dataset class / self-test, import lazily so the
# pure builder can run in a minimal environment.


# ---------------------------------------------------------------------------
# Image -> downsampled uint8 array
# ---------------------------------------------------------------------------
def resize_keep_aspect(im, max_side):
    """Downsample so the longer side == max_side, preserving aspect ratio.

    Never upsamples (small images are left as-is). Returns an (H, W, 3) uint8
    numpy array.
    """
    im = im.convert("RGB")
    w, h = im.size
    longest = max(w, h)
    if longest > max_side:
        scale = max_side / longest
        new_w = max(1, round(w * scale))
        new_h = max(1, round(h * scale))
        im = im.resize((new_w, new_h), Image.LANCZOS)
    return np.asarray(im, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Source iterators -> yield PIL images
# ---------------------------------------------------------------------------
def iter_hf(name, image_col=None, split="train"):
    """Stream a HuggingFace image dataset (no full download up front)."""
    from datasets import load_dataset  # lazy; `pip install datasets`
    ds = load_dataset(name, split=split, streaming=True)
    for ex in ds:
        if image_col is None:
            # auto-detect the first PIL-image-valued field
            image_col = next((k for k, v in ex.items()
                              if isinstance(v, Image.Image)), None)
            if image_col is None:
                raise ValueError(f"no image column found; keys={list(ex.keys())}")
        img = ex[image_col]
        if isinstance(img, Image.Image):
            yield img


def iter_dir(root, patterns=("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")):
    """Recurse a local directory for image files."""
    for pat in patterns:
        for path in glob.iglob(os.path.join(root, "**", pat), recursive=True):
            try:
                yield Image.open(path)
            except Exception:
                continue  # skip unreadable files


def iter_synthetic(n, rng_seed=0):
    """Generate random-sized gradient images. Network-free, for testing."""
    rng = np.random.default_rng(rng_seed)
    for _ in range(n):
        h = int(rng.integers(120, 600))
        w = int(rng.integers(120, 600))
        base = rng.integers(0, 255, size=(1, 1, 3), dtype=np.uint8)
        ramp = np.linspace(0, 1, w)[None, :, None]
        arr = (base * ramp + rng.integers(0, 60)).clip(0, 255).astype(np.uint8)
        arr = np.broadcast_to(arr, (h, w, 3)).copy()
        yield Image.fromarray(arr)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------
def build(source, out_dir, max_side=256, num=None, log_every=500):
    os.makedirs(out_dir, exist_ok=True)
    blob_path = os.path.join(out_dir, "images.bin")

    offsets = [0]          # byte offset of each image; len == N+1
    shapes = []            # (H, W) per image
    offset = 0
    kept = 0

    with open(blob_path, "wb", buffering=1 << 20) as blob:
        for img in source:
            try:
                arr = resize_keep_aspect(img, max_side)
            except Exception:
                continue
            if arr.ndim != 3 or arr.shape[2] != 3:
                continue
            h, w = arr.shape[:2]
            blob.write(arr.tobytes())
            offset += h * w * 3
            offsets.append(offset)
            shapes.append((h, w))
            kept += 1
            if kept % log_every == 0:
                gb = offset / 1e9
                print(f"  packed {kept} images  ({gb:.2f} GB)")
            if num is not None and kept >= num:
                break

    offsets = np.asarray(offsets, dtype=np.int64)
    shapes = np.asarray(shapes, dtype=np.int32)
    np.savez(os.path.join(out_dir, "meta.npz"), offsets=offsets, shapes=shapes)

    config = {
        "blob": "images.bin",
        "count": kept,
        "channels": 3,
        "dtype": "uint8",
        "max_side": max_side,
        "total_bytes": int(offset),
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    print(f"done: {kept} images, {offset / 1e9:.2f} GB -> {out_dir}")
    return config


# ---------------------------------------------------------------------------
# Fast torch access: memory-mapped Dataset
# ---------------------------------------------------------------------------
class PackedImageDataset:
    """torch.utils.data.Dataset over the packed blob.

    Returns CxHxW float tensors in [0, 1]. Sizes vary, so the default DataLoader
    collate won't stack them — pass a transform that resizes to a common size,
    or use `collate_fn=list` and handle variable sizes downstream.
    """

    def __init__(self, out_dir, transform=None, to_float=True, device=None):
        import torch  # lazy; duck-typed Dataset (has __len__/__getitem__) so a
        self._torch = torch  # DataLoader accepts it without a module-load import
        with open(os.path.join(out_dir, "config.json")) as f:
            self.config = json.load(f)
        meta = np.load(os.path.join(out_dir, "meta.npz"))
        self.offsets = meta["offsets"]
        self.shapes = meta["shapes"]
        # Memory-map the blob: pages load on demand, shared across workers.
        self.blob = np.memmap(os.path.join(out_dir, self.config["blob"]),
                              dtype=np.uint8, mode="r")
        self.transform = transform
        self.to_float = to_float
        # device: leave None for CPU tensors (safe with DataLoader workers — MPS
        # isn't fork-safe). Set e.g. "mps" for single-process GPU access.
        self.device = torch.device(device) if device else None

    def __len__(self):
        return self.config["count"]

    def __getitem__(self, i):
        start, end = int(self.offsets[i]), int(self.offsets[i + 1])
        h, w = int(self.shapes[i, 0]), int(self.shapes[i, 1])
        arr = np.asarray(self.blob[start:end]).reshape(h, w, 3)
        t = self._torch.from_numpy(arr.copy()).permute(2, 0, 1)  # C, H, W uint8
        if self.device is not None:
            t = t.to(self.device)
        if self.to_float:
            t = t.float() / 255.0
        if self.transform is not None:
            t = self.transform(t)
        return t


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf-dataset", type=str, help="HuggingFace dataset name")
    src.add_argument("--image-dir", type=str, help="local image folder (recursive)")
    src.add_argument("--synthetic", type=int, help="N synthetic images (no network)")

    ap.add_argument("--image-col", type=str, default=None,
                    help="HF column holding the image (auto-detected if omitted)")
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--num", type=int, default=None, help="cap on images kept")
    ap.add_argument("--max-side", type=int, default=256)
    ap.add_argument("--out", type=str, default="painting_dataset")
    ap.add_argument("--self-test", action="store_true",
                    help="after building, read a few items back via torch")
    args = ap.parse_args()

    if args.hf_dataset:
        source = iter_hf(args.hf_dataset, args.image_col, args.split)
    elif args.image_dir:
        source = iter_dir(args.image_dir)
    else:
        source = iter_synthetic(args.synthetic)

    build(source, args.out, max_side=args.max_side, num=args.num)

    if args.self_test:
        ds = PackedImageDataset(args.out)
        print(f"\nself-test: dataset len = {len(ds)}")
        for i in (0, len(ds) // 2, len(ds) - 1):
            t = ds[i]
            print(f"  item {i}: shape={tuple(t.shape)} dtype={t.dtype} "
                  f"min={t.min():.3f} max={t.max():.3f}")


if __name__ == "__main__":
    main()
