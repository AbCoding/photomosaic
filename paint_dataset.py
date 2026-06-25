"""
Pick a random public-domain painting from a small online "dataset" (Wikimedia
Commons) and remake it with the opaque-box painter.

The dataset here is just a curated list of Wikimedia Commons file names, fetched
on demand via Special:FilePath (which redirects to the real image and can
server-side resize via ?width=). No API key, no heavy dataset download.

Run:  python "paint_dataset.py"                  # random painting
      python "paint_dataset.py" --pick 2         # specific index
      python "paint_dataset.py" --boxes 2000     # more detail
"""

import argparse
import io
import os
import random
import urllib.parse
import urllib.request

import numpy as np
import torch
from PIL import Image

from opaque_boxes import OpaqueBoxPainter

# A tiny "dataset": (title, Wikimedia Commons filename). All public domain.
PAINTINGS = [
    ("The Great Wave off Kanagawa — Hokusai",
     "The_Great_Wave_off_Kanagawa.jpg"),
    ("The Starry Night — van Gogh",
     "Vincent_van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg"),
    ("Girl with a Pearl Earring — Vermeer",
     "1665_Girl_with_a_Pearl_Earring.jpg"),
    ("The Birth of Venus — Botticelli",
     "Sandro_Botticelli_-_La_nascita_di_Venere_-_Google_Art_Project_-_edited.jpg"),
    ("The Scream — Munch",
     "Edvard_Munch,_1893,_The_Scream,_oil,_tempera_and_pastel_on_cardboard,"
     "_91_x_73_cm,_National_Gallery_of_Norway.jpg"),
    ("The Kiss — Klimt", "Gustav_Klimt_016.jpg"),
    ("Impression, Sunrise — Monet",
     "Claude_Monet,_Impression,_soleil_levant.jpg"),
    ("American Gothic — Grant Wood",
     "Grant_DeVolson_Wood_-_American_Gothic.jpg"),
    ("The Tower of Babel — Bruegel",
     "Pieter_Bruegel_the_Elder_-_The_Tower_of_Babel_(Vienna)"
     "_-_Google_Art_Project_-_edited.jpg"),
]

FILEPATH = "https://commons.wikimedia.org/wiki/Special:FilePath/"


def fetch(filename, width=900):
    """Download a Commons file (server-resized to `width`) as a PIL image."""
    url = FILEPATH + urllib.parse.quote(filename) + f"?width={width}"
    req = urllib.request.Request(url, headers={"User-Agent": "box-painter/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    return Image.open(io.BytesIO(data)).convert("RGB")


def to_tensor(im):
    arr = torch.from_numpy(np.asarray(im)).float() / 255.0  # (H, W, 3)
    return arr.permute(2, 0, 1)                              # (3, H, W)


def side_by_side(orig, recon, path):
    """Save target | reconstruction as one image for easy comparison."""
    a = (orig.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype("uint8")
    b = (recon.numpy() * 255).astype("uint8")
    canvas = np.concatenate([a, b], axis=1)
    Image.fromarray(canvas).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", type=int, default=None, help="dataset index")
    ap.add_argument("--boxes", type=int, default=1200)
    ap.add_argument("--candidates", type=int, default=400)
    ap.add_argument("--width", type=int, default=900, help="download width")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--outdir", type=str, default=".")
    args = ap.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    idx = args.pick if args.pick is not None else random.randrange(len(PAINTINGS))
    title, fname = PAINTINGS[idx]
    print(f"[{idx}] {title}")
    print("downloading ...")
    im = fetch(fname, width=args.width)
    print(f"  -> {im.size[0]}x{im.size[1]}")

    target = to_tensor(im)
    painter = OpaqueBoxPainter(target, seed=args.seed or 0)
    painter.build(args.boxes, K=args.candidates)
    painter.backfit_colors(passes=3)

    recon = painter.render()  # (H, W, 3)
    slug = "".join(c if c.isalnum() else "_" for c in title.split(" — ")[0]).lower()
    recon_path = os.path.join(args.outdir, f"{slug}_boxes.png")
    cmp_path = os.path.join(args.outdir, f"{slug}_compare.png")
    Image.fromarray((recon.numpy() * 255).astype("uint8")).save(recon_path)
    side_by_side(target.to(recon.dtype), recon, cmp_path)
    print(f"saved {recon_path}")
    print(f"saved {cmp_path}  (original | {args.boxes} boxes)")


if __name__ == "__main__":
    main()
