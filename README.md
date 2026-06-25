# photomosaic

Rebuild any image as a mosaic of thousands of smaller images, on CPU/GPU with PyTorch.

![example](examples/wave_collage10k_compare.png)

*Left: original. Right: reconstructed from a dataset of paintings.*

## How it works

1. **Pack** a folder (or a HuggingFace dataset) of images into one memory-mapped blob.
2. **Tag** each tile with its average color, and optionally a coarse `G×G` color grid.
3. **Match** every region of the target to the closest tile (by tone or `G×G` structure)
   and paint it in, optionally tinting the tile toward the target so the original
   stays readable.

## Quick start

```bash
pip install -r requirements.txt

# 1. build a tile dataset (local folder, or --hf-dataset huggan/wikiart)
python build_image_dataset.py --image-dir ~/pictures --num 10000 --out painting_dataset

# 2. tag colors (--grid 3 enables structure-aware matching)
python tag_average_color.py --out painting_dataset --grid 3

# 3. make a collage
python painting_collage.py --input photo.jpg --layout grid --grid-cols 64 \
    --color-match 0.4 --compare
```

Or run the GUI: `streamlit run collage_gui.py`

## Key options (`painting_collage.py`)

| Flag | What it does |
|------|--------------|
| `--layout grid\|greedy` | uniform grid tiles (legible) vs. adaptive variable-size boxes |
| `--grid-cols N` | grid density (more columns = smaller tiles = more legible) |
| `--color-match 0–1` | tint each tile toward the target; ~0.3–0.5 keeps the original visible |
| `--match color\|grid` | match by average tone or `G×G` structure (needs `--grid` tagging) |
| `--index` | k-d tree for ~`O(log N)` matching on large datasets |
| `--match-device cuda\|mps` | offload the batched grid match to a GPU |

## Files

- `build_image_dataset.py` — pack images into a memmapped blob
- `tag_average_color.py` — per-tile average color + `G×G` signatures
- `painting_collage.py` — the collage builder (greedy + grid layouts)
- `tile_index.py` — k-d tree (with PCA for high-dim) for fast matching
- `opaque_boxes.py` / `error_norms.py` — greedy rectangle painter + pluggable norms
- `composite_canvas.py` — paste images onto a canvas by coordinates
- `paint_dataset.py` — demo: fetch a public-domain painting and repaint it
- `collage_gui.py` — Streamlit UI

## License

MIT
