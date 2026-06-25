"""
Streamlit GUI for the painting collage.

Upload a painting, pick how many tiles / how the tiles are matched, and it
reconstructs your image as a mosaic of dataset paintings, shown side by side.

Run:  streamlit run collage_gui.py
(needs the packed dataset in ./painting_dataset with avg_colors.npy)
"""

import io
import os
import time

import numpy as np
import streamlit as st
import torch
from PIL import Image

from build_image_dataset import PackedImageDataset
from painting_collage import PaintingCollage
from tag_average_color import load_avg_colors, load_grid_colors

DATASET_DIR = os.path.join(os.path.dirname(__file__), "painting_dataset")


# --- dataset loaded once and cached across reruns --------------------------
@st.cache_resource(show_spinner="Loading painting dataset…")
def load_dataset(out_dir):
    tiles = PackedImageDataset(out_dir, to_float=False)
    avg = load_avg_colors(out_dir)
    grid_colors, grid_size = load_grid_colors(out_dir)
    return tiles, avg, grid_colors, grid_size


def pil_to_target(im, max_side):
    """PIL image -> (3, H, W) float tensor in [0, 1], capped to max_side."""
    im = im.convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        s = max_side / max(w, h)
        im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
    arr = torch.from_numpy(np.asarray(im)).float() / 255.0  # (H, W, 3)
    return arr.permute(2, 0, 1)


def to_uint8_img(t_hwc):
    return (t_hwc.numpy() * 255).astype("uint8")


# --- page ------------------------------------------------------------------
st.set_page_config(page_title="Painting Collage", layout="wide")
st.title("🎨 Painting Collage")
st.caption("Upload an image — it gets rebuilt from a mosaic of dataset paintings.")

if not os.path.isfile(os.path.join(DATASET_DIR, "avg_colors.npy")):
    st.error(f"No tagged dataset at {DATASET_DIR}. Build it first:\n\n"
             "`python build_image_dataset.py --hf-dataset huggan/wikiart "
             "--num 10000 --out painting_dataset` then "
             "`python tag_average_color.py --out painting_dataset`")
    st.stop()

tiles, avg, grid_colors, grid_size = load_dataset(DATASET_DIR)

with st.sidebar:
    st.header("Settings")
    layout = st.radio("Layout", ["grid", "greedy"], horizontal=True,
                      help="grid = regular uniform tiles (most legible); "
                           "greedy = adaptive variable-size boxes.")
    if layout == "grid":
        grid_cols = st.slider("Grid columns", 8, 160, 48, step=4,
                              help="Tile columns across the image; rows auto. "
                                   "More columns = smaller tiles = more legible.")
        samples = 0
    else:
        grid_cols = 48
        samples = st.slider("Tiles (samples)", 100, 12000, 900, step=100,
                            help="More tiles = finer detail, slower. Scale this up "
                                 "with the resolution cap to fill a larger canvas.")
    if grid_colors is not None:
        use_grid_match = st.checkbox(
            f"Structure match ({grid_size}×{grid_size})", value=True,
            help="Match tiles by coarse layout, not just average color — "
                 "keeps the original's shapes readable.")
    else:
        use_grid_match = False
        st.caption("Tip: run `tag_average_color.py --grid 3` for structure matching.")
    use_index = st.checkbox("Fast index (k-d tree)", value=False,
                            help="~O(log N) matching instead of a full scan. Worth "
                                 "it on large datasets; grid match becomes PCA-approx.")
    max_side = st.select_slider(
        "Resolution cap",
        [256, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 3072, 4096],
        value=512,
        help="Longest side of the working image. Larger = sharper tiles but "
             "much slower / more memory; bump 'Tiles' up to fill the extra area.")
    top_k = st.slider("Color-match top-k", 1, 20, 6,
                      help="1 = closest color match; higher = more variety.")
    candidates = st.slider("Search candidates (K)", 50, 800, 300, step=50,
                           help="Rectangles tried per tile placement.")
    fit = st.radio("Tile fit", ["cover", "stretch"], horizontal=True,
                   help="cover keeps aspect ratio (center-crop); stretch fills exactly.")
    norm = st.selectbox("Error norm", ["sse", "wsse", "lab"], index=0,
                        format_func=lambda n: {"sse": "SSE (L2)",
                                               "wsse": "Weighted SSE (edges)",
                                               "lab": "Lab (perceptual)"}[n],
                        help="sse = mean/L2 baseline; wsse up-weights detailed "
                             "regions; lab matches color perceptually in CIELab.")
    opacity = st.slider("Tile opacity", 0.1, 1.0, 1.0, step=0.05,
                        help="1.0 = opaque overwrite; lower blends tiles with layers below.")
    color_match = st.slider("Color match", 0.0, 1.0, 0.35, step=0.05,
                            help="Tints each tile toward the target so the original "
                                 "stays visible. 0 = raw tiles; ~0.3-0.5 keeps tile "
                                 "texture but makes the picture readable; 1 = blur.")
    seed = st.number_input("Seed", value=0, step=1)
    st.markdown(f"**Dataset:** {len(tiles)} paintings")

uploaded = st.file_uploader("Upload a painting", type=["png", "jpg", "jpeg", "webp", "bmp"])

if uploaded is None:
    st.info("⬆️ Upload an image to begin.")
    st.stop()

src = Image.open(io.BytesIO(uploaded.read()))
target = pil_to_target(src, max_side)
H, W = target.shape[1], target.shape[2]

if st.button("Generate collage", type="primary"):
    collage = PaintingCollage(
        target, tiles, avg, seed=int(seed), top_k=top_k, fit=fit,
        opacity=opacity, norm=norm, color_match=color_match,
        grid_colors=grid_colors if use_grid_match else None, index=use_index)

    t0 = time.time()
    if layout == "grid":
        with st.spinner(f"Painting a {grid_cols}-column grid…"):
            collage.build_grid(grid_cols, verbose=False)
    else:
        # Single build call so the coarse-to-fine size schedule runs end to end.
        with st.spinner(f"Painting {samples} tiles…"):
            collage.build(samples, K=candidates, hc_budget=20, verbose=False)
    dt = time.time() - t0

    out = collage.render()  # (H, W, 3)
    # Honest RGB RMS from the render (collage.E is in the chosen norm's units).
    rms = (out - target.permute(1, 2, 0)).pow(2).mean().sqrt().item()

    c1, c2 = st.columns(2)
    c1.subheader("Original")
    c1.image(to_uint8_img(target.permute(1, 2, 0).clamp(0, 1)), use_container_width=True)
    n_tiles = len(collage.placements)
    c2.subheader(f"Collage · {n_tiles} tiles")
    c2.image(to_uint8_img(out), use_container_width=True)

    st.success(f"Done in {dt:.1f}s · RMS error {rms:.4f} · {W}×{H}")
    buf = io.BytesIO()
    Image.fromarray(to_uint8_img(out)).save(buf, format="PNG")
    st.download_button("⬇️ Download collage", buf.getvalue(),
                       file_name="collage.png", mime="image/png")
else:
    st.image(src, caption="Uploaded — click Generate", width=400)
