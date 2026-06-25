"""
Fast nearest-tile lookup for the collage matcher.

Brute-force matching scans all N tiles for every placement: O(N) per lookup, so
O(N * placements) overall. With a regular grid of thousands of cells over a 100k+
tile dataset that scan dominates the run. A spatial index turns each lookup into
roughly O(log N).

The catch — the curse of dimensionality: a k-d tree is ~O(log N) only in *low*
dimensions. The average-color signature is 3-D, so a k-d tree over it is exact and
genuinely logarithmic. The GxG grid signature is G*G*3-D (27 for 3x3), where k-d
trees degrade toward a linear scan. So for high-D signatures we first project to a
handful of principal components (PCA via a thin SVD) and index *that*. The result
is approximate, but the matcher takes a random pick among the top-k and the collage
then tints the chosen tile toward the target (color_match), so a slightly off
neighbour never shows.

Build cost is O(N log N) once; queries are batched and logarithmic.
"""

import numpy as np
from scipy.spatial import cKDTree


class TileIndex:
    """k-d tree over tile signatures, with automatic PCA for high-dim signatures.

    vecs: (N, D) float array of tile signatures (avg colors or flattened grids).
    max_dim: project to at most this many dims before indexing (keeps the tree in
        the regime where it is actually logarithmic). D <= max_dim indexes as-is
        (exact); D > max_dim is PCA-reduced (approximate).
    """

    def __init__(self, vecs, max_dim=12):
        vecs = np.asarray(vecs, dtype=np.float32)
        self.mean = vecs.mean(axis=0)
        x = vecs - self.mean
        if x.shape[1] > max_dim:
            # Thin SVD -> top principal axes. Vt[:k] are the leading components.
            _, _, vt = np.linalg.svd(x, full_matrices=False)
            self.proj = vt[:max_dim].T.astype(np.float32)  # (D, max_dim)
            x = x @ self.proj
            self.exact = False
        else:
            self.proj = None
            self.exact = True
        self.tree = cKDTree(x)
        self.n = x.shape[0]

    def _transform(self, q):
        q = np.asarray(q, dtype=np.float32).reshape(1, -1) - self.mean
        return q @ self.proj if self.proj is not None else q

    def query(self, q, k):
        """Return the indices of the k nearest tiles to query vector q (1-D)."""
        k = min(int(k), self.n)
        _, idx = self.tree.query(self._transform(q), k=k)
        return np.atleast_1d(np.ravel(idx))
