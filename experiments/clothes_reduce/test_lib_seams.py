"""Vertices a texture seam splits at one place stay together through the garment's per-vertex steps."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'image_fit_scan'))
import lib


def split_strip():
    """Two quads side by side, joined along x = 1 by coincident but separate vertices (a seam); the second quad stands behind the first."""
    P = np.array([[0, 0, 0.0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [1, 0, 0], [2, 0, 0], [2, 1, 0], [1, 1, 0]], float)
    P[[0, 3], 2] = 0.05; P[[1, 2, 4, 7], 2] = 0.02; P[[5, 6], 2] = -0.03                 # clear of the body at the seam and the first quad, inside it at the second quad's far edge
    return P, np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])


def test_push_out_moves_the_vertices_a_seam_splits_together():
    P, T = split_strip()
    body = np.array([[x, y, 0.0] for x in np.linspace(-1, 3, 9) for y in np.linspace(-1, 2, 7)]); nrm = np.tile([0.0, 0.0, 1.0], (len(body), 1))
    moved, _ = lib.push_out(P, T, body, nrm, clearance=0.008, reach=0.07)
    assert np.allclose(moved[1], moved[4]) and np.allclose(moved[2], moved[7])
