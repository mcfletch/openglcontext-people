"""The outer layer of a thin solid scan: faces that look out to open space from many directions.

A scan of cloth is a closed solid with a layer on each side. From the outside a face of the inner layer is only visible
through the neck, hem and cuffs; a face of the outer layer is visible from most of the hemisphere in front of it.
"""
import numpy as np
from scipy import sparse

def sphere_directions(n):
    k = np.arange(n) + 0.5; phi = np.arccos(1 - 2 * k / n); theta = np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(theta) * np.sin(phi), np.cos(phi), np.sin(theta) * np.sin(phi)], 1)

def face_adjacency(F, n_vertices):
    """Sparse symmetric face-to-face adjacency through shared edges (by vertex index)."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); f = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, 1); key = key[:, 0].astype(np.int64) * n_vertices + key[:, 1]
    order = np.argsort(key); key, f = key[order], f[order]
    same = key[1:] == key[:-1]
    a, b = f[:-1][same], f[1:][same]
    A = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(len(F),) * 2); return (A + A.T).tocsr()

def openness(viewer, P, F, views=128, cone=0.3):
    """For each face, the share of the directions in the cone about its normal from which it is visible."""
    N = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    centre = (P.min(0) + P.max(0)) / 2; extent = np.linalg.norm(P.max(0) - P.min(0)) / 2 * 1.02
    seen = np.zeros(len(F)); possible = np.zeros(len(F))
    viewer.upload(P, F)
    for d in sphere_directions(views):
        _, _, ident = viewer.render(d, centre, extent)
        ids = np.unique(ident[ident >= 0]); facing = (N @ d) > cone
        possible += facing; seen[ids[facing[ids]]] += 1
    return seen / np.maximum(possible, 1), N

def outer_shell(viewer, P, F, views=128, keep=0.12, smooth=2):
    """Boolean mask over ``F`` of the faces of the outer layer."""
    ratio, N = openness(viewer, P, F, views)
    A = face_adjacency(F, len(P)); deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    r = ratio.copy()
    for _ in range(smooth): r = 0.5 * r + 0.5 * (A @ r) / deg
    return r > keep, ratio, r
