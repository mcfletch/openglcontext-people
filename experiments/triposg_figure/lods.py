"""Levels of detail for a rigged figure: the same skeleton and atlas at fewer triangles.

Each level is the full mesh reduced by ``opengl_decimate`` with each side of a texture seam reading its own chart (``lock_seams`` is off: holding every seam exactly stops a 12 000 triangle figure at about 4 000), so every level reads the one atlas, and the vertices that matter
to how a figure looks (the head, the ends of the limbs) weighted up so they keep their triangles.  The skin weights of a reduced vertex are those of the nearest vertex of the
full mesh: bone numbers cannot be blended, and the nearest vertex is the one the reduced vertex was merged from.
"""

from __future__ import annotations

import numpy as np
from opengl_decimate import SimplifyOptions, simplify

__all__ = ['reduce_rigged']


def reduce_rigged(
    mesh: dict[str, np.ndarray], target: int, importance: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """``mesh`` (``positions``, ``normals``, ``uv``, ``triangles``, ``joints``, ``weights``) reduced to about ``target`` triangles.

    ``importance`` is a weight per vertex of ``mesh`` for the decimator's ``vertex_weight`` (one for all by default).  The result has the same keys.
    """
    from scipy.spatial import cKDTree

    attributes = {
        'POSITION': mesh['positions'].astype(np.float32),
        'NORMAL': mesh['normals'].astype(np.float32),
        'TEXCOORD_0': mesh['uv'].astype(np.float32),
    }
    options = SimplifyOptions(
        target_count=target,
        boundary_weight=3.0,
        vertex_weight=None if importance is None else np.asarray(importance, float),
    )
    result = simplify(attributes, np.asarray(mesh['triangles'], np.uint32).reshape(-1), options)
    positions = result.attributes['POSITION'].astype(float)
    normals = result.attributes['NORMAL'].astype(float)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    _, nearest = cKDTree(mesh['positions']).query(positions)
    return {
        'positions': positions,
        'normals': normals,
        'uv': result.attributes['TEXCOORD_0'].astype(float),
        'triangles': result.indices.reshape(-1, 3).astype(int),
        'joints': mesh['joints'][nearest],
        'weights': mesh['weights'][nearest],
    }
