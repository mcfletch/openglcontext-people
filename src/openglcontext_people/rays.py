"""Which rays leave a surface through cloth: the test for skin that a garment is over.

``blocked`` answers, for a set of rays, whether each one passes through a triangle of a mesh facing away
from the ray's origin. The triangles are held in a grid of cells, and a ray looks only at the triangles in
the cells along it.
"""

from __future__ import annotations

import numpy as np

__all__ = ['blocked', 'hits']

#: The side of a grid cell, in metres.
CELL = 0.05
_SPAN = 1 << 20
#: How far outside a triangle's edge a ray can cross and still count, as a share of the triangle, so a ray
#: through the edge two triangles share is not lost between them.
EDGE = 1e-6


def _keys(cells: np.ndarray) -> np.ndarray:
    """One integer for each row of cell numbers (x, y, z)."""
    shifted = cells.astype(np.int64) + (_SPAN >> 1)
    return (shifted[..., 0] * _SPAN + shifted[..., 1]) * _SPAN + shifted[..., 2]


def _grid(corners: np.ndarray, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """The cell keys in sorted order, and the triangle in each: every cell a triangle's box reaches."""
    low = np.floor((corners.min(axis=1) - margin) / CELL).astype(np.int64)
    high = np.floor((corners.max(axis=1) + margin) / CELL).astype(np.int64)
    size = high - low + 1
    count = size.prod(axis=1)
    owner = np.repeat(np.arange(len(corners)), count)
    start = np.cumsum(count) - count
    within = np.arange(int(count.sum())) - np.repeat(start, count)
    sx, sy = size[owner, 0], size[owner, 1]
    offset = np.column_stack([within % sx, (within // sx) % sy, within // (sx * sy)])
    keys = _keys(low[owner] + offset)
    order = np.argsort(keys, kind='stable')
    return keys[order], owner[order]


def _crossings(
    origins: np.ndarray,
    directions: np.ndarray,
    corners: np.ndarray,
    normals: np.ndarray,
    rays: np.ndarray,
    triangles: np.ndarray,
    start: float,
    stop: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For (ray, triangle) pairs, which cross, how far along the ray, and whether the ray leaves the front face."""
    a, b, c = corners[triangles, 0], corners[triangles, 1], corners[triangles, 2]
    d = directions[rays]
    edge1, edge2 = b - a, c - a
    pvec = np.cross(d, edge2)
    det = np.einsum('ij,ij->i', edge1, pvec)
    leaving = np.einsum('ij,ij->i', normals[triangles], d) > 0.0
    safe = np.where(np.abs(det) < 1e-12, 1.0, det)
    tvec = origins[rays] - a
    u = np.einsum('ij,ij->i', tvec, pvec) / safe
    qvec = np.cross(tvec, edge1)
    v = np.einsum('ij,ij->i', d, qvec) / safe
    t = np.einsum('ij,ij->i', edge2, qvec) / safe
    inside = (u >= -EDGE) & (v >= -EDGE) & (u + v <= 1.0 + EDGE)
    crossing = (np.abs(det) >= 1e-12) & inside & (t >= start) & (t <= stop)
    return crossing, t, leaving


def hits(
    origins: np.ndarray,
    directions: np.ndarray,
    positions: np.ndarray,
    triangles: np.ndarray,
    reach: float = 0.3,
    behind: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Every crossing of a ray with a triangle: the ray, the triangle, the distance along the ray, and facing.

    ``directions`` are unit vectors. A crossing is between ``behind`` metres before the origin and ``reach``
    after it. The facing is True where the ray leaves through the front face, the one the triangle's winding
    makes face the way the ray goes, and False where it meets the back of the triangle.
    """
    nothing = np.zeros(0, dtype=np.int64)
    if not len(origins) or not len(triangles):
        return nothing, nothing, np.zeros(0), np.zeros(0, dtype=bool)
    corners = positions[triangles]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-12)
    keys, owner = _grid(corners, 0.25 * CELL)
    steps = int(np.ceil((reach + behind) / (0.5 * CELL))) + 1
    along = np.linspace(-behind, reach, steps)
    found: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for first in range(0, len(origins), 4096):
        rows = slice(first, first + 4096)
        samples = origins[rows, None, :] + along[None, :, None] * directions[rows, None, :]
        cell_keys = _keys(np.floor(samples / CELL)).reshape(-1)
        low = np.searchsorted(keys, cell_keys, side='left')
        high = np.searchsorted(keys, cell_keys, side='right')
        count = high - low
        ray = np.repeat(np.arange(len(cell_keys)) // steps, count)
        place = (
            np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count) + np.repeat(low, count)
        )
        pairs = ray.astype(np.int64) * len(triangles) + owner[place]
        pairs.sort()
        pairs = pairs[np.concatenate([[True], pairs[1:] != pairs[:-1]])] if len(pairs) else pairs
        local, tri = pairs // len(triangles), pairs % len(triangles)
        crossing, t, leaving = _crossings(
            origins[rows], directions[rows], corners, face, local, tri, -behind, reach
        )
        found.append((local[crossing] + first, tri[crossing], t[crossing], leaving[crossing]))
    return tuple(np.concatenate(column) for column in zip(*found, strict=True))  # type: ignore[return-value]


def blocked(
    origins: np.ndarray,
    directions: np.ndarray,
    positions: np.ndarray,
    triangles: np.ndarray,
    reach: float = 0.3,
    behind: float = 0.02,
) -> np.ndarray:
    """A mask over the rays: True where the ray leaves through a triangle within ``reach`` metres.

    A triangle counts when the ray crosses its front face, between ``behind`` metres before the origin and
    ``reach`` after it: a surface that has sunk a little past the origin still blocks.
    """
    result = np.zeros(len(origins), dtype=bool)
    ray, _, _, leaving = hits(origins, directions, positions, triangles, reach, behind)
    result[ray[leaving]] = True
    return result
