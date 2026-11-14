"""A person's photographs painted onto a body's UV atlas.

Each atlas texel is a point on the posed body.  Where a view sees that point (the point is the nearest surface along the view's line of sight, and faces
the camera) the texel takes the photograph's pixel there, weighted by how squarely it faces the camera; texels no view sees take the colour of the
nearest texel that has one.  The result is the colour of the person's clothes, skin and hair on a body whose shape came from their silhouette.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'image_fit_scan'))

DIRECTION = {'front': np.array([0.0, 0.0, 1.0]), 'back': np.array([0.0, 0.0, -1.0])}
#: How far in metres a point may lie behind the nearest surface in a view and still be seen.
TOLERANCE = 0.025


def rasterised(uv: np.ndarray, triangles: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(triangle index at each texel, -1 outside the layout; barycentric coordinates), for a layout with v up."""
    from lib import uv_raster

    return uv_raster(uv, triangles, size)


def bake(P, T, N, uv, views, size: int = 2048) -> np.ndarray:
    """The atlas (size by size by 3, uint8) of the posed body ``P`` (triangles ``T``, vertex normals ``N``, ``uv`` with v up) painted from ``views``.

    A view has ``camera`` (``silhouette.Camera``), ``photo`` (rows, columns, 3 in 0..255), ``mask`` (where the person is, eroded to keep edge pixels out)
    and ``depth`` (the height towards the viewer of the nearest surface in each pixel, from the renderer).
    """
    from scipy import ndimage

    tri_map, bary = rasterised(uv, T, size)
    inside = tri_map >= 0
    ys, xs = np.nonzero(inside)
    tri, weights = tri_map[ys, xs], bary[ys, xs]
    points = (P[T[tri]] * weights[:, :, None]).sum(1)
    normals = (N[T[tri]] * weights[:, :, None]).sum(1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    total, colour = np.zeros(len(points)), np.zeros((len(points), 3))
    for view in views:
        camera = view.camera
        xy = np.rint(camera.project(points)).astype(int)
        h, w = view.depth.shape
        ok = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        col, row = np.clip(xy[:, 0], 0, w - 1), np.clip(xy[:, 1], 0, h - 1)
        toward = points[:, 2] * (1.0 if camera.view == 'front' else -1.0)
        nearest = view.depth[row, col]
        seen = ok & np.isfinite(nearest) & (np.abs(toward - nearest) < TOLERANCE) & view.mask[row, col]
        facing = np.clip(normals @ DIRECTION[camera.view], 0.0, 1.0)
        weight = np.where(seen, facing**2, 0.0)
        colour += weight[:, None] * view.photo[row, col]
        total += weight
    unseen = total <= 1e-3
    for view in views[:1] if len(views) == 1 else []:
        unseen &= (
            normals @ DIRECTION[view.camera.view] <= 0.05
        )  # only what faces away: a surface hidden behind another is not the photograph's                         # a sheet with one view: what it cannot see is taken from where it falls in the picture
        camera = view.camera
        xy = np.rint(camera.project(points[unseen])).astype(int)
        h, w = view.depth.shape
        col, row = np.clip(xy[:, 0], 0, w - 1), np.clip(xy[:, 1], 0, h - 1)
        inside = view.mask[row, col]
        colour[np.nonzero(unseen)[0][inside]] = view.photo[row[inside], col[inside]] * 1e-2
        total[np.nonzero(unseen)[0][inside]] = 1e-2
    atlas = np.zeros((size, size, 3))
    known = np.zeros((size, size), bool)
    got = total > 1e-3
    atlas[ys[got], xs[got]] = colour[got] / total[got, None]
    known[ys[got], xs[got]] = True
    _, (iy, ix) = ndimage.distance_transform_edt(
        ~known, return_indices=True
    )  # texels no view sees, and the gutter, take the nearest seen texel
    return np.clip(atlas[iy, ix], 0, 255).astype(np.uint8)
