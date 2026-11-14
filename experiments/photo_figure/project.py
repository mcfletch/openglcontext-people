"""A person's photographs painted onto a body's UV atlas.

Each atlas texel is a point on the posed body.  Where a view sees that point (the point is the nearest surface along the view's line of sight, and faces
the camera) the texel takes the photograph's pixel there, weighted by how squarely it faces the camera; texels no view sees take the colour of the
nearest texel that has one.  The result is the colour of the person's clothes, skin and hair on a body whose shape came from their silhouette.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import silhouette

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'image_fit_scan'))

DIRECTION = {view: np.array(direction) for view, direction in silhouette.DIRECTIONS.items()}
#: How far in metres a point may lie behind the nearest surface in a view and still be seen.
TOLERANCE = 0.025
#: The weight (facing squared) at which the other views see a point well enough that a fallback view adds nothing to it.
GRAZING = 0.25


def rasterised(uv: np.ndarray, triangles: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(triangle index at each texel, -1 outside the layout; barycentric coordinates), for a layout with v up."""
    from lib import uv_raster

    return uv_raster(uv, triangles, size)


def bake(P, T, N, uv, views, size: int = 2048) -> np.ndarray:
    """The atlas (size by size by 3, uint8) of the posed body ``P`` (triangles ``T``, vertex normals ``N``, ``uv`` with v up) painted from ``views``.

    A view has ``camera`` (``silhouette.Camera``), ``photo`` (rows, columns, 3 in 0..255), ``mask`` (where the person is, eroded to keep edge pixels out)
    ``depth`` (the height towards the viewer of the nearest surface in each pixel, from the renderer) and, optionally, ``fallback`` (False by default).  A fallback view's pixels count only where the other views see a point
    obliquely or not at all, for a view whose picture was not photographed and may differ from the others in detail.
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
    primary = 0.0
    for view in sorted(views, key=lambda v: getattr(v, 'fallback', False)):
        camera = view.camera
        xy = np.rint(camera.project(points)).astype(int)
        h, w = view.depth.shape
        ok = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        col, row = np.clip(xy[:, 0], 0, w - 1), np.clip(xy[:, 1], 0, h - 1)
        toward = silhouette.toward(camera.view, points)
        nearest = view.depth[row, col]
        seen = ok & np.isfinite(nearest) & (np.abs(toward - nearest) < TOLERANCE) & view.mask[row, col]
        facing = np.clip(normals @ DIRECTION[camera.view], 0.0, 1.0)
        weight = np.where(seen, facing**2, 0.0)
        if getattr(view, 'fallback', False):
            weight = weight * np.clip(1.0 - primary / GRAZING, 0.0, 1.0)
        else:
            primary = primary + weight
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
