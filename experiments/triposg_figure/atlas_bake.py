"""An atlas for a labelled mesh, and the photographs baked into it.

``unwrap`` cuts the mesh into charts that never span a label boundary (xatlas), ``rasterise`` finds the face and barycentric position of every
texel, and ``bake`` projects the front and back photographs through their fitted cameras into the texels, each view painting only the
surface it sees and weighted by how squarely the surface faces it.  Texels no view sees take the colour of the nearest one that is painted.
UV ``(u, v)`` addresses ``texture[int(v * size), int(u * size)]``; glTF's v runs the other way (``1 - v``).
"""

from __future__ import annotations

import numpy as np

__all__ = ['bake', 'rasterise', 'unwrap']

FACING = 0.2  # a surface turned more than about 78 degrees from the view, seen nearly edge on, is left to another view
MARGIN = 4  # pixels inside the person's mask that a view does not paint from, where the photograph blends with its backdrop
TURN = np.array([-1.0, 1.0, -1.0])  # a half turn about the y axis: the back view is the front view of the turned mesh


def unwrap(
    positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray, resolution: int = 2048, padding: int = 4
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions, faces, uv) of the mesh with every vertex split where the labels of its faces differ, and an atlas for it.

    A vertex is one vertex per label that uses it, so no chart can join two labels.  The result has the same faces in the same order; ``uv`` is
    (V, 2) in [0, 1].  ``resolution`` and ``padding`` are xatlas's atlas size and the texels kept clear round a chart.
    """
    import xatlas

    key = (faces.astype(np.int64) * 256 + face_labels[:, None]).reshape(-1)
    unique, inverse = np.unique(key, return_inverse=True)
    split_positions = positions[unique // 256]
    split_faces = inverse.reshape(-1, 3)
    atlas = xatlas.Atlas()
    atlas.add_mesh(split_positions.astype(np.float32), split_faces.astype(np.uint32))
    options = xatlas.PackOptions()
    options.resolution = resolution
    options.padding = padding
    atlas.generate(pack_options=options)
    mapping, indices, uv = atlas[0]
    return split_positions[mapping], indices.astype(np.int64), uv.astype(np.float64)


def rasterise(uv: np.ndarray, faces: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """(face index at each texel of a ``size`` square atlas, -1 outside every face; the texel's barycentric weights in that face)."""
    found = np.full((size, size), -1, dtype=np.int64)
    weights = np.zeros((size, size, 3), dtype=np.float64)
    corners = uv[faces] * size  # (F, 3, 2) in texel units
    for f in range(len(faces)):
        a, b, c = corners[f]
        low = np.floor(corners[f].min(axis=0) - 0.5).astype(int).clip(0, size - 1)
        high = np.ceil(corners[f].max(axis=0) + 0.5).astype(int).clip(0, size - 1)
        columns, rows = np.meshgrid(np.arange(low[0], high[0] + 1), np.arange(low[1], high[1] + 1))
        px, py = columns + 0.5, rows + 0.5
        det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
        if abs(det) < 1e-12:
            continue
        w0 = ((b[1] - c[1]) * (px - c[0]) + (c[0] - b[0]) * (py - c[1])) / det
        w1 = ((c[1] - a[1]) * (px - c[0]) + (a[0] - c[0]) * (py - c[1])) / det
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        found[rows[inside], columns[inside]] = f
        weights[rows[inside], columns[inside]] = np.stack([w0[inside], w1[inside], w2[inside]], axis=1)
    return found, weights


def _seen_colours(
    points: np.ndarray, normals: np.ndarray, photo: np.ndarray, camera, viewer, tolerance: float, mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """(colour, weight) of each of ``points`` as the front view ``camera`` of the mesh uploaded to ``viewer`` sees it; weight 0 where it does not."""
    from labels import FrontCamera

    assert isinstance(camera, FrontCamera)
    depth = viewer.render((0.0, 0.0, 1.0), (camera.cx, camera.cy, 0.0), camera.extent)[0]
    pixel = camera.project(points)
    columns, rows = np.rint(pixel[:, 0] - 0.5).astype(int), np.rint(pixel[:, 1] - 0.5).astype(int)
    inside = (columns >= 0) & (columns < camera.size) & (rows >= 0) & (rows < camera.size)
    columns, rows = columns.clip(0, camera.size - 1), rows.clip(0, camera.size - 1)
    nearest = depth[rows, columns]
    visible = inside & np.isfinite(nearest) & (points[:, 2] >= nearest - tolerance)
    if mask is not None:
        visible &= mask[rows, columns]
    weight = np.where(visible, np.clip(normals[:, 2] - FACING, 0.0, None) ** 2, 0.0)
    return photo[rows, columns].astype(np.float64), weight


def bake(
    positions: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    photos: dict[str, np.ndarray],
    cameras: dict,
    viewer,
    size: int,
    masks: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """The atlas picture, (size, size, 3) uint8, of the mesh painted from the ``photos`` of its ``cameras`` ('front' and 'back').

    A texel takes the average of what each view sees there, weighted by how squarely the surface faces that view; a texel no view sees takes
    the nearest painted texel's colour, which also fills the margin round the charts.  A view paints only from pixels ``MARGIN`` inside its mask
    in ``masks`` (boolean pictures), and only surfaces within about 78 degrees of face-on.
    """
    from scipy import ndimage

    found, bary = rasterise(uv, faces, size)
    covered = found >= 0
    face = found[covered]
    points = np.einsum('nk,nkc->nc', bary[covered], positions[faces[face]])
    triangle = positions[faces]
    normals = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    tolerance = 0.01 * float(np.ptp(positions[:, 1]))
    total = np.zeros((len(points), 3))
    mass = np.zeros(len(points))
    for name, photo in photos.items():
        turn = TURN if name == 'back' else np.ones(3)
        viewer.upload((positions * turn).astype(np.float32), faces.astype(np.uint32))
        inner = None if masks is None else ndimage.binary_erosion(masks[name], iterations=MARGIN)
        colour, weight = _seen_colours(points * turn, normals[face] * turn, photo, cameras[name], viewer, tolerance, inner)
        total += colour * weight[:, None]
        mass += weight
    painted = mass > 0
    texture = np.zeros((size, size, 3))
    texture[covered] = np.where(painted[:, None], total / np.maximum(mass, 1e-12)[:, None], 0.0)
    known = np.zeros((size, size), dtype=bool)
    known[covered] = painted
    if not known.all():
        _, (rows, columns) = ndimage.distance_transform_edt(~known, return_indices=True)
        texture = texture[rows, columns]
    return np.clip(texture, 0, 255).astype(np.uint8)
