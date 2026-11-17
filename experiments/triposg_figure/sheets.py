"""A box-projection atlas for a figure: whole sheets a person can read and repaint, in place of the charts a generic unwrapper cuts.

The figure's faces are grouped by the direction they face (front, back, right, left, top, bottom) and each group is laid flat by orthographic
projection along that direction, so the front sheet is the figure seen from the front, the back sheet the figure seen from the back, and the side sheets
hold the flanks of the arms, legs and head.  A face that another face of its sheet covers from the viewing direction, such as the lining of a coat behind
its front, goes to a further sheet of that direction, so no two faces of a sheet share texels.  The head is a group of its own, laid out larger so
the face has more texels than the body.  The sheets are packed whole: a sheet's empty corners hold other sheets.

The mesh the generator makes is rough at the scale of its triangles, so each face's direction is taken from its neighbourhood.  A face that
folds over in the projection shares texels with the surface it folds onto.
"""

from __future__ import annotations

import numpy as np

__all__ = ['unwrap_sheets']

#: Each view's direction to the viewer, then the figure's axes that run right and down on its sheet.
VIEWS = (
    ((0, 0, 1), (1, 0, 0), (0, -1, 0)),  # front
    ((0, 0, -1), (-1, 0, 0), (0, -1, 0)),  # back
    ((1, 0, 0), (0, 0, -1), (0, -1, 0)),  # right of the figure
    ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),  # left of the figure
    ((0, 1, 0), (1, 0, 0), (0, 0, 1)),  # top
    ((0, -1, 0), (-1, 0, 0), (0, 0, 1)),  # bottom
)
TOWARD = np.array([view[0] for view in VIEWS], float)
RIGHT = np.array([view[1] for view in VIEWS], float)
DOWN = np.array([view[2] for view in VIEWS], float)
MAXIMUM_LAYERS = 12
#: The barycentric weights of the points of a face looked at for a nearer face over it: a lattice, so that a large face under a small one is found.
PROBES = np.array(
    [(a / 6, b / 6, (6 - a - b) / 6) for a in range(7) for b in range(7 - a)] + [(1 / 3, 1 / 3, 1 / 3)]
)


def unwrap_sheets(
    positions: np.ndarray,
    faces: np.ndarray,
    head: np.ndarray | None = None,
    resolution: int = 2048,
    padding: int = 4,
    head_density: float = 2.0,
    smoothing: int = 15,
    minimum: int = 40,
    tolerance: float = 0.02,
    edge_on: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions, faces, uv) of the mesh with every vertex split where its faces lie on different sheets, and an atlas of sheets for it.

    ``head`` is a boolean per face, the faces laid out ``head_density`` times as large along each side as the rest.  Each face takes the view
    nearest its normal averaged over ``smoothing`` rounds with its neighbours', and a run of fewer than ``minimum`` faces of one view joins the
    view round it; a face whose normal has a cosine with its view's direction below ``edge_on`` (0: a face turned away from it) takes the view nearest its own normal; a face seen nearly edge on keeps its neighbours' sheet and has almost no texels of its own, so it shows the colours of the texels beside it.  A face lies on a further sheet of its view for each surface ``tolerance`` metres or more in front of it.  The result has the
    same faces in the same order; ``uv`` is (V, 2) in [0, 1], u to the right and v down a sheet, and the sheets leave ``padding`` texels clear
    round them in a ``resolution`` atlas.
    """
    from scipy import ndimage

    corners = positions[faces]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2.0
    normals = cross / np.maximum(2.0 * area, 1e-20)[:, None]
    neighbours = _adjacent_faces(faces)
    view = np.argmax(_averaged(normals, neighbours, smoothing) @ TOWARD.T, axis=1)
    view = _absorb_small_runs(view, neighbours, minimum)
    own = np.argmax(normals @ TOWARD.T, axis=1)
    view = np.where(
        np.einsum('fk,fk->f', normals, TOWARD[view]) < edge_on, own, view
    )  # seen edge on, a face has no texels of its own
    group = np.zeros(len(faces), int) if head is None else head.astype(int)
    layer = np.zeros(len(faces), int)
    for member in (0, 1):
        for direction in range(len(VIEWS)):
            chosen = np.nonzero((group == member) & (view == direction))[0]
            if len(chosen):
                layer[chosen] = _layers(corners[chosen], direction, tolerance)
    _, sheet = np.unique((group * len(VIEWS) + view) * (MAXIMUM_LAYERS + 1) + layer, return_inverse=True)
    sheet = sheet.reshape(-1)
    flat = np.stack(
        [np.einsum('fck,fk->fc', corners, RIGHT[view]), np.einsum('fck,fk->fc', corners, DOWN[view])], axis=2
    )
    density = np.where(group == 1, head_density, 1.0)
    placed = _pack(flat, sheet, density, resolution, padding, ndimage)
    key = faces.astype(np.int64) * (sheet.max() + 1) + sheet[:, None]
    unique, inverse = np.unique(key.reshape(-1), return_inverse=True)
    uv = np.zeros((len(unique), 2))
    uv[inverse] = placed.reshape(-1, 2) / resolution
    return positions[unique // (sheet.max() + 1)], inverse.reshape(-1, 3), uv


def _adjacent_faces(faces: np.ndarray) -> np.ndarray:
    """The (E, 2) pairs of faces that share an edge."""
    import trimesh

    return np.asarray(
        trimesh.Trimesh(np.zeros((int(faces.max()) + 1, 3)), faces, process=False).face_adjacency
    )


def _averaged(normals: np.ndarray, neighbours: np.ndarray, rounds: int) -> np.ndarray:
    """``normals`` each averaged with its neighbours' ``rounds`` times and made unit length again."""
    out = normals.copy()
    for _ in range(rounds):
        total = out.copy()
        np.add.at(total, neighbours[:, 0], out[neighbours[:, 1]])
        np.add.at(total, neighbours[:, 1], out[neighbours[:, 0]])
        out = total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-20)
    return out


def _absorb_small_runs(view: np.ndarray, neighbours: np.ndarray, minimum: int) -> np.ndarray:
    """``view`` with every connected run of fewer than ``minimum`` faces of one view given the view most often met along its border."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    view = view.copy()
    for _ in range(6):
        same = view[neighbours[:, 0]] == view[neighbours[:, 1]]
        joined = neighbours[same]
        graph = coo_matrix((np.ones(len(joined)), (joined[:, 0], joined[:, 1])), shape=(len(view),) * 2)
        _, run = connected_components(graph, directed=False)
        small = np.bincount(run)[run] < minimum
        if not small.any():
            break
        votes = np.zeros((len(view), len(VIEWS)))
        for here, there in ((0, 1), (1, 0)):
            border = small[neighbours[:, here]] & ~small[neighbours[:, there]]
            np.add.at(votes, (neighbours[border, here], view[neighbours[border, there]]), 1.0)
        view = np.where(small & (votes.sum(axis=1) > 0), np.argmax(votes, axis=1), view)
    return view


def _layers(corners: np.ndarray, direction: int, tolerance: float, resolution: int = 400) -> np.ndarray:
    """The layer (0 up to ``MAXIMUM_LAYERS``) of each face of ``corners`` (F, 3, 3) seen from ``direction``: how many passes of removing the faces nothing covers it takes.

    A face is covered where another face of the view lies at least ``tolerance`` nearer the viewer at any of the points of a lattice over it (``PROBES``).
    """
    right, down = corners @ RIGHT[direction], corners @ DOWN[direction]
    depth = corners @ TOWARD[direction]
    scale = (resolution - 1) / max(np.ptp(right), np.ptp(down), 1e-9)
    column, row = (right - right.min()) * scale, (down - down.min()) * scale
    layer = np.zeros(len(corners), int)
    live = np.arange(len(corners))
    weights = PROBES
    height, width = int(np.ceil(row.max())) + 2, int(np.ceil(column.max())) + 2
    for level in range(MAXIMUM_LAYERS):
        nearest = np.full((height, width), -np.inf)
        for face in live:
            _paint_depth(nearest, column[face], row[face], depth[face])
        probe_x = np.rint(column[live] @ weights.T).astype(int)
        probe_y = np.rint(row[live] @ weights.T).astype(int)
        covered = (nearest[probe_y, probe_x] > depth[live] @ weights.T + tolerance).any(axis=1)
        if not covered.any():
            break
        layer[live[covered]] = level + 1
        live = live[covered]
    return layer


def _paint_depth(nearest: np.ndarray, column: np.ndarray, row: np.ndarray, depth: np.ndarray) -> None:
    """Raise ``nearest`` (H, W) to the depth of a triangle at every pixel centre it covers."""
    low_x, high_x = int(np.floor(column.min())), int(np.ceil(column.max()))
    low_y, high_y = int(np.floor(row.min())), int(np.ceil(row.max()))
    xs, ys = np.meshgrid(np.arange(low_x, high_x + 1), np.arange(low_y, high_y + 1))
    determinant = (row[1] - row[2]) * (column[0] - column[2]) + (column[2] - column[1]) * (row[0] - row[2])
    if abs(determinant) < 1e-9:
        return
    w0 = ((row[1] - row[2]) * (xs - column[2]) + (column[2] - column[1]) * (ys - row[2])) / determinant
    w1 = ((row[2] - row[0]) * (xs - column[2]) + (column[0] - column[2]) * (ys - row[2])) / determinant
    w2 = 1.0 - w0 - w1
    inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
    value = w0 * depth[0] + w1 * depth[1] + w2 * depth[2]
    nearest[ys[inside], xs[inside]] = np.maximum(nearest[ys[inside], xs[inside]], value[inside])


def _pack(
    flat: np.ndarray, sheet: np.ndarray, density: np.ndarray, resolution: int, padding: int, ndimage
) -> np.ndarray:
    """The texel position (F, 3, 2) of every corner of ``flat`` (F, 3, 2, metres on its sheet) once each sheet is placed whole in a ``resolution`` square.

    The sheets are scaled alike, the larger by ``density``, as big as they go with ``padding`` texels between them; each goes where its coverage fits among those
    already placed, the largest first.
    """
    from PIL import Image, ImageDraw
    from scipy.signal import fftconvolve

    count = int(sheet.max()) + 1
    members = [np.nonzero(sheet == number)[0] for number in range(count)]
    origin = np.array([flat[m].reshape(-1, 2).min(axis=0) for m in members])
    sheet_density = np.array([density[m[0]] for m in members])

    def attempt(scale: float) -> np.ndarray | None:
        bitmaps, texels = [], []
        for number, m in enumerate(members):
            pixels = (flat[m] - origin[number]) * scale * sheet_density[number]
            height, width = (
                int(np.ceil(pixels[..., 1].max())) + 2 * padding + 2,
                int(np.ceil(pixels[..., 0].max())) + 2 * padding + 2,
            )
            image = Image.new('L', (width, height), 0)
            draw = ImageDraw.Draw(image)
            for triangle in pixels + padding + 1:
                draw.polygon([tuple(point) for point in triangle], fill=1)
            bitmaps.append(ndimage.binary_dilation(np.asarray(image) > 0, iterations=padding))
            texels.append(pixels)
        spots = _place(bitmaps, resolution, fftconvolve)
        if spots is None:
            return None
        out = np.zeros(flat.shape)
        for number, m in enumerate(members):
            out[m] = texels[number] + spots[number] + padding + 1
        return out

    covered = sum(float(np.abs(_signed_area(flat[m])).sum()) * density[m[0]] ** 2 for m in members)
    scale = np.sqrt(0.5 * resolution**2 / max(covered, 1e-12))
    best, fits, fails = attempt(scale), scale, None
    if best is None:
        fits, fails = None, scale
        for _ in range(60):
            scale *= 0.9
            best = attempt(scale)
            if best is not None:
                fits = scale
                break
            fails = scale
        if best is None:
            raise ValueError('the sheets do not fit the atlas')
    else:
        for _ in range(40):
            grown = attempt(fits * 1.15)
            if grown is None:
                fails = fits * 1.15
                break
            best, fits = grown, fits * 1.15
    for _ in range(4):  # between the largest scale known to fit and the smallest known not to
        if fails is None:
            break
        middle = 0.5 * (fits + fails)
        found = attempt(middle)
        if found is None:
            fails = middle
        else:
            best, fits = found, middle
    return best


def _signed_area(triangles: np.ndarray) -> np.ndarray:
    """The area of each of (F, 3, 2) triangles, positive when its corners run one way."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]))


def _place(bitmaps: list[np.ndarray], size: int, correlate) -> np.ndarray | None:
    """The (row-free) (x, y) texel of each bitmap's corner in a ``size`` square where none overlaps another, the larger first, or None where one has no room."""
    taken = np.zeros((size, size))
    spots = np.zeros((len(bitmaps), 2), int)
    for number in sorted(range(len(bitmaps)), key=lambda i: -int(bitmaps[i].sum())):
        bitmap = bitmaps[number]
        height, width = bitmap.shape
        if height > size or width > size:
            return None
        overlap = correlate(taken, bitmap[::-1, ::-1].astype(float), mode='valid')
        free = np.argwhere(overlap < 0.5)
        if not len(free):
            return None
        row, column = free[np.argmin(free[:, 0] * 1.0 + free[:, 1] * 0.25)]
        taken[row : row + height, column : column + width] += bitmap
        spots[number] = (column, row)
    return spots
