"""An atlas for a labelled mesh, and the photographs baked into it.

``unwrap`` cuts the mesh into charts that never span a label boundary (xatlas), ``rasterise`` finds the face and barycentric position of every
texel, and ``bake`` projects the front and back photographs through their fitted cameras into the texels, each view painting only the
surface it sees and weighted by how squarely the surface faces it.  Texels no view sees take the colour of the nearest one that is painted.
UV ``(u, v)`` addresses ``texture[int(v * size), int(u * size)]``; glTF's v runs the other way (``1 - v``).
"""

from __future__ import annotations

import numpy as np

__all__ = ['ROTATIONS', 'bake', 'rasterise', 'unwrap']

FACING = 0.2  # a surface turned more than about 78 degrees from the view, seen nearly edge on, is left to another view
MARGIN = 4  # pixels inside the person's mask that a view does not paint from, where the photograph blends with its backdrop
# the mesh turned so that a view becomes a front view (looking down -z, +x to the right): ``p @ ROTATIONS[view].T``.  The side picture faces right, so its
# camera is at -x, and the turned mesh has the old z as its x and the old -x as its z.
ROTATIONS = {
    'front': np.eye(3),
    'back': np.diag([-1.0, 1.0, -1.0]),
    'side': np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]),
    # the same picture mirrored, seen from +x: the other flank, taking the figure to be left-right symmetric
    'side2': np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
}
SIDES = ('side', 'side2')
PRIMARY = ('front', 'back')
MIN_MASS = 0.01  # the weight below which a texel counts as bare
HEAD_LABELS = (1, 2, 3, 11)  # hat, hair, sunglasses and face: what the head pictures are aligned to; the shoulders in them are not
FACE_GAIN = 6.0  # how much more a face view weighs than a primary one: it is sharper, and the head is what is looked at
SIDE_FADE = 0.3  # a side view paints fully where the front and back weigh nothing, and not at all where they weigh this much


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


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab (D65) of sRGB colours, (N, 3) in 0..255."""
    linear = rgb / 255.0
    linear = np.where(linear > 0.04045, ((linear + 0.055) / 1.055) ** 2.4, linear / 12.92)
    xyz = linear @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[:, 1] - 16.0, 500.0 * (f[:, 0] - f[:, 1]), 200.0 * (f[:, 1] - f[:, 2])], axis=1)


def _rgb(lab: np.ndarray) -> np.ndarray:
    """sRGB colours in 0..255 of CIE Lab (D65) values (N, 3); the inverse of ``_lab``."""
    fy = (lab[:, 0] + 16.0) / 116.0
    fx, fz = fy + lab[:, 1] / 500.0, fy - lab[:, 2] / 200.0
    f = np.stack([fx, fy, fz], axis=1)
    xyz = np.where(f**3 > 0.008856, f**3, (f - 16.0 / 116.0) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    linear = xyz @ np.linalg.inv(np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]]))
    linear = np.clip(linear, 0.0, 1.0)
    return 255.0 * np.where(linear > 0.0031308, 1.055 * linear ** (1.0 / 2.4) - 0.055, 12.92 * linear)


def _matched(colours: np.ndarray, groups: np.ndarray, reference: np.ndarray, overlap: np.ndarray, own: np.ndarray) -> np.ndarray:
    """``colours`` (a view's, one per texel) shifted in Lab by what separates it from ``reference`` (the other views') over the texels ``overlap``.

    The shift is the median difference per group over at least 100 overlapping texels, at most 30 in lightness and 20 in each of a and b; a group with
    fewer has none.  ``own`` marks the texels the view sees; only those are shifted.
    """
    lab = _lab(colours[own])
    shifted = lab.copy()
    reference_lab = _lab(reference[overlap])
    overlap_lab = _lab(colours[overlap])
    for group in np.unique(groups[own]):
        here = groups[overlap] == group
        if here.sum() < 100:
            continue
        shift = np.median(reference_lab[here] - overlap_lab[here], axis=0)
        shift = np.clip(shift, [-30.0, -20.0, -20.0], [30.0, 20.0, 20.0])
        shifted[groups[own] == group] += shift
    out = colours.copy()
    out[own] = _rgb(shifted)
    return out


def _consistent(colours: np.ndarray, groups: np.ndarray, known: np.ndarray, known_groups: np.ndarray, limit: float = 3.0) -> np.ndarray:
    """A mask over ``colours``: True where one lies within ``limit`` standard deviations of the colours of ``known`` that share its group.

    The distance is Mahalanobis in Lab space; a group with fewer than 50 known colours has no palette to judge by and accepts everything.
    """
    accept = np.ones(len(colours), dtype=bool)
    lab = _lab(colours)
    known_lab = _lab(known)
    rng = np.random.default_rng(0)
    for group in np.unique(groups):
        pick = known_lab[known_groups == group]
        if len(pick) < 50:
            continue
        pick = pick[rng.choice(len(pick), min(len(pick), 20000), replace=False)]
        mean = pick.mean(axis=0)
        inverse = np.linalg.inv(np.cov(pick.T) + 4.0 * np.eye(3))
        here = groups == group
        delta = lab[here] - mean
        accept[here] = np.einsum('ni,ij,nj->n', delta, inverse, delta) < limit * limit
    return accept


def _seen_colours(
    points: np.ndarray, normals: np.ndarray, photo: np.ndarray, camera, viewer, tolerance: float, mask: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """(colour, weight) of each of ``points`` as the front view ``camera`` of the mesh uploaded to ``viewer`` sees it; weight 0 where it does not."""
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


def _fill_by_label(
    points: np.ndarray, groups: np.ndarray, colours: np.ndarray, painted: np.ndarray, neighbours: int = 12
) -> np.ndarray:
    """``colours`` with each unpainted texel given a blend of the colours of the ``neighbours`` nearest painted texels in 3D that share its group.

    The blend weights go as the inverse square of the distance, so a texel next to a painted one takes its colour and one far from all of them takes
    their average, a gradient and not a block.  A group with no painted texel borrows from every group.
    """
    from scipy.spatial import cKDTree

    out = colours.copy()
    todo = ~painted
    rng = np.random.default_rng(1)

    def tree(pick: np.ndarray):
        index = np.nonzero(pick)[0]
        if len(index) > 80000:
            index = rng.choice(index, 80000, replace=False)
        return index, cKDTree(points[index])

    everywhere = None
    for group in np.unique(groups[todo]):
        want = todo & (groups == group)
        own = painted & (groups == group)
        if own.any():
            index, near = tree(own)
        else:
            if everywhere is None:
                everywhere = tree(painted)
            index, near = everywhere
        count = min(neighbours, len(index))
        distance, nearest = near.query(points[want], k=count)
        if count == 1:
            distance, nearest = distance[:, None], nearest[:, None]
        weight = 1.0 / (distance + 1e-4) ** 2
        out[want] = (colours[index[nearest]] * weight[..., None]).sum(axis=1) / weight.sum(axis=1)[:, None]
    return out


def bake(
    positions: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    photos: dict[str, np.ndarray],
    cameras: dict,
    viewer,
    size: int,
    masks: dict[str, np.ndarray] | None = None,
    face_labels: np.ndarray | None = None,
    stats: dict[str, int] | None = None,
    sources: np.ndarray | None = None,
    rotations: dict[str, np.ndarray] | None = None,
    head: tuple[np.ndarray, float] | None = None,
) -> np.ndarray:
    """The atlas picture, (size, size, 3) uint8, of the mesh painted from the ``photos`` of its ``cameras`` ('front', 'back' and 'side').

    The front and back paint first: a texel takes the average of what each sees there, weighted by how squarely the surface faces it.  A
    view paints only from pixels ``MARGIN`` inside its mask in ``masks`` (boolean pictures), only surfaces within about 78 degrees of face-on, and only
    what its depth test sees.  The side view (a generated picture that adds detail the photograph lacks) then paints the texels they left
    bare, where its colour lies within three standard deviations of the colours the front and back gave that label (``face_labels``, one per face).
    A texel still bare takes the colour of the nearest painted texel of its label in 3D, and the margin round the charts that of the nearest in the atlas.
    Views named ``face_...`` (a sharper picture of the head, and turned ones) take their rotation from ``rotations`` and paint only the head labels
    (``HEAD_LABELS``) within ``head``, a centre and a radius: full weight inside the radius and none beyond one and four tenths of it, at ``FACE_GAIN`` times the weight a primary view
    has, so they take the head over from the front and back photographs where they see it.  They are matched to the primary views in exposure first.
    ``stats``, if given, receives the number of texels each stage painted (``primary``, ``side``, ``filled``); ``sources``, a (size, size) uint8
    array, receives 0 outside the charts and 1, 2 or 3 for a texel the front or back, the side view or the fill gave its colour.
    """
    from scipy import ndimage

    found, bary = rasterise(uv, faces, size)
    covered = found >= 0
    face = found[covered]
    points = np.einsum('nk,nkc->nc', bary[covered], positions[faces[face]])
    triangle = positions[faces]
    normals = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    groups = np.zeros(len(points), dtype=np.int64) if face_labels is None else face_labels[face].astype(np.int64)
    tolerance = 0.01 * float(np.ptp(positions[:, 1]))
    total = np.zeros((len(points), 3))
    mass = np.zeros(len(points))

    views = {**ROTATIONS, **(rotations or {})}

    def seen_from(name: str) -> tuple[np.ndarray, np.ndarray]:
        rotation = views[name]
        viewer.upload((positions @ rotation.T).astype(np.float32), faces.astype(np.uint32))
        inner = None if masks is None else ndimage.binary_erosion(masks[name], iterations=MARGIN)
        return _seen_colours(points @ rotation.T, normals[face] @ rotation.T, photos[name], cameras[name], viewer, tolerance, inner)

    for name in PRIMARY:
        if name in photos:
            colour, weight = seen_from(name)
            total += colour * weight[:, None]
            mass += weight
    painted = mass > MIN_MASS
    counted = {'primary': int(painted.sum()), 'side': 0}
    origin = np.where(painted, 1, 3).astype(np.uint8)
    primary_mass = mass.copy()
    primary_colour = total / np.maximum(mass, 1e-12)[:, None]
    if head is not None:
        distance = np.linalg.norm(points - head[0], axis=1)
        region = np.clip(1.0 - (distance - head[1]) / (0.4 * head[1]), 0.0, 1.0) * np.isin(groups, HEAD_LABELS)
        for name in photos:
            if not name.startswith('face_'):
                continue
            colour, weight = seen_from(name)
            sees = weight > 0
            colour = _matched(colour, groups, primary_colour, painted & sees, sees)
            weight = weight * region * FACE_GAIN
            total += colour * weight[:, None]
            mass += weight
            origin[weight > MIN_MASS] = 4
        painted = mass > MIN_MASS
    by_primary = primary_mass > MIN_MASS
    if by_primary.any():
        known = primary_colour[by_primary]
        fade = np.clip(1.0 - primary_mass / SIDE_FADE, 0.0, 1.0)  # a side view gives way to the front and back where they see squarely
        for name in SIDES:
            if name not in photos:
                continue
            colour, weight = seen_from(name)
            sees = weight > 0
            colour = _matched(colour, groups, primary_colour, by_primary & sees, sees)
            weight = weight * fade
            candidate = weight > MIN_MASS
            if not candidate.any():
                continue
            use = candidate.copy()
            use[candidate] = _consistent(colour[candidate], groups[candidate], known, groups[by_primary])
            total[use] += colour[use] * weight[use][:, None]
            mass[use] += weight[use]
            fresh = use & ~by_primary & ~(origin == 2)
            counted['side'] += int(fresh.sum())
            origin[use & ~by_primary] = 2
            painted = mass > MIN_MASS
    colours = np.where(painted[:, None], total / np.maximum(mass, 1e-12)[:, None], 0.0)
    if painted.any() and not painted.all():
        colours = _fill_by_label(points, groups, colours, painted)
    counted['filled'] = int((~painted).sum())
    if stats is not None:
        stats.update(counted)
    if sources is not None:
        sources[:] = 0
        sources[covered] = origin
    texture = np.zeros((size, size, 3))
    texture[covered] = colours
    if not covered.all():
        _, (rows, columns) = ndimage.distance_transform_edt(~covered, return_indices=True)
        texture = texture[rows, columns]
    return np.clip(texture, 0, 255).astype(np.uint8)
