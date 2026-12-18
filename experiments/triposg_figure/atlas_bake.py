"""An atlas for a labelled mesh, and the photographs baked into it.

``unwrap`` cuts the mesh into charts that never span a label boundary (xatlas), ``rasterise`` finds the face and barycentric position of every
texel, and ``bake`` projects the front and back photographs through their fitted cameras into the texels, each view painting only the
surface it sees and weighted by how squarely the surface faces it.  Texels no view sees take the colour of the nearest one that is painted.
UV ``(u, v)`` addresses ``texture[int(v * size), int(u * size)]``; glTF's v runs the other way (``1 - v``).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

__all__ = ['ROTATIONS', 'ROUGHNESS', 'bake', 'rasterise', 'roughness_atlas', 'smooth_normals', 'unwrap']

GUTTER = 4  # texels round a sheet that take its edge colour, so a filter never reads the flat colour of the empty atlas
BACKGROUND = 128.0  # the grey of an atlas texel no sheet covers
SLOPE_PIXELS = 1.5  # the pixels of depth change, at the slope of the surface, a depth test forgives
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
PALETTE_FACE = 3.0
AGREE = 18.0  # the Lab difference from the restored head picture at which a turned picture's weight has fallen to a third
# standard deviations of the label's colours a face view's colour may lie from their mean
PALETTE_SIDE = (
    2.2  # the same for a side view, which is generated and adds hair and detail the photograph does not have
)
# perceptual roughness by SegFormer class: skin and hair are smoother than cloth, leather and shoes between them
ROUGHNESS = {
    0: 0.8, 1: 0.8, 2: 0.55, 3: 0.2, 4: 0.85, 5: 0.85, 6: 0.85, 7: 0.85, 8: 0.6, 9: 0.6, 10: 0.6, 11: 0.5,
    12: 0.55, 13: 0.55, 14: 0.55, 15: 0.55, 16: 0.7, 17: 0.9,
}  # fmt: skip
ROUGHNESS_BLUR = 6.0  # texels: the standard deviation of the average that softens the edges between regions of different roughness
SKIN_LABELS = (11, 12, 13, 14, 15)  # face, legs and arms: the classes that carry bare skin
SKIN_HUE = (
    12.0  # the CIE a-b distance from the median of its band at which a texel is no longer taken to be skin
)
LIFT_GROUPS = (
    4,
    5,
    6,
    7,
    12,
    13,
    14,
    15,
)  # the labels whose baked shadows ``delight_surface`` lifts: clothes and the skin of arms and legs
SAME_HUE = 8.0  # the CIE a-b distance from the surrounding colour at which a dark texel's lift has fallen to a third: past it, it is a pattern and not a shadow
FACE_CORE = 0.7  # the share of the head region's radius within which every label is the head
FACE_FEATURES = 0.45  # the share of the head region's radius within which the eyes, lips and brows lie: skin-labelled texels there keep their label whatever their colour
SHADOW_DEPTH = 30.0  # CIE lightness below the neck's skin beyond which a dark texel of a skin label is not a shadow on skin, and is left as it is
NECK_BAND = 1.2  # head radii below the neck cut that the skin of the neck and chest is evened out
HEAD_GROUP = 255  # the group every texel of the head region is filled as, whatever its label
NOT_HEAD = (
    4,
    5,
    6,
    7,
    8,
    16,
)  # clothes, a belt and a bag: the head pictures show shoulders too, and they are not aligned to them
PRIMARY_GATE = 30.0  # the Lab difference from the front and back photographs' colour at a texel beyond which a face view's colour is refused
SQUARE = 0.4  # the facing, past the cutoff, at which the restored picture counts as seeing a surface squarely: a turned picture gives way to it from there
FACE_LABEL = 11  # ``labels.FACE``
CLOTH_LABELS = (4, 5, 6, 7, 8, 16, 17)  # upper-clothes, skirt, pants, dress, belt, bag and scarf
LIMB_SKIN_LABELS = (12, 13, 14, 15)  # the legs and arms
SKIN_TURN = 0.6  # the angle, in radians, in the CIE a-b plane from the figure's skin within which a colour has its hue
SKIN_LIGHTNESS = 32.0  # the CIE lightness a colour may lie below the figure's skin and still be taken for it
TONE_SPACE = 0.02  # the distance, in the mesh's units, that counts as one step when a tone correction looks for its neighbours
TONE_COLOUR = 12.0  # the CIE Lab distance that counts as one step
FACE_GAIN = 6.0  # how much more a face view weighs than a primary one: it is sharper, and the head is what is looked at
SIDE_FADE = 0.3  # a side view paints fully where the front and back weigh nothing, and not at all where they weigh this much


def unwrap(
    positions: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    resolution: int = 2048,
    padding: int = 4,
    density: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions, faces, uv) of the mesh with every vertex split where the labels of its faces differ, and an atlas for it.

    A vertex is one vertex per label that uses it, so no chart can join two labels.  The result has the same faces in the same order; ``uv`` is
    (V, 2) in [0, 1].  ``resolution`` and ``padding`` are xatlas's atlas size and the texels kept clear round a chart.
    ``density`` maps a label to a factor by which its charts get more texels per unit length than the rest (their area grows
    with its square): the face is looked at from close and a picture of it has more detail than the body's share of an atlas holds.
    """
    import xatlas

    key = (faces.astype(np.int64) * 256 + face_labels[:, None]).reshape(-1)
    unique, inverse = np.unique(key, return_inverse=True)
    split_positions = positions[unique // 256]
    packed = (
        split_positions.copy()
    )  # what xatlas measures: a label's charts are laid out as if it were this much larger
    for label, factor in (density or {}).items():
        packed[unique % 256 == label] *= factor
    split_faces = inverse.reshape(-1, 3)
    atlas = xatlas.Atlas()
    atlas.add_mesh(packed.astype(np.float32), split_faces.astype(np.uint32))
    options = xatlas.PackOptions()
    options.resolution = resolution
    options.padding = padding
    atlas.generate(pack_options=options)
    mapping, indices, uv = atlas[0]
    return split_positions[mapping], indices.astype(np.int64), uv.astype(np.float64)


def _spread(image: np.ndarray, covered: np.ndarray, background: np.ndarray | float) -> np.ndarray:
    """``image`` with every texel within ``GUTTER`` texels of a ``covered`` one given the value of the nearest, and the rest of the texels not covered ``background``.

    The gutter keeps a texture filter from reading the empty atlas at a sheet's edge; the empty atlas is flat, so a person painting it can see where the sheets are.
    """
    from scipy import ndimage

    distance, (rows, columns) = ndimage.distance_transform_edt(~covered, return_indices=True)
    out = image[rows, columns]
    out[distance > GUTTER] = background
    return out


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


def smooth_normals(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """A unit normal for each vertex (V, 3): the area-weighted average of the faces round every vertex at its position.

    Vertices split for a chart or a label have the same position and so the same normal, and a view's weight does not jump where a
    chart ends.
    """
    _, inverse = np.unique(np.round(positions, 7), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    triangle = positions[faces]
    area_normal = np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
    total = np.zeros((inverse.max() + 1, 3))
    for corner in range(3):
        np.add.at(total, inverse[faces[:, corner]], area_normal)
    total /= np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)
    return total[inverse]


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab (D65) of sRGB colours, (N, 3) in 0..255."""
    linear = rgb / 255.0
    linear = np.where(linear > 0.04045, ((linear + 0.055) / 1.055) ** 2.4, linear / 12.92)
    xyz = linear @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack(
        [116.0 * f[:, 1] - 16.0, 500.0 * (f[:, 0] - f[:, 1]), 200.0 * (f[:, 1] - f[:, 2])], axis=1
    )


def _rgb(lab: np.ndarray) -> np.ndarray:
    """sRGB colours in 0..255 of CIE Lab (D65) values (N, 3); the inverse of ``_lab``."""
    fy = (lab[:, 0] + 16.0) / 116.0
    fx, fz = fy + lab[:, 1] / 500.0, fy - lab[:, 2] / 200.0
    f = np.stack([fx, fy, fz], axis=1)
    xyz = np.where(f**3 > 0.008856, f**3, (f - 16.0 / 116.0) / 7.787) * np.array([0.95047, 1.0, 1.08883])
    linear = xyz @ np.linalg.inv(
        np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    )
    linear = np.clip(linear, 0.0, 1.0)
    return 255.0 * np.where(linear > 0.0031308, 1.055 * linear ** (1.0 / 2.4) - 0.055, 12.92 * linear)


def _matched(
    colours: np.ndarray, groups: np.ndarray, reference: np.ndarray, overlap: np.ndarray, own: np.ndarray
) -> np.ndarray:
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


def _consistent(
    colours: np.ndarray, groups: np.ndarray, known: np.ndarray, known_groups: np.ndarray, limit: float = 3.0
) -> np.ndarray:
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


def _vote(points: np.ndarray, accepted: np.ndarray, neighbours: int = 25) -> np.ndarray:
    """``accepted`` (a boolean per point) set to the majority among each point's ``neighbours`` nearest points in 3D, itself included.

    A palette test that decides each texel alone leaves a confetti of accepted and refused texels where the colours straddle its limit; the texels round one decide it instead.
    """
    from scipy.spatial import cKDTree

    if len(points) <= neighbours:
        return accepted
    _, found = cKDTree(points).query(points, k=neighbours)
    return accepted[found].mean(axis=1) > 0.5


def _seen_colours(
    points: np.ndarray,
    normals: np.ndarray,
    photo: np.ndarray,
    camera,
    viewer,
    tolerance: float,
    mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """(colour, weight) of each of ``points`` as the front view ``camera`` of the mesh uploaded to ``viewer`` sees it; weight 0 where it does not."""
    depth = viewer.render((0.0, 0.0, 1.0), (camera.cx, camera.cy, 0.0), camera.extent)[0]
    pixel = camera.project(points)
    columns, rows = np.rint(pixel[:, 0] - 0.5).astype(int), np.rint(pixel[:, 1] - 0.5).astype(int)
    inside = (columns >= 0) & (columns < camera.size) & (rows >= 0) & (rows < camera.size)
    columns, rows = columns.clip(0, camera.size - 1), rows.clip(0, camera.size - 1)
    nearest = depth[rows, columns]
    # the depth of the surface changes across one pixel by its pixel size over the facing, so a surface nearly edge on needs a tolerance that grows with it
    slope = np.sqrt(np.clip(1.0 - normals[:, 2] ** 2, 0.0, 1.0)) / np.maximum(normals[:, 2], FACING)
    visible = (
        inside
        & np.isfinite(nearest)
        & (points[:, 2] >= nearest - tolerance - SLOPE_PIXELS * slope / camera.scale)
    )
    if mask is not None:
        visible &= mask[rows, columns]
    weight = np.where(visible, np.clip(normals[:, 2] - FACING, 0.0, None) ** 2, 0.0)
    # cubic: a head picture is sampled finer than a pixel where a chart is magnified, and bilinear softens it
    from scipy.ndimage import map_coordinates

    where = [(pixel[:, 1] - 0.5).clip(0, camera.size - 1), (pixel[:, 0] - 0.5).clip(0, camera.size - 1)]
    colour = np.stack(
        [map_coordinates(photo[..., c].astype(np.float64), where, order=3) for c in range(3)], axis=1
    )
    return colour, weight


def _like_skin(
    groups: np.ndarray, colours: np.ndarray, head: np.ndarray, minimum: int = 200, reach: float = 32.0
) -> np.ndarray:
    """A boolean per texel: its colour lies within ``reach`` CIE Lab of the median colour of the texels of the ``head`` labelled face.

    The segmenter labels part of a cheek hair and part of a lock skin, so what is skin is decided by colour against the face's own.  A head with fewer than ``minimum`` face-labelled texels has no skin colour and none of it is like skin.
    """
    labelled = head & (groups == FACE_LABEL)
    if labelled.sum() < minimum:
        return np.zeros(len(groups), bool)
    lab = _lab(colours)
    return np.linalg.norm(lab - np.median(lab[labelled], axis=0), axis=1) < reach


def _figure_skin(
    groups: np.ndarray, colours: np.ndarray, painted: np.ndarray, minimum: int = 200
) -> np.ndarray | None:
    """The median colour (3,) of the ``painted`` texels labelled arm or leg, or where sleeves and trousers leave fewer than ``minimum`` of them, of those labelled face; None with neither."""
    for labels in (LIMB_SKIN_LABELS, (FACE_LABEL,)):
        chosen = painted & np.isin(groups, labels)
        if chosen.sum() >= minimum:
            return np.median(colours[chosen], axis=0)
    return None


def _picture_flag(points: np.ndarray, camera, picture: np.ndarray) -> np.ndarray:
    """A boolean per point: the (``size``, ``size``) boolean ``picture`` at the pixel the front ``camera`` puts it, False for a point outside the picture."""
    pixel = camera.project(points)
    columns, rows = np.rint(pixel[:, 0] - 0.5).astype(int), np.rint(pixel[:, 1] - 0.5).astype(int)
    inside = (columns >= 0) & (columns < camera.size) & (rows >= 0) & (rows < camera.size)
    out = np.zeros(len(points), bool)
    out[inside] = picture[rows[inside], columns[inside]]
    return out


def _cloth_not_skin(groups: np.ndarray, colours: np.ndarray, skin: np.ndarray | None) -> np.ndarray:
    """A boolean per texel, False for a garment-labelled texel whose ``colours`` are skin: of the hue of the figure's ``skin`` colour (3,), as light as it or lighter, and not grey.

    The generated side photograph holds the arm at the figure's side, and paints it onto the torso; its skin is paler than the front photograph's, so the test is of hue and lightness and not
    of distance.  Leather and cloth of a skin's hue are darker than it and stay.  ``skin`` None keeps every texel.
    """
    if skin is None:
        return np.ones(len(groups), bool)
    lab = _lab(colours)
    reference = _lab(np.asarray(skin, float)[None, :])[0]
    turn = np.abs(np.arctan2(lab[:, 2], lab[:, 1]) - np.arctan2(reference[2], reference[1]))
    like = (
        (np.minimum(turn, 2.0 * np.pi - turn) < SKIN_TURN)
        & (lab[:, 0] > reference[0] - SKIN_LIGHTNESS)
        & (np.hypot(lab[:, 1], lab[:, 2]) > 0.5 * np.hypot(reference[1], reference[2]))
    )
    return ~(np.isin(groups, CLOTH_LABELS) & like)


def _tone_match(
    points: np.ndarray,
    colour: np.ndarray,
    sees: np.ndarray,
    reference: np.ndarray,
    overlap: np.ndarray,
    neighbours: int = 48,
    reach: float = 2.5,
) -> np.ndarray:
    """``colour`` (N, 3) with its tone brought to ``reference``'s where both see the surface, and the correction carried smoothly over the rest of what ``sees`` it.

    A generated turned picture is lit differently from the restored one (a glossy cheek against a matte one), and a single exposure offset leaves a pale slab with a hard edge
    where the two meet.  The correction at a texel is the mean difference of the ``neighbours`` nearest ``overlap`` texels, nearest in 3D (a unit is ``TONE_SPACE`` of the mesh) and in
    colour (a unit is ``TONE_COLOUR`` of CIE Lab), so skin is corrected by skin and hair by hair; those more than ``reach`` away borrow nothing.  The correction is smooth, so the picture's own fine detail stays.
    """
    from scipy.spatial import cKDTree

    both = np.nonzero(overlap & sees)[0]
    if len(both) < neighbours:
        return colour
    lab = _lab(colour)
    feature = np.column_stack([points / TONE_SPACE, lab / TONE_COLOUR])
    difference = reference[both] - colour[both]
    where = np.nonzero(sees)[0]
    distance, near = cKDTree(feature[both]).query(
        feature[where], k=neighbours, distance_upper_bound=reach, workers=-1
    )
    found = np.isfinite(distance)
    padded = np.vstack([difference, np.zeros((1, 3))])
    chosen = padded[np.where(found, near, len(both))]
    count = found.sum(axis=1)
    out = colour.copy()
    out[where] = colour[where] + chosen.sum(axis=1) / np.maximum(count, 1)[:, None]
    return out


def _reclaim_skin(
    points: np.ndarray,
    groups: np.ndarray,
    colours: np.ndarray,
    painted: np.ndarray,
    exempt: np.ndarray,
    limit: float = 10.0,
    neighbours: int = 16,
) -> np.ndarray:
    """``groups`` with the skin-labelled texels that are not skin given the label of the surface round them.

    The segmenter calls fur, a collar or a flank skin.  A painted texel of a skin label (``SKIN_LABELS``) whose CIE a-b colour lies ``limit`` or more from the median of the
    painted skin takes the label most common among its ``neighbours`` nearest painted texels that carry no skin label.  An unpainted skin texel takes the commonest label of
    its nearest painted texels, those just reclaimed included, when that is not a skin label, so the underside of a collar does not fill with the skin of the neck.  ``exempt`` texels (the
    face, whose eyes and lips are not the colour of its skin) keep their label.
    """
    skin = np.isin(groups, SKIN_LABELS) & ~exempt
    known = skin & painted
    if known.sum() < 50:
        return groups
    lab = _lab(colours[known])
    median = np.median(lab[:, 1:], axis=0)
    odd = np.zeros(len(groups), bool)
    odd[np.nonzero(known)[0][np.linalg.norm(lab[:, 1:] - median, axis=1) >= limit]] = True
    out = groups.copy()
    out[odd] = _commonest_nearby(
        points, groups, odd, painted & ~np.isin(groups, SKIN_LABELS), neighbours, out
    )[odd]
    hidden = skin & ~painted
    if hidden.any():
        winner = _commonest_nearby(points, out, hidden, painted, neighbours, out)
        take = hidden & ~np.isin(winner, SKIN_LABELS)
        out[take] = winner[take]
    return out


def _commonest_nearby(
    points: np.ndarray,
    groups: np.ndarray,
    asking: np.ndarray,
    among: np.ndarray,
    neighbours: int,
    default: np.ndarray,
) -> np.ndarray:
    """For each texel ``asking``, the commonest of ``groups`` over its ``neighbours`` nearest texels in ``among``; every other texel, and any with none to ask, takes ``default``."""
    from scipy.spatial import cKDTree

    out = default.copy()
    index, asked = np.nonzero(among)[0], np.nonzero(asking)[0]
    if not len(index) or not len(asked):
        return out
    count = min(neighbours, len(index))
    _, near = cKDTree(points[index]).query(points[asked], k=count)
    votes = np.zeros((len(asked), int(groups.max()) + 1))
    np.add.at(
        votes,
        (np.repeat(np.arange(len(asked)), count), groups[index][near.reshape(len(asked), count)].ravel()),
        1.0,
    )
    out[asked] = votes.argmax(axis=1)
    return out


def _even_skin(
    points: np.ndarray,
    groups: np.ndarray,
    colours: np.ndarray,
    low: float,
    high: float,
    strength: float = 0.8,
) -> np.ndarray:
    """``colours`` with the shadows on the skin between heights ``low`` and ``high`` lifted toward the lightness of that skin: the neck and the chest.

    A texel of a skin label whose CIE a-b colour is within ``SKIN_HUE`` of the band's median and whose lightness is below the median by less than ``SHADOW_DEPTH`` (a shadow; a beard is darker) is raised by ``strength`` of the
    shortfall.  Hue and chroma are kept.
    """
    band = np.isin(groups, SKIN_LABELS) & (points[:, 1] >= low) & (points[:, 1] <= high)
    if band.sum() < 50:
        return colours
    lab = _lab(colours[band])
    median = np.median(lab, axis=0)
    skin = np.linalg.norm(lab[:, 1:] - median[1:], axis=1) < SKIN_HUE
    shortfall = median[0] - lab[:, 0]
    lift = np.where(skin & (shortfall > 0.0) & (shortfall < SHADOW_DEPTH), strength * shortfall, 0.0)
    out = colours.copy()
    scale = (lab[:, 0] + lift + 16.0) / np.maximum(
        lab[:, 0] + 16.0, 1e-6
    )  # lightness scales the colour: a gain, hue and chroma kept
    out[band] = np.clip(colours[band] * scale[:, None], 0, 255)
    return out


def _fill_head(
    points: np.ndarray, groups: np.ndarray, colours: np.ndarray, painted: np.ndarray, head_group: np.ndarray
) -> np.ndarray:
    """``colours`` with the unpainted texels filled (``_fill_by_label``), those of the head in two groups, the face and the rest: a face texel takes the skin round it and not the hair beside it, and the other way about."""
    return _fill_by_label(
        points, np.where(head_group, HEAD_GROUP + (groups == FACE_LABEL), groups), colours, painted
    )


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
    aligned: bool = False,
    neck: tuple[float, float] | None = None,
    mirrors: dict[str, float] | None = None,
    delight: bool = False,
    skin_pixels: dict[str, np.ndarray] | None = None,
    painter: Callable[..., tuple[np.ndarray, np.ndarray]] | None = None,
) -> np.ndarray:
    """The atlas picture, (size, size, 3) uint8, of the mesh painted from the ``photos`` of its ``cameras`` ('front', 'back' and 'side').

    The front and back paint first: a texel takes the average of what each sees there, weighted by how squarely the surface faces it.  A
    view paints only from pixels ``MARGIN`` inside its mask in ``masks`` (boolean pictures), only surfaces within about 78 degrees of face-on, and only
    what its depth test sees.  The side view (a generated picture that adds detail the photograph lacks) then paints the texels they left
    bare, where its colour lies within three standard deviations of the colours the front and back gave that label (``face_labels``, one per face).
    A texel still bare takes the colour of the nearest painted texel of its label in 3D, and the margin round the charts that of the nearest in the atlas.
    Views named ``face_...`` (a sharper picture of the head, and turned ones) take their rotation from ``rotations`` and paint every label but
    clothes (``NOT_HEAD``) within ``head``, a centre and a radius: full weight inside the radius and none beyond one and four tenths of it, at ``FACE_GAIN`` times the weight a primary view
    has, so they take the head over from the front and back photographs where they see it.  They are matched to the primary views in exposure first, and a face colour is refused where it is far from the palette of its label or from the front and back photographs'
    colour, unless ``aligned``: a head picture the head's mesh was modelled from has its eyes, lips and brows where the mesh has them, and those differ from the skin around them.
    ``skin_pixels`` maps a side view's name to a boolean picture of what the segmenter calls skin in it; a garment texel takes nothing from there.  ``delight`` lifts the baked shadows of clothes and limbs (``delight_surface``).  ``mirrors`` names views whose picture is of the head's other side: it maps the view to the x of the head's midline, and the view is seen through its camera by the head reflected in that plane.
    With ``aligned`` a turned picture's weight also falls where its colour is far from the restored picture's.  ``neck``, a height and a fade length below it, makes the head region
    everything above the height except what is labelled as clothes beyond ``FACE_CORE`` of the head's radius from its centre (a grafted head ends at its neck; a collar is not the head) and fades it out over the fade.  The texels of the head region that no view sees are
    filled from the painted ones of the whole region, not those of their own label.
    ``painter``, if given, is called with the points, unit normals and baked colours of the texels and answers colours and weights from 0 to 1, and a texel takes
    ``weight`` of the colour and the rest of the baked one: ``parametric_head.HeadPainter``'s colours of a head fitted to the figure's face.
    ``stats``, if given, receives the number of texels each stage painted (``primary``, ``side``, ``filled``); ``sources``, a (size, size) uint8
    array, receives 0 outside the charts and 1, 2 or 3 for a texel the front or back, the side view or the fill gave its colour.
    """
    from scipy import ndimage

    found, bary = rasterise(uv, faces, size)
    covered = found >= 0
    face = found[covered]
    points = np.einsum('nk,nkc->nc', bary[covered], positions[faces[face]])
    vertex_normals = smooth_normals(positions, faces)
    normals = np.einsum('nk,nkc->nc', bary[covered], vertex_normals[faces[face]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    groups = (
        np.zeros(len(points), dtype=np.int64) if face_labels is None else face_labels[face].astype(np.int64)
    )
    tolerance = 0.01 * float(np.ptp(positions[:, 1]))
    total = np.zeros((len(points), 3))
    mass = np.zeros(len(points))

    views = {**ROTATIONS, **(rotations or {})}

    def seen_from(name: str) -> tuple[np.ndarray, np.ndarray]:
        rotation = views[name]
        inner = None if masks is None else ndimage.binary_erosion(masks[name], iterations=MARGIN)
        if mirrors is not None and name in mirrors:
            # the picture of the other side of a symmetric head: seen through its camera, the mesh and the points are first reflected in the head's midline
            def reflect(array: np.ndarray) -> np.ndarray:
                out = array.copy()
                out[:, 0] = 2.0 * mirrors[name] - out[:, 0]
                return out

            viewer.upload(
                (reflect(positions) @ rotation.T).astype(np.float32), faces[:, ::-1].astype(np.uint32)
            )
            flipped = normals * [-1.0, 1.0, 1.0]
            return _seen_colours(
                reflect(points) @ rotation.T,
                flipped @ rotation.T,
                photos[name],
                cameras[name],
                viewer,
                tolerance,
                inner,
            )
        viewer.upload((positions @ rotation.T).astype(np.float32), faces.astype(np.uint32))
        return _seen_colours(
            points @ rotation.T, normals @ rotation.T, photos[name], cameras[name], viewer, tolerance, inner
        )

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
    exempt = (
        np.zeros(len(points), bool)
        if head is None
        else np.linalg.norm(points - head[0], axis=1) < FACE_FEATURES * head[1]
    )
    groups = _reclaim_skin(points, groups, primary_colour, painted, exempt)
    face_mass = np.zeros_like(mass)
    head_group = np.zeros(len(points), bool)
    if head is not None:
        distance = np.linalg.norm(points - head[0], axis=1)
        region = np.clip(1.0 - (distance - head[1]) / (0.4 * head[1]), 0.0, 1.0) * ~np.isin(groups, NOT_HEAD)
        if (
            neck is not None
        ):  # a grafted head: everything above the neck is the head's, whatever the label, and nothing below it
            ramp = np.clip((points[:, 1] - (neck[0] - neck[1])) / neck[1], 0.0, 1.0)
            region = ramp * (
                ~np.isin(groups, NOT_HEAD) | (distance < FACE_CORE * head[1])
            )  # a collar or a hood is clothes, but a face labelled so is still the face
        face_total = np.zeros_like(total)
        restore_colour = restore_weight = front = None
        anchor, anchored = (
            primary_colour,
            painted,
        )  # what a head picture's exposure is matched to: the restored picture first, once it has painted
        for name in sorted((n for n in photos if n.startswith('face_')), key=lambda n: n != 'face_restore'):
            colour, weight = seen_from(name)
            sees = weight > 0
            # one exposure offset for the whole head: SegFormer calls parts of a face an arm or a leg, and an offset per label would step at their borders
            colour = _matched(colour, np.zeros_like(groups), anchor, anchored & sees, sees)
            if name != 'face_restore' and restore_colour is not None:
                # a turned picture is glossier or flatter than the restored one: its tone follows the restored picture's wherever both see the surface
                head_only = (
                    (region > 0) & _like_skin(groups, colour, (region > 0.5) & sees)
                )  # skin only: the pictures disagree about hair colour, and the body photograph's is the truth
                colour = _tone_match(
                    points, colour, sees & head_only, restore_colour, (restore_weight > MIN_MASS) & head_only
                )
            squareness = np.clip(
                weight / SQUARE**2, 0.0, 1.0
            )  # 1 where the view faces the surface within about 53 degrees
            if name == 'face_restore':
                front = squareness
            elif front is not None:
                # a turned picture is generated and a pixel or two off the restored one: where the restored picture sees squarely it is the face, and a blend of the two is softer
                weight = weight * (1.0 - front)
            weight = (
                weight**2 * region * FACE_GAIN
            )  # squared again: the view facing the surface squarely gives way to a turned one only at the edges
            if (
                painted.any() and not aligned
            ):  # a strand of hair across a cheek, or skin on hair, is a misalignment and not a colour of that part
                weight[weight > 0] *= _consistent(
                    colour[weight > 0],
                    groups[weight > 0],
                    primary_colour[painted],
                    groups[painted],
                    PALETTE_FACE,
                )
                both = painted & (weight > 0)
                far = np.linalg.norm(_lab(colour[both]) - _lab(primary_colour[both]), axis=1) > PRIMARY_GATE
                weight[np.nonzero(both)[0][far]] = 0.0
            if name != 'face_restore' and aligned and restore_colour is not None:
                # a turned picture is generated, and where it disagrees with the restored one (a strand of hair across a cheek) the restored one is the head
                shared = (restore_weight > MIN_MASS) & (weight > 0)
                gap = np.linalg.norm(_lab(colour[shared]) - _lab(restore_colour[shared]), axis=1)
                weight[shared] *= np.exp(-((gap / AGREE) ** 2))
            face_total += colour * weight[:, None]
            face_mass += weight
            if name == 'face_restore':
                gave = weight > MIN_MASS
                anchor, anchored = np.where(gave[:, None], colour, anchor), anchored | gave
                restore_colour, restore_weight = colour, weight
            origin[weight > MIN_MASS] = 4
        # where a head picture sees, the front and back photographs give way in proportion to the head region: their head is a few dozen pixels
        # across, and averaged with a sharper picture that is a few pixels off, it smears the eyes
        keep = 1.0 - region * (face_mass > MIN_MASS)
        total = total * keep[:, None] + face_total
        mass = mass * keep + face_mass
        head_group = region > 0.5
        painted = mass > MIN_MASS
    by_primary = primary_mass > MIN_MASS
    if by_primary.any():
        known = primary_colour[by_primary]
        limb_skin = _figure_skin(groups, primary_colour, by_primary)
        fade = np.clip(
            1.0 - (primary_mass + face_mass) / SIDE_FADE, 0.0, 1.0
        )  # a side view gives way to the front and back, and to a head picture, where they see squarely
        for name in SIDES:
            if name not in photos:
                continue
            colour, weight = seen_from(name)
            sees = weight > 0
            allowed = _cloth_not_skin(
                groups, colour, limb_skin
            )  # on the picture's own colours: the exposure match below would darken a skin out of recognition
            if skin_pixels is not None and name in skin_pixels:
                shown = _picture_flag(points @ views[name].T, cameras[name], skin_pixels[name])
                allowed &= ~(
                    np.isin(groups, CLOTH_LABELS) & shown
                )  # the segmenter calls this pixel skin: the arm at the figure's side, say
            allowed[sees] = _vote(points[sees], allowed[sees])
            if aligned:
                allowed &= ~(
                    head_group & (groups == FACE_LABEL)
                )  # a face has its head pictures; a side photograph's tone differs from theirs, and where they meet the border shows as a patch
            colour = _matched(colour, groups, primary_colour, by_primary & sees, sees)
            weight = weight * fade * allowed
            candidate = weight > MIN_MASS
            if not candidate.any():
                continue
            use = candidate.copy()
            use[candidate] = _vote(
                points[candidate],
                _consistent(colour[candidate], groups[candidate], known, groups[by_primary], PALETTE_SIDE),
            )
            total[use] += colour[use] * weight[use][:, None]
            mass[use] += weight[use]
            fresh = use & ~by_primary & ~(origin == 2)
            counted['side'] += int(fresh.sum())
            origin[use & ~by_primary] = 2
            painted = mass > MIN_MASS
    colours = np.where(painted[:, None], total / np.maximum(mass, 1e-12)[:, None], 0.0)
    if painted.any() and not painted.all():
        colours = _fill_head(points, groups, colours, painted, head_group)
    counted['filled'] = int((~painted).sum())
    if delight:
        colours = delight_surface(points, groups, colours)
    if painter is not None:
        painted_colour, painted_weight = painter(points, normals, colours)
        colours = colours * (1.0 - painted_weight[:, None]) + painted_colour * painted_weight[:, None]
        counted['painted'] = int((painted_weight > 0.5).sum())
    if neck is not None and head is not None:
        reach = (
            head[1] / 1.7
        )  # the head's own radius: the neck and chest lie within a few of them below the cut
        colours = _even_skin(points, groups, colours, neck[0] - NECK_BAND * reach, neck[0] + 0.2 * reach)
    if stats is not None:
        stats.update(counted)
    if sources is not None:
        sources[:] = 0
        sources[covered] = origin
    texture = np.zeros((size, size, 3))
    texture[covered] = colours
    texture, painted_by_face = paint_small_faces(
        texture, covered, uv, faces, positions, points, colours, found
    )
    texture = _spread(texture, painted_by_face, np.full(3, BACKGROUND))
    return np.clip(texture, 0, 255).astype(np.uint8)


def paint_small_faces(
    texture: np.ndarray,
    covered: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
    positions: np.ndarray,
    points: np.ndarray,
    colours: np.ndarray,
    found: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """``texture`` with a colour for each face whose triangle in the atlas is too small to hold a texel's centre, and the mask of texels now painted.

    Such a face has no texel of its own, and reads the margin round its chart: the colour of whatever chart lies beside it in the atlas, a patch of shirt on a scalp.  Each takes the colour
    of the nearest painted point in 3D (``points`` and ``colours``, the texels the bake painted) and paints the texels round its triangle's centre that no chart has, so the face reads its neighbours' colour.
    """
    from scipy.spatial import cKDTree

    size = texture.shape[0]
    has_texel = np.zeros(len(faces), bool)
    has_texel[np.unique(found[covered])] = True
    missing = np.nonzero(~has_texel)[0]
    painted = covered.copy()
    if not len(missing) or not len(points):
        return texture, painted
    nearest = cKDTree(points).query(positions[faces[missing]].mean(axis=1))[1]
    centre = uv[faces[missing]].mean(axis=1) * size
    column, row = np.floor(centre[:, 0]).astype(int), np.floor(centre[:, 1]).astype(int)
    for face_colour, x, y in zip(colours[nearest], column, row):
        for dy in (-1, 0, 1, 2):
            for dx in (-1, 0, 1, 2):
                if 0 <= y + dy < size and 0 <= x + dx < size and not painted[y + dy, x + dx]:
                    texture[y + dy, x + dx] = face_colour
                    painted[y + dy, x + dx] = True
    return texture, painted


def delight_surface(
    points: np.ndarray,
    groups: np.ndarray,
    colours: np.ndarray,
    lift_groups: tuple[int, ...] = LIFT_GROUPS,
    reach: float = 0.08,
    percentile: float = 75.0,
    strength: float = 0.5,
    tolerance: float = 2.0,
    limit: float = 10.0,
    samples: int = 60000,
) -> np.ndarray:
    """``colours`` (N, 3, 0..255) with the shadows of the ``lift_groups`` lifted toward the tone of the surface round them.

    A texel's tone is the ``percentile`` of the CIE lightness of the texels of its group within ``reach`` of it in 3D, so a dark mark narrower than
    about half of ``reach`` (a crease, a pleat, the shadow under a collar) is below its tone and one wider than that is not.  A texel below the
    tone by more than ``tolerance`` is lifted by ``strength`` of the shortfall, at most ``limit``.  Hue and chroma are kept; a texel whose a-b colour differs from its surroundings' (a stripe, a seam) is lifted less, by ``SAME_HUE``.  The texels of
    other groups are returned as they were.
    """
    from scipy.spatial import cKDTree

    out = colours.copy()
    lab = _lab(colours)
    rng = np.random.default_rng(2)
    for group in lift_groups:
        pick = np.nonzero(groups == group)[0]
        if len(pick) < 50:
            continue
        sample = pick if len(pick) <= samples else rng.choice(pick, samples, replace=False)
        tree = cKDTree(points[sample])
        count = min(60, len(sample))
        distance, index = tree.query(points[sample], k=count, distance_upper_bound=reach)
        valid = np.where(np.isfinite(distance), index, len(sample))
        padded = np.vstack([lab[sample], np.full((1, 3), np.nan)])[
            valid
        ]  # (samples, count, 3), nan where a neighbour is out of reach
        tone = np.nanpercentile(padded[..., 0], percentile, axis=1)
        chroma = np.nanmedian(padded[..., 1:], axis=1)
        _, nearest = tree.query(points[pick])
        darkness = np.clip(
            lab[pick, 0] / np.maximum(tone[nearest], 1.0), 0.2, 1.0
        )  # a shadow keeps the surface's hue and loses chroma with its lightness
        gap = np.linalg.norm(
            lab[pick, 1:] - chroma[nearest] * darkness[:, None], axis=1
        )  # a stripe or a seam does not
        lift = np.clip(strength * (tone[nearest] - lab[pick, 0] - tolerance), 0.0, limit) * np.exp(
            -((gap / SAME_HUE) ** 2)
        )
        lifted = lab[pick].copy()
        lifted[:, 0] += lift
        out[pick] = np.clip(_rgb(lifted), 0, 255)
    return out


def _interpolated_frame(
    positions: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    smooth: np.ndarray,
    face: np.ndarray,
    bary: np.ndarray,
    normal: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The unit tangent and bitangent (N, 3) a renderer reads a tangent-space normal map in at the points ``bary`` inside ``face``, with unit ``normal`` there.

    A renderer holds a tangent for each vertex (the triangles' uv-derived tangents summed at the vertex, taken square to the vertex's smooth normal in ``smooth``) and
    interpolates it across the triangle: on a curved surface of large triangles that is not the frame of the triangle itself.  The bitangent is the normal crossed with
    the tangent, signed to point along increasing v.
    """
    triangle, flat = positions[faces], uv[faces]
    edge1, edge2 = triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]
    step1, step2 = flat[:, 1] - flat[:, 0], flat[:, 2] - flat[:, 0]
    determinant = step1[:, 0] * step2[:, 1] - step2[:, 0] * step1[:, 1]
    scale = 1.0 / np.where(np.abs(determinant) > 1e-12, determinant, 1.0)
    scale[np.abs(determinant) <= 1e-12] = 0.0
    along_u = (edge1 * step2[:, 1:2] - edge2 * step1[:, 1:2]) * scale[:, None]
    along_v = (edge2 * step1[:, 0:1] - edge1 * step2[:, 0:1]) * scale[:, None]
    summed_u, summed_v = np.zeros_like(positions), np.zeros_like(positions)
    for corner in range(3):
        np.add.at(summed_u, faces[:, corner], along_u)
        np.add.at(summed_v, faces[:, corner], along_v)
    summed_u -= smooth * np.einsum('ij,ij->i', summed_u, smooth)[:, None]
    summed_u /= np.maximum(np.linalg.norm(summed_u, axis=1, keepdims=True), 1e-12)
    handed = np.where(np.einsum('ij,ij->i', np.cross(smooth, summed_u), summed_v) < 0.0, -1.0, 1.0)
    corners = faces[face]
    tangent = np.einsum('nk,nkc->nc', bary, summed_u[corners])
    tangent -= normal * np.einsum('ij,ij->i', tangent, normal)[:, None]
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    sign = handed[corners[np.arange(len(corners)), np.argmax(bary, axis=1)]]
    return tangent, np.cross(normal, tangent) * sign[:, None]


def normal_atlas(
    positions: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    detail_points: np.ndarray,
    detail_normals: np.ndarray,
    size: int,
    tilt: float = 55.0,
    smoothing: int = 12,
    face_strength: np.ndarray | None = None,
) -> np.ndarray:
    """A glTF tangent-space normal map, (size, size, 3) uint8, of the surface sampled by ``detail_points`` (M, 3) with unit ``detail_normals`` (M, 3).

    Each texel of the mesh's atlas takes the average normal of the ``smoothing`` detail points nearest its surface point (the faces of a generated mesh a million triangles strong are rough at the scale of a texel).  ``face_strength`` (one value per face, default 1) scales how far each face's normals lean from the mesh's own: a generated face has creases a photograph does not, so the face takes a fraction and writes it in the texel's tangent frame: x along
    increasing ``uv`` u, y along increasing v (the atlas is not yet flipped for glTF, whose image rows run down), z along the mesh's smooth normal.  A detail normal that
    points into the mesh (the nearest point is on another layer of a thin part) is replaced by the smooth normal, and one leaning more than ``tilt`` degrees from it is brought to that angle.  The margin round the charts takes the nearest chart texel.
    """
    from scipy.spatial import cKDTree

    found, bary = rasterise(uv, faces, size)
    covered = found >= 0
    face = found[covered]
    corners = faces[face]
    points = np.einsum('nk,nkc->nc', bary[covered], positions[corners])
    smooth = smooth_normals(positions, faces)
    normal = np.einsum('nk,nkc->nc', bary[covered], smooth[corners])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    tangent, bitangent = _interpolated_frame(positions, faces, uv, smooth, face, bary[covered], normal)
    _, nearest = cKDTree(detail_points).query(points, k=max(smoothing, 1), workers=-1)
    wanted = detail_normals[nearest] if smoothing <= 1 else detail_normals[nearest].mean(axis=1)
    wanted /= np.maximum(np.linalg.norm(wanted, axis=1, keepdims=True), 1e-12)
    wanted = np.where((np.einsum('ij,ij->i', wanted, normal) > 0.05)[:, None], wanted, normal)
    local = np.stack(
        [
            np.einsum('ij,ij->i', wanted, tangent),
            np.einsum('ij,ij->i', wanted, bitangent),
            np.einsum('ij,ij->i', wanted, normal),
        ],
        axis=1,
    )
    local /= np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-12)
    if face_strength is not None:
        # the lean away from the mesh's normal is scaled, so a face of strength 0.5 leans half as far and one of 0 is smooth
        local[:, :2] *= np.asarray(face_strength, float)[face][:, None]
        local[:, 2] = np.sqrt(np.maximum(1.0 - (local[:, :2] ** 2).sum(axis=1), 0.0))
    floor = np.cos(np.radians(tilt))
    leaning = local[:, 2] < floor
    across = np.maximum(np.linalg.norm(local[leaning, :2], axis=1, keepdims=True), 1e-12)
    local[leaning, :2] *= np.sqrt(1.0 - floor**2) / across
    local[leaning, 2] = floor
    texture = np.empty((size, size, 3))
    texture[:] = (0.0, 0.0, 1.0)
    texture[covered] = local
    texture = _spread(texture, covered, np.array([0.0, 0.0, 1.0]))
    return np.clip((texture * 0.5 + 0.5) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def roughness_atlas(faces: np.ndarray, uv: np.ndarray, face_labels: np.ndarray, size: int) -> np.ndarray:
    """A glTF metallic-roughness picture, (size, size, 3) uint8: roughness in green and no metal in blue, by each texel's face's label.

    The margin round the charts takes the label of the nearest chart texel, as the colour atlas does.
    """

    found, _ = rasterise(uv, faces, size)
    covered = found >= 0
    label = np.zeros((size, size), dtype=np.int64)
    label[covered] = face_labels[found[covered]]
    label = _spread(label, covered, 0)
    table = np.zeros(256)
    for key, value in ROUGHNESS.items():
        table[key] = value
    from scipy import ndimage

    # the segmenter's regions have ragged edges, and a roughness that steps along one shows as a patch of sheen: the value is averaged over the chart's neighbourhood
    weight = ndimage.gaussian_filter(covered.astype(float), ROUGHNESS_BLUR)
    smooth = ndimage.gaussian_filter(np.where(covered, table[label], 0.0), ROUGHNESS_BLUR) / np.maximum(
        weight, 1e-6
    )
    out = np.zeros((size, size, 3), dtype=np.uint8)
    out[..., 1] = np.clip(np.where(weight > 1e-3, smooth, table[label]) * 255.0, 0, 255).astype(np.uint8)
    return out
