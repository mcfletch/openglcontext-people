"""Carrying a photograph's class labels onto a mesh that was made from that photograph.

The generated mesh stands in the picture's pose, so an orthographic camera looking down -z, with a scale and a shift, puts it on the
person.  ``fit_front_camera`` finds that camera by the overlap of the mesh's silhouette with the person's mask, and
``transfer_labels`` gives each face the label most of its visible pixels carry, then spreads labels over the
faces the camera cannot see by what their neighbours were given.  The renderer is ``clothes_reduce/glview.Viewer``, whose
face-id image makes the hidden-surface test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    'CLASS_NAMES',
    'FACE',
    'FrontCamera',
    'SKIN_LABELS',
    'face_core',
    'fit_front_camera',
    'head_region',
    'head_vertices',
    'region_table',
    'relabel_trunk',
    'transfer_labels',
    'unify_skin',
]

CLASS_NAMES = [
    'background', 'hat', 'hair', 'sunglasses', 'upper-clothes', 'skirt', 'pants', 'dress', 'belt',
    'left-shoe', 'right-shoe', 'face', 'left-leg', 'right-leg', 'left-arm', 'right-arm', 'bag', 'scarf',
]  # fmt: skip
WIDEST_HEAD = 0.3  # a head region wider than this share of the figure's height is not a head
HEAD_DEPTH = (
    0.12  # the share of the figure's height below the highest face-labelled vertex that the head spans
)
LIMB_SKIN = (12, 13, 14, 15)  # the legs and arms
GARMENTS = (4, 5, 6, 7, 8, 16, 17)
FACE = 11  # ``segformer_labels.CLASSES`` number of the face
SKIN_LABELS = (11, 12, 13, 14, 15)  # face, legs and arms: the classes that carry bare skin


@dataclass(frozen=True)
class FrontCamera:
    """Pixels per unit, the mesh's (x, y) that lies at the middle of the picture, the picture's side in pixels and the fit's overlap."""

    scale: float
    cx: float
    cy: float
    size: int
    overlap: float = 0.0

    @property
    def extent(self) -> float:
        """The half-width of the picture in mesh units, as ``glview.Viewer.render`` takes it."""
        return self.size / (2.0 * self.scale)

    def project(self, points: np.ndarray) -> np.ndarray:
        """(column, row) of each of ``points`` (N, 3)."""
        columns = self.size / 2.0 + self.scale * (points[:, 0] - self.cx)
        rows = self.size / 2.0 - self.scale * (points[:, 1] - self.cy)
        return np.stack([columns, rows], axis=1)


def _identity(viewer, camera: FrontCamera) -> np.ndarray:
    """The face id at each pixel (-1 where there is none) seen through ``camera``."""
    return viewer.render((0.0, 0.0, 1.0), (camera.cx, camera.cy, 0.0), camera.extent)[2]


def _overlap(viewer, camera: FrontCamera, mask: np.ndarray) -> float:
    covered = _identity(viewer, camera) >= 0
    union = np.logical_or(covered, mask).sum()
    return float(np.logical_and(covered, mask).sum() / union) if union else 0.0


def fit_front_camera(positions: np.ndarray, faces: np.ndarray, mask: np.ndarray, viewer) -> FrontCamera:
    """The camera that lays the mesh over the boolean ``mask`` (a square picture), by the overlap of the two silhouettes.

    The first guess matches the bounding boxes; scale and shift are then moved in steps that halve until no step
    improves the overlap, down to half a thousandth of the picture.  ``viewer`` is a ``glview.Viewer`` of the picture's size.
    """
    size = mask.shape[0]
    viewer.upload(positions.astype(np.float32), faces.astype(np.uint32))
    rows, columns = np.nonzero(mask)
    top, bottom, left, right = rows.min(), rows.max() + 1, columns.min(), columns.max() + 1
    low, high = positions.min(axis=0), positions.max(axis=0)
    scale = 0.5 * ((bottom - top) / (high[1] - low[1]) + (right - left) / (high[0] - low[0]))
    # the column and row of the mask's middle sit over the mesh's bounding-box middle
    middle = 0.5 * (low + high)
    cx = middle[0] - ((left + right) / 2.0 - size / 2.0) / scale
    cy = middle[1] + ((top + bottom) / 2.0 - size / 2.0) / scale
    best = _overlap(viewer, FrontCamera(scale, cx, cy, size), mask)
    step = 0.04  # a share of the picture's side
    while step > 0.0005:
        improved = False
        for ds, dx, dy in (
            (1 + step, 0, 0),
            (1 / (1 + step), 0, 0),
            (1, 1, 0),
            (1, -1, 0),
            (1, 0, 1),
            (1, 0, -1),
        ):
            shift = step * size / scale
            trial = FrontCamera(scale * ds, cx + dx * shift, cy + dy * shift, size)
            value = _overlap(viewer, trial, mask)
            if value > best + 1e-5:
                best, scale, cx, cy, improved = value, trial.scale, trial.cx, trial.cy, True
        if not improved:
            step *= 0.5
    return FrontCamera(scale, cx, cy, size, best)


def _spread(faces: np.ndarray, found: np.ndarray, seen: np.ndarray, classes: int) -> np.ndarray:
    """``found`` with the labels of unseen faces filled in from their neighbours, repeatedly, by the commonest label among them."""
    from scipy.sparse import coo_matrix

    count = len(faces)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    owner = np.tile(np.arange(count), 3)
    key = np.sort(edges, axis=1)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    order = np.argsort(inverse.reshape(-1), kind='stable')
    same = inverse.reshape(-1)[order][1:] == inverse.reshape(-1)[order][:-1]
    left, right = owner[order][:-1][same], owner[order][1:][same]
    adjacency = coo_matrix(
        (np.ones(2 * len(left)), (np.r_[left, right], np.r_[right, left])), shape=(count, count)
    ).tocsr()
    out = found.copy()
    known = seen.copy()
    while not known.all():
        onehot = np.zeros((count, classes))
        onehot[np.nonzero(known)[0], out[known]] = 1.0
        votes = adjacency @ onehot
        fresh = (~known) & (votes.sum(axis=1) > 0)
        if not fresh.any():
            break  # the rest are in pieces with no labelled face
        out[fresh] = votes[fresh].argmax(axis=1)
        known = known | fresh
    return out


def _nearest(positions: np.ndarray, faces: np.ndarray, labelled: np.ndarray) -> np.ndarray:
    """``labelled`` with each face still at 0 given the label of the nearest face (by centre) that has one."""
    from scipy.spatial import cKDTree

    known = labelled > 0
    if known.all() or not known.any():
        return labelled
    centres = positions[faces].mean(axis=1)
    _, nearest = cKDTree(centres[known]).query(centres[~known])
    out = labelled.copy()
    out[~known] = labelled[known][nearest]
    return out


def transfer_labels(
    positions: np.ndarray, faces: np.ndarray, picture: np.ndarray, camera: FrontCamera, viewer
) -> tuple[np.ndarray, np.ndarray]:
    """(label of each face, mask of the faces the camera sees) from the uint8 class ``picture`` seen through ``camera``.

    A visible face takes the commonest non-zero label among the pixels it covers.  A face with none takes the
    commonest label among its neighbours' once they have one, and a piece of mesh joined to no labelled face takes the
    label of the nearest labelled face.
    """
    viewer.upload(positions.astype(np.float32), faces.astype(np.uint32))
    identity = _identity(viewer, camera)
    classes = int(picture.max()) + 1
    rows, columns = np.nonzero(identity >= 0)
    counts = np.bincount(
        identity[rows, columns].astype(np.int64) * classes + picture[rows, columns].astype(np.int64),
        minlength=len(faces) * classes,
    ).reshape(len(faces), classes)
    counts[:, 0] = (
        0  # a background pixel says nothing about the surface: edge faces take their neighbours' label instead
    )
    seen = counts.sum(axis=1) > 0
    found = counts.argmax(axis=1).astype(np.int64)
    spread = _spread(faces, found, seen, classes)
    return _nearest(positions, faces, spread).astype(np.uint8), seen


def head_vertices(positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray) -> np.ndarray:
    """The indices of the vertices of the head: those of the face-labelled faces, or where that surface is wider than ``WIDEST_HEAD`` of the figure's height (the segmenter calls the bare skin of a torso the face too) its top ``HEAD_DEPTH`` of the height.

    Fewer than twenty where the figure has no face label.
    """
    face = np.unique(faces[face_labels == FACE])
    if len(face) < 20:
        return face
    height = float(np.ptp(positions[:, 1]))
    if _head_spread(positions[face]) > WIDEST_HEAD * height:
        face = face[positions[face][:, 1] > positions[face][:, 1].max() - HEAD_DEPTH * height]
    return face


def _head_spread(points: np.ndarray) -> float:
    """1.7 times the distance from the middle of ``points`` within which 95 per cent of them lie."""
    return 1.7 * float(np.percentile(np.linalg.norm(points - points.mean(axis=0), axis=1), 95))


def head_region(
    positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray
) -> tuple[np.ndarray, float] | None:
    """(centre, radius) of the head: the middle of ``head_vertices`` and 1.7 times the distance within which 95 per cent of them lie.

    None where fewer than twenty vertices carry the face label.
    """
    face = head_vertices(positions, faces, face_labels)
    if len(face) < 20:
        return None
    return positions[face].mean(axis=0), _head_spread(positions[face])


def unify_skin(positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray) -> np.ndarray:
    """``face_labels`` with every skin class (``SKIN_LABELS``) inside the head region made the face.

    The segmenter calls parts of a face an arm or a leg; a baked texture is matched in exposure per label, so
    those parts would come out in a different tone from the rest of the face.
    """
    region = head_region(positions, faces, face_labels)
    if region is None:
        return face_labels
    centre, radius = region
    inside = np.linalg.norm(positions[faces].mean(axis=1) - centre, axis=1) < radius
    out = face_labels.copy()
    out[inside & np.isin(face_labels, SKIN_LABELS)] = FACE
    return out


def face_core(
    positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray, fraction: float
) -> np.ndarray:
    """``face_labels`` with every garment label (``GARMENTS``) within ``fraction`` of the head region's radius of its centre made the face.

    The segmenter calls a beard a jacket; a head picture paints such a face (``atlas_bake.FACE_CORE``), so a judgement of colour by label must call it the face too.
    """
    region = head_region(positions, faces, face_labels)
    if region is None:
        return face_labels
    centre, radius = region
    inside = np.linalg.norm(positions[faces].mean(axis=1) - centre, axis=1) < fraction * radius
    out = face_labels.copy()
    out[inside & np.isin(face_labels, GARMENTS)] = FACE
    return out


def region_table(
    positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray, roughness: dict[int, float]
) -> list[dict]:
    """One entry per class present in ``face_labels``: its name, number, faces, surface area, share of the figure's area and roughness.

    Areas are in the mesh's units squared.  The list is ordered by area, largest first; ``roughness`` maps a class number to the value its
    material has in the metallic-roughness picture.
    """
    triangle = positions[faces]
    area = 0.5 * np.linalg.norm(
        np.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0]), axis=1
    )
    total = float(area.sum()) or 1.0
    table = [
        {
            'class': CLASS_NAMES[int(k)],
            'label': int(k),
            'faces': int((face_labels == k).sum()),
            'area': float(area[face_labels == k].sum()),
            'share': float(area[face_labels == k].sum() / total),
            'roughness': float(roughness.get(int(k), 0.8)),
        }
        for k in np.unique(face_labels)
    ]
    return sorted(table, key=lambda entry: -entry['area'])


def _face_adjacency(positions: np.ndarray, faces: np.ndarray):
    """A sparse (F, F) matrix with a 1 where two faces share an edge, found on the mesh welded by position (the atlas mesh is split along its seams)."""
    from scipy.sparse import coo_matrix

    _, welded = np.unique(np.round(positions, 6), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    count = len(faces)
    edges = np.concatenate([welded[faces[:, [0, 1]]], welded[faces[:, [1, 2]]], welded[faces[:, [2, 0]]]])
    owner = np.tile(np.arange(count), 3)
    key = np.sort(edges, axis=1)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    order = np.argsort(inverse.reshape(-1), kind='stable')
    same = inverse.reshape(-1)[order][1:] == inverse.reshape(-1)[order][:-1]
    left, right = owner[order][:-1][same], owner[order][1:][same]
    return coo_matrix(
        (np.ones(2 * len(left)), (np.r_[left, right], np.r_[right, left])), shape=(count, count)
    ).tocsr()


def absorb_small_regions(
    positions: np.ndarray, faces: np.ndarray, face_labels: np.ndarray, minimum: int = 30
) -> np.ndarray:
    """``face_labels`` with every connected region of fewer than ``minimum`` faces of one label given the label that borders it on most edges.

    The segmenter leaves islands of skin on a coat and of cloth on a face; baked, an island is a patch of the wrong material.  A region with no neighbour keeps its label.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    adjacency = _face_adjacency(positions, faces)
    classes = int(face_labels.max()) + 1
    out = face_labels.copy()
    for _ in range(6):
        sources, targets = adjacency.nonzero()
        joined = out[sources] == out[targets]
        graph = coo_matrix(
            (np.ones(int(joined.sum())), (sources[joined], targets[joined])), shape=adjacency.shape
        )
        _, region = connected_components(graph, directed=False)
        small = np.bincount(region)[region] < minimum
        if not small.any():
            break
        onehot = np.zeros((len(out), classes))
        onehot[np.arange(len(out)), out] = 1.0
        votes = np.zeros_like(onehot)
        edges = (small[sources] & ~small[targets]) | (small[sources] & small[targets] & ~joined)
        np.add.at(votes, sources[edges], onehot[targets[edges]])
        for number in np.unique(region[small]):
            members = region == number
            total = votes[members].sum(axis=0)
            if total.sum() > 0:
                out[members] = int(np.argmax(total))
    return out


def relabel_trunk(
    positions: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    left_shoulder: np.ndarray,
    right_shoulder: np.ndarray,
    left_hip: np.ndarray,
    right_hip: np.ndarray,
) -> np.ndarray:
    """``face_labels`` with the faces on the trunk that carry an arm or leg label given the garment of the faces round them.

    An arm hanging against the body hides the flank behind it from every camera, and the segmenter labels that flank with the arm; baked, it is skin, and when
    the arm is lifted the skin shows through the shirt.  A face is on the trunk when it lies between the shoulders' sideways extent and between the hips' and shoulders'
    heights.  Such a face takes the commonest garment label among its neighbours', repeatedly, so a flank reached only through other flank faces takes it too; a face with
    no garment near it keeps its label.
    """
    middle = 0.5 * (left_shoulder[0] + right_shoulder[0])
    half = 0.5 * abs(left_shoulder[0] - right_shoulder[0])
    low = 0.5 * (left_hip[1] + right_hip[1]) - 0.05
    high = 0.5 * (left_shoulder[1] + right_shoulder[1]) + 0.05
    centre = positions[faces].mean(axis=1)
    on_trunk = (np.abs(centre[:, 0] - middle) < 0.95 * half) & (centre[:, 1] > low) & (centre[:, 1] < high)
    out = face_labels.copy()
    wrong = on_trunk & np.isin(face_labels, LIMB_SKIN)
    if not wrong.any():
        return out
    count = len(faces)
    adjacency = _face_adjacency(positions, faces)
    classes = int(face_labels.max()) + 1
    for _ in range(30):
        known = np.isin(out, GARMENTS)
        onehot = np.zeros((count, classes))
        onehot[np.nonzero(known)[0], out[known]] = 1.0
        votes = adjacency @ onehot
        fresh = wrong & (votes.sum(axis=1) > 0)
        if not fresh.any():
            break
        out[fresh] = votes[fresh].argmax(axis=1)
        wrong = wrong & ~fresh
    return out
