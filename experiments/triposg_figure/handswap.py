"""Hands with fingers for a generated figure: the donor hand, scaled to the wrist, joined to the arm.

The generated hand has fused fingers and cannot grip.  Where an arm's skin runs into a hand, the skin faces of the hand are removed and the donor
rig's hand (``openglcontext_people.rigging``: the base mesh's hand and fingers with their finger-bone weights) takes their place.  The figure is in the donor's A pose,
so the donor hand needs no turning: it is scaled about its wrist and moved to the figure's.  A band of triangles joins the donor hand's open edge at the
wrist to the arm's open edge where the hand was cut off.
"""

from __future__ import annotations

from dataclasses import dataclass

import head_graft
import numpy as np

__all__ = [
    'Hand',
    'cell_uv',
    'donor_hand',
    'free_block',
    'hand_faces',
    'median_colour',
    'skin_colour',
    'swap_hand',
]

SKIN_LABELS = (11, 12, 13, 14, 15)


@dataclass
class Hand:
    """A hand mesh: ``positions`` (V, 3), ``triangles`` (T, 3), and (V, 4) ``joints`` and ``weights``."""

    positions: np.ndarray
    triangles: np.ndarray
    joints: np.ndarray
    weights: np.ndarray


def donor_hand(
    base_positions: np.ndarray,
    base_triangles: np.ndarray,
    skin_bones: np.ndarray,
    skin_weights: np.ndarray,
    names: list[str],
    side: str,
    reduce,
    target: int = 900,
) -> Hand:
    """The donor body's ``side`` ('left' or 'right') hand and fingers as a ``Hand``, reduced to about ``target`` triangles.

    A hand triangle is one whose vertices are all mostly weighted to the hand bone or a finger bone of that side; its open edge is where the weights
    pass to the forearm.  ``reduce(positions, triangles, target)`` returns the reduced positions and triangles; each reduced vertex takes the bone
    weights of the nearest vertex of the original.
    """
    from scipy.spatial import cKDTree

    hand_bones = [
        i
        for i, name in enumerate(names)
        if name.startswith(side)
        and any(part in name for part in ('Hand', 'Thumb', 'Index', 'Middle', 'Ring', 'Little'))
    ]
    dominant = skin_bones[np.arange(len(skin_bones)), np.argmax(skin_weights, axis=1)]
    in_hand = np.isin(dominant, hand_bones)
    kept = base_triangles[in_hand[base_triangles].all(axis=1)]
    used = np.unique(kept)
    remap = np.full(len(base_positions), -1)
    remap[used] = np.arange(len(used))
    positions, triangles = base_positions[used], remap[kept]
    if len(triangles) > target:
        positions, triangles = reduce(positions, triangles, target)
    _, nearest = cKDTree(base_positions[used]).query(positions)
    return Hand(positions, triangles, skin_bones[used][nearest], skin_weights[used][nearest])


def hand_faces(
    faces: np.ndarray,
    face_labels: np.ndarray,
    joints: np.ndarray,
    hand_bone: int,
    skin: tuple[int, ...] = SKIN_LABELS,
) -> np.ndarray:
    """A boolean mask of the faces of a mesh that are the skin of a hand: all three vertices lean most on ``hand_bone`` (``joints`` (V, 4), strongest first) and the label is skin."""
    nearest = joints[:, 0]
    return (nearest[faces] == hand_bone).all(axis=1) & np.isin(face_labels, skin)


def swap_hand(
    mesh: dict[str, np.ndarray],
    face_labels: np.ndarray,
    hand_bone: int,
    wrist: np.ndarray,
    axis: np.ndarray,
    hand: Hand,
    donor_wrist: np.ndarray,
    scale: float,
    reach: float = 0.3,
) -> tuple[dict[str, np.ndarray], np.ndarray, dict]:
    """(mesh, face labels, report): ``mesh`` with the skin of the hand at ``hand_bone`` replaced by ``hand``.

    ``mesh`` has ``positions``, ``normals``, ``uv``, ``triangles``, ``joints`` and ``weights``.  The donor ``hand`` is scaled by ``scale`` about its
    wrist ``donor_wrist`` and moved to the figure's ``wrist``; ``axis`` is the forearm's direction.  The remaining open edge of the arm nearest the wrist
    within ``reach`` is joined to the donor hand's open edge by a strip of triangles.  The donor hand's vertices take the ``uv`` of the arm vertex
    nearest the wrist, which the caller overwrites with the colour it wants.  ``report`` says how many faces went and whether the strip was made.
    """
    faces = mesh['triangles']
    gone = hand_faces(faces, face_labels, mesh['joints'], hand_bone)
    centre = mesh['positions'][faces].mean(axis=1)
    beyond = (np.einsum('fk,k->f', centre - wrist, axis) > 0.0) & (
        np.linalg.norm(centre - wrist, axis=1) < reach
    )
    gone |= beyond & np.isin(
        face_labels, SKIN_LABELS
    )  # a remnant of the hand whose nearest bone was the forearm's, left beyond the wrist as a spike
    report: dict = {'removed': int(gone.sum()), 'joined': False}
    if not gone.any():
        return mesh, face_labels, report
    kept = faces[~gone]
    used = np.unique(kept)
    remap = np.full(len(mesh['positions']), -1)
    remap[used] = np.arange(len(used))
    arm = {key: mesh[key][used] for key in ('positions', 'normals', 'uv', 'joints', 'weights')}
    arm_triangles = remap[kept]
    # the mesh is split along its texture seams: its open edges are found on the mesh welded by position, and each welded vertex stands for the first vertex there
    _, welded = np.unique(np.round(arm['positions'], 6), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    standing = np.full(welded.max() + 1, -1)
    standing[welded[::-1]] = np.arange(len(welded))[::-1]
    loops = [standing[loop] for loop in head_graft.boundary_loops(welded[arm_triangles])]
    near = [loop for loop in loops if np.linalg.norm(arm['positions'][loop].mean(axis=0) - wrist) < reach]
    placed = (hand.positions - donor_wrist) * scale + wrist
    donor_loops = head_graft.boundary_loops(hand.triangles)
    if not near or not donor_loops:
        return mesh, face_labels, report
    arm_loop = min(near, key=lambda loop: np.linalg.norm(arm['positions'][loop].mean(axis=0) - wrist))
    donor_loop = min(donor_loops, key=lambda loop: np.linalg.norm(placed[loop].mean(axis=0) - wrist))
    offset = len(arm['positions'])
    positions = np.vstack([arm['positions'], placed])
    strip = head_graft.bridge(positions, arm_loop, donor_loop + offset, axis)
    triangles = np.vstack([arm_triangles, hand.triangles + offset, strip])
    owner = int(np.argmin(np.linalg.norm(arm['positions'] - wrist, axis=1)))
    normals = np.vstack(
        [arm['normals'], _normals(placed, hand.triangles)]
    )  # the arm keeps its own, which agree across its chart seams
    merged = {
        'positions': positions,
        'normals': normals,
        'uv': np.vstack([arm['uv'], np.tile(arm['uv'][owner], (len(placed), 1))]),
        'triangles': triangles,
        'joints': np.vstack([arm['joints'], hand.joints]),
        'weights': np.vstack([arm['weights'], hand.weights]),
    }
    labels = np.concatenate(
        [face_labels[~gone], np.full(len(hand.triangles) + len(strip), 14, face_labels.dtype)]
    )
    report['joined'] = True
    report['strip'] = int(len(strip))
    report['donor'] = (offset, len(placed))  # the donor hand's vertices are the last ones, from here
    return merged, labels, report


def _normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Smooth unit vertex normals of a mesh, from the area-weighted face normals."""
    corners = positions[triangles]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    total = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(total, triangles[:, corner], face)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


def free_block(covered: np.ndarray, side: int = 16, margin: int = 2) -> tuple[int, int]:
    """(row, column) of the first ``side`` texel square of the atlas, with ``margin`` clear all round it, that no chart covers; the lower right corner if there is none."""
    from scipy.ndimage import binary_dilation

    size = covered.shape[0]
    clear = ~binary_dilation(covered, iterations=margin)
    step = side
    for row in range(size - side, -1, -step):
        for column in range(size - side, -1, -step):
            if clear[row : row + side, column : column + side].all():
                return row, column
    return size - side, size - side


def median_colour(
    picture: np.ndarray,
    uv: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    groups: tuple[tuple[int, ...], ...],
    default: np.ndarray,
) -> np.ndarray:
    """The median colour (3,) of the atlas ``picture`` (S, S, 3) at the vertices of the faces whose label is in the first of ``groups`` that has five faces, else ``default``."""
    size = picture.shape[0]
    for labels in groups:
        rows = np.isin(face_labels, labels)
        if rows.sum() >= 5:
            pixel = (uv[faces[rows].ravel()] * size).astype(int).clip(0, size - 1)
            return np.median(picture[pixel[:, 1], pixel[:, 0]], axis=0)
    return np.asarray(default, float)


def skin_colour(
    picture: np.ndarray, uv: np.ndarray, faces: np.ndarray, face_labels: np.ndarray
) -> np.ndarray:
    """The median colour (3,) of the atlas ``picture`` (S, S, 3) at the vertices of the faces labelled arm, leg or, failing those, face."""
    return median_colour(
        picture, uv, faces, face_labels, ((14, 15), (12, 13), (11,)), np.array([200.0, 160.0, 130.0])
    )


def cell_uv(row: int, column: int, cell: int, size: int, side: int = 16, cells: int = 3) -> np.ndarray:
    """The (u, v) at the middle of cell ``cell`` (of ``cells`` equal slices left to right) of the ``side`` texel square at (``row``, ``column``) of a ``size`` atlas."""
    return np.array([(column + (cell + 0.5) / cells * side) / size, (row + 0.5 * side) / size])
