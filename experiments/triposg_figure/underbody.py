"""A body kept under the clothes of a generated figure, so a gap in a garment shows a body and not the inside of the shell.

The generator models clothes as shells and does not model what they cover: a vest's armhole opens on nothing, and so does any tear in a skirt.  The donor rig's body
(``openglcontext_people.rigging``: the torso, neck, arms and legs of the base mesh with their bone weights) is fitted to the figure's A-pose skeleton, each bone scaled to the
figure's length, and every vertex is then pulled in behind the figure's own surface along the line out from the bone, so the body is hidden wherever the figure has a
surface and shows where it has none.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ['Body', 'donor_body', 'fit_body', 'shrink_inside']

#: The bones whose skin is the body under the clothes: the trunk, neck, arms and legs.  The head and the hands are the figure's own.
BODY_BONES = (
    'hips', 'spine', 'chest', 'upperChest', 'neck', 'leftShoulder', 'rightShoulder',
    'leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm',
    'leftUpperLeg', 'leftLowerLeg', 'rightUpperLeg', 'rightLowerLeg',
)  # fmt: skip
#: The bones of each group the body is coloured by: the trunk and neck, the arms, the thighs and the calves.
GROUPS = (
    ('hips', 'spine', 'chest', 'upperChest', 'neck', 'leftShoulder', 'rightShoulder'),
    ('leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm'),
    ('leftUpperLeg', 'rightUpperLeg'),
    ('leftLowerLeg', 'rightLowerLeg'),
)


@dataclass
class Body:
    """A body mesh: ``positions`` (V, 3), ``triangles`` (T, 3), (V, 4) ``joints`` and ``weights``, and ``group`` (V,) the number in ``GROUPS`` of the bones each vertex leans on most."""

    positions: np.ndarray
    triangles: np.ndarray
    joints: np.ndarray
    weights: np.ndarray
    group: np.ndarray


def donor_body(
    base_positions: np.ndarray,
    base_triangles: np.ndarray,
    skin_bones: np.ndarray,
    skin_weights: np.ndarray,
    names: list[str],
    reduce,
    target: int = 2500,
) -> Body:
    """The donor's body bones' skin as a ``Body``, reduced to about ``target`` triangles by ``reduce(positions, triangles, target)``.

    A triangle is the body's when all three vertices lean most on a bone of ``BODY_BONES``.  Each reduced vertex takes the bones and weights of the nearest vertex
    of the original.
    """
    from scipy.spatial import cKDTree

    wanted = [i for i, name in enumerate(names) if name in BODY_BONES]
    dominant = skin_bones[np.arange(len(skin_bones)), np.argmax(skin_weights, axis=1)]
    kept = base_triangles[np.isin(dominant, wanted)[base_triangles].all(axis=1)]
    used = np.unique(kept)
    remap = np.full(len(base_positions), -1)
    remap[used] = np.arange(len(used))
    positions, triangles = base_positions[used], remap[kept]
    if len(triangles) > target:
        positions, triangles = reduce(positions, triangles, target)
    _, nearest = cKDTree(base_positions[used]).query(positions)
    joints, weights = skin_bones[used][nearest], skin_weights[used][nearest]
    group = np.zeros(len(joints), int)
    for number, members in enumerate(GROUPS):
        group[np.isin(joints[:, 0], [i for i, name in enumerate(names) if name in members])] = number
    return Body(positions, triangles, joints, weights, group)


def fit_body(body: Body, donor: np.ndarray, rest: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """The body's vertices in the figure's A pose: each bone's transform is ``rest + scale * (p - donor)`` about its head, blended by the vertex's weights.

    ``donor`` and ``rest`` are the (bones, 3) heads of the donor's and the figure's A-pose skeletons, ``scales`` the figure's length over the donor's for each bone.
    The figure's bone directions are the donor's, so there is no turn.
    """
    out = np.zeros_like(body.positions)
    for k in range(body.joints.shape[1]):
        bone = body.joints[:, k]
        out += body.weights[:, k : k + 1] * (
            rest[bone] + scales[bone][:, None] * (body.positions - donor[bone])
        )
    return out


def shrink_inside(
    points: np.ndarray,
    axis_points: np.ndarray,
    surface_positions: np.ndarray,
    surface_triangles: np.ndarray,
    margin: float = 0.015,
    floor: float = 0.25,
    chunk: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """(points, hidden): ``points`` moved in along the line from their ``axis_points`` until they lie ``margin`` inside the surface, and which of them the surface covers.

    The line runs from each axis point through its point.  Where it meets the surface (first crossing in front) nearer than the point is, the point moves back to ``margin``
    short of the crossing, but never closer to the axis than ``floor`` of its own distance.  Where it meets nothing the point stays, and is not ``hidden``:
    that is where the figure has a gap.
    """
    out = points.copy()
    hidden = np.zeros(len(points), bool)
    corners = surface_positions[surface_triangles]
    origin = corners[:, 0]
    edge1, edge2 = corners[:, 1] - origin, corners[:, 2] - origin
    for start in range(0, len(points), chunk):
        stop = min(start + chunk, len(points))
        offset = points[start:stop] - axis_points[start:stop]
        radius = np.linalg.norm(offset, axis=1)
        direction = offset / np.maximum(radius, 1e-12)[:, None]
        pvec = np.cross(direction[:, None, :], edge2[None, :, :])
        determinant = np.einsum('tk,vtk->vt', edge1, pvec)
        safe = np.abs(determinant) > 1e-12
        inverse = np.where(safe, 1.0 / np.where(safe, determinant, 1.0), 0.0)
        tvec = axis_points[start:stop, None, :] - origin[None, :, :]
        u = np.einsum('vtk,vtk->vt', tvec, pvec) * inverse
        qvec = np.cross(tvec, edge1[None, :, :])
        v = np.einsum('vk,vtk->vt', direction, qvec) * inverse
        distance = np.einsum('tk,vtk->vt', edge2, qvec) * inverse
        hit = safe & (u >= 0) & (v >= 0) & (u + v <= 1) & (distance > 1e-6)
        nearest = np.where(hit, distance, np.inf).min(axis=1)
        covered = np.isfinite(nearest)
        hidden[start:stop] = covered
        inside = covered & (nearest < radius + margin)
        target = np.maximum(nearest - margin, floor * radius)
        out[start:stop][inside] = axis_points[start:stop][inside] + direction[inside] * target[inside, None]
    if hidden.any() and not hidden.all():
        out = _gaps_take_the_local_fit(points, out, axis_points, hidden)
    return out, hidden


def _gaps_take_the_local_fit(
    points: np.ndarray, out: np.ndarray, axis_points: np.ndarray, hidden: np.ndarray, neighbours: int = 8
) -> np.ndarray:
    """``out`` with the points that met no surface scaled in toward their axis by the median share the nearest points behind a surface were scaled by.

    Where the surface has a gap the body shows, but at the size of the body round the gap and not the donor's own: a child's thin leg, seen through a hole in a trouser, is a child's thin leg.
    """
    from scipy.spatial import cKDTree

    before = np.linalg.norm(points - axis_points, axis=1)
    after = np.linalg.norm(out - axis_points, axis=1)
    share = np.where(before > 1e-12, after / np.maximum(before, 1e-12), 1.0)
    covered = np.nonzero(hidden)[0]
    gaps = np.nonzero(~hidden)[0]
    count = min(neighbours, len(covered))
    _, near = cKDTree(points[covered]).query(points[gaps], k=count)
    ratio = np.median(share[covered][near.reshape(len(gaps), count)], axis=1)
    fixed = out.copy()
    fixed[gaps] = axis_points[gaps] + (points[gaps] - axis_points[gaps]) * np.minimum(ratio, 1.0)[:, None]
    return fixed
