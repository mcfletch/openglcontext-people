"""Changing a garment to order: cutting it at a height, and binding new geometry to the body it is worn on.

A garment is bound to the base mesh (``clothing.Garment``), so anything that is made in the space of a
neutral body can be bound the same way and then follows every body that garment fits. ``cut_at`` shortens a
garment to a height; ``bind_points`` and ``attachment`` turn geometry made on the neutral body (laces,
buckles, straps) into a garment of its own; ``tube`` makes the geometry cords and straps are built from.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .bodyshape import METRES_PER_UNIT, GroupMesh
from .clothing import Garment

__all__ = ['RIM_DEPTH', 'attachment', 'bind_points', 'cut_at', 'lace_up', 'surface_z', 'tube']

#: How far below a garment's highest point its rim is looked for, in metres.
RIM_DEPTH = 0.06


def cut_at(garment: Garment, neutral: np.ndarray, top: float) -> Garment:
    """The garment with everything above height ``top`` (metres on the neutral body) cut away.

    Vertices above the plane are moved onto it, so the rim is a clean edge whatever the garment's
    rings were; triangles wholly above the plane are dropped, and so is the body hidden under them.
    The vertices keep their binding, so the cut follows any body the garment is fitted to.
    """
    fitted = garment.fit(neutral)
    above = fitted[:, 1] > top
    factor = garment.scale_factors(neutral)
    offsets = garment.offsets.copy()
    offsets[above, 1] -= (fitted[above, 1] - top) / (METRES_PER_UNIT * factor[1])
    mesh = garment.mesh
    keep = ~above[mesh.source][mesh.triangles].all(axis=1)
    kept_base = ~above[mesh.base_triangles].all(axis=1)
    used = np.unique(mesh.triangles[keep])
    local = np.unique(mesh.source[used])
    gl_map = np.full(len(mesh.source), -1, dtype=np.int64)
    gl_map[used] = np.arange(len(used))
    local_map = np.full(len(garment.anchors), -1, dtype=np.int64)
    local_map[local] = np.arange(len(local))
    trimmed = GroupMesh(
        mesh.name,
        local_map[mesh.source[used]],
        mesh.texcoords[used],
        gl_map[mesh.triangles[keep]].astype(np.uint32),
        local_map[mesh.base_triangles[kept_base]],
    )
    cut = replace(
        garment,
        anchors=garment.anchors[local],
        weights=garment.weights[local],
        offsets=offsets[local],
        mesh=trimmed,
    )
    return replace(cut, ceiling=_rim_height(cut, neutral))


def _rim_height(garment: Garment, neutral: np.ndarray) -> float:
    """The lowest point of the open edge at the top of the garment, in metres on the neutral body."""
    fitted = garment.fit(neutral)
    triangles = garment.mesh.base_triangles
    edges = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    pairs, counts = np.unique(edges, axis=0, return_counts=True)
    open_edge = np.unique(pairs[counts == 1])
    rim = open_edge[fitted[open_edge, 1] > fitted[:, 1].max() - RIM_DEPTH]
    return float(fitted[rim, 1].min())


def bind_points(
    garment: Garment, neutral: np.ndarray, points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Anchors, weights and offsets that put ``points`` (metres, neutral body) on any body ``garment`` fits.

    Each point takes the binding of the garment vertex nearest it on the neutral body, with the offset
    that reproduces the point exactly there.
    """
    fitted = garment.fit(neutral)
    nearest = np.argmin(((points[:, None, :] - fitted[None, :, :]) ** 2).sum(axis=2), axis=1)
    anchors = garment.anchors[nearest]
    weights = garment.weights[nearest]
    bound = (neutral[anchors] * weights[:, :, None]).sum(axis=1)
    factor = garment.scale_factors(neutral)
    return anchors, weights, (points - bound) / (METRES_PER_UNIT * factor)


def attachment(
    base: Garment,
    neutral: np.ndarray,
    name: str,
    positions: np.ndarray,
    triangles: np.ndarray,
    colour: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Garment:
    """A garment of its own made of ``triangles`` over ``positions`` (neutral body, metres), worn with ``base``.

    It takes ``base``'s licence and author, since it is made to fit that garment, and its own
    ``colour`` as the base colour of its material.
    """
    anchors, weights, offsets = bind_points(base, neutral, positions)
    triangles = np.asarray(triangles)
    mesh = GroupMesh(
        name,
        np.arange(len(positions), dtype=np.int64),
        np.zeros((len(positions), 2), dtype=np.float32),
        triangles.astype(np.uint32),
        triangles.astype(np.int64),
    )
    made = replace(
        base,
        name=name,
        anchors=anchors,
        weights=weights,
        offsets=offsets,
        deleted=np.zeros(0, dtype=np.int64),
        mesh=mesh,
        texture=None,
        transparent=False,
        colour=colour,
        ceiling=None,
    )
    return made


def tube(path: np.ndarray, radius: float, sides: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """A tube of ``sides`` faces around a polyline: positions (N * sides, 3) and triangles.

    A ring per path point, turned by parallel transport so the tube does not twist, whatever
    direction the path takes.
    """
    path = np.asarray(path, dtype=float)
    count = len(path)
    tangents = np.gradient(path, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    reference = np.eye(3)[np.argmin(np.abs(tangents[0]))]
    normal = np.cross(tangents[0], reference)
    normal /= np.linalg.norm(normal)
    angles = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    positions = np.empty((count * sides, 3))
    for i in range(count):
        if i:
            normal = normal - (normal @ tangents[i]) * tangents[i]
            normal /= np.maximum(np.linalg.norm(normal), 1e-12)
        binormal = np.cross(tangents[i], normal)
        ring = np.cos(angles)[:, None] * normal + np.sin(angles)[:, None] * binormal
        positions[i * sides : (i + 1) * sides] = path[i] + radius * ring
    triangles = []
    for i in range(count - 1):
        for s in range(sides):
            a, b = i * sides + s, i * sides + (s + 1) % sides
            triangles.append((a, b, b + sides))
            triangles.append((a, b + sides, a + sides))
    return positions, np.asarray(triangles, dtype=np.int64)


def surface_z(positions: np.ndarray, triangles: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """The largest z of the triangles over each (x, y) point, ``nan`` where none covers it."""
    corners = positions[triangles]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    edge1, edge2 = (b - a)[:, :2], (c - a)[:, :2]
    determinant = edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0]
    usable = np.abs(determinant) > 1e-12
    relative = xy[:, None, :] - a[None, :, :2]
    safe = np.where(usable, determinant, 1.0)
    u = (relative[..., 0] * edge2[:, 1] - relative[..., 1] * edge2[:, 0]) / safe
    v = (edge1[:, 0] * relative[..., 1] - edge1[:, 1] * relative[..., 0]) / safe
    inside = usable & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
    z = a[None, :, 2] + u * (b - a)[None, :, 2] + v * (c - a)[None, :, 2]
    best = np.where(inside, z, -np.inf).max(axis=1)
    return np.where(np.isfinite(best), best, np.nan)


def _cylinder_front(
    positions: np.ndarray, triangles: np.ndarray, xy: np.ndarray, fallback: float
) -> np.ndarray:
    """``surface_z`` with the points no triangle covers given the z of the nearest covered one, or ``fallback``."""
    z = surface_z(positions, triangles, xy)
    covered = np.flatnonzero(~np.isnan(z))
    if not len(covered):
        return np.full(len(xy), fallback)
    for i in np.flatnonzero(np.isnan(z)):
        z[i] = z[covered[np.argmin(np.abs(covered - i))]]
    return z


def lace_up(
    positions: np.ndarray,
    triangles: np.ndarray,
    *,
    top: float,
    start: float = 0.085,
    rows: int = 6,
    gap: float = 0.012,
    radius: float = 0.0035,
) -> tuple[np.ndarray, np.ndarray]:
    """Laces down the front of each boot of a pair: positions and triangles on the neutral body, in metres.

    ``positions`` and ``triangles`` are the boots' own (the fitted garment, in the garment's vertex
    numbers); the boots face +z and stand either side of x = 0. A bar crosses at the lowest of ``rows``
    eyelet rows, between ``start`` and a little under ``top``, then the laces cross row to row, with a
    knot and two tails at the top. ``gap`` is half the distance between the eyelet columns, and the
    cord has a ``radius``; both in metres.
    """
    parts: list[tuple[np.ndarray, np.ndarray]] = []
    for side in (-1.0, 1.0):
        mine = positions[:, 0] * side > 0
        own = triangles[mine[triangles].all(axis=1)]
        shaft = mine & (positions[:, 1] >= start) & (positions[:, 1] <= top)
        if not shaft.any() or not len(own):
            continue
        centre = float(positions[shaft, 0].mean())
        heights = np.linspace(start, top - 0.03, rows)
        xy = np.array([[centre + s * gap, y] for y in heights for s in (-1.0, 1.0)])
        z = _cylinder_front(positions, own, xy, float(positions[shaft, 2].max())) + radius
        left = np.column_stack([xy[0::2, 0], heights, z[0::2]])
        right = np.column_stack([xy[1::2, 0], heights, z[1::2]])
        middles = np.column_stack([np.full(rows, centre), heights, np.zeros(rows)])
        middles[:, 2] = _cylinder_front(positions, own, middles[:, :2], float(np.max(z))) + 2.0 * radius

        def lace(a: np.ndarray, i: int, b: np.ndarray, j: int, mid: np.ndarray = middles) -> np.ndarray:
            centre_point = (mid[i] + mid[j]) / 2.0
            return np.array([a, centre_point, b])

        cords = [lace(left[0], 0, right[0], 0)]
        for i in range(rows - 1):
            cords.append(lace(left[i], i, right[i + 1], i + 1))
            cords.append(lace(right[i], i, left[i + 1], i + 1))
        knot = middles[-1] + np.array([0.0, 0.0, radius])
        cords.append(np.array([right[-1], knot, knot + np.array([0.020, -0.030, 0.008]),
                               knot + np.array([0.030, -0.075, 0.012])]))  # fmt: skip
        cords.append(np.array([left[-1], knot, knot + np.array([-0.020, -0.030, 0.008]),
                               knot + np.array([-0.030, -0.075, 0.012])]))  # fmt: skip
        for cord in cords:
            parts.append(tube(cord, radius))
    if not parts:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    offset = np.cumsum([0] + [len(p) for p, _ in parts[:-1]])
    return (
        np.concatenate([p for p, _ in parts]),
        np.concatenate([t + o for (_, t), o in zip(parts, offset, strict=True)]),
    )
