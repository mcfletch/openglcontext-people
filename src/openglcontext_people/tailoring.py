"""Changing a garment to order: cutting it at a height, and binding new geometry to the body it is worn on.

A garment is bound to the base mesh (``clothing.Garment``), so anything that is made in the space of a
neutral body can be bound the same way and then follows every body that garment fits. ``cut_at`` shortens a
garment to a height; ``bind_points`` and ``attachment`` turn geometry made on the neutral body (laces,
buckles, straps) into a garment of its own; ``tube`` makes the geometry cords and straps are built from.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .bodyshape import METRES_PER_UNIT, GroupMesh
from .clothing import Garment

__all__ = [
    'RIM_DEPTH',
    'attachment',
    'bind_blended',
    'bind_points',
    'closest_triangles',
    'cut_at',
    'cut_below',
    'keep_triangles',
    'lace_up',
    'rim_height',
    'surface_z',
    'tube',
]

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
    moved = replace(garment, offsets=offsets)
    cut = keep_triangles(moved, ~above[garment.mesh.source][garment.mesh.triangles].all(axis=1))
    return replace(cut, ceiling=rim_height(cut, neutral))


def cut_below(garment: Garment, neutral: np.ndarray, bottom: float) -> Garment:
    """The garment with everything below height ``bottom`` (metres on the neutral body) cut away.

    Vertices below the plane are moved onto it, so the hem is a level edge whatever the garment's rings
    were; triangles wholly below the plane are dropped. The vertices keep their binding, so the cut follows
    any body the garment is fitted to.
    """
    fitted = garment.fit(neutral)
    below = fitted[:, 1] < bottom
    factor = garment.scale_factors(neutral)
    offsets = garment.offsets.copy()
    offsets[below, 1] += (bottom - fitted[below, 1]) / (METRES_PER_UNIT * factor[1])
    moved = replace(garment, offsets=offsets)
    return keep_triangles(moved, ~below[garment.mesh.source][garment.mesh.triangles].all(axis=1))


def keep_triangles(garment: Garment, keep: np.ndarray) -> Garment:
    """The garment with only the triangles ``keep`` (a mask over ``mesh.triangles``) and the vertices they use."""
    mesh = garment.mesh
    used = np.unique(mesh.triangles[keep])
    local = np.unique(mesh.source[used])
    gl_map = np.full(len(mesh.source), -1, dtype=np.int64)
    gl_map[used] = np.arange(len(used))
    local_map = np.full(len(garment.anchors), -1, dtype=np.int64)
    local_map[local] = np.arange(len(local))
    kept = GroupMesh(
        mesh.name,
        local_map[mesh.source[used]],
        mesh.texcoords[used],
        gl_map[mesh.triangles[keep]].astype(np.uint32),
        local_map[mesh.base_triangles[keep]],
    )
    return replace(
        garment,
        anchors=garment.anchors[local],
        weights=garment.weights[local],
        offsets=garment.offsets[local],
        mesh=kept,
    )


def rim_height(garment: Garment, neutral: np.ndarray) -> float:
    """The lowest point of the open edge at the top of the garment, in metres on the neutral body.

    A garment with no open edge, a boot modelled closed at the top for one, has no rim and the answer is
    its highest point.
    """
    fitted = garment.fit(neutral)
    triangles = garment.mesh.base_triangles
    edges = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    pairs, counts = np.unique(edges, axis=0, return_counts=True)
    open_edge = np.unique(pairs[counts == 1])
    rim = open_edge[fitted[open_edge, 1] > fitted[:, 1].max() - RIM_DEPTH]
    return float(fitted[rim, 1].min()) if len(rim) else float(fitted[:, 1].max())


def _incident(triangles: np.ndarray, vertices: int) -> np.ndarray:
    """(vertices, most) triangle numbers around each vertex, ``-1`` where a vertex has fewer."""
    owner = triangles.reshape(-1)
    order = np.argsort(owner, kind='stable')
    counts = np.bincount(owner, minlength=vertices)
    table = np.full((vertices, max(int(np.max(counts)), 1)), -1, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    within = np.arange(len(owner)) - np.repeat(starts, counts)
    table[owner[order], within] = order // 3
    return table


def closest_triangles(
    points: np.ndarray, positions: np.ndarray, triangles: np.ndarray, near: int = 8, chunk: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """For each point, the triangle nearest it and the barycentric weights of its nearest point on it.

    The triangles looked at are those around the ``near`` vertices nearest the point. Each one's
    plane is projected onto and the weights clamped to the triangle, which is exact where the point
    projects inside it and a close approximation at an edge. ``near=0`` looks at every triangle.
    """
    used = np.unique(triangles)
    table = _incident(triangles, int(triangles.max()) + 1)
    a_all, b_all, c_all = (positions[triangles[:, k]] for k in range(3))
    chosen = np.zeros(len(points), dtype=np.int64)
    barycentric = np.zeros((len(points), 3))
    for start in range(0, len(points), chunk):
        p = points[start : start + chunk]
        if near and near < len(used):
            apart = ((p[:, None, :] - positions[used][None, :, :]) ** 2).sum(axis=2)
            vertices = used[np.argpartition(apart, near - 1, axis=1)[:, :near]]
            candidates = table[vertices].reshape(len(p), -1)
        else:
            candidates = np.broadcast_to(np.arange(len(triangles)), (len(p), len(triangles)))
        present = candidates >= 0
        index = np.where(present, candidates, 0)
        a, b, c = a_all[index], b_all[index], c_all[index]
        e0, e1 = b - a, c - a
        d00, d01, d11 = (e0 * e0).sum(2), (e0 * e1).sum(2), (e1 * e1).sum(2)
        denominator = d00 * d11 - d01 * d01
        usable = present & (np.abs(denominator) > 1e-18)
        safe = np.where(usable, denominator, 1.0)
        relative = p[:, None, :] - a
        d20, d21 = (relative * e0).sum(2), (relative * e1).sum(2)
        v = (d11 * d20 - d01 * d21) / safe
        w = (d00 * d21 - d01 * d20) / safe
        weights = np.clip(np.stack([1.0 - v - w, v, w], axis=2), 0.0, None)
        weights /= np.maximum(weights.sum(axis=2, keepdims=True), 1e-12)
        nearest = weights[..., 0:1] * a + weights[..., 1:2] * b + weights[..., 2:3] * c
        distance = np.where(usable, np.linalg.norm(p[:, None, :] - nearest, axis=2), np.inf)
        best = np.argmin(distance, axis=1)
        rows = np.arange(len(p))
        chosen[start : start + chunk] = index[rows, best]
        barycentric[start : start + chunk] = weights[rows, best]
    return chosen, barycentric


def bind_blended(
    garment: Garment, neutral: np.ndarray, points: np.ndarray, holds: Sequence[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``bind_points`` with each point bound at several places at once, each place with a share of it.

    ``holds`` are (shares, places): ``shares`` (one per point) say how much of the point goes with the place,
    and add up to one at every point. A point moves with the shares of the places it is held at, as a skirt's
    hem moves with the average of two legs. The result is as wide as the binding of every place together.
    """
    bound = [(shares, *bind_points(garment, neutral, points, place)) for shares, place in holds]
    anchors = np.concatenate([a for _, a, _, _ in bound], axis=1)
    weights = np.concatenate([s[:, None] * w for s, _, w, _ in bound], axis=1)
    offsets = np.sum([s[:, None] * o for s, _, _, o in bound], axis=0)
    return anchors, weights, offsets


def bind_points(
    garment: Garment, neutral: np.ndarray, points: np.ndarray, hold: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Anchors, weights and offsets that put ``points`` (metres, neutral body) on any body ``garment`` fits.

    Each point is bound through the triangle of the garment nearest it, to the base-mesh vertices
    that triangle's three vertices are bound to, with their weights combined by the point's barycentric
    weights, and the offset that reproduces the point exactly on the neutral body. A point on the
    garment's surface therefore moves with the garment on every body, as the garment's own vertices do.
    The result is three times as wide as the garment's own binding. ``hold`` is where each point is bound
    to the garment, ``points`` by default: a point bound at a place other than its own moves with that place,
    as cloth hanging from the waist moves with the waist and not with the legs it falls past.
    """
    triangles = garment.mesh.base_triangles
    fitted = garment.fit(neutral)
    held = points if hold is None else hold
    chosen, weights = closest_triangles(held, fitted, triangles)
    corners = triangles[chosen]
    anchors = garment.anchors[corners].reshape(len(points), -1)
    combined = (garment.weights[corners] * weights[:, :, None]).reshape(len(points), -1)
    surface = (fitted[corners] * weights[:, :, None]).sum(axis=1)
    factor = garment.scale_factors(neutral)
    inherited = (garment.offsets[corners] * weights[:, :, None]).sum(axis=1)
    return anchors, combined, inherited + (points - surface) / (METRES_PER_UNIT * factor)


def attachment(
    base: Garment,
    neutral: np.ndarray,
    name: str,
    positions: np.ndarray,
    triangles: np.ndarray,
    colour: tuple[float, float, float] = (1.0, 1.0, 1.0),
    slot: str | None = None,
    hold: np.ndarray | None = None,
    holds: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
) -> Garment:
    """A garment of its own made of ``triangles`` over ``positions`` (neutral body, metres), worn with ``base``.

    It takes ``base``'s licence and author, since it is made to fit that garment, and its own
    ``colour`` as the base colour of its material. ``slot`` is the slot it is worn in, ``base``'s by default;
    it is never drawn with the skin picture. ``hold`` is where each position is bound to ``base``
    (see ``bind_points``), ``holds`` the places and shares for a position held at several (see ``bind_blended``).
    """
    if holds is not None:
        anchors, weights, offsets = bind_blended(base, neutral, positions, holds)
    else:
        anchors, weights, offsets = bind_points(base, neutral, positions, hold)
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
        reducible=False,
        skin=False,
        slot=slot or base.slot,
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


def surface_z(positions: np.ndarray, triangles: np.ndarray, xy: np.ndarray, chunk: int = 128) -> np.ndarray:
    """The largest z of the triangles over each (x, y) point, ``nan`` where none covers it."""
    corners = positions[triangles]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    edge1, edge2 = (b - a)[:, :2], (c - a)[:, :2]
    determinant = edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0]
    usable = np.abs(determinant) > 1e-12
    safe = np.where(usable, determinant, 1.0)
    out = np.empty(len(xy))
    for start in range(0, len(xy), chunk):
        points = xy[start : start + chunk]
        relative = points[:, None, :] - a[None, :, :2]
        u = (relative[..., 0] * edge2[:, 1] - relative[..., 1] * edge2[:, 0]) / safe
        v = (edge1[:, 0] * relative[..., 1] - edge1[:, 1] * relative[..., 0]) / safe
        inside = usable & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
        z = a[None, :, 2] + u * (b - a)[None, :, 2] + v * (c - a)[None, :, 2]
        best = np.where(inside, z, -np.inf).max(axis=1)
        out[start : start + chunk] = np.where(np.isfinite(best), best, np.nan)
    return out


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
