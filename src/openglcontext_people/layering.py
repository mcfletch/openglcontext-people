"""Garments worn over garments: what a layer hides of the one beneath it.

A garment worn over another (boots over trousers, a hat over hair) lies on or outside the surface of the
one beneath it. Where the lower one is at or inside the upper one's surface the two fight for the same
pixels, or the lower one shows through. ``covered_triangles`` finds those triangles and
``trimmed_under`` removes them. What stands clear outside the upper surface (a trouser leg hanging over
the top of a boot) is not covered and stays.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .bodyshape import GroupMesh, normals_of
from .clothing import Garment
from .rays import blocked
from .tailoring import bind_points, closest_triangles, keep_triangles

__all__ = [
    'LISTED_REACH',
    'REACH',
    'SKIN_REACH',
    'STITCH',
    'TOLERANCE',
    'covered_skin',
    'covered_triangles',
    'trimmed_under',
    'vertex_normals',
]

#: How far outside the upper surface cloth can stand and still be tucked under it, in metres. Cloth cut for a
#: body stands a few millimetres to several centimetres off the skin (a flared leg more), and everything
#: below the upper garment's rim that close to it is inside it or fighting it. Cloth standing further out
#: than this, a very wide leg, hangs over the upper garment.
TOLERANCE = 0.06
#: How far from the upper surface a point can be and be under it, in metres.
REACH = 0.08
#: How far from a trimmed edge the open edge of the garment covering it can be and still be what the edge is
#: stitched to, in metres. Beyond that the edge is stitched to the skin.
STITCH = 0.06
#: How far outside the skin cloth can lie and still hide it, in metres: a boot, a sleeve or a coat enclosing
#: what it covers. Skin further under cloth than this is left to the depth test, and a ring of skin stays where
#: the cone of directions it is hidden from is not all blocked, which is what keeps a slit from opening at the
#: edge of a loose garment.
SKIN_REACH = 0.08
#: How far inside the cloth skin can be and still be hidden by it, in metres: skin that has come through.
SKIN_SUNK = 0.04
#: How far from its normal, in degrees, skin has to be covered to be hidden: a view of the skin from any side
#: within the cone is blocked by the cloth.
SKIN_CONE = 40.0
#: How far in front of skin a garment that lists it as hidden can be, in metres: a robe stands a hand's breadth
#: or more off the body.
LISTED_REACH = 0.30


def _edge_vertices(triangles: np.ndarray, vertices: int) -> np.ndarray:
    """A mask over vertex numbers: True for the vertices on an open edge of the triangles."""
    edges = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    pairs, counts = np.unique(edges, axis=0, return_counts=True)
    on_edge = np.zeros(vertices, dtype=bool)
    on_edge[np.unique(pairs[counts == 1])] = True
    return on_edge


def vertex_normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Unit normals at the vertices, each face weighted by the angle it makes there.

    The angle weighting makes a vertex's normal the same whichever way its quads were split into
    triangles, which an area weighting does not at a corner or a rim.
    """
    corners = positions[triangles]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-12)
    out = np.zeros_like(positions)
    for k in range(3):
        one, two = corners[:, (k + 1) % 3] - corners[:, k], corners[:, (k + 2) % 3] - corners[:, k]
        cosine = np.einsum('ij,ij->i', one, two) / np.maximum(
            np.linalg.norm(one, axis=1) * np.linalg.norm(two, axis=1), 1e-12
        )
        np.add.at(out, triangles[:, k], face * np.arccos(np.clip(cosine, -1.0, 1.0))[:, None])
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


#: How far past the open edge of a surface, along the surface, a point has to be to count as past it, in metres.
PAST = 0.002


def past_the_edge(
    surface: np.ndarray, corners: np.ndarray, held: np.ndarray, offset: np.ndarray, normal: np.ndarray
) -> np.ndarray:
    """Which points lie past the edge of the surface their nearest place is on.

    ``corners`` are the nearest triangle's, ``held`` the ones the nearest place is between and ``offset`` is
    from that place to the point. A point is past an edge when the offset, taken along the surface, points
    out of the triangle across that edge: up from a rim or aside from a lapel, and not through the cloth.
    A nearest place at a corner is not an edge.
    """
    points = surface[corners]
    middle = points.mean(axis=1)
    count = held.sum(axis=1)
    first = np.argmax(held, axis=1)
    last = 2 - np.argmax(held[:, ::-1], axis=1)
    start = points[np.arange(len(points)), first]
    along = points[np.arange(len(points)), last] - start
    along /= np.maximum(np.linalg.norm(along, axis=1, keepdims=True), 1e-12)
    toward = middle - start
    toward -= np.einsum('ij,ij->i', toward, along)[:, None] * along
    outward = -toward / np.maximum(np.linalg.norm(toward, axis=1, keepdims=True), 1e-12)
    flat = offset - np.einsum('ij,ij->i', offset, normal)[:, None] * normal
    return (count == 2) & (np.einsum('ij,ij->i', flat, outward) > PAST)


def covered_triangles(
    lower: Garment, upper: Garment, neutral: np.ndarray, tolerance: float = TOLERANCE, reach: float = REACH
) -> np.ndarray:
    """A mask over ``lower.mesh.triangles``: True where the triangle is under or against ``upper``.

    A point is covered when it is within ``reach`` of the upper garment's surface and no more than
    ``tolerance`` outside it, and its nearest place on that surface is not the garment's open edge (a rim, a
    hem, the side of a strap or a neckline): the cloth is tucked in, with a clean edge along the upper
    garment's. A triangle is covered when two of its corners are, or its middle is, and none of its corners
    is at an open edge, so a triangle that reaches past the edge stays and no gap is left beside it.
    Everything is judged on the neutral body, since both garments are bound to the base mesh and keep their
    places on any other.
    """
    surface = upper.fit(neutral)
    triangles = upper.mesh.base_triangles
    normals = normals_of(surface, triangles)
    used = surface[np.unique(triangles)]
    low, high = used.min(axis=0) - reach, used.max(axis=0) + reach
    on_edge = _edge_vertices(triangles, len(surface))
    top = float(used[:, 1].max())

    def under(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Which points are under the upper garment, and which are at its open edge."""
        covered = np.zeros(len(points), dtype=bool)
        # Above the highest point of the garment there is nothing to be under, whether or not it has a rim.
        edge = points[:, 1] > top
        near = np.all((points >= low) & (points <= high), axis=1)
        if near.any():
            chosen, weights = closest_triangles(points[near], surface, triangles)
            corners = triangles[chosen]
            touch = (surface[corners] * weights[:, :, None]).sum(axis=1)
            direction = (normals[corners] * weights[:, :, None]).sum(axis=1)
            direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-12)
            offset = points[near] - touch
            outside = (offset * direction).sum(axis=1)
            close = np.linalg.norm(offset, axis=1) < reach
            # A point whose nearest place is the edge of the garment (a hem) is past the garment, not under it.
            held = weights > 1e-6
            at_edge = (held.sum(axis=1) < 3) & (on_edge[corners] | ~held).all(axis=1)
            # Behind the cloth the way to it is across the cloth; below a hem it is mostly up.
            across = np.hypot(offset[:, 0], offset[:, 2])
            beyond = np.abs(offset[:, 1]) > 0.02 + 1.2 * across
            above = points[near][:, 1] > top
            covered[near] = close & (outside < tolerance) & ~at_edge & ~beyond & ~above
            past = beyond | past_the_edge(surface, corners, held, offset, direction)
            edge[near] |= close & at_edge & past
        return covered, edge

    fitted = lower.fit(neutral)
    corners_of = lower.mesh.source[lower.mesh.triangles]
    covered_points, edge_points = under(fitted)
    middle_covered, _ = under(fitted[corners_of].mean(axis=1))
    corner_covered = covered_points[corners_of].sum(axis=1) >= 2
    return (corner_covered | middle_covered) & ~edge_points[corners_of].any(axis=1)


def _cone(normals: np.ndarray, degrees: float) -> list[np.ndarray]:
    """Unit directions for each normal: the normal itself and four leaning ``degrees`` away from it."""
    helper = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]])
    first = np.cross(normals, helper)
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second = np.cross(normals, first)
    lean = np.tan(np.radians(degrees))
    slants = [normals] + [normals + sign * lean * t for t in (first, second) for sign in (-1.0, 1.0)]
    return [slant / np.linalg.norm(slant, axis=1, keepdims=True) for slant in slants]


def _triangles_inside(covered: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """The triangles all of whose corners are covered and whose corners' neighbours are covered too.

    A ring of vertices stays uncovered at the edge of the covered area, so no slit opens between cloth and
    skin where the edge is seen from the side.
    """
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    exposed = np.zeros(len(covered), dtype=bool)
    exposed[edges[:, 0]] |= ~covered[edges[:, 1]]
    exposed[edges[:, 1]] |= ~covered[edges[:, 0]]
    return (covered & ~exposed)[triangles].all(axis=1)


def covered_skin(
    body: Garment, uppers: list[Garment], neutral: np.ndarray, listed: np.ndarray | None = None
) -> np.ndarray:
    """A mask over ``body.mesh.triangles``: True where the skin is under cloth that is there.

    Skin the cloth lies against, or has come through, fights it for the same pixels in every pose. It is
    hidden when a ray from each corner of the triangle leaves through one of the ``uppers`` within
    ``SKIN_REACH`` (or the cloth is no more than ``SKIN_SUNK`` behind the skin), along the skin's normal and
    along four directions ``SKIN_CONE`` degrees from it. Skin that a garment lists as hidden (``listed``, a
    mask over the same triangles) is hidden, as well, where the cloth is straight in front of it within
    ``LISTED_REACH``: a boot lists the foot it encloses, a robe the body under it. Skin with no cloth in front
    of it (a neck below a hood, a wrist beyond a cuff) is drawn whatever a garment lists, and so is skin
    under a loose garment that nothing lies against.
    """
    surface = body.fit(neutral)
    triangles = body.mesh.base_triangles
    normals = vertex_normals(surface, triangles)
    used = np.unique(triangles)
    slants = _cone(normals, SKIN_CONE)
    against = np.zeros(len(surface), dtype=bool)
    in_front = np.zeros(len(surface), dtype=bool)
    wanted = listed is not None and bool(listed.any())
    for upper in uppers:
        cloth, cloth_triangles = upper.fit(neutral), upper.mesh.base_triangles
        pending = used[~against[used]]
        covered = np.ones(len(pending), dtype=bool)
        for slant in slants:
            covered &= blocked(
                surface[pending], slant[pending], cloth, cloth_triangles, SKIN_REACH, SKIN_SUNK
            )
        against[pending] = covered
        if wanted:
            pending = used[~in_front[used]]
            in_front[pending] = blocked(
                surface[pending], normals[pending], cloth, cloth_triangles, LISTED_REACH, SKIN_SUNK
            )
    hidden = _triangles_inside(against, triangles)
    if wanted:
        hidden |= listed & _triangles_inside(in_front, triangles)
    return hidden


def _widen(array: np.ndarray, width: int) -> np.ndarray:
    """``array`` with zero columns added on the right up to ``width``."""
    return np.pad(array, ((0, 0), (0, width - array.shape[1])))


def _cut_edges(triangles: np.ndarray, hidden: np.ndarray, vertices: int) -> np.ndarray:
    """The edges between a kept triangle and a hidden one, as (a, b) in the kept triangle's winding."""
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    owner = np.tile(np.arange(len(triangles)), 3)
    code = edges.min(axis=1) * vertices + edges.max(axis=1)
    order = np.argsort(code, kind='stable')
    sorted_code = code[order]
    first = np.flatnonzero(sorted_code[1:] == sorted_code[:-1])
    # An edge shared by exactly two triangles: its code appears twice, and not a third time.
    pair = first[(first == 0) | (sorted_code[np.maximum(first - 1, 0)] != sorted_code[first])]
    pair = pair[
        (pair + 2 >= len(sorted_code))
        | (sorted_code[np.minimum(pair + 2, len(sorted_code) - 1)] != sorted_code[pair])
    ]
    one, other = order[pair], order[pair + 1]
    cut = hidden[owner[one]] != hidden[owner[other]]
    one, other = one[cut], other[cut]
    kept_edge = np.where(hidden[owner[one]][:, None], edges[other], edges[one])
    return kept_edge


def _open_edges(garment: Garment, neutral: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ends of each open-edge segment of the garment on the neutral body: (segments, 3) starts and ends."""
    fitted = garment.fit(neutral)
    triangles = garment.mesh.base_triangles
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    open_pairs = pairs[counts == 1]
    return fitted[open_pairs[:, 0]], fitted[open_pairs[:, 1]]


def _nearest_on_segments(
    points: np.ndarray, starts: np.ndarray, ends: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """For each point, its distance to the nearest of the segments and the nearest place on it."""
    along = ends - starts
    length = np.maximum(np.einsum('ij,ij->i', along, along), 1e-12)
    best = np.full(len(points), np.inf)
    place = points.copy()
    for first in range(0, len(points), 512):
        chunk = points[first : first + 512]
        fraction = np.clip(
            np.einsum('pij,ij->pi', chunk[:, None, :] - starts[None, :, :], along) / length, 0.0, 1.0
        )
        near = starts[None, :, :] + fraction[:, :, None] * along[None, :, :]
        distance = np.linalg.norm(near - chunk[:, None, :], axis=2)
        pick = distance.argmin(axis=1)
        rows = np.arange(len(chunk))
        best[first : first + 512] = distance[rows, pick]
        place[first : first + 512] = near[rows, pick]
    return best, place


def _stitch_points(
    points: np.ndarray, uppers: list[Garment], body: Garment, neutral: np.ndarray
) -> np.ndarray:
    """Where each trimmed-edge point is stitched to: the nearest open edge of the uppers, else the skin."""
    surface = body.fit(neutral)
    chosen, weights = closest_triangles(points, surface, body.mesh.base_triangles)
    target = (surface[body.mesh.base_triangles[chosen]] * weights[:, :, None]).sum(axis=1)
    best = np.full(len(points), STITCH)
    for upper in uppers:
        starts, ends = _open_edges(upper, neutral)
        if not len(starts):
            continue
        distance, place = _nearest_on_segments(points, starts, ends)
        closer = distance < best
        target[closer] = place[closer]
        best[closer] = distance[closer]
    return target


def _bridge(
    lower: Garment, hidden: np.ndarray, uppers: list[Garment], body: Garment, neutral: np.ndarray
) -> Garment:
    """``lower`` without its hidden triangles, and a strip of cloth from each new edge to what it goes under.

    Every edge the trimming left (where a kept triangle met a hidden one) gets a second row of vertices on the
    nearest open edge of the ``uppers`` (the rim of a boot, the front of a vest, the foot of a hood) where one
    is within ``STITCH`` of it, and on the body's surface otherwise. The strip between the two rows keeps the
    surface solid from the cloth that is left to the cloth over it, with no gap to see the body through.
    """
    mesh = lower.mesh
    edges = _cut_edges(mesh.base_triangles, hidden, len(lower.anchors))
    if not len(edges):
        return keep_triangles(lower, ~hidden)
    cut = np.unique(edges)
    kept_gl = mesh.triangles[~hidden].ravel()
    kept_local = mesh.source[kept_gl]
    local_of, first_at = np.unique(kept_local, return_index=True)
    gl_of = dict(zip(local_of.tolist(), kept_gl[first_at].tolist(), strict=True))
    fitted = lower.fit(neutral)
    target = _stitch_points(fitted[cut], uppers, body, neutral)
    anchors, bound_weights, offsets = bind_points(body, neutral, target)
    width = max(lower.anchors.shape[1], anchors.shape[1])
    count, gl_count = len(lower.anchors), len(mesh.source)
    new_local = {int(c): count + i for i, c in enumerate(cut)}
    new_gl = {int(c): gl_count + i for i, c in enumerate(cut)}
    top_gl = np.array([gl_of[int(c)] for c in cut])
    a, b = edges[:, 0], edges[:, 1]
    ta, tb = np.array([gl_of[int(v)] for v in a]), np.array([gl_of[int(v)] for v in b])
    ba, bb = np.array([new_gl[int(v)] for v in a]), np.array([new_gl[int(v)] for v in b])
    na, nb = np.array([new_local[int(v)] for v in a]), np.array([new_local[int(v)] for v in b])
    triangles = np.concatenate([np.column_stack([tb, ta, ba]), np.column_stack([tb, ba, bb])])
    base = np.concatenate([np.column_stack([b, a, na]), np.column_stack([b, na, nb])])
    extended = replace(
        lower,
        anchors=np.concatenate([_widen(lower.anchors, width), _widen(anchors, width)]),
        weights=np.concatenate([_widen(lower.weights, width), _widen(bound_weights, width)]),
        offsets=np.concatenate([lower.offsets, offsets]),
        mesh=GroupMesh(
            mesh.name,
            np.concatenate([mesh.source, count + np.arange(len(cut))]),
            np.concatenate([mesh.texcoords, mesh.texcoords[top_gl]]),
            np.concatenate([mesh.triangles, triangles.astype(np.uint32)]),
            np.concatenate([mesh.base_triangles, base]),
        ),
    )
    return keep_triangles(extended, np.concatenate([~hidden, np.ones(len(triangles), dtype=bool)]))


def trimmed_under(
    lower: Garment,
    uppers: list[Garment],
    neutral: np.ndarray,
    body: Garment | None = None,
) -> Garment:
    """``lower`` without the triangles any of the ``uppers`` covers; ``lower`` itself if none are.

    With ``body`` (the body as a garment bound to itself) each new edge is stitched to the open edge of the
    garment that covers it, or to the skin: what is tucked into a boot or under a vest runs into it as one
    surface, with no gap behind.
    """
    hidden = np.zeros(len(lower.mesh.triangles), dtype=bool)
    for upper in uppers:
        hidden |= covered_triangles(lower, upper, neutral)
    if not hidden.any():
        return lower
    trimmed = (
        keep_triangles(lower, ~hidden) if body is None else _bridge(lower, hidden, uppers, body, neutral)
    )
    return replace(trimmed, ceiling=lower.ceiling)
