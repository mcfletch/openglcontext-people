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
from .tailoring import bind_points, closest_triangles, keep_triangles, rim_height

__all__ = ['BRIDGE_DROP', 'REACH', 'TOLERANCE', 'covered_triangles', 'trimmed_under']

#: How far outside the upper surface cloth can stand and still be tucked under it, in metres. Cloth cut for a
#: body stands a few millimetres to several centimetres off the skin (a flared leg more), and everything
#: below the upper garment's rim that close to it is inside it or fighting it. Cloth standing further out
#: than this, a very wide leg, hangs over the upper garment.
TOLERANCE = 0.06
#: How far from the upper surface a point can be and be under it, in metres.
REACH = 0.08
#: How far below a trimmed edge the bridge to the skin reaches, in metres.
BRIDGE_DROP = 0.03


def _edge_vertices(triangles: np.ndarray, vertices: int) -> np.ndarray:
    """A mask over vertex numbers: True for the vertices on an open edge of the triangles."""
    edges = np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), axis=1
    )
    pairs, counts = np.unique(edges, axis=0, return_counts=True)
    on_edge = np.zeros(vertices, dtype=bool)
    on_edge[np.unique(pairs[counts == 1])] = True
    return on_edge


def covered_triangles(
    lower: Garment, upper: Garment, neutral: np.ndarray, tolerance: float = TOLERANCE, reach: float = REACH
) -> np.ndarray:
    """A mask over ``lower.mesh.triangles``: True where the triangle is under or against ``upper``.

    A point is covered when it is within ``reach`` of the upper garment's surface and no more than
    ``tolerance`` outside it, and below the upper garment's rim: the cloth is tucked in, with a clean
    edge along the rim. A triangle is covered when two of its
    corners are, or its middle is, and it does not reach above the rim. Everything is judged on the neutral body, since both garments are
    bound to the base mesh and keep their places on any other.
    """
    surface = upper.fit(neutral)
    triangles = upper.mesh.base_triangles
    normals = normals_of(surface, triangles)
    used = surface[np.unique(triangles)]
    low, high = used.min(axis=0) - reach, used.max(axis=0) + reach
    ceiling = upper.ceiling if upper.ceiling is not None else rim_height(upper, neutral)
    on_edge = _edge_vertices(triangles, len(surface))

    def under(points: np.ndarray) -> np.ndarray:
        """Which points are under the upper garment."""
        covered = np.zeros(len(points), dtype=bool)
        near = np.all((points >= low) & (points <= high), axis=1) & (points[:, 1] < ceiling)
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
            covered[near] = close & (outside < tolerance) & ~at_edge & ~beyond
        return covered

    fitted = lower.fit(neutral)
    corners_of = lower.mesh.source[lower.mesh.triangles]
    covered_points = under(fitted)
    middle_covered = under(fitted[corners_of].mean(axis=1))
    corner_covered = covered_points[corners_of].sum(axis=1) >= 2
    reaches_above = fitted[corners_of][:, :, 1].max(axis=1) > ceiling
    return (corner_covered | middle_covered) & ~reaches_above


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


def _bridge(lower: Garment, hidden: np.ndarray, body: Garment, neutral: np.ndarray, drop: float) -> Garment:
    """``lower`` without its hidden triangles, and a strip of cloth from each new edge down to the body.

    Every edge the trimming left (where a kept triangle met a hidden one) gets a second row of vertices
    ``drop`` metres below it, put on the body's surface, so the cloth runs into whatever it is tucked
    into with no gap between it and the skin.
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
    surface = body.fit(neutral)
    probe = fitted[cut] - np.array([0.0, drop, 0.0])
    chosen, weights = closest_triangles(probe, surface, body.mesh.base_triangles)
    on_skin = (surface[body.mesh.base_triangles[chosen]] * weights[:, :, None]).sum(axis=1)
    anchors, bound_weights, offsets = bind_points(body, neutral, on_skin)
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
    drop: float = BRIDGE_DROP,
) -> Garment:
    """``lower`` without the triangles any of the ``uppers`` covers; ``lower`` itself if none are.

    With ``body`` (the body as a garment bound to itself) the new edge is bridged to the skin ``drop``
    metres below it: what is tucked into a boot or a waistband runs into it, with no gap behind.
    """
    hidden = np.zeros(len(lower.mesh.triangles), dtype=bool)
    for upper in uppers:
        hidden |= covered_triangles(lower, upper, neutral)
    if not hidden.any():
        return lower
    trimmed = keep_triangles(lower, ~hidden) if body is None else _bridge(lower, hidden, body, neutral, drop)
    return replace(trimmed, ceiling=lower.ceiling)
