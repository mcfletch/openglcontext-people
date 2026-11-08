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

from .bodyshape import normals_of
from .clothing import Garment
from .tailoring import closest_triangles, keep_triangles, rim_height

__all__ = ['REACH', 'TOLERANCE', 'covered_triangles', 'trimmed_under']

#: How far outside the upper surface a point is still treated as against it, in metres. Cloth cut for a
#: body stands a few millimetres to a centimetre off the skin, and a boot is as close to the skin, so
#: cloth this close to a boot is inside it or fighting it.
TOLERANCE = 0.012
#: How far from the upper surface a point can be and be under it, in metres: a leg is not wider than this
#: from its covering to its middle.
REACH = 0.03


def covered_triangles(
    lower: Garment, upper: Garment, neutral: np.ndarray, tolerance: float = TOLERANCE, reach: float = REACH
) -> np.ndarray:
    """A mask over ``lower.mesh.triangles``: True where the triangle is under or against ``upper``.

    A point is covered when it is within ``reach`` of the upper garment's surface and no more than
    ``tolerance`` outside it, and below the upper garment's rim. A triangle is covered when two of its
    corners are, or its middle is. Everything is judged on the neutral body, since both garments are
    bound to the base mesh and keep their places on any other.
    """
    surface = upper.fit(neutral)
    triangles = upper.mesh.base_triangles
    normals = normals_of(surface, triangles)
    used = surface[np.unique(triangles)]
    low, high = used.min(axis=0) - reach, used.max(axis=0) + reach
    ceiling = upper.ceiling if upper.ceiling is not None else rim_height(upper, neutral)

    def under(points: np.ndarray) -> np.ndarray:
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
            covered[near] = (np.linalg.norm(offset, axis=1) < reach) & (outside < tolerance)
        return covered

    fitted = lower.fit(neutral)
    corners_of = lower.mesh.source[lower.mesh.triangles]
    corner_covered = under(fitted)[corners_of].sum(axis=1) >= 2
    return corner_covered | under(fitted[corners_of].mean(axis=1))


def trimmed_under(lower: Garment, uppers: list[Garment], neutral: np.ndarray) -> Garment:
    """``lower`` without the triangles any of the ``uppers`` covers; ``lower`` itself if none are."""
    hidden = np.zeros(len(lower.mesh.triangles), dtype=bool)
    for upper in uppers:
        hidden |= covered_triangles(lower, upper, neutral)
    if not hidden.any():
        return lower
    return replace(keep_triangles(lower, ~hidden), ceiling=lower.ceiling)
