"""Levels of detail: a triangle budget for a whole figure, shared between its parts and reduced to.

A level is a total number of triangles for everything drawn: body, eyes, hair and clothes together.
``allocate`` shares a total between parts in proportion to a weight (their surface area, so the
triangles are as dense on a boot as on a coat) with a floor for parts too small to share fairly and a
ceiling at what a part already has. ``reduce_garment`` brings one garment to its share with
``opengl_decimate`` and binds the result back to the base mesh through the garment's own surface, so
the reduced garment follows every body the full one does.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from opengl_decimate import SimplifyOptions, simplify

from .bodyshape import GroupMesh
from .clothing import Garment
from .tailoring import bind_points, closest_triangles

__all__ = ['LEVELS', 'allocate', 'reduce_garment', 'scalp_under', 'surface_area']

#: Triangles for a whole figure at each level of detail: the body, eyes, hair and clothes together.
#: Below ``medium`` a figure is a merged proxy or an impostor, not a reduction of the one it stands for.
LEVELS = {'high': 10_000, 'medium': 1_000}


def allocate(
    weights: dict[str, float],
    counts: dict[str, int],
    total: int,
    floors: dict[str, int] | None = None,
) -> dict[str, int]:
    """Triangles for each part: ``total`` shared by ``weights``, no part above its ``counts`` or below its floor.

    A part that would get more than it has keeps what it has, and the surplus is shared by the others in
    the same proportion; a part that would get less than its floor gets the floor, and the others share
    what is left. The shares add up to ``total`` or less.
    """
    floors = floors or {}
    fixed: dict[str, int] = {}
    free = set(weights)
    remaining = total
    while free:
        weight = sum(weights[name] for name in free)
        offer = {name: remaining * weights[name] / weight for name in free}
        high = [name for name in free if offer[name] > counts[name]]
        low = [name for name in free if offer[name] < floors.get(name, 0)]
        if not high and not low:
            break
        # Settle the parts at a limit first, the ones with too much before the ones with too little.
        for name in high or low:
            fixed[name] = counts[name] if high else min(floors[name], counts[name])
            remaining -= fixed[name]
            free.discard(name)
    weight = sum(weights[name] for name in free) or 1.0
    shares = {name: int(remaining * weights[name] / weight) for name in free}
    shares.update(fixed)
    return {name: shares[name] for name in weights}


def surface_area(positions: np.ndarray, triangles: np.ndarray) -> float:
    """The area of a triangle list over ``positions``, in the square units of the positions."""
    corners = positions[triangles]
    return float(
        np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1).sum()
        / 2
    )


def reduce_garment(
    garment: Garment, neutral: np.ndarray, triangles: int, max_error: float | None = None
) -> Garment:
    """The garment brought down to about ``triangles``, bound to the base mesh through the original's surface.

    With ``max_error`` (metres) the reduction stops at that deviation if it comes before ``triangles``, and
    the result has more triangles than asked for: a part made of thin strips (hair) has a count below
    which it falls apart. A garment that has no more than that is returned as it is. Texture seams are left free to move,
    which reaches far lower counts than holding them; the result is checked against the original
    only by its distance, so it is for the distances a level of detail is drawn at.
    """
    mesh = garment.mesh
    if len(mesh.triangles) <= triangles:
        return garment
    fitted = garment.fit(neutral)
    reduced = simplify(
        {'POSITION': fitted[mesh.source].astype(np.float32), 'TEXCOORD_0': mesh.texcoords.astype(np.float32)},
        mesh.triangles.astype(np.uint32).ravel(),
        SimplifyOptions(target_count=int(triangles), target_error=max_error, boundary_weight=2.0),
    )
    positions = np.asarray(reduced.attributes['POSITION'], dtype=np.float64)
    corners = np.asarray(reduced.indices, dtype=np.int64).reshape(-1, 3)
    # Vertices at one place share a garment vertex, so normals run smoothly over a texture seam.
    places, local = np.unique(np.round(positions, 6), axis=0, return_inverse=True)
    local = local.reshape(-1)
    anchors, weights, offsets = bind_points(garment, neutral, places)
    shared = GroupMesh(
        mesh.name,
        local,
        np.asarray(reduced.attributes['TEXCOORD_0'], dtype=np.float32),
        corners.astype(np.uint32),
        local[corners],
    )
    return replace(garment, anchors=anchors, weights=weights, offsets=offsets, mesh=shared)


def scalp_under(hair: Garment, scalp: Garment, neutral: np.ndarray, reach: float = 0.025) -> np.ndarray:
    """A mask over ``scalp.mesh.triangles``: True for the triangles of the body lying under ``hair``.

    ``scalp`` is the body as a garment bound to itself. A triangle is under the hair when two or more of
    its corners are within ``reach`` of the hair mesh. At the lowest level of detail the hair is not
    drawn and this is the part of the skin picture that takes its colour.
    """
    surface = hair.fit(neutral)
    triangles = hair.mesh.base_triangles
    points = scalp.fit(neutral)
    used = np.unique(scalp.mesh.base_triangles)
    nearest = np.full(len(points), np.inf)
    low, high = surface.min(axis=0) - reach, surface.max(axis=0) + reach
    near = used[np.all((points[used] >= low) & (points[used] <= high), axis=1)]
    if len(near):
        chosen, weights = closest_triangles(points[near], surface, triangles)
        touch = (surface[triangles[chosen]] * weights[:, :, None]).sum(axis=1)
        nearest[near] = np.linalg.norm(points[near] - touch, axis=1)
    return (nearest[scalp.mesh.base_triangles] < reach).sum(axis=1) >= 2
