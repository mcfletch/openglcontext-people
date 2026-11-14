"""Cloth pushed out of the body where the body would otherwise show through it.

A garment of a few thousand triangles has triangles several centimetres across, and a body vertex can lie outside such a triangle although the
garment's vertices are all clear of the body.  ``clear_body`` finds those body vertices and moves the vertices of the cloth triangle over each one
out along the body's normal until it stands ``clearance`` above it.
"""

from __future__ import annotations

import numpy as np
import surface
from scipy.spatial import cKDTree

LIMBS = (
    ('upperarm', 'arm'),
    ('lowerarm', 'arm'),
    ('shoulder', 'arm'),
    ('upperleg', 'leg'),
    ('lowerleg', 'leg'),
    ('hand', 'hand'),
    ('thumb', 'hand'),
    ('index', 'hand'),
    ('middle', 'hand'),
    ('ring', 'hand'),
    ('little', 'hand'),
    ('foot', 'foot'),
    ('toe', 'foot'),
    ('head', 'head'),
    ('neck', 'head'),
    ('jaw', 'head'),
    ('eye', 'head'),
    ('tongue', 'head'),
)


def segment_groups(names, bones, weights) -> np.ndarray:
    """An integer per body vertex for the arm, leg or trunk, on its left or right side, that the vertex's heaviest bone belongs to; -1 for the head, hands and feet, which collars, cuffs and shoes stand off."""

    def label(name: str) -> str:
        lower = name.lower()
        side = 'left' if lower.startswith('left') else 'right' if lower.startswith('right') else ''
        return side + next((group for key, group in LIMBS if key in lower), 'trunk')

    labels = [label(n) for n in names]
    ids = {name: i for i, name in enumerate(sorted(set(labels)))}
    for name in ids:
        if name.endswith(('head', 'hand', 'foot')):
            ids[name] = -1
    heaviest = np.take_along_axis(np.asarray(bones), np.asarray(weights).argmax(1)[:, None], 1)[:, 0]
    return np.array([ids[labels[b]] for b in heaviest])


def surface_samples(P, T, spacing: float, most: int = 40):
    """Points over the triangles no further than ``spacing`` apart: (points, the triangle each lies in, its barycentric coordinates)."""
    edges = np.linalg.norm(P[T] - P[np.roll(T, 1, axis=1)], axis=2).max(1)
    cuts = np.clip(np.ceil(edges / spacing).astype(int), 1, most)
    points, owner, bary = [], [], []
    for n in np.unique(cuts):
        grid = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n
        triangles = np.nonzero(cuts == n)[0]
        points.append(np.einsum('kc,tcd->tkd', grid, P[T[triangles]]).reshape(-1, 3))
        owner.append(np.repeat(triangles, len(grid)))
        bary.append(np.tile(grid, (len(triangles), 1)))
    return np.concatenate(points), np.concatenate(owner), np.concatenate(bary)


def clear_body(
    P,
    T,
    body_pos,
    body_nrm,
    body_group,
    clearance: float = 0.008,
    reach: float = 0.15,
    aligned: float = 0.5,
    spacing: float = 0.012,
    rounds: int = 6,
    smooth: int = 3,
    most: float = 0.08,
    limit: float = 0.12,
):
    """``P`` with the vertices moved out where body vertices lie outside the cloth.

    A body vertex shows through when the nearest point of the cloth, within ``reach``, lies behind it along its normal (the vector from the cloth
    point to the vertex is within ``aligned`` of its normal's direction) and the cloth triangle belongs to the same part of the body: some vertex of
    the triangle is nearest a body vertex of the same ``body_group``, so that an arm beside the torso does not push the torso's cloth outward.
    The vertices of that triangle move along the vertex's normal until they stand ``clearance`` above it, no more than ``most`` in one round, and
    the displacement spreads to their neighbours.  No vertex ends further than ``limit`` from where it began.  A body vertex whose group is -1 (see ``segment_groups``) never pushes.  Vertices that a texture seam splits at one place move as one.
    """
    P = np.asarray(P, float)
    key = np.round(P / 1e-5).astype(np.int64)
    _, group = np.unique(key, axis=0, return_inverse=True)
    group = group.ravel()
    Pg = np.zeros((group.max() + 1, 3))
    Pg[group] = P
    start = Pg.copy()
    Tg = group[T]
    n = len(Pg)
    owner_group = np.asarray(body_group)[cKDTree(body_pos).query(Pg)[1]]
    A = surface.adjacency(Tg, n)
    degree = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]
    for _ in range(rounds):
        samples, owner, bary = surface_samples(Pg, Tg, spacing)
        distance, nearest = cKDTree(samples).query(body_pos, distance_upper_bound=reach)
        near = np.nonzero(np.isfinite(distance))[0]
        if not len(near):
            break
        sample = nearest[near]
        away = body_pos[near] - samples[sample]
        depth = (away * body_nrm[near]).sum(1)
        shows = (
            (np.asarray(body_group)[near] >= 0)
            & (depth > 0)
            & (depth > aligned * np.maximum(distance[near], 1e-9))
            & (owner_group[Tg[owner[sample]]] == np.asarray(body_group)[near][:, None]).any(1)
        )
        if not shows.any():
            break
        body = near[shows]
        corners = Tg[owner[sample[shows]]]
        share = np.minimum(1.0, bary[sample[shows]] / 0.34)
        amount = (depth[shows] + clearance)[:, None] * share
        vertices = corners.ravel()
        vectors = (amount[:, :, None] * body_nrm[body][:, None, :]).reshape(-1, 3)
        order = np.argsort(np.linalg.norm(vectors, axis=1))
        move = np.zeros((n, 3))
        move[vertices[order]] = vectors[order]
        pushed = np.zeros(n, bool)
        pushed[vertices] = True
        for _ in range(smooth):
            move = np.where(pushed[:, None], move, 0.7 * (A @ move) / degree + 0.3 * move)
        length = np.linalg.norm(move, axis=1, keepdims=True)
        Pg = Pg + move * np.minimum(1.0, most / np.maximum(length, 1e-12))
        out = Pg - start
        Pg = start + out * np.minimum(
            1.0, limit / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)
        )
    return Pg[group]
