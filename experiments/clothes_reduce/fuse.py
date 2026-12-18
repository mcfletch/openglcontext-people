"""Fusing a garment to the body it is worn on, in the body's rest pose.

The garment is an open shell wound outward; the body a closed surface. A face of one is hidden when the other surface is in
front of it, so hidden faces are the body's under the cloth and the cloth's inside the body.
"""
from __future__ import annotations

import numpy as np
from openglcontext_people.layering import vertex_normals
from openglcontext_people.tailoring import closest_triangles


class Surface:
    """A triangle mesh wound outward, asked where its nearest point to a position is and which side of it the position is on."""

    def __init__(self, positions: np.ndarray, triangles: np.ndarray) -> None:
        self.positions = np.asarray(positions, float); self.triangles = np.asarray(triangles, np.int64)
        self.normals = vertex_normals(self.positions, self.triangles)

    def nearest(self, points: np.ndarray, near: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(triangle, barycentric weights, nearest point) for each of ``points``."""
        chosen, weights = closest_triangles(points, self.positions, self.triangles, near=near)
        corners = self.triangles[chosen]
        return chosen, weights, (self.positions[corners] * weights[:, :, None]).sum(1)

    def signed(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(signed distance, nearest point): positive outside, along the normal blended from the corners of the nearest triangle."""
        chosen, weights, touch = self.nearest(points)
        n = (self.normals[self.triangles[chosen]] * weights[:, :, None]).sum(1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        return ((points - touch) * n).sum(1), touch


def pieces(positions: np.ndarray, triangles: np.ndarray, tolerance: float = 1e-5) -> np.ndarray:
    """The connected piece each triangle belongs to, joining triangles whose corners coincide (texture seams split vertices)."""
    key = np.round(positions / tolerance).astype(np.int64)
    _, welded = np.unique(key, axis=0, return_inverse=True); welded = welded.ravel(); corners = welded[triangles]
    parent = np.arange(welded.max() + 1)
    def find(a: int) -> int:
        while parent[a] != a: parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for a, b, c in corners:
        ra = find(a); parent[find(b)] = ra; parent[find(c)] = ra
    root = np.array([find(a) for a in corners[:, 0]]); _, label = np.unique(root, return_inverse=True); return label.ravel()


def orient_pieces(positions: np.ndarray, triangles: np.ndarray, body: Surface, reach: float = 0.03) -> tuple[np.ndarray, int]:
    """``triangles`` with every connected piece wound so most of its faces near the body point away from it; returns them and how many were turned.

    A piece is wound consistently by whatever made it, so it is turned whole or not at all: turning faces one at a time against
    the nearest body vertex breaks the winding wherever the cloth is not parallel to the body.  A piece with no face within
    ``reach`` of the body is judged on all of its faces.
    """
    triangles = np.asarray(triangles).copy(); corners = positions[triangles]
    face = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]); face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-12)
    distance, touch = body.signed(corners.mean(1)); chosen, weights, _ = body.nearest(corners.mean(1))
    n = (body.normals[body.triangles[chosen]] * weights[:, :, None]).sum(1)
    agree = (face * n).sum(1); label = pieces(positions, triangles); turned = 0
    for piece in np.unique(label):
        mine = label == piece; near = mine & (np.abs(distance) < reach); judged = near if near.any() else mine
        if agree[judged].mean() < 0:
            triangles[mine] = triangles[mine][:, [0, 2, 1]]; turned += int(mine.sum())
    return triangles, turned


def covered_by(body: Surface, cloth: Surface, reach: float = 0.08, sunk: float = 0.04, cone: float = 40.0) -> np.ndarray:
    """A mask over the body's triangles: True where the cloth is in front of the skin.

    A body vertex is covered when a ray along its normal and each of four directions ``cone`` degrees from it leaves through the
    cloth within ``reach`` ahead of it or ``sunk`` behind it (skin that has come through the cloth).  A triangle is hidden when all of its
    corners and their neighbours are covered, so a ring of skin stays at the edge of the covered area and no slit opens beside the cloth.
    """
    from openglcontext_people.layering import _cone, _triangles_inside
    from openglcontext_people.rays import blocked
    used = np.unique(body.triangles); covered = np.ones(len(used), bool); slants = _cone(body.normals, cone)
    for slant in slants:
        covered &= blocked(body.positions[used], slant[used], cloth.positions, cloth.triangles, reach, sunk)
    against = np.zeros(len(body.positions), bool); against[used] = covered
    return _triangles_inside(against, body.triangles)
