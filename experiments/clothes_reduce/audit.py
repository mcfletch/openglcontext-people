"""Automatic checks on a garment dressed on a body, in the body's rest pose.

Each check answers one question a person would otherwise ask by looking: does the garment have loose pieces, does anything stand out from the body
that is not a hem, is it wound outward, do the sleeves cover the arms?  A check returns a ``Finding`` with its measured value, its limit and
whether it passes, so a batch of figures can be summarised and the failing ones set aside.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import fuse
import sleeves


@dataclass
class Finding:
    name: str
    value: float
    limit: float
    ok: bool
    note: str = ''

    def __str__(self) -> str:
        return '%-4s %-22s %8.3f (limit %.3f)  %s' % ('ok' if self.ok else 'FAIL', self.name, self.value, self.limit, self.note)


def loose_pieces(P: np.ndarray, T: np.ndarray, smallest: int = 12, limit: float = 0.02) -> Finding:
    """The share of the garment's triangles that are in connected pieces of fewer than ``smallest`` triangles."""
    label = fuse.pieces(P, T); sizes = np.bincount(label); small = sizes[sizes < smallest]
    return Finding('loose pieces', float(small.sum() / len(T)), limit, small.sum() / len(T) <= limit, '%d pieces, %d triangles' % (len(small), small.sum()))


def protrusions(body: fuse.Surface, P: np.ndarray, T: np.ndarray, reach: float = 0.15, beyond: float = 0.25, smallest: int = 15, limit: float = 0.0) -> Finding:
    """Triangles in clusters of fewer than ``smallest`` that stand further than ``reach`` from the body and include some further than ``beyond``: a flap or shard sticking out.

    The hem of a long robe stands 15 to 20 cm off the legs, so a small cluster that stays within ``beyond`` is cloth, not a shard; a large
    cluster further out is a feature of the garment, a pouch or a cape.
    """
    centre = P[T].mean(1); distance, _ = body.signed(centre); far = np.nonzero(distance > reach)[0]
    if not len(far): return Finding('protruding scraps', 0.0, limit, True)
    label = fuse.pieces(P, T[far]); sizes = np.bincount(label); farthest = np.zeros(len(sizes)); np.maximum.at(farthest, label, distance[far])
    shards = (sizes < smallest) & (farthest > beyond); scraps = int(sizes[shards].sum())
    return Finding('protruding scraps', float(scraps), limit, scraps <= limit, '%d clusters of fewer than %d triangles reaching more than %.2f m out' % (shards.sum(), smallest, beyond))


def far_cloth(body: fuse.Surface, P: np.ndarray, limit: float = 0.30) -> Finding:
    """The share of the garment's vertices further than ``limit`` metres from the body: cloth moved with the wrong bone, whole pieces of it, where ``stretched`` sees long triangles and ``protrusions`` small clusters."""
    from scipy.spatial import cKDTree
    far = int((cKDTree(body.positions).query(P)[0] > limit).sum())
    return Finding('far cloth', far / len(P), 0.0, far == 0, '%d vertices more than %.2f m from the body' % (far, limit))


def stretched(P: np.ndarray, T: np.ndarray, longest: float = 0.5, limit: float = 0.0) -> Finding:
    """The number of triangles with an edge longer than ``longest`` metres (the ``audit`` function gives one and a half times the scan's longest edge): a vertex thrown far from the rest of the cloth by a bad binding."""
    edge = np.linalg.norm(P[T] - P[np.roll(T, 1, axis=1)], axis=2).max(1); count = int((edge > longest).sum())
    return Finding('stretched triangles', float(count), limit, count <= limit, 'longest edge %.2f m' % float(edge.max()))


def _facing(body: fuse.Surface, P: np.ndarray, T: np.ndarray, reach: float = 0.03):
    """(near, dot): the triangles within ``reach`` of the body, and how far each one's normal points along the body's outward normal there."""
    c = P[T]; n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    centre = c.mean(1); distance, touch = body.signed(centre); near = np.abs(distance) < reach
    if not near.any(): return near, np.zeros(0)
    chosen, weights, _ = body.nearest(centre[near]); outward = (body.normals[body.triangles[chosen]] * weights[:, :, None]).sum(1)
    return near, (n[near] * outward).sum(1)


def winding(body: fuse.Surface, P: np.ndarray, T: np.ndarray, limit: float = 0.0) -> Finding:
    """The share of the garment's triangles in connected pieces wound toward the body: a piece is wound as one, so a piece whose near faces mostly point inward is turned inside out."""
    near, dot = _facing(body, P, T)
    if not near.any(): return Finding('winding', 0.0, limit, True, 'nothing near the body')
    label = fuse.pieces(P, T); mine = label[near]; flipped = 0
    for piece in np.unique(mine):
        if dot[mine == piece].mean() < 0: flipped += int((label == piece).sum())
    return Finding('winding', flipped / len(T), limit, flipped / len(T) <= limit, '%d triangles in pieces wound toward the body' % flipped)


def inner_lips(body: fuse.Surface, P: np.ndarray, T: np.ndarray, limit: float = 0.35) -> Finding:
    """The share of the triangles near the body (within 3 cm) that face it: the underside of a hem, belt or collar, which the garment's thickness leaves behind."""
    near, dot = _facing(body, P, T)
    inward = float((dot < 0).mean()) if len(dot) else 0.0
    return Finding('inner lips', inward, limit, inward <= limit, 'share of near triangles facing the body')


def sleeve_coverage(P: np.ndarray, uv: np.ndarray, size: int, arms: dict[int, np.ndarray], limit: float = 0.6, expected: dict[int, float] | None = None) -> list[Finding]:
    """For each rebuilt sleeve: its length as a share of the arm's, or of the length the scan's sleeve has in metres (``expected``, by side) where that is shorter, and the share of the arm's vertices along it that are inside it."""
    found = []
    for sg, (centres, radius) in sleeves.tube_axes(P, uv, size).items():
        arm = arms[sg]; line = centres[-1] - centres[0]; length = float(np.linalg.norm(line)); axis = line / max(length, 1e-9)
        reach = float(np.ptp(arm @ axis)); share = length / max(min(reach, (expected or {}).get(sg, reach)), 1e-9)
        best = np.full(len(arm), np.inf); along = np.zeros(len(arm)); start = 0.0
        for a, b in zip(centres[:-1], centres[1:]):                              # distance to the tube's own axis, which bends with the arm
            span = float(np.linalg.norm(b - a)); t = np.clip(((arm - a) @ (b - a)) / max((b - a) @ (b - a), 1e-12), 0, 1)
            d = np.linalg.norm(arm - (a + t[:, None] * (b - a)), axis=1); closer = d < best; best[closer] = d[closer]; along[closer] = start + t[closer] * span; start += span
        within = (along > 0.02 * length) & (along < 0.98 * length); inside = float((best[within] < radius).mean()) if within.any() else 0.0
        found.append(Finding('sleeve %+d length' % sg, share, limit, share >= limit, 'tube %.2f m, arm %.2f m' % (length, reach)))
        found.append(Finding('sleeve %+d encloses arm' % sg, inside, 0.95, inside >= 0.95))
    return found


def audit(body: fuse.Surface, P: np.ndarray, T: np.ndarray, uv: np.ndarray | None = None, size: int = 0, arms: dict | None = None, expected: dict | None = None, scan_edge: float | None = None) -> list[Finding]:
    """Every check on the garment (P, T) worn on ``body``; the sleeve checks need its ``uv`` (v down), the atlas ``size`` and the body's ``arms`` by side; ``expected`` is the length in metres of the scan's sleeve by side and ``scan_edge`` the longest edge of the scan's triangles in metres."""
    findings = [loose_pieces(P, T), protrusions(body, P, T), stretched(P, T, 0.5 if scan_edge is None else max(0.5, 1.5 * scan_edge)), far_cloth(body, P), winding(body, P, T), inner_lips(body, P, T)]
    if uv is not None and arms is not None: findings += sleeve_coverage(P, uv, size, arms, expected=expected)
    return findings


def report(findings: list[Finding]) -> bool:
    """Print the findings; True when every one passes."""
    for f in findings: print(f)
    return all(f.ok for f in findings)
