"""Hair made for the head: a scalp cap, ribbon cards for flowing locks and ropes for braids.

The head is measured from the body (``Head``): the radius of the skull in any direction, so a cap and the first
part of every lock lie a fixed distance off it whatever the head's shape. A style (``STYLES``) is a function from
that head to geometry in metres on the neutral body. Every vertex is bound to the scalp where its lock grows from
(``attachment``'s ``hold``), so hair moves with the head, and scales with the body it is worn on.

Cards carry the strands in a picture with an alpha channel; braids are tubes with a plaited pattern. All of it
shares one picture (``atlas``) so a style is one garment.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import numpy.typing as npt
from PIL import Image

from .clothing import Garment
from .tailoring import attachment

__all__ = ['COLOURS', 'STYLES', 'Head', 'atlas', 'build_style', 'rope', 'ribbon']

#: Hair colours, as the colour of the strands in sRGB 0 to 255.
COLOURS: dict[str, tuple[int, int, int]] = {
    'black': (34, 30, 28),
    'brown': (88, 56, 34),
    'blonde': (208, 170, 104),
    'red': (150, 64, 34),
    'grey': (152, 152, 154),
}

#: Where the sections of the picture are along its width, in pixels of 1,024: card locks (four of 160), the plain
#: strands of the cap, the plait, and the tie.
LOCKS, LOCK_WIDTH = 4, 160
CAP_SPAN = (640, 896)
PLAIT_SPAN = (896, 992)
TIE_SPAN = (992, 1024)
#: Metres of braid per plait of the picture's pattern, and how many of them the picture holds along its height.
PLAIT_PERIOD, PLAIT_PERIODS = 0.03, 32

#: How far the cap, and the first part of a lock, stand off the skull, in metres.
CAP_CLEARANCE = 0.010
LOCK_CLEARANCE = 0.014
#: How far hair keeps from the rest of the body as it falls, in metres.
BODY_CLEARANCE = 0.016


# -- the head -----------------------------------------------------------------
@dataclass(frozen=True)
class Head:
    """The head of a body: where its middle is and how far its surface is in each direction.

    Directions are (``theta``, ``phi``): ``theta`` the angle from straight up and ``phi`` the turn from the
    front towards the body's own left (+x).
    """

    centre: np.ndarray
    corners: np.ndarray

    @classmethod
    def of(cls, surface: np.ndarray, triangles: np.ndarray) -> Head:
        """The head of ``surface``, the body's vertices in metres, whose faces are ``triangles``.

        The head is the triangles within a head's height of the top; its middle is at eye level, halfway
        between the front and the back of the cranium.
        """
        top = float(surface[:, 1].max())
        height = top / 7.5
        corners = surface[triangles]
        head = corners[(corners[:, :, 1] > top - height).all(axis=1)]
        eyes = top - 0.52 * height
        cranium = head[head[:, :, 1].mean(axis=1) > eyes].reshape(-1, 3)
        front, back = np.percentile(cranium[:, 2], [3, 97])
        return cls(np.array([0.0, eyes, 0.5 * (front + back)]), head)

    @staticmethod
    def direction(theta: npt.ArrayLike, phi: npt.ArrayLike) -> np.ndarray:
        """Unit vectors for angles ``theta`` and ``phi``."""
        theta, phi = np.broadcast_arrays(np.asarray(theta, float), np.asarray(phi, float))
        return np.stack([np.sin(theta) * np.sin(phi), np.cos(theta), np.sin(theta) * np.cos(phi)], axis=-1)

    def radius(self, directions: np.ndarray) -> np.ndarray:
        """How far the head's surface is from the centre along each of ``directions``: where a ray from the centre leaves it."""
        a, b, c = self.corners[:, 0], self.corners[:, 1], self.corners[:, 2]
        edge1, edge2 = b - a, c - a
        offset = self.centre - a
        flat = np.asarray(directions, dtype=float).reshape(-1, 3)
        out = np.zeros(len(flat))
        for start in range(0, len(flat), 32):
            rays = flat[start : start + 32, None, :]
            p = np.cross(rays, edge2[None, :, :])
            determinant = (edge1[None] * p).sum(axis=2)
            usable = np.abs(determinant) > 1e-12
            inverse = np.where(usable, 1.0 / np.where(usable, determinant, 1.0), 0.0)
            u = (offset[None] * p).sum(axis=2) * inverse
            q = np.cross(offset, edge1)[None, :, :]
            v = (rays * q).sum(axis=2) * inverse
            t = (edge2[None] * q).sum(axis=2) * inverse
            hit = usable & (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4) & (t > 0.0)
            out[start : start + 32] = np.where(hit, t, 0.0).max(axis=1)
        mean = np.linalg.norm(self.corners.reshape(-1, 3) - self.centre, axis=1).mean()
        out[out == 0.0] = mean
        return out.reshape(np.shape(directions)[:-1])

    def point(self, theta: npt.ArrayLike, phi: npt.ArrayLike, clearance: float = 0.0) -> np.ndarray:
        """The points ``clearance`` metres outside the surface in the directions (``theta``, ``phi``)."""
        directions = self.direction(theta, phi)
        return self.centre + directions * (self.radius(directions) + clearance)[..., None]

    @staticmethod
    def hairline(phi: npt.ArrayLike) -> np.ndarray:
        """The ``theta`` where hair stops: the forehead at the front, above the ears at the sides, the nape behind."""
        phi = np.asarray(phi, dtype=float)
        ragged = 0.035 * np.sin(5.0 * phi + 0.7) + 0.02 * np.sin(11.0 * phi)
        return np.radians(90.0) - np.radians(22.0) * np.cos(phi) + ragged


def _smooth(t: np.ndarray) -> np.ndarray:
    return t * t * (3.0 - 2.0 * t)


def pushed_out(points: np.ndarray, body: np.ndarray, clearance: float = BODY_CLEARANCE) -> np.ndarray:
    """``points`` moved away from the nearest vertices of ``body`` until they are ``clearance`` outside them."""
    moved = np.array(points, dtype=float)
    flat = moved.reshape(-1, 3)
    for _ in range(3):
        for start in range(0, len(flat), 256):
            chunk = flat[start : start + 256]
            offsets = chunk[:, None, :] - body[None, :, :]
            distance = np.linalg.norm(offsets, axis=2)
            nearest = distance.argmin(axis=1)
            rows = np.arange(len(chunk))
            gap = distance[rows, nearest]
            away = offsets[rows, nearest] / np.maximum(gap, 1e-9)[:, None]
            flat[start : start + 256] = chunk + away * np.maximum(clearance - gap, 0.0)[:, None]
    return flat.reshape(moved.shape)


# -- geometry -----------------------------------------------------------------
def ribbon(
    path: np.ndarray, widths: np.ndarray, outward: np.ndarray, uv_range: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A flat band along ``path``: positions, triangles and picture coordinates.

    The band is ``widths`` wide at each point and faces ``outward`` (a vector per point). Its picture
    coordinates run from ``uv_range[0]`` to ``uv_range[1]`` across and from 0 at the first point to 1 at the last
    along.
    """
    path = np.asarray(path, float)
    count = len(path)
    tangents = np.gradient(path, axis=0)
    side = np.cross(tangents, outward)
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    left = path - side * (widths[:, None] / 2.0)
    right = path + side * (widths[:, None] / 2.0)
    positions = np.empty((2 * count, 3))
    positions[0::2], positions[1::2] = left, right
    along = np.linspace(0.0, 1.0, count)
    uv = np.empty((2 * count, 2))
    uv[0::2] = np.column_stack([np.full(count, uv_range[0]), along])
    uv[1::2] = np.column_stack([np.full(count, uv_range[1]), along])
    quads = np.arange(count - 1) * 2
    triangles = np.concatenate(
        [np.column_stack([quads, quads + 2, quads + 3]), np.column_stack([quads, quads + 3, quads + 1])]
    )
    return positions, triangles.astype(np.int64), uv


def rope(
    path: np.ndarray, radii: np.ndarray, sides: int = 5, span: tuple[float, float] = PLAIT_SPAN
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A tube along ``path``, ``radii`` wide at each point, with the seam repeated so its picture does not smear.

    Returns positions, triangles and picture coordinates; the picture is the plait's, one period of its
    pattern for ``PLAIT_PERIOD`` metres of rope.
    """
    path = np.asarray(path, float)
    count = len(path)
    tangents = np.gradient(path, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    normal = np.cross(tangents[0], np.eye(3)[np.argmin(np.abs(tangents[0]))])
    normal /= np.linalg.norm(normal)
    angles = np.linspace(0.0, 2.0 * np.pi, sides + 1)
    columns = sides + 1
    positions = np.empty((count * columns, 3))
    for i in range(count):
        if i:
            normal = normal - (normal @ tangents[i]) * tangents[i]
            normal /= np.maximum(np.linalg.norm(normal), 1e-12)
        binormal = np.cross(tangents[i], normal)
        ring = np.cos(angles)[:, None] * normal + np.sin(angles)[:, None] * binormal
        positions[i * columns : (i + 1) * columns] = path[i] + radii[i] * ring
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    length = np.concatenate([[0.0], np.cumsum(steps)])
    low, high = span
    margin = 3.0 / 1024.0
    u = np.tile(np.linspace(low / 1024.0 + margin, high / 1024.0 - margin, columns), count)
    v = np.repeat(length / (PLAIT_PERIOD * PLAIT_PERIODS), columns)
    triangles = []
    for i in range(count - 1):
        for s in range(sides):
            a, b = i * columns + s, i * columns + s + 1
            triangles.append((a, b, b + columns))
            triangles.append((a, b + columns, a + columns))
    return positions, np.asarray(triangles, dtype=np.int64), np.column_stack([u, v])


@dataclass
class Pieces:
    """Geometry gathered for a style: positions, triangles, picture coordinates and where each vertex is held."""

    positions: list[np.ndarray]
    triangles: list[np.ndarray]
    texcoords: list[np.ndarray]
    held: list[np.ndarray]
    count: int = 0

    @classmethod
    def empty(cls) -> Pieces:
        return cls([], [], [], [])

    def add(self, positions: np.ndarray, triangles: np.ndarray, uv: np.ndarray, hold: np.ndarray) -> None:
        """Add a piece whose vertices are all held at ``hold`` (one point, or one per vertex)."""
        self.positions.append(positions)
        self.triangles.append(triangles + self.count)
        self.texcoords.append(uv)
        self.held.append(np.broadcast_to(hold, positions.shape).copy())
        self.count += len(positions)


def lock_range(rng: np.random.Generator) -> tuple[float, float]:
    """The part of the picture's width one lock uses: one of its four locks, a little inside its edges."""
    index = int(rng.integers(LOCKS))
    margin = 3.0
    return (index * LOCK_WIDTH + margin) / 1024.0, ((index + 1) * LOCK_WIDTH - margin) / 1024.0


def add_cap(pieces: Pieces, head: Head, rings: int = 7, around: int = 28, top: float = 0.0) -> None:
    """The scalp: opaque hair from the crown to the hairline, ``CAP_CLEARANCE`` off the skull."""
    phi = np.linspace(0.0, 2.0 * np.pi, around, endpoint=False)
    reach = head.hairline(phi)
    apex = head.point(np.array(top), np.array(0.0), CAP_CLEARANCE)[None, :]
    grid = [
        head.point(reach * (j / rings) + top * (1 - j / rings), phi, CAP_CLEARANCE)
        for j in range(1, rings + 1)
    ]
    positions = np.concatenate([apex, *grid])
    triangles = [(0, 1 + i, 1 + (i + 1) % around) for i in range(around)]
    for j in range(rings - 1):
        for i in range(around):
            a, b = 1 + j * around + i, 1 + j * around + (i + 1) % around
            triangles += [(a, a + around, b), (b, a + around, b + around)]
    low, high = CAP_SPAN[0] / 1024.0 + 3.0 / 1024.0, CAP_SPAN[1] / 1024.0 - 3.0 / 1024.0
    ring_phi = np.tile(phi, rings) / (2.0 * np.pi)
    u = np.concatenate([[0.5], ring_phi])
    ring_j = np.repeat(np.arange(1, rings + 1) / rings, around)
    uv = np.column_stack([low + (high - low) * u, np.concatenate([[0.0], ring_j])])
    pieces.add(positions, np.asarray(triangles, dtype=np.int64), uv, positions)


def lock_path(
    head: Head,
    body: np.ndarray,
    theta: float,
    phi: float,
    length: float,
    *,
    sweep_to: float | None = None,
    waves: float = 1.5,
    wave: float = 0.012,
    flare: float = 0.02,
    phase: float = 0.0,
    arc: int = 9,
    fall: int = 6,
) -> np.ndarray:
    """A lock from the scalp at (``theta``, ``phi``) over the head to above the ear, then down ``length`` metres.

    ``sweep_to`` is the azimuth the lock turns to on its way over the head (its own by default), which parts the
    hair at the front. The fall is pushed clear of the body, so locks lie on the shoulders instead of in them.
    """
    t = np.linspace(0.0, 1.0, arc)
    ear = np.radians(94.0)
    thetas = theta + (max(ear, theta + 0.2) - theta) * t
    end = phi if sweep_to is None else sweep_to
    phis = phi + (end - phi) * _smooth(t)
    over = head.point(thetas, phis, LOCK_CLEARANCE)
    last = over[-1]
    outward = last - head.centre
    outward[1] = 0.0
    outward /= max(np.linalg.norm(outward), 1e-9)
    sideways = np.array([outward[2], 0.0, -outward[0]])
    m = np.linspace(0.0, 1.0, fall + 1)[1:]
    down = np.empty((fall, 3))
    down[:, 1] = last[1] - length * m
    swing = wave * np.sin(2.0 * np.pi * waves * m + phase)
    horizontal = last[[0, 2]][None, :] + (
        (outward[[0, 2]] * (flare * m)[:, None]) + sideways[[0, 2]] * swing[:, None]
    )
    down[:, 0], down[:, 2] = horizontal[:, 0], horizontal[:, 1]
    return np.concatenate([over, pushed_out(down, body)])


def add_locks(
    pieces: Pieces,
    head: Head,
    body: np.ndarray,
    rng: np.random.Generator,
    paths: Sequence[np.ndarray],
    roots: Sequence[np.ndarray],
    width: float = 0.07,
) -> None:
    """A card along each of ``paths``, held at the matching ``roots``, thinning towards its end."""
    for path, root in zip(paths, roots, strict=True):
        outward = path - head.centre
        outward[:, 1] *= 0.25
        taper = np.linspace(1.0, 0.55, len(path))
        positions, triangles, uv = ribbon(path, width * taper, outward, lock_range(rng))
        pieces.add(positions, triangles, uv, root)


# -- styles -------------------------------------------------------------------
def flowing(length: float) -> Callable[[Head, np.ndarray, np.random.Generator], Pieces]:
    """Hair worn loose, ``length`` metres below the ear, parted at the middle and swept behind the ears."""

    def make(head: Head, body: np.ndarray, rng: np.random.Generator) -> Pieces:
        pieces = Pieces.empty()
        add_cap(pieces, head)
        paths, roots = [], []
        for theta0, count, scale in ((0.42, 20, 1.0), (0.85, 22, 0.92), (None, 24, 0.82)):
            for i in range(count):
                phi = 2.0 * np.pi * (i + 0.5 * rng.random()) / count
                phi = (phi + np.pi) % (2.0 * np.pi) - np.pi
                theta = theta0 if theta0 is not None else float(head.hairline(phi)) - 0.12
                front = abs(phi) < np.radians(95.0)
                sweep = float(np.sign(phi) * np.radians(104.0)) if front else None
                if front and abs(phi) < 1e-3:
                    sweep = np.radians(104.0)
                path = lock_path(
                    head,
                    body,
                    theta,
                    phi,
                    length * scale * (0.9 + 0.2 * rng.random()),
                    sweep_to=sweep,
                    phase=rng.random() * 6.0,
                    waves=1.0 + rng.random(),
                    wave=0.006 + 0.012 * (length > 0.2),
                )
                paths.append(path)
                roots.append(head.point(np.array(theta), np.array(phi), CAP_CLEARANCE))
        add_locks(pieces, head, body, rng, paths, roots)
        return pieces

    return make


def pigtails(high: bool) -> Callable[[Head, np.ndarray, np.random.Generator], Pieces]:
    """Two bunches of hair tied at the sides of the head, high or low, with the rest gathered into them."""

    def make(head: Head, body: np.ndarray, rng: np.random.Generator) -> Pieces:
        pieces = Pieces.empty()
        add_cap(pieces, head)
        theta_tie, phi_tie, length = (
            (np.radians(72.0), np.radians(88.0), 0.28)
            if high
            else (
                np.radians(104.0),
                np.radians(112.0),
                0.32,
            )
        )
        for side in (1.0, -1.0):
            tie = head.point(np.array(theta_tie), np.array(side * phi_tie), 0.022)
            count = 9
            for k in range(count):
                phi = side * np.radians(rng.uniform(5.0, 175.0))
                theta = float(rng.uniform(0.3, 1.0)) * float(head.hairline(phi)) * 0.9
                root = head.point(np.array(theta), np.array(phi), CAP_CLEARANCE)
                # Over the head to the tie: directions slide from the lock's own to the tie's.
                t = np.linspace(0.0, 1.0, 5)
                start = head.direction(theta, phi)
                finish = (tie - head.centre) / np.linalg.norm(tie - head.centre)
                mixed = (1.0 - t)[:, None] * start + t[:, None] * finish
                mixed /= np.linalg.norm(mixed, axis=1, keepdims=True)
                lift = np.linspace(LOCK_CLEARANCE, 0.022, 5)
                over = head.centre + mixed * (head.radius(mixed) + lift)[:, None]
                over[-1] = tie
                angle = 2.0 * np.pi * (k + rng.random() * 0.4) / count
                outward = np.array([np.cos(angle) * side, 0.0, np.sin(angle)])
                m = np.linspace(0.0, 1.0, 8)[1:]
                bulge = 0.02 * np.sin(np.pi * np.clip(m * 0.85, 0, 1)) + 0.012 * m
                fall = tie + np.array([side * 0.01, 0.0, 0.0]) * m[:, None]
                fall[:, 1] = tie[1] - length * m * (0.9 + 0.2 * rng.random())
                fall = fall + outward * bulge[:, None]
                path = np.concatenate([over, pushed_out(fall, body)])
                normals = np.vstack(
                    [
                        np.repeat(over[:, None, :] - head.centre, 1, axis=1)[:, 0],
                        np.tile(outward, (len(fall), 1)),
                    ]
                )
                widths = np.concatenate([np.full(len(over), 0.04), np.linspace(0.04, 0.022, len(fall))])
                positions, triangles, uv = ribbon(path, widths, normals, lock_range(rng))
                pieces.add(positions, triangles, uv, root)
            add_tie(pieces, tie, tie)
        return pieces

    return make


def add_tie(pieces: Pieces, tie: np.ndarray, hold: np.ndarray, radius: float = 0.017) -> None:
    """A leather tie: a ring round the bunch at ``tie``, a point on the bunch's axis, held at ``hold`` on the head."""
    angles = np.linspace(0.0, 2.0 * np.pi, 10)
    ring = tie + radius * np.column_stack([np.cos(angles), np.zeros_like(angles), np.sin(angles)])
    positions, triangles, uv = rope(ring, np.full(len(ring), 0.007), sides=4, span=TIE_SPAN)
    uv[:, 1] = 0.5
    pieces.add(positions, triangles, uv, hold)


def spiral_coil(
    head: Head, side: float, rng: np.random.Generator, body: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """A braid from the temple, round the ear and in on itself in a coil beside the head: the path and its radii."""
    phi_coil = side * np.radians(92.0)
    centre = head.point(np.array(np.radians(88.0)), np.array(phi_coil), 0.036)
    outer, inner, turns = 0.050, 0.010, 1.7
    n = 30
    t = np.linspace(0.0, 1.0, n)
    a = np.pi / 2.0 - side * 2.0 * np.pi * turns * t
    radius = outer + (inner - outer) * t
    coil = np.column_stack(
        [
            np.full(n, centre[0]),
            centre[1] + radius * np.sin(a),
            centre[2] + radius * np.cos(a) * 1.0,
        ]
    )
    start = coil[0]
    temple = head.point(np.array(np.radians(40.0)), np.array(side * np.radians(58.0)), 0.026)
    s = np.linspace(0.0, 1.0, 6)[:-1]
    arc = temple + (start - temple) * s[:, None]
    arc = (
        head.centre
        + (arc - head.centre)
        / np.linalg.norm(arc - head.centre, axis=1, keepdims=True)
        * (
            head.radius((arc - head.centre) / np.linalg.norm(arc - head.centre, axis=1, keepdims=True))
            + 0.026
        )[:, None]
    )
    path = np.concatenate([arc, coil])
    radii = np.concatenate([np.full(len(arc), 0.013), 0.013 * (1.0 - 0.25 * t)])
    return path, radii


def coiled_braids(head: Head, body: np.ndarray, rng: np.random.Generator) -> Pieces:
    """Braids wound into a coil over each ear."""
    pieces = Pieces.empty()
    add_cap(pieces, head)
    for side in (1.0, -1.0):
        path, radii = spiral_coil(head, side, rng, body)
        positions, triangles, uv = rope(path, radii)
        pieces.add(positions, triangles, uv, path[0])
    return pieces


def crown_braid(head: Head, body: np.ndarray, rng: np.random.Generator) -> Pieces:
    """A braid worn round the head like a circlet."""
    pieces = Pieces.empty()
    add_cap(pieces, head)
    phi = np.linspace(0.0, 2.0 * np.pi, 28)
    theta = np.radians(50.0) + np.radians(4.0) * np.cos(phi)
    path = head.point(theta, phi, 0.018)
    # The skull's bumps would make the braid saw-toothed: the path is the average of its neighbours, round the loop.
    ring = path[:-1]
    for _ in range(3):
        ring = (np.roll(ring, 1, axis=0) + 2.0 * ring + np.roll(ring, -1, axis=0)) / 4.0
    path = np.vstack([ring, ring[:1]])
    positions, triangles, uv = rope(path, np.full(len(path), 0.011))
    pieces.add(positions, triangles, uv, path[0])
    return pieces


def plait(head: Head, body: np.ndarray, rng: np.random.Generator) -> Pieces:
    """One long braid down the back, with the hair gathered into it from the crown."""
    pieces = Pieces.empty()
    add_cap(pieces, head)
    tie = head.point(np.array(np.radians(104.0)), np.array(np.pi), 0.03)
    for _ in range(14):
        phi = rng.uniform(-np.pi, np.pi)
        theta = float(rng.uniform(0.3, 1.0)) * float(head.hairline(phi)) * 0.9
        root = head.point(np.array(theta), np.array(phi), CAP_CLEARANCE)
        t = np.linspace(0.0, 1.0, 6)
        start = head.direction(theta, phi)
        finish = (tie - head.centre) / np.linalg.norm(tie - head.centre)
        mixed = (1.0 - t)[:, None] * start + t[:, None] * finish
        mixed /= np.linalg.norm(mixed, axis=1, keepdims=True)
        lift = np.linspace(LOCK_CLEARANCE, 0.03, 6)
        path = head.centre + mixed * (head.radius(mixed) + lift)[:, None]
        path[-1] = tie
        positions, triangles, uv = ribbon(path, np.full(len(path), 0.05), path - head.centre, lock_range(rng))
        pieces.add(positions, triangles, uv, root)
    n, length = 16, 0.50
    m = np.linspace(0.0, 1.0, n)
    fall = np.column_stack(
        [
            tie[0] + 0.012 * np.sin(2.0 * np.pi * 1.2 * m),
            tie[1] - length * m,
            tie[2] - 0.03 + 0.03 * m + 0.0 * m,
        ]
    )
    fall = pushed_out(fall, body, BODY_CLEARANCE + 0.012)
    positions, triangles, uv = rope(fall, 0.021 * (1.0 - 0.45 * m))
    pieces.add(positions, triangles, uv, tie)
    add_tie(pieces, fall[-1], tie, radius=0.014)
    return pieces


STYLES: dict[str, Callable[[Head, np.ndarray, np.random.Generator], Pieces]] = {
    'flowing': flowing(0.20),
    'flowing_long': flowing(0.42),
    'pigtails': pigtails(True),
    'pigtails_low': pigtails(False),
    'coiled_braids': coiled_braids,
    'crown_braid': crown_braid,
    'plait': plait,
}


# -- the picture --------------------------------------------------------------
@lru_cache(maxsize=32)
def atlas(colour: str, size: int = 1024) -> Image.Image:
    """The picture hair is drawn with: locks of strands with soft ends, plain strands, a plait and a leather tie.

    Strands run along the picture's height, tips at the top. The locks have an alpha channel; the rest is opaque.
    """
    base = np.array(COLOURS[colour], dtype=float)
    rng = np.random.default_rng(sorted(COLOURS).index(colour) + 11)
    rows = np.linspace(1.0, 0.0, size)[:, None]
    picture = np.zeros((size, size, 4))
    picture[..., 3] = 255.0
    picture[..., :3] = base

    def strands(width: int, soften: bool) -> tuple[np.ndarray, np.ndarray]:
        """Colour factors and alpha for a section ``width`` pixels wide."""
        fibre = np.repeat(rng.normal(1.0, 0.24, width // 2 + 1), 2)[:width]
        drift = np.convolve(rng.normal(0.0, 1.0, size + 40), np.ones(40) / 40.0, mode='valid')[:size]
        shade = (0.74 + 0.26 * rows**0.6) * fibre[None, :] * (1.0 + 0.1 * drift[:, None])
        if not soften:
            return shade, np.full_like(shade, 255.0)
        edge = np.abs(np.linspace(-1.0, 1.0, width))
        reach = (1.0 - 0.5 * edge**2) * rng.uniform(0.78, 1.0, width)
        reach = np.repeat(reach[::2], 2)[:width]
        return shade, np.where(rows <= reach[None, :], 255.0, 0.0)

    for index in range(LOCKS):
        low = index * LOCK_WIDTH
        shade, alpha = strands(LOCK_WIDTH, True)
        picture[:, low : low + LOCK_WIDTH, :3] = base * shade[..., None]
        picture[:, low : low + LOCK_WIDTH, 3] = alpha
    shade, _ = strands(CAP_SPAN[1] - CAP_SPAN[0], False)
    picture[:, CAP_SPAN[0] : CAP_SPAN[1], :3] = base * 0.7 * shade[..., None]
    width = PLAIT_SPAN[1] - PLAIT_SPAN[0]
    x = np.linspace(0.0, 1.0, width, endpoint=True)[None, :]
    y = np.linspace(0.0, 1.0, size)[:, None]
    weave = 0.72 + 0.28 * np.sin(2.0 * np.pi * (3.0 * x + PLAIT_PERIODS * y))
    picture[:, PLAIT_SPAN[0] : PLAIT_SPAN[1], :3] = (
        base * weave[..., None] * (0.9 + 0.2 * rng.random((size, width, 1)))
    )
    picture[:, TIE_SPAN[0] : TIE_SPAN[1], :3] = np.array([112.0, 72.0, 42.0]) * (
        0.9 + 0.2 * rng.random((size, TIE_SPAN[1] - TIE_SPAN[0], 1))
    )
    return Image.fromarray(np.clip(picture, 0, 255).astype(np.uint8), 'RGBA')


def build_style(style: str, colour: str, body: Garment, neutral: np.ndarray) -> Garment:
    """The hair of ``style`` in ``colour``, made for the head of ``body`` (the body as a garment bound to itself)."""
    surface = body.fit(neutral)
    head = Head.of(surface, body.mesh.base_triangles)
    rng = np.random.default_rng(sorted(STYLES).index(style) + 101)
    pieces = STYLES[style](head, surface, rng)
    positions = np.concatenate(pieces.positions)
    triangles = np.concatenate(pieces.triangles)
    held = np.concatenate(pieces.held)
    made = attachment(body, neutral, 'hair-%s' % style, positions, triangles, slot='hair', hold=held)
    uv = np.concatenate(pieces.texcoords).astype(np.float32)
    return replace(
        made,
        mesh=replace(made.mesh, texcoords=uv),
        texture=atlas(colour),
        colour=(1.0, 1.0, 1.0),
        transparent=True,
    )
