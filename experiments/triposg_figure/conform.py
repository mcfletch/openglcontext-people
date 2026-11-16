"""A generated head moved toward the picture it was modelled from.

The generator models a face from one picture and gets its proportions a few per cent wrong: a mouth wider, lips thinner, a jaw broader than the picture's.  Landmarks on a
render of the mesh and on the picture pair each point of the mesh's front with where the picture has it (``face_cameras``); ``Conform`` carries those pairs over the mesh
as a smooth displacement across the picture plane.  Depth is kept.  The move fades to nothing at the neck cut, so the head still meets the body's neck, and behind the middle
of the head, where the picture says nothing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from face_cameras import project, warp_field

__all__ = ['Conform', 'apply_all', 'load_all', 'next_path', 'project']

PICTURE = 1024  # the side, in pixels, of the picture the pairs are in
LATTICE = 64  # the spline's lattice, points to a side


class Conform:
    """A displacement of head points across the picture plane.

    ``read`` is the (LATTICE, LATTICE, 2) lattice of ``warp_field``: where each lattice point of the picture's frame, in (column, row) pixels of ``PICTURE``, is to move.  The camera is
    ``rotation``, ``scale``, ``centre`` and ``size`` as ``face_cameras.project`` takes it.  ``plane`` and ``ramp`` are the neck cut's height and the length above it over
    which the move grows from nothing, ``middle`` and ``front`` the camera depths at which it begins and is whole, and ``limit`` the most a point moves, in pixels of ``PICTURE``.
    """

    def __init__(
        self,
        read: np.ndarray,
        rotation: np.ndarray,
        scale: float,
        centre: np.ndarray,
        size: int,
        plane: float,
        ramp: float,
        middle: float,
        front: float,
        limit: float,
    ):
        self.read = read
        self.rotation = rotation
        self.scale = scale
        self.centre = centre
        self.size = size
        self.plane = plane
        self.ramp = ramp
        self.middle = middle
        self.front = front
        self.limit = limit

    @classmethod
    def build(
        cls,
        placed: np.ndarray,
        wanted: np.ndarray,
        rotation: np.ndarray,
        scale: float,
        centre: np.ndarray,
        size: int,
        head: np.ndarray,
        plane: float,
        ramp: float,
        limit: float = 40.0,
    ) -> Conform:
        """The field that takes the (N, 2) pixels ``placed`` to ``wanted``, in ``PICTURE`` pixels, for the (V, 3) ``head`` points seen through the camera.

        The depth the move begins at is the median depth of the head above the neck cut, and it is whole at the 99th percentile.
        """
        read, _ = warp_field(placed, wanted, (PICTURE, PICTURE), LATTICE)
        depth = (head[head[:, 1] > plane] @ np.asarray(rotation).T)[:, 2]
        return cls(
            read,
            np.asarray(rotation),
            float(scale),
            np.asarray(centre, float),
            int(size),
            float(plane),
            float(ramp),
            float(np.median(depth)),
            float(np.percentile(depth, 99)),
            float(limit),
        )

    @classmethod
    def from_field(
        cls,
        field: np.ndarray,
        rotation: np.ndarray,
        scale: float,
        centre: np.ndarray,
        size: int,
        head: np.ndarray,
        plane: float,
        ramp: float,
        limit: float = 40.0,
    ) -> Conform:
        """The field that moves each point of the camera's picture by ``field`` ((size, size, 2) displacement in (column, row) pixels of the ``size`` picture), for the (V, 3) ``head`` points.

        ``field`` is what ``edge_register.register`` found between the mesh's render and the picture: a feature of the mesh at a pixel lies at that pixel plus the displacement in the picture.
        Where the field is nothing nothing moves.  The move is for the side of the head the camera sees, as ``build``'s is.
        """
        from scipy.ndimage import map_coordinates

        axis = np.linspace(0.0, PICTURE - 1.0, LATTICE)
        columns, rows = np.meshgrid(axis, axis)
        at = [rows * (size / PICTURE), columns * (size / PICTURE)]
        step = np.stack(
            [map_coordinates(field[..., k], at, order=1, mode='nearest') for k in (0, 1)], axis=-1
        ) * (PICTURE / size)
        read = np.stack([columns, rows], axis=-1) + step
        depth = (head[head[:, 1] > plane] @ np.asarray(rotation).T)[:, 2]
        return cls(
            read,
            np.asarray(rotation),
            float(scale),
            np.asarray(centre, float),
            int(size),
            float(plane),
            float(ramp),
            float(np.median(depth)),
            float(np.percentile(depth, 99)),
            float(limit),
        )

    def apply(self, points: np.ndarray) -> np.ndarray:
        """``points`` (N, 3) moved: the step the field gives at the pixel the camera puts each at, across the picture plane, by its weight."""
        from scipy.ndimage import map_coordinates

        pixels = project(points, self.rotation, self.scale, self.centre, self.size) * (PICTURE / self.size)
        lattice = np.clip(pixels, 0.0, PICTURE - 1.0) / (PICTURE - 1.0) * (LATTICE - 1.0)
        read = np.stack(
            [
                map_coordinates(self.read[..., k], [lattice[:, 1], lattice[:, 0]], order=1, mode='nearest')
                for k in (0, 1)
            ],
            axis=1,
        )
        step = read - np.clip(pixels, 0.0, PICTURE - 1.0)
        length = np.linalg.norm(step, axis=1)
        step *= np.minimum(1.0, self.limit / np.maximum(length, 1e-9))[:, None]
        turned = points @ self.rotation.T
        weight = _smooth((points[:, 1] - self.plane) / self.ramp) * _smooth(
            (turned[:, 2] - self.middle) / max(self.front - self.middle, 1e-9)
        )
        across = step * (self.size / PICTURE) * weight[:, None]
        turned = turned + np.column_stack(
            [across[:, 0] / self.scale, -across[:, 1] / self.scale, np.zeros(len(points))]
        )
        return turned @ self.rotation

    def save(self, path: Path) -> None:
        """Write the field to ``path`` (an .npz)."""
        np.savez(
            path,
            read=self.read, rotation=self.rotation, scale=self.scale, centre=self.centre, size=self.size,
            plane=self.plane, ramp=self.ramp, middle=self.middle, front=self.front, limit=self.limit,
        )  # fmt: skip

    @classmethod
    def load(cls, path: Path) -> Conform:
        """The field ``save`` wrote to ``path``."""
        data = np.load(path)
        return cls(
            data['read'], data['rotation'], float(data['scale']), data['centre'], int(data['size']),
            float(data['plane']), float(data['ramp']), float(data['middle']), float(data['front']), float(data['limit']),
        )  # fmt: skip


def _smooth(x: np.ndarray) -> np.ndarray:
    """0 at or below 0, 1 at or above 1, and the cubic between that is flat at both."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def load_all(work: Path) -> list[Conform]:
    """The fields of the figure in ``work``, ``conform_1.npz`` then ``conform_2.npz`` and on, in the order they were made."""
    return [
        Conform.load(path)
        for path in sorted(work.glob('conform_*.npz'), key=lambda p: int(p.stem.split('_')[1]))
    ]


def apply_all(work: Path, points: np.ndarray) -> np.ndarray:
    """``points`` moved by every field of the figure in ``work`` in turn; unchanged where it has none."""
    for field in load_all(work):
        points = field.apply(points)
    return points


def next_path(work: Path) -> Path:
    """The path of the next field of the figure in ``work``."""
    return work / f'conform_{len(list(work.glob("conform_*.npz"))) + 1}.npz'
