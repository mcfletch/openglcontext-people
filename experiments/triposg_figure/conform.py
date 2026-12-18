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

__all__ = [
    'Conform',
    'Volume',
    'apply_all',
    'load_all',
    'next_path',
    'project',
    'rear_outline',
    'within_side_mask',
]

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


class Volume:
    """The head's bulk behind the face, taken from the body's own head.

    The generator models a head from a picture of the face, and what lies behind it (a headscarf's drape, a bun, the hair's volume) it makes as a bare skull.  The body model sees the
    whole figure and has that bulk, though not the face.  ``profile`` is the (``ELEVATIONS``, ``AZIMUTHS``) grid of the distance from ``centre`` out to which the body's head
    surface lies in each direction, 0 where it has none.  ``apply`` pushes a point outward to that distance, never inward and by no more than ``LIMIT`` radii.  ``centre`` is the middle
    of the face's surface, so the weight is nothing for a point ahead of it or less than ``FACE_FROM`` of the figure's ``height`` behind it, rising to the whole at ``FACE_TO``: the
    face and its cheeks stay as the generator made them and the weight is the same to either side.  It is also nothing below the neck cut, so the join to the neck stays as it is.
    """

    ELEVATIONS = 36
    AZIMUTHS = 72
    LIMIT = 0.5  # the most a point moves outward, in head radii
    PERCENTILE = 90.0  # the share of a direction's surface samples the profile reaches: a wisp of hair beyond the rest does not set it
    FACE_FROM, FACE_TO = (
        0.02,
        0.06,
    )  # the depth behind the face's centre, in figure heights, at which the weight starts to rise and at which it is whole
    NECK_FROM, NECK_TO = (
        -0.5,
        -0.2,
    )  # the sine of the elevation below which the weight is nothing and above which it is whole

    def __init__(self, profile: np.ndarray, centre: np.ndarray, radius: float, height: float):
        self.profile = profile
        self.centre = centre
        self.radius = radius
        self.height = height

    @staticmethod
    def _bins(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The (elevation, azimuth) bin of each unit ``direction``: azimuth runs round the y axis from +z."""
        elevation = np.arcsin(np.clip(direction[:, 1], -1.0, 1.0))
        azimuth = np.arctan2(direction[:, 0], direction[:, 2])
        rows = np.clip(((elevation / np.pi + 0.5) * Volume.ELEVATIONS).astype(int), 0, Volume.ELEVATIONS - 1)
        columns = ((azimuth / (2.0 * np.pi) + 0.5) * Volume.AZIMUTHS).astype(int) % Volume.AZIMUTHS
        return rows, columns

    @classmethod
    def build(
        cls,
        body: np.ndarray,
        centre: np.ndarray,
        radius: float,
        height: float,
        outline: np.ndarray | None = None,
    ) -> Volume:
        """The volume of the head in ``body`` ((N, 3) points on its surface, the body's own and any ``rear_outline`` adds) for a figure ``height`` tall: the ``PERCENTILE``-th percentile, in each direction, of the distances of the points within two radii of ``centre`` and above the neck's elevation.  ``outline`` (N, 3) points, such as ``rear_outline`` gives, count at their full distance."""
        from scipy import ndimage

        offset = np.asarray(body, float) - centre
        distance = np.linalg.norm(offset, axis=1)
        direction = offset / np.maximum(distance, 1e-12)[:, None]
        near = (distance < 2.0 * radius) & (direction[:, 1] > cls.NECK_FROM)
        rows, columns = cls._bins(direction[near])
        profile = np.zeros((cls.ELEVATIONS, cls.AZIMUTHS))
        bins = rows * cls.AZIMUTHS + columns
        order = np.argsort(bins, kind='stable')
        sorted_bins, sorted_distance = bins[order], distance[near][order]
        starts = np.flatnonzero(np.diff(sorted_bins, prepend=-1))
        ends = np.append(starts[1:], len(sorted_bins))
        for start, end in zip(starts, ends, strict=True):
            profile.flat[sorted_bins[start]] = np.percentile(sorted_distance[start:end], cls.PERCENTILE)
        if outline is not None and len(outline):
            reach = np.asarray(outline, float) - centre
            length = np.linalg.norm(reach, axis=1)
            keep = (length < 2.0 * radius) & (reach[:, 1] / np.maximum(length, 1e-12) > cls.NECK_FROM)
            if keep.any():
                found_rows, found_columns = cls._bins(reach[keep] / length[keep, None])
                np.maximum.at(profile, (found_rows, found_columns), length[keep])
        profile = ndimage.grey_closing(
            profile, size=(1, 3)
        )  # a bin the samples missed takes its neighbours' distance
        return cls(
            ndimage.gaussian_filter(profile, 1.0, mode=('nearest', 'wrap')),
            np.asarray(centre, float),
            float(radius),
            float(height),
        )

    def apply(self, points: np.ndarray) -> np.ndarray:
        """``points`` (N, 3) pushed outward from the centre toward the body's head surface where it lies beyond them."""
        offset = points - self.centre
        distance = np.linalg.norm(offset, axis=1)
        direction = offset / np.maximum(distance, 1e-12)[:, None]
        rows, columns = self._bins(direction)
        wanted = self.profile[rows, columns]
        behind = -offset[:, 2] / self.height
        weight = _smooth((behind - self.FACE_FROM) / (self.FACE_TO - self.FACE_FROM)) * _smooth(
            (direction[:, 1] - self.NECK_FROM) / (self.NECK_TO - self.NECK_FROM)
        )
        extra = np.clip(wanted - distance, 0.0, self.LIMIT * self.radius) * weight * (wanted > 0.0)
        return points + direction * extra[:, None]

    def save(self, path: Path) -> None:
        """Write the volume to ``path`` (an .npz)."""
        np.savez(path, profile=self.profile, centre=self.centre, radius=self.radius, height=self.height)

    @classmethod
    def load(cls, path: Path) -> Volume:
        """The volume ``save`` wrote to ``path``."""
        data = np.load(path)
        return cls(data['profile'], data['centre'], float(data['radius']), float(data['height']))


def rear_outline(
    mask: np.ndarray, scale: float, cx: float, cy: float, low: float, high: float, x: float
) -> np.ndarray:
    """(N, 3) points on the back of the figure's head, read from the person's side silhouette ``mask`` (a square boolean picture, the person facing the right).

    The camera is ``labels.fit_front_camera``'s on the side-turned mesh: ``scale`` pixels to a unit and (``cx``, ``cy``) the (z, y) at the picture's middle.  Each row between the heights
    ``low`` and ``high`` gives the point at its first covered column, at depth ``z`` and ``x`` across.
    """
    size = mask.shape[0]
    rows = np.nonzero(mask.any(axis=1))[0]
    heights = cy - (rows + 0.5 - size / 2.0) / scale
    rows, heights = rows[(heights > low) & (heights < high)], heights[(heights > low) & (heights < high)]
    columns = np.argmax(mask[rows], axis=1)
    return np.column_stack([np.full(len(rows), x), heights, cx + (columns + 0.5 - size / 2.0) / scale])


def within_side_mask(
    points: np.ndarray, mask: np.ndarray, scale: float, cx: float, cy: float, margin: float = 0.0
) -> np.ndarray:
    """A boolean per point of (N, 3) ``points``: whether its height and depth lie inside the side silhouette ``mask``, to within ``margin`` units.

    ``mask``, ``scale``, ``cx`` and ``cy`` are as for ``rear_outline``.  A row of the picture admits the depths from its first to its last covered column; a point at a height with
    no covered row is outside.
    """
    size = mask.shape[0]
    rows = np.floor(size / 2.0 - (points[:, 1] - cy) * scale).astype(int)
    seen = (rows >= 0) & (rows < size)
    rows = np.clip(rows, 0, size - 1)
    covered = mask.any(axis=1)[rows] & seen
    first = np.argmax(mask[rows], axis=1)
    last = size - 1 - np.argmax(mask[rows][:, ::-1], axis=1)
    depth = (points[:, 2] - cx) * scale + size / 2.0 - 0.5
    slack = margin * scale
    return covered & (depth >= first - slack) & (depth <= last + slack)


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


VOLUME = 'volume.npz'  # the file of a figure's ``Volume``, in its work directory


def apply_all(work: Path, points: np.ndarray) -> np.ndarray:
    """``points`` moved by every field of the figure in ``work`` in turn, then filled out to the body's head volume; unchanged where it has neither."""
    for field in load_all(work):
        points = field.apply(points)
    if (work / VOLUME).exists():
        points = Volume.load(work / VOLUME).apply(points)
    return points


def next_path(work: Path) -> Path:
    """The path of the next field of the figure in ``work``."""
    return work / f'conform_{len(list(work.glob("conform_*.npz"))) + 1}.npz'
