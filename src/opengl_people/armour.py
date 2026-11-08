"""Plate armour made for the body: tubes round a limb or the torso, in a metal.

Each piece is a ``sleeve``: rings along an axis (a bone, or the spine), each ring as far out as the body, and
whatever is worn on it, reaches in each direction, plus the plate's thickness. The vertices are bound to the body
(``attachment``), so the plate follows the limb it was made on and every body the figure is reshaped into.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache

import numpy as np

from .bodyshape import default_data_dir
from .clothing import Garment
from .materials import cloth_texture
from .rigging import Rig
from .tailoring import attachment

__all__ = ['KITS', 'bracers', 'cuirass', 'gorget', 'greaves', 'joints', 'pauldrons', 'sleeve']

#: The kits of ``Armour``: which pieces each one is.
KITS: dict[str, tuple[str, ...]] = {
    'bracers': ('bracers',),
    'pauldrons': ('pauldrons',),
    'greaves': ('greaves',),
    'cuirass': ('cuirass', 'gorget'),
    'fragments': ('pauldrons', 'bracers', 'greaves'),
    'plate': ('cuirass', 'gorget', 'pauldrons', 'bracers', 'greaves'),
}


@lru_cache(maxsize=1)
def _rig() -> Rig:
    return Rig.load(default_data_dir())


def joints(neutral: np.ndarray) -> dict[str, np.ndarray]:
    """Where each bone's joint is on the body ``neutral`` (base-mesh positions, metres), by bone name."""
    rig = _rig()
    return dict(zip(rig.names, rig.heads(neutral), strict=True))


def sleeve(
    points: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    span: tuple[float, float],
    *,
    rings: int,
    around: int,
    thickness: float,
    reach: float,
    dome: Sequence[float] | None = None,
    flare: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A tube from ``span[0]`` to ``span[1]`` of the way from ``start`` to ``end``: positions, triangles, picture coordinates.

    ``points`` are the surfaces the tube stands outside of; of them only those within ``reach`` of the axis count.
    ``thickness`` is how far outside the furthest of them it stands, ``dome`` a share of that radius for each ring
    (an end drawn in) and ``flare`` how much further out the last ring stands.
    """
    axis = end - start
    length = float(np.linalg.norm(axis))
    axis = axis / length
    helper = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
    e1 = np.cross(axis, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    relative = points - start
    along = relative @ axis
    radial = relative - along[:, None] * axis
    x1, x2 = radial @ e1, radial @ e2
    angle = np.arctan2(x2, x1)
    distance = np.hypot(x1, x2)
    heights = np.linspace(span[0], span[1], rings) * length
    slab = max(0.5 * abs(heights[1] - heights[0]), 0.012) + 0.012
    theta = np.linspace(0.0, 2.0 * np.pi, around, endpoint=False)
    window = 1.2 * np.pi / around
    radii = np.full((rings, around), np.nan)
    for i, height in enumerate(heights):
        near = (np.abs(along - height) < slab) & (distance < reach)
        if not near.any():
            continue
        for k, turn in enumerate(theta):
            turned = np.abs((angle[near] - turn + np.pi) % (2.0 * np.pi) - np.pi)
            hits = distance[near][turned < window]
            if len(hits):
                radii[i, k] = hits.max()
    filled = np.nanmedian(radii) if not np.isnan(radii).all() else 0.05
    radii = np.where(np.isnan(radii), filled, radii)
    # Smoothing must not pull the plate back into what is under it.
    raw = radii
    for _ in range(2):
        radii = (np.roll(radii, 1, axis=1) + 2.0 * radii + np.roll(radii, -1, axis=1)) / 4.0
    radii = np.maximum(radii, raw)
    radii = radii + thickness
    if dome is not None:
        radii = radii * np.asarray(dome, dtype=float)[:, None]
    radii = radii + flare * ((np.arange(rings) / max(rings - 1, 1)) ** 2)[:, None]
    columns = around + 1
    closed = np.concatenate([radii, radii[:, :1]], axis=1)
    turns = np.append(theta, 2.0 * np.pi)
    ring_centres = start[None, :] + heights[:, None] * axis[None, :]
    around_dirs = np.cos(turns)[:, None] * e1[None, :] + np.sin(turns)[:, None] * e2[None, :]
    positions = (ring_centres[:, None, :] + closed[:, :, None] * around_dirs[None, :, :]).reshape(-1, 3)
    triangles = []
    for i in range(rings - 1):
        for k in range(around):
            a = i * columns + k
            b, c, d = a + 1, a + columns, a + columns + 1
            triangles += [(a, b, c), (b, d, c)]
    u = np.tile(np.linspace(0.0, 1.0, columns), rings)
    v = np.repeat(np.linspace(0.0, 1.0, rings), columns)
    return positions, np.asarray(triangles, dtype=np.int64), np.column_stack([u, v])


def _cloud(body: Garment, neutral: np.ndarray, under: Sequence[Garment]) -> np.ndarray:
    """The surfaces armour stands outside of: the body and what is worn on it."""
    clouds = [body.fit(neutral)] + [garment.fit(neutral) for garment in under]
    return np.concatenate(clouds)


def _joined(
    pieces: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The pieces joined into one: positions, triangles and picture coordinates."""
    offset = 0
    out_p, out_t, out_u = [], [], []
    for p, t, u in pieces:
        out_p.append(p)
        out_t.append(t + offset)
        out_u.append(u)
        offset += len(p)
    return np.concatenate(out_p), np.concatenate(out_t), np.concatenate(out_u)


def _detail(level: str | None) -> tuple[int, int]:
    """Rings and vertices round, by level of detail."""
    return (3, 8) if level == 'medium' else (6, 20)


def bracers(cloud: np.ndarray, joint: dict[str, np.ndarray], level: str | None) -> list:
    """A tube on each forearm, from a third of the way along it to just short of the wrist."""
    rings, around = _detail(level)
    return [
        sleeve(
            cloud,
            joint[side + 'LowerArm'],
            joint[side + 'Hand'],
            (0.32, 0.92),
            rings=rings,
            around=around,
            thickness=0.011,
            reach=0.11,
            flare=0.008,
        )
        for side in ('left', 'right')
    ]


def greaves(cloud: np.ndarray, joint: dict[str, np.ndarray], level: str | None) -> list:
    """A tube on each shin, from below the knee to above the boot."""
    rings, around = _detail(level)
    return [
        sleeve(
            cloud,
            joint[side + 'LowerLeg'],
            joint[side + 'Foot'],
            (0.10, 0.62),
            rings=rings,
            around=around,
            thickness=0.012,
            reach=0.12,
            flare=0.006,
        )
        for side in ('left', 'right')
    ]


def pauldrons(cloud: np.ndarray, joint: dict[str, np.ndarray], level: str | None) -> list:
    """Three overlapping lames on each shoulder, from the top of the arm down."""
    rings, around = _detail(level)
    count = 1 if level == 'medium' else 3
    out = []
    for side in ('left', 'right'):
        for k in range(count):
            first = -0.08 + 0.12 * k
            out.append(
                sleeve(
                    cloud,
                    joint[side + 'UpperArm'],
                    joint[side + 'LowerArm'],
                    (first, first + 0.22),
                    rings=min(rings, 4),
                    around=around,
                    thickness=0.016 + 0.007 * k,
                    reach=0.13,
                    flare=0.012,
                )
            )
    return out


def gorget(cloud: np.ndarray, joint: dict[str, np.ndarray], level: str | None) -> list:
    """A collar round the neck."""
    rings, around = _detail(level)
    return [
        sleeve(
            cloud,
            joint['neck'],
            joint['head'],
            (0.0, 0.62),
            rings=min(rings, 4),
            around=around,
            thickness=0.012,
            reach=0.085,
            flare=0.014,
        )
    ]


def cuirass(cloud: np.ndarray, joint: dict[str, np.ndarray], level: str | None) -> list:
    """A breast and back plate: a tube round the chest from the waist to the collarbones."""
    rings, around = _detail(level)
    return [
        sleeve(
            cloud,
            joint['hips'],
            joint['neck'],
            (0.08, 0.93),
            rings=rings if level == 'medium' else rings + 2,
            around=around if level == 'medium' else around + 4,
            thickness=0.016,
            reach=0.21,
            flare=0.0,
        )
    ]


PIECES = {
    'bracers': bracers,
    'greaves': greaves,
    'pauldrons': pauldrons,
    'gorget': gorget,
    'cuirass': cuirass,
}


def plate(
    kit: str,
    metal: str,
    body: Garment,
    neutral: np.ndarray,
    under: Sequence[Garment] = (),
    level: str | None = None,
) -> Garment:
    """The pieces of ``kit`` in ``metal``, as one garment worn over the body and what is under ``under``."""
    cloud = _cloud(body, neutral, under)
    joint = joints(neutral)
    parts = [part for name in KITS[kit] for part in PIECES[name](cloud, joint, level)]
    positions, triangles, uv = _joined(parts)
    made = attachment(body, neutral, 'armour-%s' % kit, positions, triangles, slot='over')
    return replace(
        made,
        mesh=replace(made.mesh, texcoords=np.clip(uv, 0.0, 1.0).astype(np.float32)),
        texture=cloth_texture(metal, metal if metal != 'iron' else 'blackened'),
        colour=(1.0, 1.0, 1.0),
        fabric=metal,
        reducible=False,
    )
