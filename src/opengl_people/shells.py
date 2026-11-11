"""Garments made from the surface of the body: a panel hung in front of it, and the paths straps follow.

A panel is a grid of vertices laid out in front of the body from an outline (heights and half-widths), each
vertex put at the front surface of the body behind it, lifted off by the cloth's thickness, and below the hips
let fall straight in front of both legs. The vertices are bound to the body's own triangles, so the panel
follows every shape and skins to the same bones, and its triangle count is whatever grid is asked for.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from .clothing import Garment
from .tailoring import attachment, surface_z

__all__ = ['HIP_LINE', 'front_panel', 'ring_path']

#: The height of the hips as a share of the body's height: cloth hanging below it is bound to the body there.
HIP_LINE = 0.55
#: How far below the top of the hang, in metres, cloth has changed from moving with the hips to moving with the legs.
LEG_RAMP = 0.15
#: The half-width of the strip down the middle of a panel, in metres, across which it changes from following the
#: left leg to following the right: narrower shears the cloth between the legs, wider keeps the legs' swing out.
LEG_BLEND = 0.07


def _smooth(values: np.ndarray) -> np.ndarray:
    """``values`` along its last axis, each point averaged with its neighbours."""
    padded = np.concatenate([values[..., :1], values, values[..., -1:]], axis=-1)
    return (padded[..., :-2] + 2.0 * padded[..., 1:-1] + padded[..., 2:]) / 4.0


def front_panel(
    body: Garment,
    neutral: np.ndarray,
    outline: Sequence[tuple[float, float]],
    *,
    rows: int,
    columns: int,
    name: str,
    thickness: float = 0.012,
    hang: tuple[float, float] | None = None,
    flare: float = 0.015,
    slot: str = 'over',
    uv_scale: float = 0.8,
    under: Sequence[Garment] = (),
) -> Garment:
    """A panel in front of the body from ``outline``: (height, half-width) pairs from the top edge to the hem.

    ``rows`` by ``columns`` vertices are spread over the outline. ``thickness`` is how far the cloth stands off
    the body. ``hang`` is the heights (start, end) between which the cloth stops following the body and falls
    straight, in front of whatever is furthest forward at that height, standing ``flare`` further out at the
    hem; the default is the upper half of the outline to its middle. ``uv_scale`` is the metres of cloth a
    picture covers. ``body`` is the body as a garment bound to itself. ``under`` are garments worn beneath the
    panel: it stands ``thickness`` outside whichever of them, or the body, is furthest forward.
    """
    heights = np.array([height for height, _ in outline], dtype=float)
    widths = np.array([width for _, width in outline], dtype=float)
    top, bottom = heights[0], heights[-1]
    y = np.linspace(top, bottom, rows)
    half = np.interp(-y, -heights, widths)
    across = np.linspace(-1.0, 1.0, columns)
    x = half[:, None] * across[None, :]
    surface = body.fit(neutral)
    z = surface_z(
        surface, body.mesh.base_triangles, np.column_stack([x.ravel(), np.repeat(y, columns)])
    ).reshape(rows, columns)
    if under:
        # The cloth beneath is looked at three times as finely as the grid, keeping the furthest forward within
        # a vertex's reach, so that a fold between two vertices does not come through the panel.
        fine_y = np.linspace(top, bottom, (rows - 1) * 3 + 1)
        fine_half = np.interp(-fine_y, -heights, widths)
        fine_x = fine_half[:, None] * np.linspace(-1.0, 1.0, (columns - 1) * 3 + 1)[None, :]
        xy = np.column_stack([fine_x.ravel(), np.repeat(fine_y, fine_x.shape[1])])
        found = np.full(len(xy), np.nan)
        for garment in under:
            found = np.fmax(found, surface_z(garment.fit(neutral), garment.mesh.base_triangles, xy))
        z_fine = found.reshape(len(fine_y), fine_x.shape[1])
        for row in range(rows):
            for column in range(columns):
                window = z_fine[max(row * 3 - 2, 0) : row * 3 + 3, max(column * 3 - 2, 0) : column * 3 + 3]
                if not np.isnan(window).all():
                    z[row, column] = np.fmax(z[row, column], np.nanmax(window))
    for row in range(rows):
        if np.isnan(z[row]).all():
            z[row] = z[row - 1] if row else 0.0
        elif np.isnan(z[row]).any():
            z[row] = np.where(np.isnan(z[row]), np.nanmax(z[row]), z[row])
    start, end = hang if hang is not None else (top - 0.25 * (top - bottom), top - 0.5 * (top - bottom))
    if start - end > 1e-9:
        lam = np.clip((start - y) / (start - end), 0.0, 1.0)
    else:
        lam = (y < end).astype(float)
    front = z.max(axis=1, keepdims=True)
    z = (1.0 - lam)[:, None] * z + lam[:, None] * np.maximum(z, front)
    # Smoothing must not pull the cloth back into what is under it.
    z = (
        np.maximum(_smooth(z), z)
        + thickness
        + flare * lam[:, None] * ((top - y) / max(top - bottom, 1e-9))[:, None]
    )
    positions = np.column_stack([x.ravel(), np.repeat(y, columns), z.ravel()])
    cells = [
        (r * columns + c, (r + 1) * columns + c, (r + 1) * columns + c + 1, r * columns + c + 1)
        for r in range(rows - 1)
        for c in range(columns - 1)
    ]
    triangles = np.array([t for a, b, c, d in cells for t in ((a, b, c), (a, c, d))])
    # Cloth that hangs moves with the hips where it starts to hang and, lower down, with the legs: a skirt's
    # share of each leg changes smoothly across the middle, so the hem moves as the legs do without a seam.
    hips = min(start, HIP_LINE * float(surface[:, 1].max()))
    held = positions.copy()
    held[:, 1] = np.maximum(held[:, 1], hips)
    leg = 0.5 * float(np.abs(surface[np.abs(surface[:, 1] - hips) < 0.02][:, 0]).max())
    legs = np.clip((start - positions[:, 1]) / LEG_RAMP, 0.0, 1.0)
    right = np.clip((positions[:, 0] + LEG_BLEND) / (2.0 * LEG_BLEND), 0.0, 1.0)
    right = right * right * (3.0 - 2.0 * right)
    right_leg, left_leg = positions.copy(), positions.copy()
    right_leg[:, 0], left_leg[:, 0] = leg, -leg
    holds = [(1.0 - legs, held), (legs * right, right_leg), (legs * (1.0 - right), left_leg)]
    made = attachment(body, neutral, name, positions, triangles, slot=slot, holds=holds)
    u = (positions[:, 0] + uv_scale / 2.0) / uv_scale
    v = (positions[:, 1] - bottom) / uv_scale
    uv = np.column_stack([u, v]).astype(np.float32)
    return replace(made, mesh=replace(made.mesh, texcoords=np.clip(uv, 0.0, 1.0)), double_sided=True)


def ring_path(
    surface: np.ndarray, height: float, offset: float = 0.012, torso: float = 0.25, spacing: float = 0.012
) -> np.ndarray:
    """A closed polyline round the torso at ``height``, ``offset`` metres outside the body's surface.

    The points are the vertices of ``surface`` within ``spacing`` of the height and no further out than
    ``torso`` from the middle (which leaves out arms), ordered round the body.
    """
    near = surface[(np.abs(surface[:, 1] - height) < spacing) & (np.abs(surface[:, 0]) < torso)]
    centre = near[:, [0, 2]].mean(axis=0)
    offsets = near[:, [0, 2]] - centre
    order = np.argsort(np.arctan2(offsets[:, 1], offsets[:, 0]))
    offsets = offsets[order]
    radius = np.linalg.norm(offsets, axis=1, keepdims=True)
    outside = offsets * (1.0 + offset / np.maximum(radius, 1e-9))
    path = np.column_stack(
        [centre[0] + outside[:, 0], np.full(len(outside), height), centre[1] + outside[:, 1]]
    )
    return np.concatenate([path, path[:1]])
