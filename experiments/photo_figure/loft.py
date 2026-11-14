"""A skirt or robe as a loft from the waist to a hem, found in the silhouettes.

Where the person's silhouette fills the gap between the legs below the crotch, cloth hangs there.  ``find_hem`` says where it ends, ``profile`` gives
the ring of the cloth at each height from the width of the silhouette, and ``loft`` is the closed surface through those rings.  Its colour is
projected from the photographs, front and back.
"""

from __future__ import annotations

import numpy as np


def gap_runs(row: np.ndarray) -> list[tuple[int, int]]:
    """The (first, last + 1) columns of each run of False in ``row`` that has True on both sides."""
    on = np.nonzero(row)[0]
    if len(on) < 2:
        return []
    inner = ~row[on[0] : on[-1] + 1]
    edges = np.diff(np.concatenate([[0], inner.view(np.int8), [0]]))
    starts, stops = np.nonzero(edges == 1)[0], np.nonzero(edges == -1)[0]
    return [(on[0] + s, on[0] + e) for s, e in zip(starts, stops, strict=True)]


def blob(row: np.ndarray, middle: int) -> tuple[int, int] | None:
    """The (first, last + 1) columns of the run of True in ``row`` that contains column ``middle`` (or the nearest run within 3 columns)."""
    for column in (middle, middle - 1, middle + 1, middle - 2, middle + 2, middle - 3, middle + 3):
        if 0 <= column < len(row) and row[column]:
            lo = column
            while lo > 0 and row[lo - 1]:
                lo -= 1
            hi = column + 1
            while hi < len(row) and row[hi]:
                hi += 1
            return lo, hi
    return None


def find_skirt(
    person: np.ndarray, hips: int, middle: int, ratio: float = 0.8, deep: float = 0.22, holes: int = 3
) -> tuple[int, int] | None:
    """(first row, hem row) of a skirt or robe in the person's mask, or None.

    Rows increase downward; ``hips`` is the row of the hip joints and ``middle`` the column of the figure's middle line.  Below the hips, cloth hangs where
    the silhouette through the middle line has no gap (the legs show background between them) and is at least ``ratio`` as wide as at the hips (legs
    together are narrower).  It counts as a skirt when it runs ``deep`` of the person's height below the hips, past the knees; a hem may skip ``holes`` rows.
    """
    rows = np.nonzero(person.any(1))[0]
    height = rows.max() - rows.min() + 1
    reference = blob(
        person[hips - max(1, int(0.02 * height))], middle
    )  # the pelvis, just above the hip joints
    if reference is None:
        return None
    wide = ratio * (reference[1] - reference[0])
    last, misses = None, 0
    for r in range(hips, rows.max() + 1):
        found = blob(person[r], middle)
        gap = any(first <= middle < stop for first, stop in gap_runs(person[r]))
        if found is not None and not gap and found[1] - found[0] >= wide:
            last, misses = r, 0
        else:
            misses += 1
            if misses > holes:
                break
    if last is None or last - hips + 1 < deep * height:
        return None
    return hips, last


def smoothed(values: np.ndarray, passes: int = 3) -> np.ndarray:
    for _ in range(passes):
        padded = np.concatenate([values[:1], values, values[-1:]])
        values = (padded[:-2] + 2 * padded[1:-1] + padded[2:]) / 4
    return values


def profile(
    person: np.ndarray,
    camera,
    top: float,
    hem: float,
    body: np.ndarray,
    step: float = 0.025,
    clearance: float = 0.02,
    depth: float = 0.78,
    opens: int = 9,
    side: tuple[np.ndarray, object] | None = None,
) -> dict[str, np.ndarray]:
    """The rings of the cloth from height ``top`` down to ``hem`` (metres): {'y', 'a' half-width, 'x' centre, 'b' half-depth, 'z' centre}, ordered top to bottom.

    The half-width and the middle at each height are the person's silhouette's in ``camera`` (a ``silhouette.Camera`` for the mask ``person``); the cloth
    is no narrower than the rest-pose ``body`` (vertices, height up) plus ``clearance``, and its half-depth is ``depth`` of its half-width or the body's plus
    ``clearance``, whichever is more.  ``side`` (the person's mask in a side view and its ``Camera``) gives the half-depth and the middle in z at each height
    in place of ``depth``.  The first ``opens`` rings go from the body's own size to that.
    """
    ys = np.linspace(top, hem, max(2, int(np.ceil((top - hem) / step)) + 1))
    a, x, b, z = [], [], [], []
    own_a, own_b = [], []  # the body's own half-width and half-depth at each height
    for y in ys:
        row = int(np.clip(round(camera.ground - camera.scale * y), 0, person.shape[0] - 1))
        found = blob(person[row], int(round(camera.cx)))
        near = body[np.abs(body[:, 1] - y) < 0.03]
        if found is not None:
            left, right = (found[0] - camera.cx) / camera.scale, (found[1] - camera.cx) / camera.scale
            if camera.view == 'back':
                left, right = -right, -left
        else:
            left = right = 0.0
        centre, half = 0.5 * (left + right), 0.5 * (right - left)
        if len(near):
            held = float(np.abs(near[:, 0] - centre).max()) + clearance
            half = max(half, held)
            zc, zh = (
                0.5 * float(near[:, 2].min() + near[:, 2].max()),
                0.5 * float(near[:, 2].max() - near[:, 2].min()),
            )
        else:
            held, zc, zh = half, 0.0, 0.0
        own_a.append(held)
        own_b.append(zh + clearance)
        a.append(half)
        x.append(centre)
        deep, zmid = depth * half, zc
        if side is not None:
            mask, cam = side
            line = int(np.clip(round(cam.ground - cam.scale * y), 0, mask.shape[0] - 1))
            span = blob(mask[line], int(round(cam.cx + cam.scale * zc)))
            if span is not None:
                near_z, far_z = (span[0] - cam.cx) / cam.scale, (span[1] - cam.cx) / cam.scale
                deep, zmid = 0.5 * (far_z - near_z), 0.5 * (near_z + far_z)
        b.append(max(deep, zh + clearance))
        z.append(zmid)
    ramp = np.clip(
        np.arange(len(ys)) / float(opens), 0.0, 1.0
    )  # the first rings hug the body and the cloth opens below them
    a_out = np.array(own_a) + ramp * (np.array(a) - np.array(own_a))
    b_out = np.array(own_b) + ramp * (np.array(b) - np.array(own_b))
    return {
        'y': ys,
        'a': smoothed(a_out, 6),
        'x': smoothed(np.array(x)),
        'b': smoothed(b_out, 6),
        'z': smoothed(np.array(z)),
    }


def ring_points(rings: dict[str, np.ndarray], angle: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """The points at ``angle`` (radians from +x, towards +z) on each ring: (rings, angles, 3)."""
    c, s = np.cos(angle)[None, :], np.sin(angle)[None, :]
    return np.stack(
        [
            rings['x'][:, None] + scale * rings['a'][:, None] * c,
            np.repeat(rings['y'][:, None], len(angle), 1),
            rings['z'][:, None] + scale * rings['b'][:, None] * s,
        ],
        axis=2,
    )


def loft(rings: dict[str, np.ndarray], around: int = 40) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(positions, triangles, uv with v up) of the open tube through the rings; one extra column of vertices carries the seam."""
    angle = np.linspace(0.0, 2.0 * np.pi, around + 1)
    points = ring_points(rings, angle)
    n = len(rings['y'])
    positions = points.reshape(-1, 3)
    uv = np.stack(
        [np.tile(np.linspace(0, 1, around + 1), n), np.repeat(1.0 - np.linspace(0, 1, n), around + 1)], axis=1
    )
    triangles = []
    for i in range(n - 1):
        for j in range(around):
            a, b = i * (around + 1) + j, i * (around + 1) + j + 1
            c, d = a + around + 1, b + around + 1
            triangles += [(a, c, b), (b, c, d)]
    return positions, np.array(triangles), uv


def run_edges(mask: np.ndarray, middle: int) -> tuple[np.ndarray, np.ndarray]:
    """The (first, last + 1) column of the run of ``mask`` containing column ``middle`` in each row; a row with none gets (0, width)."""
    lo, hi = np.zeros(len(mask), int), np.full(len(mask), mask.shape[1])
    for r in range(len(mask)):
        found = blob(mask[r], middle)
        if found is not None:
            lo[r], hi[r] = found
    return lo, hi


def colours(
    rings: dict[str, np.ndarray], views: list, width: int = 256, height: int = 256, inset: float = 0.97
) -> np.ndarray:
    """The picture (height by width by 3, uint8; rows top ring first) of the cloth: each texel from the photograph of the view it faces.

    A ``views`` entry has ``camera``, ``photo`` and ``mask`` (the person's pixels).  A texel at angle ``theta`` round the cloth, at the height of a row
    of the photograph, takes the pixel that lies the same share ``cos(theta)`` of the way across the cloth's run of that row (``inset`` of its half-width
    keeps clear of the edge), so the picture covers the whole cloth in the photograph however wide the shell is.  A texel facing +z takes the front view
    and one facing -z the back view, blended where it faces neither; with one view only, that view serves both sides.
    """
    t = np.linspace(0, 1, height)
    y = np.interp(t, np.linspace(0, 1, len(rings['y'])), rings['y'])
    angle = np.linspace(0.0, 2.0 * np.pi, width, endpoint=False)
    facing = np.sin(angle)[None, :]  # +1 faces +z, the front
    total = np.zeros((height, width))
    out = np.zeros((height, width, 3))
    by_name = {v.camera.view: v for v in views}
    for name, weight in (
        ('front', np.clip(facing, 0, 1) ** 2 + 1e-3),
        ('back', np.clip(-facing, 0, 1) ** 2 + 1e-3),
    ):
        view = by_name.get(name) or views[0]
        camera = view.camera
        rows = np.clip(np.rint(camera.ground - camera.scale * y).astype(int), 0, view.photo.shape[0] - 1)
        lo, hi = run_edges(view.mask, int(round(camera.cx)))
        centre, half = 0.5 * (lo[rows] + hi[rows] - 1), 0.5 * (hi[rows] - lo[rows] - 1) * inset
        sign = 1.0 if camera.view == 'front' else -1.0
        cols = np.clip(
            np.rint(centre[:, None] + sign * np.cos(angle)[None, :] * half[:, None]).astype(int),
            0,
            view.photo.shape[1] - 1,
        )
        picked = view.photo[rows[:, None], cols]
        w = np.broadcast_to(weight, (height, width))
        out += w[:, :, None] * picked
        total += w
    return np.clip(out / total[:, :, None], 0, 255).astype(np.uint8)
