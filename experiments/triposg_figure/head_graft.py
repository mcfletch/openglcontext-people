"""A head generated from the head's own picture, joined to the body generated from the whole photograph.

The body model sees a head a few dozen pixels across, so its face is a lump.  The same generator given the head
alone, from the ``restore`` view of ``face_views.py``, models eyes, nose and lips.  ``graft`` registers that
head mesh to the body's head (``register``), cuts both meshes at a horizontal plane through the neck, reduces the
head and bridges the two open boundaries with a strip of triangles (``bridge``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

__all__ = [
    'boundary_loops',
    'bridge',
    'collar_faces',
    'collar_zone',
    'figure_path',
    'graft',
    'labels_path',
    'quietest_plane',
    'register',
    'slice_open',
    'smooth_region',
]


def figure_path(work: Path) -> Path:
    """``figure_head.glb`` in the directory ``work`` where the head has been grafted, otherwise ``figure.glb``."""
    grafted = work / 'figure_head.glb'
    return grafted if grafted.exists() else work / 'figure.glb'


def labels_path(work: Path) -> Path:
    """``face_labels_head.npy`` in ``work`` where the head has been grafted, otherwise ``face_labels.npy``: the labels of the mesh ``figure_path`` gives."""
    return work / ('face_labels_head.npy' if (work / 'figure_head.glb').exists() else 'face_labels.npy')


def _similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """(scale, rotation, translation) of the least-squares similarity taking ``source`` onto ``target`` (matched rows)."""
    mean_s, mean_t = source.mean(axis=0), target.mean(axis=0)
    a, b = source - mean_s, target - mean_t
    left, spread, right = np.linalg.svd(b.T @ a / len(source))
    flip = np.diag([1.0, 1.0, np.sign(np.linalg.det(left @ right))])
    rotation = left @ flip @ right
    scale = float((spread * np.diag(flip)).sum() * len(source) / (a**2).sum())
    return scale, rotation, mean_t - scale * rotation @ mean_s


def register(
    head: trimesh.Trimesh,
    body: trimesh.Trimesh,
    centre: np.ndarray,
    radius: float,
    *,
    keep: float = 0.7,
    rounds: int = 40,
    samples: int = 60000,
    starts: int = 11,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """(scale, rotation, translation, error) taking ``head`` onto the part of ``body`` within ``radius`` of ``centre``.

    Trimmed iterative closest point: each round matches every body point to the nearest head point and fits a
    similarity to the closest ``keep`` share of the pairs, so the shoulders the head mesh carries and the body's
    head lacks do not pull the fit.  Starts from a grid of scales and keeps the one with the least mean distance;
    ``samples`` points are taken from each surface and ``starts`` scales tried; ``error`` is that distance in the meshes' units.  Both meshes face +z and stand upright, so no rotation is searched for.
    """
    source = np.asarray(trimesh.sample.sample_surface(head, samples, seed=1)[0])
    surface = np.asarray(trimesh.sample.sample_surface(body, samples, seed=2)[0])
    target = surface[np.linalg.norm(surface - centre, axis=1) < radius]
    best: tuple[float, float, np.ndarray, np.ndarray] | None = None
    for first in np.linspace(0.5, 1.5, starts) * 0.7 * radius:
        scale, rotation = first, np.eye(3)
        move = np.array([centre[0], target[:, 1].max() - scale * source[:, 1].max(), centre[2]])
        move -= (
            scale
            * source[source[:, 1] > np.quantile(source[:, 1], 0.7)].mean(axis=0)
            * np.array([1.0, 0.0, 1.0])
        )
        error = np.inf
        for _ in range(rounds):
            moved = scale * source @ rotation.T + move
            distance, nearest = cKDTree(moved).query(target)
            close = distance < np.quantile(distance, keep)
            scale, rotation, move = _similarity(source[nearest[close]], target[close])
            error = float(distance[close].mean())
        if best is None or error < best[0]:
            best = (error, scale, rotation, move)
    assert best is not None
    return best[1], best[2], best[3], best[0]


def slice_open(
    positions: np.ndarray, faces: np.ndarray, height: float, above: bool
) -> tuple[np.ndarray, np.ndarray]:
    """The part of the mesh above (or below) the plane ``y = height``, cut exactly on it and left open.

    A triangle crossing the plane is clipped to it; vertices made on the plane are shared by the triangles that meet along the cut edge.
    """
    welded = trimesh.Trimesh(positions, faces, process=False)
    welded.merge_vertices()
    positions, faces = np.asarray(welded.vertices, float), np.asarray(welded.faces)
    signed = (positions[:, 1] - height) * (1.0 if above else -1.0)
    inside = signed >= 0.0
    corners = inside[faces]
    count = corners.sum(axis=1)
    whole = faces[count == 3]
    out_positions = [positions]
    made: dict[tuple[int, int], int] = {}
    total = len(positions)
    pieces = [whole]

    def crossing(a: int, b: int) -> int:
        nonlocal total
        key = (min(a, b), max(a, b))
        if key not in made:
            along = signed[a] / (signed[a] - signed[b])
            out_positions.append((positions[a] + along * (positions[b] - positions[a]))[None])
            made[key] = total
            total += 1
        return made[key]

    clipped = []
    for triangle, state in zip(
        faces[(count == 1) | (count == 2)], corners[(count == 1) | (count == 2)], strict=True
    ):
        order = [(triangle[k], triangle[(k + 1) % 3], state[k], state[(k + 1) % 3]) for k in range(3)]
        polygon = []
        for a, b, inside_a, inside_b in order:
            if inside_a:
                polygon.append(int(a))
            if inside_a != inside_b:
                polygon.append(crossing(int(a), int(b)))
        clipped.extend((polygon[0], polygon[k], polygon[k + 1]) for k in range(1, len(polygon) - 1))
    if clipped:
        pieces.append(np.array(clipped))
    kept = np.vstack(pieces)
    used, inverse = np.unique(kept, return_inverse=True)
    return np.vstack(out_positions)[used], inverse.reshape(-1, 3)


def boundary_loops(faces: np.ndarray) -> list[np.ndarray]:
    """The closed boundary loops of an open mesh, each a vertex-index array in the direction the faces run along it."""
    following: dict[int, list[int]] = {}
    count: dict[tuple[int, int], int] = {}
    for triangle in faces:
        for k in range(3):
            a, b = int(triangle[k]), int(triangle[(k + 1) % 3])
            count[(a, b)] = count.get((a, b), 0) + 1
    for (a, b), _ in count.items():
        if (b, a) not in count:
            following.setdefault(a, []).append(b)
    loops = []
    while following:
        start = next(iter(following))
        loop, here = [start], start
        while True:
            options = following.get(here)
            if not options:
                break
            there = options.pop()
            if not options:
                del following[here]
            if there == start:
                break
            loop.append(there)
            here = there
        if len(loop) >= 3:
            loops.append(np.array(loop))
    return loops


def _area(points: np.ndarray, axis: np.ndarray | None = None) -> float:
    """The signed area of the loop ``points`` seen along ``axis`` (the y axis by default)."""
    direction = np.array([0.0, 1.0, 0.0]) if axis is None else np.asarray(axis, float)
    return 0.5 * float(np.cross(points, np.roll(points, -1, axis=0)).sum(axis=0) @ direction)


def bridge(
    positions: np.ndarray, upper: np.ndarray, lower: np.ndarray, axis: np.ndarray | None = None
) -> np.ndarray:
    """Triangles joining loop ``upper`` to loop ``lower`` (vertex indices into ``positions``, each as ``boundary_loops`` gives them).

    The strip advances along whichever loop gives the shorter next edge, starting from the nearest pair.  Its
    triangles run against each loop's own direction, so each joins the surface it borders.  ``axis`` is the direction the loops
    run round (the y axis by default).
    """
    reverse = _area(positions[upper], axis) * _area(positions[lower], axis) < 0
    if reverse:
        lower = lower[
            ::-1
        ]  # two surfaces cut apart run opposite ways along the cut; the strip walks both the same way
    i = 0
    j = int(np.argmin(np.linalg.norm(positions[lower] - positions[upper[0]], axis=1)))
    steps_i = steps_j = 0
    triangles = []
    while steps_i < len(upper) or steps_j < len(lower):
        a, a_next = upper[i], upper[(i + 1) % len(upper)]
        b, b_next = lower[j], lower[(j + 1) % len(lower)]
        take_upper = steps_j >= len(lower) or (
            steps_i < len(upper)
            and np.linalg.norm(positions[a_next] - positions[b])
            <= np.linalg.norm(positions[a] - positions[b_next])
        )
        if take_upper:
            triangles.append((a_next, a, b))
            i, steps_i = (i + 1) % len(upper), steps_i + 1
        else:
            triangles.append((b, b_next, a) if reverse else (b_next, b, a))
            j, steps_j = (j + 1) % len(lower), steps_j + 1
    return np.array(triangles)


def _cap(positions: np.ndarray, loop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The loop closed by a fan to its centre: (positions with the centre appended, the fan's faces)."""
    middle = positions[loop].mean(axis=0)
    centre = len(positions)
    fan = np.array([(loop[(k + 1) % len(loop)], loop[k], centre) for k in range(len(loop))])
    return np.vstack([positions, middle]), fan


def quietest_plane(positions: np.ndarray, faces: np.ndarray, heights: np.ndarray) -> float:
    """The height among ``heights`` at which the plane ``y = height`` crosses the mesh in the fewest closed loops, the highest of them where several tie.

    A cut through the neck is one loop; a cut through hair that hangs to the shoulders, or a hood, is several, and each loop of the body without a head
    loop to meet is closed by a fan.
    """
    best, best_count = float(heights[0]), None
    for height in sorted(heights, reverse=True):
        cut_positions, cut_faces = slice_open(positions, faces, float(height), above=False)
        count = sum(
            1 for loop in boundary_loops(cut_faces) if np.abs(cut_positions[loop][:, 1] - height).max() < 1e-6
        )
        if best_count is None or count < best_count:
            best, best_count = float(height), count
    return best


def smooth_region(
    positions: np.ndarray,
    faces: np.ndarray,
    selected: np.ndarray,
    iterations: int = 8,
    shrink: float = 0.5,
    inflate: float = -0.53,
) -> np.ndarray:
    """``positions`` with the ``selected`` vertices (a boolean per vertex) smoothed by Taubin's filter: ``iterations`` of a step toward the mean of the neighbours by ``shrink`` and one away by ``inflate``, the others held.

    Strands of hair that a generator models as sheets and shards crumple the surface; the filter takes the roughness out and gives back the volume it takes in.
    """
    out = np.asarray(positions, float).copy()
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.vstack([edges, edges[:, ::-1]])
    count = np.bincount(edges[:, 0], minlength=len(out)).astype(float)
    for _ in range(iterations):
        for factor in (shrink, inflate):
            total = np.zeros_like(out)
            np.add.at(total, edges[:, 0], out[edges[:, 1]])
            mean = total / np.maximum(count, 1.0)[:, None]
            step = np.where(selected[:, None] & (count[:, None] > 0), factor * (mean - out), 0.0)
            out = out + step
    return out


def collar_faces(
    positions: np.ndarray,
    faces: np.ndarray,
    garment: np.ndarray,
    low: float,
    high: float,
    axis: np.ndarray,
    radius: float,
) -> np.ndarray:
    """A boolean per face: a ``garment`` face with a vertex above the plane ``y = low`` and its centre below ``high`` and beyond ``radius`` of ``axis`` (the (x, z) of the head).

    A collar or a scarf round the neck rises past the neck cut, and the cut that slices it leaves a flat ledge: these faces are kept whole.  ``radius`` is the neck's, ``high`` the chin's.
    """
    triangle = positions[faces]
    centre = triangle.mean(axis=1)
    lateral = np.linalg.norm(centre[:, [0, 2]] - axis, axis=1)
    return garment & (triangle[:, :, 1].max(axis=1) > low) & (centre[:, 1] < high) & (lateral > radius)


def collar_zone(
    positions: np.ndarray, faces: np.ndarray, high: float, axis: np.ndarray, radius: float
) -> np.ndarray:
    """A boolean per face: its centre lies below ``high`` and beyond ``radius`` of ``axis``.

    A head generated from a picture carries the collar and shoulders the picture shows, as the generator guessed them; this finds those of the head that the body's own replace.
    """
    centre = positions[faces].mean(axis=1)
    return (centre[:, 1] < high) & (np.linalg.norm(centre[:, [0, 2]] - axis, axis=1) > radius)


def graft(
    body: tuple[np.ndarray, np.ndarray],
    head: tuple[np.ndarray, np.ndarray],
    height: float,
    reduce_head,
    *,
    reach: float = 0.15,
    keep: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """(positions, faces, report): ``body`` below the plane ``y = height`` and ``head`` above it, joined.  The faces of ``body`` that ``keep`` (a boolean per face, ``collar_faces`` gives one) marks are kept whole, whatever side of the plane they lie.

    ``head`` is already registered to the body's frame; ``reduce_head(positions, faces)`` reduces its open
    part before the loops are read.  A loop of one side with no loop of the other whose centre lies within ``reach`` of its own is closed by a fan; a loop is bridged to the nearest centre, so the
    neck and a ring of hair round it, concentric and of different sizes, are joined.
    """
    kept = body[1][keep] if keep is not None and keep.any() else None
    low_p, low_f = slice_open(body[0], body[1] if kept is None else body[1][~keep], height, above=False)
    high_p, high_f = slice_open(head[0], head[1], height, above=True)
    high_p, high_f = reduce_head(high_p, high_f)
    positions = np.vstack([low_p, high_p])
    faces = np.vstack([low_f, high_f + len(low_p)])
    low_loops = boundary_loops(low_f)
    high_loops = [loop + len(low_p) for loop in boundary_loops(high_f)]
    # only the loops lying in the plane are the cut; any other boundary of the body (a hem) stays open
    flat = lambda loop: np.abs(positions[loop][:, 1] - height).max() < 0.02  # noqa: E731
    low_loops = [loop for loop in low_loops if flat(loop)]
    high_loops = [loop for loop in high_loops if flat(loop)]
    strips = []
    unmatched = {'body': 0, 'head': 0}
    free_low = list(range(len(low_loops)))
    for loop in sorted(high_loops, key=lambda l: -abs(_area(positions[l]))):
        middle = positions[loop].mean(axis=0)
        costs = [(float(np.linalg.norm(positions[low_loops[k]].mean(axis=0) - middle)), k) for k in free_low]
        if costs and min(costs)[0] <= reach:
            k = min(costs)[1]
            free_low.remove(k)
            strips.append(bridge(positions, loop, low_loops[k]))
        else:
            positions, fan = _cap(positions, loop)
            strips.append(fan)
            unmatched['head'] += 1
    for k in free_low:
        positions, fan = _cap(positions, low_loops[k])
        strips.append(fan)
        unmatched['body'] += 1
    report = {'body_loops': len(low_loops), 'head_loops': len(high_loops), 'unmatched': unmatched}
    pieces = [faces, *strips]
    if kept is not None:
        used, inverse = np.unique(kept, return_inverse=True)
        pieces.append(inverse.reshape(-1, 3) + len(positions))
        positions = np.vstack([positions, body[0][used]])
    return positions, np.vstack(pieces), report
