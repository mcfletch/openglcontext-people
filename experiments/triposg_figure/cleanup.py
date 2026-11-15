"""Tidying a figure mesh that a generative model produced: the ground sheet, and the surfaces nobody sees.

TripoSG returns one welded surface for everything in the picture.  Two parts of it are not figure.  A thin
sheet under the feet stands for the ground, and what is inside the clothes - the second wall of a skirt, the
legs under it - is geometry a game never draws from outside.  ``remove_ground`` cuts the sheet away and caps
the soles; ``visible_faces`` keeps the faces that a camera outside the figure can see.

Meshes are ``positions`` (V, 3) float and ``faces`` (T, 3) int, y up, in metres or any unit that is the same
in all three axes.
"""

from __future__ import annotations

import numpy as np
from opengl_extrusions.tessellate import tessellate

__all__ = ['find_ground', 'remove_ground', 'view_directions', 'visible_faces', 'compact']


def compact(positions: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh without the vertices no face uses, the faces renumbered."""
    used, inverse = np.unique(faces, return_inverse=True)
    return positions[used], inverse.reshape(-1, 3)


def _hull_area(points: np.ndarray) -> float:
    """The area of the convex hull of 2D ``points`` (0 for fewer than three or all on a line)."""
    from scipy.spatial import ConvexHull, QhullError

    if len(points) < 3:
        return 0.0
    try:
        return float(ConvexHull(points).volume)
    except QhullError:
        return 0.0


def find_ground(
    positions: np.ndarray, faces: np.ndarray, layer: float = 0.0025, search: float = 0.06, above: float = 0.03
) -> float | None:
    """The height of the ground sheet's upper face, or None where the figure stands on nothing wider than itself.

    The mesh is read in horizontal layers ``layer`` of its height thick, up from the lowest point, within the
    lowest ``search`` of its height.  A sheet is where the outline of the vertices (the convex hull seen from
    above) of the layers so far is at least twice that of the next ``above`` of the height: a sole is as wide as the
    ankle above it, and a sheet is wider than the feet that stand on it.  The answer is the height where
    the sheet ends.
    """
    low, high = positions[:, 1].min(), positions[:, 1].max()
    height = high - low
    step = layer * height
    used = np.unique(faces)
    index = np.floor((positions[used, 1] - low) / step).astype(int)
    flat = positions[used][:, [0, 2]]
    window = max(1, int(above / layer))
    widest = 0.0
    for i in range(int(search / layer)):
        widest = max(widest, _hull_area(flat[index == i]))
        beyond = _hull_area(flat[(index >= i + 1) & (index < i + 1 + window)])
        if widest > 0.0 and beyond * 2.0 <= widest:
            return float(low + (i + 1.5) * step)
    return None


def _cap(positions: np.ndarray, faces: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangles closing the open loops of a mesh cut at ``height``, facing down, and the vertices they add."""
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    key = np.sort(edges, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    border = edges[counts[inverse.reshape(-1)] == 1]
    on_plane = np.abs(positions[border[:, 0], 1] - height) < 1e-6
    border = border[on_plane & (np.abs(positions[border[:, 1], 1] - height) < 1e-6)]
    if not len(border):
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    following = {int(a): int(b) for a, b in border}
    loops, seen = [], set()
    for start in following:
        if start in seen:
            continue
        loop, v = [], start
        while v not in seen and v in following:
            seen.add(v)
            loop.append(v)
            v = following[v]
        if len(loop) >= 3:
            loops.append(loop)
    rings = [positions[loop][:, [0, 2]] for loop in loops]
    flat = tessellate(rings, winding='odd')
    if not len(flat.triangles):
        return np.zeros((0, 3)), np.zeros((0, 3), int)
    sources = np.concatenate(loops)
    owner = flat.source_index
    points = np.stack([flat.points[:, 0], np.full(len(flat.points), height), flat.points[:, 1]], axis=1)
    reuse = owner >= 0
    points[reuse] = positions[sources[owner[reuse]]]
    triangles = flat.triangles
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    facing = np.cross(b - a, c - a)[:, 1]
    triangles = np.where((facing > 0)[:, None], triangles[:, ::-1], triangles)
    return points, triangles


def remove_ground(positions: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh with the sheet under the feet cut away and the soles closed flat; unchanged where there is none."""
    cut = find_ground(positions, faces)
    if cut is None:
        return positions, faces
    corners = positions[faces]
    height = corners[..., 1]
    above = (height >= cut).all(axis=1)
    straddling = ~above & (height.max(axis=1) > cut)
    kept = list(np.nonzero(above)[0])
    new_points: list[np.ndarray] = []
    new_faces: list[tuple[int, int, int]] = []
    base = len(positions)
    for f in np.nonzero(straddling)[0]:
        polygon = _clip_triangle(corners[f], cut)
        first = base + len(new_points)
        new_points.extend(polygon)
        new_faces.extend((first, first + i, first + i + 1) for i in range(1, len(polygon) - 1))
    stacked = np.vstack([positions, np.array(new_points).reshape(-1, 3)])
    merged = np.vstack([faces[kept], np.array(new_faces, dtype=int).reshape(-1, 3)])
    stacked, merged = _weld(stacked, merged)
    stacked, merged = compact(stacked, merged)
    cap_points, cap_faces = _cap(stacked, merged, cut)
    if len(cap_faces):
        merged = np.vstack([merged, cap_faces + len(stacked)])
        stacked = np.vstack([stacked, cap_points])
        stacked, merged = _weld(stacked, merged)
        stacked, merged = compact(stacked, merged)
    return stacked, merged


def _clip_triangle(corners: np.ndarray, cut: float) -> list[np.ndarray]:
    """The part of a triangle at or above the plane ``y = cut``, as a polygon (3 or 4 points)."""
    out: list[np.ndarray] = []
    for i in range(3):
        a, b = corners[i], corners[(i + 1) % 3]
        a_in, b_in = a[1] >= cut, b[1] >= cut
        if a_in:
            out.append(a)
        if a_in != b_in:
            t = (cut - a[1]) / (b[1] - a[1])
            point = a + t * (b - a)
            point[1] = cut
            out.append(point)
    return out


def _weld(positions: np.ndarray, faces: np.ndarray, digits: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Merge vertices at the same position (to ``digits`` decimals) and drop the faces that collapse."""
    _, first, inverse = np.unique(np.round(positions, digits), axis=0, return_index=True, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    keep = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return positions[first], faces[keep]


def view_directions(azimuths: int = 12, elevations: tuple[float, ...] = (-10.0, 10.0, 35.0, 65.0)) -> np.ndarray:
    """Unit vectors from the figure out to the cameras that count: rings of ``azimuths`` at each elevation (degrees), and straight up.

    Elevations start just below the horizon: a camera lower than that looks up into a skirt, which a game
    does not show.
    """
    out = [[0.0, 1.0, 0.0]]
    for elevation in elevations:
        e = np.radians(elevation)
        for k in range(azimuths):
            a = 2.0 * np.pi * (k + 0.5) / azimuths
            out.append([np.cos(e) * np.cos(a), np.sin(e), np.cos(e) * np.sin(a)])
    return np.array(out)


def _voxelize(positions: np.ndarray, faces: np.ndarray, voxel: float) -> tuple[np.ndarray, np.ndarray]:
    """A boolean grid of the voxels the surface passes through, and the position of voxel (0, 0, 0)."""
    corners = positions[faces]
    origin = positions.min(axis=0) - 4 * voxel
    shape = np.ceil((positions.max(axis=0) + 4 * voxel - origin) / voxel).astype(int) + 1
    grid = np.zeros(shape, dtype=bool)
    area = 0.5 * np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    per_face = np.clip(np.ceil(area / (0.3 * voxel) ** 2).astype(int), 1, 400)
    owner = np.repeat(np.arange(len(faces)), per_face)
    rng = np.random.default_rng(0)
    u, v = rng.random((2, len(owner)))
    flip = u + v > 1.0
    u, v = np.where(flip, 1.0 - u, u), np.where(flip, 1.0 - v, v)
    a, b, c = corners[owner, 0], corners[owner, 1], corners[owner, 2]
    points = a + u[:, None] * (b - a) + v[:, None] * (c - a)
    index = np.floor((points - origin) / voxel).astype(int)
    grid[index[:, 0], index[:, 1], index[:, 2]] = True
    return _dilated(grid), origin


def _dilated(grid: np.ndarray) -> np.ndarray:
    """``grid`` with each voxel's six face neighbours set too: a shell with no diagonal gap for a ray to pass through."""
    out = grid.copy()
    for axis in range(3):
        moved, source = np.moveaxis(out, axis, 0), np.moveaxis(grid, axis, 0)
        moved[1:] |= source[:-1]
        moved[:-1] |= source[1:]
    return out


def _free_along(occupied: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """For each voxel, whether the ray from it along ``direction`` leaves the grid without touching an occupied voxel."""
    axis = int(np.argmax(np.abs(direction)))
    step = 1 if direction[axis] > 0 else -1
    others = [i for i in range(3) if i != axis]
    slope = direction[others] / abs(direction[axis])
    grid = np.moveaxis(occupied, axis, 0)
    free = np.ones_like(grid)
    layers = grid.shape[0]
    order = list(range(layers - 1, -1, -1) if step > 0 else range(layers))
    for i, j in zip(order[1:], order[:-1], strict=True):
        # the ray from layer i goes on to layer j, shifted sideways by the slope
        free[i] = _shift(~grid[j] & free[j], slope)
    return np.moveaxis(free, 0, axis)


def _shift(plane: np.ndarray, slope: np.ndarray) -> np.ndarray:
    """``plane`` read at the neighbouring voxel a ray of ``slope`` per layer lands on; outside the plane is free."""
    dx, dz = int(np.rint(slope[0])), int(np.rint(slope[1]))
    out = np.ones_like(plane)
    nx, nz = plane.shape
    xs = slice(max(0, -dx), min(nx, nx - dx))
    zs = slice(max(0, -dz), min(nz, nz - dz))
    xt = slice(max(0, dx), min(nx, nx + dx))
    zt = slice(max(0, dz), min(nz, nz + dz))
    out[xs, zs] = plane[xt, zt]
    return out


def visible_faces(
    positions: np.ndarray,
    faces: np.ndarray,
    directions: np.ndarray | None = None,
    voxel: float = 0.005,
    facing: float = 0.1,
    protect: np.ndarray | None = None,
) -> np.ndarray:
    """A mask over ``faces``: True where a camera far away along one of ``directions`` can see the face.

    The surface is voxelised at ``voxel``.  A face is seen along a direction when it faces that way (the dot
    product of its normal and the direction exceeds ``facing``) and the voxel just outside it has a clear line
    to infinity.  A face whose three vertices are ``protect`` (a mask over the vertices) is always kept.
    """
    directions = view_directions() if directions is None else directions
    occupied, origin = _voxelize(positions, faces, voxel)
    corners = positions[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    probe = np.floor((corners.mean(axis=1) + normal * 2.5 * voxel - origin) / voxel).astype(int)
    probe = np.clip(probe, 0, np.array(occupied.shape) - 1)
    seen = np.zeros(len(faces), dtype=bool)
    for direction in directions:
        free = _free_along(occupied, direction)
        seen |= (normal @ direction > facing) & free[probe[:, 0], probe[:, 1], probe[:, 2]]
    if protect is not None:
        seen |= protect[faces].all(axis=1)
    return seen


def protected(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """A mask over the vertices that a cull leaves alone: the head, the feet and the ends of limbs above the knee.

    A hand has gaps a few millimetres across, which a voxel grid cannot tell from solid, and nothing hides
    inside a hand.  The head is the top 14 % of the height, feet the lowest 6 %, and the limbs are
    ``limb_ends``, taken above 40 % of the height or in the feet.
    """
    low, high = positions[:, 1].min(), positions[:, 1].max()
    share = (positions[:, 1] - low) / (high - low)
    ends = limb_ends(positions, faces) & ((share > 0.4) | (share < 0.06))
    return ends | (share > 0.86)


def _edges(faces: np.ndarray) -> np.ndarray:
    """The unique undirected edges of a triangle list, (E, 2)."""
    both = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(both, axis=1), axis=0)


def _graph(positions: np.ndarray, edges: np.ndarray):
    from scipy.sparse import coo_matrix

    length = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
    n = len(positions)
    return coo_matrix((length, (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()


def limb_ends(
    positions: np.ndarray,
    faces: np.ndarray,
    band: float = 0.02,
    thin: float = 0.16,
    reach: float = 0.2,
    length: float = 0.25,
) -> np.ndarray:
    """A mask over the vertices: True within ``reach`` of the tip of a limb (hands, feet, the end of a braid).

    The surface is read by geodesic distance from its middle (the vertex nearest the centroid).  The vertices
    are cut into bands ``band`` wide in that distance (at least three median edge lengths); a band's connected piece is thin when the bounding box
    of its vertices is under ``thin`` across, which holds for an arm or a finger and not for a torso or a skirt.
    Thin pieces form a limb when the thin run is at
    least ``length`` long from where it leaves the body to its tip (a ragged hem is thin for a few
    centimetres only), and the vertices within ``reach`` of a tip, measured along the surface, are its end.
    """
    from scipy.sparse.csgraph import connected_components, dijkstra

    used = np.unique(faces)
    edges = _edges(faces)
    graph = _graph(positions, edges)
    lengths = np.linalg.norm(positions[edges[:, 0]] - positions[edges[:, 1]], axis=1)
    band = max(band, 3.0 * float(np.median(lengths)))  # narrower and a band falls into pieces between its own vertices
    root = used[np.argmin(np.linalg.norm(positions[used] - positions[used].mean(axis=0), axis=1))]
    along = dijkstra(graph, directed=False, indices=int(root))
    along[~np.isfinite(along)] = 0.0
    level = np.floor(along / band).astype(int)
    same = level[edges[:, 0]] == level[edges[:, 1]]
    n = len(positions)
    from scipy.sparse import coo_matrix

    inside = edges[same]
    pieces = coo_matrix((np.ones(len(inside)), (inside[:, 0], inside[:, 1])), shape=(n, n))
    count, piece = connected_components(pieces, directed=False)
    thinness = np.zeros(count, dtype=bool)
    order = np.argsort(piece[used], kind='stable')
    starts = np.searchsorted(piece[used][order], np.arange(count + 1))
    for k in range(count):
        members = used[order[starts[k] : starts[k + 1]]]
        if len(members):
            span = positions[members].max(axis=0) - positions[members].min(axis=0)
            thinness[k] = bool(np.linalg.norm(span) < thin)
    limb = np.zeros(n, dtype=bool)
    limb[used] = thinness[piece[used]]
    joined = edges[limb[edges[:, 0]] & limb[edges[:, 1]]]
    # how far the surface runs on outward beyond each thin piece, through the pieces of the next band
    outward = np.zeros(piece.max() + 1)
    steps = joined[level[joined[:, 1]] == level[joined[:, 0]] + 1]
    steps = np.concatenate([steps, joined[level[joined[:, 0]] == level[joined[:, 1]] + 1][:, ::-1]])
    inner, outer = piece[steps[:, 0]], piece[steps[:, 1]]
    first_level = np.zeros(piece.max() + 1, dtype=int)
    first_level[piece[used]] = level[used]
    for k in np.argsort(-first_level[inner], kind='stable'):
        outward[inner[k]] = max(outward[inner[k]], outward[outer[k]] + band)
    inward = np.zeros_like(outward)  # how far the thin run reaches back towards the body from each piece
    for k in np.argsort(first_level[inner], kind='stable'):
        inward[outer[k]] = max(inward[outer[k]], inward[inner[k]] + band)
    long_enough = (inward + outward)[piece] >= length
    return limb & (outward[piece] < reach) & long_enough


def importance(positions: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """A weight per vertex for ``opengl_decimate``'s ``vertex_weight``: the head and the ends of limbs matter, a skirt less.

    Heights are read as shares of the figure's height from the lowest point.  The head is the top 14 %.  The
    lower body is a skirt when its cross-section at a quarter of the height is one piece wider than a
    quarter of the height (legs are two narrower pieces); a skirt weighs 0.2 and legs 0.6.  The ends of limbs
    (``limb_ends``) weigh 5, except below 40 % of the height where there is a skirt.
    """
    weight = np.ones(len(positions))
    low, high = positions[:, 1].min(), positions[:, 1].max()
    share = (positions[:, 1] - low) / (high - low)
    used = np.unique(faces)
    section = positions[used][np.abs(share[used] - 0.25) < 0.01]
    skirt = len(section) > 0 and np.ptp(section[:, 0]) > 0.25 * (high - low) and _one_piece(section[:, [0, 2]])
    weight[(share > 0.06) & (share < 0.55)] = 0.2 if skirt else 0.6
    weight[share > 0.86] = 3.0
    ends = limb_ends(positions, faces)
    if skirt:
        ends &= share > 0.4  # the fringe of a hem is thin too
    weight[ends] = 5.0
    return weight


def _one_piece(points: np.ndarray, gap: float = 0.06) -> bool:
    """True where ``points`` form one connected cloud, two points being joined when closer than ``gap``."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(points).query_pairs(gap, output_type='ndarray')
    from scipy.sparse import coo_matrix

    n = len(points)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    count, _ = connected_components(graph, directed=False)
    return count == 1
