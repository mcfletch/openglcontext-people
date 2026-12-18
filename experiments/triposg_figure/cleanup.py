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

__all__ = [
    'find_ground',
    'remove_ground',
    'view_directions',
    'visible_faces',
    'compact',
    'zip_gaps',
    'split_pinches',
    'trim_hem',
]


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
    positions: np.ndarray,
    faces: np.ndarray,
    layer: float = 0.0025,
    search: float = 0.06,
    above: float = 0.03,
    margin: float = 0.025,
    thickness: float = 0.02,
) -> float | None:
    """The height of the ground sheet's upper face, or None where the figure stands on nothing wider than itself.

    The mesh is read in horizontal layers ``layer`` of its height thick, up from the lowest point, within the
    lowest ``search`` of its height.  A sheet is where the outline of the vertices (the convex hull seen from
    above) of the layers so far is at least twice that of the next ``above`` of the height: a sole is as wide as the
    ankle above it, and a sheet is wider than the feet that stand on it.  The layers must also reach past what
    stands on them by ``margin`` of the height on at least three of the four sides: a boot's sole is wider than its
    shaft only forward and back, and a sheet surrounds the feet.  A sheet is thin, at most ``thickness`` of the height
    (a sole and toe box of a boot are several times that).  The answer is the height where the sheet ends.
    """
    low, high = positions[:, 1].min(), positions[:, 1].max()
    height = high - low
    step = layer * height
    used = np.unique(faces)
    index = np.floor((positions[used, 1] - low) / step).astype(int)
    flat = positions[used][:, [0, 2]]
    window = max(1, int(above / layer))
    widest = 0.0
    reach = margin * height
    for i in range(int(min(search, thickness) / layer)):
        widest = max(widest, _hull_area(flat[index == i]))
        over = flat[(index >= i + 1) & (index < i + 1 + window)]
        if (
            widest > 0.0
            and _hull_area(over) * 2.0 <= widest
            and _sides_past(flat[index <= i], over, reach) >= 3
        ):
            return float(low + (i + 1.5) * step)
    return None


def _sides_past(below: np.ndarray, over: np.ndarray, reach: float) -> int:
    """How many of the four sides (min and max of x and z) the points ``below`` extend past those ``over`` them by ``reach``."""
    if len(over) == 0:
        return 0
    return int(
        (below.min(axis=0) < over.min(axis=0) - reach).sum()
        + (below.max(axis=0) > over.max(axis=0) + reach).sum()
    )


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


def view_directions(
    azimuths: int = 36, elevations: tuple[float, ...] = (-10.0, 10.0, 35.0, 65.0)
) -> np.ndarray:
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
    area = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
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
    patch: float = 0.04,
    thin: float = 0.08,
    crevice: float = 0.04,
) -> np.ndarray:
    """A mask over ``faces``: True where a camera far away along one of ``directions`` can see the face.

    The surface is voxelised at ``voxel``.  A face is seen along a direction when it faces that way (the dot
    product of its normal and the direction exceeds ``facing``) and the voxel just outside it has a clear line
    to infinity.  A face whose three vertices are ``protect`` (a mask over the vertices) is always kept.

    The directions are a sample, so a strip of cloth behind a braid or in a crease can be hidden from all of
    them while still being surface, and the walls of a deep pleat are hidden along the whole pleat.  Connected
    pieces of unseen faces are put back when their area is under ``patch`` (in squared units of the mesh) or
    when no point of them is deeper than ``thin`` from the visible surface along the piece, which is to say
    when they are a strip less than about ``2 * thin`` wide.  What stays removed is the wide hidden regions,
    the inside of a garment.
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
    return _restore_small_patches(positions, faces, seen, patch, thin, crevice)


def _restore_small_patches(
    positions: np.ndarray,
    faces: np.ndarray,
    seen: np.ndarray,
    patch: float,
    thin: float,
    crevice: float = 0.0,
) -> np.ndarray:
    """``seen`` with every small or narrow piece of unseen faces, and the faces within ``crevice`` of the visible surface, set back to True."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    hidden = np.nonzero(~seen)[0]
    if not len(hidden):
        return seen
    corners = positions[faces[hidden]]
    area = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    edges = np.sort(
        np.concatenate([faces[hidden][:, [0, 1]], faces[hidden][:, [1, 2]], faces[hidden][:, [2, 0]]]), axis=1
    )
    owner = np.tile(np.arange(len(hidden)), 3)
    _, edge = np.unique(edges, axis=0, return_inverse=True)
    order = np.argsort(edge, kind='stable')
    same = edge[order][1:] == edge[order][:-1]  # two hidden faces on one edge
    left, right = owner[order][:-1][same], owner[order][1:][same]
    count = len(hidden)
    _, piece = connected_components(
        coo_matrix((np.ones(len(left)), (left, right)), shape=(count, count)), directed=False
    )
    size = np.bincount(piece, weights=area)
    shallow, reach = _shallow_pieces(positions, faces, hidden, seen, piece, len(size), thin)
    restore = (size < patch) | shallow
    out = seen.copy()
    out[hidden[restore[piece]]] = True
    out[hidden[reach[faces[hidden]].mean(axis=1) < crevice]] = (
        True  # the mouth of a crevice, whatever lies behind it
    )
    return out


def _shallow_pieces(
    positions: np.ndarray,
    faces: np.ndarray,
    hidden: np.ndarray,
    seen: np.ndarray,
    piece: np.ndarray,
    count: int,
    depth: float,
) -> tuple[np.ndarray, np.ndarray]:
    """A mask over ``count`` pieces of the ``hidden`` faces (``piece`` gives each one's), True where nowhere is deeper than ``depth``, and each vertex's depth.

    Depth is the distance along the surface from the piece's border, the vertices where it meets a face that is
    ``seen``.  A ragged border is long and does not make a wide region shallow, as a ratio of area to border
    length did.  A piece with no border at all (a closed shell that is hidden whole) is infinitely deep.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n = len(positions)
    inner = faces[hidden]
    border = np.intersect1d(np.unique(inner), np.unique(faces[seen]))
    pairs = np.concatenate([inner[:, [0, 1]], inner[:, [1, 2]], inner[:, [2, 0]]])
    length = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    graph = coo_matrix((length, (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    if len(border):
        reach = dijkstra(graph, directed=False, indices=border, min_only=True)
    else:
        reach = np.full(n, np.inf)
    deepest = np.zeros(count)
    np.maximum.at(deepest, np.repeat(piece, 3), reach[inner.reshape(-1)])
    return deepest < depth, reach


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
    band = max(
        band, 3.0 * float(np.median(lengths))
    )  # narrower and a band falls into pieces between its own vertices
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
    skirt = (
        len(section) > 0 and np.ptp(section[:, 0]) > 0.25 * (high - low) and _one_piece(section[:, [0, 2]])
    )
    weight[(share > 0.06) & (share < 0.55)] = 0.2 if skirt else 0.6
    weight[share > 0.86] = 12.0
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


def split_pinches(positions: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The mesh with every vertex whose faces form more than one fan split into one vertex per fan.

    Two strands of cloth that touch at a point share a vertex that no boundary loop can pass through twice.
    After the split each fan has its own copy at the same position, so every open edge belongs to a loop that
    closes.  Vertices inside a surface, and on its plain edge, are unchanged.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    count = len(faces)
    corner = np.arange(3 * count).reshape(count, 3)
    start = faces.reshape(-1)
    end = faces[:, [1, 2, 0]].reshape(-1)
    at_end = corner[:, [1, 2, 0]].reshape(-1)  # the corner of the same face where each edge ends
    key = np.sort(np.stack([start, end], axis=1), axis=1)
    _, edge, edge_count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(edge.reshape(-1), kind='stable')
    pair = np.nonzero(edge_count[edge.reshape(-1)[order]] == 2)[0]
    first = order[pair[::2]]
    second = order[pair[1::2]]  # the other face on the same edge; its edge runs the opposite way
    ties = np.concatenate(
        [
            np.stack([first, at_end[second]], axis=1),  # the start of the first edge is the end of the second
            np.stack([at_end[first], second], axis=1),
        ]
    )
    size = 3 * count
    graph = coo_matrix((np.ones(len(ties)), (ties[:, 0], ties[:, 1])), shape=(size, size))
    _, fan = connected_components(graph, directed=False)
    _, copy = np.unique(np.stack([faces.reshape(-1), fan], axis=1), axis=0, return_inverse=True)
    original = np.empty(copy.max() + 1, dtype=int)
    original[copy.reshape(-1)] = faces.reshape(-1)
    return positions[original], copy.reshape(-1).reshape(count, 3)


def _boundary_loops(faces: np.ndarray) -> list[list[int]]:
    """The open edges of a triangle list as closed vertex cycles, each running the way its faces' edges do.

    A vertex where two loops touch has two ways on; the loop through it takes one and a loop that cannot
    be closed that way is left out.
    """
    both = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    _, inverse, counts = np.unique(np.sort(both, axis=1), axis=0, return_inverse=True, return_counts=True)
    open_edges = both[counts[inverse.reshape(-1)] == 1]
    following = {int(a): int(b) for a, b in open_edges}
    seen: set[int] = set()
    loops = []
    for start in following:
        if start in seen:
            continue
        loop, v = [], start
        while v in following and v not in seen:
            seen.add(v)
            loop.append(v)
            v = following[v]
        if v == start and len(loop) >= 3:
            loops.append(loop)
    return loops


def zip_gaps(
    positions: np.ndarray, faces: np.ndarray, reach: float = 0.05, agree: float = -0.5
) -> tuple[np.ndarray, np.ndarray]:
    """``faces`` with the narrow gaps between open edges closed by triangles, as a zipper closes.

    Round each open boundary, three consecutive boundary vertices form an ear whose closing edge runs from
    the first to the third.  The ear with the shortest closing edge is cut off as a triangle, and the next
    is found from the new boundary, until the shortest is ``reach`` long or more.  Slits, notches and the
    gaps between the strands of a ragged hem are narrower than that and close; a boundary that is a
    hem or an opening is wider, and keeps its shape.  An ear is cut only where its normal and the surface's
    at the middle vertex have a dot product of at least ``agree``: a lip bent into a pleat faces differently
    from the bridge across it, so the default only refuses an ear that folds back on the surface.
    The result is the positions and faces of the mesh after ``split_pinches``, with the new triangles last.
    """
    positions, faces = split_pinches(positions, faces)

    corners = positions[faces]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    along: dict[tuple[int, int], int] = {}
    for f, (a, b, c) in enumerate(faces):
        along[(int(a), int(b))] = f
        along[(int(b), int(c))] = f
        along[(int(c), int(a))] = f
    added: list[tuple[int, int, int]] = []
    for loop in _boundary_loops(faces):
        added.extend(_zip_loop(positions, loop, normal, along, reach, agree))
    if not added:
        return positions, faces
    return positions, np.vstack([faces, np.array(added, dtype=faces.dtype)])


def _zip_loop(
    positions: np.ndarray,
    loop: list[int],
    normal: np.ndarray,
    along: dict[tuple[int, int], int],
    reach: float,
    agree: float,
) -> list[tuple[int, int, int]]:
    """The triangles ``zip_gaps`` cuts from one boundary ``loop``; ``along`` maps a face's directed edge to the face."""
    import heapq

    count = len(loop)
    vertex = np.array(loop)
    before, after = np.roll(np.arange(count), 1), np.roll(np.arange(count), -1)
    behind = np.array(
        [normal[along[(loop[i - 1], loop[i])]] for i in range(count)]
    )  # the face behind each vertex
    ahead = np.array([normal[along[(loop[i], loop[(i + 1) % count])]] for i in range(count)])
    surface = behind + ahead
    surface /= np.maximum(np.linalg.norm(surface, axis=1, keepdims=True), 1e-12)
    alive = np.ones(count, dtype=bool)
    stamp = np.zeros(count, dtype=int)
    heap: list[tuple[float, int, int]] = []
    for i in range(count):
        heapq.heappush(
            heap, (float(np.linalg.norm(positions[vertex[before[i]]] - positions[vertex[after[i]]])), i, 0)
        )
    cut: list[tuple[int, int, int]] = []
    left = count
    while heap and left > 2:
        length, i, version = heapq.heappop(heap)
        if length >= reach:
            break
        if not alive[i] or version != stamp[i]:
            continue
        a, b, c = vertex[before[i]], vertex[i], vertex[after[i]]
        ear = np.cross(positions[b] - positions[c], positions[a] - positions[c])  # the triangle (c, b, a)
        size = np.linalg.norm(ear)
        if size < 1e-14 or (ear / size) @ surface[i] < agree:
            continue
        cut.append((int(c), int(b), int(a)))
        alive[i] = False
        left -= 1
        p, n = before[i], after[i]
        after[p], before[n] = n, p
        for k in (p, n):
            stamp[k] += 1
            span = float(np.linalg.norm(positions[vertex[before[k]]] - positions[vertex[after[k]]]))
            heapq.heappush(heap, (span, k, stamp[k]))
    return cut


def trim_hem(
    positions: np.ndarray,
    faces: np.ndarray,
    window: float = 0.08,
    minimum: float = 1.0,
    margin: float = 0.003,
    snap: float = 0.08,
    strand: float = 0.15,
    open_arc: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """The mesh with the ragged lower edge of each garment made level.

    A hem is an open boundary at least ``minimum`` long.  Its height is taken against the angle round its
    middle, filtered with a circular median over ``window`` of arc and then a moving average over the
    same, and that smooth curve is the new edge: the strands hanging below it are removed, and the edge
    is moved onto it where it is within ``snap`` of it.  Only cloth at the radius of the hem and within ``strand``
    of it along the surface is cut, so the legs and feet inside a skirt are not.  A hem that leaves a gap of more
    than ``open_arc`` radians round its middle (the arc of a cloak) has no height at those angles and is left as it is,
    as are meshes with no such boundary.
    """
    from scipy.ndimage import median_filter, uniform_filter1d

    positions, faces = split_pinches(positions, faces)
    hems = _hem_loops(positions, faces, minimum)
    if not hems:
        return positions, faces
    corners = positions[faces]
    centre_of_face = corners.mean(axis=1)
    keep = np.ones(len(faces), dtype=bool)
    curves = []
    for loop in hems:
        points = positions[loop]
        middle = points[:, [0, 2]].mean(axis=0)
        angle = np.arctan2(points[:, 2] - middle[1], points[:, 0] - middle[0])
        radius = np.linalg.norm(points[:, [0, 2]] - middle, axis=1)
        order = np.argsort(angle)
        sorted_angle = angle[order]
        if np.diff(np.append(sorted_angle, sorted_angle[0] + 2 * np.pi)).max() > open_arc:
            continue  # an arc such as a cloak's hem has no height at the angles where the garment is open
        perimeter = _perimeter(positions, loop)
        samples = max(
            64, int(round(perimeter / 0.01))
        )  # the window is arc length, so the loop is read at even steps
        theta = np.linspace(-np.pi, np.pi, samples, endpoint=False)
        height = np.interp(theta, angle[order], points[order, 1], period=2 * np.pi)
        reach = np.interp(theta, angle[order], radius[order], period=2 * np.pi)
        size = max(3, 2 * int(round(window / 2 / (perimeter / samples))) + 1)
        level = uniform_filter1d(median_filter(height, size=size, mode='wrap'), size=size, mode='wrap')
        curves.append((middle, theta, level, reach))
        there = np.arctan2(centre_of_face[:, 2] - middle[1], centre_of_face[:, 0] - middle[0])
        along = np.linalg.norm(centre_of_face[:, [0, 2]] - middle, axis=1)
        wanted = np.interp(there, theta, level, period=2 * np.pi)
        round_hem = np.interp(there, theta, reach, period=2 * np.pi)
        belongs = _near_loop(
            positions, faces, loop, strand
        )  # strands hang from the hem; feet and legs are further off
        keep &= ~((centre_of_face[:, 1] < wanted - margin) & (along > 0.7 * round_hem) & belongs)
    trimmed = faces[keep]
    for loop in _hem_loops(positions, trimmed, minimum):
        points = positions[loop]
        for middle, theta, level, reach in curves:
            if np.linalg.norm(points[:, [0, 2]].mean(axis=0) - middle) > 0.2 * reach.mean():
                continue
            there = np.arctan2(points[:, 2] - middle[1], points[:, 0] - middle[0])
            target = np.interp(there, theta, level, period=2 * np.pi)
            near = np.abs(positions[loop, 1] - target) < snap  # the lips of a deep notch stay where they are
            positions[np.array(loop)[near], 1] = target[near]
    return compact(positions, trimmed)


def _near_loop(positions: np.ndarray, faces: np.ndarray, loop: list[int], reach: float) -> np.ndarray:
    """A mask over ``faces``: True where the face is within ``reach`` of the vertices of ``loop`` along the surface."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    n = len(positions)
    pairs = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    length = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    graph = coo_matrix((length, (pairs[:, 0], pairs[:, 1])), shape=(n, n)).tocsr()
    distance = dijkstra(graph, directed=False, indices=np.array(loop), min_only=True, limit=reach)
    return distance[faces].mean(axis=1) <= reach


def _hem_loops(positions: np.ndarray, faces: np.ndarray, minimum: float) -> list[list[int]]:
    """The boundary loops at least ``minimum`` long with the cloth above them: lower edges, not a waist or a neckline."""
    below = np.zeros(len(positions))
    count = np.zeros(len(positions))
    rise = positions[faces][:, :, 1].mean(axis=1)[:, None] - positions[faces][:, :, 1]
    np.add.at(below, faces.reshape(-1), rise.reshape(-1))
    np.add.at(count, faces.reshape(-1), 1.0)
    out = []
    for loop in _boundary_loops(faces):
        if _perimeter(positions, loop) >= minimum and (below[loop] / count[loop]).mean() > 0.0:
            out.append(loop)
    return out


def _perimeter(positions: np.ndarray, loop: list[int]) -> float:
    ring = positions[loop]
    return float(np.linalg.norm(ring - np.roll(ring, -1, axis=0), axis=1).sum())
