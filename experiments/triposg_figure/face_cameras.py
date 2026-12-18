"""Orthographic cameras for generated head pictures, from face landmarks lifted onto the mesh.

A landmark of the photograph's face is lifted onto the mesh through the front camera, which gives it a 3D position.  The same landmark in a generated
head picture (turned 45 degrees, or sharper) is a pixel, and ``camera_from_pixels`` finds the rotation, scale and shift of the orthographic camera
that puts the first on the second.  ``fit_face_cameras`` does this for each picture of a corpus figure and writes ``face_cameras.json``.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    'camera_from_pixels',
    'lift_render_landmarks',
    'plausible',
    'project',
    'render_camera',
    'residual',
    'silhouette_pairs',
    'warp_field',
    'warp_picture',
    'yaw_camera',
]


TURNED_LIMIT = 18.0  # the landmark residual, in pixels of 832, beyond which a turned picture is not trusted: a generated turn that is not the head's own


def camera_from_pixels(
    points: np.ndarray, pixels: np.ndarray, size: int, iterations: int = 8
) -> tuple[np.ndarray, float, np.ndarray]:
    """(rotation, scale, centre) of the orthographic camera that projects ``points`` (N, 3) onto ``pixels`` (N, 2, columns and rows).

    The rotation's rows are the camera's x (right), y (up) and z (towards the viewer) axes in the mesh's frame, the scale is pixels per unit and the
    centre the mesh-frame (x', y') seen at the middle of a ``size`` square picture, the convention of ``labels.FrontCamera`` for the rotated mesh.  The
    camera is an affine map fitted by least squares with a robust reweighting that discounts the points the picture disagrees with, then made
    orthonormal.
    """
    homogeneous = np.column_stack([points, np.ones(len(points))])
    weights = np.ones(len(points))
    for _ in range(iterations):
        root = np.sqrt(weights)[:, None]
        solution, *_ = np.linalg.lstsq(homogeneous * root, pixels * root, rcond=None)
        error = np.linalg.norm(homogeneous @ solution - pixels, axis=1)
        sigma = 2.0 * np.median(error) + 1e-6
        weights = 1.0 / (1.0 + (error / sigma) ** 2)
    affine = solution[:3].T
    left, spread, right = np.linalg.svd(affine, full_matrices=False)
    axes = left @ right  # two orthonormal rows: the image's column and row directions in the mesh's frame
    scale = float(spread.mean())
    # making the map orthonormal changed it, and a shift fitted to the old one is wrong at points far from the origin: solve it again
    shift = (weights[:, None] * (pixels - points @ (scale * axes).T)).sum(axis=0) / weights.sum()
    x_axis, y_axis = axes[0], -axes[1]
    rotation = np.stack([x_axis, y_axis, np.cross(x_axis, y_axis)])
    centre = np.array([(size / 2.0 - shift[0]) / scale, (shift[1] - size / 2.0) / scale])
    return rotation, scale, centre


def yaw_camera(
    points: np.ndarray,
    pixels: np.ndarray,
    size: int,
    base: np.ndarray,
    limits: tuple[float, float] = (-90.0, 90.0),
) -> tuple[np.ndarray, float, np.ndarray]:
    """(rotation, scale, centre) of the camera ``base`` turned about the vertical axis, the turn that fits ``pixels`` best.

    A picture of the head turned to the side shows the same head with the same tilt, so the camera differs from ``base`` (the
    head's own picture) by a yaw alone.  Pitch and roll fitted from landmarks that all lie on one face are loose, and a point
    far behind the face, an ear, moves by that error times its depth.  For each yaw the scale and shift are linear least
    squares, and the yaw, in degrees within ``limits``, is found by a search at one degree refined by a bounded minimisation.  The error that is
    minimised is the mean of the smaller four fifths of the pixel distances, which the odd landmark does not move.
    """
    from scipy.optimize import minimize_scalar

    def fit(yaw: float) -> tuple[float, np.ndarray, np.ndarray, float]:
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]) @ base
        turned = points @ rotation.T
        # column = size/2 + k*x - k*cx, row = size/2 - k*y + k*cy: linear in (k, k*cx, k*cy)
        rows = len(points)
        design = np.zeros((2 * rows, 3))
        target = np.empty(2 * rows)
        design[:rows, 0], design[:rows, 1], target[:rows] = turned[:, 0], -1.0, pixels[:, 0] - size / 2.0
        design[rows:, 0], design[rows:, 2], target[rows:] = -turned[:, 1], 1.0, pixels[:, 1] - size / 2.0
        solution = np.linalg.lstsq(design, target, rcond=None)[0]
        distance = np.sort(np.abs(design @ solution - target))
        error = float(distance[: int(0.8 * len(distance))].mean())
        return solution[0], rotation, np.array([solution[1] / solution[0], solution[2] / solution[0]]), error

    grid = np.radians(np.arange(limits[0], limits[1] + 0.5, 1.0))
    best = grid[int(np.argmin([fit(y)[3] for y in grid]))]
    refined = minimize_scalar(
        lambda y: fit(y)[3],
        bounds=(max(best - np.radians(1), grid[0]), min(best + np.radians(1), grid[-1])),
        method='bounded',
    )
    scale, rotation, centre, _ = fit(float(refined.x))
    return rotation, float(scale), centre


def lift_render_landmarks(landmarks: np.ndarray, render: dict) -> tuple[np.ndarray, np.ndarray]:
    """(points, index): the 3D positions in the body's frame of the landmarks found on ``head_render.png``, and which rows of ``landmarks`` they are.

    ``landmarks`` are the pixels the face landmarker found on the grey render of the grafted head; ``render`` is
    ``head_render.npz`` as a dict.  Each landmark takes its depth from the render's depth image, and the head's registration
    carries it to the body's frame.  A landmark outside the head's silhouette is dropped.
    """
    scale, cx, cy, size = (float(v) for v in render['camera'])
    columns, rows = landmarks[:, 0], landmarks[:, 1]
    inside = (columns >= 0) & (columns < size) & (rows >= 0) & (rows < size)
    index = np.nonzero(inside)[0]
    index = index[render['covered'][rows[index].astype(int), columns[index].astype(int)]]
    depth = render['depth'][rows[index].astype(int), columns[index].astype(int)]
    head_points = np.column_stack(
        [cx + (columns[index] - size / 2.0) / scale, cy - (rows[index] - size / 2.0) / scale, depth]
    )
    body_points = float(render['scale']) * head_points @ np.asarray(render['rotation']).T + render['shift']
    return body_points, index


def render_camera(render: dict, size: int) -> tuple[np.ndarray, float, np.ndarray]:
    """(rotation, scale, centre) in the form ``camera_from_pixels`` answers, for the picture the head was modelled from.

    The head mesh was generated from its restored picture, so the camera that lays the mesh's silhouette over the picture's
    (``graft_head.render_head``, recorded in ``render``) is the picture's camera.  The camera is in the head mesh's own frame;
    this carries it to the body's frame through the registration, for a picture of ``size`` pixels.
    """
    scale, cx, cy, render_size = (float(v) for v in render['camera'])
    registration = float(render['scale'])
    rotation = np.asarray(render['rotation']).T
    moved = rotation @ np.asarray(render['shift'])
    centre = np.array([moved[0] + registration * cx, moved[1] + registration * cy])
    return rotation, scale / registration * size / render_size, centre


def project(
    points: np.ndarray, rotation: np.ndarray, scale: float, centre: np.ndarray, size: int
) -> np.ndarray:
    """The (column, row) of each of ``points`` (N, 3) seen through the camera ``camera_from_pixels`` returned."""
    turned = points @ rotation.T
    return np.stack(
        [size / 2.0 + scale * (turned[:, 0] - centre[0]), size / 2.0 - scale * (turned[:, 1] - centre[1])],
        axis=1,
    )


def silhouette_pairs(
    covered: np.ndarray, mask: np.ndarray, limit: float, step: int = 6, reach: float = 0.05
) -> tuple[np.ndarray, np.ndarray]:
    """(placed, found): pairs of (column, row) pixels along the outline of the mesh's silhouette ``covered`` and the nearest outline point of the picture's ``mask``.

    The landmarks of a face lie inside it; the outline carries the ears, the hairline and the jaw.  Only outline points above row
    ``limit`` (the chin, where the picture's crop cuts the shoulders) count, a mesh point is paired only with a picture point within
    ``reach`` of the picture's side, points where the picture ends are left out, and every ``step``-th point is kept.
    """
    from scipy.ndimage import binary_erosion
    from scipy.spatial import cKDTree

    def outline(shape: np.ndarray) -> np.ndarray:
        return np.argwhere(shape & ~binary_erosion(shape, iterations=2))

    size = mask.shape[0]
    mesh = outline(covered)
    picture = outline(mask)
    picture = picture[
        (picture.min(axis=1) > 3) & (picture.max(axis=1) < size - 4)
    ]  # the crop's own edge is not the head's
    mesh, picture = mesh[mesh[:, 0] < limit][::step], picture[picture[:, 0] < limit + reach * size]
    if len(mesh) == 0 or len(picture) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    distance, nearest = cKDTree(picture).query(mesh)
    near = distance < reach * size
    return mesh[near][:, ::-1].astype(float), picture[nearest[near]][:, ::-1].astype(float)


def warp_field(
    placed: np.ndarray, found: np.ndarray, shape: tuple[int, int], grid: int = 64, fold: float = 0.3
) -> tuple[np.ndarray, float]:
    """(read, smoothing): where each lattice point of a ``shape`` picture reads the other picture, and the smoothing that gave it.

    A thin-plate spline carries the pairs, ``placed`` to ``found`` (N, 2, column and row pixels), over the picture and is evaluated on a
    ``grid`` by ``grid`` lattice; ``read`` is (grid, grid, 2).  Coordinates are scaled to the picture's side first, so ``smoothing`` is
    the spline's ridge in those units.  A pair the spline of the others misses by more than three times the median miss (and two pixels)
    is dropped, and the smoothing is raised from nothing until no part of the mapping folds, that is until the local area scale
    of ``read`` stays above ``fold`` everywhere: a spline that follows every landmark exactly twists the picture round the ones that are off.
    """
    from scipy.interpolate import RBFInterpolator

    height, width = shape
    side = float(max(height, width))
    source, target = placed / side, found / side
    keep = np.ones(len(source), bool)
    spline = RBFInterpolator(source, target, kernel='thin_plate_spline', smoothing=1e-3, degree=1)
    for _ in range(2):
        miss = np.hypot(*(spline(source) - target).T) * side
        keep = miss < max(3.0 * np.median(miss), 2.0)
        spline = RBFInterpolator(
            source[keep], target[keep], kernel='thin_plate_spline', smoothing=1e-3, degree=1
        )
    columns, rows = np.linspace(0, (width - 1) / side, grid), np.linspace(0, (height - 1) / side, grid)
    lattice = np.stack(np.meshgrid(columns, rows), axis=-1).reshape(-1, 2)
    step = np.array([columns[1] - columns[0], rows[1] - rows[0]])
    for smoothing in (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        spline = RBFInterpolator(
            source[keep], target[keep], kernel='thin_plate_spline', smoothing=smoothing, degree=1
        )
        read = spline(lattice).reshape(grid, grid, 2)
        d_column = np.gradient(read, axis=1) / step[0]
        d_row = np.gradient(read, axis=0) / step[1]
        area = d_column[..., 0] * d_row[..., 1] - d_column[..., 1] * d_row[..., 0]
        if area.min() > fold:
            break
    return read * side, smoothing


def warp_picture(picture: np.ndarray, placed: np.ndarray, found: np.ndarray, grid: int = 64) -> np.ndarray:
    """``picture`` resampled so the point of it at ``found[i]`` lies at ``placed[i]``, both (N, 2) in (column, row) pixels.

    The eye corners, nose, lips and chin of a head picture take the places the mesh has them (``warp_field`` makes the mapping and drops
    landmarks that disagree with the rest).  The picture may have any channel count.
    """
    from scipy.ndimage import map_coordinates, zoom

    height, width = picture.shape[:2]
    read, _ = warp_field(placed, found, (height, width), grid)
    full = [
        zoom(read[..., k], (height / grid, width / grid), order=1, mode='nearest')[:height, :width]
        for k in (0, 1)
    ]
    channels = (picture if picture.ndim == 3 else picture[..., None]).astype(float)
    out = np.stack(
        [
            map_coordinates(
                channels[..., c], [full[1], full[0]], order=3, mode='nearest'
            )  # cubic: bilinear would soften every resample
            for c in range(channels.shape[2])
        ],
        axis=-1,
    )
    if picture.dtype == np.uint8:
        out = np.clip(np.rint(out), 0, 255).astype(np.uint8)
    return out if picture.ndim == 3 else out[..., 0]


def plausible(view: str, yaw: float) -> bool:
    """Whether a head picture asked for as ``view`` ('restore', 'left' or 'right') is turned that way: within 15 degrees of facing the camera, or 25 to 70
    degrees to the left (positive yaw) or right (negative)."""
    if view == 'restore':
        return abs(yaw) < 15.0
    if view == 'left':
        return 25.0 < yaw < 70.0
    return -70.0 < yaw < -25.0


def residual(
    points: np.ndarray, pixels: np.ndarray, rotation: np.ndarray, scale: float, centre: np.ndarray, size: int
) -> float:
    """The median distance in pixels between ``pixels`` and where the camera puts ``points``."""
    turned = points @ rotation.T
    columns = size / 2.0 + scale * (turned[:, 0] - centre[0])
    rows = size / 2.0 - scale * (turned[:, 1] - centre[1])
    return float(np.median(np.hypot(columns - pixels[:, 0], rows - pixels[:, 1])))


#: MediaPipe's face-mesh landmarks along the outline of the face, in order round it.
FACE_OVAL = (
    10,
    338,
    297,
    332,
    284,
    251,
    389,
    356,
    454,
    323,
    361,
    288,
    397,
    365,
    379,
    378,
    400,
    377,
    152,
    148,
    176,
    149,
    150,
    136,
    172,
    58,
    132,
    93,
    234,
    127,
    162,
    21,
    54,
    103,
    67,
    109,
)


#: The fewest of ``FACE_OVAL``'s landmarks that outline a face.
MINIMUM_OVAL = 28


def lit_render(
    viewer,
    points: np.ndarray,
    faces: np.ndarray,
    rotation: np.ndarray,
    scale: float,
    centre: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(lit, covered): a grey picture of the mesh through the camera, light from near the viewer, and the pixels it covers; each ``size`` square."""
    import atlas_bake

    turned = points @ rotation.T
    viewer.upload(turned.astype(np.float32), faces.astype(np.uint32))
    identity = viewer.render((0.0, 0.0, 1.0), (centre[0], centre[1], 0.0), size / (2.0 * scale))[2]
    covered = identity >= 0
    normals = atlas_bake.smooth_normals(turned, faces)[faces].mean(axis=1)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    light = np.array([0.3, 0.4, 0.85]) / np.linalg.norm([0.3, 0.4, 0.85])
    lit = np.zeros(identity.shape)
    lit[covered] = np.clip(normals[identity[covered]] @ light, 0.0, 1.0)
    return lit, covered


EDGE_BAND = 0.12  # the width, in shares of the picture's side, of the ring round the face's oval in which the edges of the render move the picture


def refine_alignment(
    lit: np.ndarray, covered: np.ndarray, picture: np.ndarray, chin: float, oval: np.ndarray | None
) -> tuple[np.ndarray | None, dict, np.ndarray | None]:
    """(field, report, render field): the displacement, in pixels of ``picture``, that lays the warped ``picture`` (H, W, 3) on the edges of the render ``lit``, and the same in pixels of ``lit``; None where it does not agree better.

    ``lit`` is a render of the high-resolution head, so it has the ear's helix and the folds of the lips as edges, which the landmarks of the warp do not.  Only the
    rows above ``chin`` count, the outline of the render is left out, and the face's own oval (``oval``, the landmarks' face outline, (N, 2) pixels of the render; None leaves the picture as it is)
    is left alone: the landmarks have placed the picture there to within a few pixels, and the edges of a shaded render and of a photograph do not agree well enough to move it.  Beyond ``EDGE_BAND`` of the oval the picture is left alone too.  The report has the edge agreement before and after.
    """
    import edge_register
    from PIL import Image
    from scipy import ndimage

    size = lit.shape[0]
    grey = np.asarray(Image.fromarray(picture[..., :3]).convert('L').resize((size, size)), float) / 255.0
    if oval is None:
        return None, {}, None
    weight = edge_register.outside(oval, lit.shape)
    band = (
        1.0 - edge_register.outside(oval, lit.shape, grow=int(EDGE_BAND * size))
    )  # beside the face (the ears, the hairline, the jaw), not across the hair, whose strands are all edges and match one another anywhere
    region = ndimage.binary_erosion(covered, iterations=6) & (weight > 0.3)
    region[int(chin) :] = False
    mesh_edges = np.where(region, edge_register.edge_map(lit), 0.0)
    picture_edges = np.where(
        ndimage.binary_dilation(region, iterations=30), edge_register.edge_map(grey), 0.0
    )
    field = edge_register.register(mesh_edges, picture_edges, region) * (weight * band)[..., None]
    judged = region & (band > 0.3)  # where the field is applied
    if not judged.any():
        return None, {}, None
    before = edge_register.agreement(mesh_edges, picture_edges, judged)
    after = edge_register.agreement(mesh_edges, edge_register.warp(picture_edges, field), judged)
    report = {'edge_agreement': [round(before, 3), round(after, 3)]}
    if after <= before + 0.01:
        return None, report, None
    ratio = picture.shape[0] / size
    full = np.stack([ndimage.zoom(field[..., k], ratio, order=1) * ratio for k in (0, 1)], axis=-1)
    return full, report, field


def fit_face_cameras(name: str, limit: float = 30.0) -> dict:
    """Fit a camera to each generated head picture of corpus figure ``name`` and write ``face_cameras.json`` beside them; return what was written.

    A view is ``usable`` when the median landmark residual, in pixels of the 832 square the cameras work in, is under ``limit``.  Each landmark takes its place from the front photograph and its depth from MediaPipe's face shape.
    """
    import json
    import os
    import sys
    from pathlib import Path

    import trimesh
    from PIL import Image

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / 'clothes_reduce'))
    import conform
    import edge_register
    import glview
    import labels
    from delight import delight_skin
    from triposg_figure import reduce_to

    work = here.parent / 'clothes_reduce' / 'corpus' / name / 'work' / 'triposg'
    mesh = trimesh.load(
        work / 'figure.glb', force='mesh', process=False
    )  # the body's own: the grafted head's depth is not the photograph's
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    mask = np.asarray(Image.open(work / 'mask_front.png')) > 0
    viewer = glview.Viewer(mask.shape[0])
    front = labels.fit_front_camera(positions, faces, mask, viewer)
    depth = viewer.render((0.0, 0.0, 1.0), (front.cx, front.cy, 0.0), front.extent)[0]
    found = json.loads((work / 'face_landmarks.json').read_text())
    left, top, right, bottom = json.loads((work / 'face_box.json').read_text())['box']
    side = max(right - left, bottom - top)
    crop = np.array(found['crop'], float)[:468]
    columns = left + crop[:, 0] / 1024.0 * side - (side - (right - left)) / 2.0
    rows = top + crop[:, 1] / 1024.0 * side - (side - (bottom - top)) / 2.0
    rendered = work / 'head_render.npz'
    if rendered.exists() and found.get('render'):
        # the head was modelled from its own picture, and landmarks found on a render of it are on its surface and read the way the picture's are
        points, index = lift_render_landmarks(np.array(found['render'], float)[:468], dict(np.load(rendered)))
        lifted = np.full((468, 3), np.nan)
        lifted[index] = points
        on_mesh = np.zeros(468, bool)
        on_mesh[index] = True
    else:
        inside = (columns >= 0) & (columns < front.size) & (rows >= 0) & (rows < front.size)
        surface = np.full(len(crop), np.nan)
        surface[inside] = depth[rows[inside].astype(int), columns[inside].astype(int)]
        on_mesh = np.isfinite(surface)
        # the face's own shape (MediaPipe's relative depth, in crop pixels, growing away from the camera) in the mesh's units, put on the surface by
        # the median offset between it and the mesh's depth: the mesh's face is too smooth to give a landmark a depth of its own
        relief = -crop[:, 2] * (side / 1024.0) / front.scale
        offset = float(np.median(surface[on_mesh] - relief[on_mesh])) if on_mesh.any() else 0.0
        lifted = np.column_stack(
            [
                front.cx + (columns - front.size / 2.0) / front.scale,
                front.cy - (rows - front.size / 2.0) / front.scale,
                relief + offset,
            ]
        )
    if rendered.exists() and found.get('render'):
        registration = dict(np.load(rendered))
        head = trimesh.load(work / 'head.glb', force='mesh', process=False)
        head_points, head_faces = reduce_to(np.asarray(head.vertices, float), np.asarray(head.faces), 30000)
        head_points = (
            float(registration['scale']) * head_points @ registration['rotation'].T + registration['shift']
        )
        head_points = conform.apply_all(
            work, head_points
        )  # the head as the figure has it, moved toward its picture
        # the head at a density that has the ear's folds, above the neck cut, for the edges the alignment is refined on
        plane = (
            json.loads((work / 'graft.json').read_text())['plane'] if (work / 'graft.json').exists() else None
        )
        detail_points, detail_faces = reduce_to(
            np.asarray(head.vertices, float), np.asarray(head.faces), 200000
        )
        detail_points = conform.apply_all(
            work,
            float(registration['scale']) * detail_points @ registration['rotation'].T + registration['shift'],
        )
        if plane is not None:
            detail_faces = detail_faces[detail_points[detail_faces][:, :, 1].min(axis=1) > plane]
    cameras: dict[str, np.ndarray] = {}
    edge_fields: dict[str, tuple] = {}
    out: dict = {'front_overlap': front.overlap, 'lifted': int(on_mesh.sum())}
    for view in ('restore', 'left', 'right'):
        landmarks = found.get(view)
        if landmarks is None or on_mesh.sum() < 60:
            out[view] = {'usable': False}
            continue
        pixels = np.array(landmarks, float)[:468, :2] * (front.size / 1024.0)
        if view == 'restore' and rendered.exists() and found.get('render'):
            # the silhouette camera, or the landmark fit where that agrees better with the landmarks (curly hair gives a poor silhouette)
            rotation, scale, centre = render_camera(dict(np.load(rendered)), front.size)
            other = camera_from_pixels(lifted[on_mesh], pixels[on_mesh], front.size)
            if residual(lifted[on_mesh], pixels[on_mesh], *other, front.size) < residual(
                lifted[on_mesh], pixels[on_mesh], rotation, scale, centre, front.size
            ):
                rotation, scale, centre = other
        elif rendered.exists() and found.get('render') and 'restore' in cameras:
            rotation, scale, centre = yaw_camera(
                lifted[on_mesh],
                pixels[on_mesh],
                front.size,
                cameras['restore'],
                (25.0, 70.0) if view == 'left' else (-70.0, -25.0),
            )
        else:
            rotation, scale, centre = camera_from_pixels(lifted[on_mesh], pixels[on_mesh], front.size)
        error = residual(lifted[on_mesh], pixels[on_mesh], rotation, scale, centre, front.size)
        yaw = float(np.degrees(np.arctan2(rotation[2][0], rotation[2][2])))
        if view == 'restore':
            cameras['restore'] = rotation
        out[view] = {
            'usable': bool(
                error < (limit if view == 'restore' else min(limit, TURNED_LIMIT)) and plausible(view, yaw)
            ),
            'residual': error,
            'yaw': yaw,
            'rotation': rotation.tolist(),
            'scale': scale,
            'centre': centre.tolist(),
            'size': front.size,
            'aligned': False,
        }
        if out[view]['usable'] and rendered.exists() and found.get('render'):
            placed = project(lifted[on_mesh], rotation, scale, centre, front.size) * (1024.0 / front.size)
            wanted = np.array(landmarks, float)[:468, :2][on_mesh]
            close = np.hypot(*(placed - wanted).T) < 3.0 * max(
                error * 1024.0 / front.size, 2.0
            )  # a landmark far off the rest is a misreading
            placed, wanted = placed[close], wanted[close]
            # the outline of the head: the mesh's silhouette seen through this camera against the picture's mask
            viewer.upload((head_points @ rotation.T).astype(np.float32), head_faces.astype(np.uint32))
            seen = (
                viewer.render((0.0, 0.0, 1.0), (centre[0], centre[1], 0.0), front.size / (2.0 * scale))[2]
                >= 0
            )
            cut = (
                np.asarray(Image.open(work / f'face_mask_{view}.png').resize((front.size, front.size))) > 127
            )
            chin = pixels[152, 1] + 0.03 * front.size
            outline_placed, outline_found = silhouette_pairs(seen, cut, chin)
            placed = np.vstack([placed, outline_placed * (1024.0 / front.size)])
            wanted = np.vstack([wanted, outline_found * (1024.0 / front.size)])
            if view == 'restore':
                np.savez(
                    work / 'restore_pairs.npz',
                    placed=placed,
                    wanted=wanted,
                    rotation=rotation,
                    scale=scale,
                    centre=centre,
                    size=front.size,
                )
            warped = {}
            for kind, source in (('', 'face_{view}.png'), ('mask_', 'face_mask_{view}.png')):
                picture = np.asarray(Image.open(work / source.format(view=view)))
                if not kind:  # the picture's shadows come off its skin before it is warped, while the landmarks are in its own pixels
                    picture = delight_skin(picture[..., :3], np.array(landmarks, float)[:468])
                warped[kind] = warp_picture(picture, placed, wanted)
            lit, covered = lit_render(
                viewer, detail_points, detail_faces, rotation, scale, centre, front.size
            )
            oval_index = [
                index for index in FACE_OVAL if on_mesh[index]
            ]  # a landmark that did not land on the mesh is left out of the outline
            oval = (
                project(lifted[oval_index], rotation, scale, centre, front.size)
                if len(oval_index) >= MINIMUM_OVAL
                else None
            )
            field, report, render_field = refine_alignment(lit, covered, warped[''], chin, oval)
            out[view].update(report)
            if render_field is not None:
                edge_fields[view] = (render_field, rotation, scale, centre, front.size)
            for kind, aligned in warped.items():
                if field is not None:
                    aligned = np.clip(np.rint(edge_register.warp(aligned.astype(float), field)), 0, 255)
                Image.fromarray(aligned.astype(np.uint8)).save(work / f'face_{kind}{view}_aligned.png')
            out[view]['aligned'] = True
    staged = work / 'face_cameras.json.new'
    staged.write_text(json.dumps(out))
    os.replace(staged, work / 'face_cameras.json')
    arrays = {}
    for view, (field, rotation, scale, centre, size) in edge_fields.items():
        arrays.update(
            {
                f'{view}_field': field,
                f'{view}_rotation': rotation,
                f'{view}_scale': scale,
                f'{view}_centre': centre,
                f'{view}_size': size,
            }
        )
    np.savez(work / 'edge_fields.new.npz', **arrays)
    os.replace(work / 'edge_fields.new.npz', work / 'edge_fields.npz')
    return out


if __name__ == '__main__':
    import sys

    for character in sys.argv[1:]:
        result = fit_face_cameras(character)
        print(
            character,
            {
                k: (round(v['residual'], 1), round(v['yaw']))
                if isinstance(v, dict) and 'residual' in v
                else v
                for k, v in result.items()
            },
            flush=True,
        )
