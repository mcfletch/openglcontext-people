"""A head from MakeHuman's base mesh, fitted to a figure's face landmarks: python parametric_head.py NAME [NAME ...]

The base mesh's head has the structure a face needs (ears with rims, nostrils, eyelids, lips) and its surface is smooth.  The photograph's face
landmarks (``face_landmarks.json``, MediaPipe's 468 points) are lifted into the body's frame (``photo_landmarks``) and the same 468 points are
found on the base head by their triangle and barycentric weights (``parametric_head_landmarks.json``, made by ``--landmark-table``).  A
similarity transform puts the base head over the photograph's landmarks and a thin-plate spline carries the rest of the head with
them, so the head keeps the base mesh's topology and takes the person's proportions.  ``head.glb`` is that head in the body's frame, and
``graft_options.json`` of the figure gains ``{"parametric": true}`` so that ``graft_head.py`` joins it without registering it to the body.

``HeadPainter`` colours the head from the restored head pictures (``face_cameras.py``'s ``restore``, ``left`` and ``right``): each picture is
warped to the head's landmarks, seen through the camera those landmarks give, and a texel takes the average of the pictures that see it, weighted by how
squarely the surface faces them.  ``atlas_bake.bake`` paints the head's texels with it.

    python parametric_head.py NAME ...
    python parametric_head.py --relabel NAME ...    after apply_labels.py: clothing faces on the head become hair
    python parametric_head.py --landmark-table      run with the interpreter named by MEDIAPIPE_PYTHON available as an environment variable
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import head_graft
import numpy as np
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import face_cameras  # noqa: E402 the path above is needed first
import glview  # noqa: E402 the path above is needed first
import labels  # noqa: E402 the path above is needed first

CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
TABLE = HERE / 'parametric_head_landmarks.json'
OPTIONS = 'graft_options.json'
NECK_HEIGHT = (
    1.25  # metres in the base mesh's own frame: the head keeps everything above this, down to the shoulders
)
SIZE = 832  # the picture side the render for the landmark table uses
PICTURE = 1024  # the side of the head pictures
LANDMARKS = 468
SMOOTHING = 1e-4  # the spline's ridge, in the square of metres
ANCHORS = 400  # points far from every landmark held where the similarity put them
ANCHOR_DISTANCE = 0.04  # metres from the nearest landmark beyond which a vertex may be an anchor
VISIBLE_DEPTH = (
    0.006  # metres: how far a texel's depth may differ from the picture's depth buffer where it is seen
)
MASK_MARGIN = 8  # pixels the head pictures' masks are eroded by, so that a texel never reads the backdrop
FACING_MIN = 0.3  # the cosine of the angle to the surface below which a picture does not paint: the base skull is smaller than the head in the picture, and a texel seen obliquely reads what lies beside it
FACING_RAMP = 0.5  # the cosine's rise over which a picture's weight grows from nothing to its full, squared
FULL_MASS = 0.5  # the picture weight at which a texel is painted wholly from the pictures
FILL_NEIGHBOURS = 12  # the points a texel the pictures do not see takes its colour from
DETAIL_NEIGHBOURS = 24  # points whose mean a baked colour is taken against
DETAIL_GAIN = 0.5
DONOR_GAIN = 1.0
DONOR_REACH = 0.02  # metres beyond the seen texels' centroid that the donor of a texel's detail lies
FILL_ROUNDS = 40  # the rounds of averaging that spread the seen colours over the unseen ones
CLOTHING_LABELS = (
    4,
    5,
    6,
    7,
    8,
    16,
    17,
)  # upper-clothes, skirt, pants, dress, belt, bag and scarf: the labels whose faces are a part of their own in the rigged file
HAIR_LABEL = 2
HULL_REACH = 0.04  # metres: the most a vertex goes out to the pictures' silhouette
HULL_STEP = 0.003
HULL_FRONT = 0.3  # the cosine between a vertex's normal and the face's direction above which it takes no push, and below which it takes all of it by zero
HULL_SMOOTHING = 4  # rounds of averaging each vertex's push with its neighbours'
HULL_BAND = 0.04  # metres above the brow line over which the push rises from nothing to its full: the face and the ears stay where they are
ON_HEAD = 0.008  # metres: how far a texel of the figure may lie from the head's surface and be the head's: smoothing the hair moves it by millimetres


@dataclass(frozen=True)
class HeadMesh:
    """The base mesh's head: positions (N, 3) in metres, triangles (M, 3), texture coordinates (N, 2) and the first triangle of the eyeballs."""

    positions: np.ndarray
    triangles: np.ndarray
    uv: np.ndarray
    first_eye_triangle: int


def head_mesh(gender: float = 0.0, age: float = 0.5) -> HeadMesh:
    """The base mesh's head with the two eyeballs, shaped for ``gender`` (0 female, 1 male) and ``age`` (MakeHuman's slider, 0.5 an adult) with every other slider at its middle.

    The triangles are those of the default female above ``NECK_HEIGHT``, whatever the shape, so a triangle number means the same place on every head and ``parametric_head_landmarks.json`` applies to all.
    """
    from openglcontext_people.bodyshape import Macros, Shaper

    shaper = Shaper()
    body = shaper.base.groups['body']
    triangles = body.triangles.astype(np.int64)
    default = shaper.shape(Macros(gender=0.0))[body.source]
    triangles = triangles[default[triangles][:, :, 1].min(axis=1) > NECK_HEIGHT]
    positions = shaper.shape(Macros(gender=gender, age=age))
    points = positions[body.source]
    used = np.unique(triangles)
    renumber = np.full(len(points), -1)
    renumber[used] = np.arange(len(used))
    parts_p, parts_t, parts_uv = [points[used]], [renumber[triangles]], [body.texcoords[used]]
    first_eye = len(parts_t[0])
    count = len(used)
    for name in ('helper-l-eye', 'helper-r-eye'):
        eye = shaper.base.groups[name]
        parts_p.append(positions[eye.source])
        parts_t.append(eye.triangles.astype(np.int64) + count)
        parts_uv.append(eye.texcoords)
        count += len(eye.source)
    return HeadMesh(np.vstack(parts_p), np.vstack(parts_t), np.vstack(parts_uv), first_eye)


def write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a neighbouring file renamed into place, so a reader never meets half of it."""
    staged = path.with_name(path.name + '.new')
    staged.write_text(text)
    os.replace(staged, path)


def barycentric(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """The barycentric weights (N, 3) of ``points`` (N, 3) in the triangles ``corners`` (N, 3, 3)."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    v0, v1, v2 = b - a, c - a, points - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    denominator = d00 * d11 - d01 * d01 + 1e-18
    second = (d11 * d20 - d01 * d21) / denominator
    third = (d00 * d21 - d01 * d20) / denominator
    return np.stack([1.0 - second - third, second, third], axis=1)


def render_front(head: HeadMesh, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Write a grey shaded picture of ``head`` seen from the front to ``path`` and return the render's depth, triangle numbers and the camera's (centre x, centre y, half-width)."""
    viewer = glview.Viewer(SIZE)
    viewer.upload(head.positions.astype(np.float32), head.triangles.astype(np.uint32))
    low, high = head.positions.min(axis=0), head.positions.max(axis=0)
    centre, extent = 0.5 * (low + high), 0.6 * float(high[1] - low[1])
    depth, shade, identity = viewer.render((0.0, 0.0, 1.0), (centre[0], centre[1], 0.0), extent)[:3]
    light = np.array([0.3, 0.4, 0.85]) / np.linalg.norm([0.3, 0.4, 0.85])
    lit = np.clip(shade[..., :3] @ light, 0.0, 1.0)
    grey = np.where(identity >= 0, 0.25 + 0.7 * lit, 0.78)
    Image.fromarray((np.dstack([grey] * 3) * 255).astype(np.uint8)).save(path)
    return depth, identity, np.array([centre[0], centre[1], extent])


def make_landmark_table(interpreter: str, scratch: Path) -> None:
    """Write ``parametric_head_landmarks.json``: where MediaPipe finds its 468 landmarks on the female base head, as triangle numbers and barycentric weights.

    ``interpreter`` is a Python with MediaPipe (``landmarks_of.py`` runs in it); ``scratch`` is a directory for the render.
    """
    head = head_mesh(0.0)
    picture = scratch / 'base_head.png'
    depth, identity, camera = render_front(head, picture)
    found = scratch / 'base_head_landmarks.json'
    subprocess.run(
        [interpreter, str(HERE / 'landmarks_of.py'), str(found), str(picture)],
        check=True,
        capture_output=True,
        cwd=HERE.parent / 'image_fit_scan',
    )
    pixels = np.array(json.loads(found.read_text())[str(picture)], float)[:LANDMARKS]
    scale = SIZE / (2.0 * camera[2])
    columns, rows = pixels[:, 0], pixels[:, 1]
    inside = (columns >= 0) & (columns < SIZE) & (rows >= 0) & (rows < SIZE)
    entries: dict[str, list] = {}
    for index in np.nonzero(inside)[0]:
        column, row = int(columns[index]), int(rows[index])
        triangle = int(identity[row, column])
        if triangle < 0:
            continue
        point = np.array(
            [
                camera[0] + (columns[index] - SIZE / 2.0) / scale,
                camera[1] - (rows[index] - SIZE / 2.0) / scale,
                depth[row, column],
            ]
        )
        weights = barycentric(point[None], head.positions[head.triangles[triangle]][None])[0]
        entries[str(index)] = [triangle, *weights.tolist()]
    write_text(TABLE, json.dumps(entries))
    print(f'{len(entries)} of {LANDMARKS} landmarks on the base head')


def table_points(head: HeadMesh) -> tuple[np.ndarray, np.ndarray]:
    """(index, points): which landmarks the table holds and where they lie on ``head``, (K,) and (K, 3)."""
    entries = json.loads(TABLE.read_text())
    index = np.array(sorted(int(key) for key in entries))
    rows = np.array([entries[str(i)] for i in index])
    corners = head.positions[head.triangles[rows[:, 0].astype(int)]]
    return index, np.einsum('nk,nkc->nc', rows[:, 1:], corners)


CHIN = 152  # MediaPipe's landmark at the bottom of the chin
BROW = 168  # the one between the eyebrows
NOSE_TIP = 1


def chin_height(positions: np.ndarray, triangles: np.ndarray) -> float:
    """The height of the chin landmark on a fitted head whose vertices are ``positions`` and triangles ``triangles``."""
    index, points = table_points(HeadMesh(positions, triangles, np.zeros((len(positions), 2)), 0))
    return float(points[list(index).index(CHIN), 1])


def photo_landmarks(work: Path) -> tuple[np.ndarray, np.ndarray]:
    """(points, valid): the 468 landmarks of the photograph's face in the body's frame, (468, 3), and which of them fall on the body.

    A landmark's column and row come from ``face_landmarks.json``'s ``crop`` entry through ``face_box.json``; the front camera fitted to the body's silhouette
    carries them to the body's x and y.  MediaPipe's relative depth is only good enough for a depth to the nearest centimetre, so it is
    put on the body's surface by the median offset between the two.
    """
    mesh = trimesh.load(work / 'figure.glb', force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    mask = np.asarray(Image.open(work / 'mask_front.png')) > 0
    viewer = glview.Viewer(mask.shape[0])
    front = labels.fit_front_camera(positions, faces, mask, viewer)
    depth = viewer.render((0.0, 0.0, 1.0), (front.cx, front.cy, 0.0), front.extent)[0]
    found = json.loads((work / 'face_landmarks.json').read_text())
    left, top, right, bottom = json.loads((work / 'face_box.json').read_text())['box']
    side = max(right - left, bottom - top)
    crop = np.array(found['crop'], float)[:LANDMARKS]
    columns = left + crop[:, 0] / 1024.0 * side - (side - (right - left)) / 2.0
    rows = top + crop[:, 1] / 1024.0 * side - (side - (bottom - top)) / 2.0
    inside = (columns >= 0) & (columns < front.size) & (rows >= 0) & (rows < front.size)
    surface = np.full(LANDMARKS, np.nan)
    surface[inside] = depth[rows[inside].astype(int), columns[inside].astype(int)]
    valid = np.isfinite(surface)
    relief = -crop[:, 2] * (side / 1024.0) / front.scale
    offset = float(np.median(surface[valid] - relief[valid]))
    points = np.column_stack(
        [
            front.cx + (columns - front.size / 2.0) / front.scale,
            front.cy - (rows - front.size / 2.0) / front.scale,
            relief + offset,
        ]
    )
    return points, valid


def similarity(
    source: np.ndarray, target: np.ndarray, iterations: int = 6
) -> tuple[float, np.ndarray, np.ndarray]:
    """(scale, rotation, shift) with ``scale * source @ rotation.T + shift`` nearest ``target``, by least squares with weights that discount the points the rest disagree with."""
    weights = np.ones(len(source))
    for _ in range(iterations):
        total = weights.sum()
        mean_s = (weights[:, None] * source).sum(0) / total
        mean_t = (weights[:, None] * target).sum(0) / total
        a, b = source - mean_s, target - mean_t
        left, singular, right = np.linalg.svd((weights[:, None] * b).T @ a)
        flip = np.eye(3)
        flip[2, 2] = np.sign(np.linalg.det(left @ right))
        rotation = left @ flip @ right
        scale = float((singular * np.diag(flip)).sum() / (weights[:, None] * a * a).sum())
        shift = mean_t - scale * rotation @ mean_s
        error = np.linalg.norm(target - (scale * source @ rotation.T + shift), axis=1)
        weights = 1.0 / (1.0 + (error / (2.0 * np.median(error) + 1e-9)) ** 2)
    return scale, rotation, shift


def fit_head(head: HeadMesh, wanted: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """The positions of ``head`` moved so that its landmarks lie over ``wanted`` (468, 3) wherever ``valid``: a similarity first, then a thin-plate spline.

    The spline moves a landmark in x and y only; the base head's depth stands for the person's, because MediaPipe's own is noisy.  Vertices far from every landmark are held
    where the similarity put them, so the back of the head and the shoulders keep their shape.
    """
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree

    index, placed = table_points(head)
    keep = valid[index]
    index, placed = index[keep], placed[keep]
    target = wanted[index]
    scale, rotation, shift = similarity(placed, target)
    moved = scale * head.positions @ rotation.T + shift
    marks = scale * placed @ rotation.T + shift
    far = np.nonzero(cKDTree(marks).query(moved)[0] > ANCHOR_DISTANCE)[0]
    anchors = np.random.default_rng(0).choice(far, min(ANCHORS, len(far)), replace=False)
    shifts = target - marks
    shifts[:, 2] = 0.0
    spline = RBFInterpolator(
        np.vstack([marks, moved[anchors]]),
        np.vstack([shifts, np.zeros((len(anchors), 3))]),
        kernel='thin_plate_spline',
        smoothing=SMOOTHING,
    )
    return moved + spline(moved)


def relabel_head(work: Path) -> int:
    """Relabel as hair the faces of the grafted head that the segmenter called clothing, rewrite the figure's labels and return how many there were.

    Clothing faces are a part of their own in the rigged file, and a patch of hair split off that way is lit from normals of its own and shows as a sheen with an edge.  A face is the head's where its
    centre is within ``ON_HEAD`` of the fitted head's surface and above the neck plane; the body's collar, which stands off the head, is left as it is.
    """
    from scipy.spatial import cKDTree

    plane = json.loads((work / 'graft.json').read_text())['plane']
    mesh = trimesh.load(head_graft.figure_path(work), force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    path = head_graft.labels_path(work)
    found = np.load(path)
    head = trimesh.load(work / 'head.glb', force='mesh', process=False)
    surface = cKDTree(np.asarray(trimesh.sample.sample_surface(head, 200000, seed=6)[0]))
    middle = positions[faces].mean(axis=1)
    change = (surface.query(middle)[0] < ON_HEAD) & (middle[:, 1] > plane) & np.isin(found, CLOTHING_LABELS)
    found[change] = HAIR_LABEL
    staged = path.with_name(path.name + '.new.npy')
    np.save(staged, found)
    os.replace(staged, path)
    return int(change.sum())


def push_to_silhouette(work: Path, head: HeadMesh, fitted: np.ndarray) -> np.ndarray:
    """``fitted`` (the head's vertices) with its hair pushed out to the silhouette of the figure's head pictures; unchanged where there are no pictures to take it from."""
    index, points = table_points(HeadMesh(fitted, head.triangles, head.uv, head.first_eye_triangle))
    views = picture_views(work, points, index)
    if not views:
        return fitted
    cameras = [
        (rotation, scale, centre, warped_mask(work, view, placed, pixels))
        for view, rotation, scale, centre, placed, pixels in views
    ]
    where = dict(zip(index.tolist(), points))
    front = where[NOSE_TIP] - where[BROW]
    front[1] = 0.0
    weight = hull_weight(
        fitted,
        head.triangles[: head.first_eye_triangle],
        float(where[BROW][1]),
        front / np.linalg.norm(front),
    )
    skull = (
        np.arange(len(fitted)) < int(head.triangles[: head.first_eye_triangle].max()) + 1
    )  # the eyeballs stay
    pushed = hull_push(
        fitted, head.triangles[: head.first_eye_triangle], cameras, np.where(skull, weight, 0.0)
    )
    return pushed


def write_head(name: str) -> Path:
    """Fit the base head, shaped for the gender and age of the figure's ``attributes.json``, to figure ``name``; write its ``head.glb`` in the body's frame and set ``{"parametric": true}`` in its ``graft_options.json``; return ``head.glb``'s path.

    The fields of earlier ``conform_head.py`` rounds belong to a generated head and are removed.
    """
    work = CORPUS / name / 'work' / 'triposg'
    attributes_path = CORPUS / name / 'work' / 'attributes.json'
    attributes = json.loads(attributes_path.read_text()) if attributes_path.exists() else {}
    head = head_mesh(float(attributes.get('gender', 0.0)), float(attributes.get('age', 0.5)))
    wanted, valid = photo_landmarks(work)
    fitted = fit_head(head, wanted, valid)
    fitted = push_to_silhouette(work, head, fitted)
    target = work / 'head.glb'
    trimesh.Trimesh(fitted, head.triangles, process=False).export(target)
    for stale in [*work.glob('conform_*.npz'), work / 'edge_fields.npz']:
        stale.unlink(missing_ok=True)
    options_path = work / OPTIONS
    options = json.loads(options_path.read_text()) if options_path.exists() else {}
    options['parametric'] = True
    write_text(options_path, json.dumps(options))
    return target


def diffuse(
    points: np.ndarray, colour: np.ndarray, seen: np.ndarray, unseen: np.ndarray, kinds: np.ndarray
) -> np.ndarray:
    """``colour`` (N, 3) with the ``unseen`` points given the smooth continuation of the ``seen`` ones of their own kind.

    Each unseen point starts at the mean of its ``FILL_NEIGHBOURS`` nearest seen points and then takes the mean of its nearest points, seen or not,
    ``FILL_ROUNDS`` times, the seen points staying as they are: the fill is a diffusion, with no edge where two seeds are equally near.  ``kinds`` (an integer per point)
    keeps the groups apart, so the crown takes its colour from the crown and not from the ear and neck skin below it; a kind with too few seen points takes every kind's.
    The segmenter's labels are not used for it: their regions have ragged edges that the fill would trace.
    """
    from scipy.spatial import cKDTree

    out = colour.copy()
    for kind in np.unique(kinds[unseen]):
        group = np.nonzero((unseen | seen) & (kinds == kind))[0]
        if seen[group].sum() < FILL_NEIGHBOURS:
            group = np.nonzero(unseen | seen)[0]
        known = seen[group]
        wanted = np.nonzero(~known)[0]
        wanted = wanted[kinds[group[wanted]] == kind]
        if not len(wanted):
            continue
        _, nearest = cKDTree(points[group[known]]).query(points[group[wanted]], k=FILL_NEIGHBOURS)
        field = out[group].copy()
        field[wanted] = field[known][nearest].mean(
            axis=1
        )  # the seen points nearest each unseen one seed the fill
        _, around = cKDTree(points[group]).query(points[group[wanted]], k=FILL_NEIGHBOURS + 1)
        around = around[:, 1:]
        for _ in range(FILL_ROUNDS):
            field[wanted] = field[around].mean(axis=1)
        out[group[wanted]] = field[wanted]
    return out


def picture_views(
    work: Path, points: np.ndarray, index: np.ndarray
) -> list[tuple[str, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray]]:
    """The usable head pictures of a figure as (name, rotation, scale, centre, placed, found): the orthographic camera that puts the head's landmark ``points`` (rows of the table ``index``) over the picture's own landmarks, and both sets of pixel positions."""
    cameras = json.loads((work / 'face_cameras.json').read_text())
    found = json.loads((work / 'face_landmarks.json').read_text())
    views = []
    for view in ('restore', 'left', 'right'):
        if not cameras.get(view, {}).get('usable') or found.get(view) is None:
            continue
        pixels = np.array(found[view], float)[:LANDMARKS, :2][index]
        rotation, scale, centre = face_cameras.camera_from_pixels(points, pixels, PICTURE)
        views.append(
            (
                view,
                rotation,
                scale,
                centre,
                face_cameras.project(points, rotation, scale, centre, PICTURE),
                pixels,
            )
        )
    return views


def warped_mask(work: Path, view: str, placed: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    """The head-and-shoulders mask of a head picture, warped to the head's landmarks like the picture: boolean (PICTURE, PICTURE)."""
    cut = np.asarray(Image.open(work / f'face_mask_{view}.png').resize((PICTURE, PICTURE))) > 127
    return face_cameras.warp_picture(cut.astype(np.uint8) * 255, placed, pixels) > 127


def vertex_normals(positions: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Unit vertex normals of a mesh, from its area-weighted face normals."""
    corners = positions[triangles]
    area = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    total = np.zeros_like(positions)
    for corner in range(3):
        np.add.at(total, triangles[:, corner], area)
    return total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-12)


def hull_weight(positions: np.ndarray, triangles: np.ndarray, brow: float, front: np.ndarray) -> np.ndarray:
    """How much of its push each vertex takes, 0 to 1: nothing below the ``brow`` height, rising over ``HULL_BAND`` above it, and nothing where the surface faces ``front`` (the horizontal unit vector the face looks along).

    The silhouettes of pictures turned 50 to 60 degrees bound the head's depth only loosely, so a forehead pushed along its normal goes out to the limit; hair stands off the sides, the top and the back.
    """
    height = np.clip((positions[:, 1] - brow) / HULL_BAND, 0.0, 1.0)
    facing = vertex_normals(positions, triangles) @ front
    return height * np.clip((HULL_FRONT - facing) / HULL_FRONT, 0.0, 1.0)


def hull_push(
    positions: np.ndarray,
    triangles: np.ndarray,
    cameras: list[tuple[np.ndarray, float, np.ndarray, np.ndarray]],
    weight: np.ndarray,
) -> np.ndarray:
    """``positions`` with each vertex moved outward along its normal as far as the head's silhouette in every picture allows, by at most ``HULL_REACH``.

    ``cameras`` are (rotation, scale, centre, mask) of the pictures.  A vertex goes out while the point stays inside the mask in all of them, which is the visual hull of
    the pictures' heads along the normal: hair that stands off the skull takes its volume from the pictures' outlines.  ``weight`` (0 to 1 per vertex) scales the push, so the face and the ears stay.
    The pushes are averaged over each vertex's neighbours first, so one picture's ragged mask edge does not make a spike.
    """
    # the base mesh's vertices are split along its texture seams: the pushes are worked out on the welded mesh, so that the two sides of a seam move together
    unique, inverse = np.unique(np.round(positions, 7), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    first = np.zeros(len(unique), int)
    first[inverse[::-1]] = np.arange(len(positions))[::-1]
    base, welded = positions[first], inverse[triangles]
    wanted = np.zeros(len(unique))
    np.maximum.at(wanted, inverse, weight)
    normals = vertex_normals(base, welded)
    steps = np.arange(0.0, HULL_REACH + 1e-9, HULL_STEP)
    probes = base[:, None, :] + normals[:, None, :] * steps[None, :, None]
    inside = np.ones((len(base), len(steps)), bool)
    for rotation, scale, centre, mask in cameras:
        turned = probes @ rotation.T
        column = np.clip((PICTURE / 2.0 + scale * (turned[..., 0] - centre[0])).astype(int), 0, PICTURE - 1)
        row = np.clip((PICTURE / 2.0 - scale * (turned[..., 1] - centre[1])).astype(int), 0, PICTURE - 1)
        inside &= mask[row, column]
    reach = np.cumprod(inside, axis=1).sum(axis=1) - 1  # the last step that every picture still holds
    push = steps[np.maximum(reach, 0)] * wanted
    edges = np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]])
    for _ in range(HULL_SMOOTHING):
        total, count = push.copy(), np.ones(len(push))
        np.add.at(total, edges[:, 0], push[edges[:, 1]])
        np.add.at(total, edges[:, 1], push[edges[:, 0]])
        np.add.at(count, edges[:, 0], 1.0)
        np.add.at(count, edges[:, 1], 1.0)
        push = total / count
    normals, push = normals[inverse], push[inverse]
    return positions + normals * push[:, None]


def donor_detail(points: np.ndarray, colour: np.ndarray, seen: np.ndarray, unseen: np.ndarray) -> np.ndarray:
    """The fine detail (N_unseen, 3) of ``colour`` at seen points carried to the ``unseen`` ones: each unseen point takes the detail of the seen point lying ``DONOR_REACH`` beyond the centroid of its nearest seen points.

    The detail is the colour less the mean of its ``DETAIL_NEIGHBOURS`` nearest seen points'.  Unseen points near one another look the same way and take the detail of seen points near one another, so a patch of hair no picture
    sees is covered with the texture of the hair that is seen beside it, in coherent runs and not as grain.
    """
    from scipy.spatial import cKDTree

    seen_points = points[seen]
    tree = cKDTree(seen_points)
    _, near = tree.query(seen_points, k=min(DETAIL_NEIGHBOURS, len(seen_points)))
    detail = colour[seen] - colour[seen][near].mean(axis=1)
    target = points[unseen]
    _, around = tree.query(target, k=FILL_NEIGHBOURS)
    centroid = seen_points[around].mean(axis=1)
    toward = centroid - target
    length = np.linalg.norm(toward, axis=1, keepdims=True)
    direction = toward / np.maximum(length, 1e-9)
    donor = tree.query(target + direction * (length + DONOR_REACH))[1]
    return detail[donor]


def fine_detail(points: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """The part of ``colour`` (N, 3) at ``points`` that is finer than its neighbourhood: the colour less the mean of its ``DETAIL_NEIGHBOURS`` nearest points'.

    The back of the head is seen by no head picture; the photograph of the figure's back has its hair, in tones that differ from the pictures'.  Its fine detail laid on the smooth
    fill brings the strands without the tone.
    """
    from scipy.spatial import cKDTree

    if len(points) <= DETAIL_NEIGHBOURS:
        return np.zeros_like(colour)
    _, near = cKDTree(points).query(points, k=DETAIL_NEIGHBOURS)
    return colour - colour[near].mean(axis=1)


def back_view(
    work: Path, positions: np.ndarray, triangles: np.ndarray, restore_rotation: np.ndarray
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray] | None:
    """The back picture of a figure as (rotation, scale, centre, picture, mask), or None where it has none.

    The picture shows the head from behind, with no face landmarks to fit a camera to.  Its camera is the restored picture's turned half a circle about the vertical axis;
    the scale and the shift that lay the head's silhouette over the picture's mask are found as the body's cameras are (``labels.fit_front_camera``).
    """
    picture_path, mask_path = work / 'face_back.png', work / 'face_mask_back.png'
    if not picture_path.exists() or not mask_path.exists():
        return None
    rotation = np.diag([-1.0, 1.0, -1.0]) @ restore_rotation
    mask = np.asarray(Image.open(mask_path).resize((PICTURE, PICTURE))) > 127
    camera = labels.fit_front_camera(positions @ rotation.T, triangles, mask, glview.Viewer(PICTURE))
    picture = np.asarray(Image.open(picture_path).convert('RGB').resize((PICTURE, PICTURE), Image.LANCZOS))
    return rotation, camera.scale, np.array([camera.cx, camera.cy]), picture, mask


class HeadPainter:
    """Colours of the fitted head's surface from the restored head pictures of a figure, for ``atlas_bake.bake``.

    Calling it with the points and unit normals of texels (N, 3), and optionally the label of each, answers (colours (N, 3), weights (N,)); the weight is 0 where a texel is not on the head or no picture sees it,
    and rises to 1 as the pictures that see it add up to ``FULL_MASS`` of squarely facing weight.  ``plane`` and ``fade`` fade the weight out from ``plane`` to ``fade`` above it, where the head meets the body.
    """

    def __init__(self, work: Path, plane: float, fade: float) -> None:
        from scipy.spatial import cKDTree

        self.plane, self.fade = plane, fade
        mesh = trimesh.load(work / 'head.glb', force='mesh', process=False)
        self.positions, self.triangles = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
        self.surface = cKDTree(np.asarray(trimesh.sample.sample_surface(mesh, 200000, seed=5)[0]))
        index, points = table_points(
            HeadMesh(self.positions, self.triangles, np.zeros((len(self.positions), 2)), 0)
        )
        self.brow = float(
            points[list(index).index(BROW), 1]
        )  # the crown and the ears and neck below it are filled apart
        self.views: list[tuple[np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        viewer = glview.Viewer(PICTURE)

        def add(
            rotation: np.ndarray, scale: float, centre: np.ndarray, picture: np.ndarray, mask: np.ndarray
        ) -> None:
            """Record a picture with its camera, the mask eroded, and the head's depth seen through the camera."""
            from scipy import ndimage

            viewer.upload((self.positions @ rotation.T).astype(np.float32), self.triangles.astype(np.uint32))
            depth, _, identity = viewer.render(
                (0.0, 0.0, 1.0), (centre[0], centre[1], 0.0), PICTURE / (2.0 * scale)
            )[:3]
            inside = ndimage.binary_erosion(mask, iterations=MASK_MARGIN) & (identity >= 0)
            self.views.append((rotation, scale, centre, picture, inside, depth))

        views = picture_views(work, points, index)
        for view, rotation, scale, centre, placed, pixels in views:
            picture = (
                Image.open(work / f'face_{view}.png').convert('RGB').resize((PICTURE, PICTURE), Image.LANCZOS)
            )
            add(
                rotation,
                scale,
                centre,
                face_cameras.warp_picture(np.asarray(picture), placed, pixels),
                warped_mask(work, view, placed, pixels),
            )
        restore = next((entry for entry in views if entry[0] == 'restore'), None)
        back = None if restore is None else back_view(work, self.positions, self.triangles, restore[1])
        if back is not None:
            add(*back)

    def __call__(
        self, points: np.ndarray, normals: np.ndarray, baked: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        from scipy import ndimage

        total, mass = np.zeros((len(points), 3)), np.zeros(len(points))
        for rotation, scale, centre, picture, seen, depth in self.views:
            turned = points @ rotation.T
            column = PICTURE / 2.0 + scale * (turned[:, 0] - centre[0])
            row = PICTURE / 2.0 - scale * (turned[:, 1] - centre[1])
            inside = (column >= 0) & (column < PICTURE - 1) & (row >= 0) & (row < PICTURE - 1)
            c, r = np.clip(column.astype(int), 0, PICTURE - 1), np.clip(row.astype(int), 0, PICTURE - 1)
            visible = inside & seen[r, c] & (np.abs(depth[r, c] - turned[:, 2]) < VISIBLE_DEPTH)
            facing = normals @ rotation[2]
            weight = np.where(visible, np.clip((facing - FACING_MIN) / FACING_RAMP, 0.0, 1.0) ** 2, 0.0)
            colour = np.stack(
                [
                    ndimage.map_coordinates(
                        picture[..., k].astype(float), [row - 0.5, column - 0.5], order=1, mode='nearest'
                    )
                    for k in range(3)
                ],
                axis=1,
            )
            total += colour * weight[:, None]
            mass += weight
        on_head = self.surface.query(points)[0] < ON_HEAD
        colour = total / np.maximum(mass, 1e-12)[:, None]
        fade = np.clip((points[:, 1] - self.plane) / self.fade, 0.0, 1.0) * on_head
        share = np.clip(mass / FULL_MASS, 0.0, 1.0)
        seen = on_head & (share >= 1.0)
        unseen = on_head & ~seen
        weight = share * fade
        if seen.sum() >= FILL_NEIGHBOURS and unseen.any():
            # a texel the pictures see only a little takes the rest of its colour from the fill, so there is no edge where the pictures stop
            filled = diffuse(points, colour, seen, unseen, (points[:, 1] > self.brow).astype(int))
            colour[unseen] = (
                share[unseen, None] * colour[unseen] + (1.0 - share[unseen, None]) * filled[unseen]
            )
            weight[unseen] = fade[unseen]
            colour[unseen] += DONOR_GAIN * donor_detail(points, colour, seen, unseen)
            if baked is not None:
                colour[unseen] += DETAIL_GAIN * fine_detail(points[unseen], baked[unseen])
            np.clip(colour, 0.0, 255.0, out=colour)
        return colour, weight


Painter = Callable[..., tuple[np.ndarray, np.ndarray]]


def has_painter(work: Path) -> bool:
    """Whether ``work`` holds a parametric head to paint from: ``graft_options.json`` says so and the head pictures' cameras exist."""
    path = work / OPTIONS
    return (
        path.exists()
        and bool(json.loads(path.read_text()).get('parametric', False))
        and (work / 'face_cameras.json').exists()
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('names', nargs='*')
    parser.add_argument(
        '--landmark-table', action='store_true', help='rebuild parametric_head_landmarks.json'
    )
    parser.add_argument(
        '--relabel',
        action='store_true',
        help='relabel the clothing faces on the grafted head as hair instead of fitting a head',
    )
    arguments = parser.parse_args()
    if arguments.landmark_table:
        scratch = Path(os.environ.get('TMPDIR', '/tmp')) / 'parametric_head'
        scratch.mkdir(exist_ok=True)
        make_landmark_table(os.environ['MEDIAPIPE_PYTHON'], scratch)
    for character in arguments.names:
        if arguments.relabel:
            print(
                character, relabel_head(CORPUS / character / 'work' / 'triposg'), 'faces relabelled as hair'
            )
        else:
            print(character, write_head(character))
