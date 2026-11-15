"""Orthographic cameras for generated head pictures, from face landmarks lifted onto the mesh.

A landmark of the photograph's face is lifted onto the mesh through the front camera, which gives it a 3D position.  The same landmark in a generated
head picture (turned 45 degrees, or sharper) is a pixel, and ``camera_from_pixels`` finds the rotation, scale and shift of the orthographic camera
that puts the first on the second.  ``fit_face_cameras`` does this for each picture of a corpus figure and writes ``face_cameras.json``.
"""

from __future__ import annotations

import numpy as np

__all__ = ['camera_from_pixels', 'plausible', 'residual']


def camera_from_pixels(points: np.ndarray, pixels: np.ndarray, size: int, iterations: int = 8) -> tuple[np.ndarray, float, np.ndarray]:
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


def plausible(view: str, yaw: float) -> bool:
    """Whether a head picture asked for as ``view`` ('restore', 'left' or 'right') is turned that way: within 15 degrees of facing the camera, or 25 to 70
    degrees to the left (positive yaw) or right (negative)."""
    if view == 'restore':
        return abs(yaw) < 15.0
    if view == 'left':
        return 25.0 < yaw < 70.0
    return -70.0 < yaw < -25.0


def residual(points: np.ndarray, pixels: np.ndarray, rotation: np.ndarray, scale: float, centre: np.ndarray, size: int) -> float:
    """The median distance in pixels between ``pixels`` and where the camera puts ``points``."""
    turned = points @ rotation.T
    columns = size / 2.0 + scale * (turned[:, 0] - centre[0])
    rows = size / 2.0 - scale * (turned[:, 1] - centre[1])
    return float(np.median(np.hypot(columns - pixels[:, 0], rows - pixels[:, 1])))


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
    import glview
    import labels

    work = here.parent / 'clothes_reduce' / 'corpus' / name / 'work' / 'triposg'
    mesh = trimesh.load(work / 'figure.glb', force='mesh', process=False)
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
    inside = (columns >= 0) & (columns < front.size) & (rows >= 0) & (rows < front.size)
    surface = np.full(len(crop), np.nan)
    surface[inside] = depth[rows[inside].astype(int), columns[inside].astype(int)]
    on_mesh = np.isfinite(surface)
    # the face's own shape (MediaPipe's relative depth, in crop pixels, growing away from the camera) in the mesh's units, put on the surface by
    # the median offset between it and the mesh's depth: the mesh's face is too smooth to give a landmark a depth of its own
    relief = -crop[:, 2] * (side / 1024.0) / front.scale
    offset = float(np.median(surface[on_mesh] - relief[on_mesh])) if on_mesh.any() else 0.0
    lifted = np.column_stack(
        [front.cx + (columns - front.size / 2.0) / front.scale, front.cy - (rows - front.size / 2.0) / front.scale, relief + offset]
    )
    out: dict = {'front_overlap': front.overlap, 'lifted': int(on_mesh.sum())}
    for view in ('restore', 'left', 'right'):
        landmarks = found.get(view)
        if landmarks is None or on_mesh.sum() < 60:
            out[view] = {'usable': False}
            continue
        pixels = np.array(landmarks, float)[:468, :2] * (front.size / 1024.0)
        rotation, scale, centre = camera_from_pixels(lifted[on_mesh], pixels[on_mesh], front.size)
        error = residual(lifted[on_mesh], pixels[on_mesh], rotation, scale, centre, front.size)
        yaw = float(np.degrees(np.arctan2(rotation[2][0], rotation[2][2])))
        out[view] = {
            'usable': bool(error < limit and plausible(view, yaw)),
            'residual': error,
            'yaw': yaw,
            'rotation': rotation.tolist(),
            'scale': scale,
            'centre': centre.tolist(),
            'size': front.size,
        }
    staged = work / 'face_cameras.json.new'
    staged.write_text(json.dumps(out))
    os.replace(staged, work / 'face_cameras.json')
    return out


if __name__ == '__main__':
    import sys

    for character in sys.argv[1:]:
        result = fit_face_cameras(character)
        print(character, {k: (round(v['residual'], 1), round(v['yaw'])) if isinstance(v, dict) and 'residual' in v else v for k, v in result.items()}, flush=True)
