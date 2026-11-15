"""How faithfully a baked atlas reproduces the picture it was made from.

``through_camera`` samples the atlas at the uv of every pixel a camera sees, which is the model as the camera sees it, lit by nothing and shaded by nothing.  Through the
camera of the picture a head was modelled from it should give that picture back; ``colour_difference`` and ``edge_agreement`` say how far it does.
"""

from __future__ import annotations

import numpy as np

__all__ = ['colour_difference', 'edge_agreement', 'through_camera']


def through_camera(
    viewer,
    positions: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    atlas: np.ndarray,
    rotation: np.ndarray,
    scale: float,
    centre: np.ndarray,
    size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """(image, covered): the (``size``, ``size``, 3) picture of ``atlas`` (S, S, 3) on the mesh seen through the orthographic camera, and the pixels the mesh covers.

    The camera is ``face_cameras.project``'s: ``rotation`` turns the mesh to face it, ``scale`` is pixels to a unit and ``centre`` the (x, y) of the turned mesh at the picture's
    middle.  ``uv`` is per vertex, (u, v) addressing ``atlas[int(v * S), int(u * S)]``; the colour at a pixel is the atlas read bilinearly at its barycentric uv in its face.
    """
    from scipy import ndimage

    turned = positions @ rotation.T
    viewer.upload(turned.astype(np.float32), faces.astype(np.uint32))
    identity = viewer.render((0.0, 0.0, 1.0), (centre[0], centre[1], 0.0), size / (2.0 * scale))[2]
    covered = identity >= 0
    rows, columns = np.nonzero(covered)
    face = identity[rows, columns]
    x = centre[0] + (columns + 0.5 - size / 2.0) / scale
    y = centre[1] - (rows + 0.5 - size / 2.0) / scale
    corners = turned[faces[face]][:, :, :2]
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    determinant = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    determinant = np.where(np.abs(determinant) < 1e-12, 1.0, determinant)
    w0 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / determinant
    w1 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / determinant
    weights = np.stack([w0, w1, 1.0 - w0 - w1], axis=1)
    point_uv = np.einsum('nk,nkc->nc', weights, uv[faces[face]])
    side = atlas.shape[0]
    image = np.zeros((size, size, 3))
    for channel in range(3):
        image[rows, columns, channel] = ndimage.map_coordinates(
            atlas[..., channel].astype(float),
            [point_uv[:, 1] * side - 0.5, point_uv[:, 0] * side - 0.5],
            order=1,
            mode='nearest',
        )
    return image, covered


def colour_difference(a: np.ndarray, b: np.ndarray, region: np.ndarray) -> float:
    """The mean CIE Lab distance between the (H, W, 3) pictures ``a`` and ``b`` (0 to 255) over ``region``."""
    import atlas_bake

    return float(
        np.linalg.norm(
            atlas_bake._lab(np.asarray(a, float)[region]) - atlas_bake._lab(np.asarray(b, float)[region]),
            axis=1,
        ).mean()
    )


def edge_agreement(a: np.ndarray, b: np.ndarray, region: np.ndarray) -> float:
    """The correlation of the edge maps of the (H, W, 3) pictures ``a`` and ``b`` over ``region``, 1 where their edges coincide."""
    import edge_register

    def grey(picture: np.ndarray) -> np.ndarray:
        return np.asarray(picture, float)[..., :3].mean(axis=2) / 255.0

    return edge_register.agreement(edge_register.edge_map(grey(a)), edge_register.edge_map(grey(b)), region)


def fidelity_figure(name: str) -> dict | None:
    """Write ``fidelity.json`` for corpus figure ``name`` and return it: the baked atlas through the restored picture's camera against the aligned picture, over the face's oval.

    ``colour`` is the mean Lab distance and ``edges`` the edge correlation; None where the figure has no usable restore view.
    """
    import json
    import os
    import sys
    from pathlib import Path

    import trimesh
    from PIL import Image, ImageDraw

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent / 'clothes_reduce'))
    import apply_bake
    import face_cameras
    import glview
    import head_graft

    work = apply_bake.CORPUS / name / 'work' / 'triposg'
    cameras = json.loads((work / 'face_cameras.json').read_text()).get('restore', {})
    if not cameras.get('usable') or not (work / 'atlas.png').exists():
        return None
    mesh = trimesh.load(head_graft.figure_path(work), force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    new_positions, new_faces, uv = apply_bake.unwrap_figure(
        positions, faces, np.load(head_graft.labels_path(work))
    )
    atlas = np.asarray(Image.open(work / 'atlas.png').convert('RGB'))
    size = cameras['size']
    viewer = glview.Viewer(size)
    rotation, scale, centre = np.array(cameras['rotation']), cameras['scale'], np.array(cameras['centre'])
    image, covered = through_camera(
        viewer, new_positions, new_faces, uv, atlas, rotation, scale, centre, size
    )
    landmarks = np.array(json.loads((work / 'face_landmarks.json').read_text())['restore'], float)[:468, :2]
    oval = landmarks[list(face_cameras.FACE_OVAL)] * (size / 1024.0)
    canvas = Image.new('L', (size, size), 0)
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in oval], fill=1)
    region = (np.asarray(canvas) > 0) & covered
    reference = np.asarray(Image.open(work / 'face_restore_aligned.png').convert('RGB').resize((size, size)))
    report = {
        'colour': round(colour_difference(image, reference, region), 2),
        'edges': round(edge_agreement(image, reference, region), 3),
    }
    staged = work / 'fidelity.json.new'
    staged.write_text(json.dumps(report))
    os.replace(staged, work / 'fidelity.json')
    return report


if __name__ == '__main__':
    import sys

    for character in sys.argv[1:]:
        print(character, fidelity_figure(character), flush=True)
