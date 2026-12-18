"""How closely a baked atlas reproduces the photographs: python evaluate_bake.py NAME [NAME ...]

The mesh is textured with its atlas and seen through a view's fitted camera; each pixel the mesh covers, at least ``MARGIN`` pixels inside the person's mask, is
compared with the photograph's pixel in CIE Lab (colour difference E76, 2 to 3 is the least a viewer notices).  ``compare`` scores one view; ``main`` scores
the front and back of each corpus figure from ``textured.glb``'s files and prints the mean, the median and the share of pixels over 15.
"""

from __future__ import annotations

import sys
from pathlib import Path

import atlas_bake
import head_graft
import labels
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import glview  # noqa: E402 the path above is needed first

CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
MARGIN = 6


def _sample(atlas: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Bilinear colours of ``atlas`` at ``uv`` (N, 2), u across and v down the picture."""
    height, width = atlas.shape[:2]
    x = np.clip(uv[:, 0] * width - 0.5, 0, width - 1)
    y = np.clip(uv[:, 1] * height - 0.5, 0, height - 1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    top = atlas[y0, x0] * (1 - fx) + atlas[y0, x1] * fx
    bottom = atlas[y1, x0] * (1 - fx) + atlas[y1, x1] * fx
    return top * (1 - fy) + bottom * fy


def compare(
    positions: np.ndarray,
    faces: np.ndarray,
    uv: np.ndarray,
    atlas: np.ndarray,
    photo: np.ndarray,
    mask: np.ndarray,
    camera: labels.FrontCamera,
    viewer,
) -> dict[str, float]:
    """{'pixels', 'mean', 'median', 'bad'}: the Lab difference between the textured mesh seen through ``camera`` and ``photo`` over the mask, and
    the share of those pixels that differ by more than 15."""
    viewer.upload(positions.astype(np.float32), faces.astype(np.uint32))
    height, _, ident = viewer.render((0.0, 0.0, 1.0), (camera.cx, camera.cy, 0.0), camera.extent)
    inner = ndimage.binary_erosion(mask, iterations=MARGIN) & (ident >= 0)
    rows, columns = np.nonzero(inner)
    triangle = ident[rows, columns]
    point = np.stack(
        [
            camera.cx + (columns + 0.5 - camera.size / 2.0) / camera.scale,
            camera.cy - (rows + 0.5 - camera.size / 2.0) / camera.scale,
            height[rows, columns],
        ],
        axis=1,
    )
    a, b, c = (positions[faces[triangle, k]] for k in range(3))
    v0, v1, v2 = b - a, c - a, point - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    denominator = np.maximum(d00 * d11 - d01 * d01, 1e-18)
    w1 = (d11 * d20 - d01 * d21) / denominator
    w2 = (d00 * d21 - d01 * d20) / denominator
    weights = np.stack([1.0 - w1 - w2, w1, w2], axis=1)
    coordinates = np.einsum('nk,nkc->nc', weights, uv[faces[triangle]])
    seen = _sample(atlas.astype(np.float64), coordinates)
    difference = np.linalg.norm(
        atlas_bake._lab(seen) - atlas_bake._lab(photo[rows, columns].astype(np.float64)), axis=1
    )
    return {
        'pixels': float(len(difference)),
        'mean': float(difference.mean()),
        'median': float(np.median(difference)),
        'bad': float((difference > 15).mean()),
    }


def main() -> None:
    import apply_bake

    for name in sys.argv[1:]:
        work = CORPUS / name / 'work' / 'triposg'
        mesh = trimesh.load(head_graft.figure_path(work), force='mesh', process=False)
        positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
        face_labels = np.load(head_graft.labels_path(work))
        atlas = np.asarray(Image.open(work / 'atlas.png').convert('RGB'))
        new_positions, new_faces, uv = apply_bake.unwrap_figure(positions, faces, face_labels)
        report = {}
        for view in ('front', 'back'):
            photo = np.asarray(Image.open(work / f'{view}.png').convert('RGB'))
            mask = np.asarray(Image.open(work / f'mask_{view}.png')) > 0
            viewer = glview.Viewer(photo.shape[0])
            camera = labels.fit_front_camera(positions @ atlas_bake.ROTATIONS[view].T, faces, mask, viewer)
            turned = new_positions @ atlas_bake.ROTATIONS[view].T
            report[view] = compare(turned, new_faces, uv, atlas, photo, mask, camera, viewer)
        print(
            name,
            {
                view: (round(s['mean'], 1), round(s['median'], 1), round(s['bad'], 3))
                for view, s in report.items()
            },
            flush=True,
        )


if __name__ == '__main__':
    main()
