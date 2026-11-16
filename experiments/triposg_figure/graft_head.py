"""A head modelled from the head's own picture, grafted onto the corpus figures: python graft_head.py NAME [NAME ...]

For each character with a usable ``restore`` face view (``face_views.py``, ``face_cameras.py``) the head picture goes to the
flux-server ``/v1/3d/geometry`` endpoint, which writes ``corpus/NAME/work/triposg/head.glb``.  ``head_graft`` registers
that head to ``figure.glb`` and joins the two at the neck, and ``figure_head.glb`` is the result, which
``apply_labels.py`` and ``apply_bake.py`` use in place of ``figure.glb`` when it exists.

    python graft_head.py NAME ... [--url http://172.17.0.1:8000] [--budget 4000] [--regenerate]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import atlas_bake
import conform
import head_graft
import labels
import numpy as np
import run_corpus
import trimesh
import triposg_figure
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import glview  # noqa: E402 the path above is needed first

CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
REGISTRATION_LIMIT = 0.01  # the head's mean distance to the body, as a share of the figure's height


def neck_height(
    positions: np.ndarray, faces: np.ndarray, labels: np.ndarray, radius: float, floor: float = -np.inf
) -> float:
    """The height of the cut: of twenty heights from the chin to a head's radius below it, the one whose plane crosses the body in the fewest loops.

    The chin is the low end of the face label.  Hair that hangs below it makes a cut there several loops; a lower cut crosses the neck alone.  Heights at or below ``floor``,
    the lowest point of the head mesh, are left out: a cut below the head has no loop to meet.
    """
    face = np.unique(faces[labels == 11])
    chin = float(np.percentile(positions[face][:, 1], 5))
    heights = chin - np.linspace(0.05, 1.0, 20) * radius
    return head_graft.quietest_plane(
        positions, faces, heights[heights > floor] if (heights > floor).any() else heights[:1]
    )


def head_picture(work: Path) -> Path | None:
    """Write ``head_rgba.png``, the restored head with its mask as alpha, or None where there is no usable restore view."""
    found = json.loads((work / 'face_cameras.json').read_text())
    if not found.get('restore', {}).get('usable'):
        return None
    colour = np.asarray(Image.open(work / 'face_restore.png').convert('RGB'))
    mask = np.asarray(Image.open(work / 'face_mask_restore.png'))
    picture = work / 'head_rgba.png'
    Image.fromarray(np.dstack([colour, mask]), 'RGBA').save(picture)
    return picture


def render_head(
    work: Path, head: trimesh.Trimesh, registration: tuple[float, np.ndarray, np.ndarray]
) -> None:
    """Write ``head_render.png``, a grey shaded picture of the head mesh from the restored picture's side, and ``head_render.npz``.

    The camera is the one that lays the mesh's silhouette over the restored picture's mask.  The npz holds the depth
    image, the mask of covered pixels, that camera's scale and centre and the registration (scale, rotation, shift) to the
    body's frame, which ``face_cameras.py`` uses to put landmarks found on the picture (``face_landmarks.py``) on the surface.
    """
    mask = np.asarray(Image.open(work / 'face_mask_restore.png')) > 127
    positions, faces = triposg_figure.reduce_to(
        np.asarray(head.vertices, float), np.asarray(head.faces), 60000
    )
    viewer = glview.Viewer(mask.shape[0])
    camera = labels.fit_front_camera(positions, faces, mask, viewer)
    depth, _, identity = viewer.render((0.0, 0.0, 1.0), (camera.cx, camera.cy, 0.0), camera.extent)[:3]
    covered = identity >= 0
    normals = atlas_bake.smooth_normals(positions, faces)[faces].mean(axis=1)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    lit = np.zeros(identity.shape)
    light = np.array([0.3, 0.4, 0.85]) / np.linalg.norm([0.3, 0.4, 0.85])
    lit[covered] = np.clip(normals[identity[covered]] @ light, 0.0, 1.0)
    grey = np.where(covered, 0.25 + 0.7 * lit, 0.78)
    Image.fromarray((np.dstack([grey] * 3) * 255).astype(np.uint8)).save(work / 'head_render.png')
    scale, rotation, shift = registration
    np.savez(
        work / 'head_render.npz', depth=depth, covered=covered, camera=[camera.scale, camera.cx, camera.cy, camera.size],
        scale=scale, rotation=rotation, shift=shift,
    )  # fmt: skip


def rear_of_head(
    work: Path, positions: np.ndarray, faces: np.ndarray, centre: np.ndarray, radius: float
) -> np.ndarray:
    """The points of the back of the head the side photograph's silhouette gives, (N, 3); none where the figure has no side mask.

    The body model's head falls short of the silhouette behind it by a few centimetres where the hair or a headscarf is deep.
    """
    path = work / 'mask_side.png'
    if not path.exists():
        return np.zeros((0, 3))
    mask = np.asarray(Image.open(path)) > 0
    turned = positions @ atlas_bake.ROTATIONS['side'].T
    camera = labels.fit_front_camera(turned, faces, mask, glview.Viewer(mask.shape[0]))
    return conform.rear_outline(
        mask,
        camera.scale,
        camera.cx,
        camera.cy,
        centre[1] - 0.5 * radius,
        centre[1] + 1.3 * radius,
        float(centre[0]),
    )


def graft_figure(name: str, url: str, budget: int, regenerate: bool) -> dict | None:
    """Make ``figure_head.glb`` for ``name`` and return what was done, or None where there is no head to graft."""
    work = CORPUS / name / 'work' / 'triposg'
    for stale in (
        'graft.json',
        'figure_head.glb',
        'face_labels_head.npy',
        'labels_head.glb',
        'head_render.npz',
        'head_render.png',
        conform.VOLUME,
    ):
        (work / stale).unlink(missing_ok=True)  # a figure that gets no head must not keep the last one's
    picture = head_picture(work)
    if picture is None:
        print(name, 'no usable restore view')
        return None
    if regenerate or not (work / 'head.glb').exists():
        run_corpus.request_geometry(url, picture, work / 'head.glb', depth=9, steps=20, chunk=100000)
    body = trimesh.load(work / 'figure.glb', force='mesh', process=False)
    head = trimesh.load(work / 'head.glb', force='mesh', process=False)
    positions, faces = np.asarray(body.vertices, float), np.asarray(body.faces)
    found = np.load(work / 'face_labels.npy')
    region = labels.head_region(positions, faces, found)
    if region is None:
        print(name, 'no face label')
        return None
    centre, radius = region
    scale, rotation, shift, error = head_graft.register(head, body, centre, radius)
    surface = np.asarray(trimesh.sample.sample_surface(body, 400000, seed=3)[0])
    conform.Volume.build(
        np.vstack([surface, rear_of_head(work, positions, faces, centre, radius)]), centre, radius
    ).save(work / conform.VOLUME)
    height = float(np.ptp(positions[:, 1]))
    if error > REGISTRATION_LIMIT * height:
        print(name, f'head does not fit the body: {error:.4f}')
        return None
    moved = conform.apply_all(
        work, scale * np.asarray(head.vertices, float) @ rotation.T + shift
    )  # toward the picture, where fields have been made
    render_head(
        work,
        trimesh.Trimesh(((moved - shift) / scale) @ rotation, np.asarray(head.faces), process=False),
        (scale, rotation, shift),
    )
    plane = neck_height(positions, faces, found, radius, floor=float(moved[:, 1].min()) + 0.02 * height)
    result, triangles, report = head_graft.graft(
        (positions, faces),
        (moved, np.asarray(head.faces)),
        plane,
        lambda p, f: triposg_figure.reduce_to(p, f, budget, boundary_weight=3.0),
    )
    trimesh.Trimesh(result, triangles, process=False).export(work / 'figure_head.glb')
    summary = {'scale': scale, 'error': error, 'plane': plane, 'faces': len(triangles), **report}
    staged = work / 'graft.json.new'
    staged.write_text(json.dumps(summary))
    os.replace(staged, work / 'graft.json')
    print(name, summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('names', nargs='+')
    parser.add_argument('--url', default='http://172.17.0.1:8000')
    parser.add_argument('--budget', type=int, default=4000, help='triangles of the head above the neck')
    parser.add_argument(
        '--regenerate', action='store_true', help='ask the server again where head.glb exists'
    )
    arguments = parser.parse_args()
    results = [
        graft_figure(n, arguments.url, arguments.budget, arguments.regenerate) for n in arguments.names
    ]  # every name, whatever the others do
    sys.exit(0 if all(results) else 1)
