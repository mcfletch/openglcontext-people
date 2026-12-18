"""A head modelled from the head's own picture, grafted onto the corpus figures: python graft_head.py NAME [NAME ...]

For each character with a usable ``restore`` face view (``face_views.py``, ``face_cameras.py``) the head picture goes to the
flux-server ``/v1/3d/geometry`` endpoint, which writes ``corpus/NAME/work/triposg/head.glb``.  ``head_graft`` registers
that head to ``figure.glb`` and joins the two at the neck, and ``figure_head.glb`` is the result, which
``apply_labels.py`` and ``apply_bake.py`` use in place of ``figure.glb`` when it exists.

    python graft_head.py NAME ... [--url http://172.17.0.1:8000] [--budget 10000] [--regenerate]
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
import parametric_head
import run_corpus
import trimesh
import triposg_figure
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import glview  # noqa: E402 the path above is needed first

CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
SILHOUETTE_MARGIN = (
    0.01  # units: how far past the side silhouette a body surface point may lie and still be used
)
REGISTRATION_LIMIT = 0.01  # the head's mean distance to the body, as a share of the figure's height


def neck_height(
    positions: np.ndarray,
    faces: np.ndarray,
    face_labels: np.ndarray,
    radius: float,
    floor: float = -np.inf,
    reach: tuple[float, float] = (0.05, 1.0),
    chin: float | None = None,
) -> float:
    """The height of the cut: of twenty heights between ``reach[0]`` and ``reach[1]`` times ``radius`` below the chin, the one whose plane crosses the body in the fewest loops.

    The chin is the low end of the face label.  Hair that hangs below it makes a cut there several loops; a lower cut crosses the neck alone.  ``chin`` overrides the chin found from the labels, where the head is known to have one.  Heights at or below ``floor``,
    the lowest point of the head mesh, are left out: a cut below the head has no loop to meet.
    """
    face = labels.head_vertices(positions, faces, face_labels)
    if chin is None:
        chin = float(np.percentile(positions[face][:, 1], 5))
    heights = chin - np.linspace(reach[0], reach[1], 20) * radius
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


COLLAR_LABELS = (
    4,
    5,
    7,
    17,
)  # upper-clothes, skirt, dress and scarf: what rises past the neck cut round the neck is the body's own
COLLAR_REACH = 0.04  # how far below the cut a collar face may reach and still be kept whole
PARAMETRIC_REACH = (
    0.25,
    0.45,
)  # in head heights below the chin: a fitted head has a neck of its own, cut where the neck is a plain cylinder, above the shoulders (everything above the cut is bound rigid to the head)
NECK_RADIUS = 0.32  # the neck's radius from the head's axis, in radii of the head region
OPTIONS = 'graft_options.json'  # a figure's own choices for its graft, in its work directory; none means the defaults
STAGE = 10  # the open head is first reduced to this many times the budget, with its boundary held loosely, and then to the budget with its boundary held


def keeps_collar(work: Path) -> bool:
    """Whether the figure's ``graft_options.json`` asks for the body's collar to be kept (``{"collar": true}``).

    A high collar reaches the chin and the plane cuts the body shoulder wide; the generated head then carries a collar of its own, guessed from the picture, and stands as a slab on the body's.
    Whether a figure has one is a judgement of the picture, so it is the figure's to say; no label separates a collar from a shirt's neck.
    """
    path = work / OPTIONS
    return bool(json.loads(path.read_text()).get('collar', False)) if path.exists() else False


def has_parametric_head(work: Path) -> bool:
    """Whether the figure's ``graft_options.json`` says its ``head.glb`` is already in the body's frame (``{"parametric": true}``), as ``parametric_head.py`` writes it: no registration, no generator to ask."""
    path = work / OPTIONS
    return bool(json.loads(path.read_text()).get('parametric', False)) if path.exists() else False


def reduce_open_head(positions: np.ndarray, faces: np.ndarray, budget: int) -> tuple[np.ndarray, np.ndarray]:
    """The open head of ``positions`` and ``faces`` at about ``budget`` triangles with its cut boundary kept flat.

    The cut of a generated head is thousands of vertices long, more than a budget of four thousand triangles can hold, and a reduction that must thin it as well as the surface
    can fold it off its plane (a bob of hair collapsed to a loop of five vertices nine centimetres tall).  The first stage thins the boundary with the surface, and the second holds
    what is left.
    """
    positions, faces = triposg_figure.reduce_to(positions, faces, STAGE * budget, boundary_weight=3.0)
    return triposg_figure.reduce_to(positions, faces, budget, lock_boundary=True)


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


def side_view(
    work: Path, positions: np.ndarray, faces: np.ndarray
) -> tuple[np.ndarray, labels.FrontCamera] | None:
    """The side photograph's mask and the camera that lays the side-turned mesh over it; None where the figure has no side mask."""
    path = work / 'mask_side.png'
    if not path.exists():
        return None
    mask = np.asarray(Image.open(path)) > 0
    turned = positions @ atlas_bake.ROTATIONS['side'].T
    return mask, labels.fit_front_camera(turned, faces, mask, glview.Viewer(mask.shape[0]))


def head_volume(
    work: Path,
    surface: np.ndarray,
    positions: np.ndarray,
    faces: np.ndarray,
    centre: np.ndarray,
    radius: float,
) -> conform.Volume:
    """The ``Volume`` of the body's head, from its ``surface`` points.

    The body model's head can reach past the person's side silhouette (a braid made a lump) or fall short of it (a deep headscarf).  Where the figure has a side mask the surface points outside
    it are left out, and the back of the silhouette is added as points.
    """
    seen = side_view(work, positions, faces)
    if seen is not None:
        mask, camera = seen
        surface = surface[
            conform.within_side_mask(
                surface, mask, camera.scale, camera.cx, camera.cy, margin=SILHOUETTE_MARGIN
            )
        ]
        rear = conform.rear_outline(
            mask,
            camera.scale,
            camera.cx,
            camera.cy,
            centre[1] - 0.5 * radius,
            centre[1] + 1.3 * radius,
            float(centre[0]),
        )
    else:
        rear = None
    return conform.Volume.build(surface, centre, radius, float(np.ptp(positions[:, 1])), outline=rear)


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
    parametric = has_parametric_head(work)
    if not parametric and (regenerate or not (work / 'head.glb').exists()):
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
    if parametric:
        scale, rotation, shift, error = 1.0, np.eye(3), np.zeros(3), 0.0
    else:
        scale, rotation, shift, error = head_graft.register(head, body, centre, radius)
    height = float(np.ptp(positions[:, 1]))
    if error > REGISTRATION_LIMIT * height:
        print(name, f'head does not fit the body: {error:.4f}')
        return None
    surface = np.asarray(trimesh.sample.sample_surface(body, 400000, seed=3)[0])
    head_volume(work, surface, positions, faces, centre, radius).save(work / conform.VOLUME)
    moved = conform.apply_all(
        work, scale * np.asarray(head.vertices, float) @ rotation.T + shift
    )  # toward the picture, where fields have been made
    render_head(
        work,
        trimesh.Trimesh(((moved - shift) / scale) @ rotation, np.asarray(head.faces), process=False),
        (scale, rotation, shift),
    )
    chin = float(np.percentile(positions[labels.head_vertices(positions, faces, found)][:, 1], 5))
    if parametric:
        chin = parametric_head.chin_height(
            moved, np.asarray(head.faces)
        )  # the labels' chin runs down the neck where the skin is labelled face
    plane = neck_height(
        positions,
        faces,
        found,
        float(moved[:, 1].max()) - chin
        if parametric
        else radius,  # the reach is in head heights for a fitted head
        floor=float(moved[:, 1].min()) + 0.02 * height,
        chin=chin if parametric else None,
        **({'reach': PARAMETRIC_REACH} if parametric else {}),
    )
    axis = np.array([centre[0], centre[2]])
    neck = NECK_RADIUS * radius
    head_faces = np.asarray(head.faces)
    collar = np.zeros(len(faces), bool)
    if keeps_collar(work):
        head_faces = head_faces[
            ~head_graft.collar_zone(moved, head_faces, chin, axis, neck)
        ]  # the picture's collar and shoulders, as guessed
        collar = head_graft.collar_faces(
            positions, faces, np.isin(found, COLLAR_LABELS), plane - COLLAR_REACH, chin, axis, neck
        )  # from below the cut, so the faces that meet the kept ones are whole and nothing is cut beside them
    result, triangles, report = head_graft.graft(
        (positions, faces),
        (moved, head_faces),
        plane,
        lambda p, f: reduce_open_head(p, f, budget),
        keep=collar,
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
    parser.add_argument('--budget', type=int, default=10000, help='triangles of the head above the neck')
    parser.add_argument(
        '--regenerate', action='store_true', help='ask the server again where head.glb exists'
    )
    arguments = parser.parse_args()
    results = [
        graft_figure(n, arguments.url, arguments.budget, arguments.regenerate) for n in arguments.names
    ]  # every name, whatever the others do
    sys.exit(0 if all(results) else 1)
