"""A skeleton, skin weights and the A pose for textured corpus figures: python rig_figure.py NAME [NAME ...]

Reads ``corpus/NAME/work/triposg/`` ``textured.glb`` (``apply_bake.py``), ``atlas.png``, ``roughness.png``, ``normal.png``, ``mask_front.png`` and
``pose_landmarks.json`` (``pose_landmarks.py``).  The body landmarks are lifted onto the mesh through the front camera (``rigfit``), the donor skeleton of
``opengl_people.rigging`` is fitted to them, the mesh is unposed to the donor's A pose, and ``rigged.glb`` is the figure skinned to that skeleton with
the donor's retargeted clips.  ``rig.json`` records the joints.  View it with ``oglc-view rigged.glb --animation Walk_Loop``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import labels
import numpy as np
import rigfit
import trimesh
from PIL import Image

from opengl_people.bodyshape import Macros, Shaper
from opengl_people.export import export_rigged_glb
from opengl_people.motion import load_or_retarget
from opengl_people.paths import cache_directory
from opengl_people.rigging import Rig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import glview  # noqa: E402 the path above is needed first

HEAD_BLEND = 0.04  # the length below the neck cut over which the head's weight fades to the neck's
CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'


def joints_of(work: Path, positions: np.ndarray, faces: np.ndarray, viewer) -> dict[str, np.ndarray]:
    """The body joints of the figure in ``work``, named as ``rigfit.LANDMARKS``, lifted onto the mesh through the fitted front camera."""
    mask = np.asarray(Image.open(work / 'mask_front.png')) > 0
    camera = labels.fit_front_camera(positions, faces, mask, viewer)
    pose = json.loads((work / 'pose_landmarks.json').read_text())['pose']
    pixels = np.array([pose[number][:2] for number in rigfit.LANDMARKS.values()], float)
    lifted = rigfit.lift_landmarks(pixels, camera, positions, faces)
    missing = [
        name for name, point in zip(rigfit.LANDMARKS, lifted, strict=True) if not np.isfinite(point).all()
    ]
    if missing:
        raise RuntimeError(f'landmarks off the mesh: {missing}')
    return dict(zip(rigfit.LANDMARKS, lifted, strict=True))


def rig_figure(name: str, rig: Rig, donor: np.ndarray, library, viewer) -> dict:
    """Write ``rigged.glb`` and ``rig.json`` for corpus figure ``name`` and return the summary."""
    work = CORPUS / name / 'work' / 'triposg'
    mesh = trimesh.load(work / 'textured.glb', force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    normals = np.asarray(mesh.vertex_normals, float)
    uv = np.asarray(mesh.visual.uv, float)
    joints = joints_of(work, positions, faces, viewer)
    index = {n: i for i, n in enumerate(rig.names)}
    posed, tails, body = rigfit.fit_posed_heads(rig.names, donor, joints, floor=float(positions[:, 1].min()))
    rest = rigfit.a_pose_heads(rig.names, rig.parent, donor, posed, body)
    rest_tails = rigfit.a_pose_tails(rig.names, rest, donor, posed, tails, body)
    hand_size = {
        side: float(np.linalg.norm(tails[index[side + 'Hand']] - posed[index[side + 'Hand']]))
        for side in ('left', 'right')
    }
    turns = rigfit.bone_turns(rig.names, posed, tails, rest, rest_tails, body, rig.parent)
    joint_ids, weights = rigfit.bone_weights(positions, posed, tails, body)
    plane = json.loads((work / 'graft.json').read_text())['plane'] if (work / 'graft.json').exists() else float(0.5 * (posed[index['neck']][1] + posed[index['head']][1]))
    joint_ids, weights = rigfit.rigid_above(positions, joint_ids, weights, index['head'], plane, HEAD_BLEND, len(rig.names))
    rest_positions, rest_normals = rigfit.unpose(positions, normals, joint_ids, weights, turns, posed, rest)
    again = rigfit.skin(rest_positions, joint_ids, weights, turns, posed, rest)
    error = float(np.abs(again - positions).max())
    pictures = {
        'base_color': Image.open(work / 'atlas.png').convert('RGB'),
        'metallic_roughness': Image.open(work / 'roughness.png').convert('RGB'),
        'normal': Image.open(work / 'normal.png').convert('RGB'),
    }
    flipped = np.stack([uv[:, 0], 1.0 - uv[:, 1]], axis=1)
    data = export_rigged_glb(
        rig,
        rest,
        library,
        {
            'positions': rest_positions,
            'normals': rest_normals,
            'uv': flipped,
            'triangles': faces,
            'joints': joint_ids,
            'weights': weights,
        },
        pictures,
        name=name,
    )
    staged = work / 'rigged.glb.new'
    staged.write_bytes(data)
    os.replace(staged, work / 'rigged.glb')
    summary = {
        'unpose_error': error,
        'height': float(np.ptp(rest_positions[:, 1])),
        'joints': {n: [round(float(v), 4) for v in joints[n]] for n in joints},
        'a_pose': {rig.names[b]: [round(float(v), 4) for v in rest[b]] for b in body},
        'hand': hand_size,
    }
    staged = work / 'rig.json.new'
    staged.write_text(json.dumps(summary))
    os.replace(staged, work / 'rig.json')
    return summary


def main(names: list[str]) -> None:
    shaper = Shaper(None)
    rig = Rig.load(shaper.data)
    donor = rig.heads(shaper.shape(Macros()))
    library = load_or_retarget(rig, rig.rest_translations(donor), cache_directory() / 'clips.npz')
    viewer = glview.Viewer(832)
    for name in names:
        summary = rig_figure(name, rig, donor, library, viewer)
        print(
            name, f'height {summary["height"]:.3f}', f'unpose error {summary["unpose_error"]:.2e}', flush=True
        )


if __name__ == '__main__':
    main(sys.argv[1:])
