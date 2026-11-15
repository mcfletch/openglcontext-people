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

import atlas_bake
import cleanup
import handswap
import head_graft
import labels
import lods
import numpy as np
import rigfit
import trimesh
import triposg_figure
from PIL import Image

from opengl_people.bodyshape import Macros, Shaper
from opengl_people.export import export_rigged_glb
from opengl_people.motion import load_or_retarget
from opengl_people.paths import cache_directory
from opengl_people.rigging import Rig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import glview  # noqa: E402 the path above is needed first

LEVELS = (3000, 1500)  # triangles of the lower levels of detail, each its own file with the skeleton and no clips
SHOE_LABELS = (9, 10)  # the segmenter's left and right shoe
SMOOTHING = 6  # iterations of weight diffusion over the surface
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


def rig_figure(name: str, rig: Rig, donor: np.ndarray, library, viewer, hands: dict | None = None) -> dict:
    """Write ``rigged.glb`` and ``rig.json`` for corpus figure ``name`` and return the summary."""
    work = CORPUS / name / 'work' / 'triposg'
    mesh = trimesh.load(work / 'textured.glb', force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    normals = np.asarray(mesh.vertex_normals, float)
    loaded = np.asarray(mesh.visual.uv, float)
    uv = np.stack([loaded[:, 0], 1.0 - loaded[:, 1]], axis=1)  # trimesh flips v on loading: this is the atlas's own, row r at v = r / size, and what glTF holds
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
    face_labels = np.load(head_graft.labels_path(work))
    if len(face_labels) == len(faces):
        in_shoe = np.zeros(len(positions), bool)
        in_shoe[faces[np.isin(face_labels, SHOE_LABELS)].ravel()] = True
        for side in ('left', 'right'):  # a shoe does not bend at the toes
            joint_ids, weights = rigfit.merge_bone(joint_ids, weights, in_shoe, index[side + 'Toes'], index[side + 'Foot'], len(rig.names))
    joint_ids, weights = rigfit.smooth_weights(positions, faces, joint_ids, weights, len(rig.names), iterations=SMOOTHING)
    plane = (
        json.loads((work / 'graft.json').read_text())['plane']
        if (work / 'graft.json').exists()
        else float(0.5 * (posed[index['neck']][1] + posed[index['head']][1]))
    )
    joint_ids, weights = rigfit.rigid_above(
        positions, joint_ids, weights, index['head'], plane, HEAD_BLEND, len(rig.names)
    )
    rest_positions, rest_normals = rigfit.unpose(positions, normals, joint_ids, weights, turns, posed, rest)
    again = rigfit.skin(rest_positions, joint_ids, weights, turns, posed, rest)
    error = float(np.abs(again - positions).max())
    pictures = {
        'base_color': Image.open(work / 'atlas.png').convert('RGB'),
        'metallic_roughness': Image.open(work / 'roughness.png').convert('RGB'),
        'normal': Image.open(work / 'normal.png').convert('RGB'),
    }
    mesh_arrays = {
        'positions': rest_positions,
        'normals': rest_normals,
        'uv': uv,
        'triangles': faces,
        'joints': joint_ids,
        'weights': weights,
    }
    hand_report: dict = {}
    if hands is not None:
        mesh_arrays, hand_report = swap_hands(
            work, rig, donor, rest, posed, mesh_arrays, pictures, hands, index
        )
    data = export_rigged_glb(rig, rest, library, mesh_arrays, pictures, name=name)
    importance = cleanup.importance(mesh_arrays['positions'], mesh_arrays['triangles'])
    levels = {'faces': [len(mesh_arrays['triangles'])]}
    for level, target in enumerate(LEVELS, start=1):
        reduced = lods.reduce_rigged(mesh_arrays, target, importance)
        staged = work / f'rigged_lod{level}.glb.new'
        staged.write_bytes(export_rigged_glb(rig, rest, library, reduced, pictures, name=f'{name}_lod{level}', clips=[]))
        os.replace(staged, work / f'rigged_lod{level}.glb')
        levels['faces'].append(len(reduced['triangles']))
    staged = work / 'rigged.glb.new'
    staged.write_bytes(data)
    os.replace(staged, work / 'rigged.glb')
    summary = {
        'unpose_error': error,
        'height': float(np.ptp(rest_positions[:, 1])),
        'joints': {n: [round(float(v), 4) for v in joints[n]] for n in joints},
        'a_pose': {rig.names[b]: [round(float(v), 4) for v in rest[b]] for b in body},
        'hand': hand_size,
        'hands': hand_report,
        'levels': levels,
    }
    staged = work / 'rig.json.new'
    staged.write_text(json.dumps(summary))
    os.replace(staged, work / 'rig.json')
    return summary


def donor_hands(shaper: Shaper, rig: Rig) -> dict:
    """The donor's two hands (``handswap.Hand``) at about 900 triangles each, with the donor's neutral base positions."""
    positions = shaper.shape(Macros())
    triangles = shaper.base.groups['body'].base_triangles
    return {
        side: handswap.donor_hand(
            positions, triangles, rig.skin_bones, rig.skin_weights, rig.names, side,
            lambda p, t, n: triposg_figure.reduce_to(p, t, n, boundary_weight=3.0),
        )
        for side in ('left', 'right')
    }  # fmt: skip


def swap_hands(
    work: Path,
    rig: Rig,
    donor: np.ndarray,
    rest: np.ndarray,
    posed: np.ndarray,
    mesh: dict,
    pictures: dict,
    hands: dict,
    index: dict,
) -> tuple[dict, dict]:
    """``mesh`` with each skin hand replaced by the donor's, and a patch of the atlas painted the arm's skin colour for the donor hand to read.

    The donor hand is scaled by the ratio of the figure's forearm to the donor's (the scale the skeleton's fingers were placed at) and moved to the
    A-pose wrist.  Its vertices all read one 16 texel square of the atlas, found where no chart is, which gets the skin colour, the skin roughness and
    a flat normal in the three pictures.
    """
    face_labels = np.load(head_graft.labels_path(work))
    if len(face_labels) != len(mesh['triangles']):
        return mesh, {'skipped': 'labels do not match the mesh'}
    colour_map = np.asarray(pictures['base_color'])
    size = colour_map.shape[0]
    found, _ = atlas_bake.rasterise(mesh['uv'], mesh['triangles'], size)
    row, column = handswap.free_block(found >= 0)
    skin = handswap.skin_colour(colour_map, mesh['uv'], mesh['triangles'], face_labels)
    centre = np.array([(column + 8) / size, (row + 8) / size])
    report: dict = {}
    for side in ('left', 'right'):
        hand_bone, forearm = index[side + 'Hand'], index[side + 'LowerArm']
        axis = rest[hand_bone] - rest[forearm]
        factor = float(
            np.linalg.norm(posed[hand_bone] - posed[forearm])
            / max(np.linalg.norm(donor[hand_bone] - donor[forearm]), 1e-9)
        )
        mesh, face_labels, result = handswap.swap_hand(
            mesh,
            face_labels,
            hand_bone,
            rest[hand_bone],
            axis / np.linalg.norm(axis),
            hands[side],
            donor[hand_bone],
            factor,
        )
        if result['joined']:
            start, count = result['donor']
            mesh['uv'][start : start + count] = centre
        report[side] = result
    if any(entry['joined'] for entry in report.values()):
        for key, value in (
            ('base_color', skin),
            ('metallic_roughness', (0, int(atlas_bake.ROUGHNESS[14] * 255), 0)),
            ('normal', (128, 128, 255)),
        ):
            picture = np.array(pictures[key])
            picture[row : row + 16, column : column + 16] = value
            pictures[key] = Image.fromarray(picture.astype(np.uint8))
    return mesh, report


def main(names: list[str]) -> None:
    shaper = Shaper(None)
    rig = Rig.load(shaper.data)
    donor = rig.heads(shaper.shape(Macros()))
    hands = donor_hands(shaper, rig)
    library = load_or_retarget(rig, rig.rest_translations(donor), cache_directory() / 'clips.npz')
    viewer = glview.Viewer(832)
    for name in names:
        summary = rig_figure(name, rig, donor, library, viewer, hands)
        print(
            name, f'height {summary["height"]:.3f}', f'unpose error {summary["unpose_error"]:.2e}', flush=True
        )


if __name__ == '__main__':
    main(sys.argv[1:])
