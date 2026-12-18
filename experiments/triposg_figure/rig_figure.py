"""A skeleton, skin weights and the A pose for textured corpus figures: python rig_figure.py NAME [NAME ...]

Reads ``corpus/NAME/work/triposg/`` ``textured.glb`` (``apply_bake.py``), ``atlas.png``, ``roughness.png``, ``normal.png``, ``mask_front.png`` and
``pose_landmarks.json`` (``pose_landmarks.py``).  The body landmarks are lifted onto the mesh through the front camera (``rigfit``), the donor skeleton of
``openglcontext_people.rigging`` is fitted to them, the mesh is unposed to the donor's A pose, and ``rigged.glb`` is the figure skinned to that skeleton with
the donor's retargeted clips.  ``rig.json`` records the joints.  View it with ``oglc-view rigged.glb --animation Walk_Loop``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import atlas_bake
import cleanup
import figure_check
import handswap
import head_graft
import labels
import lods
import numpy as np
import rigfit
import trimesh
import triposg_figure
import underbody
from PIL import Image

from openglcontext_people.bodyshape import Macros, Shaper
from openglcontext_people.export import export_rigged_glb
from openglcontext_people.motion import load_or_retarget
from openglcontext_people.paths import cache_directory
from openglcontext_people.rigging import Rig

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import glview  # noqa: E402 the path above is needed first

LEVELS = (
    3000,
    1500,
)  # triangles of the lower levels of detail, each its own file with the skeleton and no clips
TRUNK_LABELS = (8, 16)  # a belt and a bag hang on the trunk and thighs, whichever arm is beside them
TRUNK_BONES = ('hips', 'spine', 'chest', 'upperChest', 'leftUpperLeg', 'rightUpperLeg')
SHOE_LABELS = (9, 10)  # the segmenter's left and right shoe
LAYER_REACH = 0.035  # metres: clothes lie this close over the skin they cover
SMOOTHING = 6  # iterations of weight diffusion over the surface
ANKLE_SHARE = 0.3  # how far along the sole from the heel the leg stands
HEIGHTS = json.loads((HERE / 'heights.json').read_text())
DEFAULT_HEIGHT = 1.7  # metres, for a figure the table does not name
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


def head_turn(work: Path) -> np.ndarray | None:
    """The rotation that levels the figure's head, or None where there is no grafted head.

    The grafted head was generated from a level, frontal portrait, so its own frame faces straight ahead; the rotation that registered it onto the body's head
    (``graft_head.py``) is how far the head was tilted in the photograph, and the inverse is the turn that brings it level.
    """
    render = work / 'head_render.npz'
    if not render.exists():
        return None
    return np.asarray(np.load(render)['rotation']).T


def donor_radii(shaper: Shaper, rig: Rig, donor: np.ndarray) -> np.ndarray:
    """How thick the donor's body is round each bone, in the donor's units (``rigfit.bone_radii``)."""
    index = {name: i for i, name in enumerate(rig.names)}
    tails = np.full_like(donor, np.nan)
    for bone, child in rigfit.PRIMARY.items():
        tails[index[bone]] = donor[index[child]]
    for side in ('left', 'right'):
        tails[index[side + 'Hand']] = donor[index[side + 'MiddleProximal']]
        tails[index[side + 'Toes']] = donor[index[side + 'Toes']] + 0.5 * (
            donor[index[side + 'Toes']] - donor[index[side + 'Foot']]
        )
    tails[index['head']] = donor[index['head']] + (donor[index['head']] - donor[index['neck']])
    return rigfit.bone_radii(
        shaper.shape(Macros()), donor, tails, rig.skin_bones, rig.skin_weights, len(rig.names)
    )


def rig_figure(
    name: str,
    rig: Rig,
    donor: np.ndarray,
    library,
    viewer,
    hands: dict | None = None,
    radii: np.ndarray | None = None,
    under: underbody.Body | None = None,
) -> dict:
    """Write ``rigged.glb`` and ``rig.json`` for corpus figure ``name`` and return the summary."""
    work = CORPUS / name / 'work' / 'triposg'
    mesh = trimesh.load(work / 'textured.glb', force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    normals = atlas_bake.smooth_normals(
        positions, faces
    )  # welded across the atlas's charts: trimesh's own are per vertex and light each chart's edge differently
    loaded = np.asarray(mesh.visual.uv, float)
    uv = np.stack(
        [loaded[:, 0], 1.0 - loaded[:, 1]], axis=1
    )  # trimesh flips v on loading: this is the atlas's own, row r at v = r / size, and what glTF holds
    joints = joints_of(work, positions, faces, viewer)
    index = {n: i for i, n in enumerate(rig.names)}
    floor = float(positions[:, 1].min())
    soles = positions[positions[:, 1] < floor + 0.02 * float(np.ptp(positions[:, 1]))]
    depth = float(
        soles[:, 2].min() + ANKLE_SHARE * np.ptp(soles[:, 2])
    )  # the legs stand over the heel end of the feet: the hips hang over the ankle
    posed, tails, body = rigfit.fit_posed_heads(rig.names, donor, joints, floor=floor, depth=depth)
    rest = rigfit.a_pose_heads(rig.names, rig.parent, donor, posed, body)
    rest_tails = rigfit.a_pose_tails(rig.names, rest, donor, posed, tails, body)
    hand_size = {
        side: float(np.linalg.norm(tails[index[side + 'Hand']] - posed[index[side + 'Hand']]))
        for side in ('left', 'right')
    }
    turns = rigfit.bone_turns(
        rig.names,
        posed,
        tails,
        rest,
        rest_tails,
        body,
        rig.parent,
        level=(index['leftFoot'], index['rightFoot']),
    )
    level_head = head_turn(work)
    if level_head is not None:
        turns[index['head']] = level_head  # the head looks straight ahead in the A pose
    face_labels = np.load(head_graft.labels_path(work))
    on_belt = np.zeros(len(positions), bool)
    if len(face_labels) == len(faces):
        on_belt[faces[np.isin(face_labels, TRUNK_LABELS)].ravel()] = True
    trunk = tuple(index[name] for name in TRUNK_BONES)
    size = float(np.ptp(positions[:, 1])) / float(
        np.ptp(donor[:, 1])
    )  # the mesh's units for the donor's: radii and distances must agree
    joint_ids, weights = rigfit.bone_weights(
        positions, posed, tails, body, exclude=(index['root'],), restrictions=((on_belt, trunk),),
        radii=None if radii is None else radii * size, reference=0.08 * size,
    )  # fmt: skip
    if len(face_labels) == len(faces):
        in_shoe = np.zeros(len(positions), bool)
        in_shoe[faces[np.isin(face_labels, SHOE_LABELS)].ravel()] = True
        for side in ('left', 'right'):  # a shoe does not bend at the toes
            joint_ids, weights = rigfit.merge_bone(
                joint_ids, weights, in_shoe, index[side + 'Toes'], index[side + 'Foot'], len(rig.names)
            )
    joint_ids, weights = rigfit.smooth_weights(
        positions, faces, joint_ids, weights, len(rig.names), iterations=SMOOTHING
    )
    plane = (
        json.loads((work / 'graft.json').read_text())['plane']
        if (work / 'graft.json').exists()
        else float(0.5 * (posed[index['neck']][1] + posed[index['head']][1]))
    )
    joint_ids, weights = rigfit.share_weights(
        positions, joint_ids, weights, len(rig.names), radius=LAYER_REACH * size
    )  # a garment and the skin under it move together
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
    face_labels = np.load(head_graft.labels_path(work))
    if hands is not None:
        mesh_arrays, hand_report, face_labels = swap_hands(
            work, rig, donor, rest, posed, mesh_arrays, pictures, hands, index
        )
    bare = mesh_arrays
    under_mesh = None
    if under is not None and 'palette' in hand_report:
        under_mesh = add_underbody(
            bare,
            under,
            donor,
            rest,
            rest_tails,
            rig,
            hand_report['palette'],
            np.asarray(pictures['base_color']).shape[0],
        )
    metres = float(HEIGHTS.get(name, DEFAULT_HEIGHT))
    scale = metres / float(np.ptp(bare['positions'][:, 1]))
    origin = rest[
        index['root']
    ].copy()  # the soles' height under the hips: the figure stands on y = 0 with its hips over the origin
    bare = {**bare, 'positions': (bare['positions'] - origin) * scale}
    if under_mesh is not None:
        under_mesh = {**under_mesh, 'positions': (under_mesh['positions'] - origin) * scale}
    rest = (rest - origin) * scale
    parts: dict[str, dict] = {}
    main = bare
    if len(face_labels) == len(bare['triangles']):
        garments = np.isin(face_labels, GARMENT_LABELS)
        if garments.any() and not garments.all():
            main, parts['garments'] = submesh(bare, ~garments), submesh(bare, garments)
    if under_mesh is not None:
        parts['underbody'] = under_mesh
    on_skin = np.zeros(len(bare['positions']), bool)
    if len(face_labels) == len(bare['triangles']):
        on_skin[bare['triangles'][np.isin(face_labels, SKIN_FACES)].ravel()] = True
    report = figure_check.check_figure(rig, rest, bare, library, under_mesh, donor, on_skin)
    if len(face_labels) == len(bare['triangles']):
        texture = figure_check.check_texture(
            bare['positions'],
            bare['triangles'],
            bare['uv'],
            np.asarray(pictures['base_color']),
            labels.face_core(bare['positions'], bare['triangles'], face_labels, atlas_bake.FACE_CORE),
            float(np.ptp(bare['positions'][:, 1])),
        )
        report['measures'].update(texture['measures'])
        report['flags'] += texture['flags']
        report['errors'] = sum(flag['severity'] == 'error' for flag in report['flags'])
        report['warnings'] = sum(flag['severity'] == 'warning' for flag in report['flags'])
        report['ok'] = report['errors'] == 0
    staged = work / 'check.json.new'
    staged.write_text(json.dumps(report))
    os.replace(staged, work / 'check.json')
    data = export_rigged_glb(rig, rest, library, main, pictures, name=name, parts=parts)
    importance = cleanup.importance(bare['positions'], bare['triangles'])
    levels = {'faces': [len(bare['triangles'])]}
    for level, target in enumerate(LEVELS, start=1):
        reduced = lods.reduce_rigged(bare, target, importance)
        staged = work / f'rigged_lod{level}.glb.new'
        staged.write_bytes(
            export_rigged_glb(rig, rest, library, reduced, pictures, name=f'{name}_lod{level}', clips=[])
        )
        os.replace(staged, work / f'rigged_lod{level}.glb')
        levels['faces'].append(len(reduced['triangles']))
    staged = work / 'rigged.glb.new'
    staged.write_bytes(data)
    os.replace(staged, work / 'rigged.glb')
    summary = {
        'unpose_error': error,
        'height': float(np.ptp(bare['positions'][:, 1])),
        'scale': scale,
        'joints': {n: [round(float(v), 4) for v in joints[n]] for n in joints},
        'a_pose': {rig.names[b]: [round(float(v), 4) for v in rest[b]] for b in body},
        'hand': hand_size,
        'hands': hand_report,
        'levels': levels,
        'check': {key: report[key] for key in ('ok', 'errors', 'warnings')},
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


#: The bones of each garment-coloured group of the body (``underbody.GROUPS``) and the labels whose colour it takes; a group takes the skin's where bare skin covers most of it.
PALETTE = (
    ('trunk', (4, 7, 17), ('hips', 'spine', 'chest', 'upperChest', 'neck', 'leftShoulder', 'rightShoulder')),
    ('arms', (4, 7), ('leftUpperArm', 'leftLowerArm', 'rightUpperArm', 'rightLowerArm')),
    ('thighs', (6, 5, 7), ('leftUpperLeg', 'rightUpperLeg')),
    ('calves', (6, 5, 7), ('leftLowerLeg', 'rightLowerLeg')),
)


def paint_palette(work: Path, mesh: dict, pictures: dict, rig: Rig) -> tuple[int, int, np.ndarray]:
    """(row, column, face labels): a 16 texel square of the atlas, found where no chart is, painted in five cells for the donor's hands and body to read.

    The first cell is the arm's skin colour (the hands'); the others are, for the body's trunk, arms, thighs and calves (``PALETTE``), the colour of the figure's garment
    there, or the skin's where garments cover under half of the figure's faces on those bones.  Each cell has its roughness and a flat normal in the three pictures.
    ``handswap.cell_uv`` with ``cells=5`` gives the middle of a cell.
    """
    face_labels = np.load(head_graft.labels_path(work))
    colour_map = np.asarray(pictures['base_color'])
    size = colour_map.shape[0]
    found, _ = atlas_bake.rasterise(mesh['uv'], mesh['triangles'], size)
    row, column = handswap.free_block(found >= 0)
    skin = handswap.skin_colour(colour_map, mesh['uv'], mesh['triangles'], face_labels)
    uv, triangles = mesh['uv'], mesh['triangles']
    index = {name: i for i, name in enumerate(rig.names)}
    owner = mesh['joints'][triangles[:, 0], 0]
    colours, labels_used = [skin], [14]
    for _, garment, bones in PALETTE:
        on_group = np.isin(owner, [index[name] for name in bones])
        covered = np.isin(face_labels, garment)
        cloth = float((on_group & covered).sum() / max(on_group.sum(), 1))
        colours.append(
            handswap.median_colour(colour_map, uv, triangles, face_labels, (garment,), skin)
            if cloth >= 0.5
            else skin
        )
        labels_used.append(garment[0] if cloth >= 0.5 else 14)
    roughness = lambda label: int(atlas_bake.ROUGHNESS[label] * 255)  # noqa: E731 a short reader of the table
    cells = len(colours)
    edges = np.linspace(0, 16, cells + 1).round().astype(int)
    for key, values in (
        ('base_color', colours),
        ('metallic_roughness', [(0, roughness(label), 0) for label in labels_used]),
        ('normal', [(128, 128, 255)] * cells),
    ):
        picture = np.array(pictures[key])
        for cell, value in enumerate(values):
            picture[row : row + 16, column + edges[cell] : column + edges[cell + 1]] = value
        pictures[key] = Image.fromarray(picture.astype(np.uint8))
    return row, column, face_labels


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
) -> tuple[dict, dict, np.ndarray]:
    """``mesh`` with each skin hand replaced by the donor's, and the atlas's palette square (``paint_palette``) added for the donor hand to read.

    The donor hand is scaled by the ratio of the figure's forearm to the donor's (the scale the skeleton's fingers were placed at) and moved to the
    A-pose wrist.  Its vertices all read the palette's skin cell.  ``report`` has each side's result and the palette square's (row, column).
    """
    if len(np.load(head_graft.labels_path(work))) != len(mesh['triangles']):
        return mesh, {'skipped': 'labels do not match the mesh'}, np.load(head_graft.labels_path(work))
    row, column, face_labels = paint_palette(work, mesh, pictures, rig)
    size = np.asarray(pictures['base_color']).shape[0]
    centre = handswap.cell_uv(row, column, 0, size, cells=5)
    report: dict = {'palette': (row, column)}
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
    return mesh, report, face_labels


#: The labels of the figure's garments and what hangs on them: a belt, a bag, a scarf.  Their faces are a part of their own in the file, apart from skin, hair and shoes.
GARMENT_LABELS = (4, 5, 6, 7, 8, 16, 17)
SKIN_FACES = (11, 12, 13, 14, 15)  # the segmenter's face, legs and arms


def submesh(mesh: dict, faces: np.ndarray) -> dict:
    """The part of ``mesh`` made of the triangles in the boolean ``faces``, its vertices renumbered from zero."""
    kept = mesh['triangles'][faces]
    used = np.unique(kept)
    remap = np.full(len(mesh['positions']), -1)
    remap[used] = np.arange(len(used))
    return {key: mesh[key][used] for key in ('positions', 'normals', 'uv', 'joints', 'weights')} | {
        'triangles': remap[kept]
    }


def add_underbody(
    mesh: dict,
    body: underbody.Body,
    donor: np.ndarray,
    rest: np.ndarray,
    rest_tails: np.ndarray,
    rig: Rig,
    palette: tuple[int, int],
    size: int,
) -> dict:
    """``mesh`` with the donor's body fitted under it: scaled to the figure's bones, pulled in behind the figure's surface, and coloured by the palette.

    The body's vertices lean on the donor's bones.  Each is moved in along the line out from its bone until it is inside the surface of the mesh, so it is hidden where the mesh
    has a surface and shows where it has a gap.  Its upper part reads the palette's middle cell and its legs the right one.
    """
    index = {name: i for i, name in enumerate(rig.names)}
    scales = np.full(len(rig.names), float(np.ptp(rest[:, 1])) / float(np.ptp(donor[:, 1])))
    for bone, child in rigfit.PRIMARY.items():
        before, after = (
            np.linalg.norm(donor[index[child]] - donor[index[bone]]),
            np.linalg.norm(rest[index[child]] - rest[index[bone]]),
        )
        if before > 1e-6 and after > 1e-6:
            scales[index[bone]] = after / before
    fitted = underbody.fit_body(body, donor, rest, scales)
    owner = body.joints[:, 0]
    start = rest[owner]
    end = np.where(np.isfinite(rest_tails[owner]), rest_tails[owner], start)
    along = end - start
    t = np.clip(
        np.einsum('vk,vk->v', fitted - start, along) / np.maximum(np.einsum('vk,vk->v', along, along), 1e-12),
        0.0,
        1.0,
    )
    axis_points = start + t[:, None] * along
    shrunk, hidden = underbody.shrink_inside(fitted, axis_points, mesh['positions'], mesh['triangles'])
    row, column = palette
    uv = np.array([handswap.cell_uv(row, column, 1 + group, size, cells=5) for group in range(4)])[body.group]
    return {
        'positions': shrunk,
        'normals': handswap._normals(shrunk, body.triangles),
        'uv': uv,
        'triangles': body.triangles,
        'joints': body.joints,
        'weights': body.weights,
    }


def main(names: list[str]) -> None:
    shaper = Shaper(None)
    rig = Rig.load(shaper.data)
    donor = rig.heads(shaper.shape(Macros()))
    hands = donor_hands(shaper, rig)
    radii = donor_radii(shaper, rig, donor)
    body = underbody.donor_body(
        shaper.shape(Macros()), shaper.base.groups['body'].base_triangles, rig.skin_bones, rig.skin_weights, rig.names,
        lambda p, t, n: triposg_figure.reduce_to(p, t, n, boundary_weight=3.0),
    )  # fmt: skip
    library = load_or_retarget(rig, rig.rest_translations(donor), cache_directory() / 'clips.npz')
    viewer = glview.Viewer(832)
    for name in names:
        summary = rig_figure(name, rig, donor, library, viewer, hands, radii, body)
        print(
            name, f'height {summary["height"]:.3f}', f'unpose error {summary["unpose_error"]:.2e}', flush=True
        )


if __name__ == '__main__':
    main(sys.argv[1:])
