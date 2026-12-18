"""Automatic checks of a rigged figure: pose it every way a game will, and measure what goes wrong.

A rigged figure is judged without a window or a person.  ``check_figure`` skins the mesh on the CPU in a battery of poses (arms up, bent over, a leg lifted, kneeling, a squat,
a twist, and frames of the animation library) and measures, against the rest pose:

- stretch: edges that grow past a multiple of their length, the mark of a vertex left behind by its bone;
- collapse: triangles that shrink to nothing, the mark of a candy-wrapper joint;
- inversion: triangles turned inside out;
- spikes: a vertex that moves far from where its neighbours' movement puts it;
- exposure: the body kept under the clothes found outside them.

It also checks the rest pose: the figure leaning over its feet, the soles flat, the bones inside the body they animate (a bone offset from the middle of its
vertices by a good part of their radius is misplaced), the two sides alike, the head over the neck, and the height.  Each finding is a ``Flag`` with a severity, a code and a number;
the whole is a dict that serialises to JSON, so a thousand figures are sorted by what the checker says and only the flagged ones are looked at.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import rigfit

from openglcontext_people.rigging import Pose, Rig

__all__ = ['Flag', 'POSES', 'check_figure', 'check_texture', 'outliers', 'pose_rotations', 'skin_pose']

#: Thresholds: ``warning`` and ``error`` levels of each measure.  Lengths are shares of the figure's height unless said.
LIMITS = {
    'stretch': (0.01, 0.04),  # share of edges that grow to more than two and a half times their rest length
    'collapse': (0.005, 0.02),  # share of triangles whose area fell under a tenth of its rest area
    'inversion': (0.10, 0.25),  # share of triangles whose normal turned against its rest normal
    'spike': (
        0.002,
        0.006,
    ),  # share of vertices off their neighbours' movement by more than 5 per cent of the height
    'exposure': (0.15, 0.35),  # share of body vertices outside the clothes by more than a centimetre, at rest
    'exposure_pose': (0.10, 0.25),  # how much that share grows in a pose
    'lean': (0.06, 0.10),  # centre of the mesh's offset from over the feet, front to back
    'sole_tilt': (10.0, 18.0),  # degrees
    'bone_offset': (2.0, 3.0),  # offset of a bone from the middle of its vertices over their radius
    'asymmetry': (0.25, 0.4),  # difference of left and right bone lengths over their mean
    'head_tilt': (15.0, 30.0),  # degrees the neck-to-head line is off the donor's
    'patchiness': (0.06, 0.15),  # share of garment faces whose colour is far from their neighbours'
    'skin_on_garment': (
        0.01,
        0.04,
    ),  # share of garment faces coloured like the figure's skin where their neighbours are not
}
SPIKE_SIZE = 0.05
EXPOSURE_DEPTH = 0.01  # metres: a body vertex this far outside the cloth round it is showing

#: The synthetic poses: ``('point', bone, direction)`` points a bone along a world direction (x to the character's left, y up, z forward) and
#: ``('turn', bone, axis, degrees)`` turns a bone and what hangs from it about a world axis.
POSES: dict[str, list[tuple]] = {
    'arms_up': [
        ('point', f'{s}{b}', (0.25 * k, 1.0, 0.0))
        for s, k in (('left', 1), ('right', -1))
        for b in ('UpperArm', 'LowerArm', 'Hand')
    ],
    'arms_forward': [
        ('point', f'{s}{b}', (0.1 * k, 0.0, 1.0))
        for s, k in (('left', 1), ('right', -1))
        for b in ('UpperArm', 'LowerArm', 'Hand')
    ],
    'arms_behind': [
        ('point', f'{s}{b}', (0.2 * k, -0.3, -1.0))
        for s, k in (('left', 1), ('right', -1))
        for b in ('UpperArm', 'LowerArm', 'Hand')
    ],
    'bend_over': [('turn', b, 'x', 25.0) for b in ('spine', 'chest', 'upperChest')]
    + [('turn', 'neck', 'x', 20.0)],
    'lean_back': [('turn', b, 'x', -15.0) for b in ('spine', 'chest', 'upperChest')],
    'twist': [('turn', b, 'y', 20.0) for b in ('spine', 'chest', 'upperChest')],
    'leg_lift_left': [
        ('point', 'leftUpperLeg', (0.0, 0.0, 1.0)),
        ('point', 'leftLowerLeg', (0.0, -1.0, 0.3)),
    ],
    'leg_lift_right': [
        ('point', 'rightUpperLeg', (0.0, 0.0, 1.0)),
        ('point', 'rightLowerLeg', (0.0, -1.0, 0.3)),
    ],
    'leg_out_left': [
        ('point', 'leftUpperLeg', (0.7, -0.7, 0.0)),
        ('point', 'leftLowerLeg', (0.7, -0.7, 0.0)),
    ],
    'squat': [('point', f'{s}UpperLeg', (0.2 * k, -0.4, 0.9)) for s, k in (('left', 1), ('right', -1))]
    + [('point', f'{s}LowerLeg', (0.2 * k, -0.9, -0.4)) for s, k in (('left', 1), ('right', -1))],
    'kneel': [
        ('point', 'leftUpperLeg', (0.0, -1.0, 0.0)),
        ('point', 'leftLowerLeg', (0.0, -0.1, -1.0)),
        ('point', 'rightUpperLeg', (0.0, 0.0, 1.0)),
        ('point', 'rightLowerLeg', (0.0, -1.0, 0.0)),
    ],
    'head_down': [('turn', 'neck', 'x', 35.0)],
    'head_up': [('turn', 'neck', 'x', -30.0)],
}
#: Frames of the animation library to pose the figure in: (clip, seconds).
CLIP_FRAMES = (
    ('Walk_Loop', 0.4),
    ('Sprint_Loop', 0.2),
    ('Crouch_Idle_Loop', 1.0),
    ('Sitting_Idle_Loop', 0.8),
    ('Sword_Attack', 0.6),
    ('Spell_Simple_Shoot', 0.3),
    ('Dance_Loop', 0.4),
    ('Roll', 0.7),
)


@dataclass
class Flag:
    """One finding: ``severity`` ('warning' or 'error'), a ``code``, a number and a sentence."""

    severity: str
    code: str
    value: float
    message: str
    pose: str = ''

    def as_dict(self) -> dict:
        return {
            'severity': self.severity,
            'code': self.code,
            'value': round(float(self.value), 4),
            'message': self.message,
            'pose': self.pose,
        }


@dataclass
class _Results:
    flags: list[Flag] = field(default_factory=list)
    measures: dict[str, float] = field(default_factory=dict)

    def judge(self, code: str, value: float, message: str, pose: str = '') -> None:
        low, high = LIMITS[code]
        key = f'{code}:{pose}' if pose else code
        self.measures[key] = float(value)
        if value >= high:
            self.flags.append(Flag('error', code, value, message, pose))
        elif value >= low:
            self.flags.append(Flag('warning', code, value, message, pose))


def _quaternion(matrix: np.ndarray) -> np.ndarray:
    """(x, y, z, w) of the 3x3 rotation ``matrix``."""
    m = matrix
    trace = np.trace(m)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        return np.array([(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s])
    i = int(np.argmax(np.diag(m)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + m[i, i] - m[j, j] - m[k, k])
    q = np.zeros(4)
    q[i] = 0.25 * s
    q[j] = (m[j, i] + m[i, j]) / s
    q[k] = (m[k, i] + m[i, k]) / s
    q[3] = (m[k, j] - m[j, k]) / s
    return q


def _turn(axis: str, degrees: float) -> np.ndarray:
    a = np.radians(degrees)
    c, s = np.cos(a), np.sin(a)
    return {
        'x': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        'y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def pose_rotations(rig: Rig, heads: np.ndarray, operations: list[tuple]) -> np.ndarray:
    """(bones, 4) local rotations (x, y, z, w) that carry out ``operations`` (see ``POSES``) on the skeleton whose rest joints are ``heads``.

    A bone ``point``ed has its rest direction (to its primary child, ``rigfit.PRIMARY``) turned onto the direction asked; a ``turn`` rotates it about the axis,
    about its own head; both carry the bones below.  Bones the poses do not name inherit their parent's rotation.
    """
    index = {name: i for i, name in enumerate(rig.names)}
    pointed = {op[1]: np.asarray(op[2], float) for op in operations if op[0] == 'point'}
    turned: dict[str, list[tuple[str, float]]] = {}
    for op in operations:
        if op[0] == 'turn':
            turned.setdefault(op[1], []).append((op[2], op[3]))
    world = [np.eye(3)] * len(rig.names)
    local = np.zeros((len(rig.names), 4))
    local[:, 3] = 1.0
    for bone, name in enumerate(rig.names):
        up = int(rig.parent[bone])
        parent = world[up] if up >= 0 else np.eye(3)
        here = parent
        if name in pointed and name in rigfit.PRIMARY:
            rest_direction = heads[index[rigfit.PRIMARY[name]]] - heads[bone]
            here = rigfit.rotation_between(rest_direction, pointed[name])
        for axis, degrees in turned.get(name, []):
            here = _turn(axis, degrees) @ here
        world[bone] = here
        local[bone] = _quaternion(parent.T @ here)
    return local


def skin_pose(
    rig: Rig,
    heads: np.ndarray,
    rotations: np.ndarray,
    positions: np.ndarray,
    normals: np.ndarray,
    bones: np.ndarray,
    weights: np.ndarray,
    translations=None,
):
    """(positions, normals) of the mesh skinned by ``rotations`` on the skeleton ``heads``: ``rigging.Pose`` with every bone offset as it is at rest unless ``translations`` is given."""
    offsets = rig.rest_translations(heads) if translations is None else translations
    return Pose(rig, heads, rotations, offsets).skin(positions, bones, weights, normals)


def _welded(positions: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(welded vertex of each vertex, unique edges (E, 2) of the welded mesh)."""
    _, welded = np.unique(np.round(positions, 6), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    pairs = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.unique(np.sort(welded[pairs], axis=1), axis=0)
    return welded, edges[edges[:, 0] != edges[:, 1]]


def _areas_and_normals(positions: np.ndarray, triangles: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corners = positions[triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    length = np.linalg.norm(cross, axis=1)
    return 0.5 * length, cross / np.maximum(length, 1e-12)[:, None]


def mesh_flags(
    rest: np.ndarray,
    posed: np.ndarray,
    triangles: np.ndarray,
    welded: np.ndarray,
    edges: np.ndarray,
    height: float,
    results: _Results,
    pose: str,
) -> None:
    """Measure what a pose did to the mesh against its rest and add the flags to ``results``."""
    first = np.unique(welded, return_index=True)[1]
    rest_w, posed_w = rest[first], posed[first]
    rest_length = np.linalg.norm(rest_w[edges[:, 0]] - rest_w[edges[:, 1]], axis=1)
    posed_length = np.linalg.norm(posed_w[edges[:, 0]] - posed_w[edges[:, 1]], axis=1)
    usable = rest_length > 1e-4 * height
    ratio = posed_length[usable] / rest_length[usable]
    stretch = float((ratio > 2.5).mean()) if usable.any() else 0.0
    results.measures[f'stretch_max:{pose}'] = float(ratio.max()) if usable.any() else 1.0
    results.judge(
        'stretch',
        stretch,
        f'{stretch:.2%} of edges grow past two and a half times their length: vertices left behind by their bones',
        pose,
    )
    rest_area, rest_normal = _areas_and_normals(rest, triangles)
    posed_area, posed_normal = _areas_and_normals(posed, triangles)
    real = rest_area > 1e-9
    collapsed = float((posed_area[real] < 0.1 * rest_area[real]).mean())
    results.judge(
        'collapse',
        collapsed,
        f'{collapsed:.1%} of triangles shrink to under a tenth of their area: a joint pinched',
        pose,
    )
    inverted = float((np.einsum('ij,ij->i', rest_normal[real], posed_normal[real]) < -0.5).mean())
    results.judge('inversion', inverted, f'{inverted:.1%} of triangles are turned inside out', pose)
    # the rotation-free measure: how far each vertex is from the mean of its neighbours, in the pose and at rest; a rigid turn leaves it alone, a vertex left behind changes it
    total_rest, total_posed = np.zeros_like(rest_w), np.zeros_like(posed_w)
    count = np.zeros(len(rest_w))
    for a, b in ((edges[:, 0], edges[:, 1]), (edges[:, 1], edges[:, 0])):
        np.add.at(total_rest, a, rest_w[b])
        np.add.at(total_posed, a, posed_w[b])
        np.add.at(count, a, 1)
    divisor = np.maximum(count, 1)[:, None]
    off = np.abs(
        np.linalg.norm(posed_w - total_posed / divisor, axis=1)
        - np.linalg.norm(rest_w - total_rest / divisor, axis=1)
    )
    spiked = float((off[count > 0] > SPIKE_SIZE * height).mean())
    results.judge(
        'spike', spiked, f'{spiked:.2%} of vertices are far from where their neighbours move: spikes', pose
    )


def exposure(
    posed_body: np.ndarray, posed_figure: np.ndarray, figure_normals: np.ndarray, height: float
) -> float:
    """The share of the body's vertices found outside the figure's own surface: each is compared with the nearest figure vertex and its normal."""
    from scipy.spatial import cKDTree

    _, nearest = cKDTree(posed_figure).query(posed_body)
    depth = np.einsum('ij,ij->i', posed_body - posed_figure[nearest], figure_normals[nearest])
    return float((depth > EXPOSURE_DEPTH * height / 1.7).mean())


def rest_flags(
    rig: Rig,
    heads: np.ndarray,
    positions: np.ndarray,
    bones: np.ndarray,
    weights: np.ndarray,
    results: _Results,
    reference: np.ndarray | None = None,
    skin: np.ndarray | None = None,
) -> None:
    """Checks of the figure as it stands at rest: its lean, soles, bones, symmetry and head (against the donor skeleton ``reference``'s).

    ``skin`` (a boolean per vertex) marks the vertices of bare skin: a limb's bone is judged by those that lie no farther along it than its tail, since a skirt or a cloak hangs where it likes and the skin beyond a wrist or an ankle is a hand or a foot, which a swap replaces.
    """
    index = {name: i for i, name in enumerate(rig.names)}
    height = float(np.ptp(positions[:, 1]))
    results.measures['height'] = height
    floor = positions[:, 1].min()
    soles = positions[positions[:, 1] < floor + 0.02 * height]
    feet = 0.5 * (heads[index['leftFoot']] + heads[index['rightFoot']])
    lean = float(abs(positions[:, 2].mean() - feet[2]) / height)
    results.judge(
        'lean', lean, f'the figure leans: its middle is {lean:.0%} of its height from over its feet'
    )
    worst = 0.0
    for sign in (1, -1):
        side = soles[sign * soles[:, 0] > 0.02]
        if len(side) > 10 and np.ptp(side[:, 0]) > 0.03:
            worst = max(worst, abs(float(np.degrees(np.arctan(np.polyfit(side[:, 0], side[:, 1], 1)[0])))))
    results.judge(
        'sole_tilt', worst, f'a sole is tilted {worst:.0f} degrees: the figure stands on the edge of a foot'
    )
    dominant = bones[np.arange(len(bones)), np.argmax(weights, axis=1)]
    offset = 0.0
    worst_bone = ''
    for name, child in rigfit.PRIMARY.items():
        if name in ('root', 'hips', 'head') or 'Shoulder' in name:
            continue
        rows = dominant == index[name]
        if skin is not None and any(part in name for part in ('Arm', 'Leg')):
            rows = rows & skin
        head, tail = heads[index[name]], heads[index[child]]
        along = tail - head
        if skin is not None and any(part in name for part in ('Arm', 'Leg')):
            reach = (positions - head) @ along / max(float(along @ along), 1e-12)
            rows = rows & (
                reach <= 1.0
            )  # skin past the tail is the hand's or the foot's, which a swap replaces
        if rows.sum() < 30:
            continue
        t = np.clip((positions[rows] - head) @ along / max(float(along @ along), 1e-12), 0.0, 1.0)
        across = positions[rows] - (head + t[:, None] * along)
        shift = float(np.linalg.norm(across.mean(axis=0)))
        radius = float(
            np.median(np.linalg.norm(across - across.mean(axis=0), axis=1))
        )  # the body's own width, apart from where it sits
        if radius > 1e-4 and shift / radius > offset:
            offset, worst_bone = shift / radius, name
    results.judge(
        'bone_offset',
        offset,
        f"the {worst_bone} bone is {offset:.0%} of its body's radius off the middle of the vertices it moves",
    )
    lengths = {}
    for name, child in rigfit.PRIMARY.items():
        lengths[name] = float(np.linalg.norm(heads[index[child]] - heads[index[name]]))
    asymmetry = 0.0
    for part in ('UpperArm', 'LowerArm', 'UpperLeg', 'LowerLeg'):
        a, b = lengths['left' + part], lengths['right' + part]
        asymmetry = max(asymmetry, abs(a - b) / max(0.5 * (a + b), 1e-9))
    results.judge('asymmetry', asymmetry, f'left and right limbs differ by {asymmetry:.0%}')

    def lift(skeleton: np.ndarray) -> float:
        up = skeleton[index['head']] - skeleton[index['neck']]
        return float(np.degrees(np.arccos(np.clip(up[1] / max(np.linalg.norm(up), 1e-9), -1, 1))))

    tilt = abs(lift(heads) - (lift(reference) if reference is not None else 0.0))
    results.judge(
        'head_tilt',
        tilt,
        f'the head is {tilt:.0f} degrees off where the donor skeleton holds it above the neck',
    )


def check_figure(
    rig: Rig,
    heads: np.ndarray,
    mesh: dict[str, np.ndarray],
    library=None,
    under: dict[str, np.ndarray] | None = None,
    reference: np.ndarray | None = None,
    skin: np.ndarray | None = None,
    poses: dict[str, list[tuple]] | None = None,
    clip_frames: tuple[tuple[str, float], ...] = CLIP_FRAMES,
) -> dict:
    """Check a rigged figure: ``mesh`` (``positions``, ``normals``, ``triangles``, ``joints``, ``weights``) on the skeleton ``heads`` of ``rig``.

    ``under`` is the body under the clothes, the same keys, kept apart so its exposure can be judged; ``library`` is the ``Clips`` whose frames are posed;
    ``reference`` the donor skeleton's heads, which the head's tilt is compared with; ``skin`` a boolean per vertex of bare skin, which the limb bones are judged by.  Returns
    ``{'ok', 'errors', 'warnings', 'flags', 'measures'}``: ``ok`` is true where no flag is an error.
    """
    results = _Results()
    positions, normals = mesh['positions'], mesh['normals']
    triangles = mesh['triangles']
    height = float(np.ptp(positions[:, 1]))
    rest_flags(rig, heads, positions, mesh['joints'], mesh['weights'], results, reference, skin)
    bare_exposure = 0.0
    if under is not None and len(under['positions']):
        bare_exposure = exposure(under['positions'], positions, normals, height)
        results.judge(
            'exposure',
            bare_exposure,
            f'{bare_exposure:.1%} of the body under the clothes is outside them at rest',
        )
    welded, edges = _welded(positions, triangles)
    battery = POSES if poses is None else poses
    done: list[tuple[str, np.ndarray, np.ndarray | None]] = [
        (name, pose_rotations(rig, heads, operations), None) for name, operations in battery.items()
    ]
    if library is not None:
        for clip, when in clip_frames:
            if clip in library.clips:
                rotation, translation = library.sample(
                    clip, when, rig.rest_translations(heads), rig.names.index('hips')
                )
                done.append((f'{clip}@{when}', rotation, translation))
    for name, rotations, translations in done:
        posed, posed_normals = skin_pose(
            rig, heads, rotations, positions, normals, mesh['joints'], mesh['weights'], translations
        )
        mesh_flags(positions, posed, triangles, welded, edges, height, results, name)
        if under is not None and len(under['positions']):
            body, _ = skin_pose(
                rig,
                heads,
                rotations,
                under['positions'],
                under['normals'],
                under['joints'],
                under['weights'],
                translations,
            )
            grown = exposure(body, posed, posed_normals, height) - bare_exposure
            results.judge(
                'exposure_pose',
                max(grown, 0.0),
                f'{grown:.1%} more of the body under the clothes is outside them',
                name,
            )
    errors = [flag for flag in results.flags if flag.severity == 'error']
    warnings = [flag for flag in results.flags if flag.severity == 'warning']
    return {
        'ok': not errors,
        'errors': len(errors),
        'warnings': len(warnings),
        'flags': [flag.as_dict() for flag in results.flags],
        'measures': {key: round(value, 4) for key, value in results.measures.items()},
    }


def outliers(reports: dict[str, dict], deviations: float = 3.5) -> dict[str, list[tuple[str, float, float]]]:
    """For a batch of reports (by figure name), the figures that stand out from the rest in each measure: ``{measure: [(figure, value, deviations), ...]}``.

    A figure is an outlier in a measure when it lies more than ``deviations`` median absolute deviations (scaled to a standard deviation) above the batch's median, so the
    hardest poses of a hundred figures are ranked without a limit chosen for each; a measure with no spread is skipped.
    """
    table: dict[str, dict[str, float]] = {}
    for name, report in reports.items():
        for key, value in report['measures'].items():
            table.setdefault(key, {})[name] = value
    found: dict[str, list[tuple[str, float, float]]] = {}
    for key, values in table.items():
        numbers = np.array(list(values.values()))
        if len(numbers) < 5:
            continue
        middle = float(np.median(numbers))
        spread = 1.4826 * float(np.median(np.abs(numbers - middle)))
        if spread < 1e-9:
            continue
        for name, value in values.items():
            score = (value - middle) / spread
            if score > deviations:
                found.setdefault(key, []).append((name, value, round(float(score), 1)))
    for entries in found.values():
        entries.sort(key=lambda entry: -entry[2])
    return found


def _lab(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab (D65) of sRGB colours (N, 3) in 0..255."""
    linear = rgb / 255.0
    linear = np.where(linear > 0.04045, ((linear + 0.055) / 1.055) ** 2.4, linear / 12.92)
    xyz = linear @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack(
        [116.0 * f[:, 1] - 16.0, 500.0 * (f[:, 0] - f[:, 1]), 200.0 * (f[:, 1] - f[:, 2])], axis=1
    )


GARMENT_FACES = (4, 5, 6, 7, 8, 16, 17)
SKIN_FACES = (11, 12, 13, 14, 15)


WIDE_REACH = 3.0  # how many reaches round a face its garment is read over, to tell a patch of skin colour from a garment that has it
LOCAL_SHARE = (
    0.25  # the share of skin-coloured faces within one reach at which they are a patch and not a scatter
)
WIDE_SHARE = (
    0.3  # the share of skin-coloured faces over that reach at which they are the garment's own colour
)


def check_texture(
    positions: np.ndarray,
    triangles: np.ndarray,
    uv: np.ndarray,
    atlas: np.ndarray,
    face_labels: np.ndarray,
    height: float,
    reach: float = 0.04,
) -> dict:
    """Judge the colours of a figure's garments: ``{'measures', 'flags'}`` for ``patchiness`` and ``skin_on_garment``.

    Each face takes the colour of the atlas at its centre.  Among the faces labelled as garments, ``patchiness`` is the share whose colour differs by more than 30
    (CIE Lab) from the median of the garment faces within ``reach`` (metres, scaled to the figure's ``height``), and ``skin_on_garment`` the share that is
    within 15 of the figure's skin colour (the median of the faces labelled face, arm or leg) where the garment's own median colour is more than 25 away, and the face touches no skin face (a label
    boundary a face out is not a flank, and where a third or more of the garment faces within three reaches are skin-coloured too, which is a garment of that colour, or fewer than a quarter within one reach are, which is a scatter of light folds): skin baked where a garment should be, as a hidden flank filled from an arm.  Patterns (stripes, prints) show as patchiness, and
    ``outliers`` ranks them against other figures.
    """
    from scipy.spatial import cKDTree

    results = _Results()
    garment = np.isin(face_labels, GARMENT_FACES)
    skin = np.isin(face_labels, SKIN_FACES)
    if garment.sum() < 50 or skin.sum() < 20:
        return {'measures': {}, 'flags': []}
    size = atlas.shape[0]
    centre_uv = uv[triangles].mean(axis=1)
    pixel = (centre_uv * size).astype(int).clip(0, size - 1)
    colour = _lab(atlas[pixel[:, 1], pixel[:, 0]].astype(float))
    centres = positions[triangles].mean(axis=1)
    skin_colour = np.median(colour[skin], axis=0)
    rows = np.nonzero(garment)[0]
    tree = cKDTree(centres[rows])
    near = tree.query_ball_point(centres[rows], reach * height / 1.7)
    differ = np.zeros(len(rows))
    surrounding = np.zeros((len(rows), 3))
    for k, neighbours in enumerate(near):
        around = colour[rows[neighbours]]
        surrounding[k] = np.median(around, axis=0)
        differ[k] = np.linalg.norm(colour[rows[k]] - surrounding[k])
    patchy = float((differ > 30.0).mean())
    like_skin = np.linalg.norm(colour[rows] - skin_colour, axis=1) < 15.0
    typical = {
        label: np.median(colour[rows[face_labels[rows] == label]], axis=0)
        for label in np.unique(face_labels[rows])
    }
    away = np.array(
        [np.linalg.norm(typical[label] - skin_colour) > 25.0 for label in face_labels[rows]]
    )  # a garment that is itself skin-coloured is not judged
    _, welded = np.unique(np.round(positions, 6), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    beside_skin = np.isin(welded[triangles[rows]], np.unique(welded[triangles[skin]])).any(
        axis=1
    )  # a label boundary a face out is not skin baked on a garment
    wide = tree.query_ball_point(centres[rows], WIDE_REACH * reach * height / 1.7)
    share = np.array([like_skin[neighbours].mean() for neighbours in wide])
    local = np.array([like_skin[neighbours].mean() for neighbours in near])
    stray = (
        (share < WIDE_SHARE) & (local >= LOCAL_SHARE)
    )  # a skin-coloured apron is wide and a light fold of cloth is one face; a flank filled from an arm is a patch in a garment of another colour
    skinny = float((like_skin & away & ~beside_skin & stray).mean())
    results.judge(
        'patchiness', patchy, f'{patchy:.1%} of garment faces differ in colour from their neighbours'
    )
    results.judge(
        'skin_on_garment', skinny, f'{skinny:.1%} of garment faces are skin-coloured among faces that are not'
    )
    return {
        'measures': {k: round(v, 4) for k, v in results.measures.items()},
        'flags': [flag.as_dict() for flag in results.flags],
    }
