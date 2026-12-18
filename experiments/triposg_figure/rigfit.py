"""A skeleton for a generated figure in its photographed pose, skin weights, and the figure unposed to the donor's A pose.

The figure stands as it was photographed.  MediaPipe's body landmarks on the front photograph, lifted onto the mesh through the front camera,
give the joints of the limbs; the trunk, neck, head and shoulders are placed from the donor skeleton's proportions.  The donor is the rig in
``openglcontext_people.rigging`` (VRM bone names, identity rest rotations), whose retargeted clips play on any skeleton with its bone directions.
The A-pose skeleton keeps the figure's bone lengths and takes the donor's directions, each vertex takes skin weights from its distance to the
bones, and the vertices are unposed by inverting the linear blend of the bone turns, so skinning the unposed mesh with the A-pose skeleton
gives the photographed figure back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    'PRIMARY',
    'Fitted',
    'a_pose_heads',
    'a_pose_tails',
    'bone_weights',
    'merge_bone',
    'rigid_above',
    'smooth_weights',
    'share_weights',
    'body_frame',
    'bone_radii',
    'chord_point',
    'fit_posed_heads',
    'lift_landmarks',
    'rotation_between',
    'rotation_level',
    'skin',
    'unpose',
    'z_hits',
]

# MediaPipe pose landmark numbers
LANDMARKS = {
    'nose': 0, 'left_ear': 7, 'right_ear': 8,
    'left_shoulder': 11, 'right_shoulder': 12, 'left_elbow': 13, 'right_elbow': 14, 'left_wrist': 15, 'right_wrist': 16,
    'left_pinky': 17, 'right_pinky': 18, 'left_index': 19, 'right_index': 20, 'left_thumb': 21, 'right_thumb': 22,
    'left_hip': 23, 'right_hip': 24, 'left_knee': 25, 'right_knee': 26, 'left_ankle': 27, 'right_ankle': 28,
    'left_heel': 29, 'right_heel': 30, 'left_foot_index': 31, 'right_foot_index': 32,
}  # fmt: skip
#: The bone whose head ends each body bone's segment.
PRIMARY = {
    'root': 'hips', 'hips': 'spine', 'spine': 'chest', 'chest': 'upperChest', 'upperChest': 'neck', 'neck': 'head',
    'leftShoulder': 'leftUpperArm', 'rightShoulder': 'rightUpperArm',
    'leftUpperArm': 'leftLowerArm', 'leftLowerArm': 'leftHand', 'rightUpperArm': 'rightLowerArm', 'rightLowerArm': 'rightHand',
    'leftUpperLeg': 'leftLowerLeg', 'leftLowerLeg': 'leftFoot', 'leftFoot': 'leftToes',
    'rightUpperLeg': 'rightLowerLeg', 'rightLowerLeg': 'rightFoot', 'rightFoot': 'rightToes',
}  # fmt: skip
#: The trunk, neck, head and clavicle bones placed from the donor's proportions in the body frame.
FRAME_BONES = ('hips', 'spine', 'chest', 'upperChest', 'leftShoulder', 'rightShoulder', 'neck', 'head')


def z_hits(positions: np.ndarray, faces: np.ndarray, x: float, y: float) -> np.ndarray:
    """The depths, front first, at which the line through (x, y) along z crosses the triangles of the mesh."""
    triangle = positions[faces]
    a, b, c = triangle[:, 0, :2], triangle[:, 1, :2], triangle[:, 2, :2]
    first, second, point = b - a, c - a, np.array([x, y]) - a
    d00, d01, d11 = (first * first).sum(1), (first * second).sum(1), (second * second).sum(1)
    d20, d21 = (point * first).sum(1), (point * second).sum(1)
    denominator = d00 * d11 - d01 * d01
    safe = np.abs(denominator) > 1e-14
    v = np.where(safe, (d11 * d20 - d01 * d21) / np.where(safe, denominator, 1.0), -1.0)
    w = np.where(safe, (d00 * d21 - d01 * d20) / np.where(safe, denominator, 1.0), -1.0)
    inside = safe & (v >= 0) & (w >= 0) & (v + w <= 1)
    u = 1.0 - v - w
    depth = u * triangle[:, 0, 2] + v * triangle[:, 1, 2] + w * triangle[:, 2, 2]
    hits = np.sort(depth[inside])[::-1]
    return (
        hits[np.concatenate([[True], np.diff(hits) < -1e-6])] if len(hits) else hits
    )  # a line through an edge or a vertex crosses every triangle there: one crossing


def chord_point(
    positions: np.ndarray, faces: np.ndarray, x: float, y: float, reach: float = 0.0, steps: int = 6
) -> np.ndarray | None:
    """The point midway along the first chord of the mesh through the line (x, y), or None.

    A joint of a limb is on its axis, which is halfway through the limb along the view.  Where the line misses the mesh, lines at up to ``reach`` round
    it (in ``steps`` rings) are tried and the nearest that hits is used with its own x and y.
    """
    candidates = [(0.0, 0.0)]
    for ring in range(1, steps + 1):
        radius = reach * ring / steps
        candidates += [
            (radius * np.cos(t), radius * np.sin(t))
            for t in np.linspace(0, 2 * np.pi, 8 * ring, endpoint=False)
        ]
    for dx, dy in candidates:
        hits = z_hits(positions, faces, x + dx, y + dy)
        if len(hits) >= 2:
            return np.array([x + dx, y + dy, 0.5 * (hits[0] + hits[1])])
    return None


def lift_landmarks(
    pixels: np.ndarray, camera, positions: np.ndarray, faces: np.ndarray, reach_px: float = 12.0
) -> np.ndarray:
    """(N, 3) points on the mesh for (column, row) ``pixels`` seen through the front ``camera`` (``labels.FrontCamera``); NaN where nothing is found."""
    out = np.full((len(pixels), 3), np.nan)
    for k, (column, row) in enumerate(pixels):
        x = camera.cx + (column - camera.size / 2.0) / camera.scale
        y = camera.cy - (row - camera.size / 2.0) / camera.scale
        found = chord_point(positions, faces, x, y, reach_px / camera.scale)
        if found is not None:
            out[k] = found
    return out


def rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The 3x3 rotation of least turn taking the direction ``source`` onto ``target``."""
    a = source / np.linalg.norm(source)
    b = target / np.linalg.norm(target)
    axis = np.cross(a, b)
    sine, cosine = float(np.linalg.norm(axis)), float(a @ b)
    if sine < 1e-9:
        if cosine > 0:
            return np.eye(3)
        helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, helper)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    axis /= sine
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + sine * skew + (1.0 - cosine) * (skew @ skew)


def rotation_level(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """The 3x3 rotation taking the direction ``source`` onto ``target`` by a turn about the vertical (the heading) and then one about the horizontal across it, with no roll.

    A foot is turned to point where the donor's points; the rotation of least turn between the two directions rolls it as well, and a sole that is rolled is tilted off the floor.
    """
    a = source / np.linalg.norm(source)
    b = target / np.linalg.norm(target)
    turn = np.arctan2(b[0], b[2]) - np.arctan2(a[0], a[2])
    c, s = np.cos(turn), np.sin(turn)
    heading = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return rotation_between(heading @ a, b) @ heading


def body_frame(
    hips_middle: np.ndarray, shoulders_middle: np.ndarray, left: np.ndarray, right: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(origin, 3x3 matrix with columns up, right, forward) of a body from its hips, shoulders and the joints of its left and right shoulders.

    Up is the vector from the hips to the shoulders, right the vector from the right shoulder to the left (the character's left is +x), and
    forward the cross of the two scaled to the length of up: a coordinate in this frame carries over from one body to another of other proportions.
    """
    up = shoulders_middle - hips_middle
    across = left - right
    forward = np.cross(across, up)
    forward = forward / max(np.linalg.norm(forward), 1e-12) * np.linalg.norm(up)
    return hips_middle, np.stack([up, across, forward], axis=1)


@dataclass
class Fitted:
    """The joints of a figure: ``posed`` where the photograph has them, ``rest`` in the A pose, and the bones that carry skin (``body``)."""

    names: list[str]
    parent: np.ndarray
    posed: np.ndarray
    rest: np.ndarray
    body: list[int]
    tails: np.ndarray  # (bones, 3) the posed end of each body bone: the segment skin weights measure to


def _legs_under_the_hips(
    names: list[str], donor: np.ndarray, joints: dict[str, np.ndarray], depth: float | None = None
) -> dict[str, np.ndarray]:
    """``joints`` with the depth of the knees, ankles and toes set to the hips' depth plus the donor's forward offsets, scaled by the body's size.

    A line through a skirt or a coat meets the legs it hides at the middle of the cloth's depth, which is not where the leg is, and a leg's sideways
    and vertical places are seen at the silhouette.  The donor's knee, ankle and toe sit 3, 2 and 13 cm in front of its hips; a body whose trunk
    is longer or shorter than the donor's has them scaled by the ratio.  The hips are the ``depth`` given (the middle of the soles' depth, from the mesh: a line through the
    pelvis meets a belly or a skirt's front and back, not the hip joint), and both hip joints take it.
    """
    index = {name: i for i, name in enumerate(names)}
    donor_hips = 0.5 * (donor[index['leftUpperLeg']] + donor[index['rightUpperLeg']])
    donor_trunk = np.linalg.norm(
        0.5 * (donor[index['leftUpperArm']] + donor[index['rightUpperArm']]) - donor_hips
    )
    hips = 0.5 * (joints['left_hip'] + joints['right_hip'])
    out = dict(joints)
    if depth is not None:
        hips = hips.copy()
        hips[2] = depth
        for side in ('left', 'right'):
            out[f'{side}_hip'] = np.array([joints[f'{side}_hip'][0], joints[f'{side}_hip'][1], depth])
    trunk = np.linalg.norm(0.5 * (joints['left_shoulder'] + joints['right_shoulder']) - hips)
    for side in ('left', 'right'):
        for landmark, bone in (('knee', 'LowerLeg'), ('ankle', 'Foot'), ('foot_index', 'Toes')):
            point = joints[f'{side}_{landmark}'].copy()
            point[2] = hips[2] + (donor[index[side + bone]][2] - donor_hips[2]) * trunk / donor_trunk
            out[f'{side}_{landmark}'] = point
    return out


def fit_posed_heads(
    names: list[str],
    donor: np.ndarray,
    joints: dict[str, np.ndarray],
    floor: float,
    depth: float | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """(heads (bones, 3), tails (bones, 3), body bones) of the donor's skeleton fitted to ``joints`` in the photographed pose.

    ``joints`` has MediaPipe's names (``LANDMARKS``) lifted onto the mesh; ``donor`` is the (bones, 3) heads of the donor rig in its A pose, ``floor``
    the height of the soles and ``depth`` the soles' depth, if known (``_legs_under_the_hips``).  The limbs take the joints; the bones in ``FRAME_BONES`` take the donor's coordinates in the body frame; the root sits on the
    floor under the hips.  Bones of the hands' fingers get no place: they come from the donor hand after the unposing.
    """
    index = {name: i for i, name in enumerate(names)}
    joints = _legs_under_the_hips(names, donor, joints, depth)
    heads = np.full((len(names), 3), np.nan)
    tails = np.full((len(names), 3), np.nan)
    for side, mp_side in (('left', 'left'), ('right', 'right')):
        for bone, joint in (
            ('UpperLeg', 'hip'),
            ('LowerLeg', 'knee'),
            ('Foot', 'ankle'),
            ('UpperArm', 'shoulder'),
            ('LowerArm', 'elbow'),
            ('Hand', 'wrist'),
        ):
            heads[index[side + bone]] = joints[f'{mp_side}_{joint}']
        heads[index[side + 'Toes']] = joints[f'{mp_side}_ankle'] + 0.75 * (
            joints[f'{mp_side}_foot_index'] - joints[f'{mp_side}_ankle']
        )
        tails[index[side + 'Toes']] = joints[f'{mp_side}_foot_index']
        centre = np.mean([joints[f'{mp_side}_{finger}'] for finger in ('pinky', 'index', 'thumb')], axis=0)
        tails[index[side + 'Hand']] = centre
    hips_middle = 0.5 * (joints['left_hip'] + joints['right_hip'])
    shoulders_middle = 0.5 * (joints['left_shoulder'] + joints['right_shoulder'])
    donor_origin, donor_axes = body_frame(
        0.5 * (donor[index['leftUpperLeg']] + donor[index['rightUpperLeg']]),
        0.5 * (donor[index['leftUpperArm']] + donor[index['rightUpperArm']]),
        donor[index['leftUpperArm']],
        donor[index['rightUpperArm']],
    )
    origin, axes = body_frame(
        hips_middle, shoulders_middle, joints['left_shoulder'], joints['right_shoulder']
    )
    for bone in FRAME_BONES:
        coordinates = np.linalg.solve(donor_axes, donor[index[bone]] - donor_origin)
        heads[index[bone]] = origin + axes @ coordinates
    head_top = heads[index['head']] + (heads[index['head']] - heads[index['neck']])
    ears = 0.5 * (joints['left_ear'] + joints['right_ear'])
    heads[index['head']] = (
        0.5 * (heads[index['head']] + ears) if np.isfinite(ears).all() else heads[index['head']]
    )
    tails[index['head']] = head_top
    heads[index['root']] = np.array([hips_middle[0], floor, hips_middle[2]])
    # the primary child of each bone supplies the end of its segment
    for bone, child in PRIMARY.items():
        tails[index[bone]] = heads[index[child]]
    body = [i for i in range(len(names)) if np.isfinite(heads[i]).all()]
    return heads, tails, body


def a_pose_heads(
    names: list[str], parent: np.ndarray, donor: np.ndarray, posed: np.ndarray, body: list[int]
) -> np.ndarray:
    """(bones, 3) heads of the A-pose skeleton: the figure's bone lengths along the donor's bone directions, parents first.

    Bones outside ``body`` (the fingers) are placed by the donor hand's offset from its wrist scaled by the ratio of the figure's forearm to the donor's.
    The root and hips keep their photographed places.
    """
    rest = np.full((len(names), 3), np.nan)
    inside = set(body)
    for bone in range(len(names)):
        up = int(parent[bone])
        if bone in inside and up < 0:
            rest[bone] = posed[bone]
        elif bone in inside and up in inside:
            if names[bone] == 'hips':
                rest[bone] = posed[bone]
                continue
            offset = donor[bone] - donor[up]
            length = float(np.linalg.norm(posed[bone] - posed[up]))
            rest[bone] = rest[up] + offset / max(np.linalg.norm(offset), 1e-12) * length
    index = {name: i for i, name in enumerate(names)}
    for side in ('left', 'right'):
        wrist, elbow = index[side + 'Hand'], index[side + 'LowerArm']
        factor = np.linalg.norm(posed[wrist] - posed[elbow]) / max(
            np.linalg.norm(donor[wrist] - donor[elbow]), 1e-12
        )
        for bone in range(len(names)):
            if bone not in inside:
                chain = bone
                while chain >= 0 and chain != wrist:
                    chain = int(parent[chain])
                if chain == wrist:
                    rest[bone] = rest[wrist] + (donor[bone] - donor[wrist]) * factor
    return rest


def a_pose_tails(
    names: list[str],
    rest: np.ndarray,
    donor: np.ndarray,
    posed: np.ndarray,
    tails: np.ndarray,
    body: list[int],
) -> np.ndarray:
    """(bones, 3) ends of the body bones' segments in the A pose: the next bone's head, the hand's reach along the donor's middle finger, the toes' ball-to-tip, the head's rise."""
    index = {name: i for i, name in enumerate(names)}
    out = np.full_like(rest, np.nan)
    for bone, child in PRIMARY.items():
        out[index[bone]] = rest[index[child]]
    for side in ('left', 'right'):
        wrist = index[side + 'Hand']
        reach = float(np.linalg.norm(tails[wrist] - posed[wrist]))
        along = donor[index[side + 'MiddleProximal']] - donor[wrist]
        out[wrist] = rest[wrist] + along / max(np.linalg.norm(along), 1e-9) * reach
        toes = index[side + 'Toes']
        out[toes] = rest[toes] + (donor[toes] - donor[index[side + 'Foot']]) * 0.5
    out[index['head']] = rest[index['head']] + (rest[index['head']] - rest[index['neck']])
    for bone in range(len(names)):
        if bone not in body:
            out[bone] = np.nan
    return out


def _segments(
    heads: np.ndarray, tails: np.ndarray, body: list[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bones = np.array([b for b in body if np.isfinite(tails[b]).all()])
    return bones, heads[bones], tails[bones]


def bone_weights(
    positions: np.ndarray,
    heads: np.ndarray,
    tails: np.ndarray,
    body: list[int],
    influences: int = 4,
    falloff: float = 0.04,
    exclude: tuple[int, ...] = (),
    restrictions: tuple[tuple[np.ndarray, tuple[int, ...]], ...] = (),
    radii: np.ndarray | None = None,
    reference: float = 0.08,
    exponent: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """((V, influences) bone numbers, (V, influences) weights): each vertex takes the nearest few bone segments, sharing by how much farther each is.

    The distance is to the segment from a bone's head to its tail.  A bone ``falloff`` farther than the nearest weighs a third of it.  ``exclude`` bones carry no skin
    (the root, which never moves).  Each of ``restrictions`` is a boolean row mask and the bones those rows may use: a pouch on a belt leans on the trunk and thighs
    even when the arm hangs beside it.  ``radii`` (per bone) are how thick each bone's body is: a distance is scaled by ``reference`` over the bone's radius to the power ``exponent`` (a half: a muscular arm is thicker than the donor's, and a full ratio gives it to the trunk), so a flank
    of a wide trunk, nearer an arm hanging at its side than the spine, still leans on the trunk.
    """
    usable = [b for b in body if b not in exclude]
    bones, starts, ends = _segments(heads, tails, usable)
    along = ends - starts
    length_squared = np.maximum((along * along).sum(1), 1e-12)
    distance = np.empty((len(positions), len(bones)))
    for k in range(len(bones)):
        t = np.clip(((positions - starts[k]) @ along[k]) / length_squared[k], 0.0, 1.0)
        distance[:, k] = np.linalg.norm(positions - (starts[k] + t[:, None] * along[k]), axis=1)
    if radii is not None:
        distance *= (reference / np.maximum(radii[bones], 1e-6))[None, :] ** exponent
    for rows, allowed in restrictions:
        distance[np.ix_(rows, ~np.isin(bones, allowed))] = np.inf
    pick = np.argsort(distance, axis=1)[:, :influences]
    nearest = np.take_along_axis(distance, pick, axis=1)
    weight = np.exp(-((nearest - nearest[:, :1]) / falloff))
    weight[~np.isfinite(nearest)] = 0.0
    weight /= weight.sum(axis=1, keepdims=True)
    return bones[pick], weight


def bone_radii(
    positions: np.ndarray,
    heads: np.ndarray,
    tails: np.ndarray,
    skin_bones: np.ndarray,
    skin_weights: np.ndarray,
    count: int,
    default: float = 0.08,
) -> np.ndarray:
    """(count,) how thick the body is round each bone: the median distance of the vertices that lean most on it to its segment from ``heads`` to ``tails``.

    ``positions`` are the vertices of a body in the pose ``heads`` and ``tails`` are in, with (V, k) ``skin_bones`` and ``skin_weights``.  A bone no vertex leans on, or with no tail, gets ``default``.
    """
    radii = np.full(count, default)
    dominant = skin_bones[np.arange(len(skin_bones)), np.argmax(skin_weights, axis=1)]
    for bone in range(count):
        rows = dominant == bone
        if rows.sum() < 8 or not np.isfinite(tails[bone]).all():
            continue
        along = tails[bone] - heads[bone]
        t = np.clip(((positions[rows] - heads[bone]) @ along) / max(float(along @ along), 1e-12), 0.0, 1.0)
        radii[bone] = float(
            np.median(np.linalg.norm(positions[rows] - (heads[bone] + t[:, None] * along), axis=1))
        )
    return radii


def merge_bone(
    bones: np.ndarray,
    weights: np.ndarray,
    rows: np.ndarray,
    source: int,
    target: int,
    count: int,
    influences: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """(bones, weights) with the weight of ``source`` given to ``target`` on the vertices in the boolean ``rows``.

    A shoe does not bend at the toes: the vertices of a shoe move with the foot.
    """
    dense = np.zeros((len(bones), count))
    np.put_along_axis(dense, bones, weights, axis=1)
    dense[rows, target] += dense[rows, source]
    dense[rows, source] = 0.0
    pick = np.argsort(-dense, axis=1)[:, :influences]
    kept = np.take_along_axis(dense, pick, axis=1)
    return pick, kept / np.maximum(kept.sum(axis=1, keepdims=True), 1e-12)


def smooth_weights(
    positions: np.ndarray,
    triangles: np.ndarray,
    bones: np.ndarray,
    weights: np.ndarray,
    count: int,
    iterations: int = 6,
    rate: float = 0.5,
    influences: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """(bones, weights) after the weights are diffused over the surface: each vertex moves ``rate`` of the way to the mean of its neighbours', ``iterations`` times.

    Neighbours are found on the mesh welded by position, so the two sides of a texture seam agree.  Diffusion rounds off the abrupt change
    of weights where two bones meet at a joint, which is what makes a bent limb crease; the vertices keep the strongest ``influences`` bones.
    """
    from scipy.sparse import coo_matrix

    _, welded = np.unique(np.round(positions, 6), axis=0, return_inverse=True)
    welded = welded.reshape(-1)
    pairs = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    a, b = welded[pairs[:, 0]], welded[pairs[:, 1]]
    size = welded.max() + 1
    adjacency = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(size, size)).tocsr()
    adjacency.data[:] = 1.0
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    dense = np.zeros((len(positions), count))
    np.put_along_axis(dense, bones, weights, axis=1)
    on_welded = np.zeros((size, count))
    np.add.at(on_welded, welded, dense)
    on_welded /= np.bincount(welded, minlength=size)[:, None]
    for _ in range(iterations):
        mean = (adjacency @ on_welded) / np.maximum(degree, 1.0)[:, None]
        on_welded = np.where((degree > 0)[:, None], (1.0 - rate) * on_welded + rate * mean, on_welded)
    dense = on_welded[welded]
    pick = np.argsort(-dense, axis=1)[:, :influences]
    kept = np.take_along_axis(dense, pick, axis=1)
    return pick, kept / np.maximum(kept.sum(axis=1, keepdims=True), 1e-12)


def share_weights(
    positions: np.ndarray,
    bones: np.ndarray,
    weights: np.ndarray,
    count: int,
    radius: float,
    iterations: int = 2,
    neighbours: int = 24,
    influences: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """(bones, weights) with each vertex's weights averaged with those of the vertices within ``radius``, whether or not the surface joins them.

    Clothes lie a few centimetres over the skin they cover, and each layer takes its weights from the bones nearest it; when an arm is raised the layers would part and
    the skin show through the sleeve.  Averaging over a ball of vertices gives a shirt and the arm under it the same weights.  At most ``neighbours`` vertices are used
    and the vertex itself counts; the strongest ``influences`` bones are kept.
    """
    from scipy.spatial import cKDTree

    dense = np.zeros((len(positions), count))
    np.put_along_axis(dense, bones, weights, axis=1)
    tree = cKDTree(positions)
    distance, near = tree.query(positions, k=min(neighbours, len(positions)), distance_upper_bound=radius)
    inside = np.isfinite(distance)
    near = np.where(
        inside, near, np.arange(len(positions))[:, None]
    )  # a missing neighbour is the vertex itself
    share = inside.astype(float)
    share[:, 0] = 1.0
    share = share / share.sum(axis=1, keepdims=True)
    for _ in range(iterations):
        dense = (dense[near] * share[:, :, None]).sum(axis=1)
    pick = np.argsort(-dense, axis=1)[:, :influences]
    kept = np.take_along_axis(dense, pick, axis=1)
    return pick, kept / np.maximum(kept.sum(axis=1, keepdims=True), 1e-12)


def rigid_above(
    positions: np.ndarray,
    bones: np.ndarray,
    weights: np.ndarray,
    bone: int,
    height: float,
    fade: float,
    count: int,
    influences: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """(bones, weights) with every vertex above ``height`` moved wholly to ``bone`` and those within ``fade`` below it part of the way.

    A head is one rigid piece; the neck joint carries the skin under the chin.  ``count`` is the number of bones in the rig.
    """
    dense = np.zeros((len(positions), count))
    np.put_along_axis(dense, bones, weights, axis=1)
    share = np.clip((positions[:, 1] - (height - fade)) / fade, 0.0, 1.0)[:, None]
    dense *= 1.0 - share
    dense[:, bone] += share[:, 0]
    pick = np.argsort(-dense, axis=1)[:, :influences]
    kept = np.take_along_axis(dense, pick, axis=1)
    return pick, kept / np.maximum(kept.sum(axis=1, keepdims=True), 1e-12)


def bone_turns(
    names: list[str],
    posed: np.ndarray,
    tails: np.ndarray,
    rest: np.ndarray,
    rest_tails: np.ndarray,
    body: list[int],
    parent: np.ndarray,
    level: tuple[int, ...] = (),
) -> dict[int, np.ndarray]:
    """For each body bone, the rotation taking its photographed direction to its A-pose direction; a bone with no tail takes its parent's turn.

    The ``level`` bones (the feet) are turned without roll, so a sole stays flat.
    """
    turns: dict[int, np.ndarray] = {}
    for bone in body:
        if np.isfinite(tails[bone]).all() and np.isfinite(rest_tails[bone]).all():
            before, after = tails[bone] - posed[bone], rest_tails[bone] - rest[bone]
            if np.linalg.norm(before) > 1e-9 and np.linalg.norm(after) > 1e-9:
                turns[bone] = (
                    rotation_level(before, after) if bone in level else rotation_between(before, after)
                )
            else:
                turns[bone] = np.eye(3)
        elif int(parent[bone]) in turns:
            turns[bone] = turns[int(parent[bone])]
        else:
            turns[bone] = np.eye(3)
    return turns


def skin(
    rest_positions: np.ndarray,
    bones: np.ndarray,
    weights: np.ndarray,
    turns: dict[int, np.ndarray],
    posed: np.ndarray,
    rest: np.ndarray,
) -> np.ndarray:
    """The photographed positions of A-pose ``rest_positions`` skinned to the bones: the sum of the weighted bone transforms ``R^T (p - rest) + posed``."""
    out = np.zeros_like(rest_positions)
    for k in range(bones.shape[1]):
        for bone in np.unique(bones[:, k]):
            rows = bones[:, k] == bone
            matrix = turns[int(bone)]
            out[rows] += weights[rows, k : k + 1] * (
                (rest_positions[rows] - rest[bone]) @ matrix + posed[bone]
            )
    return out


def unpose(
    positions: np.ndarray,
    normals: np.ndarray,
    bones: np.ndarray,
    weights: np.ndarray,
    turns: dict[int, np.ndarray],
    posed: np.ndarray,
    rest: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """(A-pose positions, normals) of the photographed ``positions``: the inverse of ``skin``.

    Skinning is ``p_posed = L p_rest + t`` per vertex, ``L`` the weighted sum of the bone turns' transposes and ``t`` the weighted sum of the bone offsets,
    so each vertex solves it; its normal turns by the transpose of ``L``.
    """
    matrix = np.zeros((len(positions), 3, 3))
    offset = np.zeros_like(positions)
    for k in range(bones.shape[1]):
        for bone in np.unique(bones[:, k]):
            rows = bones[:, k] == bone
            turn = turns[int(bone)]
            matrix[rows] += weights[rows, k][:, None, None] * turn.T
            offset[rows] += weights[rows, k : k + 1] * (posed[bone] - rest[bone] @ turn)
    unposed = np.linalg.solve(matrix, (positions - offset)[:, :, None])[:, :, 0]
    flat = np.einsum('vji,vj->vi', matrix, normals)
    return unposed, flat / np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
