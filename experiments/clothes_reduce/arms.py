"""Where each arm of a person's photograph is covered.

    python arms.py NAME [NAME ...]        writes corpus/NAME/work/worn.json

The fitted body's arm is laid over the front view of the person's photograph.  The colour of the hand, which is bare in every sheet, is the skin
colour; an arm is covered from the shoulder out to the first tenth of its length where most of the pixels are within ``SKIN`` of that colour.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'image_fit_scan'))

SKIN = 14.0  # distance from the hand's colour within which a pixel is skin; lightness counts for a third, because a palm is paler than the arm
LIGHT = 0.35
FOREGROUND = 0.4  # least share of the arm's vertices that must land on the person for the reading to count
HUE = (15.0, 75.0)  # degrees of Lab hue of a skin colour
BINS = 10
TURN = 0.004  # score lost per degree an arm is turned
ANGLES = np.radians(np.arange(-110, 111, 2.0))  # turns tried when laying an arm onto the photograph
ARM_BONES = ('UpperArm', 'LowerArm', 'Hand')


def to_lab(rgb) -> np.ndarray:
    """CIE L*a*b* (D65) of sRGB values in 0..255, shape (..., 3)."""
    c = np.asarray(rgb, float) / 255.0
    linear = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = (
        linear
        @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
        / np.array([0.95047, 1.0, 1.08883])
    )
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def arm_vertices(figure) -> dict[int, np.ndarray]:
    """{1: left, -1: right} indices of the body vertices bound mostly to that side's arm bones."""
    body = next(p for p in figure.parts if p.name == 'body')
    names = list(figure.rig.names)
    out = {}
    for side, sign in (('left', 1), ('right', -1)):
        bones = [i for i, n in enumerate(names) if n.startswith(side) and any(k in n for k in ARM_BONES)]
        share = np.zeros(len(body.rest_positions))
        for k in range(body.bones.shape[1]):
            share += body.weights[:, k] * np.isin(body.bones[:, k], bones)
        out[sign] = np.nonzero(share > 0.5)[0]
    return out


class Unreadable(Exception):
    """An arm that the photograph cannot be read along; the message says why."""


def aligned(
    xy, shoulder, mask, centre, angles=ANGLES, scales=(0.85, 1.0, 1.15)
) -> np.ndarray:
    """The arm's pixel positions ``xy`` turned and scaled about ``shoulder`` to lie best on the person outside the torso column.

    The torso column is the pixels between the figure's centre line at column ``centre`` and as far on the other side as ``shoulder`` is: a pixel of
    ``mask`` inside it may be torso, so only points outside it count.  The fit hangs an arm by the cloth it was fitted to, and the person in the
    photograph may hold theirs differently; an arm that already lies on the person is left alone.
    """
    half = abs(shoulder[0] - centre)
    height, width = mask.shape

    def hit(points) -> float:
        ix = np.rint(points[:, 0]).astype(int)
        iy = np.rint(points[:, 1]).astype(int)
        inside = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        on = np.zeros(len(points), bool)
        on[inside] = mask[iy[inside], ix[inside]] & (np.abs(points[inside, 0] - centre) > 0.9 * half)
        return float(on.mean())

    best, best_score = xy, hit(xy)                                         # the fit's own arm, which a turn must beat after its penalty
    for angle in angles:
        c, s = np.cos(angle), np.sin(angle)
        for scale in scales:
            moved = shoulder + scale * (xy - shoulder) @ np.array([[c, s], [-s, c]])
            score = hit(moved) - TURN * abs(np.degrees(angle)) - 0.2 * abs(scale - 1.0)
            if score > best_score + 1e-6:
                best, best_score = moved, score
    return best


def covered(body_P, indices, view, pix, skin=SKIN, mask=None, centre=None) -> dict:
    """Raises ``Unreadable`` where the reading is not to be trusted: fewer than ``FOREGROUND`` of the arm's vertices land on the person (``mask``, where given; only those are read), or the hand's colour is not a skin colour.  Otherwise {'skin': per-tenth share of skin-coloured pixels shoulder to wrist, 'length': fraction of the arm covered, 'arm': shoulder to wrist in metres, 'worn': metres covered, 'hand': the hand's colour} for one arm."""
    P = body_P[indices]
    shoulder = P[np.argmin(np.abs(P[:, 0]))]
    wrist = P[np.argmax(np.linalg.norm(P - shoulder, axis=1))]
    axis = (wrist - shoulder) / np.linalg.norm(wrist - shoulder)
    along = (P - shoulder) @ axis / np.linalg.norm(wrist - shoulder)
    xy = view.project(P)
    if mask is not None and centre is not None:
        xy = aligned(xy, view.project(shoulder[None])[0], mask, centre)
    xy = np.rint(xy).astype(int)
    H, W = pix.shape[:2]
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < W) & (xy[:, 1] >= 0) & (xy[:, 1] < H)
    if mask is not None:
        inside[inside] = mask[xy[inside, 1], xy[inside, 0]]
        if inside.mean() < FOREGROUND:
            raise Unreadable('%.0f%% of the arm lands on the person' % (100 * inside.mean()))
    lab = np.full((len(P), 3), np.nan)
    lab[inside] = to_lab(pix[xy[inside, 1], xy[inside, 0]])
    hand = (along > 0.88) & inside
    if not hand.any():
        raise Unreadable('no hand pixel lands on the person')
    reference = np.nanmedian(lab[hand], axis=0)
    hue = np.degrees(np.arctan2(reference[2], reference[1]))
    if not HUE[0] <= hue <= HUE[1]:
        raise Unreadable('the hand is not a skin colour (hue %.0f degrees)' % hue)
    near = np.linalg.norm((lab - reference) * [LIGHT, 1.0, 1.0], axis=1) < skin
    shares = []
    for b in range(BINS):
        here = (along >= b / BINS) & (along < (b + 1) / BINS) & inside
        shares.append(float(near[here].mean()) if here.any() else 1.0)
    bare = [s >= 0.5 for s in shares] + [True]
    first = next(
        (b for b in range(BINS) if bare[b] and bare[b + 1]), BINS
    )  # two tenths in a row: a patch of skin colour does not end a sleeve
    arm = float(np.linalg.norm(wrist - shoulder))
    return {
        'skin': [round(s, 2) for s in shares],
        'length': first / BINS,
        'arm': round(arm, 3),
        'worn': round(first / BINS * arm, 3),
        'hand': reference.round(1).tolist(),
    }


def neutral_arms() -> dict[int, np.ndarray]:
    """``arm_vertices`` of the body at neutral settings; the body's vertices and bone weights are the same at any setting."""
    from lib import make

    spec = {
        'gender': 0.5,
        'age': 0.5,
        'weight': 0.5,
        'muscle': 0.5,
        'height': 0.5,
        'top': 'none',
        'bottom': 'none',
        'over': 'none',
        'shoes': 'none',
        'hair': 'none',
    }
    return arm_vertices(make(spec))


def of_character(name: str, arms: dict, root: str | None = None) -> dict:
    """{side: ``covered`` result, or the reason it could not be read} for corpus character ``name``, from its fitted body and its person photograph."""
    import evaluate

    root = root or os.path.join(HERE, 'corpus', name)
    state = np.load(os.path.join(root, 'work', 'fit', 'fit_state.npz'))
    view, pix = evaluate.fitted_front(
        state['body_P'],
        state['body_T'],
        state['scanned_P'],
        state['scanned_T'],
        os.path.join(root, 'person.png'),
    )
    mask = view.mask()
    centre = float(view.project(np.array([[state['body_P'][:, 0].mean(), 0.0, 0.0]]))[0][0])
    out = {}
    for side in (1, -1):
        try:
            out[str(side)] = covered(state['body_P'], arms[side], view, pix, mask=mask, centre=centre)
        except Unreadable as why:
            out[str(side)] = str(why)
    return out


if __name__ == '__main__':
    import json

    arms = neutral_arms()
    for name in sys.argv[1:]:
        read = of_character(name, arms)
        found = {
            side: arm for side, arm in read.items() if isinstance(arm, dict)
        }  # a side not read keeps the scan's sleeve
        for side, why in read.items():
            if side not in found:
                print('%-10s %2s not read: %s' % (name, side, why), flush=True)
        path = os.path.join(HERE, 'corpus', name, 'work', 'worn.json')
        with open(path + '.new', 'w') as out:
            json.dump(found, out, indent=1)
        os.replace(path + '.new', path)
        for side, arm in found.items():
            print(
                '%-10s %2s length %.1f (%.2f m)  skin %s'
                % (name, side, arm['length'], arm['worn'], arm['skin']),
                flush=True,
            )
