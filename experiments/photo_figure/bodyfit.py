"""A MakeHuman body fitted to the silhouettes of a person's photograph.

The body's weight, muscle, a few proportions and the pose of its arms and legs are searched for the overlap of its silhouette with the person's, in the
front view and in the back view where the sheet has one.  The person's clothes are in the silhouette, so the build the vision-language model reports
(``BUILDS``) limits how heavy and how muscular the search may go: a loose robe widens a silhouette without a wider body under it.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'clothes_reduce'))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'image_fit_scan'))

import silhouette  # noqa: E402
from lib import make, rotvec_quat  # noqa: E402

from openglcontext_people.bodyshape import Macros  # noqa: E402
from openglcontext_people.rigging import Pose  # noqa: E402

#: The weight and muscle sliders (0 to 1) a build allows.
BUILDS = {
    'slim': {'weight': (0.0, 0.5), 'muscle': (0.1, 0.6)},
    'average': {'weight': (0.2, 0.8), 'muscle': (0.2, 0.8)},
    'muscular': {'weight': (0.4, 0.9), 'muscle': (0.6, 1.0)},
    'heavy': {'weight': (0.6, 1.0), 'muscle': (0.1, 0.7)},
    'obese': {'weight': (0.8, 1.0), 'muscle': (0.0, 0.6)},
}
LIMBS = [
    'leftUpperArm',
    'rightUpperArm',
    'leftLowerArm',
    'rightLowerArm',
    'leftUpperLeg',
    'rightUpperLeg',
    'leftLowerLeg',
    'rightLowerLeg',
]
DETAILS = [
    'measure-shoulder-dist-decr-incr',
    'torso-scale-horiz-decr-incr',
    'hip-scale-horiz-decr-incr',
    'measure-upperarm-length-decr-incr',
    'measure-lowerarm-length-decr-incr',
    'measure-upperleg-height-decr-incr',
    'measure-lowerleg-height-decr-incr',
]


@dataclass
class Shape:
    """What the search varies: the sliders, the proportion details and a rotation vector for each limb bone."""

    gender: float = 0.5
    age: float = 0.5
    weight: float = 0.5
    muscle: float = 0.5
    height: float = 0.5
    details: dict[str, float] = field(default_factory=dict)
    limbs: dict[str, np.ndarray] = field(default_factory=dict)


class PhotoBody:
    """The body of a ``Shape``: ``posed(shape)`` gives its vertices, ``triangles`` its faces."""

    def __init__(self, gender: float, age: float) -> None:
        spec = {
            'gender': gender,
            'age': age,
            'weight': 0.5,
            'muscle': 0.5,
            'height': 0.5,
            'top': 'none',
            'bottom': 'none',
            'over': 'none',
            'shoes': 'none',
            'hair': 'none',
        }
        self.spec = spec
        self.figure = make(spec)
        self.gender, self.age = gender, age
        self.body = next(p for p in self.figure.parts if p.name == 'body')
        self.triangles = self.body.triangles
        self._key = None

    def reshape(self, shape: Shape) -> None:
        key = (
            round(shape.weight, 4),
            round(shape.muscle, 4),
            round(shape.height, 4),
            tuple(sorted((k, round(v, 4)) for k, v in shape.details.items())),
        )
        if key != self._key:
            self.figure.reshape(
                Macros(
                    gender=self.gender,
                    african=0.0,
                    asian=0.0,
                    caucasian=1.0,
                    age=self.age,
                    weight=shape.weight,
                    muscle=shape.muscle,
                    height=shape.height,
                    proportions=0.5,
                ),
                dict(shape.details),
            )
            self.body = next(p for p in self.figure.parts if p.name == 'body')
            self._key = key

    def dressed(self, shape: Shape, over: str):
        """A new figure of the same body and ``shape`` wearing the wardrobe recipe registered as ``over``."""
        figure = make(dict(self.spec, over=over))
        figure.reshape(
            Macros(
                gender=self.gender,
                african=0.0,
                asian=0.0,
                caucasian=1.0,
                age=self.age,
                weight=shape.weight,
                muscle=shape.muscle,
                height=shape.height,
                proportions=0.5,
            ),
            dict(shape.details),
        )
        return figure

    def posed(self, shape: Shape) -> np.ndarray:
        """The body's vertices with its sliders and limb rotations."""
        self.reshape(shape)
        rot = np.tile([0, 0, 0, 1.0], (len(self.figure.rig.names), 1))
        for bone, vector in shape.limbs.items():
            rot[self.figure.rig.names.index(bone)] = rotvec_quat(np.asarray(vector, float))
        pose = Pose(self.figure.rig, self.figure.heads, rot, self.figure.rest)
        return pose.skin(
            self.body.rest_positions, self.body.bones, self.body.weights, self.body.rest_normals
        )[0]


class Views:
    """The person's masks, in squares, and what scores a body against them."""

    def __init__(
        self, masks: dict[str, np.ndarray], size: int, ignore: tuple[int, int] | None = None
    ) -> None:
        from scipy import ndimage

        self.masks = {view: self.cleared(mask, ignore) for view, mask in masks.items()}
        masks = self.masks
        self.ignore = ignore
        self.size = size
        self.raster = silhouette.Rasteriser(size)
        self.outside = {
            view: ndimage.distance_transform_edt(~mask) for view, mask in masks.items()
        }  # pixels from the person

    @staticmethod
    def cleared(mask: np.ndarray, ignore: tuple[int, int] | None) -> np.ndarray:
        """``mask`` without the rows of ``ignore`` (first, last), where cloth hangs over the legs and the silhouette says nothing about them."""
        if ignore is None:
            return mask
        out = mask.copy()
        out[ignore[0] : ignore[1] + 1] = False
        return out

    def cameras(self, P: np.ndarray) -> dict[str, silhouette.Camera]:
        return {view: silhouette.Camera.fitted(view, mask, P) for view, mask in self.masks.items()}

    def score(self, P: np.ndarray, T: np.ndarray) -> float:
        """The mean overlap of the body's silhouettes with the person's, each in its own fitted camera."""
        values = []
        for view, camera in self.cameras(P).items():
            values.append(
                silhouette.iou(self.cleared(self.raster.mask(camera, P, T), self.ignore), self.masks[view])
            )
        return float(np.mean(values))

    def loss(self, P: np.ndarray, T: np.ndarray, reach: float = 6.0) -> float:
        """One minus the overlap, plus the mean distance in pixels (as a share of the view) between the two silhouettes' mismatched pixels and the other's edge.

        The overlap of a thin arm that misses the person's arm entirely is zero whichever way it moves; the distance says which way to go.
        """
        from scipy import ndimage

        total = 0.0
        for view, camera in self.cameras(P).items():
            mine, theirs = self.cleared(self.raster.mask(camera, P, T), self.ignore), self.masks[view]
            toward_body = ndimage.distance_transform_edt(~mine)
            far = (self.outside[view][mine & ~theirs].sum() + toward_body[theirs & ~mine].sum()) / max(
                (mine | theirs).sum(), 1
            )
            total += (1.0 - silhouette.iou(mine, theirs)) + reach * far / self.size
        return total / len(self.masks)


def coordinate_search(objective, x0, steps, bounds, rounds: int = 6):
    """The point near ``x0`` that lowers ``objective`` by moving one coordinate at a time, halving the steps each round; returns (x, value).

    ``steps`` and ``bounds`` (a (low, high) per coordinate) are lists as long as ``x0``.
    """
    x = np.asarray(x0, float).copy()
    best = objective(x)
    steps = np.asarray(steps, float).copy()
    for _ in range(rounds):
        moved = False
        for i in range(len(x)):
            for sign in (1.0, -1.0):
                trial = x.copy()
                trial[i] = np.clip(trial[i] + sign * steps[i], *bounds[i])
                if trial[i] == x[i]:
                    continue
                value = objective(trial)
                if value < best - 1e-9:
                    x, best, moved = trial, value, True
                    break
        if not moved:
            steps *= 0.5
    return x, best


#: A search vector holds a rotation vector for each of the eight limb bones, then weight, muscle and ``DETAILS``.
NLIMB = 3 * len(LIMBS)
#: How hard the sliders and details are pulled toward their middle, against the silhouette: loose clothes widen a silhouette without a wider body.
PRIOR = 0.08


def shape_of(x: np.ndarray, gender: float, age: float) -> Shape:
    """The ``Shape`` a search vector stands for."""
    limbs = {bone: np.asarray(x[3 * i : 3 * i + 3], float) for i, bone in enumerate(LIMBS)}
    return Shape(
        gender=gender,
        age=age,
        weight=float(x[NLIMB]),
        muscle=float(x[NLIMB + 1]),
        details={d: float(x[NLIMB + 2 + k]) for k, d in enumerate(DETAILS)},
        limbs=limbs,
    )


def starts(objective, x: np.ndarray) -> np.ndarray:
    """``x`` with each limb's rotation (about the front-to-back axis, the upper bone's then the lower's) set to the best of a grid of starting angles.

    A thin limb that misses the person's limb by more than its width overlaps nothing whichever way it moves, so each limb is tried at several
    angles before the search refines them.
    """
    x = x.copy()
    chains = [
        (LIMBS.index('leftUpperArm'), LIMBS.index('leftLowerArm')),
        (LIMBS.index('rightUpperArm'), LIMBS.index('rightLowerArm')),
        (LIMBS.index('leftUpperLeg'), LIMBS.index('leftLowerLeg')),
        (LIMBS.index('rightUpperLeg'), LIMBS.index('rightLowerLeg')),
    ]
    for k, (upper, lower) in enumerate(chains):
        angles = (-0.4, 0.0, 0.4, 0.8, 1.2) if k < 2 else (-0.3, 0.0, 0.3, 0.6)
        best, best_value = x.copy(), objective(x)
        for a in angles:
            for b in (-0.5, 0.0, 0.5) if k < 2 else (0.0,):
                trial = x.copy()
                trial[3 * upper + 2], trial[3 * lower + 2] = a, b
                value = objective(trial)
                if value < best_value:
                    best, best_value = trial, value
        x = best
    return x


def fit(
    views: Views, body: PhotoBody, build: str = 'average', log=print, upper: Views | None = None
) -> tuple[Shape, float]:
    """The shape whose silhouettes overlap the person's most: limbs first, then the sliders within ``build``, then the limbs and proportions again.

    The sliders are fitted against ``upper`` (the views with the rows below the hips left out) where it is given: loose trousers widen the legs of a
    silhouette without muscle under them, and the torso and arms say how heavy and how muscular the body is.
    """
    limits = BUILDS[build]
    lo = [-1.6, -0.8, -1.6] * len(LIMBS) + [limits['weight'][0], limits['muscle'][0]] + [-0.5] * len(DETAILS)
    hi = [1.6, 0.8, 1.6] * len(LIMBS) + [limits['weight'][1], limits['muscle'][1]] + [0.5] * len(DETAILS)
    bounds = list(zip(lo, hi))
    x = np.array(
        [0.0] * NLIMB + [0.5 * sum(limits['weight']), 0.5 * sum(limits['muscle'])] + [0.0] * len(DETAILS)
    )

    centre = np.array([0.5 * sum(limits['weight']), 0.5 * sum(limits['muscle'])])
    width = np.array(
        [
            max(limits['weight'][1] - limits['weight'][0], 1e-3),
            max(limits['muscle'][1] - limits['muscle'][0], 1e-3),
        ]
    )

    def objective_in(seen: Views):
        def objective(v: np.ndarray) -> float:
            """The silhouette loss plus a pull of the sliders toward the middle of the build's range and of the proportion details toward zero."""
            prior = PRIOR * float(
                (((v[NLIMB : NLIMB + 2] - centre) / width) ** 2).sum() + (v[NLIMB + 2 :] ** 2).sum()
            )
            return seen.loss(body.posed(shape_of(v, body.gender, body.age)), body.triangles) + prior

        return objective

    objective = objective_in(views)

    x = starts(objective, x)
    x, value = coordinate_search(objective, x, [0.3] * NLIMB + [0.0] * (2 + len(DETAILS)), bounds, rounds=6)
    log('limbs', round(value, 3))
    x, value = coordinate_search(
        objective_in(upper or views), x, [0.0] * NLIMB + [0.15, 0.15] + [0.0] * len(DETAILS), bounds, rounds=4
    )
    log('sliders', round(value, 3), x[NLIMB : NLIMB + 2].round(2))
    slider = 0.0 if upper else 0.08  # the sliders stay where the torso put them
    x, value = coordinate_search(
        objective, x, [0.15] * NLIMB + [slider, slider] + [0.25] * len(DETAILS), bounds, rounds=6
    )
    log('all', round(value, 3))
    P = body.posed(shape_of(x, body.gender, body.age))
    return shape_of(x, body.gender, body.age), views.score(P, body.triangles)
