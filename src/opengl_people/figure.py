"""One figure: a shaped body, its garments and a pose, with no GL.

``Figure`` owns the arrays the window copies into meshes. ``reshape`` recomputes
the body, the joints and every garment for new slider values; ``dress`` swaps
garments and, given a level of detail, brings the whole figure down to that
level's triangle budget; ``posed`` skins every part for a clip at a time. Parts are the body,
the eyes and each garment: each has rest positions and normals, skin
influences, and the triangles to draw. The body and the eyes are garments bound to
themselves (``Garment.skin``), so every part is fitted, reduced and skinned the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .bodyshape import GroupMesh, Macros, Shaper, normals_of
from .clips import Clips
from .clothing import SLOTS, AssetPack, Garment
from .layering import covered_skin, trimmed_under
from .lod import LEVELS, Focus, allocate, reduce_garment, scalp_under, surface_area
from .materials import mean_colour
from .rigging import Pose, Rig
from .wardrobe import RECIPES, neutral_body

__all__ = ['Figure', 'Part']

#: The fewest triangles a reduction leaves a part, by kind: a figure's own body, an eye, anything worn.
FLOORS = {'body': 100, 'eye': 24, 'garment': 30}
#: Which garments are worn over which: a garment hides what it covers of those in a lower layer.
LAYERS = {'top': 0, 'bottom': 0, 'outfit': 0, 'hair': 0, 'over': 1, 'shoes': 1, 'hat': 1}
#: The deviation, in metres, hair is reduced to at most at each level.
HAIR_ERROR = {'high': 0.004, 'medium': 0.03}
#: The deviation, in metres, any other garment is reduced to at most: below the count that reaches it a garment
#: tears. A heavy outfit therefore takes more than its share of a level and the body, which can, takes less.
GARMENT_ERROR = {'high': 0.004, 'medium': 0.012}
#: An eye is kept whole where the budget is ten thousand: the iris is mapped over the sphere, and a
#: reduced sphere smears it.
EYE_KEPT_FROM = 5_000
#: How much more a square metre of each kind of part is worth to the eye than one of clothing: skin carries
#: the face and hands, and hair is drawn in fine strands.
IMPORTANCE = {'skin': 8.0, 'hair': 4.0, 'garment': 1.0}


@dataclass
class Part:
    """One drawn piece: the body, an eye, or a garment."""

    name: str
    mesh: GroupMesh
    garment: Garment
    triangles: np.ndarray
    bones: np.ndarray
    weights: np.ndarray
    rest_positions: np.ndarray
    rest_normals: np.ndarray


class Figure:
    """A body shaped by sliders, dressed, and posed by a retargeted clip."""

    def __init__(self, shaper: Shaper, rig: Rig, clips: Clips, pack: AssetPack) -> None:
        self.shaper = shaper
        self.rig = rig
        self.clips = clips
        self.pack = pack
        self.hips = rig.names.index('hips')
        self.weights = rig.dense_weights()
        self.garments: dict[tuple[str, str, str | None, tuple[str, ...]], list[Garment]] = {}
        self._skins: dict[str, Garment] = {}
        self.level: str | None = None
        #: Where the skin picture takes the colour of hair that is not drawn: (mask over the body's
        #: triangles, colour).
        self.scalp_paint: list[tuple[np.ndarray, tuple[float, float, float]]] = []
        self._neutral: np.ndarray | None = None
        self.outfit: dict[str, str] = {**dict.fromkeys(SLOTS, 'none'), 'eyes': 'brown'}
        self.positions = np.zeros((0, 3))
        self.heads = np.zeros((len(rig.names), 3))
        self.rest = np.zeros((len(rig.names), 3))
        self.parts: list[Part] = []
        self.height = 0.0

    # -- shape ---------------------------------------------------------------
    def reshape(self, macros: Macros, details: dict[str, float]) -> None:
        """Shape the body for these sliders and refit everything on it."""
        self.positions = self.shaper.shape(macros, details)
        self.heads = self.rig.heads(self.positions)
        self.rest = self.rig.rest_translations(self.heads)
        body = self.shaper.base.groups['body']
        self.height = float(self.positions[body.source, 1].max())
        self._refit()

    def _refit(self) -> None:
        body_normals = None
        for part in self.parts:
            fitted = part.garment.fit(self.positions)
            if part.garment.lift:
                if body_normals is None:
                    body_normals = normals_of(self.positions, self.shaper.base.groups['body'].base_triangles)
                # Out along the normal of the body vertex the garment vertex is mostly bound to.
                leading = part.garment.anchors[
                    np.arange(len(fitted)), np.argmax(part.garment.weights, axis=1)
                ]
                fitted = fitted + body_normals[leading] * part.garment.lift
            positions = fitted[part.mesh.source]
            normals = normals_of(fitted, part.mesh.base_triangles)[part.mesh.source]
            part.rest_positions = positions.astype(np.float32)
            part.rest_normals = normals.astype(np.float32)

    # -- clothes -------------------------------------------------------------
    def neutral(self) -> np.ndarray:
        """The base-mesh positions of the body that cut garments and recipes are made against."""
        if self._neutral is None:
            self._neutral = neutral_body(self.shaper)
        return self._neutral

    def skin_garment(self, group: str) -> Garment:
        """A base-mesh group (the body, an eye) as a garment bound to itself, drawn with the skin picture."""
        if group not in self._skins:
            mesh = self.shaper.base.groups[group]
            count = len(self.shaper.base.positions)
            anchors = np.repeat(np.arange(count)[:, None], 3, axis=1)
            weights = np.zeros((count, 3))
            weights[:, 0] = 1.0
            self._skins[group] = Garment(
                group, 'body', anchors, weights, np.zeros((count, 3)), [None, None, None],
                np.zeros(0, dtype=np.int64), mesh, licence='cc0', skin=True,
            )  # fmt: skip
        return self._skins[group]

    def pieces(self, slot: str, name: str) -> list[Garment]:
        """The garments a catalogue name stands for: one from the pack, or what a recipe makes of it.

        A recipe is made for the figure's level of detail: laces are drawn at ``high`` and above.
        """
        layered = name in RECIPES and RECIPES[name].layered
        under = self._underlay(slot) if layered else []
        beneath = tuple(sorted(garment.name for garment in under))
        key = (slot, name, self.level if name in RECIPES else None, beneath)
        if key not in self.garments:
            if name in RECIPES:
                self.garments[key] = RECIPES[name].build(
                    self.pack, self.neutral(), self.level, self.skin_garment('body'), under
                )
            elif slot == 'eyes':
                self.garments[key] = [
                    Garment.load(
                        self.pack, 'eyes', 'low-poly', material_file='eyes/materials/%s.mhmat' % name
                    )
                ]
            else:
                self.garments[key] = [Garment.load(self.pack, slot, name)]
        return self.garments[key]

    def exposed(self) -> tuple[str, ...]:
        """The parts of the underwear painted on the skin: ``top`` and ``shorts`` where nothing covers them."""
        worn = {slot for slot, name in self.outfit.items() if name != 'none'}
        covers = {'top': {'top', 'outfit', 'over'}, 'shorts': {'bottom', 'outfit', 'over'}}
        return tuple(part for part, slots in covers.items() if not worn & slots)

    def _underlay(self, slot: str) -> list[Garment]:
        """The garments worn beneath one in ``slot``, which it is made to stand clear of."""
        return [
            piece
            for under, name in self.outfit.items()
            if under != slot and name != 'none' and under in ('top', 'bottom', 'outfit')
            for piece in self.pieces(under, name)
        ]

    def credits(self) -> list[str]:
        """The credit lines the worn garments ask for, one each, sorted."""
        return sorted({piece.credit for piece in self.worn() if piece.credit})

    def worn(self) -> list[Garment]:
        """Every garment being worn, the pieces of a recipe included."""
        return [
            piece for slot, name in self.outfit.items() if name != 'none' for piece in self.pieces(slot, name)
        ]

    def dress(self, outfit: dict[str, str], level: str | None = None) -> bool:
        """Put on the named garments ('none' for none) at a level of detail; True if the parts changed.

        ``level`` is a key of ``lod.LEVELS``, a budget of triangles for the whole figure, or ``None``
        for every part at its full resolution.
        """
        wanted = {slot: outfit.get(slot, 'none') for slot in SLOTS}
        wanted['eyes'] = outfit.get('eyes', 'brown')
        if level is not None and level not in LEVELS:
            raise ValueError('level %r is not one of %s' % (level, ', '.join(LEVELS)))
        if wanted == self.outfit and level == self.level and self.parts:
            return False
        self.outfit, self.level = wanted, level
        body = self.shaper.base.groups['body']
        neutral = self.neutral()
        worn = self._layered(self.worn(), neutral)
        listed = np.zeros(len(body.triangles), dtype=bool)
        for garment in worn:
            listed |= garment.hidden_body_triangles(body, neutral)
        hidden = covered_skin(self.skin_garment('body'), self._coverings(worn), neutral, listed)
        visible = GroupMesh(
            body.name, body.source, body.texcoords, body.triangles[~hidden], body.base_triangles[~hidden]
        )
        entries = [replace(self.skin_garment('body'), mesh=visible)]
        entries += worn
        self.scalp_paint = []
        if level == 'medium':
            whole = self.skin_garment('body')
            for garment in [g for g in entries if g.slot == 'hair' and len(g.mesh.triangles)]:
                self.scalp_paint.append((scalp_under(garment, whole, neutral), mean_colour(garment)))
            entries = [garment for garment in entries if garment.slot != 'hair']
        if level is not None:
            entries = self._reduced(entries, neutral, level)
        self.parts = [self._part(garment) for garment in entries]
        if len(self.positions):
            self._refit()
        return True

    @staticmethod
    def _coverings(worn: list[Garment]) -> list[Garment]:
        """The garments that hide skin: cloth and leather, not hair, eyes or made geometry such as laces."""
        return [g for g in worn if g.reducible and g.slot not in ('hair', 'eyes') and len(g.mesh.triangles)]

    def _layered(self, worn: list[Garment], neutral: np.ndarray) -> list[Garment]:
        """The garments each without the triangles that lie under a garment worn over it.

        Made geometry (laces) is not a covering, and a garment is not trimmed by one in its own layer.
        """
        body = self.skin_garment('body')
        return [
            garment
            if garment.slot == 'eyes'
            else trimmed_under(
                garment,
                [
                    over
                    for over in worn
                    if over.reducible
                    and over.slot != 'eyes'
                    and LAYERS.get(over.slot, 0) > LAYERS.get(garment.slot, 0)
                ],
                neutral,
                body=None if garment.slot == 'hair' else body,
            )
            for garment in worn
        ]

    def _reduced(self, entries: list[Garment], neutral: np.ndarray, level: str) -> list[Garment]:
        """The garments each brought down to its share of the level's triangles.

        Made geometry (laces) is kept as it is and counted first. Hair is made of thin strips that fall apart
        below a count, so it is reduced to its share or to the deviation the level allows, whichever stops
        first, and counted next. The rest share what is left in proportion to their surface area times what
        a square metre of that kind of part is worth.
        """
        total = LEVELS[level]
        free = [garment for garment in entries if garment.reducible]
        weights = {
            garment.name: IMPORTANCE[
                'skin' if garment.skin else 'hair' if garment.slot == 'hair' else 'garment'
            ]
            * surface_area(garment.fit(neutral), garment.mesh.base_triangles)
            for garment in free
        }
        counts = {garment.name: len(garment.mesh.triangles) for garment in free}
        floors = {garment.name: self._floor(garment, total) for garment in free}
        spent = sum(len(garment.mesh.triangles) for garment in entries if not garment.reducible)
        shares = allocate(weights, counts, max(total - spent, 0), floors)
        done: dict[str, Garment] = {}
        for garment in free:
            if garment.slot == 'hair' and not garment.skin:
                done[garment.name] = reduce_garment(garment, neutral, shares[garment.name], HAIR_ERROR[level])
                spent += len(done[garment.name].mesh.triangles)
        rest = [garment for garment in free if garment.name not in done]
        shares = allocate(
            {garment.name: weights[garment.name] for garment in rest},
            {garment.name: counts[garment.name] for garment in rest},
            max(total - spent, 0),
            {garment.name: floors[garment.name] for garment in rest},
        )
        # A garment cannot always be brought down as far as it is asked, so the body, which can, takes what
        # the others leave.
        for garment in rest:
            if garment.name != 'body':
                done[garment.name] = reduce_garment(
                    garment,
                    neutral,
                    shares[garment.name],
                    None if garment.slot == 'eyes' else GARMENT_ERROR[level],
                )
                spent += len(done[garment.name].mesh.triangles)
        for garment in rest:
            if garment.name == 'body':
                share = max(floors['body'], total - spent)
                done['body'] = reduce_garment(
                    garment, neutral, share, focus=self._face_focus(entries, neutral)
                )
        return [done.get(garment.name, garment) for garment in entries]

    @staticmethod
    def _face_focus(entries: list[Garment], neutral: np.ndarray) -> Focus | None:
        """Where a reduction of the body takes care: the face, found from the eyes."""
        eyes = next((garment for garment in entries if garment.slot == 'eyes'), None)
        if eyes is None:
            return None
        return Focus(eyes.fit(neutral).mean(axis=0) + np.array([0.0, 0.0, -0.04]))

    @staticmethod
    def _floor(garment: Garment, total: int) -> int:
        """The fewest triangles ``garment`` is left at a budget of ``total``."""
        if garment.name == 'body':
            return FLOORS['body']
        if garment.slot == 'eyes':
            return len(garment.mesh.triangles) if total >= EYE_KEPT_FROM else FLOORS['eye']
        return FLOORS['garment']

    def _part(self, garment: Garment) -> Part:
        bones, weights = garment.influences(self.weights)
        mesh = garment.mesh
        empty = np.zeros((len(mesh.source), 3), dtype=np.float32)
        return Part(
            garment.name,
            mesh,
            garment,
            mesh.triangles,
            bones[mesh.source],
            weights[mesh.source],
            empty,
            empty.copy(),
        )

    # -- pose ----------------------------------------------------------------
    def posed(self, clip: str, when: float) -> list[tuple[Part, np.ndarray, np.ndarray]]:
        """Every part's positions and normals in a clip at ``when`` seconds; the rest pose for 'rest'."""
        if clip not in self.clips.clips:
            return [(part, part.rest_positions, part.rest_normals) for part in self.parts]
        rotation, translation = self.clips.sample(clip, when, self.rest, self.hips)
        pose = Pose(self.rig, self.heads, rotation, translation)
        return [
            (part, *pose.skin(part.rest_positions, part.bones, part.weights, part.rest_normals))
            for part in self.parts
        ]
