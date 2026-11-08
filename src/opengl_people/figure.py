"""One figure: a shaped body, its garments and a pose, with no GL.

``Figure`` owns the arrays the window copies into meshes. ``reshape`` recomputes
the body, the joints and every garment for new slider values; ``dress`` swaps
garments; ``posed`` skins every part for a clip at a time. Parts are the body,
the eyes and each garment: each has rest positions and normals, skin
influences, and the triangles to draw.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bodyshape import GroupMesh, Macros, Shaper, normals_of
from .clips import Clips
from .clothing import SLOTS, AssetPack, Garment
from .rigging import Pose, Rig
from .wardrobe import RECIPES, neutral_body

__all__ = ['Figure', 'Part']


@dataclass
class Part:
    """One drawn piece: the body, an eye, or a garment."""

    name: str
    mesh: GroupMesh
    garment: Garment | None
    triangles: np.ndarray
    bones: np.ndarray
    weights: np.ndarray
    rest_positions: np.ndarray
    rest_normals: np.ndarray


class Figure:
    """A body shaped by sliders, dressed, and posed by a retargeted clip."""

    EYES = ('helper-l-eye', 'helper-r-eye')

    def __init__(self, shaper: Shaper, rig: Rig, clips: Clips, pack: AssetPack) -> None:
        self.shaper = shaper
        self.rig = rig
        self.clips = clips
        self.pack = pack
        self.hips = rig.names.index('hips')
        self.weights = rig.dense_weights()
        self.garments: dict[tuple[str, str], list[Garment]] = {}
        self._neutral: np.ndarray | None = None
        self.outfit: dict[str, str] = dict.fromkeys(SLOTS, 'none')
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
        for part in self.parts:
            if part.garment is None:
                positions = self.positions[part.mesh.source]
                normals = normals_of(self.positions, part.mesh.base_triangles)[part.mesh.source]
            else:
                fitted = part.garment.fit(self.positions)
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

    def pieces(self, slot: str, name: str) -> list[Garment]:
        """The garments a catalogue name stands for: one from the pack, or what a recipe makes of it."""
        key = (slot, name)
        if key not in self.garments:
            if name in RECIPES:
                self.garments[key] = RECIPES[name].build(self.pack, self.neutral())
            else:
                self.garments[key] = [Garment.load(self.pack, slot, name)]
        return self.garments[key]

    def credits(self) -> list[str]:
        """The credit lines the worn garments ask for, one each, sorted."""
        return sorted({piece.credit for piece in self.worn() if piece.credit})

    def worn(self) -> list[Garment]:
        """Every garment being worn, the pieces of a recipe included."""
        return [
            piece for slot, name in self.outfit.items() if name != 'none' for piece in self.pieces(slot, name)
        ]

    def dress(self, outfit: dict[str, str]) -> bool:
        """Put on the named garments ('none' for none); True if the set of parts changed."""
        wanted = {slot: outfit.get(slot, 'none') for slot in SLOTS}
        if wanted == self.outfit and self.parts:
            return False
        self.outfit = wanted
        worn = self.worn()
        body = self.shaper.base.groups['body']
        hidden = np.zeros(len(body.triangles), dtype=bool)
        neutral = self.neutral()
        for garment in worn:
            hidden |= garment.hidden_body_triangles(body, neutral)
        parts = [self._part('body', body, None, body.triangles[~hidden])]
        for group in self.EYES:
            mesh = self.shaper.base.groups[group]
            parts.append(self._part(group, mesh, None, mesh.triangles))
        for garment in worn:
            parts.append(self._part(garment.name, garment.mesh, garment, garment.mesh.triangles))
        self.parts = parts
        if len(self.positions):
            self._refit()
        return True

    def _part(self, name: str, mesh: GroupMesh, garment: Garment | None, triangles: np.ndarray) -> Part:
        if garment is None:
            bones = self.rig.skin_bones[mesh.source]
            weights = self.rig.skin_weights[mesh.source]
        else:
            bones, weights = garment.influences(self.weights)
            bones, weights = bones[mesh.source], weights[mesh.source]
        empty = np.zeros((len(mesh.source), 3), dtype=np.float32)
        return Part(name, mesh, garment, triangles, bones, weights, empty, empty.copy())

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
