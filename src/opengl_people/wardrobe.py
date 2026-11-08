"""Garments made to order from the MakeHuman assets: a recipe names a base garment and what is done to it.

``Boots`` trims a boot to a height, tints its leather and laces it up. A recipe is built against the
neutral body, so what it makes is bound to the base mesh like any other garment and follows every
body. ``RECIPES`` are offered in the editor's slots beside the pack's own garments.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from .bodyshape import Macros, Shaper
from .clothing import AssetPack, Garment
from .clothing import catalogue as plain_catalogue
from .tailoring import attachment, cut_at, lace_up

__all__ = ['BOOT_HEIGHTS', 'RECIPES', 'Boots', 'Recipe', 'catalogue', 'neutral_body', 'tint']

#: Where a boot ends, in metres above the floor on the neutral body.
BOOT_HEIGHTS = {'ankle': 0.14, 'mid': 0.24, 'calf': 0.34, 'knee': 0.46, 'thigh': 0.66}

#: Mean colours of leather, linear-ish sRGB between 0 and 1.
LEATHER = {
    'brown': (0.36, 0.22, 0.12),
    'tan': (0.55, 0.38, 0.22),
    'black': (0.08, 0.07, 0.07),
    'oxblood': (0.26, 0.07, 0.06),
}
LACE_COLOUR = (0.62, 0.52, 0.34)


def neutral_body(shaper: Shaper, macros: Macros | None = None) -> np.ndarray:
    """The base-mesh positions of the body that recipes are built against: the default, male."""
    return shaper.shape(macros or Macros(gender=1.0))


def tint(picture: Image.Image, mean: tuple[float, float, float]) -> Image.Image:
    """``picture`` with its channels scaled so that their mean is ``mean`` (0 to 1), keeping its grain."""
    pixels = np.asarray(picture.convert('RGB'), dtype=np.float64) / 255.0
    current = np.maximum(pixels.reshape(-1, 3).mean(axis=0), 1e-3)
    scaled = np.clip(pixels * (np.asarray(mean) / current), 0.0, 1.0)
    return Image.fromarray((scaled * 255.0 + 0.5).astype(np.uint8), 'RGB')


class Recipe:
    """What a catalogue name stands for when it is not one of the pack's own garments."""

    slot = 'shoes'
    #: The garment the recipe starts from, whose licence its pieces carry.
    base = ''

    def build(
        self, pack: AssetPack, neutral: np.ndarray, level: str | None = None
    ) -> list[Garment]:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass(frozen=True)
class Boots(Recipe):
    """A pair of boots: a base boot, optionally cut lower, with its leather tinted and optionally laced."""

    base: str
    #: Height of the top edge: a key of ``BOOT_HEIGHTS`` or metres; the base boot's own when ``None``.
    height: str | float | None = None
    #: A key of ``LEATHER``; the base boot's own leather when ``None``.
    leather: str | None = None
    laces: bool = False
    slot: str = 'shoes'

    def top(self, boot: Garment, neutral: np.ndarray) -> float:
        own = float(boot.fit(neutral)[:, 1].max())
        if self.height is None:
            return own
        wanted = BOOT_HEIGHTS[self.height] if isinstance(self.height, str) else float(self.height)
        return min(wanted, own)

    def build(self, pack: AssetPack, neutral: np.ndarray, level: str | None = None) -> list[Garment]:
        boot = Garment.load(pack, self.slot, self.base)
        top = self.top(boot, neutral)
        boot = cut_at(boot, neutral, top)
        if self.leather is not None and boot.texture is not None:
            boot = replace(boot, texture=tint(boot.texture, LEATHER[self.leather]))
        pieces = [boot]
        if self.laces and level in (None, 'high'):
            fitted = boot.fit(neutral)
            positions, triangles = lace_up(fitted, boot.mesh.base_triangles, top=top)
            if len(positions):
                pieces.append(
                    attachment(boot, neutral, boot.name + '-laces', positions, triangles, colour=LACE_COLOUR)
                )
        return pieces


#: Catalogue names for made-to-order garments.
RECIPES: dict[str, Recipe] = {
    'boots_calf_laced': Boots('madmanny_tight_leather_boots', height='calf', leather='brown', laces=True),
}


def catalogue(pack: AssetPack | None = None) -> dict[str, list[str]]:
    """Slot -> option values, ``none`` first: the pack's garments and the recipes whose base is installed."""
    pack = pack or AssetPack()
    offered = plain_catalogue(pack)
    for name, recipe in RECIPES.items():
        if pack.has('clothes/%s/%s.mhclo' % (recipe.base, recipe.base)):
            offered[recipe.slot].append(name)
    return offered
