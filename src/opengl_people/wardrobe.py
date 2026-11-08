"""Garments made to order from the MakeHuman assets: a recipe names a base garment and what is done to it.

``Boots`` trims a boot to a height, tints its leather and laces it up. A recipe is built against the
neutral body, so what it makes is bound to the base mesh like any other garment and follows every
body. ``RECIPES`` are offered in the editor's slots beside the pack's own garments.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
from PIL import Image

from .armour import KITS, plate
from .bodyshape import Macros, Shaper
from .clothing import AssetPack, Garment
from .clothing import catalogue as plain_catalogue
from .hair import COLOURS, build_style
from .materials import DYES, cloth_texture
from .shells import front_panel, ring_path
from .tailoring import attachment, cut_at, cut_below, keep_triangles, lace_up, tube

__all__ = [
    'APRONS',
    'BOOT_HEIGHTS',
    'OUTFITS',
    'RECIPES',
    'Apron',
    'Boots',
    'Dyed',
    'Recipe',
    'Vest',
    'catalogue',
    'neutral_body',
    'tint',
]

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

    #: The slot the result is worn in.
    slot: str
    #: The garment the recipe starts from, whose licence its pieces carry.
    base: str

    #: Made against what is worn beneath it: ``build`` is given those garments as ``under``.
    layered: ClassVar[bool] = False

    def build(
        self,
        pack: AssetPack,
        neutral: np.ndarray,
        level: str | None = None,
        body: Garment | None = None,
        under: Sequence[Garment] = (),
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

    def build(
        self,
        pack: AssetPack,
        neutral: np.ndarray,
        level: str | None = None,
        body: Garment | None = None,
        under: Sequence[Garment] = (),
    ) -> list[Garment]:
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


@dataclass(frozen=True)
class Dyed(Recipe):
    """A garment of the pack in plain woven cloth of one dye, in place of the picture it came with."""

    base: str
    slot: str
    fabric: str
    dye: str

    def build(
        self,
        pack: AssetPack,
        neutral: np.ndarray,
        level: str | None = None,
        body: Garment | None = None,
        under: Sequence[Garment] = (),
    ) -> list[Garment]:
        garment = Garment.load(pack, self.slot, self.base)
        return [
            replace(
                garment,
                texture=cloth_texture(self.fabric, self.dye),
                colour=(1.0, 1.0, 1.0),
                transparent=False,
                fabric=self.fabric,
            )
        ]


#: Aprons by style: the outline as (height, half-width) in shares of the body's height and metres, the heights
#: between which the cloth stops following the body and hangs, how far it stands off it, whether it has a strap
#: round the neck, and the height of the tie round the waist.
APRONS = {
    'bib': (
        [(0.80, 0.13), (0.72, 0.15), (0.62, 0.19), (0.50, 0.22), (0.30, 0.24)],
        (0.60, 0.46),
        0.012,
        True,
        0.62,
    ),
    'smith': (
        [(0.80, 0.16), (0.70, 0.18), (0.58, 0.20), (0.40, 0.22), (0.22, 0.23)],
        (0.74, 0.58),
        0.026,
        True,
        0.60,
    ),
    'waist': ([(0.60, 0.19), (0.50, 0.22), (0.32, 0.24)], (0.56, 0.50), 0.012, False, 0.60),
}


@dataclass(frozen=True)
class Apron(Recipe):
    """An apron made for the body: a panel hung in front of it, and the straps that hold it, in one cloth.

    The panel has 14 rows of 9 vertices at ``high`` and no straps at ``medium``.
    """

    style: str
    fabric: str
    dye: str
    slot: str = 'over'
    base: str = ''
    layered: ClassVar[bool] = True

    def build(
        self,
        pack: AssetPack,
        neutral: np.ndarray,
        level: str | None = None,
        body: Garment | None = None,
        under: Sequence[Garment] = (),
    ) -> list[Garment]:
        if body is None:
            raise ValueError('an apron is made from the body: pass the body as a garment')
        outline, hang, thickness, neck, tie = APRONS[self.style]
        height = float(body.fit(neutral)[:, 1].max())
        medium = level == 'medium'
        panel = front_panel(
            body, neutral, [(share * height, width) for share, width in outline],
            rows=6 if medium else 14, columns=5 if medium else 9, name='apron-%s' % self.style,
            thickness=thickness, hang=(hang[0] * height, hang[1] * height), under=under,
        )  # fmt: skip
        panel = replace(
            panel, texture=cloth_texture(self.fabric, self.dye), colour=(1.0, 1.0, 1.0), fabric=self.fabric
        )
        if medium:
            return [panel]
        surface = body.fit(neutral)
        paths = [ring_path(surface, tie * height, offset=thickness)]
        if neck:
            ring = ring_path(surface, 0.855 * height, offset=0.012, torso=0.1)
            back = ring[ring[:, 2] < 0.0]
            back = back[np.argsort(back[:, 0])]
            front_left, front_right = (
                ring[ring[:, 2] >= 0.0][np.argmin(ring[ring[:, 2] >= 0.0][:, 0])],
                ring[ring[:, 2] >= 0.0][np.argmax(ring[ring[:, 2] >= 0.0][:, 0])],
            )
            top = panel.fit(neutral)[:9, :]
            paths.append(np.vstack([top[0], front_left, back, front_right, top[-1]]))
        positions, triangles, offset = [], [], 0
        for path in paths:
            ring_positions, ring_triangles = tube(path, 0.008)
            positions.append(ring_positions)
            triangles.append(ring_triangles + offset)
            offset += len(ring_positions)
        straps = attachment(
            body, neutral, 'apron-%s-straps' % self.style, np.concatenate(positions), np.concatenate(triangles),
            colour=DYES[self.dye], slot=self.slot,
        )  # fmt: skip
        return [panel, replace(straps, fabric=self.fabric)]


@dataclass(frozen=True)
class Vest(Recipe):
    """A sleeveless, open-fronted vest cut from a plain shirt, in one cloth, standing clear of what is worn under it.

    The sleeves are cut away at the shoulder (a torso is 0.105 of the body's height to a side), the front is
    opened in a V from the neck to just above the hem, and the shirt is cut off at ``hem``, a share of the
    body's height. ``clearance`` is how far it stands off the body, for the shirt or blouse beneath.
    """

    base: str
    fabric: str
    dye: str
    hem: float = 0.54
    clearance: float = 0.022
    slot: str = 'over'

    def build(
        self,
        pack: AssetPack,
        neutral: np.ndarray,
        level: str | None = None,
        body: Garment | None = None,
        under: Sequence[Garment] = (),
    ) -> list[Garment]:
        garment = Garment.load(pack, 'top', self.base)
        height = float(neutral[:, 1].max())
        hem = self.hem * height
        fitted = garment.fit(neutral)
        corners = fitted[garment.mesh.base_triangles]
        centres = corners.mean(axis=1)
        top = float(fitted[:, 1].max())
        opening = 0.010 + 0.052 * np.clip((centres[:, 1] - hem) / max(top - hem, 1e-9), 0.0, 1.0)
        keep = (
            (np.abs(corners[:, :, 0]).max(axis=1) <= 0.105 * height)
            & (centres[:, 1] > hem - 0.03)
            & ~((np.abs(centres[:, 0]) < opening) & (centres[:, 2] > 0.0) & (centres[:, 1] < top - 0.05))
        )
        vest = cut_below(keep_triangles(garment, keep), neutral, hem)
        return [
            replace(
                vest,
                texture=cloth_texture(self.fabric, self.dye),
                colour=(1.0, 1.0, 1.0),
                transparent=False,
                fabric=self.fabric,
                lift=self.clearance,
                ceiling=None,
                slot=self.slot,
            )
        ]


@dataclass(frozen=True)
class Hair(Recipe):
    """Hair made for the head: one of the styles of ``hair.STYLES`` in one of the colours of ``hair.COLOURS``."""

    style: str
    colour: str
    slot: str = 'hair'
    base: str = ''

    def build(
        self,
        pack: AssetPack,
        neutral: np.ndarray,
        level: str | None = None,
        body: Garment | None = None,
        under: Sequence[Garment] = (),
    ) -> list[Garment]:
        if body is None:
            raise ValueError('hair is made for the head: pass the body as a garment')
        return [build_style(self.style, self.colour, body, neutral)]


@dataclass(frozen=True)
class Armour(Recipe):
    """Plate armour made for the body: a ``kit`` of ``armour.KITS`` in a metal (``steel``, ``iron`` or ``bronze``)."""

    kit: str
    metal: str
    slot: str = 'over'
    base: str = ''
    layered: ClassVar[bool] = True

    def build(
        self,
        pack: AssetPack,
        neutral: np.ndarray,
        level: str | None = None,
        body: Garment | None = None,
        under: Sequence[Garment] = (),
    ) -> list[Garment]:
        if body is None:
            raise ValueError('armour is made from the body: pass the body as a garment')
        return [plate(self.kit, self.metal, body, neutral, under, level)]


def _armour(*metals: str) -> dict[str, Recipe]:
    return {'armour_%s_%s' % (kit, metal): Armour(kit, metal) for kit in KITS for metal in metals}


def _hair(*styles: str) -> dict[str, Recipe]:
    return {'%s_%s' % (style, colour): Hair(style, colour) for style in styles for colour in COLOURS}


def _vests(fabric: str, *dyes: str) -> dict[str, Recipe]:
    return {'vest_%s_%s' % (fabric, dye): Vest('elvs_crude_t-shirt_male', fabric, dye) for dye in dyes}


def _aprons(style: str, fabric: str, *dyes: str) -> dict[str, Recipe]:
    return {'apron_%s_%s_%s' % (style, fabric, dye): Apron(style, fabric, dye) for dye in dyes}


def _dyed(slot: str, base: str, kind: str, fabric: str, *dyes: str) -> dict[str, Recipe]:
    """One ``Dyed`` recipe per dye, named ``<kind>_<fabric>_<dye>``."""
    return {'%s_%s_%s' % (kind, fabric, dye): Dyed(base, slot, fabric, dye) for dye in dyes}


#: Catalogue names for made-to-order garments.
RECIPES: dict[str, Recipe] = {
    **_armour('steel', 'iron', 'bronze'),
    **_hair('flowing', 'flowing_long', 'pigtails', 'pigtails_low', 'coiled_braids', 'crown_braid', 'plait'),
    'boots_calf_laced': Boots('madmanny_tight_leather_boots', height='calf', leather='brown', laces=True),
    'ankle_boots_female_brown': Boots('toigo_ankle_boots_female', leather='brown'),
    'ankle_boots_female_black': Boots('toigo_ankle_boots_female', leather='black'),
    'ankle_boots_male_brown': Boots('toigo_ankle_boots_male', leather='brown'),
    'ankle_boots_male_black': Boots('toigo_ankle_boots_male', leather='black'),
    **_dyed('top', 'rehmanpolanski_viking_tunic', 'tunic', 'linen', 'undyed', 'bleached', 'weld'),
    **_dyed(
        'top', 'rehmanpolanski_viking_tunic', 'tunic', 'wool', 'walnut', 'woad', 'lichen', 'grey', 'madder'
    ),
    **_dyed('top', 'toigo_bodice-style_top', 'bodice', 'wool', 'madder', 'woad', 'walnut', 'black'),
    **_dyed('bottom', 'toigo_wool_pants', 'trousers', 'wool', 'walnut', 'grey', 'lichen', 'black'),
    **_dyed('bottom', 'toigo_wool_pants', 'trousers', 'linen', 'undyed', 'bleached'),
    **_dyed('bottom', 'rehmanpolanski_viking_pants', 'breeches', 'wool', 'walnut', 'grey', 'ochre'),
    **_dyed('bottom', 'toigo_long_full_skirt', 'skirt', 'wool', 'woad', 'madder', 'walnut', 'grey', 'lichen'),
    **_dyed('bottom', 'toigo_long_full_skirt', 'skirt', 'linen', 'undyed', 'bleached', 'weld'),
    **_dyed('outfit', 'toigo_shift_dress', 'shift', 'linen', 'undyed', 'bleached'),
    **_dyed('outfit', 'toigo_shift_dress', 'shift', 'cotton', 'bleached', 'woad'),
    **_dyed('outfit', 'toigo_shift_dress', 'shift', 'silk', 'madder', 'tyrian', 'woad'),
    **_dyed(
        'over',
        'toigo_camisole_dress_with_full_skirt',
        'pinafore',
        'wool',
        'woad',
        'madder',
        'walnut',
        'lichen',
    ),
    **_dyed(
        'top',
        'elvs_ruffle_sleeve_peasant_blouse_1',
        'blouse',
        'linen',
        'bleached',
        'undyed',
        'madder',
        'woad',
    ),
    **_dyed('top', 'punkduck_lace_up_blouse', 'laceup', 'linen', 'bleached', 'undyed', 'madder', 'black'),
    **_dyed('top', 'punkduck_lace_up_blouse', 'laceup', 'cotton', 'bleached', 'woad', 'madder'),
    **_dyed(
        'bottom', 'toigo_harem_pants', 'pantaloons', 'cotton', 'bleached', 'madder', 'woad', 'black', 'ochre'
    ),
    **_dyed('bottom', 'toigo_harem_pants', 'pantaloons', 'silk', 'madder', 'tyrian', 'indigo', 'black'),
    **_vests('fleece', 'undyed', 'bleached'),
    **_vests('leather', 'walnut', 'black', 'ochre'),
    **_vests('wool', 'walnut', 'grey', 'woad', 'madder', 'lichen'),
    **_aprons('bib', 'linen', 'bleached', 'undyed'),
    **_aprons('bib', 'cotton', 'bleached', 'woad'),
    **_aprons('smith', 'leather', 'walnut', 'black', 'ochre'),
    **_aprons('waist', 'linen', 'undyed', 'bleached'),
    **_aprons('waist', 'canvas', 'undyed', 'walnut', 'grey'),
    **_dyed('over', 'punkduck_winter_coat', 'coat', 'wool', 'walnut', 'grey', 'black', 'lichen'),
    **_dyed('bottom', 'elvs_male_trouser', 'workpants', 'wool', 'walnut', 'grey', 'lichen', 'black'),
    **_dyed('bottom', 'elvs_male_trouser', 'workpants', 'linen', 'undyed', 'bleached'),
    **_dyed('hat', 'elvs_male_flat_cap1', 'cap', 'wool', 'grey', 'walnut', 'woad', 'black', 'lichen'),
    **_dyed('hat', 'elvs_slouchy_beanie1', 'beanie', 'knit', 'grey', 'madder', 'walnut'),
}

#: Whole outfits by name: what is worn in each slot, the rest bare. A figure takes one with ``dress`` or the
#: editor's Preset control, and changes any slot after.
OUTFITS: dict[str, dict[str, str]] = {
    'peasant_man': {
        'top': 'tunic_wool_walnut',
        'bottom': 'trousers_wool_grey',
        'shoes': 'rehmanpolanski_viking_boots',
        'hat': 'cap_wool_grey',
    },
    'shepherd': {
        'top': 'tunic_wool_lichen',
        'bottom': 'workpants_wool_walnut',
        'over': 'vest_fleece_undyed',
        'shoes': 'rehmanpolanski_viking_boots',
        'hat': 'cap_wool_walnut',
    },
    'farmhand': {
        'top': 'tunic_linen_undyed',
        'bottom': 'breeches_wool_walnut',
        'shoes': 'rehmanpolanski_viking_boots',
        'hat': 'beanie_knit_walnut',
    },
    'drover': {
        'top': 'tunic_wool_lichen',
        'bottom': 'workpants_wool_walnut',
        'over': 'coat_wool_walnut',
        'shoes': 'rehmanpolanski_viking_boots',
        'hat': 'cap_wool_walnut',
    },
    'peasant_woman': {
        'top': 'blouse_linen_bleached',
        'bottom': 'skirt_wool_woad',
        'over': 'apron_bib_linen_undyed',
        'shoes': 'ankle_boots_female_brown',
    },
    'village_woman': {
        'outfit': 'shift_linen_undyed',
        'over': 'pinafore_wool_walnut',
        'shoes': 'ankle_boots_female_brown',
    },
    'townswoman': {'outfit': 'punkduck_medieval_dress', 'shoes': 'ankle_boots_female_brown'},
    'bodice_and_skirt': {
        'top': 'bodice_wool_madder',
        'bottom': 'skirt_wool_walnut',
        'shoes': 'ankle_boots_female_brown',
    },
    'monk': {'outfit': 'donitz_monk_robe', 'hat': 'donitz_monk_robe_hood'},
    'barmaid': {
        'top': 'laceup_linen_bleached',
        'bottom': 'skirt_wool_woad',
        'over': 'apron_waist_linen_undyed',
        'shoes': 'ankle_boots_female_brown',
    },
    'pirate': {
        'top': 'laceup_linen_undyed',
        'bottom': 'pantaloons_cotton_madder',
        'over': 'vest_leather_walnut',
        'shoes': 'rehmanpolanski_viking_boots',
    },
    'thief': {
        'top': 'laceup_linen_black',
        'bottom': 'pantaloons_cotton_black',
        'shoes': 'ankle_boots_male_black',
        'hat': 'donitz_monk_robe_hood',
    },
    'smith': {
        'top': 'tunic_linen_undyed',
        'bottom': 'breeches_wool_walnut',
        'over': 'apron_smith_leather_walnut',
        'shoes': 'rehmanpolanski_viking_boots',
    },
    'baker': {
        'top': 'tunic_linen_bleached',
        'bottom': 'workpants_linen_bleached',
        'over': 'apron_bib_cotton_bleached',
        'shoes': 'ankle_boots_male_brown',
        'hat': 'cap_wool_grey',
    },
    'man_at_arms': {
        'top': 'tunic_wool_woad',
        'bottom': 'breeches_wool_walnut',
        'over': 'armour_plate_steel',
        'shoes': 'rehmanpolanski_viking_boots',
    },
    'sentry': {
        'top': 'tunic_linen_undyed',
        'bottom': 'workpants_wool_walnut',
        'over': 'armour_fragments_iron',
        'shoes': 'rehmanpolanski_viking_boots',
        'hat': 'cap_wool_grey',
    },
    'shepherdess': {
        'top': 'blouse_linen_undyed',
        'bottom': 'skirt_wool_lichen',
        'over': 'vest_fleece_undyed',
        'shoes': 'ankle_boots_female_brown',
    },
}


def catalogue(pack: AssetPack | None = None) -> dict[str, list[str]]:
    """Slot -> option values, ``none`` first: the pack's garments and the recipes whose base is installed."""
    pack = pack or AssetPack()
    offered = plain_catalogue(pack)
    for name, recipe in RECIPES.items():
        if not recipe.base or pack.has('clothes/%s/%s.mhclo' % (recipe.base, recipe.base)):
            offered[recipe.slot].append(name)
    return offered
