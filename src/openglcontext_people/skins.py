"""Skin textures from the MakeHuman system-assets pack, chosen by the sliders.

``SkinLibrary`` picks the pack's skin for an age band, dominant ancestry and gender, reads it
once and caches it. A mask over the base mesh's neutral pose paints shorts and a chest band
into the skin picture where no outfit is worn.
"""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .bodyshape import Macros, Shaper
from .clothing import default_pack
from .figure import Figure

__all__ = ['SKIN_SIZE', 'SkinLibrary', 'paint_scalp', 'skin_for', 'swimwear_mask']

SKIN_SIZE = 1024
#: Ancestry weights are rounded to this many steps in a blended skin, so a slider makes a bounded number of pictures.
BLEND_STEPS = 20
RACES = ('african', 'asian', 'caucasian')


#: The parts of the underwear painted into the skin of a figure with nothing over them.
PARTS = ('top', 'shorts')


class SkinLibrary:
    """Skin textures from the pack, chosen by the sliders and cached."""

    def __init__(self, pack: Path, top: Image.Image | None = None, shorts: Image.Image | None = None) -> None:
        self.pack = pack if pack.exists() else None
        self.images: dict[tuple[str, tuple[str, ...]], Image.Image] = {}
        #: Masks, white where the skin picture is painted over with cloth: the chest band of a female skin,
        #: and the shorts.
        self.masks = {'top': top, 'shorts': shorts}

    def choose(self, macros: Macros) -> str:
        """The skin for these sliders: a folder of the pack, or a blend of three when the ancestry is mixed.

        The age band and the nearest gender pick the skins; the ancestry weights, in steps of
        1/``BLEND_STEPS``, say how much of each ancestry's skin goes into the blend. A blend is named
        ``blend:<band>:<sex>:<african>-<asian>-<caucasian>``.
        """
        band = 'young' if macros.age < 0.62 else 'middleage' if macros.age < 0.85 else 'old'
        sex = 'male' if macros.gender >= 0.5 else 'female'
        ancestry = macros.ancestry()
        shares = {name: int(ancestry[name] * BLEND_STEPS) for name in RACES}
        # Hand the rounding left over to the ancestries that lost the most, so the shares add up.
        for name in sorted(RACES, key=lambda n: ancestry[n] * BLEND_STEPS - shares[n], reverse=True)[
            : BLEND_STEPS - sum(shares.values())
        ]:
            shares[name] += 1
        pure = [name for name in RACES if shares[name] == BLEND_STEPS]
        if pure:
            return 'skins/%s_%s_%s' % (band, pure[0], sex)
        return 'blend:%s:%s:%s' % (band, sex, '-'.join(str(shares[name]) for name in RACES))

    def _blend(self, key: str, wear: tuple[str, ...]) -> Image.Image | None:
        _, band, sex, mix = key.split(':')
        pictures = [self.image('skins/%s_%s_%s' % (band, name, sex), wear) for name in RACES]
        if any(picture is None for picture in pictures):
            return None
        shares = [int(share) / BLEND_STEPS for share in mix.split('-')]
        mixed = sum(
            share * np.asarray(picture, dtype=np.float32)
            for share, picture in zip(shares, pictures, strict=True)
            if share and picture is not None
        )
        return Image.fromarray(np.asarray(mixed + 0.5, dtype=np.uint8), 'RGB')

    def preload(self) -> None:
        """Read every skin the sliders can choose, so that crossing an age band does not stall."""
        for band in ('young', 'middleage', 'old'):
            for race in ('caucasian', 'african', 'asian'):
                for sex in ('female', 'male'):
                    for wear in (PARTS, ()):
                        self.image('skins/%s_%s_%s' % (band, race, sex), wear)

    def image(self, folder: str, wear: tuple[str, ...] = PARTS) -> Image.Image | None:
        """The picture for ``folder`` (a pack folder or a blend) with the named parts of underwear painted in.

        Underwear stands in for what a figure has nothing over: with a coat on it would show at the edge of
        the cloth. A male skin has no top.
        """
        if self.pack is None:
            return None
        key = (folder, tuple(part for part in PARTS if part in wear))
        if key in self.images:
            return self.images[key]
        if folder.startswith('blend:'):
            picture = self._blend(folder, key[1])
        else:
            picture = self._read(folder)
            for part in key[1]:
                mask = self.masks[part]
                if (
                    picture is not None
                    and mask is not None
                    and not (part == 'top' and folder.endswith('_male'))
                ):
                    picture = Image.composite(Image.new('RGB', picture.size, (30, 30, 36)), picture, mask)
        if picture is not None:
            self.images[key] = picture
        return picture

    def _read(self, folder: str) -> Image.Image | None:
        if self.pack is None:
            return None
        with zipfile.ZipFile(self.pack) as archive:
            names = [
                name for name in archive.namelist() if name.startswith(folder + '/') and name.endswith('.png')
            ]
            if not names:
                return None
            with archive.open(names[0]) as stream:
                picture = Image.open(stream).convert('RGB')
                picture.load()
        return picture.resize((SKIN_SIZE, SKIN_SIZE), Image.Resampling.LANCZOS)


def swimwear_mask(shaper: Shaper, part: str = 'shorts') -> Image.Image:
    """The shorts or the chest band, as a texture mask, from the base mesh's neutral pose.

    Vertex identity is anatomical, so the same triangles stay under the cloth as the body
    is reshaped. This stands in for underwear where nothing is worn over the part.
    """
    mesh = shaper.base.groups['body']
    base = shaper.base.positions
    low = base[mesh.source, 1].min()
    height = base[mesh.source, 1].max() - low
    fraction = (base[:, 1] - low) / height
    wide = np.abs(base[:, 0]) < 0.12 * height
    if part == 'top':
        inside = (fraction > 0.69) & (fraction < 0.76) & wide
    else:
        inside = (fraction > 0.40) & (fraction < 0.535)
    mask = Image.new('L', (SKIN_SIZE, SKIN_SIZE), 0)
    draw = ImageDraw.Draw(mask)
    for corners, texcoords in zip(mesh.base_triangles, mesh.texcoords[mesh.triangles]):
        if inside[corners].all():
            draw.polygon(
                [(float(u) * SKIN_SIZE, (1.0 - float(v)) * SKIN_SIZE) for u, v in texcoords], fill=255
            )
    return mask


def paint_scalp(
    picture: Image.Image, texcoords: np.ndarray, triangles: np.ndarray, paints: list
) -> Image.Image:
    """``picture`` with the skin under hair painted in the hair's colour.

    ``paints`` are (mask over ``triangles``, colour 0 to 1) pairs; ``texcoords`` and ``triangles`` are the
    body mesh's.
    """
    if not paints:
        return picture
    painted = picture.copy()
    draw = ImageDraw.Draw(painted)
    size = picture.size[0]
    for mask, colour in paints:
        fill = tuple(int(round(max(0.0, min(1.0, channel)) * 255)) for channel in colour)
        for corners in triangles[mask]:
            draw.polygon(
                [(float(u) * size, (1.0 - float(v)) * size) for u, v in texcoords[corners]], fill=fill
            )
    return painted


def skin_for(figure: Figure, values: dict[str, Any], pack: Path | None = None) -> Image.Image | None:
    """The skin picture for slider ``values``, with the swimwear painted in, without opening a window."""
    library = SkinLibrary(
        pack or default_pack(), swimwear_mask(figure.shaper, 'top'), swimwear_mask(figure.shaper, 'shorts')
    )
    macros = Macros.from_sliders(values)
    picture = library.image(library.choose(macros), figure.exposed())
    if picture is None:
        return None
    body = figure.shaper.base.groups['body']
    return paint_scalp(picture, body.texcoords, body.triangles, figure.scalp_paint)
