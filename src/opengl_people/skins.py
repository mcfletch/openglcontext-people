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

__all__ = ['SKIN_SIZE', 'SkinLibrary', 'skin_for', 'swimwear_mask']

SKIN_SIZE = 1024


class SkinLibrary:
    """Skin textures from the pack, chosen by the sliders and cached."""

    def __init__(self, pack: Path, swimwear: Image.Image | None = None) -> None:
        self.pack = pack if pack.exists() else None
        self.images: dict[str, Image.Image] = {}
        #: A mask, white where the skin picture is painted over with cloth.
        self.swimwear = swimwear

    def choose(self, macros: Macros) -> str:
        """The pack's skin for these sliders: age band, dominant ancestry, nearest gender."""
        band = 'young' if macros.age < 0.62 else 'middleage' if macros.age < 0.85 else 'old'
        ancestry = macros.ancestry()
        race = max(('caucasian', 'african', 'asian'), key=lambda name: ancestry[name])
        sex = 'male' if macros.gender >= 0.5 else 'female'
        return 'skins/%s_%s_%s' % (band, race, sex)

    def preload(self) -> None:
        """Read every skin the sliders can choose, so that crossing an age band does not stall."""
        for band in ('young', 'middleage', 'old'):
            for race in ('caucasian', 'african', 'asian'):
                for sex in ('female', 'male'):
                    self.image('skins/%s_%s_%s' % (band, race, sex))

    def image(self, folder: str) -> Image.Image | None:
        if self.pack is None:
            return None
        if folder not in self.images:
            with zipfile.ZipFile(self.pack) as archive:
                names = [
                    name
                    for name in archive.namelist()
                    if name.startswith(folder + '/') and name.endswith('.png')
                ]
                if not names:
                    return None
                with archive.open(names[0]) as stream:
                    picture = Image.open(stream).convert('RGB')
                    picture.load()
            picture = picture.resize((SKIN_SIZE, SKIN_SIZE), Image.Resampling.LANCZOS)
            if self.swimwear is not None:
                picture = Image.composite(
                    Image.new('RGB', picture.size, (30, 30, 36)), picture, self.swimwear
                )
            self.images[folder] = picture
        return self.images[folder]


def swimwear_mask(shaper: Shaper) -> Image.Image:
    """Shorts and a chest band as a texture mask, from the base mesh's neutral pose.

    Vertex identity is anatomical, so the same triangles stay under the cloth as the body
    is reshaped. This stands in for underwear where no outfit is worn.
    """
    mesh = shaper.base.groups['body']
    base = shaper.base.positions
    low = base[mesh.source, 1].min()
    height = base[mesh.source, 1].max() - low
    fraction = (base[:, 1] - low) / height
    wide = np.abs(base[:, 0]) < 0.12 * height
    inside = ((fraction > 0.40) & (fraction < 0.535)) | ((fraction > 0.69) & (fraction < 0.76) & wide)
    mask = Image.new('L', (SKIN_SIZE, SKIN_SIZE), 0)
    draw = ImageDraw.Draw(mask)
    for corners, texcoords in zip(mesh.base_triangles, mesh.texcoords[mesh.triangles]):
        if inside[corners].all():
            draw.polygon(
                [(float(u) * SKIN_SIZE, (1.0 - float(v)) * SKIN_SIZE) for u, v in texcoords], fill=255
            )
    return mask


def skin_for(figure: Figure, values: dict[str, Any], pack: Path | None = None) -> Image.Image | None:
    """The skin picture for slider ``values``, with the swimwear painted in, without opening a window."""
    library = SkinLibrary(pack or default_pack(), swimwear_mask(figure.shaper))
    macros = Macros(**{name: float(values[name]) for name in Macros.names() if name in values})
    return library.image(library.choose(macros))
