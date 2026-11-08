"""Generate a figure as a .glb without a window.

    opengl-people person.glb --set gender=1,age=0.6,outfit=male_casualsuit01,hair=short04

``--set`` takes the slider names of ``editor/controls.py``. The file loads as an
``OpenGLContext.character.model.CharacterModel`` with the Quaternius clips.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image

from .bodyshape import DETAILS, Macros, Shaper
from .clothing import SLOTS, AssetPack
from .export import export_glb
from .figure import Figure
from .motion import load_or_retarget
from .paths import cache_directory, write_atomic
from .rigging import Rig
from .skins import skin_for
from .wardrobe import OUTFITS

__all__ = ['build_figure', 'generate', 'looks_for', 'main', 'parse_values']


def parse_values(text: str) -> dict[str, Any]:
    """``name=value,...`` as a dict: a value that reads as a number is a float, else the text."""
    values: dict[str, Any] = {}
    for item in filter(None, text.split(',')):
        name, _, number = item.partition('=')
        try:
            values[name.strip()] = float(number)
        except ValueError:
            values[name.strip()] = number.strip()
    return values


def looks_for(values: dict[str, Any]) -> dict[str, str]:
    """What is worn for slider ``values``: the named preset's garments, then any slot named on top of them."""
    looks = dict.fromkeys(SLOTS, 'none')
    looks.update(OUTFITS.get(str(values.get('preset', 'none')), {}))
    looks.update({slot: str(values[slot]) for slot in SLOTS if slot in values})
    looks['eyes'] = str(values.get('eyes', 'brown'))
    return looks


def build_figure(
    values: dict[str, Any],
    shaper: Shaper | None = None,
    data: Path | None = None,
    pack: AssetPack | None = None,
) -> Figure:
    """A shaped, dressed figure for slider ``values`` (macro, detail and slot names)."""
    shaper = shaper or Shaper(data)
    rig = Rig.load(shaper.data)
    rest = rig.rest_translations(rig.heads(shaper.shape(Macros())))
    cache = cache_directory() / 'clips.npz'
    figure = Figure(shaper, rig, load_or_retarget(rig, rest, cache), pack or AssetPack())
    detail = str(values.get('detail', 'high'))
    figure.dress(looks_for(values), None if detail == 'full' else detail)
    macros = Macros.from_sliders(values)
    details = {
        detail.category: float(values[detail.key])
        for page in DETAILS.values()
        for detail in page
        if detail.key in values
    }
    figure.reshape(macros, details)
    return figure


def generate(
    path: Path, values: dict[str, Any], data: Path | None = None, skin: Image.Image | None = None
) -> Path:
    """Write the figure for ``values`` to ``path``; returns it."""
    figure = build_figure(values, data=data)
    return write_atomic(path, export_glb(figure, skin))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('output', type=Path)
    parser.add_argument('--set', default='', help='name=value,... slider values')
    parser.add_argument('--data', type=Path, help='the MPFB data directory')
    parser.add_argument('--pack', type=Path, help='the MakeHuman system-assets archive')
    options = parser.parse_args(argv)
    values = parse_values(options.set)
    pack = AssetPack(options.pack) if options.pack else None
    figure = build_figure(values, data=options.data, pack=pack)
    write_atomic(options.output, export_glb(figure, skin_for(figure, values, options.pack)))
    print('wrote', options.output)
