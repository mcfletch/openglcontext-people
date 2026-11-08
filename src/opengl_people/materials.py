"""How a garment is shaded: what a MakeHuman material file asks for, turned into the engine's material terms.

MakeHuman shades hair with a lit-sphere shader and gives its material a shininess of 0.96, which in a
metallic/roughness material is a glossy plastic. Hair is given a rough, low-specular surface with a soft
sheen in a tint of its own colour instead; everything else takes its roughness from the file's shininess.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clothing import Garment

__all__ = ['Finish', 'finish_of', 'mean_colour']


@dataclass(frozen=True)
class Finish:
    """Roughness, specular strength and sheen of a surface; sheen is ``None`` for none."""

    roughness: float
    specular: float = 1.0
    sheen: tuple[float, float, float] | None = None
    sheen_roughness: float = 0.5


def mean_colour(garment: Garment) -> tuple[float, float, float]:
    """The average colour of a garment's picture where it is opaque, or its base colour without one."""
    if garment.texture is None:
        return garment.colour
    pixels = np.asarray(garment.texture.convert('RGBA'), dtype=np.float64) / 255.0
    opaque = pixels[..., 3] > 0.5
    if not opaque.any():
        return garment.colour
    red, green, blue = pixels[opaque][:, :3].mean(axis=0)
    return (float(red), float(green), float(blue))


def finish_of(garment: Garment) -> Finish:
    """The finish for ``garment``: glossy for the eyes, matte with a soft sheen for hair, the file's own shininess otherwise."""
    if garment.slot == 'eyes':
        return Finish(roughness=0.12)
    if garment.slot == 'hair' and not garment.skin:
        colour = np.asarray(mean_colour(garment))
        sheen = np.clip(colour * 0.4, 0.0, 1.0)
        return Finish(
            roughness=0.72,
            specular=0.35,
            sheen=(float(sheen[0]), float(sheen[1]), float(sheen[2])),
            sheen_roughness=0.45,
        )
    return Finish(roughness=max(0.35, 1.0 - garment.shininess))
