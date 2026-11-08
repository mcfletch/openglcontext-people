"""How a garment is shaded: what a MakeHuman material file asks for, turned into the engine's material terms.

MakeHuman shades hair with a lit-sphere shader and gives its material a shininess of 0.96, which in a
metallic/roughness material is a glossy plastic. Hair is given a rough, low-specular surface with a soft
sheen in a tint of its own colour instead; everything else takes its roughness from the file's shininess.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image

from .clothing import Garment

__all__ = ['DYES', 'FABRICS', 'Fabric', 'Finish', 'cloth_texture', 'finish_of', 'mean_colour']


@dataclass(frozen=True)
class Finish:
    """Roughness, specular strength, sheen and metallic share of a surface; sheen is ``None`` for none."""

    roughness: float
    specular: float = 1.0
    sheen: tuple[float, float, float] | None = None
    sheen_roughness: float = 0.5
    #: 1 for a metal, 0 for cloth, hair and skin.
    metallic: float = 0.0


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
    if garment.fabric:
        spec = FABRICS[garment.fabric]
        if spec.sheen:
            sheen = np.clip(np.asarray(mean_colour(garment)) * spec.sheen + 0.1, 0.0, 1.0)
            return Finish(spec.roughness, 1.0, (float(sheen[0]), float(sheen[1]), float(sheen[2])), 0.4)
        return Finish(spec.roughness, 1.0 if spec.metallic else 0.5, metallic=spec.metallic)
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


@dataclass(frozen=True)
class Fabric:
    """A woven or knitted cloth: how its threads are laid, how coarse they are and how it catches light."""

    #: ``plain``, ``twill``, ``knit``, ``satin``, ``grain``, ``fleece`` or ``brushed``.
    weave: str
    #: Pixels per thread on a 1,024 pixel picture.
    period: float
    #: How much the weave shades the colour, 0 to 1, and how much the threads differ from one another.
    contrast: float
    slub: float
    roughness: float
    #: Strength of the soft sheen, 0 for none.
    sheen: float = 0.0
    #: 1 for a metal.
    metallic: float = 0.0


FABRICS: dict[str, Fabric] = {
    'linen': Fabric('plain', 4.5, 0.38, 0.18, 0.85),
    'wool': Fabric('twill', 3.5, 0.35, 0.10, 0.95),
    'cotton': Fabric('plain', 3.0, 0.28, 0.05, 0.80),
    'canvas': Fabric('plain', 6.0, 0.50, 0.25, 0.90),
    'knit': Fabric('knit', 6.0, 0.50, 0.10, 0.92),
    'silk': Fabric('satin', 2.5, 0.08, 0.02, 0.55, sheen=0.35),
    # Hide, with a grain of pebbles, and a fleece of curls that takes the light softly.
    'leather': Fabric('grain', 24.0, 0.40, 0.0, 0.65, sheen=0.12),
    'fleece': Fabric('fleece', 8.0, 0.55, 0.0, 1.0, sheen=0.5),
    # Plate: brushed along its length, with the faint dents of the hammer.
    'steel': Fabric('brushed', 3.0, 0.22, 0.0, 0.36, metallic=1.0),
    'iron': Fabric('brushed', 3.0, 0.30, 0.0, 0.55, metallic=1.0),
    'bronze': Fabric('brushed', 3.0, 0.22, 0.0, 0.42, metallic=1.0),
}

#: Colours cloth is dyed: what a village had to hand (madder, woad, weld, walnut, lichen) and the natural fibre.
DYES: dict[str, tuple[float, float, float]] = {
    'undyed': (0.72, 0.64, 0.50),
    'bleached': (0.88, 0.86, 0.80),
    'madder': (0.55, 0.16, 0.13),
    'woad': (0.17, 0.25, 0.43),
    'indigo': (0.10, 0.13, 0.27),
    'weld': (0.72, 0.58, 0.14),
    'ochre': (0.62, 0.42, 0.16),
    'walnut': (0.29, 0.20, 0.13),
    'lichen': (0.28, 0.34, 0.17),
    'grey': (0.42, 0.41, 0.38),
    'black': (0.10, 0.09, 0.09),
    'tyrian': (0.34, 0.12, 0.33),
    'steel': (0.66, 0.67, 0.70),
    'blackened': (0.16, 0.16, 0.18),
    'iron': (0.40, 0.40, 0.43),
    'bronze': (0.70, 0.46, 0.24),
}


def _weave_pattern(spec: Fabric, size: int, rng: np.random.Generator) -> np.ndarray:
    """A (size, size) array of the shading of the threads, with mean 1, that tiles."""
    threads = max(2, int(round(size / spec.period)))
    # The pattern repeats every so many threads, and the picture holds a whole number of repeats so that it tiles.
    repeat = {'twill': 4, 'satin': 5}.get(spec.weave, 2)
    threads += (-threads) % repeat
    coordinate = np.arange(size) / size * threads
    whole, fraction = np.floor(coordinate).astype(int), coordinate % 1.0
    ix, iy = whole[None, :], whole[:, None]
    fx, fy = fraction[None, :], fraction[:, None]
    if spec.weave in ('grain', 'fleece'):
        return _grain_pattern(spec, size, rng)
    if spec.weave == 'brushed':
        return _brushed_pattern(spec, size, rng)
    if spec.weave == 'twill':
        over = ((ix - iy) % 4) < 2
    elif spec.weave == 'knit':
        # Columns of stitches, each row shifted half a stitch from the last.
        over = np.ones((size, size), dtype=bool)
        fx = (fx + 0.5 * (iy % 2)) % 1.0
    elif spec.weave == 'satin':
        over = ((ix * 3 + iy) % 5) != 0
    else:
        over = ((ix + iy) % 2) == 0
    warp = 0.55 + 0.45 * np.sin(np.pi * fy)
    weft = 0.55 + 0.45 * np.sin(np.pi * fx)
    pattern = np.where(over, warp, weft)
    if spec.weave == 'knit':
        pattern = 0.5 + 0.5 * np.abs(np.sin(np.pi * fx)) ** 0.7
    warp_thread = 1.0 + spec.slub * 2.0 * (rng.random(threads) - 0.5)
    weft_thread = 1.0 + spec.slub * 2.0 * (rng.random(threads) - 0.5)
    pattern = pattern * warp_thread[ix % threads] * weft_thread[iy % threads]
    return pattern / pattern.mean()


def _brushed_pattern(spec: Fabric, size: int, rng: np.random.Generator) -> np.ndarray:
    """Fine lines along the picture's rows with a few broad dents; tiles, mean 1."""
    raw = rng.normal(0.0, 1.0, (size, 1))
    lines = (np.roll(raw, -1, axis=0) + raw + np.roll(raw, 1, axis=0)) / 3.0
    axis = np.arange(size) / size
    dents = np.zeros((size, size))
    for _ in range(5):
        kx, ky = rng.integers(1, 4, size=2)
        dents += np.sin(2.0 * np.pi * (kx * axis[None, :] + ky * axis[:, None]) + rng.random() * 2.0 * np.pi)
    pattern = 1.0 + 0.35 * lines + 0.016 * dents
    return pattern / pattern.mean()


def _grain_pattern(spec: Fabric, size: int, rng: np.random.Generator) -> np.ndarray:
    """Pebbles (leather) or curls (fleece) as a sum of waves of whole numbers of cycles, so that it tiles; mean 1."""
    axis = np.arange(size) / size
    out = np.zeros((size, size))
    cycles = size / spec.period
    count = 14 if spec.weave == 'grain' else 10
    for index in range(count):
        scale = cycles * (0.6 + 0.8 * rng.random()) * (1.0 if spec.weave == 'grain' else 0.5 + index / count)
        kx, ky = (
            np.round(scale * np.cos(rng.random() * np.pi)),
            np.round(scale * np.sin(rng.random() * np.pi)),
        )
        out += np.sin(2.0 * np.pi * (kx * axis[None, :] + ky * axis[:, None]) + rng.random() * 2.0 * np.pi)
    out = out / np.abs(out).max()
    if spec.weave == 'fleece':
        out = np.abs(out) ** 0.6 * 2.0 - 1.0
    pattern = 1.0 + 0.6 * out
    return pattern / pattern.mean()


def _mottle(size: int, rng: np.random.Generator) -> np.ndarray:
    """Slow, tiling variation of dye strength across the cloth, mean 0 and within 1."""
    axis = np.arange(size) / size
    out = np.zeros((size, size))
    for _ in range(6):
        kx, ky = rng.integers(1, 5, size=2)
        phase = rng.random() * 2.0 * np.pi
        out += np.sin(2.0 * np.pi * (kx * axis[None, :] + ky * axis[:, None]) + phase)
    return out / 6.0


@lru_cache(maxsize=64)
def cloth_texture(fabric: str, dye: str, size: int = 1024) -> Image.Image:
    """A tiling picture of ``fabric`` dyed ``dye``: threads in the weave, dye a little uneven."""
    spec = FABRICS[fabric]
    rng = np.random.default_rng(zlib.crc32(('%s/%d' % (fabric, size)).encode()))
    pattern = 1.0 + spec.contrast * (_weave_pattern(spec, size, rng) - 1.0)
    shade = pattern * (1.0 + 0.07 * _mottle(size, rng))
    pixels = np.clip(np.asarray(DYES[dye]) * shade[..., None], 0.0, 1.0)
    return Image.fromarray((pixels * 255.0 + 0.5).astype(np.uint8), 'RGB')
