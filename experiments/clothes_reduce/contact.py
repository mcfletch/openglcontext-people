"""One picture of every corpus character for review: the person's photograph, then the textured figure.glb from the front, the back and the side.

python contact.py OUT.png [NAME ...]
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('EGL_PLATFORM', 'surfaceless')
os.environ.setdefault('LIBGL_ALWAYS_SOFTWARE', '1')

import numpy as np
import pipeline
import render
from PIL import Image, ImageDraw

VIEWS = ('front', 'back', 'side')


def row(name: str, size: int, glb: str = 'figure.glb') -> np.ndarray | None:
    """The photograph and three views of one character, side by side, with its name; None where no figure has been dressed."""
    root, work = pipeline.paths(name)
    glb = os.path.join(work, glb)
    if not os.path.exists(glb):
        return None
    photo = Image.open(os.path.join(root, 'person.png')).convert('RGB')
    photo = photo.crop((0, 0, photo.width // 2, photo.height)) if photo.width > photo.height * 1.3 else photo
    photo = photo.resize((size * photo.width // photo.height, size))
    tiles = [np.asarray(photo)] + [render.render(glb, view, size) for view in VIEWS]
    sheet = Image.fromarray(np.hstack(tiles))
    ImageDraw.Draw(sheet).text((6, 6), name, fill=(255, 255, 0))
    return np.asarray(sheet)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out')
    ap.add_argument('names', nargs='*')
    ap.add_argument('--size', type=int, default=360)
    ap.add_argument('--glb', default='figure.glb', help='the file in each character\'s work directory to draw')
    a = ap.parse_args()
    names = a.names or sorted(
        d
        for d in os.listdir(os.path.join(pipeline.HERE, 'corpus'))
        if os.path.isdir(os.path.join(pipeline.HERE, 'corpus', d))
    )
    rows = [r for r in (row(n, a.size, a.glb) for n in names) if r is not None]
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    Image.fromarray(np.vstack(rows)).save(a.out)
