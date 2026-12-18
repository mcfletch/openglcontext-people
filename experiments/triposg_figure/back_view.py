"""The back photograph and the person masks of the corpus: python back_view.py [NAME ...]

Writes into ``corpus/NAME/work/triposg/``: ``back.png`` (the right half of the two-view sheet ``person.png``, centred in a square the height
of the sheet as the front is), ``side.png`` (``person-side.png`` scaled to that square) and ``mask_front.png``, ``mask_back.png`` and
``mask_side.png`` (the person cut out by a rembg model, 255 inside).

Needs rembg, numpy and Pillow in the interpreter.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import rembg
from PIL import Image

CORPUS = Path(__file__).resolve().parent.parent / 'clothes_reduce' / 'corpus'


def square(photo: Image.Image, size: int) -> Image.Image:
    """``photo`` centred in a ``size`` by ``size`` black square, as ``photo_figure.silhouette.square`` does."""
    out = Image.new('RGB', (size, size))
    out.paste(photo, ((size - photo.width) // 2, (size - photo.height) // 2))
    return out


def person_mask(photo: Image.Image, session) -> np.ndarray:
    """A uint8 mask, 255 where ``photo`` shows the person."""
    return (np.asarray(rembg.remove(photo, session=session))[..., 3] > 127).astype(np.uint8) * 255


def main() -> None:
    names = sys.argv[1:] or sorted(
        p.name for p in CORPUS.iterdir() if (p / 'work' / 'triposg' / 'front.png').exists()
    )
    session = rembg.new_session('u2net_human_seg')
    for name in names:
        work = CORPUS / name / 'work' / 'triposg'
        sheet = Image.open(CORPUS / name / 'person.png').convert('RGB')
        half = sheet.width // 2
        if sheet.width < 1.4 * sheet.height:  # a single view: no back photograph
            print(name, 'has no back view')
            continue
        back = square(sheet.crop((half, 0, sheet.width, sheet.height)), sheet.height)
        back.save(work / 'back.png')
        front = Image.open(work / 'front.png').convert('RGB')
        Image.fromarray(person_mask(front, session), 'L').save(work / 'mask_front.png')
        Image.fromarray(person_mask(back, session), 'L').save(work / 'mask_back.png')
        side_file = CORPUS / name / 'person-side.png'
        if side_file.exists():
            side = Image.open(side_file).convert('RGB').resize((sheet.height, sheet.height), Image.LANCZOS)
            side.save(work / 'side.png')
            Image.fromarray(person_mask(side, session), 'L').save(work / 'mask_side.png')
        print(name, 'back, side and masks written')


if __name__ == '__main__':
    main()
