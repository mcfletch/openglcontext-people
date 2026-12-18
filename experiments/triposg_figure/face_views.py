"""The head of each corpus character in three generated views: python face_views.py [NAME ...] [--url http://172.17.0.1:8000]

The head and shoulders are cropped from ``front.png`` by the SegFormer labels, scaled to 1024 square, and the image service is asked for the same person
sharper (``face_restore.png``) and with the head turned 45 degrees to each side (``face_left.png``, ``face_right.png``) and from behind (``face_back.png``, asked of the restored picture; ``--views back`` makes it alone).  ``face_crop.png`` is the
unchanged crop and ``face_box.json`` its box in ``front.png``.  One request at a time, about 20 s each.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import requests
from PIL import Image

CORPUS = Path(__file__).resolve().parent.parent / 'clothes_reduce' / 'corpus'
PROMPTS = {
    'restore': 'The same person, close-up portrait photograph of the head and shoulders, sharp focus, high detail skin and hair, '
    'same expression, same lighting, same plain background.',
    'left': 'The same person with the head turned 45 degrees to the left, close-up portrait of the head and shoulders, same expression, '
    'same lighting, same hair and clothing, same plain background.',
    'right': 'The same person with the head turned 45 degrees to the right, close-up portrait of the head and shoulders, same expression, '
    'same lighting, same hair and clothing, same plain background.',
    'back': 'The same person seen from directly behind, close-up portrait of the back of the head and shoulders, the back of the head and hair '
    'fully visible, same hair, same lighting, same clothing, same plain background.',
}
FROM_RESTORE = ('back',)  # views asked of the restored picture, which has the detail, and not of the crop


def head_box(labels: np.ndarray, width: int) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) of the head and neck in a SegFormer label picture: hat, hair and face, and a little below the chin."""
    rows, columns = np.nonzero(np.isin(labels, (1, 2, 11)))
    face_rows = np.nonzero(labels == 11)[0]
    top = int(rows.min())
    bottom = int(face_rows.max() + 0.6 * (face_rows.max() - face_rows.min()))
    middle = int((columns.min() + columns.max()) // 2)
    half = int(0.63 * max(bottom - top, columns.max() - columns.min()))
    return max(middle - half, 0), max(top - int(0.25 * (bottom - top)), 0), min(middle + half, width), bottom


def square_crop(photo: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
    """``box`` of ``photo`` centred in a square of the backdrop's colour and scaled to 1024."""
    crop = photo.crop(box)
    side = max(crop.size)
    backdrop = tuple(int(v) for v in np.asarray(photo)[5, 5])
    square = Image.new('RGB', (side, side), backdrop)
    square.paste(crop, ((side - crop.width) // 2, (side - crop.height) // 2))
    return square.resize((1024, 1024), Image.LANCZOS)


def request_view(crop: Image.Image, view: str, url: str, seed: int = 7) -> Image.Image:
    """The image service's ``view`` of ``crop``."""
    png = io.BytesIO()
    crop.save(png, 'PNG')
    reply = requests.post(
        url.rstrip('/') + '/v1/images/edits',
        files={'image[]': ('crop.png', png.getvalue(), 'image/png')},
        data={'prompt': PROMPTS[view], 'size': '1024x1024', 'seed': str(seed)},
        timeout=600,
    )
    reply.raise_for_status()
    return Image.open(io.BytesIO(base64.b64decode(reply.json()['data'][0]['b64_json']))).convert('RGB')


def save(image: Image.Image, path: Path) -> None:
    """Write ``image`` beside ``path`` and rename it into place."""
    staged = path.with_suffix('.new.png')
    image.save(staged)
    os.replace(staged, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('names', nargs='*')
    parser.add_argument('--url', default=os.environ.get('FLUX_URL', 'http://172.17.0.1:8000'))
    parser.add_argument(
        '--views',
        nargs='+',
        choices=sorted(PROMPTS),
        help='only these views, from the pictures already written (default: every view from a new crop)',
    )
    arguments = parser.parse_args()
    names = arguments.names or sorted(
        p.name for p in CORPUS.iterdir() if (p / 'work' / 'triposg' / 'labels_front.png').exists()
    )
    for name in names:
        work = CORPUS / name / 'work' / 'triposg'
        if arguments.views:
            for view in arguments.views:
                source = Image.open(
                    work / ('face_restore.png' if view in FROM_RESTORE else 'face_crop.png')
                ).convert('RGB')
                save(request_view(source, view, arguments.url), work / f'face_{view}.png')
            print(name, 'face views written:', *arguments.views, flush=True)
            continue
        photo = Image.open(work / 'front.png').convert('RGB')
        box = head_box(np.asarray(Image.open(work / 'labels_front.png')), photo.width)
        crop = square_crop(photo, box)
        save(crop, work / 'face_crop.png')
        staged = work / 'face_box.json.new'
        staged.write_text(json.dumps({'box': box}))
        os.replace(staged, work / 'face_box.json')
        for view in PROMPTS:
            source = (
                Image.open(work / 'face_restore.png').convert('RGB')
                if view in FROM_RESTORE and (work / 'face_restore.png').exists()
                else crop
            )
            save(request_view(source, view, arguments.url), work / f'face_{view}.png')
        print(name, 'face views written', flush=True)


if __name__ == '__main__':
    main()
