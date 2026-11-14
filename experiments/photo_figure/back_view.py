"""The rear view of a character photographed from the front only, made by the image service and joined to the photograph as a two-view sheet.

    python back_view.py NAME [--url http://172.17.0.1:8000] [--seed 7]

``corpus/NAME/person.png`` becomes the sheet ``photo_figure`` reads (front view left, back view right, 1216 by 832); the single view is kept as
``person-front-only.png`` and the generated one as ``person-back.png``.  A character whose ``person.png`` is already a sheet is left alone.
"""

import argparse
import base64
import io
import os

import requests
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, '..', 'clothes_reduce', 'corpus')
PROMPT = (
    'The same character seen from directly behind: rear view, full body, standing in the same pose with the arms relaxed, '
    'the same outfit, boots, belts and lighting, on the same plain grey background.'
)
HEIGHT, HALF = 832, 608


def sheet(front: Image.Image, back: Image.Image, height: int = HEIGHT, half: int = HALF) -> Image.Image:
    """The two square views side by side, each scaled to ``height`` rows and cropped to its ``half`` columns about the centre."""
    out = Image.new('RGB', (2 * half, height))
    for k, view in enumerate((front, back)):
        scaled = view.convert('RGB').resize((height, height), Image.LANCZOS)
        left = (height - half) // 2
        out.paste(scaled.crop((left, 0, left + half, height)), (k * half, 0))
    return out


def request_back(front: Image.Image, url: str, seed: int = 7, timeout: float = 600.0) -> Image.Image:
    """The image service's rear view of ``front`` (a POST to its ``/v1/images/edits``)."""
    png = io.BytesIO()
    front.convert('RGB').save(png, 'PNG')
    reply = requests.post(
        url.rstrip('/') + '/v1/images/edits',
        files={'image[]': ('front.png', png.getvalue(), 'image/png')},
        data={'prompt': PROMPT, 'size': '1024x1024', 'seed': str(seed)},
        timeout=timeout,
    )
    reply.raise_for_status()
    return Image.open(io.BytesIO(base64.b64decode(reply.json()['data'][0]['b64_json'])))


def save(image: Image.Image, path: str) -> None:
    """Write ``image`` beside ``path`` and rename it into place, so a write cut short never leaves part of a picture."""
    image.save(path + '.new.png')
    os.replace(path + '.new.png', path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('name')
    parser.add_argument('--url', default=os.environ.get('FLUX_URL', 'http://172.17.0.1:8000'))
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    folder = os.path.join(CORPUS, args.name)
    person = os.path.join(folder, 'person.png')
    front = Image.open(person)
    if front.width >= 1.4 * front.height:
        print('%s already has two views' % args.name)
        return
    back = request_back(front, args.url, args.seed)
    kept = os.path.join(folder, 'person-front-only.png')
    if not os.path.exists(kept):
        save(front, kept)
    save(back, os.path.join(folder, 'person-back.png'))
    save(sheet(Image.open(kept), back), person)
    print('%s: wrote %s' % (args.name, person))


if __name__ == '__main__':
    main()
