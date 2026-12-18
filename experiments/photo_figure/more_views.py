"""The rear and side views of a character photographed from the front, made by the image service.

    python more_views.py NAME [--back] [--side] [--url http://172.17.0.1:8000] [--seed 7]

``--back`` makes ``corpus/NAME/person.png`` the two-view sheet ``photo_figure`` reads (front view left, back view right, 1216 by 832) and keeps the single
view as ``person-front-only.png`` and the generated one as ``person-back.png``; a character whose ``person.png`` is already a sheet is left alone.
``--side`` writes ``person-side.png``, a picture of the figure in profile facing the right, which ``photo_figure`` adds as a third view.
Neither flag makes both.
"""

import argparse
import base64
import io
import os

import requests
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS = os.path.join(HERE, '..', 'clothes_reduce', 'corpus')
PROMPTS = {
    'back': 'The same character seen from directly behind: rear view, full body, standing in the same pose with the arms relaxed, '
    'the same outfit, boots, belts and lighting, on the same plain grey background.',
    'side': 'The same character seen from the side in profile, facing the right of the image: full body, standing in the same pose '
    'with the arms relaxed, the same outfit, boots, belts and lighting, on the same plain grey background.',
}
HEIGHT, HALF = 832, 608


def sheet(front: Image.Image, back: Image.Image, height: int = HEIGHT, half: int = HALF) -> Image.Image:
    """The two square views side by side, each scaled to ``height`` rows and cropped to its ``half`` columns about the centre."""
    out = Image.new('RGB', (2 * half, height))
    for k, view in enumerate((front, back)):
        scaled = view.convert('RGB').resize((height, height), Image.LANCZOS)
        left = (height - half) // 2
        out.paste(scaled.crop((left, 0, left + half, height)), (k * half, 0))
    return out


def request_view(
    front: Image.Image, view: str, url: str, seed: int = 7, timeout: float = 600.0
) -> Image.Image:
    """The image service's ``view`` ('back' or 'side') of ``front`` (a POST to its ``/v1/images/edits``)."""
    png = io.BytesIO()
    front.convert('RGB').save(png, 'PNG')
    reply = requests.post(
        url.rstrip('/') + '/v1/images/edits',
        files={'image[]': ('front.png', png.getvalue(), 'image/png')},
        data={'prompt': PROMPTS[view], 'size': '1024x1024', 'seed': str(seed)},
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
    parser.add_argument('--back', action='store_true')
    parser.add_argument('--side', action='store_true')
    parser.add_argument('--url', default=os.environ.get('FLUX_URL', 'http://172.17.0.1:8000'))
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args()
    if not (args.back or args.side):
        parser.error('say which view: --back, --side or both')
    folder = os.path.join(CORPUS, args.name)
    person = os.path.join(folder, 'person.png')
    kept = os.path.join(folder, 'person-front-only.png')
    front = Image.open(person)
    if front.width >= 1.4 * front.height:  # a sheet: the front is its left half
        front = (
            Image.open(kept) if os.path.exists(kept) else front.crop((0, 0, front.width // 2, front.height))
        )
    if args.back:
        if Image.open(person).width >= 1.4 * Image.open(person).height:
            print('%s already has two views' % args.name)
        else:
            back = request_view(front, 'back', args.url, args.seed)
            save(front, kept)
            save(back, os.path.join(folder, 'person-back.png'))
            save(sheet(front, back), person)
            print('%s: wrote %s' % (args.name, person))
    if args.side:
        side = os.path.join(folder, 'person-side.png')
        save(request_view(front, 'side', args.url, args.seed), side)
        print('%s: wrote %s' % (args.name, side))


if __name__ == '__main__':
    main()
