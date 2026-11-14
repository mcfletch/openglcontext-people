"""The person's body type and age group from the photograph, by a vision-language model.

    python attributes.py NAME [--model qwen3.8:27b] [--host http://192.168.15.65:11434]

A silhouette and a garment do not say whether the body under them is male or female; the cost of a fit chose correctly for 12 of 18 corpus characters
and the model, shown the front view, for 18.  ``describe`` returns the fit settings that follow from the answer; ``pipeline.py NAME attributes`` writes
them to ``work/attributes.json``, which the fit stage reads.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import urllib.request

#: The MakeHuman age slider (0 is one year, 0.1875 eleven, 0.5 twenty-five, 1 ninety) for each age group the model may answer.
AGE = {'child': 0.2, 'adult': 0.5, 'elderly': 0.9}
#: The engine's hair asset for each style the model may answer; the heads of covered and shaven people have none.
HAIR = {
    'bald': 'none',
    'covered': 'none',
    'short': 'short02',
    'bob': 'bob01',
    'long': 'long01',
    'ponytail': 'ponytail01',
    'braid': 'braid01',
    'afro': 'afro01',
}
#: The mean colour (sRGB, 0 to 1) the hair asset's picture is tinted to, for each hair colour the model may answer; black keeps the asset's own.
HAIR_COLOURS = {
    'black': None,
    'brown': (0.35, 0.22, 0.13),
    'blonde': (0.82, 0.67, 0.41),
    'red': (0.59, 0.25, 0.13),
    'grey': (0.60, 0.60, 0.61),
    'white': (0.88, 0.88, 0.86),
}
#: The builds ``photo_figure/bodyfit.py`` limits the weight and muscle search to.
BUILDS = ['slim', 'average', 'muscular', 'heavy', 'obese']
SCHEMA = {
    'type': 'object',
    'properties': {
        'body_type': {'type': 'string', 'enum': ['female', 'male']},
        'age': {'type': 'string', 'enum': list(AGE)},
        'hair_style': {'type': 'string', 'enum': list(HAIR)},
        'hair_colour': {'type': 'string', 'enum': list(HAIR_COLOURS)},
        'build': {'type': 'string', 'enum': BUILDS},
    },
    'required': ['body_type', 'age', 'hair_style', 'hair_colour', 'build'],
}
PROMPT = (
    'Describe the person in this photograph for a 3D character: is the body female or male, the age group, and the hair. '
    'For the hair style choose the nearest of: bald (shaven or none), covered (a hood, hat or scarf hides it), short, bob (chin length), long '
    '(past the shoulders, loose), ponytail, braid, afro (tight curls standing out). Also the build of the body under the clothes: slim, average, '
    'muscular (visibly muscled), heavy (large, soft) or obese. Answer in JSON.'
)


def ask(host: str, model: str, image: bytes, timeout: float = 600.0) -> dict:
    """The model's JSON answer about ``image`` (JPEG bytes) from an Ollama server."""
    body = json.dumps(
        {
            'model': model,
            'stream': False,
            'think': False,
            'format': SCHEMA,
            'options': {'temperature': 0},
            'messages': [{'role': 'user', 'content': PROMPT, 'images': [base64.b64encode(image).decode()]}],
        }
    ).encode()
    request = urllib.request.Request(  # noqa: S310 the scheme is checked below
        host.rstrip('/') + '/api/chat', body, {'Content-Type': 'application/json'}
    )
    if not request.full_url.startswith(('http://', 'https://')):
        raise ValueError('the host is an http or https address: ' + host)
    with urllib.request.urlopen(request, timeout=timeout) as reply:  # noqa: S310 the scheme is checked above
        return json.loads(json.load(reply)['message']['content'])


def front_view(person: str) -> bytes:
    """The left half of the person's sheet (its front view where there are two) as JPEG bytes."""
    from PIL import Image

    picture = Image.open(person).convert('RGB')
    if picture.width >= 1.4 * picture.height:
        picture = picture.crop((0, 0, picture.width // 2, picture.height))
    out = io.BytesIO()
    picture.save(out, 'JPEG', quality=88)
    return out.getvalue()


def settings_for(answer: dict) -> dict:
    """What follows from the model's ``answer``: ``gender`` (1 for a male body), ``age`` on the MakeHuman slider, the ``hair`` asset and its ``hair_colour``, and the ``build``."""
    return {
        'gender': 1.0 if answer['body_type'] == 'male' else 0.0,
        'age': AGE[answer['age']],
        'hair': HAIR[answer.get('hair_style', 'bald')],
        'hair_colour': answer.get('hair_colour', 'black'),
        'build': answer.get('build', 'average'),
    }


def fit_settings(found: dict) -> dict:
    """The part of ``settings_for``'s result that is a field of the fit's ``Settings``."""
    return {key: found[key] for key in ('gender', 'age') if key in found}


def describe(person: str, host: str, model: str, asker=ask) -> dict:
    """``settings_for`` the model's answer about the person in the photograph at ``person``."""
    return settings_for(asker(host, model, front_view(person)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('name')
    ap.add_argument('--model', default='qwen3.8:27b')
    ap.add_argument('--host', default='http://192.168.15.65:11434')
    a = ap.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(here, 'corpus', a.name)
    found = describe(os.path.join(root, 'person.png'), a.host, a.model)
    with open(os.path.join(root, 'work', 'attributes.json'), 'w') as out:
        json.dump(found, out)
    print(a.name, found)
