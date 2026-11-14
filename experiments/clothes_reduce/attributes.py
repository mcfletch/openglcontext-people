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
SCHEMA = {
    'type': 'object',
    'properties': {
        'body_type': {'type': 'string', 'enum': ['female', 'male']},
        'age': {'type': 'string', 'enum': list(AGE)},
    },
    'required': ['body_type', 'age'],
}
PROMPT = 'Describe the person in this photograph for a 3D character body: is the body female or male, and the age group? Answer in JSON.'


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
    """The fit settings (``gender`` 1 for a male body, ``age`` on the MakeHuman slider) that follow from the model's ``answer``."""
    return {'gender': 1.0 if answer['body_type'] == 'male' else 0.0, 'age': AGE[answer['age']]}


def describe(person: str, host: str, model: str, asker=ask) -> dict:
    """The fit settings for the person in the photograph at ``person``."""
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
