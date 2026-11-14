"""A vision-language model that corrects a figure by choosing which pipeline stage to rerun with which settings.

    python driver.py NAME [--model qwen3.8:27b] [--host http://192.168.15.65:11434] [--steps 4]

The figure is judged by numbers, not by the model: ``measure`` reads the evaluators' results (the fit's residual terms, the silhouette overlap with the
person's photograph, the audit's findings) and ``score`` ranks two attempts.  The model looks at a render, reads the measurements, and picks from
``TOOLS``; a step that scores worse than the best so far is put back before the next one.  Every exchange is appended to ``work/driver.jsonl``.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.request

import pipeline

SYSTEM = """You correct one human figure that has been fitted to a clothing scan and dressed in it. The figure is judged by these numbers, which the
tools report; they decide whether a change is kept.

fit terms (root mean square of each residual, smaller is better): poke - body showing outside the cloth; fill - body further inside than the cloth
needs; cloth - cloth with no body near it; floor - feet above or below the ground; head - head top against the photograph.
iou_front, iou_back: overlap of the figure's silhouette with the person's photograph, 1.0 is identical.
skin_front, skin_back: share of the cloth's pixels in that view where the body shows through it, 0 is none.
audit: each check passes or FAILs. loose pieces - separate bits of cloth; protruding scraps - flaps standing out from the body; stretched triangles -
cloth pulled far from itself by a wrong binding; winding - cloth turned inside out; sleeve length and encloses arm - the sleeve tube against the arm.

Tools: render(view) shows the figure (body in skin colour, cloth in grey) from front, back, left, right, chest or hem. set_fit(...) changes how the
body is fitted and reruns every stage, then reports the new numbers; gender 0 is a female body and 1 a male one, muscle runs 0 to 1, weight_max
limits how heavy the body may be, pose_prior is how strongly limbs are held to their starting pose, hang is how far in radians an arm bone may turn
from it. finish(reason) ends the session.

Look at the render first. Change only what the render and the numbers show is wrong, one thing at a time, and finish when the numbers stop improving
or the figure looks right. Do not repeat a change that was put back."""

TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'render',
            'description': 'A picture of the dressed figure from one view.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'view': {'type': 'string', 'enum': ['front', 'back', 'left', 'right', 'chest', 'hem']}
                },
                'required': ['view'],
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'set_fit',
            'description': 'Hold some fit settings, rerun the fit, worn, sleeves, dress and evaluate stages, and report the numbers.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'gender': {'type': 'number', 'description': '0 female body, 1 male body'},
                    'muscle': {'type': 'number', 'description': '0 to 1'},
                    'weight_max': {
                        'type': 'number',
                        'description': 'upper limit of the body weight slider, 0 to 1',
                    },
                    'pose_prior': {
                        'type': 'number',
                        'description': 'weight holding limbs to their starting pose, default 6',
                    },
                },
            },
        },
    },
    {
        'type': 'function',
        'function': {
            'name': 'finish',
            'description': 'End the session.',
            'parameters': {
                'type': 'object',
                'properties': {'reason': {'type': 'string'}},
                'required': ['reason'],
            },
        },
    },
]

SETTINGS = {'gender': 'gender', 'muscle': 'muscle', 'pose_prior': 'pose_prior'}


def measure(name: str) -> dict:
    """The evaluators' results for a character from its stage files: fit terms, silhouette overlap and the audit's findings."""
    work = pipeline.paths(name)[1]

    def load(stage):
        path = os.path.join(work, stage + '.json')
        return json.load(open(path)) if os.path.exists(path) else {}

    fit, dress, evaluate = load('fit'), load('dress'), load('evaluate')
    report = fit.get('report') or {}
    out = {
        'fit': {
            k: round(report[k], 2) for k in ('cost', 'poke', 'fill', 'cloth', 'floor', 'head') if k in report
        }
    }
    out['settings'] = {k: fit.get('settings', {}).get(k) for k in ('gender', 'muscle', 'pose_prior')}
    out['iou_front'], out['iou_back'] = evaluate.get('iou_front'), evaluate.get('iou_back')
    out['skin_front'], out['skin_back'] = evaluate.get('skin_front'), evaluate.get('skin_back')
    out['audit_failures'] = [line[5:].strip() for line in dress.get('audit', []) if line.startswith('FAIL')]
    return out


def score(measured: dict) -> tuple:
    """Smaller is better: the audit's failures, then the larger share of skin showing through the cloth (to the nearest hundredth), then one minus the mean silhouette overlap."""
    overlaps = [v for v in (measured.get('iou_front'), measured.get('iou_back')) if v is not None]
    skin = [v for v in (measured.get('skin_front'), measured.get('skin_back')) if v is not None]
    return (
        len(measured.get('audit_failures', [])),
        round(max(skin), 2) if skin else 0.0,
        1.0 - (sum(overlaps) / len(overlaps) if overlaps else 0.0),
    )


def render_view(name: str, view: str, size: int = 512) -> str:
    """The path of a picture of the character's dressed figure from ``view``."""
    import numpy as np
    import peek
    from PIL import Image

    work = pipeline.paths(name)[1]
    state = np.load(os.path.join(work, 'figure_state.npz'))
    shown = {
        'body_P': state['body_P'],
        'body_T': state['body_T'],
        'scanned_P': state['scanned_P'],
        'scanned_T': state['scanned_T'],
    }
    path = os.path.join(work, 'driver_%s.png' % view)
    Image.fromarray(peek.render(shown, view, size)).save(path)
    return path


def rerun(name: str) -> dict:
    """Every stage from the fit on, with the held settings; the measurements afterwards."""
    for stage in ('fit', 'worn', 'sleeves', 'dress', 'evaluate'):
        if not pipeline.STAGES[stage](name)['ok']:
            return {'error': stage + ' failed'}
    return measure(name)


def chat(host: str, model: str, messages: list[dict], timeout: float = 900.0) -> dict:
    """One reply from an Ollama server with ``TOOLS`` offered: the message as a dict."""
    body = json.dumps(
        {
            'model': model,
            'messages': messages,
            'tools': TOOLS,
            'stream': False,
            'think': False,
            'options': {'temperature': 0.2, 'num_ctx': 16384},
        }
    ).encode()
    request = urllib.request.Request(  # noqa: S310 the scheme is checked below
        host.rstrip('/') + '/api/chat', body, {'Content-Type': 'application/json'}
    )
    if not request.full_url.startswith(('http://', 'https://')):
        raise ValueError('the host is an http or https address: ' + host)
    with urllib.request.urlopen(request, timeout=timeout) as reply:  # noqa: S310 the scheme is checked above
        return json.load(reply)['message']


def hold_settings(work: str, settings: dict) -> None:
    """Write the settings the fit stage reads, beside their file and renamed into place."""
    path = os.path.join(work, 'overrides.json')
    with open(path + '.new', 'w') as out:
        json.dump(settings, out)
    os.replace(path + '.new', path)


def encoded(path: str) -> str:
    return base64.b64encode(open(path, 'rb').read()).decode()


class Session:
    """One character's correction: the model's tool calls, the numbers they gave, and the best attempt kept."""

    def __init__(
        self,
        name: str,
        ask=chat,
        host: str = '',
        model: str = '',
        steps: int = 4,
        measure_now=measure,
        redo=rerun,
        picture=render_view,
    ) -> None:
        self.name, self.ask, self.host, self.model, self.steps = name, ask, host, model, steps
        self.measure_now, self.redo, self.picture = measure_now, redo, picture
        self.work = pipeline.paths(name)[1]
        self.held: dict = {}
        self.best = (score(self.measure_now(name)), dict(self.held))
        self.log = []

    def record(self, entry: dict) -> None:
        self.log.append(entry)
        with open(os.path.join(self.work, 'driver.jsonl'), 'a') as out:
            out.write(json.dumps(entry, default=str) + '\n')

    def hold(self, arguments: dict) -> dict:
        """Hold the settings in ``arguments`` and rerun; the new numbers say whether the change is kept, and a change that scores worse is put back."""
        trial = dict(self.held)
        for key, value in arguments.items():
            trial['weight_bounds' if key == 'weight_max' else key] = (
                [0.0, float(value)] if key == 'weight_max' else float(value)
            )
        hold_settings(self.work, trial)
        measured = self.redo(self.name)
        if 'error' in measured:
            result = {'kept': False, **measured}
        else:
            kept = score(measured) <= self.best[0]
            result = {
                'kept': kept,
                'score': list(score(measured)),
                'best_score': list(self.best[0]),
                **measured,
            }
            if kept:
                self.best = (score(measured), trial)
                self.held = trial
        if not result['kept']:
            hold_settings(self.work, self.held)
            self.redo(self.name)  # the figure on disk is the best one
        return result

    def run(self) -> dict:
        start = self.measure_now(self.name)
        messages = [
            {'role': 'system', 'content': SYSTEM},
            {
                'role': 'user',
                'content': 'Figure %s. Measurements: %s\nStart by looking at it.'
                % (self.name, json.dumps(start)),
            },
        ]
        for step in range(self.steps):
            reply = self.ask(self.host, self.model, messages)
            messages.append(reply)
            self.record({'step': step, 'reply': reply})
            calls = reply.get('tool_calls') or []
            if not calls:
                break
            done = False
            for call in calls:
                function, arguments = call['function']['name'], call['function'].get('arguments') or {}
                if function == 'finish':
                    done = True
                    messages.append({'role': 'tool', 'content': 'finished'})
                elif function == 'render':
                    path = self.picture(self.name, arguments.get('view', 'front'))
                    messages.append({'role': 'tool', 'content': 'the picture follows'})
                    messages.append(
                        {
                            'role': 'user',
                            'content': 'The %s view.' % arguments.get('view', 'front'),
                            'images': [encoded(path)],
                        }
                    )
                elif function == 'set_fit':
                    result = self.hold(arguments)
                    messages.append({'role': 'tool', 'content': json.dumps(result)})
                    self.record({'step': step, 'set_fit': arguments, 'result': result})
                else:
                    messages.append({'role': 'tool', 'content': 'no such tool: ' + function})
            if done:
                break
        return {'name': self.name, 'start': score(start), 'best': self.best[0], 'held': self.held}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('name')
    ap.add_argument('--model', default='qwen3.8:27b')
    ap.add_argument('--host', default='http://192.168.15.65:11434')
    ap.add_argument('--steps', type=int, default=4)
    a = ap.parse_args()
    print(json.dumps(Session(a.name, host=a.host, model=a.model, steps=a.steps).run()))
