"""Make the next displacement field of a grafted head from the landmark pairs ``face_cameras.py`` recorded.

    python conform_head.py NAME ...        workspace environment; writes conform_<n>.npz beside the figure's other files

The field moves the head's front toward the restored picture it was modelled from (``conform.Conform``).  It takes effect when the head is grafted again
(``graft_head.py``), after which the face landmarks and the cameras are found again against the moved head; a second field then corrects what the first left.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import conform
import labels
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
RAMP = 0.5  # the length above the neck cut over which a field grows to its full size, in radii of the head
LIMIT = 40.0  # the most a point moves, in pixels of the 1024 picture


def conform_figure(name: str) -> dict | None:
    """Write the next ``conform_<n>.npz`` of figure ``name`` and return the landmark spans it was made from, or None where there are no pairs."""
    work = CORPUS / name / 'work' / 'triposg'
    pairs_path = work / 'restore_pairs.npz'
    if not pairs_path.exists() or not (work / 'graft.json').exists():
        print(name, 'no landmark pairs or no graft')
        return None
    pairs = np.load(pairs_path)
    registration = np.load(work / 'head_render.npz')
    plane = float(json.loads((work / 'graft.json').read_text())['plane'])
    body = trimesh.load(work / 'figure.glb', force='mesh', process=False)
    region = labels.head_region(
        np.asarray(body.vertices, float), np.asarray(body.faces), np.load(work / 'face_labels.npy')
    )
    if region is None:
        print(name, 'no face label')
        return None
    radius = region[1] / 1.7
    head = trimesh.load(work / 'head.glb', force='mesh', process=False)
    sample = np.asarray(head.vertices, float)[::20]
    moved = conform.apply_all(
        work, float(registration['scale']) * sample @ registration['rotation'].T + registration['shift']
    )
    field = conform.Conform.build(
        pairs['placed'],
        pairs['wanted'],
        pairs['rotation'],
        float(pairs['scale']),
        pairs['centre'],
        int(pairs['size']),
        moved,
        plane,
        RAMP * radius,
        LIMIT,
    )
    field.save(conform.next_path(work))
    spans = _spans(pairs['placed'], pairs['wanted'])
    print(name, f'plane {plane:.3f} ramp {RAMP * radius:.3f}', spans, flush=True)
    return spans


def _spans(placed: np.ndarray, wanted: np.ndarray) -> dict:
    """The median distance in pixels between the pairs and their largest."""
    miss = np.hypot(*(wanted - placed).T)
    return {
        'pairs': len(miss),
        'median': round(float(np.median(miss)), 1),
        'largest': round(float(miss.max()), 1),
    }


if __name__ == '__main__':
    for character in sys.argv[1:]:
        conform_figure(character)
