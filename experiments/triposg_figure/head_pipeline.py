"""Build a figure's head from its pictures: the whole sequence, and a decision about the edge-driven geometry.

    python head_pipeline.py NAME ...        workspace environment; set MEDIAPIPE_PYTHON to the scratch environment's interpreter
    python head_pipeline.py --parametric NAME ...   with a head fitted to the figure's landmarks (``parametric_head.py``) in place of a generated one

For each figure it makes the landmark correction and bakes (``baseline``), then adds the edge-driven geometry (``conform_head.py --edges``) and bakes again.  The edge pass is kept
where it does not lower ``texture_fidelity``'s edge correlation by more than ``TOLERANCE``; otherwise its fields are removed and the baseline is rebuilt.  The edges of a beard or a mass of
curls dominate the edge maps, and a figure with them can come out worse for the pass (a torn nose, a beard displaced).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
TOLERANCE = 0.02  # the fall in edge fidelity an edge pass may cost and still be kept


def keep_edge_pass(before: dict | None, after: dict | None, tolerance: float = TOLERANCE) -> bool:
    """Whether the edge pass is kept: ``after``'s edge fidelity is within ``tolerance`` of ``before``'s or higher.  Without both measures it is not."""
    if before is None or after is None:
        return False
    return after['edges'] >= before['edges'] - tolerance


def steps(edges: bool) -> list[tuple[str, list[str]]]:
    """The scripts of one round, in order, each with its arguments: the corrected head is grafted, its landmarks and cameras found again, then labelled, its hair smoothed and baked."""
    return [
        ('face_cameras', []),
        ('conform_head', ['--edges'] if edges else []),
        ('graft_head', []),
        ('face_landmarks', []),
        ('face_cameras', []),
        ('apply_labels', []),
        ('smooth_head', []),
        ('apply_bake', []),
    ]


def run_step(name: str, arguments: list[str], figure: str) -> None:
    """Run one script of the sequence on ``figure``; ``face_landmarks`` runs in the scratch environment (``MEDIAPIPE_PYTHON``) from the directory that holds its model."""
    if name == 'face_landmarks':
        interpreter = os.environ.get('MEDIAPIPE_PYTHON')
        if not interpreter:
            raise RuntimeError('set MEDIAPIPE_PYTHON to the interpreter of the environment with MediaPipe')
        subprocess.run(
            [interpreter, str(HERE / 'face_landmarks.py'), figure],
            cwd=HERE.parent / 'image_fit_scan',
            check=True,
            capture_output=True,
        )
        return
    subprocess.run(
        [sys.executable, str(HERE / f'{name}.py'), *arguments, figure],
        cwd=HERE,
        check=True,
        capture_output=True,
    )


def fidelity(figure: str) -> dict | None:
    """The figure's ``fidelity.json`` after running ``texture_fidelity.py``, or None where it has none."""
    subprocess.run(
        [sys.executable, str(HERE / 'texture_fidelity.py'), figure], cwd=HERE, check=True, capture_output=True
    )
    path = CORPUS / figure / 'work' / 'triposg' / 'fidelity.json'
    return json.loads(path.read_text()) if path.exists() else None


def build(figure: str) -> dict:
    """Run the sequence for ``figure`` and return ``{'baseline': ..., 'edges': ..., 'kept': bool}``."""
    work = CORPUS / figure / 'work' / 'triposg'
    for path in work.glob('conform_*.npz'):
        path.unlink()
    for name in (
        'graft_head',
        'face_landmarks',
    ):  # the head as generated, so the landmark pairs measure its whole misfit
        run_step(name, [], figure)
    for name, arguments in steps(edges=False):
        run_step(name, arguments, figure)
    baseline = fidelity(figure)
    made = sorted(work.glob('conform_*.npz'))
    for name, arguments in steps(edges=True):
        run_step(name, arguments, figure)
    after = fidelity(figure)
    kept = keep_edge_pass(baseline, after)
    if not kept:
        for path in work.glob('conform_*.npz'):
            if path not in made:
                path.unlink()
        for name, arguments in steps(edges=False)[2:]:
            run_step(name, arguments, figure)
    return {'baseline': baseline, 'edges': after, 'kept': kept}


def parametric_steps() -> list[tuple[str, list[str]]]:
    """The scripts that build a figure with a head fitted to its landmarks (``parametric_head.py``), in order: the head, its graft, the landmarks found on its render, the cameras, labels, hair smoothing and the bake."""
    return [
        ('parametric_head', []),
        ('graft_head', []),
        ('face_landmarks', []),
        ('face_cameras', []),
        ('apply_labels', []),
        ('parametric_head', ['--relabel']),
        ('smooth_head', []),
        ('apply_bake', []),
    ]


def build_parametric(figure: str) -> None:
    """Run ``parametric_steps`` for ``figure``."""
    for name, arguments in parametric_steps():
        run_step(name, arguments, figure)


if __name__ == '__main__':
    parametric = '--parametric' in sys.argv
    for character in (a for a in sys.argv[1:] if not a.startswith('--')):
        if parametric:
            build_parametric(character)
            print(character, 'built with a parametric head', flush=True)
        else:
            print(character, build(character), flush=True)
