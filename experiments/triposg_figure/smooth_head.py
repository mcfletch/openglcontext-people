"""Take the crumple out of a figure's hair: python smooth_head.py NAME [NAME ...]

Reads ``corpus/NAME/work/triposg/`` ``figure_head.glb`` (``graft_head.py``) and ``face_labels_head.npy`` (``apply_labels.py``), smooths the vertices of the faces labelled hair that lie
above the neck plane with ``head_graft.smooth_region``, and writes ``figure_head.glb`` again, its faces and their labels as they were.  Run after ``apply_labels.py`` and before ``apply_bake.py``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import head_graft
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
HAIR = 2  # ``segformer_labels.CLASSES`` number of hair
ITERATIONS = 8


def smooth_figure(name: str, iterations: int = ITERATIONS) -> int:
    """Smooth the hair of ``name``'s grafted head and return the number of vertices moved."""
    work = CORPUS / name / 'work' / 'triposg'
    path = work / 'figure_head.glb'
    if not path.exists() or not (work / 'graft.json').exists():
        return 0
    plane = float(json.loads((work / 'graft.json').read_text())['plane'])
    mesh = trimesh.load(path, force='mesh', process=False)
    positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
    labels = np.load(head_graft.labels_path(work))
    selected = np.zeros(len(positions), bool)
    selected[np.unique(faces[labels == HAIR])] = True
    selected &= positions[:, 1] > plane
    if not selected.any():
        return 0
    smooth = head_graft.smooth_region(positions, faces, selected, iterations)
    staged = work / 'figure_head.glb.new'
    trimesh.Trimesh(smooth, faces, process=False).export(staged, file_type='glb')
    os.replace(staged, path)
    return int(selected.sum())


if __name__ == '__main__':
    for character in sys.argv[1:]:
        print(character, smooth_figure(character), flush=True)
