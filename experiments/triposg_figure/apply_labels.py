"""Class labels on a corpus figure's mesh: python apply_labels.py NAME [NAME ...]

Reads ``corpus/NAME/work/triposg/figure.glb``, ``figure_head.glb`` where ``graft_head.py`` made one, and ``labels_front.png`` (``segformer_labels.py``), fits the front camera to the
labelled person, and writes ``face_labels.npy`` (one class number per face of the mesh, ``segformer_labels.CLASSES``) and
``labels.glb``, the mesh with each class in its own colour, to look at in ``oglc-view``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import labels
import numpy as np
import trimesh
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'clothes_reduce'))
import glview  # noqa: E402 the path above is needed first

CORPUS = HERE.parent / 'clothes_reduce' / 'corpus'
CLASS_NAMES = labels.CLASS_NAMES
COLOURS = np.array(
    [(200, 200, 200), (150, 60, 150), (90, 50, 150), (60, 130, 160), (110, 150, 190), (230, 110, 190), (180, 100, 40),
     (235, 100, 100), (215, 160, 140), (200, 40, 190), (120, 60, 190), (235, 80, 160), (90, 190, 190), (90, 215, 180),
     (190, 210, 110), (210, 230, 60), (220, 120, 140), (70, 180, 90)],
    np.uint8,
)  # fmt: skip


def label_mesh(name: str) -> tuple[np.ndarray, float]:
    """The class of each face of ``name``'s figure, and the overlap of the fitted camera with the person.

    ``figure.glb`` is labelled into ``face_labels.npy`` and ``labels.glb``; where ``figure_head.glb`` exists it is labelled too,
    into ``face_labels_head.npy`` and ``labels_head.glb``, and its answer is the one returned.
    """
    work = CORPUS / name / 'work' / 'triposg'
    picture = np.asarray(Image.open(work / 'labels_front.png'))
    viewer = glview.Viewer(picture.shape[0])
    result = None
    for mesh_file, labels_file, view_file in (
        ('figure.glb', 'face_labels.npy', 'labels.glb'),
        ('figure_head.glb', 'face_labels_head.npy', 'labels_head.glb'),
    ):
        if not (work / mesh_file).exists():
            continue
        mesh = trimesh.load(work / mesh_file, force='mesh', process=False)
        positions, faces = np.asarray(mesh.vertices, float), np.asarray(mesh.faces)
        camera = labels.fit_front_camera(positions, faces, picture > 0, viewer)
        found, seen = labels.transfer_labels(positions, faces, picture, camera, viewer)
        found = labels.unify_skin(positions, faces, found)
        if (work / 'pose_landmarks.json').exists():
            import rig_figure  # the joints are lifted onto the mesh as the rig lifts them

            joints = rig_figure.joints_of(work, positions, faces, viewer)
            found = labels.relabel_trunk(
                positions,
                faces,
                found,
                joints['left_shoulder'],
                joints['right_shoulder'],
                joints['left_hip'],
                joints['right_hip'],
            )
        found = labels.absorb_small_regions(
            positions, faces, found
        )  # an island of skin on a coat is the segmenter's, not the figure's
        np.save(work / labels_file, found)
        flat = trimesh.Trimesh(
            positions[faces].reshape(-1, 3), np.arange(len(faces) * 3).reshape(-1, 3), process=False
        )
        flat.visual.vertex_colors = np.repeat(
            np.column_stack([COLOURS[found], np.full(len(found), 255, np.uint8)]), 3, axis=0
        )
        flat.export(work / view_file)
        shares = {CLASS_NAMES[k]: round(float((found == k).mean()), 3) for k in np.unique(found)}
        print(name, mesh_file, f'overlap {camera.overlap:.3f}, seen {seen.mean():.2f}', shares)
        result = found, camera.overlap
    assert result is not None
    return result


if __name__ == '__main__':
    for character in sys.argv[1:]:
        label_mesh(character)
