"""MediaPipe face landmarks and person masks for the head pictures of ``face_views.py``: python face_landmarks.py [NAME ...]

For ``face_crop.png``, ``face_restore.png``, ``face_left.png`` and ``face_right.png`` in ``corpus/NAME/work/triposg/`` writes ``face_landmarks.json``
(per picture, 478 [x, y, z] points in pixels, or null where no face is found) and ``face_mask_<view>.png`` (255 where the head and shoulders are).
Needs mediapipe, rembg, numpy and Pillow in the interpreter and ``face_landmarker.task`` in the working directory.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import mediapipe as mp
import numpy as np
import rembg
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions
from PIL import Image

CORPUS = Path(__file__).resolve().parent.parent / 'clothes_reduce' / 'corpus'
VIEWS = ('crop', 'restore', 'left', 'right', 'back')


def main() -> None:
    names = sys.argv[1:] or sorted(
        p.name for p in CORPUS.iterdir() if (p / 'work' / 'triposg' / 'face_right.png').exists()
    )
    detector = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path='face_landmarker.task'),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.2,
            min_face_presence_confidence=0.2,
        )
    )
    session = rembg.new_session('u2net_human_seg')
    for name in names:
        work = CORPUS / name / 'work' / 'triposg'
        found: dict[str, list[list[float]] | None] = {}
        for view in VIEWS:
            if not (work / f'face_{view}.png').exists():
                continue
            picture = Image.open(work / f'face_{view}.png').convert('RGB')
            result = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(picture)))
            )
            if result.face_landmarks:
                width, height = picture.size
                found[view] = [[p.x * width, p.y * height, p.z * width] for p in result.face_landmarks[0]]
            else:
                found[view] = None
            mask = (np.asarray(rembg.remove(picture, session=session))[..., 3] > 127).astype(np.uint8) * 255
            Image.fromarray(mask, 'L').save(work / f'face_mask_{view}.png')
        render = work / 'head_render.png'
        if (
            render.exists()
        ):  # a grey render of the grafted head (``graft_head.py``): its landmarks sit on the mesh
            shown = Image.open(render).convert('RGB')
            result = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(np.asarray(shown)))
            )
            found['render'] = (
                [[p.x * shown.width, p.y * shown.height, p.z * shown.width] for p in result.face_landmarks[0]]
                if result.face_landmarks
                else None
            )
        staged = work / 'face_landmarks.json.new'
        staged.write_text(json.dumps(found))
        os.replace(staged, work / 'face_landmarks.json')
        print(name, {view: (len(points) if points else None) for view, points in found.items()}, flush=True)


if __name__ == '__main__':
    main()
